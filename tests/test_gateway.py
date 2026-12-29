import asyncio
import json

import httpx
import pytest
from fastapi.testclient import TestClient

from local_llm import download
from local_llm.admission import AdmissionControl, Overloaded, UserLimit
from local_llm.bench import Sample, ask, percentile, summarise
from local_llm.config import Settings
from local_llm.gateway import create_app
from local_llm.security import hash_key

AUTH = {"Authorization": "Bearer secret"}
URL = "/v1/chat/completions"
ASK = {"messages": [{"role": "user", "content": "hi"}]}
EVENTS = [
    {"choices": [{"delta": {"role": "assistant", "content": None}}]},
    {"choices": [{"delta": {"content": "Hel"}}]},
    {"choices": [{"delta": {"content": "lo"}}]},
    {"choices": [], "usage": {"completion_tokens": 2}},
]


class EventStream(httpx.AsyncByteStream):
    def __init__(self, events=EVENTS, delay=0.0, broken=False):
        self.events, self.delay, self.broken = events, delay, broken
        self.closed = False

    async def __aiter__(self):
        for event in self.events:
            await asyncio.sleep(self.delay)
            yield f"data: {json.dumps(event)}\n\n".encode()
        if self.broken:
            raise httpx.ReadError("internal address 10.0.0.1")
        yield b"data: [DONE]\n\n"

    async def aclose(self):
        self.closed = True


def make_app(engine, **overrides):
    settings = Settings(
        _env_file=None, api_key_hashes={"alice": hash_key("secret")}, engine_key="k", **overrides
    )
    return create_app(settings, httpx.MockTransport(engine))


def reply(**changes):
    body = {
        "id": "1",
        "object": "chat.completion",
        "created": 1,
        "choices": [{"message": {"role": "assistant", "content": "Hello"}}],
        "usage": {"completion_tokens": 2},
        "model": "C:/private/path.gguf",
    }
    return httpx.Response(200, json=body | changes)


def test_only_known_fields_reach_the_engine_and_output_is_capped():
    seen = []

    def engine(request):
        seen.append((request.headers["authorization"], json.loads(request.content)))
        return reply()

    with TestClient(make_app(engine, max_output_tokens=10)) as client:
        response = client.post(URL, json=ASK | {"max_tokens": 9999}, headers=AUTH)
        assert response.json()["choices"][0]["message"]["content"] == "Hello"
        assert "private" not in response.text
        assert client.post(URL, json=ASK | {"grammar": "x"}, headers=AUTH).status_code == 422
    assert len(seen) == 1
    assert seen[0][0] == "Bearer k"
    assert set(seen[0][1]) == {"messages", "max_tokens", "temperature", "stream"}
    assert seen[0][1]["max_tokens"] == 10


@pytest.mark.parametrize("headers", [{}, {"Authorization": "Bearer nope"}])
def test_a_valid_key_is_required(headers):
    with TestClient(make_app(lambda _: reply())) as client:
        assert client.post(URL, json=ASK, headers=headers).status_code == 401
        assert client.get("/metrics", headers=headers).status_code == 401


def test_an_engine_without_a_key_gets_no_auth_header():
    seen = []

    def engine(request):
        seen.append(request.headers)
        return reply()

    app = create_app(
        Settings(_env_file=None, api_key_hashes={"alice": hash_key("secret")}),
        httpx.MockTransport(engine),
    )
    with TestClient(app) as client:
        assert client.post(URL, json=ASK, headers=AUTH).status_code == 200
    assert "authorization" not in seen[0]


def test_size_limits():
    long = {"messages": [{"role": "user", "content": "x" * 200}]}
    with TestClient(make_app(lambda _: reply(), max_prompt_chars=100)) as client:
        assert client.post(URL, json=long, headers=AUTH).status_code == 422
        chunks = (b"x" * 40_000 for _ in range(3))
        assert client.post(URL, content=chunks, headers=AUTH).status_code == 413


def test_streaming_and_metrics():
    stream = EventStream()
    with TestClient(make_app(lambda _: httpx.Response(200, stream=stream))) as client:
        response = client.post(URL, json=ASK | {"stream": True}, headers=AUTH)
        assert response.text.count("data: ") == 5
        assert response.text.endswith("data: [DONE]\n\n")
        metrics = client.get("/metrics", headers=AUTH).text
    assert stream.closed
    assert "llm_output_tokens_total 2.0" in metrics
    assert "llm_first_token_seconds_count 1.0" in metrics
    assert 'llm_requests_total{outcome="ok"} 1.0' in metrics
    assert "llm_active 0.0" in metrics


@pytest.mark.parametrize(("engine_status", "status"), [(400, 400), (401, 502), (500, 502)])
@pytest.mark.parametrize("stream", [True, False])
def test_engine_errors_are_generic_and_free_the_slot(engine_status, status, stream):
    engine = [httpx.Response(engine_status, text="secret path")] * 3 + [reply()]
    with TestClient(make_app(lambda _: engine.pop(0), slots=1, max_queue=0)) as client:
        for _ in range(3):
            response = client.post(URL, json=ASK | {"stream": stream}, headers=AUTH)
            assert response.status_code == status
            assert "secret" not in response.text
        assert client.post(URL, json=ASK, headers=AUTH).status_code == 200


def test_broken_and_slow_streams_end_with_an_error_event():
    streams = [EventStream(broken=True), EventStream(delay=1)]
    app = make_app(lambda _: httpx.Response(200, stream=streams.pop(0)), request_timeout_s=0.3)
    with TestClient(app) as client:
        broken = client.post(URL, json=ASK | {"stream": True}, headers=AUTH).text
        assert "engine failed" in broken
        assert "10.0.0.1" not in broken
        assert "Timed out" in client.post(URL, json=ASK | {"stream": True}, headers=AUTH).text


def test_health_reports_the_engine():
    codes = [200, 503]
    with TestClient(make_app(lambda _: httpx.Response(codes.pop(0)))) as client:
        assert client.get("/healthz").status_code == 200
        assert client.get("/healthz").status_code == 503


async def test_disconnect_frees_the_slot_and_stops_the_engine():
    stream = EventStream(delay=0.05, events=EVENTS * 100)
    app = make_app(lambda _: httpx.Response(200, stream=stream), slots=1, max_queue=0)
    body = json.dumps(ASK | {"stream": True}).encode()
    received_text = asyncio.Event()
    incoming = [{"type": "http.request", "body": body, "more_body": False}]

    async def receive():
        if incoming:
            return incoming.pop()
        await received_text.wait()
        return {"type": "http.disconnect"}

    async def send(message):
        if message.get("body"):
            received_text.set()

    scope = {
        "type": "http",
        "asgi": {"version": "3.0", "spec_version": "2.3"},
        "http_version": "1.1",
        "method": "POST",
        "path": URL,
        "raw_path": URL.encode(),
        "query_string": b"",
        "headers": [(b"authorization", b"Bearer secret"), (b"content-type", b"application/json")],
    }
    await asyncio.wait_for(app(scope, receive, send), timeout=3)
    assert stream.closed
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app), base_url="http://t") as client:
        metrics = (await client.get("/metrics", headers=AUTH)).text
    assert "llm_active 0.0" in metrics
    assert 'outcome="cancelled"} 1.0' in metrics


async def test_admission_queues_in_order_then_sheds_load():
    control = AdmissionControl(slots=1, max_queue=2, max_per_user=1, timeout_s=5)
    order = []

    async def work(user):
        await control.acquire(user)
        order.append(user)
        await asyncio.sleep(0.01)
        control.release(user)

    tasks = [asyncio.create_task(work(user)) for user in "abc"]
    await asyncio.sleep(0)
    assert (control.active, control.waiting) == (1, 2)
    with pytest.raises(Overloaded):
        await control.acquire("d")
    with pytest.raises(UserLimit):
        await control.acquire("a")
    await asyncio.gather(*tasks)
    assert order == ["a", "b", "c"]
    assert (control.active, control.waiting) == (0, 0)


async def test_admission_recovers_from_timeouts_and_cancellation():
    control = AdmissionControl(slots=1, max_queue=5, max_per_user=1, timeout_s=0.05)
    await control.acquire("a")
    with pytest.raises(Overloaded):
        await control.acquire("b")
    waiter = asyncio.create_task(control.acquire("c"))
    await asyncio.sleep(0)
    waiter.cancel()
    await asyncio.gather(waiter, return_exceptions=True)
    assert control.waiting == 0
    control.release("a")
    for user in "abc":
        await control.acquire(user)
        control.release(user)


async def test_benchmark_measures_a_known_stream():
    def engine(_):
        return httpx.Response(200, stream=EventStream(delay=0.05))

    async with httpx.AsyncClient(
        transport=httpx.MockTransport(engine), base_url="http://t"
    ) as client:
        sample = await ask(client, 64)
    assert sample.tokens == 2
    assert 0.08 < sample.ttft_s < 0.25  # The role-only event must not count as text.
    assert 0.03 < sample.tpot_s < 0.15


def test_benchmark_summary():
    samples = [Sample(ttft_s=0.1, tpot_s=0.01, total_s=1, tokens=50)] * 4
    level = summarise(2, [*samples, Sample(error="503"), Sample(error="ReadError")], 2.0)
    assert (level.ok, level.rejected, level.failed) == (4, 1, 1)
    assert (level.tokens_per_s, level.ttft_p50_ms) == (100.0, 100.0)
    assert percentile([], 95) == 0
    assert percentile(range(101), 95) == 95


def test_download_rejects_a_bad_checksum(tmp_path, monkeypatch):
    source = tmp_path / "model.bin"
    source.write_bytes(b"tampered")
    monkeypatch.setattr(download, "RUNTIME_DIR", tmp_path / "runtime")
    artifact = download.Artifact(source.as_uri(), "0" * 64)
    with pytest.raises(RuntimeError, match="checksum"):
        download.fetch(artifact)
    assert list((tmp_path / "runtime").iterdir()) == []
