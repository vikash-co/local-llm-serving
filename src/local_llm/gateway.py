"""OpenAI-style chat gateway in front of llama-server."""

import asyncio
import json
import logging
import time
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from typing import Annotated, Any, Literal

import httpx
from fastapi import Depends, FastAPI, HTTPException
from fastapi.responses import JSONResponse, Response, StreamingResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from prometheus_client import CollectorRegistry, Counter, Gauge, Histogram, generate_latest
from pydantic import BaseModel, ConfigDict, Field
from starlette.types import Receive, Scope, Send

from .admission import AdmissionControl, Overloaded, UserLimit
from .config import Settings
from .security import BodyLimit, find_user

logger = logging.getLogger(__name__)

_LATENCY_BUCKETS = (0.05, 0.1, 0.2, 0.5, 1, 2, 5, 10, 30, 60)


class ChatMessage(BaseModel):
    model_config = ConfigDict(extra="forbid")
    role: Literal["system", "user", "assistant"]
    content: str = Field(min_length=1)


class ChatRequest(BaseModel):
    """The only fields that can reach the engine."""

    model_config = ConfigDict(extra="forbid")
    messages: list[ChatMessage] = Field(min_length=1, max_length=50)
    max_tokens: int = Field(default=256, ge=1)
    temperature: float = Field(default=0.7, ge=0, le=2)
    stream: bool = False


class Metrics:
    def __init__(self, admission: AdmissionControl) -> None:
        self.registry = CollectorRegistry()
        self.requests = Counter(
            "llm_requests", "Finished requests", ["outcome"], registry=self.registry
        )
        self.tokens = Counter("llm_output_tokens", "Generated tokens", registry=self.registry)
        self.queue_wait = self._histogram("llm_queue_wait_seconds", "Wait for a slot")
        self.first_token = self._histogram(
            "llm_first_token_seconds", "Arrival to first text, streaming only"
        )
        self.duration = self._histogram("llm_request_seconds", "Arrival to completion")
        Gauge("llm_active", "Running requests", registry=self.registry).set_function(
            lambda: admission.active
        )
        Gauge("llm_waiting", "Queued requests", registry=self.registry).set_function(
            lambda: admission.waiting
        )

    def _histogram(self, name: str, text: str) -> Histogram:
        return Histogram(name, text, buckets=_LATENCY_BUCKETS, registry=self.registry)


class _CleanStream(StreamingResponse):
    """Runs ``cleanup`` even if the client leaves before the body starts.

    A generator's own ``finally`` would not run in that case, and the slot would leak.
    """

    def __init__(self, body: AsyncIterator[bytes], cleanup: Callable[[], None]) -> None:
        super().__init__(
            body, media_type="text/event-stream", headers={"Cache-Control": "no-store"}
        )
        self._cleanup = cleanup

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        try:
            await super().__call__(scope, receive, send)
        finally:
            self._cleanup()


def create_app(
    settings: Settings | None = None, transport: httpx.AsyncBaseTransport | None = None
) -> FastAPI:
    config = settings or Settings()
    admission = AdmissionControl(
        config.slots, config.max_queue, config.max_per_user, config.queue_timeout_s
    )
    metrics = Metrics(admission)
    bearer = HTTPBearer(auto_error=False)
    engine_key = config.engine_key.get_secret_value()
    engine = httpx.AsyncClient(
        base_url=config.engine_url,
        headers={"Authorization": f"Bearer {engine_key}"} if engine_key else None,
        timeout=httpx.Timeout(config.request_timeout_s, connect=5),
        transport=transport,
        trust_env=False,  # The engine is on loopback; never route prompts through a proxy.
    )

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        if not config.api_key_hashes:
            logger.warning("no API keys configured; every request will be rejected")
        async with engine:
            yield

    app = FastAPI(
        title="Local LLM gateway",
        lifespan=lifespan,
        docs_url=None,
        redoc_url=None,
        openapi_url=None,
    )
    app.add_middleware(BodyLimit, max_bytes=config.max_body_bytes)

    async def current_user(
        credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(bearer)],
    ) -> str:
        user = find_user(config.api_key_hashes, credentials.credentials) if credentials else None
        if user is None:
            raise HTTPException(401, "Invalid API key", {"WWW-Authenticate": "Bearer"})
        return user

    User = Annotated[str, Depends(current_user)]

    async def open_engine(body: dict[str, Any]) -> httpx.Response:
        request = engine.build_request("POST", "/v1/chat/completions", json=body)
        response = await engine.send(request, stream=True)
        if response.status_code != 200:
            await response.aclose()
            logger.error("engine_error status=%s", response.status_code)
            if response.status_code == 400:
                raise HTTPException(400, "The prompt does not fit the context window")
            raise HTTPException(502, "The model engine failed")
        return response

    async def relay(
        response: httpx.Response, started: float, deadline: float, outcome: list[str]
    ) -> AsyncIterator[bytes]:
        """Forward server-sent events unchanged while timing the first one that has text."""
        seen_text = False
        try:
            async with asyncio.timeout_at(deadline):
                async for line in response.aiter_lines():
                    if not line.startswith("data: "):
                        continue
                    if line != "data: [DONE]":
                        event = json.loads(line[6:])
                        if not seen_text and _has_text(event):
                            seen_text = True
                            metrics.first_token.observe(time.monotonic() - started)
                        if event.get("usage"):
                            metrics.tokens.inc(event["usage"]["completion_tokens"])
                    yield f"{line}\n\n".encode()
            outcome[0] = "ok"
        except TimeoutError:
            outcome[0] = "timeout"
            yield b'data: {"error": {"message": "Timed out"}}\n\n'
        except (httpx.HTTPError, ValueError) as error:
            outcome[0] = "engine_error"
            logger.error("engine_stream_failed type=%s", type(error).__name__)
            yield b'data: {"error": {"message": "The model engine failed"}}\n\n'
        finally:
            await response.aclose()  # Tells llama-server to stop generating.

    @app.post("/v1/chat/completions")
    async def chat(body: ChatRequest, user: User) -> Response:
        if sum(len(m.content) for m in body.messages) > config.max_prompt_chars:
            raise HTTPException(422, f"Prompt is over {config.max_prompt_chars} characters")
        started = time.monotonic()
        try:
            await admission.acquire(user)
        except UserLimit:
            metrics.requests.labels("user_limit").inc()
            raise HTTPException(429, "Too many requests in flight", {"Retry-After": "1"}) from None
        except Overloaded:
            metrics.requests.labels("overloaded").inc()
            raise HTTPException(503, "Busy, try again shortly", {"Retry-After": "5"}) from None
        metrics.queue_wait.observe(time.monotonic() - started)

        # "cancelled" stands unless a later step replaces it.
        outcome = ["cancelled"]

        def finish() -> None:
            admission.release(user)
            metrics.requests.labels(outcome[0]).inc()
            metrics.duration.observe(time.monotonic() - started)

        payload = body.model_dump()
        payload["max_tokens"] = min(body.max_tokens, config.max_output_tokens)
        if body.stream:
            payload["stream_options"] = {"include_usage": True}
        deadline = asyncio.get_running_loop().time() + config.request_timeout_s
        handed_over = False
        try:
            async with asyncio.timeout_at(deadline):
                response = await open_engine(payload)
                if body.stream:
                    stream = _CleanStream(relay(response, started, deadline, outcome), finish)
                    handed_over = True
                    return stream
                try:
                    data = json.loads(await response.aread())
                finally:
                    await response.aclose()
            metrics.tokens.inc(data["usage"]["completion_tokens"])
            outcome[0] = "ok"
            return JSONResponse(
                {key: data[key] for key in ("id", "object", "created", "choices", "usage")}
            )
        except HTTPException as error:
            outcome[0] = "rejected" if error.status_code == 400 else "engine_error"
            raise
        except (TimeoutError, httpx.TimeoutException):
            outcome[0] = "timeout"
            raise HTTPException(504, "The model took too long") from None
        except (httpx.HTTPError, ValueError, KeyError) as error:
            outcome[0] = "engine_error"
            logger.error("engine_failed type=%s", type(error).__name__)
            raise HTTPException(502, "The model engine failed") from None
        finally:
            if not handed_over:
                finish()

    @app.get("/metrics")
    async def read_metrics(_: User) -> Response:
        return Response(generate_latest(metrics.registry), media_type="text/plain; version=0.0.4")

    @app.get("/healthz")
    async def healthz() -> JSONResponse:
        try:
            ready = (await engine.get("/health", timeout=2)).status_code == 200
        except httpx.HTTPError:
            ready = False
        return JSONResponse({"engine": "ready" if ready else "down"}, 200 if ready else 503)

    return app


def _has_text(event: dict[str, Any]) -> bool:
    choices = event.get("choices") or [{}]
    return bool(choices[0].get("delta", {}).get("content"))
