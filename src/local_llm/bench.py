"""Closed-loop load test for the gateway: ``llm-bench --users 1,4,8``."""

import argparse
import asyncio
import json
import os
import statistics
import sys
import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from itertools import count
from pathlib import Path

import httpx

TOPICS = ("a lighthouse", "a night train", "a chess club", "a desert market", "a repair shop")
_unique = count()


@dataclass(frozen=True, slots=True)
class Sample:
    """One request. ``error`` is empty on success."""

    error: str = ""
    ttft_s: float = 0
    tpot_s: float = 0
    total_s: float = 0
    tokens: int = 0


@dataclass(frozen=True, slots=True)
class Level:
    users: int
    ok: int
    rejected: int
    failed: int
    tokens_per_s: float
    ttft_p50_ms: float
    ttft_p95_ms: float
    tpot_p50_ms: float
    total_p50_ms: float
    total_p95_ms: float


def percentile(values: Sequence[float], percent: int) -> float:
    if len(values) < 2:
        return values[0] if values else 0.0
    return statistics.quantiles(values, n=100, method="inclusive")[percent - 1]


def summarise(users: int, samples: Sequence[Sample], elapsed_s: float) -> Level:
    good = [s for s in samples if not s.error]

    def ms(field: str, percent: int) -> float:
        return round(percentile([getattr(s, field) for s in good], percent) * 1000, 1)

    rejected = sum(s.error in ("429", "503") for s in samples)
    return Level(
        users=users,
        ok=len(good),
        rejected=rejected,
        failed=len(samples) - len(good) - rejected,
        tokens_per_s=round(sum(s.tokens for s in good) / elapsed_s, 1),
        ttft_p50_ms=ms("ttft_s", 50),
        ttft_p95_ms=ms("ttft_s", 95),
        tpot_p50_ms=ms("tpot_s", 50),
        total_p50_ms=ms("total_s", 50),
        total_p95_ms=ms("total_s", 95),
    )


async def ask(client: httpx.AsyncClient, max_tokens: int) -> Sample:
    number = next(_unique)
    # A different start each time prevents prompt-cache hits.
    prompt = f"Story {number}: write a long, detailed story about {TOPICS[number % len(TOPICS)]}."
    body = {
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "stream": True,
    }
    started = time.perf_counter()
    first = last = 0.0
    tokens = 0
    try:
        async with client.stream("POST", "/v1/chat/completions", json=body) as response:
            if response.status_code != 200:
                return Sample(error=str(response.status_code))
            async for line in response.aiter_lines():
                if not line.startswith("data: ") or line == "data: [DONE]":
                    continue
                event = json.loads(line[6:])
                if "error" in event:
                    return Sample(error="stream")
                if event.get("usage"):
                    tokens = event["usage"]["completion_tokens"]
                choices = event.get("choices") or [{}]
                if choices[0].get("delta", {}).get("content"):
                    last = time.perf_counter()
                    first = first or last
    except httpx.HTTPError as error:
        return Sample(error=type(error).__name__)
    if not first or not tokens:
        return Sample(error="empty")
    return Sample(
        ttft_s=first - started,
        tpot_s=(last - first) / max(tokens - 1, 1),
        total_s=last - started,
        tokens=tokens,
    )


async def run_level(
    client: httpx.AsyncClient, users: int, seconds: float, max_tokens: int
) -> Level:
    samples: list[Sample] = []
    started = time.perf_counter()

    async def user() -> None:
        while time.perf_counter() - started < seconds:
            sample = await ask(client, max_tokens)
            samples.append(sample)
            if sample.error:
                await asyncio.sleep(1)  # A well-behaved client backs off.

    await asyncio.gather(*(user() for _ in range(users)))
    return summarise(users, samples, time.perf_counter() - started)


def to_markdown(levels: Sequence[Level]) -> str:
    lines = [
        "| Users | OK | Rejected | Failed | Tokens/s | TTFT p50 | TTFT p95 | TPOT p50 "
        "| Total p50 | Total p95 |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    lines += [
        f"| {v.users} | {v.ok} | {v.rejected} | {v.failed} | {v.tokens_per_s} "
        f"| {v.ttft_p50_ms:.0f} ms | {v.ttft_p95_ms:.0f} ms | {v.tpot_p50_ms:.1f} ms "
        f"| {v.total_p50_ms:.0f} ms | {v.total_p95_ms:.0f} ms |"
        for v in levels
    ]
    return "\n".join(lines)


async def run(url: str, key: str, users: list[int], seconds: float, tokens: int) -> list[Level]:
    async with httpx.AsyncClient(
        base_url=url,
        headers={"Authorization": f"Bearer {key}"},
        timeout=120,
        limits=httpx.Limits(max_connections=None),
        trust_env=False,
    ) as client:
        warm_up = await ask(client, tokens)
        if warm_up.error:
            sys.exit(f"Warm-up request failed: {warm_up.error}")
        return [await run_level(client, n, seconds, tokens) for n in users]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--users", default="1,2,4,8", help="comma-separated load levels")
    parser.add_argument("--seconds", type=float, default=10, help="duration of each level")
    parser.add_argument("--max-tokens", type=int, default=64)
    parser.add_argument("--json", type=Path, help="also write results to this file")
    options = parser.parse_args()
    key = os.environ.get("LLM_BENCH_KEY") or sys.exit("Set LLM_BENCH_KEY to a gateway API key.")
    users = [int(n) for n in options.users.split(",")]
    levels = asyncio.run(run(options.url, key, users, options.seconds, options.max_tokens))
    print(to_markdown(levels))
    if options.json:
        options.json.write_text(json.dumps([asdict(v) for v in levels], indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
