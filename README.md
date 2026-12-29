# local-llm-serving

Runs a language model on a small local GPU behind a secure gateway, and measures how it behaves as
load grows.

```mermaid
flowchart LR
  C[Clients] -->|API key| G[Gateway: auth, limits, queue, metrics] --> L[llama-server: N slots] --> GPU[(GPU)]
  B[llm-bench] --> G
```

## Results
Qwen2.5-0.5B-Instruct (Q4_K_M) on a laptop NVIDIA MX450 with 2 GB VRAM, llama.cpp b13759 (Vulkan),
Windows 11. Up to 64 output tokens, 7 seconds per level, queue of 16. GPU memory in use: about 0.8 GB.

**Four slots (requests share the GPU through continuous batching)**

| Users | Tokens/s | TTFT p50 | TTFT p95 | Time per later token | Served / turned away |
|---:|---:|---:|---:|---:|---:|
| 1 | 83 | 49 ms | 62 ms | 11 ms | 12 / 0 |
| 2 | 133 | 67 ms | 103 ms | 13 ms | 27 / 0 |
| 4 | 183 | 110 ms | 143 ms | 19 ms | 30 / 0 |
| 8 | 187 | 1,066 ms | 1,347 ms | 18 ms | 35 / 0 |
| 32 | 187 | 4,219 ms | 5,414 ms | 19 ms | 44 / 84 |

**One slot (requests run one at a time)**

| Users | Tokens/s | TTFT p50 | TTFT p95 | Time per later token | Served / turned away |
|---:|---:|---:|---:|---:|---:|
| 1 | 81 | 51 ms | 67 ms | 11 ms | 12 / 0 |
| 4 | 81 | 1,472 ms | 2,354 ms | 11 ms | 16 / 0 |
| 32 | 79 | 7,452 ms | 9,416 ms | 12 ms | 24 / 108 |

TTFT is the time to first text, measured by the client with queueing included.

**What this shows**
- Batching four requests gives about 2.3 times the throughput of one at a time. Each stream gets
  slower (19 ms per token instead of 11), which is still faster than people read.
- Past four users the GPU is full: throughput stays flat and only waiting time grows.
- At 32 users the bounded queue turns extra requests away at once with a 503. Accepted requests all
  finished; none failed.

**Read these with care.** Levels are short and samples small, so treat p95 as indicative. A second
run agreed within about 10% on throughput; raw data for both is in [results/](results/). In three
earlier runs, with under 0.3 GB of system RAM free, one level stalled for 8 to 16 seconds. It did not
recur in ten later runs with more memory free. The cause was not confirmed.

## Run it
Needs [uv](https://docs.astral.sh/uv/) and about 1 GB of GPU memory. The download is about 500 MB and
is checked against pinned SHA-256 hashes. On Linux and macOS, install llama.cpp yourself first.

```bash
uv sync
uv run llm-download
uv run python -m local_llm.security alice   # prints a key and a line for .env
uv run llm-serve
```

```bash
curl http://127.0.0.1:8000/v1/chat/completions \
  -H "Authorization: Bearer $KEY" -H "Content-Type: application/json" \
  -d '{"messages": [{"role": "user", "content": "Hello"}], "stream": true}'
```

If the machine has several GPUs, set `LLM_DEVICE` (list them with `llama-server --list-devices`).
Other settings are in [.env.example](.env.example).

## Benchmark it
```bash
export LLM_BENCH_KEY=$KEY
uv run llm-bench --users 1,2,4,8,32
```
Start the server with `LLM_MAX_PER_USER=100`, because the benchmark uses a single key.

## Test it
```bash
uv run pytest   # no GPU or model needed
```

## Docs
[Design (HLD and LLD)](docs/DESIGN.md) | [Changelog](CHANGELOG.md)

## Credits
Built by Vikash Sharma with the help of [Claude Code](https://claude.com/claude-code).
