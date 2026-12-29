# Design

## High level

### Problem
A small GPU can run a language model, but an inference server on its own has no per-user access
control, and under load every request gets slower until all of them time out. This project puts a
thin gateway in front of llama.cpp and measures how the whole thing behaves as load grows.

```mermaid
flowchart LR
  C[Clients] -->|API key| G[Gateway<br/>auth, validation, admission control, metrics]
  G -->|loopback, private key| L[llama-server<br/>N slots, continuous batching]
  L --> GPU[(GPU)]
  B[Benchmark] --> G
```

### Key decisions
1. **llama.cpp, not vLLM.** It runs a 4-bit model in under 2 GB of VRAM on Windows, Linux or macOS.
   vLLM suits larger Linux GPUs; the gateway only needs an OpenAI-style endpoint, so it can be swapped.
2. **Bounded queue.** At most `slots` requests run and `max_queue` wait. Beyond that the gateway
   answers 503 at once: a fast "try later" is better than a slow timeout for everyone.
3. **Cancel on disconnect.** When a streaming client leaves, its slot is freed straight away.
4. **Measure at the client.** Latency is what the caller sees, queueing included.

### Threats
| Threat | Control |
|---|---|
| Use without permission | API keys stored as SHA-256 digests, compared in constant time |
| Bypassing the gateway | llama-server listens on loopback only and needs a random key made at each start |
| One user taking every slot | Per-user limit on requests in flight |
| Expensive requests | Caps on body size, message count, prompt length, output tokens and total time |
| Abusing engine options | Only listed fields are accepted and forwarded |
| Leaking prompts or internals | Prompts are never logged; engine errors are replaced with generic ones |
| Tampered downloads | Model and binary are pinned by version and SHA-256 |

## Low level

| Module | Responsibility |
|---|---|
| `config.py` | Settings from `LLM_*` variables |
| `admission.py` | Slots, bounded queue, per-user limit |
| `gateway.py` | Routes, streaming proxy, metrics |
| `security.py` | Key check, body-size limit |
| `serve.py` | Starts llama-server and the gateway, stops both |
| `bench.py` | Load generator and report |
| `download.py` | Fetches and verifies the model and engine |

| Endpoint | Auth | Purpose |
|---|---|---|
| `POST /v1/chat/completions` | yes | Chat, streaming or not |
| `GET /metrics` | yes | Prometheus metrics |
| `GET /healthz` | no | Gateway and engine health |

| Status | Meaning |
|---|---|
| 400 | Prompt does not fit the context window |
| 401 / 413 / 422 | Bad key / body too large / invalid request |
| 429 | This user has too many requests in flight |
| 502 / 504 | Engine failed / took too long |
| 503 | Queue full or queue wait too long; retry later |

### Benchmark method
- Closed loop: each simulated user sends the next request when the previous one ends.
- Every prompt starts differently, so the engine cannot reuse a cached prompt.
- One warm-up request is discarded.
- **TTFT**: request sent to first text. **TPOT**: average gap between later tokens.
  **Throughput**: output tokens of all users divided by wall time.

### Known limits
- One gateway process: the queue is held in memory.
- A non-streaming request keeps its slot until it finishes, even if the client leaves.
- TLS is expected to come from a reverse proxy.
