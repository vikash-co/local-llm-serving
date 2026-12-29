# Changelog

Format: [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [Unreleased]

### Phase 0 - Design (2026-12-28)
- Added high-level and low-level design, with a threat model.
- Added pinned, checksum-verified downloads of the model and engine.

### Phase 1 - Gateway (2026-12-29)
- Added API keys, request limits, a bounded queue, per-user limits, streaming and Prometheus metrics.
- Added slot release when a streaming client disconnects.

### Phase 2 - Serving and benchmark (2026-12-29)
- Added `llm-serve`, which runs the engine and gateway together and warms the model up first.
- Added `llm-bench`, a closed-loop load test.
- Fixed clean-up being skipped after a stop signal, which could leave llama-server running.
- Fixed every request failing when no engine key was set.

### Phase 3 - Results and delivery (2026-12-29)
- Added measured results for one and four slots, CI and README.

### Known gaps
- An 8 to 16 second stall appeared in three early runs under very low free RAM. It has not recurred
  and its cause is not confirmed.
- If the gateway process is killed by force, llama-server keeps running and must be stopped by hand.
- `llm-serve` has been run on Windows only.
