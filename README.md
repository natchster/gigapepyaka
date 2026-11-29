# Why? Because why not?

The name **Gigapepyaka** comes from a simple truth: I really have no idea why anybody would need it. But it is still fun, and I’ll keep supporting and updating it in the future.

`giga-engine` is an experimental, local-only inference engine for **GigaChat4-37B-A4B** on Apple Silicon. The host engine is written in Rust, uses MLX through `mlx-rs`, and includes custom Metal experiments, grouped Q8 MoE execution, chunked prefill, and offline chat-template rendering.

The goal is a Splash-like local engine specialized for one model: explicit local weights, no automatic model downloads, direct generation, benchmarking, and a small OpenAI-compatible HTTP API. This is a systems-engineering project, not a general-purpose model framework.

## License and model sources

**GigaChat4-37B-A4B is not a commercially licensed model.** The checkpoint uses the *Noncommercial License for individuals 1.0*. Use is limited to permitted individual, personal, noncommercial purposes; commercial use, including commercial use of generated outputs, is prohibited. The license contains additional restrictions, including restrictions for organizations. Read the license supplied with the model before using, modifying, or redistributing it.

- [Original GigaChat4-37B-A4B model](https://huggingface.co/ai-sage/GigaChat4-37B-A4B)
- [GigaChat4-37B-A4B-MLX-Q8 version used by this project](https://huggingface.co/lesa80/GigaChat4-37B-A4B-MLX-Q8)

The engine code and model weights have separate licenses. No model weights are included in this repository.

## Requirements

- An Apple Silicon Mac with **64 GB RAM or more**. The Q8 checkpoint is approximately 41.3 GB before runtime state and caches; machines with less memory are not a supported target.
- macOS with Metal support.
- A full Xcode installation at `/Applications/Xcode.app`, not only Command Line Tools; the native build needs Xcode's Metal compiler.
- A current Rust toolchain.
- An existing local copy of the Q8 model directory. The engine does not download it for you.

**Verification scope:** only the current Apple M4 Pro/64 GB machine has been physically verified. Other Apple Silicon Macs with 64 GB or more must pass `giga doctor`, the release test suite, and real-model runtime checks; their kernel choices and performance need local calibration. Compatibility does not imply M4 Pro-level throughput.

## Build

```bash
export DEVELOPER_DIR=/Applications/Xcode.app/Contents/Developer
cargo build --release
```

The binary is produced at `target/release/giga`.

## Inspect a local model

```bash
export MODEL="$HOME/.lmstudio/models/lesa80/GigaChat4-37B-A4B-MLX-Q8"
export DEVELOPER_DIR=/Applications/Xcode.app/Contents/Developer

target/release/giga inspect --model-dir "$MODEL"
```

This validates the configuration, shard index, SafeTensors headers, tensor layouts, and Q8 triplets using only local files.

## Generate text

From token IDs:

```bash
target/release/giga generate \
  --model-dir "$MODEL" \
  --prompt-ids 1,12319,128000,128001,895,128000,37612,342,262,80938,3712,16,128001,558,24039,128000,128014,128015,127825 \
  --max-tokens 24
```

From text using the model's local tokenizer and chat template:

```bash
target/release/giga generate \
  --model-dir "$MODEL" \
  --prompt "Назови столицу России." \
  --reasoning false \
  --max-tokens 24
```

Useful options:

- `--prefill-chunk-size 256` controls prompt chunking.
- `--moe-backend gather-qmm` selects the default grouped Q8 implementation; `legacy` retains the original host-dispatch fallback.
- `--eos-token-id 2` controls normal EOS handling. Benchmarks can use an out-of-vocabulary value such as `4294967295` to force a fixed output length.

## Check hardware compatibility

```bash
DEVELOPER_DIR=/Applications/Xcode.app/Contents/Developer \
  target/release/giga doctor
```

`doctor` detects the Apple chip, architecture, physical memory, macOS version, Metal runtime support, and Metal compiler availability. It requires Apple Silicon, at least **64 GiB** of RAM, and working Metal support/tooling, and prints a machine-readable JSON report. It contains no M4 Pro-only chip allowlist. A failed required check produces a nonzero exit status.

## Benchmark local round trips

```bash
target/release/giga bench \
  --model-dir "$MODEL" \
  --prompt "Назови столицу России." \
  --samples 3 \
  --warmups 1 \
  --reasoning false \
  --max-tokens 64 \
  --eos-token-id 4294967295 \
  --prefill-chunk-size 256 \
  --moe-backend gather-qmm \
  --output bench-local.json
```

The model is loaded once. Every warmup and measured sample rerenders and retokenizes the real prompt, creates fresh generation state, and records the generated token IDs' SHA-256 hash (little-endian `u32`, matching the acceptance hash convention). Warmups are excluded from timing summaries, but their hashes are included in the repeatability check. `--output` is optional; without it, results are printed only. The command prints per-sample results and min/mean/max summaries for template rendering, tokenization, prefill/TTFT, decode time/TPS/TPOT, detokenization, full round-trip latency, and round-trip output TPS.

Metric boundaries:

- `ttft_seconds` is the current engine's `prefill_seconds`: prompt evaluation plus selection of the first greedy token, excluding template/tokenization. It is not a separately instrumented streaming timestamp.
- Decode covers the remaining `N-1` tokens, so decode TPS is `(output_tokens - 1) / decode_seconds`; TPOT is its per-step inverse. One-token outputs have no decode interval and report no TPOT.
- `round_trip_seconds` includes template rendering, tokenization, prefill, decode, and final detokenization. Model loading is reported separately and excluded. Round-trip output TPS uses all emitted output tokens divided by this latency.
- EOS can shorten a run. Use `--eos-token-id 4294967295` for fixed-length comparisons; do not compare TPS from different output counts without noting that difference.

## Run the local server

```bash
target/release/giga serve \
  --model local/gigachat \
  --model-dir "$MODEL" \
  --host 127.0.0.1 \
  --port 8000
```

`--model` is the logical API-visible name. `--model-dir` selects the local checkpoint. Both are required. Missing, moved, unsupported, or incompatible local files fail instead of triggering a download. One dedicated OS thread owns the non-Send MLX model and tokenizer and executes requests serially; Axum/Tokio are confined to the HTTP boundary.

The server binds to localhost by default. Its initial API surface includes health/readiness, model discovery, and OpenAI-compatible chat completions:

- `GET /health`
- `GET /ready`
- `GET /v1/models`
- `GET /v1/models/{id}`
- `POST /v1/chat/completions`

Example:

```bash
curl http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "local/gigachat",
    "messages": [{"role": "user", "content": "Назови столицу России."}],
    "chat_template_kwargs": {"reasoning": false},
    "max_tokens": 24,
    "stream": false
  }'
```

Text multi-turn history and tool definitions/results are rendered by the model's local chat template. `max_tokens` and `max_completion_tokens` are equivalent, `stream: true` emits incremental `chat.completion.chunk` SSE records followed by `[DONE]`, and responses include token usage and `stop`, `length`, or `tool_calls` finish reasons. `chat_template_kwargs.reasoning`, `chat_template_kwargs.enable_thinking`, and `reasoning_effort: "none"` control reasoning; generated think text is returned separately as `reasoning_content`.

Generation is greedy. Explicit nonzero sampling settings (for example, `temperature` other than zero) are rejected rather than ignored. GCML function calls are converted to OpenAI `tool_calls`, including JSON-typed parameters. Streaming tool calls are buffered until their complete GCML block is available; ordinary content and reasoning stream incrementally. Malformed or incomplete GCML is returned as raw content rather than crashing the server. Only text content is supported, and requests are processed one at a time by the model worker.

Non-streaming responses also include the local extensions `giga_timing` and `giga_output_sha256`. The former reports actual template, tokenization, prefill/TTFT, decode, detokenization, and total worker time; the latter hashes the generated token IDs. Server decode includes incremental detokenization, output parsing, and event-queue backpressure, so it is not directly interchangeable with `giga bench` decode time.

With the server running separately, measure real HTTP requests:

```bash
target/release/giga bench-http \
  --url http://127.0.0.1:8000/v1/chat/completions \
  --model local/gigachat \
  --prompt "Назови столицу России." \
  --samples 3 \
  --warmups 1 \
  --reasoning false \
  --max-tokens 64 \
  --output bench-http.json
```

This path performs actual TCP HTTP/1.1 requests and never substitutes direct-generation timings for network measurements. It separately reports client-observed round-trip latency/output TPS, worker time, and their difference as client overhead (including connection, HTTP handling, queueing, serialization, and response transfer). The server controls its own prefill chunk, EOS, and MoE settings. Only plain `http://` endpoints and non-streaming responses are currently supported; HTTPS can be added through a TLS-capable client without changing the worker/client metric boundary.

## Tests

```bash
DEVELOPER_DIR=/Applications/Xcode.app/Contents/Developer cargo test --release --all-targets
```

The suite covers local package validation, malformed SafeTensors, packed Q8 arithmetic, model operations, recurrent/attention state, grouped MoE, chunk boundaries, Unicode tokenizer text round-trips, multi-turn chat templates, synthetic hardware compatibility profiles, benchmark aggregation/HTTP parsing, and end-to-end output comparisons. Some tokenizer/integration fixtures require the local model; set `GIGACHAT_MODEL_DIR` if it is stored elsewhere.

## Current benchmark against the original Python implementation

The new round-trip harness was run on the physically verified M4 Pro/64 GB, macOS 27.0, grouped Q8 backend, 256-token prefill chunks, the instant Russian prompt (19 tokens), 64 output tokens, and EOS disabled. Model load took 8.220872 s. After one warmup, three measured rounds produced these min/mean/max results:

| Metric | Min | Mean | Max |
|---|---:|---:|---:|
| TTFT / prefill, s | 0.186144 | 0.189259 | 0.191977 |
| Decode, tok/s | 33.730363 | 34.263230 | 34.640001 |
| Decode TPOT, ms | 28.868 | 29.190 | 29.647 |
| Full local round-trip, s | 2.008048 | 2.031125 | 2.060344 |
| Round-trip output, tok/s | 31.062780 | 31.513245 | 31.871743 |

Mean template rendering, tokenization, and final detokenization were 0.000069 s, 0.000064 s, and 0.000030 s respectively. The warmup and all samples produced identical token IDs with SHA-256 `dd322fb8503d986c15c7636d6e4cb7d977f2fd341855401887b4d6d8c7fa091d`. This establishes exact repeatability for this prompt, not universal numerical stability or a controlled cross-implementation comparison. Power, thermal, and detailed background-load state were not captured.

Earlier local spot checks used the same Q8 model, prompt, output length, greedy decoding, and little-endian-`u32` hash. All implementations produced the same output IDs.

| Implementation | Run conditions | Prefill, s | Decode tok/s |
|---|---|---:|---:|
| Original lesa80 Python | Cold/first run | 3.074 | 11.94 |
| Original lesa80 Python | Warm/second run in the same process | 0.793 | 25.43 |
| Gigapepyaka Rust, grouped Q8 | Latest fixed-length spot check | 8.167 | 34.82 |

These are diagnostic spot checks, not a controlled performance certification. Rust prefill includes shape-dependent kernel setup/JIT effects, the implementations were not run in a fully quiet interleaved harness for this table, and substantial system contention has been observed. Do not claim Qwen parity or universal prefill speedups from these numbers. The grouped Rust result did demonstrate exact output agreement and a clear decode improvement over the original Python checks.

**Maintenance note for agents:** update this benchmark section after every performance-affecting change. Use identical prompt IDs, output lengths, model artifacts, and metric definitions on both sides; report warm-up, cache, load, and power conditions; and replace these spot checks with interleaved repeated results when a reliable harness is available.

## Project status and performance

The engine can run the real Q8 checkpoint locally and reproduces the reference token IDs for the documented Russian instant-mode prompt. Grouped Q8 expert execution removes per-layer host routing reads, and chunked prefill replaces the simplest token-only path.

Performance work is not finished. Qwen parity and stable long-context performance remain open goals. Batched operations can change reduction order and, for some prompts, generated tokens. Experimental kernels may be present but disabled by default. Read `PLAN.md` for the technical roadmap, measurement contract, numerical-oracle strategy, and remaining work.
