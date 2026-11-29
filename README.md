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

- `--prefill-chunk-size 1024` controls prompt chunking; 1024 is the measured default on the verified M4 Pro.
- `--moe-backend gather-qmm` selects the default grouped Q8 implementation; `legacy` retains the original host-dispatch fallback.
- Prefill uses the fused GPU-resident DeltaNet recurrence, sorted grouped Q8 experts, and a fused sorted routed reduction by default. `GIGA_GDN_PREFILL=legacy` and `GIGA_MOE_PREFILL=unsorted` select the original prefill fallbacks. `GIGA_MOE_Q8=mlx` bypasses the custom sorted Q8 tiles and retains stock MLX `gather_qmm` for every sorted shape. `GIGA_MOE_Q8_PAIR=separate` disables medium-occupancy gate/up co-scheduling while retaining the independent custom kernels.
- `GIGA_MOE_Q8_SWIGLU=fused` opts into gate/up plus clipped-SwiGLU fusion; `GIGA_MOE_Q8_SWIGLU=whole` opts into persistent whole-expert gate/up/SwiGLU/down execution. Neither is default because neither improved the stable 1K result. Unset the variable for the `50067b4` behavior.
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
  --prefill-chunk-size 1024 \
  --moe-backend gather-qmm \
  --output bench-local.json
```

For exact-length raw-token comparisons, replace `--prompt ...` with `--prompt-tokens 1024 --prompt-seed 0`. This generates SplitMix64 IDs modulo the vocabulary size, bypasses the chat template, and uses the same IDs for every run. `--reasoning` has no effect in this mode. Use a separate process with `--warmups 0 --samples 1` for cold first-touch/JIT, and multiple warmups/samples in another process for warm measurements.

The model is loaded once. Text-prompt warmups and samples rerender and retokenize the prompt; deterministic prompts regenerate the same raw IDs. Every run creates fresh generation state and records the generated token IDs' SHA-256 hash (little-endian `u32`, matching the acceptance hash convention). Warmups are excluded from timing summaries, but their hashes are included in the repeatability check. `--output` is optional; without it, results are printed only. The command prints per-sample results and min/mean/max summaries for template rendering, tokenization/deterministic-ID generation, prefill/TTFT, decode time/TPS/TPOT, detokenization, full round-trip latency, and round-trip output TPS.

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

## Current local benchmark

The current engine and its clean `6ca3b41` baseline were measured separately on the physically verified M4 Pro/64 GB, macOS 27.0, AC power, grouped Q8 backend, 1024-token prefill chunks, the instant Russian prompt (19 tokens), 64 output tokens, and EOS disabled. Each process used one warmup and three samples. No thermal warnings were recorded; heavily contended exploratory runs were excluded rather than reported as performance results.

| Metric | Baseline mean | Current min | Current mean | Current max |
|---|---:|---:|---:|---:|
| TTFT / prefill, s | 0.181157 | 0.099713 | 0.099994 | 0.100548 |
| Decode, tok/s | 35.460355 | 43.440769 | 43.457576 | 43.469736 |
| Decode TPOT, ms | 28.201 | 23.005 | 23.011 | 23.020 |
| Full local round-trip, s | 1.960381 | 1.551914 | 1.552393 | 1.552801 |
| Round-trip output, tok/s | 32.646798 | 41.215830 | 41.226681 | 41.239387 |

Current model load took 8.383027 s. Mean template rendering, tokenization, and final detokenization were 0.000064 s, 0.000052 s, and 0.000019 s respectively. The warmup and all samples produced identical token IDs with little-endian-`u32` SHA-256 `dd322fb8503d986c15c7636d6e4cb7d977f2fd341855401887b4d6d8c7fa091d`. Early-EOS generation separately returned `[9375,10383,2356,3712,783,21900,16]` with `stopped_on_eos: true`.

This is a 22.7% decode improvement over `6ca3b41`, but the >=54 tok/s target is not achieved. The retained changes cache MLX-compiled SiLU, compile dense GatedNorm and Q8 MLP graphs once per inference thread, compile grouped clipped SwiGLU, jointly evaluate greedy validation/argmax, skip the monotonic soft cap during decode selection, and submit one decode step ahead asynchronously. Grouped MoE and chunked prefill behavior remain intact; the new fused prefill recurrence preserves the golden hash through explicit non-fused FP32 rounding and legacy-compatible reduction order. Custom GatedNorm Metal fusion, extra residual/GDN decode fusion, fast MLA attention, shared RoPE tables, and router preconversion were not retained because they were slower or changed the golden output.

The local artifacts were pinned by SHA-256: config `2c1afd344313d1517a198ac92190270fc0314cf246f6cb4ed9268c9fef9fb774`, weight index `77afa5df0f6b0b9d8a04985e1ee466c4c93e6bf9aa6fa71d4c0b751fa927303d`, per-shard weight-hash manifest `dc5b9137689161af8f6a376fc235fae75c59a51af1598e8490cd6a663c9780c3`, tokenizer `359786e8a6ef4574d560d34c870ebb129120a0353b4ddd3960c36a50808d72f3`, and chat template `3446d26c36c28cc5af809c109d9764669c381c63ab5d84acafb55702ce65c5ef`.

These are exact-prompt local measurements, not universal numerical stability, a controlled Python comparison, or proof of Qwen parity. Full output IDs and per-sample metrics are emitted by `giga bench --output ...`.

**Maintenance note for agents:** update this benchmark section after every performance-affecting change. Use identical prompt IDs, output lengths, model artifacts, and metric definitions on both sides; report warm-up, cache, load, and power conditions; and use interleaved repeated results when a reliable harness is available.

## Current prefill benchmark

The clean `f7b2a41` baseline, clean `2a21969` predecessor, and current working tree were measured on the same M4 Pro/64 GB, macOS 27.0, AC power (`powermode 2`). Runs used deterministic SplitMix64 seed-zero prompt IDs, one output token, EOS disabled, grouped Q8, and no concurrent GPU benchmark. Baseline chunks were 256 tokens; the final default is 1024. Cold rows are separate processes with no warmup. Final warm rows use two warmups, fresh state, and one model load, with three samples at 128/512 and five at 1024. Means include every sample in the reported series.

| Prompt tokens | `f7b2a41` warm tok/s | `2a21969` warm tok/s | Final warm TTFT, s | Final warm tok/s | Final cold TTFT, s | Final cold tok/s |
|---|---:|---:|---:|---:|---:|---:|
| 128 | 111.309 | 327.760 | 0.392680 | 326.098 | 4.028515 | 31.773 |
| 512 | 101.322 | 461.722 | 1.026003 | 499.196 | 4.246934 | 120.558 |
| 1024 | 87.707 | 496.510 | 2.019016 | 507.344 | 5.082863 | 201.461 |

Final warm TTFT ranges were 0.387021–0.403963, 1.010689–1.053041, and 1.980224–2.073013 s; their coefficients of variation were 2.49%, 2.29%, and 2.03%. A separate final three-sample 1K repetition included a 2.890986 s outlier (2.330444 s and 451.048 tok/s means), so these runs do not certify stable worst-case latency. The 1K five-sample mean is 2.2% above `2a21969`, but a same-session predecessor run also reached 505.777 tok/s; the retained high-occupancy path is therefore best described as unchanged within run variability. The 512 paired path improves 8.1% over `2a21969`. A same-conditions stock-MLX 1K fallback previously measured 372.395 tok/s.

Final warm round trips took 0.392754/1.026098/2.019216 s at 128/512/1024, or 2.547161/0.974903/0.495404 output tok/s for one-token outputs. Cold round trips took 4.028673/4.247103/5.083038 s (0.248221/0.235455/0.196733 output tok/s). Deterministic-ID generation means were 0.000000264/0.000000597/0.000001450 s warm; final detokenization means were 0.000003069/0.000002667/0.000003633 s. Template time is zero for raw IDs, and one-token outputs have no decode interval. Every warmup and sample in each reported series had one unique hash: `5653b3656068ba074f4eae29ba047cd32645ede1d02fd183a792e70d9d6a4e61` (128), `b3e0adaf40f19d19ae5846a499ef09653350f3f359d52424cec547a12789b1fe` (512), and `cec7aba2ed1822cf4974c4e09f55d51cbac00d11873c3dba12d74d7b8899f78b` (1024).

Final model loads took 8.266523/8.287584/8.300835 s for the warm 128/512/1024 processes; cold-process loads took 8.293654/8.298936/8.498921 s. Peak memory was not remeasured in this milestone. The custom kernels retain Q8 weights without a BF16 model duplicate. Model loading and first-touch/JIT are distinct from warm steady-state execution.

The previously recorded original lesa80 `Decoder` (`generate.py` SHA-256 `5f4769a22ebc3d5756e613af313f1e855674ad027c8da87b5261777ebaf80ebe`), using Python 3.12.11 and MLX 0.32.4, processed the same IDs token by token. Its warm mean TTFT was 4.734515/22.060637/139.275982 s (27.047/23.251/7.356 tok/s). Separate-process Python cold TTFT was 8.961881/23.735982/88.517949 s (14.283/21.571/11.568 tok/s), with lazy initialization around 0.094–0.096 s. That initialization is not comparable to Rust's eager grouped-weight packing; first-touch is in Python's cold prefill. Current Rust warm throughput is 12.12×/19.86×/67.50× those Python means at 128/512/1024. Rust and Python produced the same first token and hash at every length: `5653b365…e61` (128), `b3e0adaf…1fe` (512), and `cec7aba2…78b` (1024). The Python measurements were not rerun in this milestone; the current default Python interpreter lacks MLX.

The 1K chunk sweep, using fused DeltaNet and sorted Q8 before the routed-reduction fusion, selected 1024 with two warmups and three samples:

| Chunk | 64 | 128 | 256 | 512 | 1024 |
|---|---:|---:|---:|---:|---:|
| Warm prefill tok/s | 260.262 | 325.610 | 351.063 | 333.630 | 365.029 |

Every chunk produced the same 1K output hash. The fused GigaChat-sized synthetic test matches legacy output and final recurrent state bitwise from a nonzero prefix, and the real 64-token output retains `dd322fb8503d986c15c7636d6e4cb7d977f2fd341855401887b4d6d8c7fa091d`. The sorted MoE path now uses a custom Metal reduction that reads expert-sorted rows through the inverse permutation, caches eight indices/weights per token in threadgroup memory, preserves sequential FP32 product/sum rounding, and writes BF16 directly. Synthetic tests match the original restore/multiply/sum path bitwise, including extreme routing policies; decode, legacy routing, and unsorted prefill retain their existing paths.

At sorted occupancy of at least eight rows per expert, a custom grouped-Q8 Metal kernel replaces stock `gather_qmm`. It finds expert ranges with on-device binary search, gathers BF16 activations without host synchronization, dequantizes BF16 scales/biases into BF16 tiles, and accumulates with FP32 simdgroup matrices. BM=32/BN=64/BK=32 serves medium occupancy; BM=64 is selected at 32 or more rows per expert and loops correctly when an expert has more than 64 rows. At medium occupancy only, gate/up use one co-scheduled launch with two grid slices and independent outputs; their arithmetic is identical to the separate kernels. High-occupancy 1K projections remain separate because pairing them regressed. Lower occupancy remains on stock MLX, avoiding the measured 128-token regression. Routing, sorted expert reduction, recurrent kernels, decode, and unsorted prefill are unchanged. `GIGA_MOE_Q8=mlx` is the full sorted-QMM fallback; `GIGA_MOE_Q8_PAIR=separate` retains independent custom gate/up launches at every shape.

Both tile sizes pass direct stock-MLX comparisons for every row count 1–130, forced single-expert tails around 64/128, empty experts, partial N tiles, one to three Q8 groups, and gathered/direct activations. The actual GigaChat gate/up shape `[192,768,2560]` and down shape `[192,2560,768]` pass with 8,192 sorted pairs. Paired gate/up outputs match independent custom projections bitwise on small mixed-expert inputs and at the GigaChat gate/up shape with 4,096 sorted pairs and distinct projection weights. Q8 rounding relative to stock MLX is not bitwise: direct tests require finite outputs within `1 + 5%|expected|` on small shapes and `4 + 5%|expected|` on GigaChat shapes. All measured real first-token hashes and the 64-token golden hash nevertheless match. These checks do not establish universal numerical stability.

A separate large-M experiment temporarily dequantized each active projection to BF16, including grouped experts, without retaining a BF16 model. It was memory-safe but slower: 264.441 tok/s and 3.872321 s at 1K, with a 46.40 GB peak footprint versus 43.41 GB for pre-reduction Q8. Packing gate/up into one stock grouped QMM was exact but slower at 360.405 tok/s; fusing the shared-expert add was exact but showed no repeatable gain. An isolated Metal-4/NAX build also preserved the hash but was unstable and no faster at best (368.012 tok/s). These losing paths were removed, and normal build/deployment settings are unchanged. In the custom-kernel sweep, BK=64 reached 493.792 tok/s and BN=128 reached 425.244 tok/s at 1K; conditional skipping of empty row fragments was also slower. They were removed in favor of BN=64/BK=32.

The new sweep found BM=32 and BM=64 effectively tied at 504.232/504.500 tok/s in their initial 1K series, while BM=96/128 regressed to 471.509/421.199 tok/s. BN=32 regressed to 481.118 tok/s. Adaptive BM=64/32 tails preserved the hash but reached only 477.853 tok/s. Co-scheduling gate/up at every custom shape produced 496.226 tok/s at 1K versus 504.429 separate, so pairing is restricted to medium occupancy. At 512, five-sample confirmation runs measured 498.939 paired versus 484.211 separate tok/s. A 2048-token chunk for the 1024-token prompt is exactly one 1024-token execution chunk and measured 496.634 tok/s; it does not improve the default. All losing overrides were removed. No BF16 model duplicate is retained.

A deeper fusion attempt on clean `50067b4` added two opt-in kernels without changing the default. `GIGA_MOE_Q8_SWIGLU=fused` computes gate and up in one threadgroup with a shared activation tile and independent FP32 accumulators, rounds both projections to BF16, applies MLX's precise sigmoid and clipped-SwiGLU operation order, and writes only hidden. The existing grouped down projection and exact sorted routed reduction follow. `GIGA_MOE_Q8_SWIGLU=whole` instead assigns one persistent threadgroup to each expert, stores only hidden in global scratch, orders it with a device-memory barrier, and performs down in the same launch. Routing, reduction order, shared-expert execution, low-occupancy stock MLX, unsorted prefill, and decode are unchanged. This adapts oMLX's two-stage whole-block epilogues and MonoMoE's persistent weight-major idea without adopting token-major down/reduction, which would lose expert-weight reuse at prefill occupancy.

The fusion A/B used the same M4 Pro/64 GB, macOS 27.0, AC power (`powermode 2`), model artifacts, seed-zero SplitMix64 IDs, 1024 chunk, one output token, and EOS setting as the final series above. No thermal or performance warning was recorded, and no GPU benchmarks ran concurrently. Cold rows are separate one-sample processes; warm rows have two warmups and three samples at 128/512 or five at 1024. All means include every sample in their series.

| Tokens | Path | Cold TTFT, s | Cold tok/s | Warm TTFT, s | Warm tok/s |
|---:|---|---:|---:|---:|---:|
| 128 | default | 4.463164 | 28.679 | 0.389413 | 328.724 |
| 128 | fused | 4.466857 | 28.655 | 0.389460 | 328.687 |
| 512 | default | 4.618453 | 110.860 | 1.076735 | 478.631 |
| 512 | fused | 4.771058 | 107.314 | 1.005430 | 509.532 |
| 1024 | default | 5.392448 | 189.895 | 2.046668 | 500.331 |
| 1024 | fused | 5.289794 | 193.580 | 2.031001 | 504.517 |

Warm TTFT ranges were 0.387043–0.394120/1.011367–1.203199/2.037211–2.058168 s for default and 0.386888–0.394466/0.987255–1.040055/1.969597–2.110848 s for fused at 128/512/1024. The default 512 mean includes a 1.203199 s outlier. Reverse-order five-sample confirmations measured 494.662 default versus 512.246 fused tok/s at 512, and another fused 1K mean was 503.240 tok/s. Thus the three stable fused 1K means span 503.240–505.135 tok/s, all below the established 507.344 default result; forcing BM=32 also reached only 499.174. Whole-expert fusion regressed to 285.300 tok/s and 3.682066 s mean TTFT at 1K (range 3.201411–4.554297 s), consistent with insufficient output-tile parallelism. A final A/B pair with 4.267384/5.006888 s outliers was excluded from performance claims. At 128, fusion does not engage because occupancy is below eight rows per expert. Neither variant was promoted.

Fused hidden matches independent custom projections plus compiled clipped SwiGLU within two BF16 ULPs on small irregular shapes and the real `[192,768,2560]` shape at BM=32/64. Whole-expert output is finite and matches the composed custom path within `1 + 5%|expected|` on small shapes and `4 + 5%|expected|` at all three real projection dimensions with 4,096 sorted pairs. Every cold/warm run retained the three deterministic first-token hashes above. The default seven-token acceptance IDs remain `[9375,10383,2356,3712,783,21900,16]`; fused 64-token output retains `dd322fb8503d986c15c7636d6e4cb7d977f2fd341855401887b4d6d8c7fa091d`. These are bounded numerical checks, not proof of universal prompt equivalence.

The ~779 tok/s public Qwen reference and <=1.35 s 1K TTFT targets are not reached: 507.344 tok/s is 65.1% of the throughput reference and 2.019016 s remains above the TTFT target. A five-second host sample of warm 1K prefill found 47 of 2,537 main-thread prefill samples outside evaluation, approximately 1.9% or 38 ms at the final TTFT; 2,327 samples were waiting for evaluation. Host graph construction is therefore too small to close the roughly 0.70 s gap by itself. A new synchronized profile measured 1.062314 s attention/input norms, 2.647306 s feedforward/MoE/adjacent norms, and 0.023074 s output norms in a 3.744823 s warm 1K prefill. Forced per-phase evaluation inflated total time by about 1.73 s relative to the uninstrumented mean, so these values identify the dominant MoE bottleneck but are not additive production timings. Metal System Trace also inflated prefill severely and was not used for absolute performance claims. See `PLAN.md` for the remaining limitations.

## Project status and performance

The engine can run the real Q8 checkpoint locally and reproduces the reference token IDs for the documented Russian instant-mode prompt. Grouped Q8 expert execution removes per-layer host routing reads, and chunked prefill replaces the simplest token-only path.

Performance work is not finished. Qwen parity and stable long-context performance remain open goals. Batched operations can change reduction order and, for some prompts, generated tokens. Experimental kernels may be present but disabled by default. Read `PLAN.md` for the technical roadmap, measurement contract, numerical-oracle strategy, and remaining work.
