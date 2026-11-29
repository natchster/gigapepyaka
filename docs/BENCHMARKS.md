# GigaChat benchmark evidence

This file contains the detailed benchmark record. The README carries only the current core TTFT/prefill/decode summary. Update both together after every performance-affecting change, using identical values in both places.

## Reference setup

- Engine: local `giga-engine` Rust/MLX/Metal implementation.
- Model: `lesa80/GigaChat4-37B-A4B-MLX-Q8`, using the existing local checkpoint.
- Hardware: Mac mini, Apple M4 Pro, 14 CPU cores, 20 GPU cores, 64 GB unified memory.
- OS: macOS 27.0.
- Power: AC. No concurrent GPU benchmark in the final deterministic runs.
- Prompt IDs: deterministic SplitMix64 seed zero for synthetic prefill workloads.
- Qwen reference: Qwen3-Coder-30B-A3B Q8 on an M4 Pro/64 GB, reported by [oMLX](https://omlx.ai/benchmarks/performance/jdinbjhr). It is a target, not a controlled same-process comparison.

## Current deterministic prefill results

Current implementation: commit `50067b4`. Warm rows use two warmups and three samples, except the reported clean 1K series uses five samples. Cold rows are separate processes without warmup. Chunk size is 1024.

| Prompt tokens | Warm TTFT, s | Warm prefill tok/s | Warm round trip, s | Cold TTFT, s | Cold prefill tok/s | Cold round trip, s |
|---:|---:|---:|---:|---:|---:|---:|
| 128 | 0.392680 | 326.098 | 0.392754 | 4.028515 | 31.773 | 4.028673 |
| 512 | 1.026003 | 499.196 | 1.026098 | 4.246934 | 120.558 | 4.247103 |
| 1024 | 2.019016 | 507.344 | 2.019216 | 5.082863 | 201.461 | 5.083038 |

These single-output-token runs measure prefill/TTFT and round-trip behavior; their one-token round-trip TPS is not a substitute for decode throughput.

Output hashes were identical across every warmup/sample in each series:

| Prompt tokens | Little-endian-u32 output SHA-256 |
|---:|---|
| 128 | `5653b3656068ba074f4eae29ba047cd32645ede1d02fd183a792e70d9d6a4e61` |
| 512 | `b3e0adaf40f19d19ae5846a499ef09653350f3f359d52424cec547a12789b1fe` |
| 1024 | `cec7aba2ed1822cf4974c4e09f55d51cbac00d11873c3dba12d74d7b8899f78b` |

A separate final 1K repetition contained a 2.890986 s outlier. It is retained as evidence of variability rather than removed from consideration.

## Original Python comparison

Original `lesa80` Python reference, using the same deterministic prompt IDs and output accounting:

| Prompt tokens | Python warm TTFT, s | Python warm prefill tok/s | Current/Python warm throughput |
|---:|---:|---:|---:|
| 128 | 4.734515 | 27.047 | 12.06× |
| 512 | 22.060637 | 23.251 | 21.46× |
| 1024 | 139.275982 | 7.356 | 68.96× |

Separate cold Python TTFT measurements were 8.961881 s at 128, 23.735982 s at 512, and 88.517949 s at 1024. Python initialization is lazy and not directly comparable to Rust's eager grouped-weight preparation.

## Baseline and optimization history

### Rust prefill before the fused DeltaNet pass

Commit `f7b2a41`, 256-token chunks:

| Prompt tokens | TTFT, s | Prefill tok/s |
|---:|---:|---:|
| 128 | 1.150454 | 111.309 |
| 512 | 5.088346 | 101.322 |
| 1024 | 12.711365 | 87.707 |

### Fused DeltaNet and sorted MoE

Commit `3d01ff1`, 1024-token chunks:

| Prompt tokens | Warm TTFT, s | Warm prefill tok/s | Cold TTFT, s | Cold prefill tok/s |
|---:|---:|---:|---:|---:|
| 128 | 0.411247 | 312.549 | 4.021769 | 31.827 |
| 512 | 1.516953 | 337.619 | 4.717195 | 108.539 |
| 1024 | 2.805264 | 365.029 | 5.285039 | 193.754 |

The 1K chunk sweep at this stage produced 260.262 / 325.610 / 351.063 / 333.630 / 365.029 tok/s for chunks 64 / 128 / 256 / 512 / 1024, respectively, with identical output hashes.

### Routed-reduction and custom-tile passes

- Commit `ba5ffe3`: custom routed reduction reached 371.605 warm tok/s at 1K and 197.306 cold tok/s.
- Commit `2a21969`: occupancy-tuned BM=32/BM=64 grouped Q8 reached 496.510 warm tok/s at 1K and 211.544 cold tok/s.
- Commit `50067b4`: medium-occupancy gate/up co-scheduling reached 499.196 warm tok/s at 512 and 507.344 at 1K. The 1K improvement over 2a21969 is within observed variability; a same-session predecessor reached 505.777 tok/s.

Rejected experiments include packed gate/up through stock grouped QMM (360.405 tok/s at 1K), BM=96/128 (471.509/421.199), BN=32 (481.118), adaptive BM=64/32 tails (477.853), and unrestricted gate/up pairing at 1K (496.226 versus 504.429 for separate projections). Temporary Q8-to-BF16 dequantization reached 264.441 tok/s at 1K with a 46.40 GB footprint and was removed.

### Direct dense/shared/attention Q8 probe

A working-tree experiment after `8ab037f` reused the sorted routed-expert tile as a one-expert dense projection. `GIGA_DENSE_Q8=tiled` explicitly selected BM=64 for every two-dimensional Q8 projection with at least 128 rows, covering the dense layer-0 MLP, shared experts, and GDN/MLA projections. Decode, BF16 projections, smaller prefill chunks, and the default path remained on stock MLX. Selected Q8 MLPs used the existing uncompiled fallback because MLX compilation cannot infer custom-kernel output shapes.

The isolated comparison used deterministic synthetic Q8 weights and BF16 activations, two warmups per variant, seven samples, and alternating MLX/BM32/BM64 order. Each cell below is the median stock-MLX time followed by the faster of the two custom-variant medians; this is variant selection, not best-of-sample timing. No actual shape won at any length.

| N | K | 128 MLX / custom, ms | 512 MLX / custom, ms | 1024 MLX / custom, ms |
|---:|---:|---:|---:|---:|
| 8192 | 2560 | 1.451 / 1.853 | 3.913 / 4.985 | 7.077 / 9.185 |
| 2560 | 8192 | 1.020 / 1.706 | 3.799 / 6.746 | 7.055 / 12.834 |
| 768 | 2560 | 0.226 / 0.445 | 0.465 / 1.254 | 0.840 / 2.352 |
| 2560 | 768 | 0.213 / 0.320 | 0.908 / 1.186 | 1.256 / 1.875 |
| 12288 | 2560 | 1.882 / 2.295 | 5.495 / 6.579 | 10.309 / 12.458 |
| 2560 | 4096 | 0.548 / 0.902 | 2.189 / 3.621 | 3.885 / 6.665 |
| 1536 | 2560 | 0.315 / 0.496 | 0.844 / 1.847 | 1.859 / 3.260 |
| 6144 | 1536 | 0.508 / 0.715 | 2.114 / 2.645 | 3.571 / 4.369 |
| 576 | 2560 | 0.218 / 0.492 | 0.386 / 1.246 | 0.680 / 2.342 |
| 8192 | 512 | 0.804 / 0.887 | 1.348 / 1.638 | 2.225 / 2.764 |
| 128 | 2560 | 0.168 / 0.462 | 0.209 / 1.323 | 0.263 / 2.348 |
| 8192 | 1536 | 1.091 / 1.293 | 2.616 / 3.295 | 4.522 / 5.749 |
| 4096 | 2560 | 0.562 / 0.883 | 2.300 / 3.421 | 3.907 / 6.068 |

The end-to-end A/B used the saved clean `8ab037f` binary as control and `GIGA_DENSE_Q8=tiled` as the candidate. Warm rows used two warmups and five samples; cold rows were separate processes without warmup. Prompt IDs, chunk size, hardware, OS, AC power, and other settings match the current deterministic table. There was no concurrent GPU benchmark. Means are shown below; cold rows have one sample.

| Prompt tokens | Control/candidate warm TTFT, s | Control/candidate warm tok/s | Control/candidate cold TTFT, s | Control/candidate cold tok/s |
|---:|---:|---:|---:|---:|
| 128 | 0.391725 / 0.541544 | 326.956 / 264.547 | 4.017878 / 4.258148 | 31.858 / 30.060 |
| 512 | 1.023891 / 1.234106 | 500.215 / 415.139 | 4.632270 / 4.633258 | 110.529 / 110.505 |
| 1024 | 2.065609 / 3.759871 | 495.898 / 323.384 | 5.240475 / 5.325690 | 195.402 / 192.276 |

Warm control TTFT ranges were 0.386746–0.411271, 1.012849–1.061122, and 2.037875–2.140329 s. Candidate ranges were 0.427274–0.992035, 1.214836–1.296692, and 2.348192–6.323998 s; the outliers are retained. The fresh control's 495.898 tok/s at 1K was below the established 507.344 core result, while the candidate regressed further. Every control/candidate warmup and sample retained the existing 128/512/1024 output hashes. Actual-shape tests passed for both BM=32 and BM=64 at all 39 shape/length combinations under the existing `4 + 5%|expected|` bound with finite-value checks. No dense shape was promoted, and the current core table and defaults remain unchanged.

A separate final default-path verification produced warm means of 329.874/501.727/435.434 tok/s and cold values of 29.309/119.817/209.280 tok/s at 128/512/1024. The final 1K warm TTFT range was 2.047495–5.565643 s; its outlier is retained, and this contested series does not replace the core result. All final hashes again matched.

## Decode and text round trips

Commit `f7b2a41`, using the real instant prompt `Назови столицу России.`, 19 prompt tokens, 64 output tokens, EOS disabled, grouped QMM, 256-token prefill chunks, one warmup and three samples:

| Metric | Min | Mean | Max |
|---|---:|---:|---:|
| Decode tok/s | 43.455437 | 43.502733 | 43.530299 |
| TPOT, ms | 22.973 | 22.987 | 23.012 |
| Prefill/TTFT, s | 0.176635 | 0.176838 | 0.177242 |
| Full round trip, s | 1.626406 | 1.627642 | 1.629031 |
| Round-trip output tok/s | 39.287151 | 39.320707 | 39.350570 |

Every warmup and sample retained output SHA-256 `dd322fb8503d986c15c7636d6e4cb7d977f2fd341855401887b4d6d8c7fa091d`. Early-EOS behavior separately returned `[9375,10383,2356,3712,783,21900,16]` and `Столица России — Москва.`

The immediately preceding implementation at `6ca3b41` measured 35.554715 decode tok/s and 32.695047 round-trip output tok/s in the parent verification run. This established the baseline for the 22.7% decode improvement in `f7b2a41`.

### Original Python decode spot checks

Using the same Russian prompt and fixed 64-token output:

| Implementation | Conditions | Prefill, s | Decode tok/s |
|---|---|---:|---:|
| Original Python | Cold/first run | 3.073853 | 11.944280 |
| Original Python | Warm/second run in the same process | 0.792682 | 25.431529 |
| Rust grouped Q8 spot check before compiled scheduling | Earlier diagnostic run | 8.166994 | 34.820944 |

These older spot checks were not a quiet interleaved certification. They demonstrate output agreement and improvement, not an exact universal speed ratio.

## HTTP round trips

At commit `6ca3b41`, two real non-streaming seven-token HTTP samples averaged:

- Client latency: **0.357946 s**.
- Server worker latency: **0.357576 s**.
- Client overhead: **0.000369 s**.
- Client output throughput: **19.557 tok/s**.

The HTTP benchmark uses real TCP/HTTP requests and distinguishes client latency from the server's `giga_timing` worker fields. It currently supports plain non-streaming HTTP only. Server decode includes incremental detokenization, output parsing, and event-queue backpressure, so it is not directly interchangeable with direct `giga bench` decode time.

## Qwen target comparison

| Metric | Current GigaChat | Qwen reference | Status |
|---|---:|---:|---|
| 1K prefill | 507.344 tok/s | 779.2 tok/s | 65.1%; parity not reached |
| 1K TTFT | 2.019016 s | 1.35 s target | Target not reached |
| Ordinary decode | 43.502733 tok/s | 53.7 tok/s | 81.0%; parity not reached |
| 4K decode | Not cleanly measured | 45.3 tok/s | Open |
| 8K decode | Not cleanly measured | 37.9 tok/s | Open |

## Numerical and measurement limitations

- Custom direct Q8 arithmetic is not bitwise-identical to MLX. Small-shape tests use absolute-plus-relative bounds of `1 + 5%|expected|`; GigaChat-shape tests use `4 + 5%|expected|`. Output hashes above remained unchanged.
- Batched reductions can change recurrent state and greedy outputs for some prompts. Hash agreement is recorded per fixture, not assumed universally.
- Warm and cold measurements are separate. Model load and first-touch/JIT must not be hidden in warm averages.
- Instrumented phase profiling is attribution, not an additive production budget. Synchronization inflates measured total time.
- Only this M4 Pro/64 GB machine has been physically verified. Other 64+ GB Macs require `giga doctor`, release tests, and local calibration.

## Reproduction

Warm deterministic prefill example:

```bash
export MODEL="$HOME/.lmstudio/models/lesa80/GigaChat4-37B-A4B-MLX-Q8"
export DEVELOPER_DIR=/Applications/Xcode.app/Contents/Developer

target/release/giga bench \
  --model-dir "$MODEL" \
  --prompt-tokens 1024 \
  --prompt-seed 0 \
  --max-tokens 1 \
  --eos-token-id 4294967295 \
  --prefill-chunk-size 1024 \
  --samples 5 \
  --warmups 2
```

Set `GIGA_DENSE_Q8=tiled` to reproduce the rejected direct dense/shared/attention candidate; omit it or use `GIGA_DENSE_Q8=mlx` for the unchanged default. The isolated shape comparison is available as:

```bash
cargo build --release --example q8_prefill_bench
target/release/examples/q8_prefill_bench \
  --rows 8192 \
  --inputs 2560 \
  --tokens 1024 \
  --samples 7
```

Real-text decode/round-trip example:

```bash
target/release/giga bench \
  --model-dir "$MODEL" \
  --prompt "Назови столицу России." \
  --reasoning false \
  --max-tokens 64 \
  --eos-token-id 4294967295 \
  --samples 3 \
  --warmups 1
```

With a separately running server:

```bash
target/release/giga bench-http \
  --url http://127.0.0.1:8000/v1/chat/completions \
  --model local/gigachat \
  --prompt "Назови столицу России." \
  --reasoning false \
  --max-tokens 7 \
  --samples 3 \
  --warmups 1
```
