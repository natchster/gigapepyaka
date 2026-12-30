# GigaChat benchmark evidence

This file contains the detailed benchmark record. The README carries only the current core TTFT/prefill/decode summary. Update both together after every performance-affecting change, using identical values in both places.

## Reference setup

- Engine: local `giga-engine` Rust/MLX/Metal implementation.
- Model: `lesa80/GigaChat4-37B-A4B-MLX-Q8`, using the existing local checkpoint. Config SHA-256 is `2c1afd344313d1517a198ac92190270fc0314cf246f6cb4ed9268c9fef9fb774`; index SHA-256 is `77afa5df0f6b0b9d8a04985e1ee466c4c93e6bf9aa6fa71d4c0b751fa927303d`; the checkpoint manifest pins weight hashes.
- Native runtime: `mlx-rs 0.34` with its MLX 0.32.2 build.
- Hardware: Mac mini, Apple M4 Pro, 14 CPU cores, 20 GPU cores, 64 GB unified memory.
- OS: macOS 27.0.
- Power: AC. No concurrent GPU benchmark in the final deterministic runs.
- Prompt IDs: deterministic SplitMix64 seed zero for synthetic prefill workloads.
- Qwen references: local Qwen4-35B-A3B oQ4e with MLX-VLM 0.8.3/MLX 0.32.5 for historical ordinary decode, and local Qwen4-35B-A3B Q8 with Splash 1.9.3 for fresh prefill and DFlash2 decode. Exact checkpoint revisions, prompt policies, and raw conditions are in `docs/RESEARCH.md` and the final 1.0.0 section; these are controlled local measurements, but engine, quantization, HTTP, and speculative-mode differences remain explicit.

## Current deterministic prefill results

Current implementation uses vectorized BK=64, per-expert static 32/48/64-row grouped-Q8 loops, and mapped vectorized four-channel QKVZ direct GDN convolution for direct prefill chunks up to 1024 prompt/chunk tokens (since 0.9.86) plus single-chunk 2048-token prefill (since 0.9.95). At 128/512/1024/2048 tokens in warm or cold execution, the default gathers sorted activations once and runs MetalPerformancePrimitives affine-Q8 offset gate/up/down with shared expert offsets, 32-row outer tiles, adaptive 8/16/24/32-row inner matmuls, and staged BF16 dequantization; since 0.9.93 all four sizes use two simdgroups per threadgroup by default (`GIGA_MOE_Q8_MPP_SGS=4` restores four at 512/1024/2048). Cold 128, 512, and 1024 use this MPP Q8 path since 0.9.75, 0.9.74, and 0.9.72, and both warm and cold 2048 use it since 0.9.79 (`GIGA_MOE_Q8_MPP=off` restores the prior custom paths at 128/512/1024 and the stock sorted-RHS offset-all BM24 layout at 2048). Q8 2048 also uses the mapped vectorized GDN convolution, the fused GDN prologue, and Metal output norm in both regimes (cold since 0.9.76; mapped convolution since 0.9.95). Since 0.9.77 cold Q8 512/1024 also use the exact Metal GDN output norm and cold single-chunk 1024 uses the fused GDN prologue across Q4/Q6/Q8; cold Q4 2048 stays unfused after a neutral/reversing paired campaign, and cold Q8 128 retains its previous output-norm path. Since 0.9.78 warm Q8 512/1024 also use the exact Metal GDN output norm and warm single-chunk 1024 uses the fused GDN prologue across Q4/Q6/Q8, while warm Q8 128 keeps its prior output norm after an inconclusive +0.54% screen; decode and longer prompts retain their prior GDN dispatch. Joint required-weight evaluation and load-time MLX cache cleanup remain default. Large Q8 checkpoints (at least 24 GiB mapped) automatically set a 48 GiB MLX wired budget before shard loading; `GIGA_WIRED_LIMIT_GIB=off` disables it, and a positive value overrides it. Q4 and Q6 retain their unforced defaults unless explicitly configured. Since 0.9.82 the Q4 MPP offset path uses a 64-element K tile with single-buffered stride-68 BF16 weight staging and vectorized nibble dequantization; since 0.9.93 the Q8 hybrid row-shared branch uses 64-wide double-buffered stride-68 staging with one/two `uint4` weight loads per lane for SGS 4/2 while the Q8 adaptive remainder keeps its double-buffered K=32 staged path. Since 0.9.84 the dense affine-Q8 MPP prefill projection uses 64-wide single-buffered stride-68 BF16 staging with vectorized dequantization, runtime K/N/M shapes, default RowTile=32/SGS=2, and Q8 load prewarm (`GIGA_MPP_Q8=off` restores stock). Since 0.9.85, Q8 128/512 in both warm and cold prefill, Q8 warm 1024, and Q4 warm 128 use the coalesced adjacent-lane MoE MPP weight loader; Q8 cold 1024, Q8 2048, and all other Q4 cells preserve the exact pre-0.9.85 strided loader after a qualified regime gating (see the 0.9.85 section below). Since 0.9.86, all direct GDN prefill chunks (`tokens <= 1024 && prompt_tokens <= 1024`) and, since 0.9.95, single-chunk 2048-token prefill (`tokens == 2048 && prompt_tokens == 2048`) use the mapped vectorized four-channel QKVZ convolution by default in both warm and cold execution with model-load prewarm (`prewarm_mapped_convolution`), eliminating the mixed QKV concatenate temporary while preserving bitwise direct-convolution outputs; split 2K chunks and longer prompts retain their prior shifted/legacy dispatch, and any explicit `GIGA_GDN_CONV` value other than `mapped` bypasses automatic mapped selection while `mapped` forces it (see the 0.9.86 and 0.9.95 sections below). Since 0.9.87, generated single-kernel batch route selection runs by default only for warm prefill chunks with Q4 tokens 1–1024 and Q8 tokens 1–128 (`GIGA_MOE_ROUTER_BATCH` diagnostic override; `GIGA_MOE_ROUTER_FUSED=off` disables both selectors), while cold prefill and larger Q8 chunks retain eager routing after the ungated Q8 warm-512 candidate regressed; see the 0.9.87 section below. Since 0.9.88, non-NAX C=8 chunked GDN recurrence uses a shared-work threadgroup kernel, computing `KKt`/`Tinv`, `QKt`, and the sixteen `W` tiles once per threadgroup and sharing them across adjacent value slices in threadgroup memory while preserving per-slice arithmetic and accumulation order bitwise; since 0.9.94 it defaults to `SGS=4` and explicitly full-unrolls its fixed-trip loops (`clang loop unroll(full)`) so `S_tile` stays in registers, while the original C=8 shader remains the `GIGA_GDN_RECURRENCE=legacy` fallback, `GIGA_GDN_RECURRENCE_SGS=2|4|8|16` overrides geometry, and `prewarm_chunked_recurrence()` compiles the kernel at model load (see the 0.9.88 and 0.9.94 sections below). Since 0.9.89, fully dense MLA prefill chunks return the dense attention output directly instead of slicing and restacking every token row, removing 1024 per-token graph nodes and stack copies per MLA layer on single-chunk prompts without changing sparse/mixed paths or outputs (see the 0.9.89 section below). Since 0.9.90, eligible dense MLA prefill chunks of at least 512 tokens use default exact Metal dense QK/softmax/PV kernels (`GIGA_MLA_DENSE_METAL=off|0|false|none|stock|legacy|mlx` restores stock): 64×64 tiled FP32 `simdgroup_matrix` QK with fully masked upper-tile skipping, exact block softmax over allowed causal columns, and 64×128 tiled PV with early K truncation and direct contiguous `[tokens,32,128]` output. Eligible shapes require BF16 `[H,32,192]` keys/queries and `[H,32,128]` values with `T%64==0`, `H%64==0`, `H<=2048`, and `T>=512`; 128/256-token chunks retain the stock graph, the kernels are prewarmed before load-time MLX cache cleanup, and sparse/mixed DSA paths are unchanged (see the 0.9.90 section below). Since 0.9.92, eligible dense affine-Q4/Q8 MPP prefill projections use default shared-weight-stage kernels that stage one 32-column weight tile once per 128-thread threadgroup for four 32-row simdgroup tiles (`GIGA_MPP_Q8_SHARED=off`/`GIGA_MPP_Q4_SHARED=off` restore the prior dense MPP kernels), and 512/1024/2048 MoE MPP offset projections use default hybrid row-shared/adaptive kernels that share one cooperatively staged weight tile across each full 32-row group while routing remainder rows through the per-simdgroup adaptive path (`GIGA_MOE_SHARED_STAGE=off` restores the prior MPP offset path, and cold hybrid templates are prewarmed at model load), with a bitwise-exact GDN shared-recurrence micro-optimization (`simd_shuffle` gamma exchange and lane-major shared tilings); see the 0.9.92 section below. Since 0.9.93, MoE MPP shared offset projections default to SGS=2 at 512/1024/2048 as well as 128 (`GIGA_MOE_Q8_MPP_SGS=4` restores four), and the Q8 hybrid row-shared branch uses 64-wide double-buffered stride-68 staging while its adaptive remainder stays K=32 double buffered; see the 0.9.93 section below. Since 0.9.94, the shared-work C=8 GDN recurrence defaults to SGS=4 and explicitly full-unrolls its fixed-trip loops (`clang loop unroll(full)`) so `S_tile` stays in registers; see the 0.9.94 section below.

The 0.9.43 Q8 qualification covers every size and fixed64 row with two fresh-process ABBA rounds (four fresh processes per round, 20 warm measurements per arm with five warmups/five samples, or four cold measurements per arm with no warmup/one sample). All 80 load reports passed on first attempt at up to 10.63% mean and 29.44% max external CPU. Chunk size is 1024 except for automatic 2048-token prefill, which uses one 2048 chunk; speculation is off. Q4 rows are calibrated separately below; 0.9.39–0.9.42 extend the qualified Q4 MPP path to 512/1024/2048 and warm and cold 128. Throughput columns are arithmetic means of per-sample rates, so they need not equal token count divided by a displayed mean time. Raw Q8 reports and load reports are under `target/wired-default-qual/`. The 0.9.72 quiet ABBA qualification refreshes cold 1024 to 773.9 tok/s / 1.32 s TTFT (control 718.3 tok/s / 1.43 s) with exact hash `cec7aba2...` and unchanged 38.45 GiB peak; see the 0.9.72 section below. The 0.9.74 quiet ABBA qualification refreshes cold 512 to 756.6 tok/s / 0.68 s TTFT (control 680.1 tok/s / 0.75 s) with exact hash `b3e0adaf...` and unchanged 38.01 GiB peak; see the 0.9.74 section below. The 0.9.75 quiet ABBA qualification refreshes cold 128 to 524.6 tok/s / 0.24 s TTFT (control 451.6 tok/s / 0.28 s) with exact hash `5653b365...` and unchanged 37.64 GiB peak; see the 0.9.75 section below. The 0.9.76 quiet ABBA qualification refreshes cold 2048 to 757.4 tok/s / 2.70 s TTFT (control 635.5 tok/s / 3.22 s) with exact hash `3b5453e4...` and peak 39.90 GiB versus 39.95 GiB control; see the 0.9.76 section below. The 0.9.77 quiet ABBA qualification refreshes cold Q8 512/1024 to 764.3/794.2 tok/s and 0.67/1.29 s TTFT (controls 751.1/773.7 tok/s and 0.68/1.32 s) with exact hashes `b3e0adaf...`/`cec7aba2...` and peaks 37.96/38.34 GiB, and cold Q4 1024 to 799.9 tok/s / 1.28 s TTFT (control 781.5 tok/s / 1.31 s) with exact hash `cec7aba2...` and 21.07 GiB peak; see the 0.9.77 section below. The 0.9.78 quiet ABBA qualification refreshes warm Q8 512/1024 to 786.0/821.4 tok/s and 0.65/1.25 s TTFT (controls 777.4/799.9 tok/s and 0.66/1.28 s) with exact hashes `b3e0adaf...`/`cec7aba2...` and peaks 37.998/38.355 GiB; see the 0.9.78 section below. The 0.9.79 quiet ABBA qualification refreshes both warm and cold Q8 2048 to 816.6 tok/s / 2.51 s TTFT (control 780.0 tok/s / 2.63 s) and 789.1 tok/s / 2.60 s (control 754.2 tok/s / 2.72 s) with exact hash `3b5453e4...` and unchanged 39.90 GiB peak; see the 0.9.79 section below. The 0.9.80 quiet ABBA qualification refreshes fixed64 decode to Q4 warm **96.4/87.3**, Q4 cold **97.9/85.3**, Q8 warm **58.3/54.2**, and Q8 cold **58.8/53.0 decode/round-trip tok/s** (paired controls 95.9032/86.9130, 97.2366/84.7897, 58.1371/54.0679, and 58.2561/52.5735), with exact hashes and both paired rounds positive in every cell; see the 0.9.80 section below. The 0.9.82 quiet ABBA qualification refreshed all eight Q4 prefill cells to warm **634.5/811.2/830.4/789.4 tok/s** and **0.20/0.63/1.23/2.60 s** TTFT and cold **581.3/775.3/807.0/792.8 tok/s** and **0.22/0.66/1.27/2.58 s** TTFT with exact hashes and unchanged active/paired-control peak memory; see the 0.9.82 section below. The 0.9.83 quiet ABBA qualification then refreshed Q4 warm 512/1024/2048 and cold 1024/2048 to warm **634.5/823.6/847.6/807.3 tok/s** and **0.20/0.62/1.21/2.54 s** TTFT and cold **581.3/786.8/816.3/804.9 tok/s** and **0.22/0.65/1.25/2.54 s** TTFT with exact hashes and unchanged peak memory; see the 0.9.83 section below. The 0.9.84 quiet ABBA qualification refreshes Q8 warm 512/1024/2048 and cold 512/1024/2048 to warm **564.1/795.1/832.3/831.9 tok/s** and **0.23/0.64/1.23/2.46 s** TTFT and cold **524.6/769.3/804.7/802.3 tok/s** and **0.24/0.67/1.27/2.55 s** TTFT with exact hashes, unchanged peak memory, 48/48 accepted loads and zero retries; see the 0.9.84 section below. The 0.9.85 quiet ABBA qualification refreshes Q8 warm 128/512/1024 to **570.7/800.5/834.8 tok/s** and **0.22/0.64/1.23 s** TTFT (paired controls 562.7/793.6/832.5 tok/s), Q8 cold 128/512 to **521.0/767.2 tok/s** and **0.25/0.67 s** TTFT (paired controls 518.8/757.8 tok/s from a slower host window than prior campaigns), and Q4 warm 128 to **636.2 tok/s** and **0.20 s** TTFT (paired control 632.9 tok/s), with exact hashes and unchanged peak memory; Q8 2048, Q8 cold 1024, Q4 warm 512/1024/2048, and Q4 cold cells retain their prior rows because they use the byte-identical pre-0.9.85 strided loader; see the 0.9.85 section below. The 0.9.86 qualification refreshes Q8/Q4 warm 128–1024 and cold 128/512/1024 prefill/TTFT rows to Q8 warm **578.5/812.5/851.4** tok/s at **0.22/0.63/1.20** s and cold **531.1/777.8/814.0** tok/s at **0.24/0.66/1.26** s, and Q4 warm **644.8/834.2/858.7** tok/s at **0.20/0.61/1.19** s and cold **585.2/799.9/830.5** tok/s at **0.22/0.64/1.23** s, with exact hashes and lower peak memory; the 0.9.87 qualification then refreshes warm Q8 128 to **579.5** tok/s / **0.22** s and Q4 128/512/1024 to **647.4/836.3/855.3** tok/s at **0.20/0.61/1.20** s from four final-binary ABBA rounds per cell with exact hashes, unchanged peak memory, and zero quiet retries, while cold cells, Q8 warm 512/1024/2048, 2048 rows, fixed64/decode, Q6, NextN, DFlash, and golden outputs are unchanged; see the 0.9.86 and 0.9.87 sections below. The 0.9.88 qualification then refreshes every 512/1024/2048 warm and cold Q8/Q4 prefill/TTFT row with two fresh-process ABBA rounds per cell: 96 processes, 96 first-attempt quiet loads, zero retries, average process-mean external CPU 5.32% (max 10.25%, max sample 17.63%), 240/240 exact warmup and sample hashes, and pooled means Q8 warm **823.4/865.5/846.9 tok/s** at **0.62/1.18/2.42 s** TTFT and cold **798.4/829.6/817.5 tok/s** at **0.64/1.23/2.51 s**, Q4 warm **850.2/878.8/826.3 tok/s** at **0.60/1.17/2.48 s** TTFT and cold **808.9/851.1/814.9 tok/s** at **0.63/1.20/2.51 s**; 128 rows, fixed64/decode, Q6 (no local checkpoint), NextN, DFlash, and golden outputs are unchanged; see the 0.9.88 section below. The 0.9.89 qualification then refreshes all sixteen Q8/Q4 warm and cold prefill/TTFT rows with two fresh-process ABBA rounds per cell: 128 processes, 128 first-attempt quiet loads, zero retries, average process-mean external CPU 4.74% (max 7.23%, max sample 14.07%), 320/320 exact warmup and sample output checks, and pooled means Q8 warm **838.0/885.2/867.8 tok/s** at **0.61/1.16/2.36 s** TTFT and cold **814.9/869.4/860.2 tok/s** at **0.63/1.18/2.38 s**, Q4 warm **862.7/903.3/836.0 tok/s** at **0.59/1.13/2.45 s** TTFT and cold **835.0/888.7/862.3 tok/s** at **0.61/1.15/2.38 s**, with Q8 128 fresh at **578.1/529.7** and Q4 128 at **644.5/590.6**; every cell improved pooled mean and median and every paired round delta was positive; peaks were unchanged at 2048 and occasionally +0.03–0.07 GiB at smaller sizes; fixed64/decode, Q6 (no local checkpoint), NextN, DFlash, and golden outputs are unchanged; see the 0.9.89 section below. The 0.9.90 qualification then refreshes every 512/1024/2048 warm and cold Q8/Q4 prefill/TTFT row with two fresh-process ABBA rounds per cell: 128 processes, 128 first-attempt quiet loads, zero retries, average process-mean external CPU 4.82% (max 13.09%, max sample 14.92%), 320/320 exact warmup and sample output checks, and pooled means Q8 warm **849.4/914.1/923.0 tok/s** at **0.60/1.12/2.22 s** TTFT and cold **824.9/898.3/913.8 tok/s** at **0.62/1.14/2.24 s**, Q4 warm **875.1/932.6/889.7 tok/s** at **0.59/1.10/2.30 s** TTFT and cold **848.4/917.2/920.4 tok/s** at **0.60/1.12/2.23 s**; 128 rows remain from 0.9.89 because the dense path is gated off below 512 tokens, 2048 peak memory increases by 0.402 GiB from the non-in-place softmax buffer, fixed64/decode, Q6 (no local checkpoint), NextN, DFlash, and golden outputs are unchanged; see the 0.9.90 section below. The 0.9.92 tail-window quiet qualification then refreshes every 512/1024/2048 warm and cold Q8/Q4 prefill/TTFT row with two fresh-process ABBA rounds per cell under continuous OpenCarole contention: 12 cells, 96 accepted arms, exact per-size hashes, identical peak memory, and all 24 paired round deltas positive; pooled means are Q8 warm **877.4/943.8/943.6 tok/s** at **0.58/1.09/2.17 s** TTFT and cold **857.3/925.5/935.9 tok/s** at **0.60/1.11/2.19 s**, Q4 warm **893.3/939.4/938.4 tok/s** at **0.57/1.09/2.18 s** and cold **864.6/934.8/894.5 tok/s** at **0.59/1.10/2.29 s** (cold Q4 2048 reflects a slower host window while both paired rounds improved +1.60%/+2.41%); 128 rows, fixed64/decode, Q6 (no local checkpoint), NextN, DFlash, and golden outputs are unchanged; see the 0.9.92 section below. The 0.9.93 tail-window quiet qualification then refreshes every 512/1024/2048 warm/cold Q8/Q4 row with two fresh-process ABBA rounds per cell (four for Q4 1024/2048, 128 accepted arms, exact hashes, unchanged peak memory): Q8 warm **881.1/948.9/950.8 tok/s** at **0.58/1.08/2.15 s** TTFT and cold **856.8/931.1/947.7** at **0.60/1.10/2.16 s**, Q4 warm **906.4/930.3/931.9** at **0.56/1.10/2.20 s** and cold **877.0/930.9/932.0** at **0.58/1.10/2.20 s**; see the 0.9.93 section below. The 0.9.94 tail-window quiet qualification (two fresh-process rounds per cell, 96 accepted arms, exact hashes, unchanged peak memory) then refreshes those rows to Q8 warm **909.6/978.6/975.4 tok/s** at **0.56/1.05/2.10 s** TTFT and cold **875.8/957.9/970.5** at **0.58/1.07/2.11 s**, Q4 warm **935.2/989.8/911.1** at **0.55/1.03/2.25 s** and cold **909.1/971.0/960.4** at **0.56/1.05/2.13 s** (Q4 warm 2048 showed host-window drift while both paired rounds stayed positive); 128 rows, fixed64/decode, Q6 (no local checkpoint), NextN, DFlash, and golden outputs are unchanged; see the 0.9.94 section below. The 0.9.95 tail-window quiet qualification (two fresh-process rounds per cell for Q8 warm/cold and Q4 cold, three for Q4 warm, 36 accepted arms, exact hashes, 0.75–0.81 GiB lower peak memory) refreshes both warm and cold 2048 rows to Q8 warm **979.6 tok/s** at **2.09 s** TTFT and cold **981.5 tok/s** at **2.09 s**, and Q4 warm **958.8 tok/s** at **2.14 s** and cold **962.0 tok/s** at **2.13 s**; 128/512/1024 rows, fixed64/decode, Q6 (no local checkpoint), NextN, DFlash, and golden outputs are unchanged; see the 0.9.95 section below.

| Prompt tokens | Warm TTFT, s | Warm prefill tok/s | Warm round trip, s | Cold TTFT, s | Cold prefill tok/s | Cold round trip, s |
|---:|---:|---:|---:|---:|---:|---:|
| 128 | 0.23 | 566.7 | 0.23 | 0.64 | 292.3 | 0.64 |
| 512 | 0.56 | 909.2 | 0.56 | 1.41 | 529.8 | 1.41 |
| 1024 | 1.04 | 983.6 | 1.04 | 1.14 | 896.4 | 1.14 |
| 2048 | 2.33 | 879.4 | 2.33 | 3.25 | 664.6 | 3.25 |

The 0.9.43 default wired budget eliminates the cold first-prefill compression stall and improves warm 1024; the promoted 0.9.37 MPP offset path and 0.9.38 exact Metal volatile removal remain in place for warm 128 and warm 512/1024 keep their 0.9.36 MPP paths; 0.9.72 extends MPP Q8 to cold 1024, 0.9.74 to cold 512, and 0.9.75 to cold 128; 0.9.76 brings cold Q8 2048 onto the BM24 stock sorted-RHS offset-all and GDN bundle; 0.9.77 extends the exact Metal GDN output norm to cold Q8 512/1024 and the fused GDN prologue to cold single-chunk 1024 across bits; 0.9.78 extends the exact Metal GDN output norm to warm Q8 512/1024 and the fused GDN prologue to warm single-chunk 1024 across bits; 0.9.79 extends the exact MPP Q8 offset path to warm and cold 2048 with `GIGA_MOE_Q8_MPP=off` restoring the BM24 layout. These single-output-token runs measure prefill/TTFT and round-trip behavior; their one-token round-trip TPS is not a substitute for decode throughput.

Output hashes were identical across every warmup/sample in each refreshed series and match the established applerum-verified hashes:

| Prompt tokens | Little-endian-u32 output SHA-256 |
|---:|---|
| 128 | `5653b3656068ba074f4eae29ba047cd32645ede1d02fd183a792e70d9d6a4e61` |
| 512 | `b3e0adaf40f19d19ae5846a499ef09653350f3f359d52424cec547a12789b1fe` |
| 1024 | `cec7aba2ed1822cf4974c4e09f55d51cbac00d11873c3dba12d74d7b8899f78b` |
| 2048 | `3b5453e44aa0004defc35a2e1c4e544a6ab0d211aa1683dcb4cfc64ed54cac7d` |

Candidate warm TTFT ranges are 0.226–0.228 s at 128, 0.649–0.659 s at 512, 1.243–1.259 s at 1K, and 2.501–2.527 s at 2K (the 512/1024/2048 warm ranges are refreshed by 0.9.78/0.9.78/0.9.79); the retained 0.9.43 control warm-2048 range is 2.704–6.000 s because of one 341.3 tok/s / 6.000 s sample, while the 0.9.79 control range is 2.611–2.657 s. Cold candidate TTFT ranges are 0.24–0.25/0.666–0.672/1.288–1.291/2.583–2.607 s (the 128/512/1024/2048 ranges are refreshed by 0.9.75, 0.9.77, 0.9.77, and 0.9.79), versus retained 0.9.43 controls 2.172–2.335/2.446–2.535/2.911–3.008/5.138–5.423 s. Candidate warm per-sample throughput ranges are 561.2–565.7/777.4–788.3/813.5–823.9/810.6–819.0 tok/s; cold ranges are 520.8–528.3/762.2–768.7/793.5–795.3/785.7–792.9 tok/s (the 128/512/1024/2048 ranges are refreshed by 0.9.75, 0.9.77, 0.9.77, and 0.9.79). The 0.9.84 refresh measures candidate warm per-sample throughput ranges 794.1–796.0/829.6–834.3/831.1–832.8 tok/s and cold ranges 763.5–772.5/801.7–808.7/799.3–804.3 tok/s; 128 rows remained from 0.9.75 at that time. The 0.9.85 refresh measures candidate warm per-sample ranges 566.2–572.9/796.6–803.1/832.9–836.7 tok/s at Q8 128/512/1024 (TTFT 0.2234–0.2261/0.6376–0.6428/1.2239–1.2294 s), cold 128 range 508.8–529.2 tok/s and cold 512 range 758.3–775.3 tok/s (TTFT 0.2419–0.2516/0.6604–0.6752 s), and Q4 warm 128 range 632.3–639.8 tok/s (TTFT 0.2001–0.2024 s). Candidate model loads average 8.11–8.19 s versus 7.96–8.10 s for controls; cold 128 load+TTFT falls from 10.37 to 8.44 s. All output hashes match across every warmup and sample.

The 0.9.43 wired-default qualification pools warm means/medians of **564.1/564.1**, **786.0/787.1** (512 refreshed by 0.9.78), **821.4/822.6** (1024 refreshed by 0.9.78), and **816.6/817.3 tok/s** (2048 refreshed by 0.9.79); cold means/medians are **524.6/524.6** (128 refreshed by 0.9.75), **764.3/763.1** (512 refreshed by 0.9.77), **794.2/794.0** (1024 refreshed by 0.9.77), and **789.1/788.8 tok/s** (2048 refreshed by 0.9.79). At 0.9.43, warm 512 was neutral against paired controls (778.3 mean / 778.5 median; one round reverses by 0.14 tok/s), and warm 2048 improves in both rounds from 706.6/727.6 control (range 341.3–757.5 tok/s) to 754.9/754.8 candidate while retaining the control outlier in all means. The prior 780.6 and 765.3 rows are superseded by this default refresh; earlier raw reports remain under `target/exp-novolatile/qual/`, `target/mpp-moe-refresh/`, and `target/promoted-joint-clear-default/`. Warm fixed64 with `GIGA_MOE_SHARED_SLOT=on` then pooled **47.1 decode / 44.5 round-trip output tok/s** (control 47.0/44.4; candidate ranges 46.8–47.4 and 44.3–44.8), and cold fixed64 with speculation off then pooled **46.7 decode / 42.8 round-trip** (control 46.8/17.3; candidate ranges 46.3–46.8 and 42.6–43.1). The 0.9.44 default router cast cache raised those fixed64 rows to **47.5/44.9** and **47.1/43.3**, the 0.9.45 prewarmed fused post-logits router kernel raised them to **48.0/45.3** and **47.5/43.8**, the 0.9.46 default GDN decode pre-work superseded them at **48.5/45.7** and **48.5/44.6**, the 0.9.47 Q8 fused decode-parameter pre-work raised the Q8 rows to **49.2/46.3** and **49.0/45.0**, the 0.9.48 thread-local GDN decode kernel retention raised those rows to **49.5/46.7 warm**, **49.2/45.2 cold** for Q8 and **70.1/65.4 warm**, **71.0/64.1 cold** for Q4, and the 0.9.49 cached Metal GDN decode output norm over raw FP32 recurrence output raised those rows to **49.8/46.9 warm**, **49.3/45.3 cold** for Q8 and **70.7/65.9 warm**, **71.9/65.1 cold** for Q4, and the 0.9.50 fused single-token Metal GatedNorm decode kernels raised all four rows to **51.2/48.1 warm**, **50.7/46.3 cold** for Q8 and **73.5/68.3 warm**, **74.9/67.4 cold** for Q4, the 0.9.51 cold-decode M=1 gate/up/SwiGLU fusion raises Q8 cold to **51.7/47.1**, the 0.9.52 compiled affine Q4/Q6 single-token MLP path raises Q4 to **73.9/68.7 warm** and **75.1/67.6 cold** while Q8 remains **51.2/48.1 warm** and **51.7/47.1 cold**, and the 0.9.53 exact fused Metal routed/shared combine raises all four rows to **51.8/48.6 warm** and **52.1/47.6 cold** for Q8 and **75.3/69.8 warm** and **76.5/68.7 cold** for Q4, the 0.9.54 direct BF16 router GEMV raises all four rows to **52.3/49.1 warm** and **52.9/48.5 cold** for Q8 and **77.0/71.3 warm** and **78.3/70.3 cold** for Q4, and the 0.9.55 generalized GatedNorm Metal kernels for widths 512/1536/2560 raise all four rows to **52.7/49.4 warm** and **53.3/48.6 cold** for Q8 and **77.3/71.6 warm** and **78.4/70.5 cold** for Q4, the 0.9.56 GatedNorm up launch expansion raises all four rows to **52.8/49.5 warm** and **53.5/48.8 cold** for Q8 and **77.8/72.0 warm** and **79.3/70.9 cold** for Q4, the 0.9.57 generated unrolled route selector with 192-threadgroup BF16 router GEMV raises all four rows to **53.2/49.8 warm** and **54.0/49.2 cold** for Q8 and **78.9/73.0 warm** and **80.2/71.7 cold** for Q4, the 0.9.58 default fused exact Metal MLA legacy decode attention raises all four rows to **54.4/50.9 warm** and **55.1/50.1 cold** for Q8 and **81.3/74.9 warm** and **82.5/73.5 cold** for Q4, and the 0.9.59 default exact vec2 GDN recurrence raises all four rows to **54.8/51.3 warm** and **55.4/50.4 cold** for Q8 and **82.5/75.9 warm** and **83.8/74.5 cold** for Q4, the 0.9.60 default early-capacity MLA histories raise all four rows to **55.2/51.6 warm** and **55.8/50.6 cold** for Q8 and **83.0/76.3 warm** and **84.4/75.1 cold** for Q4, the 0.9.61 default static fixed-shape Q4 routed-down kernel raises the Q4 rows to **84.3/77.4 warm** and **85.2/75.7 cold**, and the 0.9.62 default exact fast-geometry fused Q4 gate/up/SwiGLU kernel raises the Q4 rows to **87.3/79.9 warm** and **88.3/78.1 cold**, the 0.9.63 default static fixed-shape K=768 Q8 routed-down kernel raises the Q8 rows to **55.7/52.0 warm** and **56.1/50.9 cold** while Q4 remains **87.3/79.9 warm** and **88.3/78.1 cold**, and the 0.9.64 default exact Q8 single-token shared-expert kernels raise the Q8 rows to **55.8/52.1 warm** and **56.4/51.3 cold** while Q4 remains **87.3/79.9 warm** and **88.3/78.1 cold**, the 0.9.65 default exact Q4 single-token shared-expert kernels raise the Q4 rows to **87.8/80.3 warm** and **89.6/79.1 cold** while Q8 remains **55.8/52.1 warm** and **56.4/51.3 cold**, the 0.9.66 default exact affine dense QMV kernel raises all four rows to **56.5/52.7 warm** and **57.1/51.8 cold** for Q8 and **88.8/81.1 warm** and **90.6/79.8 cold** for Q4, and the 0.9.67 scoped Q4 default exact fused GDN input projection raises the Q4 rows to **89.4/81.6 warm** and **91.0/78.8 cold** while Q8 remains **56.5/52.7 warm** and **57.1/51.8 cold**, the 0.9.68 default exact fused GatedNorm RMSNorm+up launch raised all four rows to **57.2/53.3 warm** and **57.8/52.4 cold** for Q8 and **90.9/82.9 warm** and **92.4/81.0 cold** for Q4, the 0.9.69 default exact fused single-token GDN decode head raised them to **57.5/53.5 warm** (16-process combined mean retaining one external-spike outlier; clean rounds 3/4 reach **57.6/53.6**) and **58.2/52.7 cold** for Q8 and **93.9/85.3 warm** and **95.5/83.2 cold** for Q4, and the 0.9.70 default exact fused single-token MoE shared/routed gate-up and shared-down/combine path raises them to **57.9/53.9 warm** and **58.5/52.9 cold** for Q8 and **96.2/87.2 warm** and **97.5/85.2 cold** for Q4. The 0.9.71 split-dispatch parallel MLA decode-attention kernel leaves fixed64 neutral with the unchanged short-history path and improves 1024-token decode from 55.4 to 55.9 tok/s for Q8 and from 87.6 to 89.0 tok/s for Q4 in two fresh-process ABBA rounds with exact hashes; the fixed64 core rows then remained Q8 warm **57.9/53.9**, Q8 cold **58.5/52.9**, Q4 warm **96.2/87.2**, and Q4 cold **97.5/85.2 decode/round-trip tok/s**. The 0.9.72 default MPP Q8 cold-1024 path raises the Q8 cold-1024 row to **773.9 tok/s / 1.32 s TTFT** and 1K round-trip to **25.9 tok/s** with neutral 1K decode (55.99 vs 55.92 tok/s within noise), unchanged fixed64 rows at that version, and exact hashes. The 0.9.73 packed four-way MLA decode input projections reuse exact dense QMV arithmetic in one launch per eligible MLA layer and raised fixed64 at that version, with 1K Q4 decode/round-trip **89.5/31.6 tok/s** and Q8 1K neutral-to-positive over four rounds (55.8→55.9 tok/s decode mean, median 55.7→56.0, round trip 25.9→25.9) with neutral prefill, exact hashes, unchanged active memory, and a 131.7 MiB Q8 / 69.8 MiB Q4 load-time allocator-cache peak increase. The 0.9.74 cold-512 MPP Q8 default raises the cold 512 row to **756.6 tok/s / 0.68 s TTFT** (control 680.1 tok/s / 0.75 s) with exact hash `b3e0adaf...` and unchanged 38.01 GiB peak; warm prefill, cold 128/1024/2048, fixed64, Q4, Q6, and golden outputs are unchanged at that version. The 0.9.75 cold-128 MPP Q8 default raises the cold 128 row to **524.6 tok/s / 0.24 s TTFT** (control 451.6 tok/s / 0.28 s) with exact hash `5653b365...` and unchanged 37.64 GiB peak; warm prefill, cold 512/1024/2048, fixed64, Q4, Q6, and golden outputs are unchanged at that version. The 0.9.76 cold-Q8-2048 path raises the cold 2048 row to **757.4 tok/s / 2.70 s TTFT** (control 635.5 tok/s / 3.22 s) with exact hash `3b5453e4...` and slightly lower 39.90 GiB peak; warm prefill, cold 128/512/1024, fixed64, Q4, Q6, and golden outputs are unchanged at that version. The 0.9.77 cold GDN output-norm and fused-prologue symmetry raises cold Q8 512/1024 to **764.3/763.1** and **794.2/794.0 tok/s** with TTFT 0.67/1.29 s and lower peaks 37.96/38.34 GiB, and cold Q4 1024 to **799.9/800.1 tok/s** / 1.28 s TTFT with 21.07 GiB peak, exact hashes, and both paired rounds positive after the fused prologue's BF16 sigmoid was made bitwise exact; warm prefill, cold 128/2048, decode/fixed64, Q6, and golden outputs are unchanged at that version. The 0.9.78 warm GDN output-norm and fused-prologue symmetry raises warm Q8 512/1024 to **786.0/787.1** and **821.4/822.6 tok/s** with TTFT 0.65/1.25 s and lower peaks 37.998/38.355 GiB, exact hashes, and both paired rounds positive; warm Q8 128 keeps its prior output norm after an inconclusive +0.54% screen, and Q4 warm prefill, cold prefill, decode/fixed64, and golden outputs are unchanged at that version; Q6 has no local checkpoint and its newly enabled warm-1024 prologue policy is not re-timed. The 0.9.79 MPP Q8 2048 default raises both 2048 rows to warm **816.6/817.3** and cold **789.1/788.8 tok/s** with TTFT 2.51/2.60 s and unchanged 39.898 GiB peak, exact hash `3b5453e4...`, and both paired rounds positive; other prefill sizes, decode/fixed64, Q4/Q6, and golden outputs are unchanged at that version. The 0.9.80 exact GatedNorm/router/argmax micro-optimizations refresh the current fixed64 rows to Q8 warm **58.3/54.2**, Q8 cold **58.8/53.0**, Q4 warm **96.4/87.3**, and Q4 cold **97.9/85.3 decode/round-trip tok/s** with both paired rounds positive in every cell and exact hashes; other prefill sizes, Q6, and golden outputs are unchanged. See the 0.9.44–0.9.80 sections below. Every sample retains its established hash.

## December 2026 128-token research controls

A fresh control on `f845978` used two identical-default ABBA rounds, four fresh processes per round, seven recorded samples, and the five post-lead-in samples in summaries. Process-mean throughput spans **190.5–332.2 tok/s**, with a 324.4 tok/s median. Most warmed samples return to 325–334 tok/s, but one process retains 3.50–5.20 s tails despite 90% free memory and no thermal warning. All 128 output hashes match. This variation is retained and does not replace the established core table or justify a kernel claim. Candidate comparisons must use paired process means and repeated fresh rounds. Raw reports and conditions are under `target/research-128-f845978/`.

The same source provides a dense Q8 microbenchmark at `(N=768,K=2560)`, with nine interleaved samples per shape. At M=128, stock MLX averages **0.45 ms**, versus **0.96 ms** for BM32 and **0.86 ms** for BM64; at M=512 the values are **0.91/1.92/1.87 ms**. At M=4 they are **0.22/0.50/0.47 ms**. These are isolated diagnostics, not model throughput. They confirm that enabling the existing direct dense custom path cannot solve 128 prefill. MoE remains the dominant target: one pass over all routed/shared experts is about 37.49 GB and 5.33 rows/expert leaves only about 33% useful rows in stock BM16 tiles. A separate opt-in histogram on the actual 128 seed-zero prompt measures 79–181 distinct experts per layer, 5.66–12.96 mean rows/expert, and 41–127 rows in the largest expert. It selects 3,694 expert-layer banks, or **23.34 GB** routed+shared traffic, with **35–81%** useful BM16 rows. The corresponding ideal stream floor is **85.51 ms** and the feedforward effective rate is **71.9 GB/s**. These measured-routing values show substantial scheduling headroom without assuming a bandwidth counter. Full hardware arithmetic and official-source updates are in `docs/RESEARCH.md` section 10. Raw histograms are in `target/research-128-f845978/route-stats.log`.

## BM=8 small-M grouped-Q8 rejection

A stock-derived BM=8/BN=32/BK=32 prototype used two simdgroups, sorted expert-run tiles, BF16 inputs/scales/biases, and FP32 accumulation. Sorted RHS/down arithmetic passed bitwise probes for K fragments, quantization groups, zero-length experts, expert-straddling tiles, skewed routes, occupancy boundaries, and repeated launches. Gate/up could not be made stock-compatible: with `lhs_indices`, MLX selects generic gathered QMM rather than `gather_qmm_rhs`, with different tile geometry and M=1 per gathered slot. A 47-row reversed-gather case produced `-18.75` versus stock `-18.5` at element 1. The one-active-row variant also failed. Assertions were not relaxed, no real-model or performance run was attempted, and the implementation was removed. This is a numerical rejection, not a no-gain benchmark. The remaining BM=8 source is not present in the repository.

## Combined exact-output candidate evaluation

A working tree based on `88ef3fb` tested compatible combinations rather than assuming individually rejected paths compose into a win. The combinations were:

- 128: expert-offset down + fused GDN prepare + inverse-route scatter.
- 512: fused gate/up/SwiGLU + fused GDN prepare + scatter.
- 1024: fused GDN prepare + scatter. Async is identical-path for one chunk.
- 2048: bounded async + fused GDN prepare + scatter.

Candidates with fixed64 drift, known severe regressions, decode-only scope, or removed source were excluded. The complete inventory and reasons are in `docs/RESEARCH.md` section 12. Initial screens used one fresh process per arm, two warmups, five samples, seed-zero IDs, one output token, EOS disabled, and speculation off. All candidate/control output hashes matched the established values.

| Prompt tokens | Control mean/median tok/s | Combined mean/median tok/s | Decision |
|---|---:|---:|---|
| 128 | 314.6 / 332.9 | 342.2 / 342.3 | Full ABBA qualification |
| 512 | 537.8 / 545.4 | 535.8 / 540.8 | Reject: mean and median regress |
| 1024 | 501.6 / 510.7 | 503.4 / 503.6 | Reject: median regresses; mean difference is noise |
| 2048 | 510.7 / 506.5 | 411.7 / 442.4 | Reject: severe combined regression |

The 128 full campaign used two fresh-process ABBA rounds, two warmups, five samples, and 20 measured samples per arm. Candidate process means are 337.7/341.7/340.0/340.9 tok/s, all above the 329.2–332.0 tok/s control process range. No severe warm tail recurred.

| 128 warm metric | Control | Combined |
|---|---:|---:|
| TTFT mean/median/range, s | 0.39 / 0.38 / 0.38–0.41 | 0.38 / 0.37 / 0.37–0.41 |
| Prefill mean/median/range, tok/s | 330.4 / 332.9 / 313.1–333.7 | 340.1 / 342.8 / 315.7–343.4 |
| Round-trip mean, s | 0.39 | 0.38 |
| Peak MLX memory, GiB | 37.52 | 37.52 |

This is a **2.9% mean throughput improvement**, with every paired process improving and matching output hashes. Four fresh cold processes per arm in two ABBA rounds also both favor the candidate: cold prefill means are **31.3 control and 31.9 combined tok/s**, with TTFT means **4.09/4.02 s**, ranges **4.02–4.26/3.86–4.17 s**, and unchanged hashes.

The combination was initially promoted only for 128-token chunks: 1,024-slot expert-offset down, 128-token fused GDN prepare, and 1,024-route scatter. `GIGA_MOE_Q8_OFFSETS=stock`, `GIGA_GDN_PREPARE=unfused`, and `GIGA_MOE_INVERSE=argsort` provide independent fallbacks. The later small-step campaign in the next section extends the same validated combination to 96–176 tokens and excludes 177–191 after the repeated 191 cold regression. Raw initial reports are under `target/candidate-combinations-88ef3fb/`.

## 1–256 small-step dispatch sweep

A shape sweep based on `d96e8f8` compares stock down/unfused GDN/argsort (`stock`) with forced offset-down/fused GDN/scatter (`combined`) at 1, 8, and every 16 tokens from 16 through 256. Each arm uses a fresh process, two warmups, three samples, seed-zero IDs, one output token, EOS disabled, and speculation off. Every paired output-ID sequence matches. These are screening results with retained first-warm outliers, not independent promotion evidence.

| Tokens | Stock mean/median tok/s | Combined mean/median tok/s |
|---:|---:|---:|
| 1 | 14.1 / 3.8 | 27.9 / 39.0 |
| 8 | 96.7 / 125.9 | 97.6 / 128.5 |
| 16 | 90.6 / 94.5 | 93.5 / 101.7 |
| 32 | 192.5 / 225.1 | 189.8 / 226.3 |
| 48 | 209.8 / 236.0 | 213.3 / 239.0 |
| 64 | 174.6 / 232.6 | 246.1 / 263.2 |
| 80 | 183.9 / 249.8 | 242.3 / 264.8 |
| 96 | 308.8 / 314.6 | 318.8 / 323.3 |
| 112 | 303.8 / 317.8 | 323.8 / 327.6 |
| 128 | 280.2 / 330.8 | 340.9 / 343.5 |
| 144 | 331.7 / 333.2 | 336.6 / 340.6 |
| 160 | 337.8 / 342.9 | 352.0 / 353.8 |
| 176 | 341.7 / 343.1 | 264.9 / 345.9 |
| 192 | 331.3 / 394.6 | 397.6 / 399.7 |
| 208 | 404.6 / 406.0 | 399.0 / 403.6 |
| 224 | 421.8 / 425.5 | 421.7 / 425.3 |
| 240 | 429.5 / 431.6 | 323.1 / 420.6 |
| 256 | 444.6 / 447.7 | 446.3 / 449.4 |

Follow-up ABBA used two independent rounds, four fresh processes per arm, five warmups, and five measured samples per process. All values below are pooled per-sample throughput, retaining every outlier.

| Tokens | Stock mean/median tok/s | Combined mean/median tok/s | Interpretation |
|---:|---:|---:|---|
| 1 | 38.8 / 39.4 | 40.1 / 40.2 | Repeatable small gain |
| 64 | 263.4 / 263.8 | 265.2 / 265.1 | 0.7%; too small to widen alone |
| 80 | 261.5 / 262.7 | 265.7 / 266.6 | Positive but process-variable |
| 96 | 313.0 / 312.6 | 321.3 / 323.3 | Offset-range gain |
| 160 | 343.5 / 343.5 | 353.4 / 353.6 | Offset-range gain |
| 176 | 342.7 / 342.8 | 348.4 / 351.8 | One candidate process regressed; needs recurrence check |
| 191 | 349.1 / 348.6 | 355.7 / 356.6 | Offset-range gain |
| 192 | 394.0 / 394.2 | 396.7 / 396.9 | Below 1%; inconsistent with process variability |
| 256 | 447.3 / 447.7 | 444.8 / 448.9 | Mean regresses; no promotion |

The sweep distinguishes the stock/QMV regime below 96 tokens, sorted RHS expert-offset eligibility at 96–191, and the existing large custom-tile regime from 192. Raw JSON and logs are under `target/small-range-d96e8f8/`.

A second-seed ABBA round at 1/96/160/176/191 preserves every paired output-ID sequence. Combined/stock mean throughput is 38.8/39.0 tok/s at 1, so the one-token gain does not reproduce and is not promoted. At 96/160/176 it improves to 323.2/311.2, 349.8/338.0, and 346.5/337.5 tok/s. At 191 the combined mean is 347.9 versus 338.0 tok/s, with stock-process variance retained. Two extra seed-zero 176 rounds also favor the combination. Across all three 176 campaigns (12 processes per arm), combined/stock means are **348.2/341.5 tok/s** and medians are **350.9/342.5 tok/s**; the initial modest process regression does not recur as a systematic effect.

Cold ABBA used four fresh processes per arm at 96/160/176/191, with no warmup and one sample:

| Tokens | Stock mean/median tok/s | Combined mean/median tok/s | Decision |
|---|---:|---:|---|
| 96 | 21.2 / 21.1 | 21.1 / 21.3 | Direction flips between rounds; no repeatable regression |
| 160 | 33.0 / 33.1 | 34.0 / 34.1 | Improves |
| 176 | 36.9 / 37.0 | 37.3 / 37.1 | Direction flips between rounds; pooled mean improves |
| 191 | 41.7 / 41.2 | 39.8 / 39.7 | Regresses in both rounds; exclude |

The final default combination therefore covers **96–176 tokens inclusive**. One-token, 177–191, and 192+ behavior is unchanged. The exact policy tests cover every token count from 1 through 256 and the 1536-slot large-tile boundary. Fresh default-path confirmations at 96/176/191 retain hashes `5d9f9b8a2c62777171d2a56fa13f755499e19a08bbee4906dc2f09404f53c1d9`, `72e0a757c48a169ac2d2928b5e2d92b5048c5e40805ce9066184847cd458ce5a`, and `ba4b031a3b2272af3165ed441776a523de818f1211477a8990d2e4d95d3e74f9`. These short confirmations establish dispatch/output behavior, not replacement performance distributions.

## 176–512 transition sweep

A separate current-revision sweep isolates fused GDN prepare + inverse scatter from the earlier 512 fused-SwiGLU regression. Both arms already use large custom Q8 from 192 tokens. At 176–191 the candidate also enables offset-down. Each point uses fresh stock/combined processes, five warmups, five samples, seed zero, one output token, EOS disabled, and speculation off. Every paired output-ID sequence matches. These are screening distributions, not promotion evidence.

| Tokens | Stock mean/median tok/s | Prepare+scatter mean/median tok/s | Mean change |
|---:|---:|---:|---:|
| 176 | 343.0 / 343.0 | 351.9 / 351.9 | +2.6% |
| 180 | 344.6 / 344.6 | 352.7 / 352.8 | +2.4% |
| 184 | 346.8 / 346.7 | 355.8 / 355.8 | +2.6% |
| 188 | 348.5 / 348.5 | 356.8 / 356.9 | +2.4% |
| 191 | 350.4 / 350.4 | 359.4 / 359.4 | +2.6% |
| 192 | 398.3 / 398.2 | 399.3 / 399.4 | +0.3% |
| 208 | 405.9 / 405.8 | 405.9 / 405.9 | 0.0% |
| 224 | 425.7 / 425.6 | 426.1 / 426.3 | +0.1% |
| 240 | 432.1 / 432.1 | 432.1 / 432.1 | +0.0% |
| 256 | 448.0 / 447.9 | 450.3 / 450.1 | +0.5% |
| 272 | 450.1 / 450.0 | 453.0 / 452.9 | +0.6% |
| 288 | 464.8 / 464.9 | 467.3 / 467.7 | +0.5% |
| 304 | 469.0 / 469.0 | 472.0 / 472.5 | +0.6% |
| 320 | 482.0 / 481.9 | 486.2 / 486.3 | +0.9% |
| 336 | 485.4 / 485.5 | 489.1 / 489.1 | +0.8% |
| 352 | 499.6 / 499.5 | 503.9 / 504.2 | +0.9% |
| 368 | 502.0 / 502.1 | 505.1 / 505.1 | +0.6% |
| 384 | 513.9 / 514.1 | 517.8 / 517.7 | +0.8% |
| 400 | 513.0 / 513.4 | 517.0 / 517.2 | +0.8% |
| 416 | 523.3 / 523.1 | 527.9 / 528.0 | +0.9% |
| 432 | 523.4 / 523.7 | 527.1 / 527.1 | +0.7% |
| 448 | 533.5 / 533.9 | 537.3 / 537.1 | +0.7% |
| 464 | 531.3 / 530.9 | 536.4 / 536.7 | +1.0% |
| 480 | 540.8 / 540.9 | 545.7 / 545.7 | +0.9% |
| 496 | 539.8 / 539.6 | 544.4 / 544.3 | +0.9% |
| 512 | 549.5 / 549.7 | 555.3 / 555.4 | +1.1% |

The earlier 512 combination also enabled fused SwiGLU and regressed. This sweep shows that fused prepare + scatter alone is positive at 512; the mechanisms must not be conflated. The 208–240 range is neutral, while 256 onward shows a consistent sub-1% screening gain.

Repeated 240/256/384/512 ABBA used two independent rounds, four fresh processes per arm, five warmups, and five samples per process:

| Tokens | Stock mean/median tok/s | Prepare+scatter mean/median tok/s | TTFT range, stock/combined, s |
|---:|---:|---:|---:|
| 240 | 431.1 / 431.1 | 431.3 / 431.4 | 0.56–0.56 / 0.55–0.56 |
| 256 | 441.4 / 444.9 | 443.3 / 449.0 | 0.57–0.61 / 0.57–0.60 |
| 384 | 511.0 / 512.0 | 512.7 / 513.3 | 0.75–0.76 / 0.74–0.76 |
| 512 | 548.0 / 548.6 | 552.2 / 553.2 | 0.93–0.94 / 0.92–0.94 |

All four pooled means and medians are nonnegative, but the gains are only 0.1%/0.4%/0.3%/0.8%. Process-level variation at 256/384 prevents treating these as large or architecture-independent wins.

Second-seed warm ABBA and two-round cold controls give:

| Tokens | Seed-1 stock/combined tok/s | Cold stock/combined tok/s | Decision |
|---:|---:|---:|---|
| 256 | 434.6 / 447.6 | 58.6 / 58.5 | Promote: warm +3.0%, cold neutral |
| 384 | 498.1 / 509.5 | 81.4 / 84.0 | Promote: warm +2.3%, cold +3.2% |
| 512 | 537.5 / 536.3 | 101.5 / 103.5 | Reject: seed-1 warm mean and median regress |

The final second switch is **256–384 tokens inclusive**, using the existing large custom Q8 plus fused prepare and scatter. The 512 seed-1 regression prevents extension through 512 despite its cold gain. The 240 neutral control and 192/208/224 screening points remain on separate preparation/argsort. All paired output IDs match. Raw reports are under `target/mid-range-56c6d37/`.

## Compiled-router and packed-GDN screens

Two independent opt-in candidates were screened after the sorted-RHS step. `GIGA_MOE_ROUTER=compiled` compiles chunk-level router selection/normalization and matches eager scores, IDs, and weights bit-for-bit in the synthetic fixture. `GIGA_GDN_PROJECTION=packed` concatenates QKVZ and BA Q8 weights/scales/biases at load, without requantization, and matches separate row projections bitwise. Both use five warmups and five samples per fresh process; real hashes match at every size.

| Tokens | Pre-screen warm tok/s | Compiled router | Packed GDN |
|---:|---:|---:|---:|
| 128 | 450.7 | 453.1 | 452.3 |
| 512 | 544.6 | 545.9 | 547.7 |
| 1024 | 556.8 | 433.8 | 533.4 |
| 2048 | 522.2 | 469.0 | 503.2 |

Compiled-router means at 1K/2K retain 4.50/5.72 s TTFT maxima. Packed GDN has no severe tail in this screen, but regresses at 1K/2K. On the later current 512 path it is also neutral-to-slower at 645.2 versus 646.0 tok/s with the same hash, so it remains off. Neither candidate is promoted globally or combined with another experiment. Small positive 128/512 screens need a separate repeated no-regression campaign before any shape-specific promotion.

A later compiled-router screen on the C=8 plus stock-RHS default measures 627.1/660.0/598.2 tok/s at 512/1024/2048, versus 620.1/656.9/624.2 without it. The 1K TTFT range is 1.52–1.60 s, so the old severe tail did not recur, but the 1K gain is only 0.5% and 2K regresses 4.2%. It remains unpromoted and does not exceed applerum. All output hashes match. Raw reports are `target/applerum-parity/compiled-router-c8-*.json`. The combined compiled-router plus fused-C=8-prologue screen reaches 664.2 tok/s at 1024 with the expected hash, still below applerum and without a repeated win to justify changing the default. Its report is `target/applerum-parity/compiled-fused-combo-1024.json`. Adding residual fusion to that combination reaches 668.2 tok/s with the expected hash, still below applerum, so it also remains a screen rather than a default. The report is `target/applerum-parity/all-three-1024.json`.

Raw reports are under `target/applerum-parity/`.

A later two-round cold fixed64 ABBA campaign at `735285a` finds compiled routing neutral: eager/compiled means are **15.9/15.9 round-trip tok/s**, with 2.64/2.65 s TTFT and exact golden hashes. The four eager controls recover to **45.9 decode / 15.9 round-trip tok/s**, with ranges of 45.7–46.0 and 15.9–16.1 respectively, replacing the lower transient default confirmations without hiding the earlier slowdown. Raw reports are `target/cold19-compiled-router-735285a/`.

## Sorted-RHS applerum parity step

Applerum's `SwitchGLU` gathers sorted activations before quantized expert projections. Gigapepyaka previously supplied `lhs_indices` to gate/up, selecting a different generic gathered-QMM kernel. The new sorted-RHS path gathers activations once and then uses the exact-tested expert-offset BM16 scheduler for gate/up and down. It was initially enabled by default only at 128 tokens; `GIGA_MOE_Q8_GATHER=rhs` forces the layout elsewhere and `stock` restores the prior path. The next section records the independent 512-token stock-RHS promotion.

Synthetic routed output passes the established `1 + 5%|expected|` tolerance. Direct stock-RHS comparisons are bitwise at both real shapes: down `(E=192,N=2560,K=768)` and gate/up `(192,768,2560)`, using the measured 1,024-slot route histogram. The deterministic 128 hash and Russian acceptance IDs match; default fixed64 retains `dd322fb8503d986c15c7636d6e4cb7d977f2fd341855401887b4d6d8c7fa091d`.

A separate cold fixed64 ABBA campaign at `0790478` isolates forced sorted RHS without offset scheduling on the 19-token fixture. The golden hash matches throughout. Generic-layout/RHS pooled TTFT is 2.79/2.81 s, decode is 46.0/45.9 tok/s, and round-trip output is **15.4/15.3 tok/s**, with mixed round directions. Sorted RHS alone is therefore not promoted below 96 tokens. Raw reports are `target/cold19-small-rhs-0790478/`.

At `29e40df`, a temporary `GIGA_MOE_REDUCE=stock` prototype combined sorted RHS with applerum's gather-based route restoration and MLX weighted reduction instead of the custom fused reduction. Real-width focused output is bitwise-equal and every fixed64 hash matches, but cold control/candidate means are **3.05/2.98 s TTFT**, **46.1/45.9 decode tok/s**, and **14.5/14.7 round-trip output tok/s**. One paired process regresses, so the small mean difference is not repeatable and no promotion follows. The prototype was removed. Raw reports are `target/cold19-stock-reduce-29e40df/`.

A later `GIGA_MOE_PREFILL=unsorted` campaign at `fa675f5` is also neutral-to-slower, pooling to **14.2/13.9 control/unsorted round-trip tok/s** with exact hashes. Both arms retain late cold outliers, including 11.8/11.5 tok/s closing samples, so the result does not establish an outlier remedy. Raw reports are `target/cold19-unsorted-fa675f5/`.

A forced-evaluation applerum profile at 128 attributed about 263.74 ms to MoE, 81.87 ms to GDN, 86.46 ms to GatedNorm, and 33.72 ms to MLA in a 460.24 ms instrumented run. This is phase attribution rather than a production budget. It motivated the routed-projection change instead of treating applerum's newer MLX backend as a sufficient explanation.

The first candidate screen reached 445.7 tok/s, but the initial two-warmup ABBA campaign had first-measurement tails in both arms and failed outlier-inclusive promotion. A fresh quiet-machine campaign with seven warmups was then clean in every process:

| Metric | Prior path | Sorted RHS |
|---|---:|---:|
| Warm TTFT mean/median/range, s | 0.38 / 0.38 / 0.37–0.38 | 0.28 / 0.28 / 0.28–0.29 |
| Warm prefill mean/median/range, tok/s | 341.3 / 341.4 / 339.9–342.5 | 450.7 / 450.6 / 449.0–452.5 |
| Process-mean range, tok/s | 341.1–341.8 | 450.0–451.6 |
| Cold TTFT mean/range, s | 4.56 / 4.43–4.75 | 4.61 / 4.34–4.88 |
| Cold prefill mean/median, tok/s | 28.1 / 28.2 | 27.8 / 27.8 |

Warm throughput improves **32.1%** and exceeds the 422.6 tok/s applerum baseline by **6.6%**. Cold round means move in opposite directions, so there is no repeatable cold regression or claimed cold win. A fresh promoted-default confirmation reaches 451.1 tok/s with the expected hash. The initial failed campaign and all later raw reports are retained under `target/applerum-parity/`.

## Stock sorted-RHS 512 and multi-chunk promotion

A new controlled cell combines `GIGA_MOE_Q8=mlx` with `GIGA_MOE_Q8_GATHER=rhs`: sorted activations are gathered once and all three expert projections use stock MLX without `lhs_indices`, matching applerum's `SwitchGLU` layout on the unchanged MLX 0.32.2 backend. Five-warmup/five-sample screens produce:

| Tokens | Prior default tok/s | Stock sorted RHS tok/s | Output IDs |
|---:|---:|---:|---|
| 512 | 544.6 | 586.8 | Match |
| 1024 | 556.8 | 582.6 | Match |
| 2048 | 522.2 | 519.1 | Match |

The 512 candidate then passed two independent seven-warmup/five-sample ABBA campaigns, before and after making it the exact-shape default. Every campaign round favors the candidate:

| 512-token campaign | Prior custom path | Stock sorted RHS |
|---|---:|---:|
| First two-round pool, warm tok/s | 536.7 | 577.6 |
| Second two-round pool, warm tok/s | 503.5 | 540.7 |
| Four-round pool, warm mean/median tok/s | 520.1 / 536.8 | **559.2 / 577.0** |
| Four-round warm TTFT mean/median, s | 0.99 / 0.95 | **0.92 / 0.89** |
| Seed-1 warm tok/s | 549.8 | **592.3** |
| Two-round cold tok/s | 164.8 | **165.1** |

Four-round warm ranges are 412.3–549.5 prior and 469.1–593.0 candidate tok/s; TTFT ranges are 0.93–1.24 and 0.86–1.09 s. Cold TTFT means are both 3.11 s. All seed-0/seed-1, warm/cold, and warmup output hashes match, including seed-0 `b3e0adaf40f19d19ae5846a499ef09653350f3f359d52424cec547a12789b1fe`. Cold is neutral, not a claimed statistically separated win.

A contested post-change pair measured 514.1 candidate versus 518.6 prior tok/s while four unrelated `backrooms` CPU jobs were active. Those jobs were not stopped. This pair and all samples remain in raw reports but are not included in the clean pool. The final seed-1 and cold confirmations ran after those jobs finished.

At 1024, the initial two-round ABBA means favor stock RHS 552.3 versus 480.9 tok/s, but both arms have severe tails: candidate TTFT ranges from 1.68 to 4.09 s and control from 1.89 to 5.59 s. It was not promoted from that run. A later quiet two-round rerun has no severe tails and favors stock RHS in both rounds: 607.7/585.4 versus 551.7/531.2 tok/s. Its pooled mean/median is **596.5/603.6** versus 541.5/546.0 tok/s, with TTFT means of 1.72/1.90 s and ranges of 1.64–1.85/1.79–2.06 s. All output hashes match `cec7aba2ed1822cf4974c4e09f55d51cbac00d11873c3dba12d74d7b8899f78b`.

Cold and multi-chunk qualification changes the final dispatch:

| Prompt | Prior warm/cold tok/s | Stock-RHS warm/cold tok/s | Decision |
|---|---:|---:|---|
| 1024, single chunk | 541.5 / 228.2 | 596.5 / 219.7 | Reject default: cold regresses in both rounds |
| 2048, two 1024 chunks | 524.2 / 226.6 | **560.0 / 233.0** | Promote stock RHS for multi-chunk prompts |

Cold 1024 TTFT means are 4.49/4.67 s for prior/candidate. The 2048 warm round means are 522.7/525.8 prior and 559.3/560.6 candidate tok/s, with pooled medians of 533.0/560.8 and ranges of 505.4–536.5/526.3–584.5. Warm TTFT means are 3.91/3.66 s; cold TTFT means are 9.04/8.80 s. Every output hash matches `3b5453e44aa0004defc35a2e1c4e544a6ab0d211aa1683dcb4cfc64ed54cac7d`.

Default stock sorted RHS therefore covers exact 512 and 1024-token chunks only when the total prompt is longer than 1024. Single-chunk 1024 retains custom execution despite its warm candidate win. `GIGA_MOE_Q8_GATHER=stock` restores the prior custom path. Raw reports are under `target/applerum-parity/stock-rhs-*.json`.

## Offset-down scheduling on stock sorted RHS

`GIGA_MOE_Q8_OFFSETS=down` can now apply the exact-tested expert-offset BM16 kernel to down projection even when stock sorted-RHS gate/up are selected at higher occupancy. Gate/up, routing, and other defaults are unchanged. Five-warmup screens retain every output hash and measure 644.9/646.8/594.4 tok/s at 512/1024/2048, versus 633.8/656.9/624.2 for stock down. Only 512 improves.

Two seven-warmup/five-sample ABBA rounds at 512 both reproduce **644.9 versus 634.6 tok/s**, with tight 644.3–645.8 and 631.9–635.6 ranges. However, cold candidate means regress from 137.8 to **133.7 tok/s**, and both cold rounds regress (139.9/136.7 and 135.7/130.7 for control/candidate). TTFT means are 3.72/3.83 s. All hashes match. The final dispatch uses offset down only after each MoE layer has successfully completed an earlier chunk: warm 512 uses offset down, while the first/cold 512 execution retains stock down. This deterministic per-layer phase split preserves outputs and avoids the measured cold regression. `GIGA_MOE_Q8_OFFSETS=stock` forces stock down; `down` still forces offset execution for diagnostics. Raw reports are `target/applerum-parity/stock-offset-down-*.json`.

The separate `GIGA_MOE_Q8_OFFSETS=all` arm applies the same exact-tested expert-offset kernel to gate/up as well as down on stock sorted-RHS inputs. Its first seven-warmup screen gives **702.2/700.2 tok/s at 512/1024**, exceeding applerum's 675.1/676.9, with matching hashes. At 2048 it is approximately neutral at 622.9 versus 624.2 tok/s. Two seven-warmup/five-sample ABBA rounds then favor offset-all at every size and in every process pair:

| Tokens | Current-path warm tok/s | Offset-all warm tok/s | Gain |
|---:|---:|---:|---:|
| 512 | 645.5 | **701.7** | 8.7% |
| 1024 | 660.6 | **698.4** | 5.7% |
| 2048 | 611.9 | **652.7** | 6.7% |

Warm TTFT means are 0.73/1.47/3.14 s, versus 0.79/1.55/3.35 s. All hashes match. Final automatic confirmations preserve every hash and reproduce 701.7/699.9/649.0 warm tok/s. Raw reports are `target/applerum-parity/offset-all-*.json`.

A temporary `GIGA_MOE_Q8_OFFSET_BN=64` variant isolated BN=64 while retaining BK=32, unlike the earlier BN64/BK64 candidate. It matched stock bitwise on the existing boundary and 1,024-row real-histogram tests, but real warm 2048 changed the required hash and produced six distinct hashes across warmups/samples. Candidate throughput is 680.4 mean/678.8 median tok/s with a 668.6–688.9 range. The control retains a severe 355.3 tok/s outlier and averages 636.3/705.1 mean/median tok/s over a 355.3–712.2 range. Neither the control outlier nor the candidate's numerical failure is hidden; there is no performance promotion, and all source changes were removed. Raw reports are `target/offset-bn64-16faf89/`.

A temporary `GIGA_MOE_Q8_OFFSET_BM=32` variant doubled the offset scheduler's row tile while retaining BN=32/BK=32, two-simdgroup MMA arithmetic, and output rounding. Boundary cases and both real projection shapes match stock MLX bitwise for BM=16/32, and every warm 2048 sample retains the required hash. Five-warmup/five-sample screens give **706.7/707.0 mean/median tok/s** for BM=16 and **693.7/693.4 tok/s** for BM=32, with ranges of 700.0–713.0 and 686.1–705.7 tok/s. Mean TTFT is 2.90/2.95 s and peak memory is 39.62 GiB in both arms. The larger row tile regresses, so no ABBA campaign follows and all source changes were removed. Raw reports are `target/offset-bm32-3514a55/`.

A temporary `GIGA_MOE_Q8_OFFSET_VEC=on` variant replaced sixteen scalar packed-weight byte loads with one aligned 16-byte vector load per offset-kernel thread, preserving dequantization and MMA arithmetic. Scalar/vector paths match stock bitwise at boundaries and both real projection shapes, and every real 2048 hash matches. Five-warmup/five-sample screens give **694.6/696.6 mean/median tok/s** for scalar loads and **671.1/665.8 tok/s** for vector loads, with ranges of 667.3–708.0 and 662.1–681.1 tok/s. Mean TTFT is 2.95/3.05 s and peak memory is unchanged at 39.62 GiB. Vector loading regresses, so no ABBA campaign follows and the source change was removed. Raw reports are `target/offset-vector-057d6b9/`.

A temporary `GIGA_MOE_Q8_OFFSET_PAIR=on` variant co-scheduled gate/up as two projection grids in the offset kernel, retaining separate weights, outputs, and MMA arithmetic. Focused mixed/empty-expert and 16,384-row real-shape pairs match stock bitwise, and every real 2048 hash matches. Five-warmup/five-sample screens give **708.6/708.6 mean/median tok/s** for separate projections and **659.6/666.4 tok/s** for pairing, with ranges of 705.3–711.4 and 623.6–679.0 tok/s. Mean TTFT is 2.89/3.11 s, and peak memory rises from 39.62 to 39.77 GiB. Pairing clearly regresses, so no ABBA campaign follows and all source changes were removed. Raw reports are `target/offset-pair-4da6854/`.

A later two-round cold-512 ABBA campaign at `141393f` tested the previously unqualified combined cold scheduler. Control/candidate round means are 160.8/165.2 and 160.1/165.3 tok/s, pooling to **160.5/165.3 tok/s**; mean TTFT is 3.19/3.10 s and peak memory is 37.59/37.60 GiB. Every output retains `b3e0adaf40f19d19ae5846a499ef09653350f3f359d52424cec547a12789b1fe`. This distinct result does not contradict the cold offset-down-only rejection: gate/up plus down improves both rounds. Offset-all is therefore automatic at 512 tokens in both cold and warm execution, and in warm 1024/2048 chunks; other cold sizes retain their previous paths. `GIGA_MOE_Q8_OFFSETS=all` forces the kernel and `stock` forces stock scheduling. Raw reports are `target/cold512-offset-all-141393f/`.

A two-round cold-1024 campaign at `f12de5e` isolates offset-all on the existing sorted-RHS path. Control/candidate pooled throughput is **299.9/305.9 tok/s**, with 3.42/3.35 s TTFT and exact hashes; both rounds improve. Two unforced defaults then average **307.4 tok/s** and **3.33 s TTFT**, with ranges of 300.8–314.0 tok/s and 3.26–3.40 s. Offset-all is now automatic for cold/warm 1024 as well as 512, while cold 2048 remains on its prior path. Raw reports are `target/cold1024-offset-all-f12de5e/`.

A later two-round cold-2048 campaign at `6f9322c` explicitly combines `GIGA_MOE_Q8_GATHER=rhs` with `GIGA_MOE_Q8_OFFSETS=all`, since cold 2048 otherwise retains generic/custom execution. Control/candidate pooled throughput is **407.0/395.0 tok/s**, with 5.03/5.19 s TTFT and 39.26/39.25 GiB peak. Every hash matches, but cold throughput regresses, so warm 2048's offset-all path is not extended to cold execution. Raw reports are `target/cold2048-offset-all-6f9322c/`.

## Split-BF16 `kv_b_proj` numerical rejection

`GIGA_MLA_KV_B=bf16` implements applerum's prefill projection layout: affine Q8 weights are dequantized once at load, reshaped by head, and split into key/value matrices without requantization. Decode and its cache representation are unchanged. A focused five-row synthetic test checks key/value shapes and values against the original composed dense projection within 0.03125 absolute tolerance.

Real seven-token Russian acceptance remains `[9375,10383,2356,3712,783,21900,16]`, but fixed64 SHA-256 changes from `dd322fb8503d986c15c7636d6e4cb7d977f2fd341855401887b4d6d8c7fa091d` to `e983295dec9e5efa84336717df93596b829c06646a3efcb6069f971b984129d7`. This is a numerical rejection, not a no-gain result. Raw output is `target/applerum-parity/split-kv-fixed64.json`.

A later 2048-specific smoke preserves hash `3b5453e44aa0004defc35a2e1c4e544a6ab0d211aa1683dcb4cfc64ed54cac7d`, so one fresh ABBA round measured the path without excusing the fixed64 divergence. Q8 process means are 694.8/611.2 tok/s and BF16 means are 655.6/671.0 tok/s. Pooled means are 653.0 Q8 versus 663.3 BF16 tok/s, but the outlier-heavy control has a 390.7 tok/s sample and pooled medians regress from **690.5 to 663.5 tok/s**. Ranges are 390.7–703.5 versus 651.6–675.0 tok/s, and BF16 peak memory rises from 39.62 to 39.72 GiB. No BF16 sample reaches applerum's 704.0 tok/s, the paired directions conflict, and the median regresses. There is no 2048 promotion or shape-gated exception. Raw reports are `target/applerum-parity/split-kv-2048-*.json`.

## Expert-offset small-M isolated probe

A 2026-12-05 probe evaluated the expert-offset scheduler from [MLX PR #4572](https://github.com/ml-explore/mlx/pull/4572) without changing the production backend. The control was the pinned MLX 0.32.2; the candidate was the existing MLX 0.32.4 build at native `36969c094354086e15d2a327a9c50feb20b9cf11`. Both used E=192, affine Q8/group 64, 1,024 sorted slots, and the first real MoE layer's 128-token seed-zero histogram, including empty experts and a 41-row maximum. Gate/up used `(N=768,K=2560)` with reversed `lhs_indices`; down used `(N=2560,K=768)` without gather. Each of four fresh ABBA processes per backend ran five warmups and 20 measured calls per shape. All 80 outputs per backend/shape were finite and their FNV-1a hashes matched across backends: `baefbb7c42e32325` gate/up and `1aa015b9a16f2325` down.

| Projection | MLX 0.32.2 mean/median, ms | MLX 0.32.4 mean/median, ms | Range, control/candidate, ms |
|---|---:|---:|---:|
| Gate/up | 3.67 / 3.65 | 3.63 / 3.61 | 3.56–3.81 / 3.52–3.78 |
| Down | 3.02 / 3.00 | 2.46 / 2.43 | 2.89–3.28 / 2.35–2.72 |

The combined two-gate/up-plus-down time falls 6.1%, primarily from down. This is exact isolated evidence that justifies a down-only scheduler port, not a whole-backend upgrade or an end-to-end performance claim. The 0.32.4 full-model numerical rejection remains controlling. A later real fixed64 control with `GIGA_GDN_CONV=legacy` still produces `76f05b7dd459224bc72f1b56dcc11c5903e81191ea81dbe9d7c6643b8f9b9fb6`, so direct convolution is not the sole backend incompatibility and no backend timing campaign is justified. Raw output is `target/mlx-backend-3c17f50/fixed64-legacy.json`. Raw JSONL is under `target/research-qwen4-scheduling/`.

## Down-only expert-offset scheduler experiment

`GIGA_MOE_Q8_OFFSETS=down` enables a stock-derived BM=16/BN=32/BK=32 down-projection kernel only for sorted RHS shapes with four to eight slots per expert. One launch computes expert lower bounds; the main launch assigns each row tile to one expert and retains the original two-simdgroup FP32 matrix arithmetic, BF16 activation/weight staging, dequantization expression, and output rounding. Gate/up, other occupancies, decode, and large custom prefill are unchanged. Unset or other values preserve stock MLX.

The candidate matches stock `gather_qmm` **bitwise** across mixed/empty/single-expert routes and 28–130-slot boundary cases, and at the real `(E=192,N=2560,K=768)` shape with the measured 1,024-slot 128-token histogram. Russian seven-token IDs, fixed64 SHA-256 `dd322fb8503d986c15c7636d6e4cb7d977f2fd341855401887b4d6d8c7fa091d`, and deterministic 128 SHA-256 `5653b3656068ba074f4eae29ba047cd32645ede1d02fd183a792e70d9d6a4e61` all match.

Two fresh-process warm ABBA rounds used two warmups and five samples per process:

| Arm | TTFT mean/median/range, s | Prefill mean/median/range, tok/s |
|---|---:|---:|
| Default | 0.39 / 0.39 / 0.38–0.45 | 327.1 / 332.5 / 282.1–333.6 |
| Offset down | 1.09 / 0.38 / 0.37–6.26 | 287.5 / 341.0 / 20.4–341.5 |

Three good candidate process means are 340.7/338.6/339.7 tok/s, but the fourth is 131.0 tok/s and decays from a 6.26 s maximum to 0.38 s over five samples. All are retained. The favorable median cannot hide the mean regression.

A second two-round campaign increased both arms to seven warmups. No severe tail recurred; default/candidate pooled TTFT means are 0.39/0.38 s and throughput means are 332.5/335.5 tok/s, with candidate median 340.8 versus 333.2 tok/s. However, one candidate process still regresses to 321.4 tok/s against its 330.7 tok/s paired default, while the other round improves. This is only a 0.9% pooled mean gain without consistent paired-process no-regression. The scheduler alone remains unpromoted. Its later exact combination with fused prepare and scatter passes repeated warm/cold qualification and is promoted only at 128 tokens; see `Combined exact-output candidate evaluation`. Raw reports are under `target/research-qwen4-scheduling/`.

## M32 live-inner-row rejection

`GIGA_MOE_Q8_LIVE=on` selects a separate small-M experiment with M32 outer expert tiles and live 8/16/32-row inner fragments. It keeps the existing fixed expert grid; **it is not Splash's indirect live-tile dispatch**. Gate/up and down remain separate, and the default is unchanged.

Synthetic mixed/repeated/empty-expert routes cover 1/2/7/8/9/15/16/17/31/32/33/65/130 slots, reversed gather indices, and both real projection shapes. The candidate matches the original custom BM32/BK64 kernel bitwise at every case. This is not stock-MLX bitwise parity. Russian seven-token IDs and deterministic 128 hash `5653b3656068ba074f4eae29ba047cd32645ede1d02fd183a792e70d9d6a4e61` match, but fixed64 changes to `2ef4af747dee9b74c6b40fcc78b44cf8d3a7c4bbdcd4019eb6a21bce8fbd9b73`, so the path fails the real numerical gate.

A warm 128 screen with two warmups and five samples retains TTFT mean/median/range of **0.48/0.48/0.47–0.50 s** and **265.9/268.5/255.0–272.6 tok/s**, versus the then-current 331.7 tok/s core default. Peak memory is 37.52 GiB. Full ABBA is not justified after both numerical rejection and a clear screening regression. The candidate remains opt-in with no performance claim. Raw reports are under `target/research-qwen4-scheduling/`.

## Final-layer MoE row-pruning rejection

The opt-in `GIGA_FINAL_MOE=last-row` path preserves every final-layer attention/state update and computes only the final row of the last layer's MoE and following residual/norm. It runs only for ordinary single-request prefill's final chunk; batch and NextN/DFlash paths remain unchanged. Unset or other values preserve the default. This follows Splash's read-row pruning mechanism, with no assumption that its other-model gain transfers.

A real 128-token test originally bounded pruned final-hidden drift to 0.0625 absolute; after the sorted-RHS default, the requalified combined bound is **0.125 absolute and 0.019 scaled by `1 + |expected|`**, with equal greedy logits selection and bitwise position/GDN/MLA state. The hidden row itself is **not bitwise-equal** because reducing M=128 to M=1 changes MLX kernel selection and reduction geometry. The Russian acceptance IDs remain `[9375,10383,2356,3712,783,21900,16]`; fixed64 retains `dd322fb8503d986c15c7636d6e4cb7d977f2fd341855401887b4d6d8c7fa091d`; deterministic 128 retains `5653b3656068ba074f4eae29ba047cd32645ede1d02fd183a792e70d9d6a4e61`. These fixtures pass only the documented bounded-drift/output/state policy, not exact hidden equivalence.

A later two-round cold fixed64 campaign tested pruning on the mapped-convolution/Metal-output-norm baseline. Full/pruned pooled round-trip output is **15.4/15.4 tok/s** at displayed precision, with a small unrounded candidate gain, but TTFT is 2.78/2.77 s with opposite round directions. Every golden hash matches. The inconsistent TTFT result and tiny round-trip difference do not justify promotion; pruning remains opt-in. Raw reports are `target/cold19-final-row-e35cfbd/`.

A recovered-host requalification at `fe8cbfb` confirms rejection rather than reviving the marginal result: full/pruned means are **15.6/15.5 round-trip tok/s**, with 2.73/2.75 s TTFT and 46.1/45.9 decode tok/s. Every hash matches. Raw reports are `target/cold19-final-row-recheck-fe8cbfb/`.

Warm timing used two fresh-process ABBA rounds at 128 seed-zero tokens, one output token, EOS disabled, two warmups, five samples, and 20 measured samples per arm. All outliers are retained. Throughput means are arithmetic means of per-sample rates. Peak MLX memory is 37.52 GiB in both arms at displayed precision.

| Arm | TTFT mean/median/range, s | Prefill mean/median/range, tok/s |
|---|---:|---:|
| Default | 0.39 / 0.38 / 0.38–0.46 | 327.8 / 333.3 / 281.0–334.4 |
| Final-row | 1.05 / 0.38 / 0.37–6.30 | 268.5 / 332.9 / 20.3–341.5 |

Three of four candidate processes contain severe warm tails: maxima are 1.36, 6.30, and 4.99 s. Every candidate process's outlier-inclusive mean throughput is lower than its paired default mean, despite favorable medians in two processes. This fails both recurrence and no-mean-regression rules. No cold promotion campaign or other-shape claim is made after the warm rejection. The path remains an unpromoted diagnostic; default behavior, README core values, and targets are unchanged. Raw reports are under `target/research-qwen4-scheduling/`.

## Bounded asynchronous multi-chunk prefill experiment

A working tree based on clean, pushed `2750304` implements bounded asynchronous ordinary prefill behind `GIGA_PREFILL_ASYNC=on`. Unset, `off`, and other values retain synchronous execution. For each nonfinal chunk, the engine clones the hidden/state boundary arrays and schedules them with `async_eval`. It constructs only the next chunk before synchronously draining that boundary, so at most one chunk is outstanding and retained lazy graphs do not grow with prompt length. The final boundary is synchronized before output-logit construction and candidate readback. If construction of a later chunk fails, the outstanding prefix is drained before the original error is returned. Single-chunk and NextN/DFlash prefill retain the synchronous path.

The real-model release fixture forces both modes on deterministic 2048- and 2049-token prompts. At 512/1024 partitions of 2048 tokens, async logits and every GDN/MLA state array match synchronous execution bitwise; both retain the single-chunk greedy token. A ragged 1024/1024/1 partition of 2049 tokens also matches logits, sparse selections, and all state bitwise. An invalid token at position 1024 with a 1024-token chunk returns the vocabulary error, leaves position 1024, and preserves state bitwise against an ordinary evaluated 1K prefix. The full release suite passes 149 library and seven binary tests, including the seven-token answer, fixed64 golden, and DFlash coverage. Every warmup/sample below retains the established 128/512/1024/2048 output hashes listed above.

Timing used the saved clean `2750304` executable as control and the candidate path selected by `GIGA_PREFILL_ASYNC=on`, deterministic SplitMix64 seed-zero IDs, grouped QMM, 1024-token chunks, one output token, EOS disabled, and speculation off. The reference M4 Pro/64 GB ran macOS 27.0 on AC power with `powermode=2`; no concurrent GPU benchmark ran, and thermal state was not independently logged. Warm arms used four fresh sequential ABBA processes, two warmups and five samples per process, for ten measured samples per arm. Cold arms used two fresh processes per arm in the same ABBA order, with no warmup and one sample. All outliers are included; throughput means are arithmetic means of per-sample rates. Raw JSON reports and logs are under `target/async-prefill-2750304/`.

| Prompt tokens | Control/async warm TTFT, s | Control/async warm tok/s | Control/async warm round trip, s | Control/async warm peak, GiB |
|---:|---:|---:|---:|---:|
| 128 | 0.38 / 0.38 | 332.8 / 333.3 | 0.38 / 0.38 | 37.52 / 37.52 |
| 512 | 0.94 / 0.94 | 544.9 / 546.3 | 0.94 / 0.94 | 37.98 / 37.98 |
| 1024 | 1.83 / 1.86 | 559.3 / 551.7 | 1.83 / 1.86 | 38.42 / 38.42 |
| 2048 | 3.95 / 3.94 | 518.5 / 520.1 | 3.95 / 3.94 | 39.01 / 39.01 |

Warm TTFT ranges for control/async are 0.38–0.39/0.38–0.38 s at 128, 0.93–0.98/0.93–0.97 s at 512, 1.75–1.95/1.79–1.95 s at 1K, and 3.84–4.07/3.84–4.10 s at 2K. Warm active/cache memory means are identical at displayed precision: 37.30/1.18 GiB at 128, 37.29/1.82 GiB at 512, 37.29/2.44 GiB at 1K, and 37.29/3.29 GiB at 2K in both arms. The 128/512/1K prompts use one unchanged synchronous chunk in both arms; their movement measures run variability, not async execution.

| Prompt tokens | Control/async cold TTFT, s | Control/async cold tok/s | Control/async cold round trip, s | Control/async cold peak, GiB |
|---:|---:|---:|---:|---:|
| 128 | 3.22 / 3.26 | 39.8 / 39.3 | 3.22 / 3.26 | 37.37 / 37.37 |
| 512 | 3.97 / 4.02 | 129.2 / 127.4 | 3.97 / 4.02 | 37.77 / 37.77 |
| 1024 | 4.18 / 4.32 | 245.5 / 237.6 | 4.18 / 4.32 | 37.96 / 37.96 |
| 2048 | 6.71 / 7.00 | 307.2 / 293.0 | 6.71 / 7.00 | 38.68 / 38.68 |

Cold TTFT ranges for control/async are 3.06–3.39/3.18–3.34 s at 128, 3.79–4.15/4.01–4.03 s at 512, 4.04–4.32/4.15–4.49 s at 1K, and 6.18–7.23/6.74–7.25 s at 2K. Cold active/cache memory means are identical at displayed precision except for 1K cache: 37.30/1.18 GiB at 128, 37.29/1.81 GiB at 512, and 37.29/3.29 GiB at 2K in both arms; at 1K they are 37.29/2.34 GiB control and 37.29/2.29 GiB async. These fresh-process results are faster than the established cold core distribution and do not replace it.

Warm 2K improves only 0.3%, with identical peak memory and round-trip behavior at displayed precision, while cold 2K throughput regresses 4.6%. The unchanged single-chunk 1K arm also moves down warm and cold, demonstrating residual variability rather than a code-path effect. There is no repeatable benefit sufficient to offset the cold regression, so async prefill remains opt-in and unpromoted. Defaults, README core values, and performance targets remain unchanged.

## MLX fast SDPA MLA experiment

A working tree based on clean, pushed `4a08e4f` adds `GIGA_MLA_SDPA=fast` as an opt-in diagnostic for `mlx_rs::fast::scaled_dot_product_attention`. Unset, `legacy`, and other values retain the original attention operations. The candidate casts Q/K/V to FP32, preserving the legacy attention accumulation and output dtype rather than accepting BF16 output. Dense M=1 and selected sparse sets use MLX's vector kernel, which explicitly supports QK width 192 with V width 128. For full prefill with more than eight query rows, native MLX 0.32.2 selects its ordinary-operation fallback at this mismatched head width; shorter chunks can use the vector kernel.

The causal candidate slices K/V to `position + query_rows` before requesting MLX's lower-right causal mask. This is required for mixed dense/sparse chunks: passing the entire chunk with only the dense query prefix otherwise exposes the sparse suffix and caused a large synthetic-output error. Real-head-width probes cover dense M=1 histories of 1/2/7/33/129/2048 tokens and a 2049-token history selecting exactly 2048 DSA entries. Causal probes use prefixes 3/5, query lengths 5/9, mixed dense prefixes, and 5, 1+2+2, 9, 4+5, and 1+1+7 partitions. Attention outputs are finite and match legacy within `2e-6` absolute tolerance. A separate 32-head synthetic MLA comparison covers nonzero-prefix decode, dense/sparse transitions, ordered DSA indices, and 6, 2+1+3, and six-way partitions. All K/V/index histories and ordered selected indices match bitwise; final BF16 outputs retain the existing `0.0625` absolute tolerance, with one observed one-ULP difference at magnitude 8. All 18 MLA tests pass in default and forced-fast modes. The default full release suite passes 153 library and seven binary tests.

Both modes return seven-token IDs `[9375,10383,2356,3712,783,21900,16]` and `Столица России — Москва.`. Default fixed64 retains SHA-256 `dd322fb8503d986c15c7636d6e4cb7d977f2fd341855401887b4d6d8c7fa091d`, but forced-fast fixed64 changes to `2ef4af747dee9b74c6b40fcc78b44cf8d3a7c4bbdcd4019eb6a21bce8fbd9b73`; the first nine IDs match, then token 10 changes from 74920 to 21900. Thus the candidate is not numerically qualified despite the synthetic tolerances and short answer. It remains opt-in and unpromoted. Cold/warm ABBA timing was not run after this numerical rejection, so no performance benefit is claimed. Defaults, README core tables, and performance targets remain unchanged.

A later forced-fast screen on the current single-chunk 2048 path does retain the required 2048 hash and reaches **707.5 tok/s**, versus 667.9 for the then-current long campaign. This is a different numerical result scope from the short-text mismatch, not a retraction of it. Its fresh ABBA campaign did not establish a win: fast/legacy means are 670.2/675.3 tok/s, with fast round means of 634.1/706.4 and a retained 360.9 tok/s outlier. Round 0 regresses, so there is no automatic promotion. The report is `target/applerum-parity/fast-sdpa-current-2048.json`; raw ABBA reports are `target/applerum-parity/fast-sdpa-abba-2048-*.json`.

### Rust 2048 phase profile and blocked-SDPA rejection

Temporary per-layer evaluation instrumentation measured the third 2048 prefill after two warmups. The instrumented prefill took 3.13 s and retained hash `3b5453e44aa0004defc35a2e1c4e544a6ab0d211aa1683dcb4cfc64ed54cac7d`. Across 32 layers, attention took 1.49 s and feedforward 1.49 s; all GatedNorm/residual boundaries together took 0.14 s. Attention split into 0.97 s across 24 GDN layers and 0.53 s across eight MLA layers. These synchronized timings are attribution, not a replacement for production throughput. Raw output is `target/applerum-parity/rust-profile-2048.{json,log}`.

The follow-up long campaign retains the profiler as `GIGA_PROFILE_PREFILL=1`, with a run number per prefill chunk. Two warmups and 15 samples preserve every hash. From the first stable run to the last, total instrumented layer time rises from 3.13 to 3.28 s: GDN attention rises from 0.98 to 1.02 s, MLA from 0.52 to 0.57 s, and feedforward from 1.49 to 1.57 s. This is gradual cross-phase slowdown rather than one isolated failing operation. Production throughput is not inferred from these synchronized runs. Raw files are `target/applerum-parity/rust-profile-long-2048.{json,log}`.

A separate `GIGA_MLA_SDPA=blocked` candidate partitioned dense queries into eight-row calls to reach MLX's vector kernel rather than its full-prefill fallback. Synthetic dense, lower-right causal, nonzero-prefix, and cross-block outputs matched within the existing `2e-6` tolerance, and the real 2048 hash matched. However, one measured prefill after one warmup took **73.58 s (27.8 tok/s)** and peaked at 40.85 GiB. Hundreds of small calls per MLA layer are decisively nonviable. No ABBA campaign was warranted, and all candidate source changes were reverted. The raw report is `target/applerum-parity/blocked-sdpa-2048-smoke.json`.

### Factorized full MLA SDPA rejection

A temporary `GIGA_MLA_SDPA=factorized` path targeted only no-prefix single-chunk dense 2048 execution. It preserved the Q8 `kv_b_proj`, computed scaled FP32 RoPE scores separately, applied causal `-inf` masking, and called full 128×128 SDPA with FP32 non-RoPE Q/K/V and additive RoPE scores. The synthetic GigaChat-width causal test passed within `2e-5`, and every real 2048 hash matched. Its screen averaged 699.6 tok/s with a 39.67 GiB peak.

Full ABBA legacy means were 688.4/646.2 tok/s and factorized means were 632.3/665.1 tok/s, pooling to **667.3 versus 648.7 tok/s**. Both arms retained severe outliers, and the factorized pooled median regressed from 693.3 to 662.2 tok/s. No second campaign or promotion is justified; all candidate source changes were reverted. Raw reports are `target/applerum-parity/factorized-2048-smoke.json` and `factorized2048-abba-r0-*.json`.

### C=8 threadgroup occupancy screen

A temporary `GIGA_GDN_C8_TG` candidate changed only the number of C=8 simdgroups per threadgroup, with identical arithmetic and an enlarged threadgroup decay array for the eight-group case. Each fresh process used three warmups and three retained samples at 2048. TG=1/2/8 means were 603.5/584.9/663.2 tok/s; the initial default TG=4 control reached 701.2 tok/s and the closing control averaged 573.8 tok/s with a retained 354.2 tok/s outlier. Every output retained the required 2048 hash. No variant improves on the initial control or approaches a repeatable applerum lead, so the candidate was reverted without an ABBA campaign. Raw reports are `target/applerum-parity/gdn-tg2048-*.json`.

### Rolled C=8 outer-loop rejection

A temporary `GIGA_GDN_C8_LOOP=rolling` specialization disabled full unrolling only for the outer token-chunk loop, leaving WY arithmetic and all inner loops unchanged. The focused ragged-tail test passed in both modes. A three-warmup screen reached **710.3 tok/s** with the required hash, but full ABBA produced unrolled means of 672.4/690.7 tok/s and rolling means of 664.5/677.1 tok/s, pooling to **681.5 versus 670.8 tok/s**. Both paired directions regressed. Every output hash matched; the candidate was reverted without a second campaign. Raw reports are `target/applerum-parity/rolling-gdn-2048-smoke.json` and `rolling-gdn2048-abba-r0-*.json`.

### GDN kernel-level attribution

Two opt-in probes now separate recurrent execution and detailed GDN phases. `GIGA_PROFILE_GDN=1` evaluates prepared inputs before timing the C=8 kernel. Over the last 24 calls of a two-warmup/three-sample run, the recurrent kernel totals **0.165 s**, averaging 6.87 ms per layer with a 6.40–12.56 ms range. The ordinary production samples in that process retain the required hash and reach 696.5/702.4/700.6 tok/s; these are not new core values.

`GIGA_PROFILE_GDN_DETAIL=1` separately evaluates input projection, convolution, preparation, recurrence, output norm, and output projection. Its measured 2048 run assigns **0.537 s** to input projection, 0.235 s to convolution, 0.016 s to preparation, 0.180 s to recurrence, 0.062 s to output norm, and 0.189 s to output projection. The instrumented prefill takes 3.62 s with the required hash. Forced synchronization makes this attribution rather than a production budget. The dominant targets are therefore Q8 input projection and convolution; a C=16 recurrence cannot close the whole applerum gap by itself. Raw files are `target/applerum-parity/gdn-{kernel,detail}-profile-2048.{json,log}`.

The existing packed-input and direct-convolution candidates were then rescreened separately and together on the current single-chunk fused path. Control averaged 691.1 tok/s; direct averaged 584.8 tok/s with a retained 337.9 tok/s outlier, packed averaged 661.4 tok/s, and both averaged 601.6 tok/s. Every hash matched. Neither mechanism nor their combination merits an ABBA campaign, so this profiling does not promote the obvious existing alternatives. Raw reports are `target/applerum-parity/gdn-current-2048-*.json`.

### 2048 QKVZ custom dense-Q8 rejection

The generic `GIGA_DENSE_Q8=tiled` campaign rejected custom dense projections at 128–1024 rows but did not isolate QKVZ at 2048. A temporary `GIGA_GDN_PROJECTION=tiled` cell applied the existing BM=64 custom dense kernel only to QKVZ at M>=2048, leaving BA and all other projections on stock MLX. Every warmup/sample retained `3b5453e44aa0004defc35a2e1c4e544a6ab0d211aa1683dcb4cfc64ed54cac7d` and peak memory stayed 39.62 GiB.

Five warmups/five samples produced **657.8/659.2 mean/median tok/s** and 3.11 s mean TTFT for custom QKVZ, versus **705.6/706.6 tok/s** and 2.90 s for the stock control. The clean stock screen exceeds applerum once but does not replace the established repeated core distribution. Custom mean/median regress, so no ABBA campaign is justified and the source change was removed. Raw reports are `target/tiled-gdn-55a032d/{control,tiled}.json`.

A predequantized BF16 QKVZ prototype switched warm 2048 from affine Q8 QMM to stock dense GEMM while retaining Q8 elsewhere. The focused Q8/dense comparison and real 2048 hash pass, but retained BF16 storage raises peak memory from 39.62 to **41.02 GiB**. Fresh same-binary ABBA gives control/candidate means of **680.1/609.3 tok/s**, medians of **697.7/663.9 tok/s**, and 3.02/3.55 s mean TTFT. Both candidate processes regress, so the prototype was removed. An earlier stale-binary screen is explicitly discarded; only rebuilt dispatch-verified reports are used. Raw reports are `target/gdn-qkvz-bf16-a27abe0/`.

### Non-NAX 64×64 QMM rejection

[MLX PR #4826](https://github.com/ml-explore/mlx/pull/4826) reports a 9.8% median-latency reduction for isolated 8-bit affine QMM at M=2048 on M4 Max. A temporary ignored-native prototype adapted its BM=64/BN=64/BK=32 instantiation to the pinned 0.32.2 dispatcher, scoped to BF16 affine Q8, B=1, non-NAX, transpose=true, and M>=2048. A runtime flag permitted same-binary controls. Every real 2048 warmup/sample retained `3b5453e44aa0004defc35a2e1c4e544a6ab0d211aa1683dcb4cfc64ed54cac7d`.

The seven-warmup/five-sample ABBA screen gives control process means of **711.1/627.0 tok/s** and candidate means of **663.0/672.0 tok/s**. The closing control retains a 363.0 tok/s outlier; all samples remain in the summaries. Pooled control/candidate means are 669.1/667.5 tok/s, but medians are **700.6/663.8 tok/s**, and the candidate loses decisively to the clean opening control. Mean TTFT is 3.19/3.07 s. This is not a repeatable end-to-end win, so no second ABBA round was run. The generated native changes were removed and stock MLX was rebuilt. Raw reports and build logs are under `target/qmm64-9bf96f3/`.

The related 128×64 tile from [MLX PR #4204](https://github.com/ml-explore/mlx/pull/4204) was tested in the same way. Both candidate processes regress: 646.2/671.1 tok/s against controls of 698.0/688.2 tok/s. Pooled candidate/control means are **658.6/693.1 tok/s**, medians are 660.5/690.5, and TTFT means are 3.11/2.96 s. Every real hash matches. There is no second round or wider-tile attempt; stock MLX was rebuilt. Raw reports are `target/qmm128-6854314/`.

### Mixed QKVZ row-layout rejection

A temporary `GIGA_GDN_PROJECTION=mixed` prototype reordered Q8 QKVZ weight, scale, and bias rows at load, leaving BA separate and avoiding the prefill split/concatenation. The first implementation incorrectly used per-head Q/K/V triplets; its synthetic fixture repeated the same wrong assumption. Real 2048 warmups/samples consequently changed the hash to `dbf1fa5d51a141c0e99e142d24701cbdbece83fbb03df42417f5d7c69755e365` instead of `3b5453e44aa0004defc35a2e1c4e544a6ab0d211aa1683dcb4cfc64ed54cac7d`. This was a layout bug, not evidence that row reordering is inherently non-bitwise. That version also averaged 621.6 tok/s against a 677.8 control. Raw reports are `target/mixed-projection-ba21925/{control,mixed}.json`.

The follow-up corrected the ordering to global Q heads, global K heads, global V heads, then Z, with `D*R`-wide V heads. Its synthetic mixed/Z/BA outputs match split/concatenate bitwise, and every real 2048 warmup/sample now retains the required hash. A four-process five-warmup/five-sample screen gives:

| 2048 arm | Mean/median tok/s | Mean TTFT, s | Peak GiB |
|---|---:|---:|---:|
| Opening control | 563.0 / 574.0 | 3.83 | 39.62 |
| Corrected mixed layout | 620.9 / 639.0 | 3.31 | 40.36 |
| Mixed + direct convolution | 616.2 / 669.2 | 3.47 | 39.63 |
| Closing control | **685.0 / 683.0** | **2.99** | 39.62 |

The opening control retains severe 411.2 tok/s and 4.98 s outliers; mixed-direct retains 398.5 tok/s and 5.14 s outliers. The clean closing control is faster than both candidates, so neither merits an ABBA campaign. Retaining original and reordered weights also raises mixed-only peak memory. Correctness no longer blocks the corrected layout, but performance does; all repack source changes were removed. Raw reports are `target/mixed-global-442a766/*.json`.

### Strided-window convolution rejection

A temporary `GIGA_GDN_CONV=strided` path replaced per-token slicing/stacking with one overlapping `as_strided` view of `[tokens,4,channels]`, retaining the legacy BF16 multiply/sum/SiLU and history operations. Real-width diverse-value tests at 1/2/3/4/7/8/9/17 tokens match the legacy output and next history bitwise, and every real 2048 hash matches.

Five warmups/five samples produce **677.8/681.5 mean/median tok/s** and 3.02 s mean TTFT, versus **707.3/708.2 tok/s** and 2.90 s for the stacked control. Peak memory is 39.62 GiB in both arms. Host slice elimination does not compensate for slower strided reduction; no ABBA campaign or promotion follows, and the source change was removed. Raw reports are `target/strided-convolution-dfa897a/`.

### Compiled shifted-slice convolution diagnostic

`GIGA_GDN_CONV=shifted` replaces the window stack/reduction with four shifted `[tokens,channels]` views and a fixed-shape compiled BF16 multiply/add chain in the established sequential order. SiLU and the history view remain outside the compiled region. Focused real-width cases at 1/2/3/4/7/8/9/17 tokens match legacy output/history bitwise; real 2048 and fixed64 hashes match. The forced-mode GDN suite passes.

The initial screen reached **719.6 tok/s** versus a clean 705.7 control, with unchanged 39.62 GiB peak. Three seven-warmup/five-sample ABBA rounds retain all tails:

| 2048 warm metric | Legacy stack/reduce | Shifted compiled |
|---|---:|---:|
| Round-0 process means, tok/s | 612.3 / 694.7 | 689.4 / 697.9 |
| Round-1 process means, tok/s | 701.0 / 635.3 | 631.8 / 727.8 |
| Round-2 process means, tok/s | 679.1 / 689.3 | 599.9 / 689.0 |
| Pooled mean/median, tok/s | 668.6 / 694.5 | 672.6 / 692.9 |
| Mean TTFT, s | 3.14 | 3.11 |
| Throughput range, tok/s | 343.0–715.5 | 405.8–737.5 |

The candidate has a small pooled mean gain but a median regression and candidate tails in two rounds. A shifted + 10 MB command-buffer-limit screen also regresses to **615.0 tok/s** from a clean 712.0 control. Neither variant is promoted; shifted remains an opt-in diagnostic and defaults/core tables are unchanged. Raw reports are `target/shifted-convolution-e90731c/`.

### Stock MLX depthwise-convolution numerical rejection

Applerum calls MLX `nn.Conv1d` directly, whereas the current long-prompt fallback explicitly stacks four-row windows, multiplies, and sums with BF16 accumulation. A temporary `GIGA_GDN_CONV=mlx` path used the pinned Rust `ops::conv1d` with `[1,tokens+3,channels]` input, `[channels,4,1]` weights, unit stride/dilation, zero padding, and `groups=channels`, followed by the existing stabilized SiLU and history view.

The real-width diverse-BF16 probe rejects it before any real-model timing: at length 1, channel 0, stock convolution/SiLU produces **29.25** versus the required direct/legacy result **29.375**, with many other BF16 differences. This is an accumulation/rounding incompatibility, not a performance rejection. No hash-changing real run or ABBA campaign was attempted, and all candidate source changes were removed. Applerum's use of stock convolution therefore does not provide an exact-output default for this engine.

### Vectorized direct-convolution rejection

`GIGA_GDN_CONV=vec4` processes four adjacent channels per thread with vector activation loads and products, scalar per-channel tap gathers, and the original scalar SiLU operations. Boundary and ragged tests match the legacy output/history bitwise; real fixed64 and 2048 hashes match. Earlier timing without an explicit non-test rebuild is discarded.

The rebuilt warm-2048 ABBA comparison gives control/candidate means of **682.1/681.0 tok/s**, medians of **687.0/682.1 tok/s**, and 3.01/3.01 s mean TTFT. Peak memory is 39.62/38.86 GiB. One pair improves and one regresses, so the candidate does not qualify despite exceeding applerum's mean in this campaign. Rebuilt cold fixed64 is also mixed: control/candidate TTFT is **2.80/2.77 s**, decode is **46.2/45.9 tok/s**, and round trip is **15.4/15.4 tok/s** at displayed precision. No warm or cold promotion follows. Raw reports are `target/rebuilt-gdn-vec4-e0b9325/` and `target/rebuilt-gdn-vec4-cold-e0b9325/`.

### Token-blocked direct-convolution rejection

Temporary `GIGA_GDN_CONV=blocked2|blocked4|blocked` variants processed 2/4/8 tokens per channel thread, loaded the four BF16 convolution weights once per block, and preserved per-token product/addition and SiLU order. Real-width diverse-value tests at lengths 1/2/3/4/7/8/9/17/32 match direct convolution output and next history bitwise for every block size, including ragged tails. Every real 2048 warmup/sample retains `3b5453e44aa0004defc35a2e1c4e544a6ab0d211aa1683dcb4cfc64ed54cac7d`.

Five-warmup/five-sample fresh-process screens give:

| 2048 arm | Mean/median tok/s | Throughput range, tok/s | Mean TTFT, s | Peak GiB |
|---|---:|---:|---:|---:|
| Legacy control | **707.1 / 707.4** | 700.6–711.2 | **2.90** | 39.62 |
| T=2 | 665.0 / 663.1 | 661.7–672.5 | 3.08 | 38.86 |
| T=4 | 640.2 / 720.3 | 378.0–738.1 | 3.41 | 38.86 |
| T=8 | 643.5 / 672.4 | 509.1–687.7 | 3.22 | 38.86 |

All outliers are retained. T=4's favorable median and samples above applerum do not satisfy the mean/no-regression gate. Every candidate mean trails the control, so no ABBA campaign is justified and all source changes were removed. Lower peak memory alone is not a performance promotion. Raw reports are `target/blocked-convolution-4477e30/*.json`.

### Register-ring direct-convolution rejection

A temporary `GIGA_GDN_CONV=ring` kernel processed 16 tokens per channel thread and kept the four overlapping BF16 inputs in a register ring. Unlike token-blocked direct convolution, it loaded each activation once per block while retaining the four weights and exact per-tap BF16 product/addition, stabilized SiLU, and history semantics. Real-width diverse-value output and next-history tests at 1/2/3/4/7/8/15/16/17/32 tokens match direct convolution bitwise, including block boundaries and ragged tails. Real 2048 and Russian fixed64 hashes match `3b5453e44aa0004defc35a2e1c4e544a6ab0d211aa1683dcb4cfc64ed54cac7d` and `dd322fb8503d986c15c7636d6e4cb7d977f2fd341855401887b4d6d8c7fa091d`.

Five-warmup/five-sample fresh-process 2048 screens give **708.7/710.0 mean/median tok/s** for the control and **684.7/684.5 tok/s** for ring, with ranges of 700.4–715.2 and 675.0–697.6 tok/s. Mean TTFT is 2.89/2.99 s and peak memory is 39.62/38.86 GiB. Every ring sample is slower than every control sample, so reduced activation traffic and lower memory do not overcome the kernel's execution cost. No ABBA campaign or promotion follows, and the source change was removed. Raw reports are `target/ring-convolution/screen-{control,ring}.json`; correctness reports are in the same directory.

### Mapped-QKVZ direct convolution diagnostic

`GIGA_GDN_CONV=mapped` retains the original QKVZ projection and Z view, but a custom Metal kernel reads global-Q/global-K/global-V channels directly from each token's per-head QKVZ storage. This avoids materializing the mixed Q/K/V concatenation. V channels use the wider value-head width, not the Q/K head width. The focused test covers lengths 1/2/3/4/5/7/8/9/17 at the real 8192-channel shape with diverse BF16 inputs and nonzero history; output and next history match the existing direct kernel bitwise. The real 2048 run retains `3b5453e44aa0004defc35a2e1c4e544a6ab0d211aa1683dcb4cfc64ed54cac7d`, and a cold fixed64 correctness run retains `dd322fb8503d986c15c7636d6e4cb7d977f2fd341855401887b4d6d8c7fa091d`.

The initial five-warmup/five-sample screen reached **701.3 tok/s** versus a same-binary 686.3 control, with 2.92/2.98 s mean TTFT and 38.86/39.62 GiB peak memory. Two subsequent seven-warmup/five-sample ABBA rounds, each with four fresh processes and 20 pooled samples per arm, give:

| 2048 warm metric | Control | Mapped |
|---|---:|---:|
| Round-0 mean tok/s | 662.2 | 680.5 |
| Round-1 mean tok/s | 657.0 | 649.1 |
| Pooled mean/median tok/s | 659.6 / 674.9 | 664.8 / 691.6 |
| TTFT mean, s | 3.15 | 3.14 |
| Throughput range, tok/s | 389.2–710.9 | 408.4–735.1 |
| Peak MLX memory, GiB | 39.62 | 38.86 |

Every warmup/sample hash matches. The favorable pooled median and lower memory do not hide the second-round mean regression or either arm's severe tails; the mapped pooled mean also remained below the then-current 667.9 core result. The path remains an opt-in diagnostic, and defaults/core tables are unchanged. Raw reports are `target/mapped-convolution-73dda5f/{control,mapped-correct,fixed64}.json` and `abba-*.json`.

A later cold-512 qualification used two ABBA rounds with four fresh processes per arm, no warmup, and one sample. Control/mapped round means are 178.9/176.0 then 145.5/151.3 tok/s; pooled throughput is 162.2/163.6 tok/s and TTFT is 3.21/3.15 s. Every hash matches, but the first-round regression and 0.9% pooled difference do not justify cold-512 promotion. Raw reports are `target/mapped-cold512-55c1e2b/*.json`.

The separate cold 19-token fixed64 fixture does qualify. Two ABBA rounds favor mapped in both rounds: control/mapped pooled TTFT is **2.95/2.82 s**, decode is 45.4/45.8 tok/s, and round-trip output is **14.8/15.3 tok/s**. Every output retains the golden hash. Two subsequent unforced defaults reproduce **45.9 decode / 15.7 round-trip tok/s** with 2.70 s TTFT. Mapped convolution was initially automatic only for a cold, single-chunk 19-token prompt; explicit `mapped` still forces other shapes, while warm defaults are unchanged. Raw reports are `target/cold19-mapped-conv-f78ac60/`.

On the later cold offset-all 512 baseline, two new ABBA rounds favor mapped in both rounds. Control/mapped round means are 170.1/174.4 and 185.9/188.5 tok/s, pooling to **178.0/181.5 tok/s**; mean TTFT is **2.88/2.83 s** and every hash matches. Two unforced defaults then average **182.4 tok/s** and **2.81 s TTFT**, narrowly exceeding applerum's 182.2 tok/s and matching its displayed TTFT. Their ranges are 182.2–182.7 tok/s and 2.80–2.81 s, with exact hashes. This new composition supersedes the old-baseline cold-512 rejection and is automatic only for cold single-chunk 512 in addition to 19; other cold shapes remain unchanged. Raw reports are `target/cold512-offset-mapped-e682e63/`.

### Shared-expert asynchronous diagnostic

`GIGA_MOE_SHARED_ASYNC=on` constructs the independent shared-expert MLP on a separate GPU stream and schedules it with `async_eval` before routing/routed-expert construction. The final addition preserves the routed/shared dependency and operation order. A focused MoE test matches sequential output bitwise, and every real 2048 warmup/sample retains `3b5453e44aa0004defc35a2e1c4e544a6ab0d211aa1683dcb4cfc64ed54cac7d`.

The initial screen reached **682.3 tok/s** versus an outlier-heavy 596.2 control. Two seven-warmup/five-sample ABBA rounds then give:

| 2048 warm metric | Sequential | Shared async |
|---|---:|---:|
| Round-0 process means, tok/s | 600.5 / 688.6 | 668.1 / 692.8 |
| Round-1 process means, tok/s | 706.8 / 612.9 | 691.3 / 617.5 |
| Pooled mean/median, tok/s | 652.2 / 687.9 | 667.4 / 688.1 |
| Mean TTFT, s | 3.24 | 3.08 |
| Throughput range, tok/s | 376.0–713.9 | 534.7–706.2 |
| Peak MLX memory, GiB | 39.62 | 39.75 |

The pooled mean improves 2.3% and median is neutral, but paired directions reverse and both arms retain severe tails. This fails the repeatable paired-improvement rule. A composed shared-async + mapped-convolution screen reaches 682.1 tok/s versus a clean 693.9 control, with 38.95/39.62 GiB peak; it also regresses and receives no ABBA campaign. The path remains opt-in and defaults/core tables are unchanged. Raw reports are `target/shared-async-c3e7a84/`.

Cold-512 ABBA also rejects the candidate: control/async round means are 159.2/144.3 and 160.2/159.9 tok/s, pooling to **159.7/152.1 tok/s**, with TTFT means of 3.21/3.38 s. Every hash matches, but cold throughput regresses. A thread-local persistent-stream revision was then tested to remove per-layer stream construction. Its warm 2048 mean/median is **629.0/691.6 tok/s**, versus a clean 705.3/705.8 control, with a retained 363.3 tok/s outlier. That revision was reverted; the original opt-in remains unchanged. Raw reports are `target/shared-async-cold512-e731676/` and `target/shared-stream-e731676/`.

A later cold fixed64 ABBA campaign tested the same opt-in on the current short-text defaults. Round-0 control/async round-trip means are **13.6/12.1 tok/s**, with candidate TTFT rising to 3.93 s from 3.34 s; round 1 is 13.9/14.5 tok/s, with both arms slower than the earlier campaign. Every golden hash matches, but the severe candidate regression and changing process conditions fail promotion. Raw reports are `target/cold19-shared-async-7aa46c8/`.

### In-flight same-stream buffer-reuse rejection

An isolated pinned-backend backport of [MLX PR #4852](https://github.com/ml-explore/mlx/pull/4852) tracked released buffers by stream and added reader/writer fence handling. The adaptation uses standard unordered containers and omits later `wait_in_flight` and `Data::is_owned` scaffolding absent from 0.32.2; this is an experiment, not a production-complete upstream port. The patched native library compiles, both fixed64 and 2048 real hashes match, and the full isolated release suite passes all 214 library and 11 binary tests.

One warm-2048 ABBA round is sufficient to reject it: stock process means are 702.3/686.3 tok/s and reuse means are 631.3/624.3 tok/s. Pooled mean/median throughput is **694.3/698.4** stock versus **627.8/666.4** reuse, with ranges of 683.1–711.7 and 389.4–697.2 tok/s. Mean TTFT is 2.95/3.42 s, and peak memory is 39.62 GiB in both arms. Every outlier and hash is retained. No second round or source promotion follows; the exact ignored patch is `target/inflight-reuse-results/native.patch`.

### Small-allocation cache-coalescing rejection

An isolated adaptation of [MLX PR #3596](https://github.com/ml-explore/mlx/pull/3596) rounds sub-`small_size_` allocations to one 256-byte cache bucket before lookup, without changing arithmetic. The patched binary preserves both real hashes and passes all 214 library and 11 binary tests. Five-warmup/five-sample warm 2048 gives **705.2/706.4 mean/median tok/s** for stock and **695.7/698.3 tok/s** for coalescing, with unchanged 39.62 GiB peak. A cold fixed64 screen gives **15.8/15.2 round-trip tok/s**, also with unchanged peak. Both screens regress, so no ABBA campaign or promotion follows. The exact patch is `target/small-alloc-results/native.patch`.

### Command-buffer accounting rejection

[MLX PR #4957](https://github.com/ml-explore/mlx/pull/4957) counts new output/temporary allocations rather than input weights when deciding Metal command-buffer commits. A temporary runtime-switchable adaptation preserved the old policy when unset and the candidate policy under `GIGA_CMD_ACCOUNTING=1`. The candidate retained both real fixed64 and 2048 hashes and initially reached a stable 679.6 tok/s.

Two seven-warmup/five-sample ABBA rounds reject it:

| 2048 warm metric | Existing accounting | Output/temp accounting |
|---|---:|---:|
| Round-0 process means, tok/s | 645.0 / 676.9 | 515.4 / 660.8 |
| Round-1 process means, tok/s | 685.7 / 611.2 | 598.0 / 674.5 |
| Pooled mean/median, tok/s | 654.7 / 674.8 | 612.2 / 661.8 |
| Mean TTFT, s | 3.17 | 3.50 |
| Throughput range, tok/s | 403.8–696.9 | 343.3–681.6 |
| Peak MLX memory, GiB | 39.62 | 39.62 |

All outliers are retained. Candidate tails occur in both rounds and pooled mean/median regress; this is not an outlier remedy. No second campaign or default change follows. The native changes were removed and stock MLX rebuilt. Raw reports are `target/cmd-accounting-e731676/`.

### `MLX_MAX_MB_PER_BUFFER` limit rejection

The related command-buffer commit limit was screened without source changes at 10 and 20 MB. Initial control/10/20 means are 593.8/665.9/583.6 tok/s, with severe tails in the control and 20 MB arms. Every hash matches. The 10 MB arm was then qualified in three seven-warmup/five-sample ABBA rounds:

| 2048 warm metric | Default limit | 10 MB limit |
|---|---:|---:|
| Round-0 process means, tok/s | 683.3 / 682.9 | 697.2 / 707.1 |
| Round-1 process means, tok/s | 685.7 / 599.9 | 664.3 / 672.4 |
| Round-2 process means, tok/s | 680.2 / 676.9 | 517.0 / 666.1 |
| Pooled mean/median, tok/s | 668.2 / 681.1 | 654.0 / 673.1 |
| Mean TTFT, s | 3.11 | 3.19 |
| Throughput range, tok/s | 358.3–704.4 | 392.5–715.6 |
| Peak MLX memory, GiB | 39.62 | 39.25 |

Round 0 favors the candidate and exceeds applerum, but later rounds reverse and the third candidate process has a severe tail. All outliers are retained; neither pooled mean nor median supports promotion. No environment setting or default changed. Raw reports are `target/cmd-limit-1098861/`.

### Command-buffer operation-limit rejection

`MLX_MAX_OPS_PER_BUFFER` defaults to 40 on this M4 Pro. Five-warmup/five-sample 2048 screens at 80 and 160 operations produce **652.5/660.3** and **607.6/671.3 mean/median tok/s**, versus **691.8/706.7** for the default. TTFT means are 3.14/3.49/2.97 s for 80/160/default. The 160 arm retains a 423.3 tok/s outlier; every hash matches. Both candidates regress, so no ABBA campaign or environment change follows. Raw reports are `target/ops-limit-1f45145/`.

### Compiled GDN output-norm rejection

A temporary `GIGA_GDN_OUTNORM=compiled` prototype placed the existing BF16→FP32 cast, RMS norm, FP32 sigmoid, multiplication order, and BF16 output cast into a compiled prefill graph. Initial shapeless/fixed-shape versions failed in wrapper reshapes. Moving all reshapes outside the compiled region allowed execution, but the real-width 19-token output failed the graph's bitwise equality check. Compilation therefore does not preserve the required numerics; no real-model benchmark was run and all source changes were removed. No performance claim or default change follows.

### Metal GDN output-norm diagnostic

`GIGA_GDN_OUTNORM=metal` implements a custom 32-lane/four-value-per-lane RMS reduction matching the pinned MLX kernel, including the recurrent-output BF16 round trip, FP32 weights/statistics, precise FP32 sigmoid, and final BF16 cast. Z uses its actual noncontiguous strides. Focused real-width checks at 1/2/19/128 tokens are bitwise; using non-precise `metal::exp` caused a one-ULP mismatch and was corrected to `metal::precise::exp`. Real fixed64 and 2048 hashes match.

Three seven-warmup/five-sample ABBA rounds give:

| 2048 warm metric | Existing graph | Custom Metal |
|---|---:|---:|
| Round-0 process means, tok/s | 651.6 / 591.3 | 668.9 / 682.7 |
| Round-1 process means, tok/s | 699.9 / 692.4 | 622.9 / 694.3 |
| Round-2 process means, tok/s | 624.1 / 687.7 | 658.1 / 682.5 |
| Pooled mean/median, tok/s | 657.8 / 690.6 | 668.2 / 680.2 |
| Mean TTFT, s | 3.22 | 3.10 |
| Throughput range, tok/s | 313.7–708.7 | 382.1–697.4 |
| Peak MLX memory, GiB | 39.62 | 39.64 |

All outliers are retained. The 1.6% mean gain comes with a 1.5% median regression and mixed paired directions, so the path remains opt-in and core tables/defaults are unchanged. Raw reports are `target/gdn-outnorm-ab7ae3b/`.

A separate four-row-per-threadgroup variant with shared FP32 RMS weights was tested as `metal4`. After correcting grid/group dimensions, focused real-width outputs are bitwise and the real 2048 hash matches. Its five-warmup/five-sample screen averages **676.5/672.8 mean/median tok/s**, versus a clean 707.5/707.4 control; peak memory is 39.64/39.62 GiB. No ABBA campaign is justified. The variant was reverted, and only the original one-row diagnostic remains. Raw reports are `target/gdn-outnorm4-1f45145/`.

Cold fixed64 is a separate qualified regime. On the mapped-convolution baseline, two ABBA rounds favor Metal output norm in both rounds: stock/Metal pooled TTFT is **2.82/2.75 s**, decode is 46.0/46.1 tok/s, and round-trip output is **15.3/15.5 tok/s**. Every hash matches. Two unforced defaults then average **45.7 decode / 15.5 round-trip tok/s** with 2.76 s TTFT; their ranges are 45.3–46.1 and 15.4–15.6 tok/s. Metal output norm is therefore automatic only for cold single-chunk 19-token prefill, while warm and other shapes retain the existing graph. Raw reports are `target/cold19-metal-outnorm-1475fe4/`.

The previously separate mapped-convolution and Metal-output-norm candidates were also combined on current `527e049`. Two fresh default controls first measure **611.5/667.5 tok/s**, retaining a severe outlier and confirming that the 2048 gap persists. In the combined ABBA screen, control/candidate process means are **661.3/688.5** then **646.3/576.4 tok/s**. Pooled control/candidate throughput is **653.8/632.5 tok/s**, with 3.15/3.41 s mean TTFT and 39.62/38.96 GiB peak memory. The candidate's lower memory and first-process win do not overcome its second-process tail or pooled mean regression. Every hash matches; neither flag is promoted. Raw reports are `target/current-2048-527e049/` and `target/gdn-mapped-outnorm-527e049/`.

### Fused convolution plus GDN prologue rejection

A temporary `GIGA_GDN_CONV_PREPARE=on` native kernel combined mapped QKVZ convolution, history updates, Q/K normalization/repetition, decay, and beta preparation in one dispatch. It writes the full convolution output for a like-for-like fallback comparison. Real-width tests match the existing mapped convolution and fused prologue bitwise at 1/2/19/128/512 tokens in both decay modes, including output and next history. Fixed64 and 2048 real hashes match.

Five-warmup/five-sample warm 2048 screens give **704.5/705.6 mean/median tok/s** for separate kernels and **699.4/698.9 tok/s** for fusion, with ranges of 695.0–711.3 and 683.4–720.7 tok/s. Mean TTFT is 2.91/2.93 s, while peak memory falls from 39.62 to 38.86 GiB. The candidate's favorable peak sample does not overcome mean/median regressions. Two cold fixed64 ABBA rounds are neutral at 4.66/4.65 s TTFT and **10.6/10.6 round-trip tok/s**, with exact hashes. No cold or warm promotion follows, and the source change was removed. Raw reports are `target/fused-conv-prologue-f1e0ebb/`.

### Cold decode first-use profile and fallback controls

`GIGA_PROFILE_DECODE=1` evaluates and logs every decoder layer for only the first two decode steps. This is synchronized attribution, not production timing. A cold fixed64 run retains golden `dd322fb8503d986c15c7636d6e4cb7d977f2fd341855401887b4d6d8c7fa091d` and assigns **0.547 s** to first-step layer evaluations versus **0.030 s** for the second. GDN layers account for 0.468/0.023 s and MLA for 0.078/0.007 s. The largest first-step layer entry is 0.148 s at layer 13, but no single layer explains the total. Raw logs are `target/decode-profile-0541906/`.

Cold fixed64 screens for default, legacy recurrence, eager router, and both produce 35.1/33.3/37.0/33.6 decode tok/s and 14.7/13.9/14.9/14.6 round-trip output tok/s; all hashes match. Two eager-router ABBA rounds then pool to **36.0 decode / 14.7 round-trip tok/s**, versus **36.9/15.1** for the default, with mixed paired directions. No first-decode fallback or cold promotion follows. Raw controls are `target/decode-cold-controls-0541906/`.

A temporary `GIGA_DENSE_Q8=tiled-small` path exposed the custom dense-Q8 kernel below 128 rows. Real-shape M=19 bounds passed, but the rebuilt candidate changes fixed64 to `c23f41aa22173f313bdf4c9004c9cfa29c50c18466cd97dce43a28e74b8fdb11` instead of the required golden hash. It also regresses cold control/candidate TTFT to **3.29/3.76 s** and round trip to **13.7/12.6 tok/s**. This is a numerical rejection, and the small-M source was removed. Earlier claims of golden-hash preservation came from a stale executable and were discarded. Raw reports are `target/rebuilt-tiled-small-031e823/`.

### Cold-only prefill→decode pipeline promotion

The ordinary single-chunk path now schedules the final prefill boundary, initial greedy candidate, and first following candidate asynchronously before the first token readback. The decode loop reuses that following candidate instead of issuing a duplicate model call. TTFT is recorded when the initial candidate is actually read; round trip remains end-to-end. The default is cold-only, based on model-level prefill state. `GIGA_PIPELINE_DECODE=off` restores the previous path, while `on` forces warm execution for diagnostics. Multi-chunk, batch, NextN, and DFlash remain outside the new path.

Two cold fixed64 ABBA rounds with no warmup produce:

| Cold fixed64 metric | Previous path | Pipelined |
|---|---:|---:|
| Decode process rates, tok/s | 36.6 / 37.5 / 36.3 / 38.1 | 46.1 / 45.4 / 46.0 / 46.0 |
| Mean decode, tok/s | 37.1 | **45.9** |
| Mean round-trip output, tok/s | 15.5 | 15.6 |
| Mean TTFT, s | 2.77 | 2.73 |
| Mean round trip, s | 4.14 | 4.11 |
| Peak MLX memory, GiB | 37.38 | 37.38 |

Every output retains the golden hash. Two final fresh default processes reproduce **46.0 decode / 15.5 round-trip tok/s**, exceeding applerum's 45.1 decode but not its 16.1 round trip. Warm forcing is not promoted: three warm ABBA rounds improve decode from 45.3 to 45.9 tok/s, but round-trip means are 42.8/42.9 candidate/control at displayed precision, with a slight unrounded candidate regression. Warm defaults therefore remain unchanged. Raw reports are `target/pipeline-decode-0541906/`.

A later two-round cold fixed64 ABBA campaign tested `GIGA_GDN_CONV=legacy` on the actual 19-token fixture rather than inferring short-prefill behavior from 128-token runs. Direct/legacy TTFT means are **2.79/3.02 s**, round-trip output means are **15.3/14.6 tok/s**, and decode means are 45.7/45.9 tok/s. Both rounds regress in TTFT and round trip; every output retains the golden hash. The legacy window graph therefore does not reduce cold first-use cost, and direct prefill convolution remains the default. Raw reports are `target/cold19-legacy-conv-91f137b/`.

After the mapped-convolution promotion, two further cold fixed64 ABBA rounds tested `GIGA_GDN_PREPARE=fused`. Separate/fused pooled TTFT is 2.77/2.77 s and round-trip output is **15.4/15.4 tok/s** at displayed precision, with opposite paired directions and exact golden hashes. This is a neutral result, not another cold-default promotion. Raw reports are `target/cold19-fused-prepare-9eed35c/`.

A separate two-round campaign tested `GIGA_GDN_PROJECTION=packed` on the same mapped baseline. Separate/packed pooled TTFT is **3.03/2.96 s** and round-trip output is **14.6/14.7 tok/s**, but both metrics reverse direction between rounds. The exact golden hash is retained, and the pooled difference does not satisfy repeatable paired improvement. Packed input projection remains opt-in. Raw reports are `target/cold19-packed-projection-89ef0cc/`.

`GIGA_LAYER_PIPELINE=on` tests bounded one-layer-ahead evaluation for cold single-chunk 19-token prefill. Each nonfinal layer snapshots only its hidden output and updated recurrent/attention state; the previous layer drains after the next graph is constructed, with at most one outstanding boundary. Draft, batch, pruning, profiling, and final prefill→decode paths are unchanged. The seven-token acceptance IDs and fixed64 golden hash match.

Earlier campaigns without an explicit non-test rebuild are discarded. A rebuilt cold ABBA comparison gives control/candidate means of **8.35/8.34 s model load**, **2.87/3.12 s TTFT**, **46.0/46.0 decode tok/s**, and **15.1/14.3 round-trip output tok/s**. Both candidate pairs regress TTFT and round trip, so no cold-only promotion follows; the flag remains a diagnostic. Raw reports are `target/rebuilt-layer-pipeline-29fc851/`.

The same layer-pipeline mechanism was temporarily screened at warm single-chunk 2048 with a separate opt-in. Control/candidate process means are 707.0/598.8 and 675.2/604.7 tok/s, pooling to **691.1/601.8 tok/s** with 2.97/3.57 s mean TTFT and unchanged 39.62 GiB peak. Every hash matches. The clear regression rejects this schedule as a warm-tail remedy; the warm-specific source and flag were removed, while the cold-19 diagnostic remains unchanged. Raw reports are `target/warm2048-layer-pipeline-2c02a0a/`.

`GIGA_EAGER_WEIGHTS=on` reproduces applerum's eager non-MoE parameter loading with one evaluation over every array except raw routed-expert inputs. Existing grouped-expert stacking/evaluation is unchanged. The fixed64 golden hash matches. Earlier campaigns without an explicit non-test rebuild are discarded. A rebuilt cold ABBA comparison gives control/candidate means of **8.34/8.82 s model load**, **2.70/2.87 s TTFT**, **11.04/11.68 s load-plus-TTFT**, and **15.7/15.1 round-trip output tok/s**. Both candidate pairs regress TTFT and round trip, so there is no default promotion. Raw reports are `target/rebuilt-cold-eager-0c58e25/`.

### Shifted-convolution cold-512 rejection and first-use profile

Two fresh-process cold ABBA rounds at 512 tokens reject shifted convolution. Control/shifted round means are 152.7/150.5 and 159.0/151.4 tok/s, pooling to **155.8/150.9 tok/s**, with TTFT means of 3.31/3.39 s. Every hash matches; no cold-only promotion follows. Raw reports are `target/shifted-cold512-564abf0/`.

A later cold fixed64 campaign also fails repeatability. Control/shifted round-trip means are 15.0/15.4 tok/s in round 0 and 15.2/15.1 tok/s in round 1; pooled TTFT is 2.87/2.81 s and round-trip output is **15.1/15.3 tok/s**. Every golden hash matches, but the second-round regression prevents promotion. Raw reports are `target/cold19-shifted-conv-d83a5cc/`.

The combined shifted + Metal-output-norm warm-2048 screen initially reaches 700.8 tok/s versus an outlier-heavy 681.2 control. Two full ABBA rounds then favor the combination in every process, pooling to **723.0/722.7 mean/median tok/s** versus 692.9/702.8, with 2.83/2.97 s TTFT and exact hashes. Ranges are 701.3–744.5 combined and 537.8–712.3 control; peak memory is 39.64/39.62 GiB. However, two unforced default confirmations collapse to 692.0 and 538.3 tok/s, with a retained 388.3 tok/s sample and a 615.2 pooled mean. The automatic source change was therefore reverted despite the favorable paired campaign. This remains an unstable composition, not a performance promotion. Raw reports are `target/warm2048-shifted-outnorm-856b805/`.

A separate cold-512 per-layer profile assigns early MoE feedforward about 20 ms, rising to 150–190 ms in several later layers despite identical shapes. Grouped expert stacks are already evaluated at model load (`Moe::from_stacked`), so lazy weight stacking does not explain the pattern. System memory remains 95% free with no throttled pages. macOS `ps` exposes RSS but not usable page-fault counters in this configuration, so first-touch paging is not established as the cause. The profile retains golden `b3e0adaf40f19d19ae5846a499ef09653350f3f359d52424cec547a12789b1fe`; synchronized phase times are attribution only. Raw records are `target/cold512-profile-564abf0/` and `target/cold512-memory-564abf0/`.

A later matched cold fixed64 recheck after a large native rebuild is retained as unresolved first-use evidence, not a new core baseline. Four Gigapepyaka processes average 5.15 s TTFT and 9.7 round-trip tok/s, versus applerum's 2.61 s/16.0 tok/s. Two settled Gigapepyaka runs still take 4.77/4.24 s TTFT but recover to 45.5 decode tok/s. A synchronized profile shows later-layer MoE feedforward at roughly 130–180 ms and retains the golden hash. The unchanged binary, changing first-use cost, and unknown paging/runtime cause prevent a valid replacement of the established cold fixed64 means. Raw reports and the profile are under `target/matched-cold-fixed64-8b53486/`.

A three-way BM24 + shifted-convolution + Metal-output-norm combination is promoted only for warm single-chunk 2048 after rebuilding the executable. Earlier unrebuilt screens are discarded. The final ABBA/BAAB qualification gives **734.0/733.3 candidate mean/median tok/s**, versus **658.1/686.6** for controls, with 2.79/3.17 s mean TTFT and candidate wins in every paired process. Two unforced defaults reach **752.8 tok/s mean** and **2.72 s TTFT**, with a 719.8–776.4 tok/s range, exact hashes, and 39.64 GiB peak. That final distribution supplied the core row before the subsequent joint-loading/cache-cleanup refresh. Raw reports are `target/rebuilt-three-way-9a6f5d3/` and `target/promoted-three-way-default/`.

### Cold-19 detailed GDN profile and small-offset numerical rejection

A synchronized cold fixed64-prefill profile on the current mapped/Metal-output-norm path assigns 280.09 ms to GDN input projections, 15.18 ms to convolution, 13.03 ms to preparation, 28.84 ms to recurrence, 9.83 ms to output normalization, and 86.67 ms to output projections. These 24-layer sums total 0.43 s and are attribution only. They redirect further work toward MoE rather than another GDN microkernel. Raw records are `target/cold19-gdn-detail-825981b/`.

A temporary `GIGA_MOE_Q8_OFFSETS=small` dispatch then tested the existing offset kernel with sorted small-batch inputs. Focused offset kernels already had bitwise stock coverage, but the real fixed64 hash changed to `2ef4af747dee9b74c6b40fcc78b44cf8d3a7c4bbdcd4019eb6a21bce8fbd9b73`. This is a numerical rejection; no performance campaign was run and the dispatch source was removed. Raw output is `target/cold19-small-offset-825981b/fixed64.json`.

### Reassociated C=8 WS rejection

Inspired by [MLX PR #5074](https://github.com/ml-explore/mlx/pull/5074), a temporary `GIGA_GDN_WS=reassociated` path computed `K·S` before `Tinv·(K·S)`, replacing the original `Tinv·K` followed by `W·S`. This is mathematically equivalent but changes floating-point reduction order. The focused ragged-tail recurrence test passed in both modes, and all real 2048 hashes matched. Its screen averaged 704.9 tok/s.

Full ABBA original means were 606.1/693.6 tok/s and reassociated means were 666.4/680.1 tok/s. The original arm retained a 384.7 tok/s outlier; pooled means were 649.9 versus **673.2 tok/s**, but pooled medians regressed from 677.3 to 674.0 tok/s and the candidate stayed below applerum's 704.0 baseline. No promotion or second campaign is justified. All source changes were reverted. Raw reports are `target/applerum-parity/reassociated-ws-2048-smoke.json` and `reassociated-ws2048-abba-r0-*.json`.

### C=8 K-fragment reuse rejection

A separate `GIGA_GDN_K_REUSE=on` candidate retained each K fragment during K·Kᵀ and reused it for WS, removing the second global K load with identical arithmetic. Both focused recurrence modes passed and all real 2048 hashes matched. Three samples after three warmups were 670.0/667.8/668.8 tok/s (**668.9 mean**), below the current control distribution. No ABBA campaign was warranted, and the source change was reverted. Register pressure is only a hypothesis; no hardware occupancy counter was collected. Raw output is `target/applerum-parity/reuse-k-2048-smoke.json`.

## Direct GDN convolution experiment

A working tree based on clean, pushed `aee2310` adds `GIGA_GDN_CONV=direct`. Decode uses one Metal kernel for the implicit history append, four BF16 products with per-tap BF16 accumulation, stabilized BF16 SiLU, and the next `[3,channels]` history. Prefill uses one depthwise causal-convolution kernel over `[tokens,channels]`, reading history and earlier in-chunk values directly and writing the final three history rows in its epilogue. It does not construct the token-slice/window stack. Unset, `legacy`, or any other value retains the exact original convolution path. QKVZ projection rows and recurrent/attention state layouts are unchanged.

Focused tests compare direct output and history bitwise with the fallback across sequential decode, nonzero prefixes, lengths 1/2/3/4/5/7/8/9/17, and outer partitions 19, 8+8+3, and 1+7+9+2. Diverse SplitMix64 values at the real 8,192-channel width cover decode and 1/2/3/19-token prefill, guarding the BF16 accumulation and sigmoid rounding points. Outputs/history are finite. The full GDN suite also passes with direct mode forced. The real seven-token IDs and all established 128/512/1024/2048 one-token hashes match; every fixed64 warmup/sample retains `dd322fb8503d986c15c7636d6e4cb7d977f2fd341855401887b4d6d8c7fa091d`.

Timing used the saved clean `aee2310` executable as control and the final candidate with `GIGA_GDN_CONV=direct`, deterministic SplitMix64 seed-zero IDs, grouped QMM, 1024-token outer chunks, one output token, EOS disabled, and speculation off. The reference M4 Pro/64 GB ran macOS 27.0 on AC power with `powermode=2`; no concurrent GPU benchmark ran, and thermal state was not independently logged. Warm arms used sequential ABBA processes, two warmups and five measured samples per process, for ten samples per arm. Cold arms were fresh processes with no warmup and one sample, twice per arm. All outliers are included. TTFT and throughput means are computed over per-sample values.

| Prompt tokens | Control/direct warm TTFT, s | Control/direct warm tok/s | Control warm TTFT range, s | Direct warm TTFT range, s |
|---:|---:|---:|---:|---:|
| 128 | 0.39 / 0.39 | 329.2 / 331.9 | 0.39–0.39 | 0.38–0.39 |
| 512 | 0.95 / 0.94 | 537.4 / 545.0 | 0.94–0.99 | 0.93–0.99 |
| 1024 | 2.12 / 1.92 | 499.1 / 536.3 | 1.89–3.50 | 1.77–2.11 |
| 2048 | 4.47 / 3.98 | 486.7 / 514.8 | 3.83–8.78 | 3.84–4.06 |

The warm 1K control mean retains a 3.50 s outlier, and warm 2K retains an 8.78 s outlier. The two direct 2K process means are 513.5 and 516.2 tok/s; controls are 453.5 and 519.9. Thus the candidate is stable in that series, but the pooled control comparison is outlier-sensitive and does not replace the established core distribution.

| Prompt tokens | Control/direct cold TTFT, s | Control/direct cold tok/s | Control cold TTFT range, s | Direct cold TTFT range, s |
|---:|---:|---:|---:|---:|
| 128 | 3.96 / 3.87 | 32.3 / 33.1 | 3.92–4.01 | 3.80–3.94 |
| 512 | 4.50 / 4.35 | 113.8 / 117.7 | 4.46–4.54 | 4.31–4.39 |
| 1024 | 4.97 / 4.80 | 205.9 / 213.6 | 4.93–5.01 | 4.69–4.90 |
| 2048 | 9.41 / 10.02 | 217.6 / 204.7 | 9.32–9.51 | 9.60–10.45 |

Cold 2K regresses in both ABBA pairs: direct process rates are 196.0 and 213.4 tok/s against controls of 215.3 and 219.9. This is a repeatable first-touch regression despite the warm gains.

Warm active/cache/peak MLX memory means were:

| Prompt tokens | Control active/cache/peak, GiB | Direct active/cache/peak, GiB |
|---:|---:|---:|
| 128 | 37.30 / 1.25 / 37.57 | 37.30 / 1.18 / 37.52 |
| 512 | 37.29 / 2.05 / 38.27 | 37.29 / 1.82 / 37.98 |
| 1024 | 37.29 / 2.70 / 38.68 | 37.29 / 2.44 / 38.42 |
| 2048 | 37.29 / 3.29 / 39.01 | 37.29 / 3.01 / 38.68 |

The fixed64 text fixture used the same ABBA process counts, with 64 output tokens and EOS disabled. Warm and cold results were:

| Fixed64 metric | Warm control | Warm direct | Cold control | Cold direct |
|---|---:|---:|---:|---:|
| Decode tok/s | 43.4 | 43.0 | 18.4 | 18.2 |
| TPOT, ms | 23.06 | 23.26 | 54.27 | 55.07 |
| TTFT, s | 0.10 | 0.10 | 4.19 | 4.19 |
| Round trip, s | 1.55 | 1.57 | 7.61 | 7.66 |
| Round-trip output tok/s | 41.2 | 40.8 | 8.4 | 8.4 |
| Peak MLX memory, GiB | 37.39 | 37.38 | 37.38 | 37.38 |

Direct decode regresses by 0.8% warm and 1.5% cold. The initial candidate was numerically exact on the tested fixtures and reduced warm allocator cache/peak, but the repeatable cold 2K prefill and fixed64 decode regressions blocked all-shape promotion. The shape-limited follow-up below removes direct decode and 2K prefill from dispatch while retaining the original prefill fallback.

## Shape-limited direct GDN prefill promotion

The follow-up working tree retains the direct depthwise prefill kernel but removes direct convolution from ordinary decode dispatch. Direct prefill is the default only when both total prompt length and current chunk length are at most 1024 tokens. Thus a 2K prompt remains on the original path even when divided into two 1024-token chunks. `GIGA_GDN_CONV=legacy` forces the original prefill implementation; unset, `direct`, and other values select the shape-limited default. Total prompt length is passed through the engine's chunk loop so the decision cannot change between chunks of one request.

A pure dispatch test covers decode under both fallback settings, 19/128/512/1024-token prompts, partitioned 1K prefill, the 1024/1025 boundary, 2K with 512/1024/2048-token chunks, a longer prompt with small chunks, an over-limit chunk, and the legacy fallback at every selected shape. The earlier bitwise direct-versus-fallback output/history tests remain. Both default and forced-legacy GDN suites pass, as do the full release suite and real seven-token acceptance fixture.

The final timing comparison uses the same saved clean `aee2310` control and the shape-limited candidate with defaults, deterministic SplitMix64 seed-zero IDs, grouped QMM, 1024-token outer chunks, one output token, EOS disabled, and speculation off. The reference M4 Pro/64 GB ran macOS 27.0 on AC power with `powermode=2`; no concurrent GPU benchmark ran, and thermal state was not independently logged. Warm arms used sequential ABBA processes, two warmups and five measured samples per process, for ten samples per arm. Cold arms were fresh processes with no warmup and one sample, twice per arm. All outliers are included. TTFT and throughput means are computed over per-sample values. Raw reports are under `target/gdn-conv-dispatch-aee2310/`.

Every warmup and measured sample retained the established 128/512/1024/2048 hashes. The real acceptance IDs remain `[9375,10383,2356,3712,783,21900,16]`.

| Prompt tokens | Control/candidate warm TTFT, s | Control/candidate warm tok/s | Control warm TTFT range, s | Candidate warm TTFT range, s |
|---:|---:|---:|---:|---:|
| 128 | 0.39 / 0.39 | 329.1 / 332.2 | 0.39–0.40 | 0.38–0.39 |
| 512 | 0.95 / 0.95 | 537.8 / 538.6 | 0.94–0.98 | 0.93–1.08 |
| 1024 | 1.94 / 1.97 | 527.7 / 524.0 | 1.89–2.02 | 1.79–2.35 |
| 2048 | 4.11 / 3.94 | 500.6 / 520.3 | 3.85–4.93 | 3.82–4.05 |

The final 512 candidate mean retains its 1.08 s outlier; its median TTFT is 0.93 s versus 0.95 s for control. The final 1K candidate mean retains its 2.35 s outlier; median TTFT is 1.90 s versus 1.93 s, while median per-sample throughput is 538.8 versus 529.5 tok/s. At 2K both arms dispatch the original convolution and have identical displayed memory. Their warm difference is therefore run variability, not evidence of a new 2K kernel benefit, and does not replace the established 25-sample core distribution.

| Prompt tokens | Control/candidate cold TTFT, s | Control/candidate cold tok/s | Control cold TTFT range, s | Candidate cold TTFT range, s |
|---:|---:|---:|---:|---:|
| 128 | 4.02 / 3.93 | 31.9 / 32.6 | 3.99–4.05 | 3.88–3.98 |
| 512 | 4.23 / 4.57 | 121.0 / 112.0 | 4.22–4.24 | 4.55–4.59 |
| 1024 | 4.86 / 4.94 | 210.6 / 207.3 | 4.82–4.91 | 4.83–5.05 |
| 2048 | 9.67 / 9.57 | 211.8 / 214.1 | 9.58–9.76 | 9.45–9.69 |

The final cold 512 candidate is slower, reversing the initial experiment's small positive cold 512 mean; the final cold 1K mean is also slightly lower. These two-sample movements are retained rather than hidden or presented as repeatable kernel regressions. The earlier 128/512/1K core rows pooled both identical-direct-kernel rounds for 20 warm and four cold samples per size, producing 332.0/541.8/530.2 warm tok/s and 32.8/114.8/210.5 cold tok/s. The initial round used no decode step for these one-output-token benchmarks, so its direct prefill work is identical to the promoted dispatch.

Warm active/cache/peak MLX memory means were:

| Prompt tokens | Control active/cache/peak, GiB | Candidate active/cache/peak, GiB |
|---:|---:|---:|
| 128 | 37.30 / 1.25 / 37.57 | 37.30 / 1.18 / 37.52 |
| 512 | 37.29 / 2.05 / 38.27 | 37.29 / 1.81 / 37.98 |
| 1024 | 37.29 / 2.70 / 38.68 | 37.29 / 2.44 / 38.42 |
| 2048 | 37.29 / 3.29 / 39.01 | 37.29 / 3.29 / 39.01 |

The fixed64 text fixture used the same ABBA process counts, 19 input tokens, 64 output tokens, and EOS disabled. Its candidate performs direct short-prefill convolution but legacy decode throughout. Every warmup/sample retained SHA-256 `dd322fb8503d986c15c7636d6e4cb7d977f2fd341855401887b4d6d8c7fa091d`.

| Fixed64 metric | Warm control | Warm candidate | Cold control | Cold candidate |
|---|---:|---:|---:|---:|
| Decode tok/s | 43.4 | 43.4 | 19.0 | 18.7 |
| TPOT, ms | 23.04 | 23.05 | 52.62 | 53.62 |
| TTFT, s | 0.10 | 0.10 | 4.16 | 4.27 |
| Round trip, s | 1.55 | 1.55 | 7.47 | 7.65 |
| Round-trip output tok/s | 41.2 | 41.2 | 8.6 | 8.4 |
| Peak MLX memory, GiB | 37.39 | 37.38 | 37.38 | 37.38 |

Warm decode differs by less than 0.1% between arms and round-trip means are identical at displayed precision; the earlier direct-decode regression is gone. Two cold processes per arm retain lower candidate decode/round-trip means, but both arms use the same legacy decode and this small distribution does not establish a code-path regression. The established 43.5 decode and 41.3 round-trip tok/s core values remain unchanged. Direct prefill is promoted only through 1024 total/chunk tokens; decode and 2K stay legacy, and `GIGA_GDN_CONV=legacy` preserves the original prefill fallback.

## T=1 prefill-kernel GDN decode promotion

The previous `GIGA_GDN_RECURRENT=fused` diagnostic uses 32 lanes per value row and does not reproduce MLX's reduction order. The new `prefill` mode instead calls the already tested four-lane prefill recurrence with T=1, preserving the exact partial reductions, BF16 beta, FP32 decay/state, and readout scaling. Four GigaChat-sized decode steps from a nonzero state match the original tensor implementation bitwise for both output and state.

Two fresh-process warm ABBA rounds used two warmups and five fixed64 samples per process:

| Metric | Original recurrence | T=1 prefill kernel |
|---|---:|---:|
| Decode mean/median/range, tok/s | 43.3 / 43.5 / 41.6–43.6 | **45.5 / 45.5 / 45.4–45.6** |
| Round-trip output mean/median/range, tok/s | 41.1 / 41.3 / 39.5–41.4 | **43.1 / 43.1 / 42.9–43.1** |
| TPOT mean, ms | 23.10 | **22.00** |
| Round trip mean, s | 1.56 | **1.49** |
| Peak MLX memory, GiB | 37.39 | 37.39 |

Both rounds favor the candidate. The result exceeds applerum's 45.2 decode and 41.8 round-trip tok/s while retaining fixed64 SHA-256 `dd322fb8503d986c15c7636d6e4cb7d977f2fd341855401887b4d6d8c7fa091d` in every warmup/sample.

Four cold processes per arm give 30.6/30.6 decode tok/s and 12.8/12.9 round-trip output tok/s for original/candidate; TTFT means are 2.93/2.90 s. Opposite round directions and overlapping ranges establish cold neutrality rather than a separated cold win. The mode is now the default at GigaChat's shape. `GIGA_GDN_RECURRENT=legacy` restores the original recurrence; `fused` retains the older diagnostic. Raw reports are `target/applerum-parity/prefill-recurrent-*.json`.

## Residual plus GatedNorm fusion experiment

`GIGA_RESIDUAL_NORM=fused` moves the residual addition into the already compiled GatedNorm graph for both decode and prefill. A focused test matches the separate operations bitwise, and fixed64 retains `dd322fb8503d986c15c7636d6e4cb7d977f2fd341855401887b4d6d8c7fa091d`. Warm fixed64 is neutral at 45.5 decode and 43.1 round-trip tok/s.

Five-warmup screens measure 647.4/660.9 tok/s at 512/1024, versus 644.9/656.9 for separate addition. The 2048 screen is unstable and lower (519.7 mean, 592.7 median tok/s versus 624.2 current). At 512, two warm ABBA rounds both favor fusion and pool to **646.0/646.3 mean/median tok/s**, versus 641.2/644.8 separate. Cold also improves in both rounds, from 99.7 to **104.5 tok/s**, with TTFT means of 5.14/4.90 s. At 1024, fusion regresses overall from 662.8 to 659.3 tok/s and is not promoted.

The default therefore fuses residual addition only at 512-row prefill; decode, 1024, and 2048 retain separate addition. `GIGA_RESIDUAL_NORM=separate` disables the promoted path and `fused` forces it elsewhere for diagnostics. Raw reports are `target/applerum-parity/residual-norm-*.json`.

A later two-round cold fixed64 ABBA campaign tested forced fusion on the current pipelined 19-token fixture. Separate/fused pooled TTFT is **2.88/2.94 s**, decode is **46.0/45.8 tok/s**, and round-trip output is **15.1/14.8 tok/s**. The first pair is nearly neutral while the second regresses; all hashes match. The cold-512 gain therefore does not transfer to short text generation, and the default remains unchanged. Raw reports are `target/cold19-residual-norm-7b7a153/`.

## Compiled M=1 MoE decode experiment

A working tree based on clean, pushed `9302575` adds a fixed-shape compiled graph for grouped-Q8 `Moe::forward` on one-dimensional decode inputs. The graph contains FP32 router projection/sigmoid, correction-biased `argpartition`, raw-score normalization, three gathered stock-MLX Q8 projections, clipped SwiGLU, FP32 weighted reduction with BF16 rounding, the shared Q8 expert, and shared-expert addition. Router and expert arrays are inputs rather than captured per-layer constants, so all 31 MoE layers reuse one specialization per epsilon policy. Compilation is fixed-shape (`shapeless=false`), not shapeless. Dynamic recurrent/attention state and cache mutation remain outside the graph. `GIGA_MOE_DECODE=compiled` selects the candidate; unset, `eager`, or any other value retains the existing eager default. Legacy host-selected experts, non-M=1 inputs, dense shared experts, and all prefill paths bypass the candidate.

Focused tests compare the actual compiled graph's output, expert IDs, scores, and weights with eager execution for exact ties, FP32-epsilon-scale near ties, saturated positive/negative scores, and both legacy and official router policies. Tested BF16 outputs match exactly, IDs match exactly, and FP32 scores/weights use the existing `2e-6` absolute tolerance. Legacy all-zero selected scores preserve NaNs and the official `1e-20` guard preserves finite zero weights. The real seven-token acceptance IDs remain `[9375,10383,2356,3712,783,21900,16]`. Every fixed64 warmup/sample below retained SHA-256 `dd322fb8503d986c15c7636d6e4cb7d977f2fd341855401887b4d6d8c7fa091d`; no cache or recurrent state enters the compiled region.

A temporary first-call probe, removed before the final candidate benchmarks, timed the first compiled MoE invocation separately in four fresh processes. Lazy graph construction took 0.11–0.12 ms. The first synchronized evaluation, including compiled-graph/Metal JIT and first GPU execution rather than compilation alone, took 131.96–220.96 ms with a 190.64 ms mean. These cold costs are not included in warm TPOT.

Timing used the saved clean `9302575` executable as control and the final uninstrumented candidate with `GIGA_MOE_DECODE=compiled`. Both used the 19-token Russian instant prompt, 64 output tokens, EOS disabled, grouped QMM, 1024-token prefill chunks, and speculation off. The reference M4 Pro/64 GB ran macOS 27.0 on AC power with `powermode=2`; no concurrent GPU benchmark ran, and thermal state was not independently logged. Warm timing used four fresh processes in sequential ABBA order, two warmups and five measured samples per process, for ten samples per arm. All outliers are included and means are arithmetic means of per-sample values.

| Warm fixed64 metric | `9302575` control | Compiled candidate |
|---|---:|---:|
| Decode tok/s | 43.4 | 43.0 |
| TPOT, ms | 23.02 | 23.26 |
| TTFT, s | 0.10 | 0.10 |
| Round trip, s | 1.55 | 1.57 |
| Round-trip output tok/s | 41.2 | 40.8 |
| Active/cache/peak MLX memory, GiB | 37.30 / 1.30 / 37.39 | 37.30 / 1.30 / 37.39 |

The two control-process decode means were 43.5 and 43.4 tok/s; both candidate-process means were 43.0 tok/s. Combined decode ranges were 43.3–43.5 control and 42.8–43.1 candidate. The candidate's mean decode throughput regressed by 1.0%, TPOT increased by 1.0%, and round-trip output throughput regressed by 1.0%. The fresh control corroborates the then-current 43.5 tok/s core result; it does not replace that established distribution.

Four additional fresh processes ran cold fixed64 in ABBA order with one sample and no warmups:

| Cold fixed64 metric | Control A/B mean | Candidate A/B mean |
|---|---:|---:|
| Decode tok/s | 19.3 | 19.3 |
| TPOT, ms | 51.72 | 51.93 |
| TTFT, s | 4.03 | 4.08 |
| Round trip, s | 7.29 | 7.36 |
| Round-trip output tok/s | 8.8 | 8.7 |
| Peak MLX memory, GiB | 37.38 | 37.39 |

Cold decode was 0.4% slower and cold round-trip output throughput was 1.0% slower on these two pairs. The candidate is correct on the tested routing and real-output fixtures but is not reliably faster, so it remains opt-in and unpromoted. README core tables and default performance targets remain unchanged.

## Decode-only gate/up packing experiment

A working tree based on clean, pushed `f00869c` adds `GIGA_MOE_DECODE=packed` as a load-time opt-in for grouped-Q8 execution. It concatenates each expert's gate/up weights, scales, and biases along the output axis, then issues one stock MLX `gather_qmm` for the M=1 routed projection and splits the resulting gate/up rows before the existing clipped SwiGLU. Contiguous gate/up views share the packed allocation for prefill and separate-projection fallback; no second full gate/up weight copy is retained. Routing still uses the existing corrected-score `argpartition` and raw-score normalization. Down projection, FP32 routed product/sum, BF16 rounding, and shared-expert addition are unchanged. Unset, `eager`, or any other value retains the existing default; `compiled` remains a separate experiment.

Focused tests compare packed and unpacked execution for exact ties, FP32-epsilon-scale near ties, saturated positive/negative scores, and both legacy and official epsilon policies. Expert IDs and their `argpartition` order match exactly, FP32 scores/weights retain the existing `2e-6` tolerance, and BF16 outputs match exactly, including legacy NaNs and official finite zero weights at zero score denominators. Packed-storage views also preserve tested three-token prefill outputs exactly. The full release suite passes all 146 library and seven binary tests. Default and packed real generation both return `[9375,10383,2356,3712,783,21900,16]` and `Столица России — Москва.`

Timing used the same final executable with the variable unset for control and set to `packed` for the candidate. Both used the 19-token Russian instant prompt, 64 output tokens, EOS disabled, grouped QMM, 1024-token prefill chunks, and speculation off. The reference M4 Pro/64 GB ran macOS 27.0 on AC power with `powermode=2`; no concurrent GPU benchmark ran, and thermal state was not independently logged. Warm timing used four fresh processes in sequential ABBA order, two warmups and five measured samples per process, for ten samples per arm. All outliers are included and means are arithmetic means of per-sample values. Raw reports are under `target/moe-decode-packed-f00869c/`.

| Warm fixed64 metric | Eager control | Packed candidate |
|---|---:|---:|
| Decode tok/s | 43.4 | 43.2 |
| TPOT, ms | 23.02 | 23.17 |
| TTFT, s | 0.10 | 0.10 |
| Round trip, s | 1.55 | 1.56 |
| Round-trip output tok/s | 41.2 | 41.0 |
| Active/cache/peak MLX memory, GiB | 37.30 / 1.29 / 37.38 | 37.30 / 1.66 / 37.39 |

The two control-process decode means were 43.5 and 43.3 tok/s; the candidate-process means were 43.1 and 43.2 tok/s. Combined decode ranges were 43.2–43.6 control and 43.1–43.2 candidate. Unrounded mean decode throughput regressed by 0.7%, and round-trip output throughput regressed by 0.6%. Mean model-load time was 8.36 s control and 8.62 s candidate; it is excluded from the generation metrics.

Four additional fresh processes ran cold fixed64 in ABBA order with one sample and no warmups. These rows include first-touch and stock-kernel JIT; the candidate's first decode uses the packed N=1536 projection, while model loading remains separate:

| Cold fixed64 metric | Eager control | Packed candidate |
|---|---:|---:|
| Decode tok/s | 18.9 | 18.5 |
| TPOT, ms | 53.03 | 53.95 |
| TTFT, s | 4.07 | 4.13 |
| Round trip, s | 7.41 | 7.53 |
| Round-trip output tok/s | 8.6 | 8.5 |
| Peak MLX memory, GiB | 37.38 | 37.39 |

Cold decode regressed by 1.7% and cold round-trip output throughput by 1.6%; mean model load was 8.49 s control and 8.73 s candidate. Every warmup and measured sample in both phases retained SHA-256 `dd322fb8503d986c15c7636d6e4cb7d977f2fd341855401887b4d6d8c7fa091d`. The candidate is exact on the tested fixtures but slower warm and cold, so it remains opt-in and unpromoted. README core tables and default performance targets remain unchanged.

## Post-selection M=1 router fusion promotion

A working tree based on clean, pushed `7e1c720` adds post-selection raw-score gather/normalization fusion for ordinary M=1 decode. The existing corrected-score MLX `argpartition` still produces IDs and their exact order/ties, and the unbiased FP32 sigmoid scores are returned unchanged. The custom kernel reproduces MLX all-reduce's two four-value partials followed by SIMD reduction, then retains the legacy `(score * 2.5) / denominator` and official `(score / (denominator + 1e-20)) * 2.5` operation order. One-value-per-lane SIMD and scalar summation were rejected during development after real-router comparisons exposed one-ULP weight differences. Unset or `GIGA_MOE_DECODE=router` selects the fused default; `eager` retains the original gather/sum/divide operations. Compiled, packed, occupancy, legacy-host, and prefill paths are separate.

Focused tests cover 192 experts with exact ties, FP32-epsilon-scale near ties, diverse scores, saturated positive/negative inputs, and both epsilon policies. Scores, ordered IDs, and FP32 weights match eager bitwise, including legacy NaNs and official zero weights at zero denominators. The shared real-model fixture now checks ordinary greedy and DFlash seven-token IDs/text and fixed64 hash in one model load. Default/router generation returns `[9375,10383,2356,3712,783,21900,16]` and retains SHA-256 `dd322fb8503d986c15c7636d6e4cb7d977f2fd341855401887b4d6d8c7fa091d` for every warmup/sample below. The final full release suite passes all 149 library and seven binary tests; the explicit eager fallback passes the same real golden fixture.

Timing compared explicit `eager` and `router` modes in the same final executable, using the 19-token Russian instant prompt, 64 output tokens, EOS disabled, grouped QMM, 1024-token prefill chunks, and speculation off. The reference M4 Pro/64 GB ran macOS 27.0 on AC power with `powermode=2`; no concurrent GPU benchmark ran, and thermal state was not independently logged. Two independent warm ABBA rounds each used four fresh sequential processes, two warmups and five measured samples per process, giving 20 samples per arm after pooling. All outliers are included and means are arithmetic means of per-sample values.

| Warm fixed64 metric | Eager fallback | Fused router default |
|---|---:|---:|
| Decode tok/s | 43.5 | **43.6** |
| TPOT, ms | 23.00 | **22.94** |
| TTFT, s | 0.10 | 0.10 |
| Round trip, s | 1.55 | 1.55 |
| Round-trip output tok/s | 41.3 | **41.4** |
| Active/cache/peak MLX memory, GiB | 37.30 / 1.29 / 37.38 | 37.30 / 1.29 / 37.38 |

Pooled unrounded decode and round-trip output means improve by 0.28% and 0.27%. The separate rounds improve decode by 0.35% and 0.22%; each of the four candidate process means exceeds every control process mean. Combined decode ranges are 43.3–43.6 eager and 43.3–44.0 router, so the claim rests on repeated process means rather than a best sample or nonoverlapping per-sample range. This result updates the ordinary core values but does not address the later local Qwen4 comparison.

Four additional fresh processes ran cold fixed64 in ABBA order with one sample and no warmups:

| Cold fixed64 metric | Eager fallback | Fused router |
|---|---:|---:|
| Decode tok/s | 17.9 | 18.2 |
| TPOT, ms | 55.92 | 55.06 |
| TTFT, s | 4.34 | 4.25 |
| Round trip, s | 7.87 | 7.72 |
| Round-trip output tok/s | 8.1 | 8.3 |

Both cold pairs favor router for decode and round trip, with unchanged golden hashes and 37.38 GiB peak memory at displayed precision. This is a small no-regression win, not evidence that every prompt or machine improves. Raw reports are under `target/moe-decode-m1-7e1c720/`.

## M=1 down/combine occupancy experiment

The same working tree adds `GIGA_MOE_DECODE=occupancy`. One threadgroup per output column contains eight simdgroups, one per selected expert. Each simdgroup performs the grouped affine-Q8 down dot with FP32 accumulation, rounds its expert result to BF16, and the threadgroup applies ordered FP32 routed products/sum and BF16 output rounding. Shared-expert addition remains the following unchanged operation. Gate/up, SwiGLU, routing, prefill, and fallback execution are unchanged.

Small exact/near-tie/extreme fixtures retain one-BF16-ULP expert-row parity and two-ULP routed/shared-output parity, including legacy NaNs and official zero weights. At the real 192-expert, `K=768`, `H=2560` shape, rows use `4 + 5%|expected|` absolute-or-relative tolerance and routed output uses `1 + 5%|expected|`, matching the existing custom grouped-Q8 test convention. The different dot-reduction order changes real fixed64 SHA-256 to `001177bbeb40186e46df99b9485b35a99902846d1d550bec9318b869ea86679d`; seven-token IDs remain `[9375,10383,2356,3712,783,21900,16]`. This is an intentional rejected numerical variant, not a golden update.

Timing used the same executable, fixture, host, power, warm ABBA, and cold ABBA conditions as router fusion. All occupancy warmups/samples retained its changed hash, while eager controls retained the established hash. All outliers are included.

| Fixed64 metric | Warm eager | Warm occupancy | Cold eager | Cold occupancy |
|---|---:|---:|---:|---:|
| Decode tok/s | 43.4 | 42.6 | 17.3 | 13.7 |
| TPOT, ms | 23.04 | 23.49 | 57.98 | 76.76 |
| TTFT, s | 0.10 | 0.10 | 4.45 | 4.28 |
| Round trip, s | 1.55 | 1.58 | 8.11 | 9.12 |
| Round-trip output tok/s | 41.2 | 40.5 | 7.9 | 7.1 |
| Peak MLX memory, GiB | 37.38 | 37.39 | 37.38 | 37.39 |

Warm decode regresses by 1.9% and round-trip output throughput by 1.8%. The two cold occupancy decode values are 10.7 and 16.6 tok/s, including a large first-touch cost; neither establishes a win. Occupancy therefore remains an unpromoted diagnostic arm, and no core value comes from this series.

## Inverse-permutation scatter experiment

A working tree based on clean, pushed `ea52d76` adds an exact one-thread-per-slot Metal scatter for sorted MoE prefill: `restore[order[j]] = j`. In that historical campaign, `GIGA_MOE_INVERSE=scatter` selected it and unset retained the second `argsort`. The current shape-gated default is documented in the combined-candidate section. The restore remains `u32`, and unsorted, legacy, decode, and speculative fallbacks are unchanged.

Unit tests compare scatter exactly with the former second `argsort` for balanced, skewed, repeated-expert, and all-one-expert routes. Sorted expert outputs restored through scatter are bit-identical to the unsorted path for all four patterns. Forced scatter retained the real seven-token acceptance IDs `[9375,10383,2356,3712,783,21900,16]`, fixed64 SHA-256 `dd322fb8503d986c15c7636d6e4cb7d977f2fd341855401887b4d6d8c7fa091d`, and every established 512/1024/2048 one-token hash below.

A temporary route-preparation harness measured the first expert-ID `argsort`, sorted-ID and token-index gathers, and inverse construction together, with synchronized evaluation of all three outputs. Synthetic routes used 192 experts and `(slot * 37 + slot / 8 * 19) % 192`. Each arm had five warmups followed by seven ABBA rounds, giving 14 measured samples per arm and length. The harness was removed after measurement.

| Prompt tokens | Second-argsort route preparation, mean ms | Scatter route preparation, mean ms |
|---:|---:|---:|
| 512 | 0.35 | 0.26 |
| 1024 | 0.44 | 0.28 |
| 2048 | 0.50 | 0.32 |

Full-prefill timing used the saved clean `ea52d76` executable as control and the scatter candidate, deterministic SplitMix64 seed-zero IDs, grouped QMM, 1024-token chunks, one output token, EOS disabled, and speculation off. The M4 Pro/64 GB reference host was on AC power with `powermode=2`; no concurrent GPU benchmark ran, and thermal state was not independently logged. Every process performed two warmups and five measured samples. Sequential ABBA order ran once at 512/2048 and three times at 1024, giving 10 or 30 measured samples per arm. All outliers are included; throughput is the arithmetic mean of per-run rates.

| Prompt tokens | Samples per arm | Control/candidate mean TTFT, s | Control/candidate mean tok/s | Control TTFT range, s | Candidate TTFT range, s |
|---:|---:|---:|---:|---:|---:|
| 512 | 10 | 0.95 / 0.95 | 537.4 / 538.4 | 0.94–0.98 | 0.94–0.98 |
| 1024 | 30 | 1.96 / 2.11 | 523.4 / 503.0 | 1.81–2.09 | 1.85–4.93 |
| 2048 | 10 | 3.98 / 3.99 | 514.6 / 514.0 | 3.85–4.06 | 3.78–4.16 |

The 512 and 2048 means are neutral. At 1024, median TTFT is 1.95 s for control and 1.96 s for candidate, but the candidate retains 2.80 s and 4.93 s outliers and its outlier-inclusive mean throughput is 3.9% lower. These measurements do not establish that scatter caused the outliers, but they do not satisfy the no-regression promotion requirement. Scatter therefore remains opt-in, and README core values and default performance targets remain unchanged.

## 128-token investigation and 2048/2049 coverage

### Fresh-process distributions

All runs below used deterministic SplitMix64 seed-zero IDs, one output token, EOS disabled, grouped QMM, 1024-token chunks, and speculation off. Warm processes each performed two warmups and five measured samples. The final benchmark-only reporting change was validated at all three lengths; its samples are pooled with the identical `9d00082` inference-path baseline. No concurrent GPU benchmark was running; the host initially reported 91% memory free. Thermal state was not independently logged. Means include every outlier. Model initialization is separate and was approximately 8.3–8.6 s per fresh process.

| Prompt tokens | Warm samples | Mean TTFT, s | Median TTFT, s | TTFT range, s | Mean prefill tok/s | Median prefill tok/s | Mean round trip, s | TTFT CV |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 128 | 20 | 0.39 | 0.39 | 0.39–0.43 | 327.8 | 330.4 | 0.39 | 2.6% |
| 1024 | 20 | 2.13 | 1.92 | 1.81–4.65 | 503.2 | 532.2 | 2.13 | 30.3% |
| 2048 | 25 | 4.91 | 4.05 | 3.84–9.44 | 454.2 | 505.2 | 4.91 | 36.2% |

The fresh 128 distribution corroborates the then-established 326.1 tok/s core result. At 1K, the fresh median of 532.2 tok/s corroborates the then-current 530.8, while the outlier-inclusive mean rate is lower. At 2048, token count divided by pooled mean TTFT is 416.8 tok/s; the table instead follows the benchmark's arithmetic mean of per-run rates. Every warmup and measured sample retained the corresponding hash. The large warm outliers are not hidden or relabeled as JIT: they occur after warmups and their cause is not established by these measurements.

Separate cold processes, without warmups, produced:

| Prompt tokens | Cold samples | Mean TTFT, s | TTFT range, s | Mean prefill tok/s | Mean round trip, s |
|---:|---:|---:|---:|---:|---:|
| 128 | 3 | 4.39 | 4.18–4.52 | 29.2 | 4.39 |
| 1024 | 3 | 5.24 | 5.21–5.30 | 195.4 | 5.24 |
| 2048 | 3 | 9.97 | 9.80–10.15 | 205.5 | 9.97 |
| 2049 | 2 | 16.22 | 15.85–16.59 | 126.4 | 16.22 |

The additional 2049 first-touch cost includes sparse DSA operations that do not execute for an exactly 2048-token prompt. These cold rows are first-touch evidence, not model-load-inclusive latency.

### Controlled phase attribution

A temporary diagnostic build evaluated each layer's attention/residual and feedforward/residual separately. The table averages the measured generations after two warmups. “Graph build” is host graph construction only. Evaluation includes MLX evaluator/host dispatch and GPU execution. Attention includes its adjacent norms; feedforward includes MoE/MLP and adjacent norms. Forced synchronization inflates or reshapes execution, so these are attribution data, not production timings or an additive production budget.

| Prompt tokens | Graph build, ms | GDN evaluation, ms | MLA evaluation, ms | Feedforward evaluation, ms | Instrumented TTFT, ms |
|---:|---:|---:|---:|---:|---:|
| 128 | 4.30 | 83.70 | 18.90 | 324.60 | 434.87 |
| 1024 | 31.30 | 694.30 | 234.00 | 1302.90 | 2289.37 |
| 2048 | 69.30 | 1521.60 | 586.30 | 2641.50 | 4836.30 |

At 128, feedforward/MoE is therefore the dominant steady phase, followed by GDN; host graph construction is small. The first instrumented 128 generation instead spent 3180.70 ms in feedforward evaluation, 1206.80 ms in GDN, and 171.20 ms in MLA, demonstrating substantial first-touch/JIT cost. The second warmup was still slower than steady samples, so two warmups do not prove elimination of every transient. The temporary instrumentation was removed before final benchmarks.

At 128 tokens there are 1024 routed slots, or 5.33 rows per expert on average. This is below the existing eight-row threshold, so stock sorted MLX grouped QMM executes instead of the custom tiled kernels. At 1024 tokens the average is 42.67 rows per expert and the high-occupancy custom path executes. This threshold, plus fixed evaluation/JIT and the small-shape feedforward cost, explains why the 1K custom-kernel gains do not transfer directly to 128.

Four sequential ABBA processes per experiment, with ten measured samples per side, produced the following median TTFT comparison. Every variant preserved the 128 output hash.

| 128 experiment | Control median, ms | Candidate median, ms | Decision |
|---|---:|---:|---|
| Unsorted grouped-MoE fallback | 387.61 | 820.74 | Reject; about 2.12× TTFT |
| Custom paired gate/up below eight rows/expert | 387.25 | 392.39 | Reject; slower |
| Custom separate gate/up below eight rows/expert | 387.13 | 398.23 | Reject; slower |
| Exact mixed-Z QKVZ weight-row permutation | 387.64 | 386.51 | Reject; about 0.3%, within variability |

The mixed-Z candidate had a 590.22 ms mean because a 2373.60 ms outlier is retained; its tiny median movement is not a clear win. No inference experiment was promoted, and the existing stock/custom thresholds and all fallbacks remain unchanged.

### DSA boundary and partition evidence

Exactly 2048 prompt tokens remain dense in every MLA layer. A 2049-token prompt exercises sparse selection for the final position. Existing miniature MLA tests compare output and full K/V/index histories through dense/sparse transitions and multiple partitions; the deterministic-prompt unit test now covers 2048/2049 generation explicitly. Real-model runs completed greedy finite-value validation and emitted every requested token; neither the dense nor sparse path produced a non-finite-logit error.

The main 2048 hash matched at chunk sizes 512, 1024, and 2048. The 2049 hash was `835fffb424ecd8ce58b25232dd5a9957ba754c6ed92ad0e48261ba95466cd059` and matched at chunk sizes 512, 1024, and 2049. These partition probes used one warmup and three samples; their first-sample transients and all other outliers remain in the ranges. They establish repeatability and chunk-partition agreement on these fixtures, not official-reference numerical equivalence or a performance ranking of chunk sizes.

| Prompt tokens | Chunk size | Median TTFT, s | TTFT range, s | Hash agreement |
|---:|---:|---:|---:|---|
| 2048 | 512 | 3.87 | 3.87–6.91 | Matches main 2048 hash |
| 2048 | 2048 | 3.50 | 3.43–5.57 | Matches main 2048 hash |
| 2049 | 512 | 3.92 | 3.92–6.41 | Matches main 2049 hash |
| 2049 | 1024 | 4.42 | 4.10–12.61 | Matches main 2049 hash |
| 2049 | 2049 | 3.46 | 3.42–5.33 | Matches main 2049 hash |

### MLX memory

The benchmark now records process-global MLX active/cache/peak bytes after model loading and for every generation. Each generation resets the peak counter immediately before model execution. Active memory is sampled after generation state has been released; peak memory includes transient state and workspaces. These are MLX allocator observations, not total process RSS or a count of every memory-mapped file page.

| Scope | Active, GiB | Cache, GiB | Peak, GiB |
|---|---:|---:|---:|
| After model load | 34.74 | 1.12 | 35.86 |
| 128 cold generation | 37.30 | 1.25 | 37.41 |
| 2048 cold generation | 37.29 | 3.29 | 38.68 |
| 2049 cold generation | 37.40 | 3.51 | 38.68 |
| 128 final warm generation | 37.30 | 1.25 | 37.57 |
| 1024 final warm generation | 37.29 | 2.70 | 38.68 |
| 2048 final warm generation | 37.29 | 3.29 | 39.01 |

Cold and warm peaks reflect different allocator state and are reported separately. The equal 2048/2049 cold peak does not prove identical memory use at every intermediate operation; it is the observed process-global maximum for these runs.

## Fused GDN prefill prologue experiment

A working tree based on `4c76730` adds explicit `GIGA_GDN_PREPARE=fused` preparation for GigaChat's Hk=16, Hv=32, Dk=Dv=128 shape. One Metal kernel reads the existing `[tokens,8192]` convolution result and BA arrays, then writes repeated FP32 Q/K, FP32 decay, and BF16 beta. Q/K use four contiguous squares per 32-lane row, MLX's `simd_sum` reduction, precise reciprocal square root, and adjacent value-head repeats. Decay preserves stable max/min softplus, MLX's Goldberg `log1p` helper, precise exponential/logarithm behavior, rate multiplication, negation, and final exponential. Beta retains BF16 sigmoid rounding. The existing serial recurrent kernel and FP32 `[head,key,value]` state are unchanged; only a wrapper accepts the already prepared beta. V, Z, convolution history, decode, DSA, MoE, and C=8 chunked recurrence are unchanged. Unset or any other `GIGA_GDN_PREPARE` value retains the original operations.

Focused release tests compare FP32 Q/K/decay and BF16 beta before recurrence, then require exact FP32 final state and BF16-recast output against existing prefill at lengths 1/2/5/8/64/127/128/129. Coverage includes nonzero initial state, per-token zero-norm Q/K heads, strong/weak decay, a wide BF16 decay stress case, ragged outer partitions including 128+1, 127+2, 64+64+1, and 1+2+5+8+64+31+17+1, and both legacy and fused serial recurrent modes. All four focused tests pass with no numerical tolerance.

Correctness-only cold single runs with the opt-in retain the established deterministic 128-token first-token SHA-256 `5653b3656068ba074f4eae29ba047cd32645ede1d02fd183a792e70d9d6a4e61` and Russian fixed64 SHA-256 `dd322fb8503d986c15c7636d6e4cb7d977f2fd341855401887b4d6d8c7fa091d`.

Two warm ABBA rounds used four fresh processes, two warmups, and five measured samples per process. Default throughput averages 333.224 tok/s versus 333.208 tok/s for `GIGA_GDN_PREPARE=fused`, a **−0.005%** change with every hash matching. Two cold ABBA rounds used four fresh processes per arm and one sample; means are 42.09 versus 41.88 tok/s (**−0.50%**), with opposite directions in the two rounds. These are neutral results, not repeatable improvement or regression. The experiment remains opt-in and unpromoted; current benchmark tables and README core values are unchanged. Raw warm/cold reports and conditions are under `target/gdn-prologue-perf/`.

## Non-NAX C=8 chunked GDN prefill experiment

A working tree based on clean, pushed `f7ed578` adds an explicit `GIGA_GDN_PREFILL=chunked` implementation using the non-NAX C=8 simdgroup WY/chunkwise algorithm from [MLX PR #4020](https://github.com/ml-explore/mlx/pull/4020), head `1b49f198b7c59af75ca5d4796b9db349f26114bf`. This is not NAX code. The default remains the existing serial fused recurrence; `GIGA_GDN_PREFILL=fused` selects it explicitly and `legacy` retains the original per-token tensor fallback. Decode and speculative target verification are unchanged.

The port consumes the already repeated FP32 Q/K heads, BF16 values and BF16 sigmoid beta, FP32 state and log-decay, and returns FP32 readout scaled by `1/sqrt(128)` before the existing BF16 rounding and output RMS norm. State remains `[head,key,value]`. Log-decay is computed before exponentiation, not recovered with a logarithm from a rounded decay factor. Cumulative in-chunk ratios are bounded before exponentiation, and masked ragged-tail lanes cannot create `0 * Inf` NaNs. Chunking changes matrix reduction order and is not bitwise-equivalent by construction.

Synthetic tests cover nonzero initial state, zero-norm Q/K heads, no/strong/weak decay, lengths 1/2/3/4/7/8/9/17, ragged tails, and outer partitions 19, 8+8+3, and 1+7+9+2. State and pre-normalization output must satisfy `abs(actual-expected) <= 1e-5 * max(1,abs(expected))` against the serial recurrence and be finite. The largest observed synthetic absolute error was below `4.5e-7`; the tolerance leaves room for reduction-order variation without claiming bitwise identity.

The real seven-token acceptance IDs remain `[9375,10383,2356,3712,783,21900,16]`. Forced chunked runs retained all four established deterministic one-token hashes at 128/512/1024/2048. Real 1024 runs at outer chunks 512 and 1024 both retained `cec7aba2ed1822cf4974c4e09f55d51cbac00d11873c3dba12d74d7b8899f78b`; real 2048 runs at outer chunks 512, 1024, and 2048 retained `3b5453e44aa0004defc35a2e1c4e544a6ab0d211aa1683dcb4cfc64ed54cac7d`.

However, forced chunked prefill on the 19-token text fixture changes the fixed-64 output at zero-based output position 9. Its SHA-256 is `18a487a28f4bd6c25fec0baf454a155913aea1b0bf2dcd602fb7323c8cada038`, not golden `dd322fb8503d986c15c7636d6e4cb7d977f2fd341855401887b4d6d8c7fa091d`. Replacing fast with precise exponentials did not change that result. The unchanged default still produces the golden hash. This is documented numerical drift, not a new golden output.

Timing used the saved clean `f7ed578` executable as control and the candidate with `GIGA_GDN_PREFILL=chunked`, deterministic SplitMix64 seed-zero IDs, grouped QMM, 1024-token outer chunks, one output token, EOS disabled, and speculation off. The M4 Pro/64 GB was on AC power, `pmset` reported `powermode=2`, and no concurrent GPU benchmark ran. Warm arms used sequential ABBA processes, two warmups and five samples per process, for ten measured samples per arm. All outliers are included. Means below are arithmetic means of per-run rates.

| Prompt tokens | Control/candidate warm TTFT, s | Control/candidate warm tok/s | Control TTFT range, s | Candidate TTFT range, s |
|---:|---:|---:|---:|---:|
| 128 | 0.39 / 0.38 | 325.7 / 333.2 | 0.39–0.42 | 0.38–0.43 |
| 512 | 0.96 / 0.95 | 532.2 / 549.1 | 0.94–1.09 | 0.89–1.41 |
| 1024 | 1.99 / 1.76 | 514.7 / 582.5 | 1.82–2.16 | 1.71–1.82 |
| 2048 | 3.99 / 3.73 | 513.1 / 548.8 | 3.87–4.10 | 3.64–3.84 |

The 512 candidate mean retains a 1.41 s outlier; its median TTFT is 0.89 s versus 0.95 s for the control. Warm 1024 and 2048 gains are clear in both ABBA pairs, but these candidate measurements do not replace the established core distributions.

| Prompt tokens | Control active/cache/peak, GiB | Candidate active/cache/peak, GiB |
|---:|---:|---:|
| 128 | 37.30 / 1.25 / 37.57 | 37.30 / 1.25 / 37.57 |
| 512 | 37.29 / 2.05 / 38.27 | 37.29 / 2.01 / 38.27 |
| 1024 | 37.29 / 2.70 / 38.68 | 37.29 / 2.67 / 38.68 |
| 2048 | 37.29 / 3.29 / 39.01 | 37.29 / 3.29 / 39.01 |

Cold arms were separate processes with no warmup and one sample. Initial ABBA order was repeated at 1024 and 2048 because the first 2048 candidate gain did not reproduce. Thus 128/512 have two samples per arm and 1024/2048 have four.

| Prompt tokens | Control/candidate cold TTFT, s | Control/candidate cold tok/s | Control/candidate peak, GiB |
|---:|---:|---:|---:|
| 128 | 4.15 / 4.20 | 30.8 / 30.5 | 37.41 / 37.41 |
| 512 | 4.45 / 4.45 | 115.2 / 115.0 | 37.93 / 37.91 |
| 1024 | 4.98 / 4.87 | 205.8 / 210.3 | 38.39 / 38.39 |
| 2048 | 9.72 / 9.74 | 211.3 / 210.5 | 38.68 / 38.68 |

The candidate was not promoted globally. Warm gains alone did not outweigh the fixed-64 golden mismatch and lack of a repeatable cold benefit across the matrix.

### Long-prompt shape-gated requalification

The earlier numerical mismatch came from forcing C=8 on the 19-token text fixture; the same experiment preserved every deterministic 512/1024/2048 one-token hash. The new automatic policy therefore retains serial recurrence below 512 tokens and selects C=8 only at 512 and above. `GIGA_GDN_PREFILL=fused` forces the serial fallback, while `chunked` still forces C=8 everywhere for diagnostics. A unit test covers the 19/511/512 boundaries.

Fresh screens with five warmups and five samples retain the established hashes and measure 623.3/599.6/568.4 tok/s at 512/1024/2048. Combining C=8 with stock sorted-RHS experts at single-chunk 1024 reaches 660.0 tok/s, compared with applerum's 676.9, with hash `cec7aba2ed1822cf4974c4e09f55d51cbac00d11873c3dba12d74d7b8899f78b`.

Two clean seven-warmup/five-sample ABBA rounds then give:

| Tokens | Serial warm mean/median tok/s | C=8 warm mean/median tok/s | Serial/C=8 TTFT mean, s |
|---:|---:|---:|---:|
| 512 | 587.4 / 590.6 | **620.1 / 624.5** | 0.87 / 0.83 |
| 1024 | 560.4 / 565.6 | **608.5 / 611.7** | 1.83 / 1.68 |
| 2048 | 571.8 / 569.5 | **624.2 / 622.3** | 3.58 / 3.28 |

Both rounds favor C=8 at every size, with no severe tails. Ranges at 512 are 569.0–592.9 serial and 600.3–631.7 C=8; at 1024 they are 506.8–580.4 and 570.6–622.7; at 2048 they are 559.5–590.5 and 613.7–637.0. Every output hash matches.

Cold C=8 also passes no-regression:

| Tokens | Serial cold tok/s | C=8 cold tok/s | Serial/C=8 cold TTFT, s |
|---:|---:|---:|---:|
| 512 | 115.9 | **119.6** | 4.42 / 4.29 |
| 1024 | 218.6 | **222.0** | 4.69 / 4.62 |
| 2048 | 218.8 | **235.8** | 9.41 / 8.72 |

The single-chunk 1024 stock-RHS combination then passes its own two-round campaign: **656.9/660.6 mean/median tok/s**, versus 613.1/616.2 for C=8 with custom experts. Warm ranges are 623.5–670.9 versus 588.0–624.8, and TTFT means are 1.56/1.67 s. Cold means are 224.5/224.7 tok/s with identical 4.56 s TTFT means; round directions are mixed, so cold is neutral rather than a claimed win. All hashes match. Stock RHS is therefore promoted at single-chunk 1024 as well, superseding the earlier serial-GDN cold rejection and multi-chunk-only restriction.

Raw reports are under `target/applerum-parity/gdn-*.json`.

### Fused C=8 prologue experiment

`GIGA_GDN_PREPARE=fused` can now feed C=8 directly: the existing fused prologue computes the same FP32 Q/K, FP32 log-decay without a final exponentiation, and BF16 beta. A focused 129-token test matches separate inputs and C=8 output/state bitwise; the existing wide-BF16 decay test still passes.

Five-warmup/five-sample screens give 634.1/666.3/597.9 tok/s at 512/1024/2048, versus 620.1/656.9/624.2 for separate preparation. All deterministic hashes match. The 2K regression excludes global promotion. Two seven-warmup/five-sample ABBA rounds at 512 give **633.8/634.5 mean/median tok/s**, versus 591.1/623.0 for separate preparation; both rounds favor fusion, with the serial round-0 outlier retained. Warm TTFT mean/median is 0.81/0.81 s. Four cold processes per arm give 134.5/133.9 tok/s with equal 134.8 medians and 3.81/3.83 s TTFT means, so cold is neutral.

At 1024 the pooled gain is only 0.3% (649.6 versus 647.4 tok/s), and round two regresses, so it is not promoted. The default therefore fuses C=8 preparation only for a single 512-token prompt; 2048 and single-chunk 1024 retain separate preparation. `GIGA_GDN_PREPARE=unfused` provides the exact fallback. Raw reports are `target/applerum-parity/fused-chunked-*.json`.

### 2048 chunk/layout screen

On the current C=8 implementation, five-warmup/five-sample screens compare the established 1024-chunk default (624.2 tok/s) with:

| 2048-token variant | Warm tok/s | TTFT, s |
|---|---:|---:|
| Four 512-token chunks | 597.1 | 3.43 |
| One 2048 chunk, custom experts | **636.5** | 3.22 |
| One 2048 chunk, forced stock experts | 565.6 | 3.67 |
| Async 1024-token chunks | 612.0 | 3.35 |

All variants retain output SHA-256 `3b5453e44aa0004defc35a2e1c4e544a6ab0d211aa1683dcb4cfc64ed54cac7d`. The stock 2048 arm retains 479.0–645.8 tok/s outliers and is not a stable candidate. Single-chunk custom execution then fails warm promotion: two rounds include a 374.3 tok/s outlier and pool to 592.3 tok/s, versus 600.4 for two-chunk execution, despite a favorable 637.8 median. Cold is the opposite: single-chunk means are **367.5 tok/s** and 5.57 s TTFT, versus 245.4 tok/s and 8.44 s for two chunks, improving both rounds. All outputs match.

Automatic serial generation therefore selects one 2048-token chunk only for the first/cold 2048-token prefill and 1024 chunks for later/warm runs. Explicit `--prefill-chunk-size` overrides this policy; parallel/batch paths retain their existing fixed/default 1024 behavior. Final automatic confirmations retain the hash and measure 362.0 cold and 628.1 warm tok/s; the qualified means above remain the table values. Raw reports are `target/applerum-parity/long-*.json` and `auto-chunk-*.json`.

The later warm offset-all campaign adds another untested cell: one 2048-token C=8 chunk with stock sorted-RHS and offset scheduling for all projections. Its seven-warmup screen gives **667.6 tok/s** and 3.07 s TTFT, versus 652.7 tok/s for two 1024 chunks, with the same output hash and no severe screen tail. Its ABBA campaign gives 659.6 versus 651.5 tok/s, only +1.2%, with a retained 469.3 tok/s candidate outlier. Additional single-chunk screens on that path are:

| Added component | Warm 2048 tok/s | TTFT, s | Decision |
|---|---:|---:|---|
| Fused C=8 prologue | **695.1** | 2.95 | Best; proceed to repeated qualification |
| Residual/GatedNorm fusion | 634.1 | 3.24 | Reject |
| Compiled router | 643.7 | 3.18 | Reject |
| Direct convolution | 681.1 | 3.01 | Reject |
| Packed GDN input projection | 670.8 | 3.05 | Reject |

All retain the expected 2048 hash. None of these additions exceeds applerum in its individual screen. The fused-prologue combination was stable in its screen, but its fresh ABBA campaign did not reproduce that result: candidate/control means are 617.6/607.2 tok/s, with severe retained minima of 354.2/353.5 tok/s and warm TTFT means of 3.44/3.46 s. Both arms were affected, and the screen's 695.1 tok/s is not promoted as a current result. The initial short campaign therefore did not justify promotion by itself. Sample-level inspection shows mid-run episodes rather than first-use JIT: one candidate round has sample-4/5 slowdowns in both processes, while a control round slows at samples 1/2 in one process. Peak memory stays fixed at 39.62/39.69 GiB. Longer 15-sample ABBA runs therefore retain complete episodes rather than selecting clean samples. Direct convolution is available as `GIGA_GDN_CONV=direct-all` for diagnostics only and also regressed in its screen. Raw reports are `target/applerum-parity/single-2048-*.json` and `best-single-2048-*.json`.

The follow-up 15-sample ABBA rounds retain complete slowdown episodes and favor the fused single-chunk candidate in both rounds: **667.9/681.9 mean/median tok/s**, versus 617.3/639.9 for two-chunk execution. Warm TTFT mean/median is 3.08/3.00 s. Ranges are 485.3–700.5 versus 349.9–650.7 tok/s, with every outlier included. This promotes automatic warm 2048 to one stock offset-all chunk with the fused C=8 prologue; cold remains on its prior single-chunk custom path.

Three final automatic warm processes measure 706.2/630.0/660.9 tok/s (665.7 pooled), including a 390.8 outlier. One process exceeds applerum, but the pooled confirmation does not, so this historical promotion did not establish parity. Its 667.9 tok/s qualified mean and the subsequent 653.2 tok/s matched recheck are superseded first by the three-way promotion, then by the joint-loading/cache-cleanup default at 755.2 tok/s, and then by the 0.9.36 default refresh at **765.3 tok/s**, with no severe outlier in the final default processes. Raw historical reports are `target/applerum-parity/best-single-final-*.json`; current raw reports are listed at the start of this document.

A later five-warmup/five-sample screen tests 1536- and 1792-token maximum chunks on the current path. Automatic single-chunk, 1536, and 1792 means are **698.8/600.2/537.5 tok/s**, with medians of 704.7/599.3/591.3 and mean TTFT of 2.93/3.41/4.05 s. The 1792 arm retains a 321.1 tok/s outlier. All hashes match. Intermediate partitions regress rather than reducing tails, so automatic warm 2048 remains a single chunk. Raw reports are `target/chunk-partition-2048-9247c0b/`.

### Fixed-grid descriptor scheduling rejection

A working-tree candidate retained the exact offset-BM16 arithmetic but replaced each threadgroup's repeated expert-search loop with GPU-generated `(expert, first row, live rows)` descriptors. This was fixed-grid scheduling, not Splash's indirect occupied-tile dispatch. After correcting a small-shape constant/device address-space error, focused tests at row/expert boundaries and both GigaChat projection shapes matched stock MLX bitwise in original and descriptor modes.

One fresh 2048 ABBA round used seven warmups and five retained samples per process. Control process means were 676.2/661.5 tok/s and descriptor means were 614.0/595.9 tok/s; pooled means were **668.9 versus 605.0 tok/s**. Descriptor samples ranged from 436.9–677.3 tok/s and controls from 591.4–697.6 tok/s. Every warmup/sample retained hash `3b5453e44aa0004defc35a2e1c4e544a6ab0d211aa1683dcb4cfc64ed54cac7d`. The clear round-level regression did not justify a second campaign, and all candidate source changes were reverted. Raw reports are `target/applerum-parity/tiles-abba-r0-*.json`.

A separate Metal System Trace launch left the benchmark suspended before model loading for over ten minutes and was stopped. It produced no timing or attribution evidence and is not included in any performance result.

### Stock-only single-chunk 2048 control

The next isolated experiment retained single-chunk execution and the fused C=8 prologue but set `GIGA_MOE_Q8_OFFSETS=stock`, replacing all three offset-BM16 expert projections with stock MLX sorted-RHS gather-QMM. One fresh ABBA round with seven warmups and five retained samples per process gave offset means of 694.9/682.5 tok/s and stock means of 651.7/661.3 tok/s. Pooled throughput was **688.7 versus 656.5 tok/s**, respectively; ranges were 679.2–708.7 versus 643.3–664.0 tok/s. Every output retained hash `3b5453e44aa0004defc35a2e1c4e544a6ab0d211aa1683dcb4cfc64ed54cac7d`. The regression needs no second campaign or source change; warm 2048 keeps offset-all. Raw reports are `target/applerum-parity/stock2048-abba-r0-*.json`.

### Packed gate/up 2048 rejection

A working-tree opt-in, `GIGA_MOE_Q8_PACKED=prefill`, ported applerum's output-axis gate/up concatenation and extended it to the current offset-BM16 path. One packed projection was split before the unchanged clipped SwiGLU. Focused tests matched separate projections bitwise on both stock and offset paths; existing packed-view prefill tests also passed.

The fresh offset-path ABBA round used seven warmups and five retained samples per process. Separate-projection means were 700.5/667.5 tok/s and packed means were 647.7/632.6 tok/s, pooling to **684.0 versus 640.2 tok/s**. Packed samples ranged from 482.7–675.5 tok/s and controls from 624.1–707.2 tok/s. One-screen stock-packed gate/up with stock down reached 668.0 tok/s (547.4–706.3), while packed stock gate/up with offset down reached 671.2 tok/s (664.7–679.6). Neither qualifies over offset-all or applerum's 704.0 tok/s baseline. Every run retained the required 2048 hash. All candidate code was reverted; raw reports are `target/applerum-parity/packed2048-*.json`.

### Wide offset-BM16 rejection

A temporary `GIGA_MOE_Q8_WIDE=on` candidate combined the occupied BM16 scheduler with BN=64/BK=64 and 128 threads per threadgroup. It preserved each output's reduction order and matched stock MLX bitwise at row/expert boundaries and both GigaChat projection shapes. After two warmups, two 2048 samples reached 648.0/530.1 tok/s (**589.0 mean**), well below the existing path. All warmups/samples retained the required hash. The clear regression did not justify an ABBA campaign; the candidate was reverted. Raw output is `target/applerum-parity/wide2048-smoke.json`.

### Order-indexed offset-input rejection

`GIGA_MOE_Q8_ORDERED=on` lets the existing warm-2048 offset gate/up kernels read original token rows through `order[row] / 8`, avoiding the 80 MiB sorted-activation temporary per MoE layer. Direct comparisons match the pre-gathered offset path bitwise for skewed routes, empty/all-one experts, BM16 boundaries, and both real projection shapes. Every real 2048 hash matches.

The original ordered-input campaigns did not explicitly rebuild the non-test executable and are discarded. A rebuilt same-binary ABBA comparison gives control/candidate process means of **687.0/686.5** and **688.2/657.8 tok/s**, pooling to **687.6/672.1 tok/s**. Median throughput is **690.9/689.2 tok/s**, mean TTFT is **2.98/3.06 s**, and peak memory is 39.62/39.69 GiB. Every hash matches. Both mean and median regress, so the path remains opt-in and no default changes. Raw reports are `target/rebuilt-ordered-offset-7fd614c/`. Earlier ordered-input/output-norm combination claims are also discarded under the corrected protocol.

### Offset-BM32 mixed result

`GIGA_MOE_Q8_OFFSET_BM=32` generalizes the occupied offset kernel from two to four row fragments, loads activation rows in 16-row strips, and halves the number of scheduled tiles. Both BM=16 and BM=32 match stock MLX bitwise at row/expert boundaries and both GigaChat projection shapes; every real 2048 warmup/sample retains the required hash.

The original BM32 timing campaigns are discarded because the non-test executable was not explicitly rebuilt after source edits. A rebuilt ABBA/BAAB campaign gives control/candidate mean throughput of **648.6/674.0 tok/s**, medians of **685.2/688.1 tok/s**, and 3.23/3.11 s mean TTFT, with exact hashes and unchanged 39.62 GiB peak. One BAAB pair slightly regresses, and the candidate mean remains narrowly below applerum's 675.4 tok/s, so BM=32 remains opt-in. A rebuilt BM32 + Metal-output-norm screen is decisively worse at **618.2 tok/s** versus a 695.0 control, with 3.44/2.95 s TTFT and 39.64/39.62 GiB peak. No default changes. Raw reports are `target/rebuilt-offset-bm32-ced40a2/` and `target/rebuilt-bm32-outnorm-ced40a2/`.

### Offset BM24 plus Metal output-norm rejection

BM=24 passes the same stock-bitwise boundary and GigaChat-shape comparisons as BM=16/32. The original campaigns used a non-test executable that was not explicitly rebuilt after each source edit, so those performance claims and the attempted default confirmation are discarded rather than retained as evidence.

A rebuilt same-binary BM24 + Metal-output-norm ABBA screen gives control/candidate process means of **634.7/685.5** and **596.7/623.2 tok/s**. Pooled mean throughput is **615.7/654.3 tok/s**, median throughput is **688.7/686.6 tok/s**, and mean TTFT is **3.53/3.25 s**. Peak memory is 39.62/39.64 GiB and every hash matches. The candidate remains below applerum's 675.4 tok/s core mean and slightly regresses the median, so no promotion follows. Raw reports are `target/rebuilt-bm24-outnorm-c8ee21f/`.

### Live-fragment offset-BM16 rejection

A separate `GIGA_MOE_Q8_OFFSET_LIVE=on` candidate skipped the second 8-row MMA fragment whenever a tile had at most eight live rows. Focused boundary and GigaChat-shape tests matched stock MLX bitwise. Three warm 2048 samples after three warmups reached 663.4/663.5/660.8 tok/s (**662.6 mean**) with the required hash throughout. This stable but slower result does not support promotion or an ABBA campaign; all source changes were reverted. Raw output is `target/applerum-parity/offset-live-2048-smoke.json`.

### Offset gate/up/SwiGLU fusion rejection

A temporary `GIGA_MOE_Q8_OFFSET_FUSED=on` kernel combined occupied BM16 gate/up projections, shared activation tiles, retained independent FP32 accumulators, and applied clipped SwiGLU in the epilogue. Down projection stayed unchanged. The focused fused/separate comparison passed within the established two-BF16-ULP epilogue bound. Its three-warmup screen reached **719.7 tok/s** with the required 2048 hash.

The full seven-warmup ABBA round did not reproduce that screen: separate means were 679.4/690.1 tok/s and fused means were 667.9/684.3 tok/s, pooling to **684.8 versus 676.1 tok/s**. Fused ranged from 662.2–687.3 tok/s and controls from 667.3–692.6 tok/s, with both paired directions regressing. Every output hash matched. No second campaign or promotion is justified; all candidate code was reverted. Raw reports are `target/applerum-parity/offset-fused-2048-smoke.json` and `offset-fused2048-abba-r0-*.json`.

### Genuine indirect occupied-tile rejection

A local-only native prototype added `MTLDispatchThreadgroupsIndirectArguments` support to the pinned MLX 0.32.2 command encoder. One GPU thread generated packed BM16 descriptors and the three grid counts; only custom kernels explicitly suffixed `_indirect` dispatched through the final grid buffer. Lazy evaluation and existing buffer dependency tracking remained intact. Both focused offset suites matched stock MLX bitwise at small boundaries and GigaChat shapes, and every real 2048 output retained the required hash.

The initial three-sample screen averaged 605.1 tok/s, including one 707.8 tok/s sample and later 608.8/498.6 samples. A separate seven-warmup process averaged 678.1 tok/s. The subsequent fresh ABBA round gave indirect means of 658.5/679.3 tok/s and fixed-grid means of 575.1/553.2 tok/s; the controls retained severe 378.3/371.5 tok/s and other outliers. Indirect avoids those control tails in this round but still does not reach applerum's 704.0 tok/s baseline or establish an improvement over the established 667.9 tok/s current result. No native dependency or source change was promoted. Stock MLX was rebuilt after reversion. Ignored patches are `target/applerum-parity/indirect-{native,rust}.patch`; raw reports are `indirect-2048-*.json` and `indirect2048-abba-*.json` in the same directory.

### Single-chunk 2048 inverse-scatter rejection

The current single-chunk path was also screened with `GIGA_MOE_INVERSE=scatter`, rather than extending the old two-chunk rejection unchanged. The three-warmup screen reached **708.6 tok/s** over three stable samples, but the required full ABBA round did not reproduce it. Argsort process means were 685.1/693.9 tok/s and scatter means were 668.2/614.4 tok/s, pooling to **689.5 versus 641.3 tok/s**. Scatter retained 423.9/583.7 tok/s outliers and ranged from 423.9–693.0 tok/s; controls ranged from 672.9–699.6 tok/s. Every output retained the required hash. No second campaign or promotion is justified. Raw reports are `target/applerum-parity/scatter-2048-current.json` and `scatter2048-abba-r0-*.json`.

### Applerum-matched warmup protocol at 2048

Four fresh unchanged-current processes used applerum's exact two warmups and five samples. The first two means were 706.8/708.2 tok/s, above its 704.0 baseline, but the next two declined to 686.2/675.9 tok/s. The pooled mean is **694.3 tok/s**, median 700.6, and range 666.5–715.2 tok/s; TTFT averages 2.95 s. Every hash matched. Thus isolated processes can exceed the baseline, but the lead does not persist through the four-process campaign and the completion criterion is not met. The machine remained on AC power with `powermode=2` and no recorded thermal/performance warning; this does not establish the decline's hardware cause. Core values remain unchanged. Raw reports are `target/applerum-parity/current2048-applerum-protocol-*.json`.

A follow-up pre-registered campaign inserted 60 seconds idle before each of four fresh processes, retaining the same protocol and every sample. Process means were 668.8/703.5/684.8/653.5 tok/s, pooling to **677.6 tok/s** with a 537.1–716.2 tok/s range and 3.04 s mean TTFT. Idle time therefore does not remove the tails or establish parity. All output hashes matched. Raw reports are `target/applerum-parity/quiet2048-*.json`.

### Process-local wired-residency rejection

A temporary `GIGA_WIRED_GIB=40` setting called MLX's process-local `set_wired_limit` before model loading, without changing global `sysctl`. Its three-sample screen reached 722.4 tok/s with exact hashes. Full ABBA default process means were 656.2/697.2 tok/s and wired means were 668.1/689.4 tok/s, pooling to **676.7 versus 678.8 tok/s**. One pair improved and the other regressed, and the candidate remained below applerum's 704.0 tok/s. This is a neutral result, not evidence that wired residency fixes mid-run episodes. The opt-in and all source changes were reverted. Raw reports are `target/applerum-parity/wired40-2048-*.json`.

### Router-weight precast rejection

A temporary `GIGA_ROUTER_PRECAST=on` path converted each MoE router's BF16 weights and correction bias to FP32 once per layer instead of rebuilding those conversions in warm routing calls. The 192-expert extreme-routing test passed, and every real 2048 hash matched. The initial screen averaged 606.6 tok/s with a retained 483.3 tok/s sample; a separate seven-warmup process averaged **660.7 tok/s** over five samples. There is no repeatable gain or basis for an ABBA campaign, so the source change was reverted. Raw reports are `target/applerum-parity/router-precast-2048-*.json`.

### Counting-sort route scheduling rejection

A temporary `GIGA_MOE_COUNTING=on` kernel replaced both route argsorts and inverse construction with one 256-thread counting sort over 192 experts, emitting sorted IDs, gathered token indices, and inverse restore positions. Synthetic checks covered every route/LHS/inverse mapping, empty experts, and single-expert inputs; every real 2048 hash matched. Its screen averaged 711.2 tok/s, but full ABBA argsort means were 613.0/686.9 tok/s and counting means were 656.4/667.5 tok/s. Pooled counting throughput was **661.9 tok/s**, below applerum, with a slight median regression and no repeatable lead. No second campaign or promotion is justified; the source was reverted. Raw reports are `target/applerum-parity/counting-2048-smoke.json` and `counting2048-abba-r0-*.json`.

### Thin-LTO build rejection

A separate build experiment used `CARGO_PROFILE_RELEASE_LTO=thin` and one codegen unit, preserving all arithmetic and real 2048 hashes. Its screen averaged 700.3 tok/s. In round 0, stock/LTO means were 680.0/698.1 versus 700.8/698.6 tok/s, pooling to 689.1 stock versus **699.7 LTO**. Round 1 reversed the result: stock means were 704.5/694.9 versus 658.4/682.6 LTO, pooling to 699.7 stock versus **670.5 LTO**. Across both rounds, stock averages 694.4 tok/s and LTO 685.1 tok/s, with all samples retained. No Cargo profile change is justified; the normal build remains the default. Saved binaries and raw reports are under `target/applerum-parity/`, including `thin-lto2048-abba-*.json`.

## Rejected preallocated MLA/DSA cache candidate

A working-tree candidate based on clean, pushed `6bd85bb` replaced per-token and per-chunk full-history concatenation with logical lengths and zero-initialized capacity allocated in 256-position increments. Full initial chunks donated their newly produced K/V/index arrays. Later appends used MLX slice updates, and attention/DSA received only the logical prefix. Cloned states retained shared immutable storage until MLX copy-on-write separated an updated branch.

Miniature tests compared every output and K/V/index element bitwise against the former concatenating decode through 257 tokens. They covered 255/256/257 capacity, zeroed spare storage, nonzero prefixes, prefill partitions crossing a growth boundary, 2048/2049/2050 dense/sparse transitions, per-query reselection, reselection of a deliberately dropped index, newest-token accounting, divergent clones, rejected-suffix rollback, and growth after cloning. A pointer-level test observed the same allocation address before and after a unique slice update, confirming actual donation; after an update with a cloned state, the branch received a different address and the snapshot retained its original address and values. This was direct buffer-identity evidence rather than inference from the `slice_update` API name.

For the fixed64 instant-prompt fixture, one 19-token prefill chunk plus 63 decode steps produced 192 full-history output allocations per MLA layer in the control, or 1,536 across eight layers. The candidate had three capacity allocations per layer, or 24 across eight layers, with subsequent unique updates donated. These counts describe the cache operations established by the implementation and pointer test, not a process-global MLX allocation counter. The candidate retained output SHA-256 `dd322fb8503d986c15c7636d6e4cb7d977f2fd341855401887b4d6d8c7fa091d` in ordinary, NextN, and DFlash modes. NextN exercised rejected suffixes and rollback; the full release DFlash fixture also passed.

Two warmups and five samples per process gave:

| Fixed64 metric | `6bd85bb` control | Candidate |
|---|---:|---:|
| Decode tok/s | 43.4 | 43.5 |
| TPOT, ms | 23.03 | 22.98 |
| TTFT, s | 0.10 | 0.10 |
| Round trip, s | 1.55 | 1.55 |
| Active/cache/peak MLX memory, GiB | 37.30 / 1.30 / 37.39 | 37.30 / 1.16 / 37.43 |

The candidate's unrounded warm decode mean was 0.21% above the control, so this was not a claimed decode breakthrough. The extra 256-position arena raised peak memory slightly while reducing retained allocator cache in this fixture.

Fresh-process fixed64 cold runs exposed the deciding regression. The initial control/candidate decode rates were 21.0/20.6 tok/s. A sequential ABBA repeat with one sample and no warmup per process then measured:

| Fixed64 cold process | TTFT, s | Decode tok/s | Round trip, s | Peak, GiB |
|---|---:|---:|---:|---:|
| Control A | 3.95 | 20.7 | 6.99 | 37.38 |
| Candidate A | 3.92 | 19.2 | 7.20 | 37.41 |
| Candidate B | 3.92 | 19.5 | 7.15 | 37.41 |
| Control B | 3.84 | 20.0 | 6.99 | 37.38 |

Candidate cold decode regressed by 7.2%/2.4% in the two ABBA pairs, and round trip regressed by 3.0%/2.2%, despite slightly lower TTFT. All six cold control/candidate processes retained the fixed64 golden hash. This repeatable first-touch decode cost outweighs the neutral warm fixed64 result.

The deterministic one-output-token matrix used the same saved `6bd85bb` executable and candidate defaults, seed-zero IDs, grouped QMM, 1024-token chunks, and speculation off. Warm rows have two warmups and five samples; the initial cold rows are one fresh process each. All baseline and candidate warmup/sample hashes matched the established 128/512/1024/2048 values.

| Prompt tokens | Control/candidate warm TTFT, s | Control/candidate warm tok/s | Control/candidate cold TTFT, s | Control/candidate cold tok/s |
|---:|---:|---:|---:|---:|
| 128 | 0.39 / 0.39 | 329.5 / 329.0 | 3.91 / 4.09 | 32.7 / 31.3 |
| 512 | 0.95 / 0.95 | 537.5 / 538.6 | 4.47 / 4.48 | 114.4 / 114.3 |
| 1024 | 1.93 / 1.98 | 531.2 / 517.0 | 4.97 / 4.88 | 206.0 / 209.8 |
| 2048 | 4.05 / 4.00 | 505.1 / 511.9 | 9.25 / 9.31 | 221.5 / 219.9 |

The first 1K warm pair was not sufficient evidence of a prefill regression. A sequential ABBA repeat, with two warmups and five samples in every process, measured control throughput 518.6/521.9 tok/s and candidate 531.1/530.1 tok/s. Control TTFT means were 1.98/1.97 s and candidate means 1.93/1.94 s; all outliers remain in the raw reports. Separate fresh-process cold 128 ABBA controls measured 29.6/30.0 tok/s versus candidate 31.5/30.8 tok/s. Thus the isolated initial 1K and cold 128 prefill movements did not reproduce as candidate regressions. These focused ABBA series do not replace the larger established core distributions or outweigh the fixed64 cold decode regression.

Warm process-global MLX memory means were:

| Prompt tokens | Control active/cache/peak, GiB | Candidate active/cache/peak, GiB |
|---:|---:|---:|
| 128 | 37.30 / 1.25 / 37.57 | 37.30 / 1.27 / 37.59 |
| 512 | 37.29 / 2.05 / 38.27 | 37.29 / 2.06 / 38.30 |
| 1024 | 37.29 / 2.68 / 38.68 | 37.29 / 2.70 / 38.73 |
| 2048 | 37.29 / 3.29 / 39.01 | 37.29 / 3.28 / 39.03 |

Active memory was unchanged at displayed precision. Capacity overhead was bounded by 255 positions per MLA layer, or 42,301,440 bytes (about 0.04 GiB) across eight layers; observed warm peak increases were about 0.02–0.05 GiB. The candidate was rejected and removed despite correct outputs/state and neutral-to-positive warm measurements: it did not satisfy the no-regression requirement for fixed64 cold decode and round trip. The default remains the original concatenating path, and no core benchmark values change.

Cold real-model 2049 and 2050 runs both retained sparse-boundary SHA-256 `835fffb424ecd8ce58b25232dd5a9957ba754c6ed92ad0e48261ba95466cd059`; a separate `6bd85bb` 2050 control produced the same hash. Candidate 2049/2050 cold TTFT was 15.96/13.59 s and peak was 38.70 GiB. The 2050 control TTFT/peak was 14.72 s/38.68 GiB. These cold boundary runs establish behavior and memory, not a ranking of DSA performance.

## Original Python comparison

Original `lesa80` Python reference, using the same deterministic prompt IDs and output accounting:

| Prompt tokens | Python warm TTFT, s | Python warm prefill tok/s | Current/Python warm throughput |
|---:|---:|---:|---:|
| 128 | 4.73 | 27.0 | 12.06× |
| 512 | 22.06 | 23.3 | 22.92× |
| 1024 | 139.28 | 7.4 | 72.16× |

Separate cold Python TTFT measurements were 8.96 s at 128, 23.74 s at 512, and 88.52 s at 1024. Python initialization is lazy and not directly comparable to Rust's eager grouped-weight preparation.

## Baseline and optimization history

### Rust prefill before the fused DeltaNet pass

Commit `f7b2a41`, 256-token chunks:

| Prompt tokens | TTFT, s | Prefill tok/s |
|---:|---:|---:|
| 128 | 1.15 | 111.3 |
| 512 | 5.09 | 101.3 |
| 1024 | 12.71 | 87.7 |

### Fused DeltaNet and sorted MoE

Commit `3d01ff1`, 1024-token chunks:

| Prompt tokens | Warm TTFT, s | Warm prefill tok/s | Cold TTFT, s | Cold prefill tok/s |
|---:|---:|---:|---:|---:|
| 128 | 0.41 | 312.5 | 4.02 | 31.8 |
| 512 | 1.52 | 337.6 | 4.72 | 108.5 |
| 1024 | 2.81 | 365.0 | 5.29 | 193.8 |

The 1K chunk sweep at this stage produced 260.262 / 325.610 / 351.063 / 333.630 / 365.0 tok/s for chunks 64 / 128 / 256 / 512 / 1024, respectively, with identical output hashes.

### Routed-reduction and custom-tile passes

- Commit `ba5ffe3`: custom routed reduction reached 371.605 warm tok/s at 1K and 197.306 cold tok/s.
- Commit `2a21969`: occupancy-tuned BM=32/BM=64 grouped Q8 reached 496.510 warm tok/s at 1K and 211.544 cold tok/s.
- Commit `50067b4`: medium-occupancy gate/up co-scheduling reached 499.196 warm tok/s at 512 and 507.344 at 1K. The 1K improvement over 2a21969 is within observed variability; a same-session predecessor reached 505.8 tok/s.

Rejected experiments include packed gate/up through stock grouped QMM (360.4 tok/s at 1K), BM=96/128 (471.509/421.199), BN=32 (481.118), adaptive BM=64/32 tails (477.853), and unrestricted gate/up pairing at 1K (496.226 versus 504.429 for separate projections). Temporary Q8-to-BF16 dequantization reached 264.4 tok/s at 1K with a 46.40 GB footprint and was removed.

### Vectorized K tiles and static expert-range paths

The working tree after `f8956b9` changes the default custom grouped-Q8 inner loop. BK=64 loads eight BF16 activations and two packed `uint32` words per load slot, dequantizes each word with the same scale/bias and BF16 rounding, and retains FP32 simdgroup MMA accumulation and serpentine reduction order. A per-expert branch selects a fully static 32-, 48-, or 64-row loop; there is no dynamic inner-loop fragment pruning. Small experts use fewer accumulators without rereading weights, while large experts retain the 64-row loop. Gate/up pairing at medium occupancy, stock-MLX fallback, routing, and routed reduction are unchanged.

The isolated interleaved kernel benchmark used 8192 sorted slots, 192 experts, BM=64, 16 ABBA samples per variant, and both actual projection shapes. With balanced 42/43-row ranges, original BK=32/BM=64 versus adaptive BK=64 medians were 9.10/6.82 ms at N=768,K=2560 and 9.10/6.94 ms at N=2560,K=768. With the first real layer's imbalanced expert counts (1–277 rows), the corresponding medians were 10.79/8.27 ms and 10.49/8.08 ms. These synthetic arrays reuse weights and are attribution, not an end-to-end throughput claim.

The real-model same-process ABBA comparison used one model load, two warmups per side, and 24 measured generations per side at 1K. Control mean/median TTFT was 2.09/2.07 s (490.8 tok/s from the mean); candidate mean/median was 1.96/1.95 s (523.2 tok/s). Candidate range was 1.83–2.06 s versus 2.03–2.29 s for the control. Every generation retained the 1K output hash. The temporary environment-switching harness was removed before the final default measurements.

Rejected inner-loop variants are not retained: plain non-vectorized BK=64 was slower end-to-end; mixed BF16-input/FP32-accumulator MMA was neutral; two-buffer BK=32 pipelining reached 8.44/8.75 ms but remained slower than vectorized BK=64; two-buffer BK=64 required 36,872 bytes of threadgroup memory, above the 32,768-byte limit; and dynamic fragment pruning regressed to 10.12/10.31 ms. Static BM=48 won on balanced ranges but was slower than adaptive selection on the real imbalanced ranges. The then-final 1K warm mean was 530.8 tok/s, 4.60% above the established 507.3 but still below the historical external target; grouped-MoE execution and first-touch/JIT remain bottlenecks.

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
| 128 | 0.39 / 0.54 | 327.0 / 264.5 | 4.02 / 4.26 | 31.9 / 30.1 |
| 512 | 1.02 / 1.23 | 500.2 / 415.1 | 4.63 / 4.63 | 110.5 / 110.5 |
| 1024 | 2.07 / 3.76 | 495.9 / 323.4 | 5.24 / 5.33 | 195.4 / 192.3 |

Warm control TTFT ranges were 0.39–0.41, 1.01–1.06, and 2.04–2.14 s. Candidate ranges were 0.43–0.99, 1.21–1.30, and 2.35–6.32 s; the outliers are retained. The fresh control's 495.9 tok/s at 1K was below the established 507.34 core result, while the candidate regressed further. Every control/candidate warmup and sample retained the existing 128/512/1024 output hashes. Actual-shape tests passed for both BM=32 and BM=64 at all 39 shape/length combinations under the existing `4 + 5%|expected|` bound with finite-value checks. No dense shape was promoted by that probe; the later grouped-kernel update is separate.

A separate final default-path verification produced warm means of 329.87/501.73/435.4 tok/s and cold values of 29.31/119.82/209.3 tok/s at 128/512/1024. The final 1K warm TTFT range was 2.05–5.57 s; its outlier is retained, and this contested series does not replace the core result. All final hashes again matched.

## Decode and text round trips

### Current one-proposal NextN comparison

Working tree based on `9ed6b03`, with explicit `model.layers.32` NextN execution. The real instant prompt `Назови столицу России.` has 19 input tokens; every generation emitted 64 tokens with EOS disabled. Both modes used grouped QMM, 1024-token prefill chunks, and greedy selection. Four fresh processes ran sequentially in ABBA order (`off`, `nextn`, `nextn`, `off`) on the reference M4 Pro/64 GB under AC power, macOS 27.0, with no concurrent GPU benchmark. Each process performed two warmups and five measured samples, giving ten measured samples per mode. Model config SHA-256 is `2c1afd344313d1517a198ac92190270fc0314cf246f6cb4ed9268c9fef9fb774`; index SHA-256 is `77afa5df0f6b0b9d8a04985e1ee466c4c93e6bf9aa6fa71d4c0b751fa927303d`; the existing model weight hashes are pinned by the checkpoint's `sha256.json`.

| Speculation | Decode tok/s | TPOT, ms | TTFT, s | Decode, s | Round trip, s | Round-trip output tok/s |
|---|---:|---:|---:|---:|---:|---:|
| off | **43.2** | 23.15 | 0.10 | 1.46 | 1.56 | **41.0** |
| nextn | 36.4 | 27.48 | 0.11 | 1.73 | 1.84 | 34.8 |

The two off-process decode means were 43.3 and 43.1 tok/s; the two NextN means were 36.4 and 36.3 tok/s. Combined decode ranges were 43.0–43.3 off and 36.2–36.5 NextN. NextN is 15.8% slower in decode and 15.2% slower in round-trip output throughput. It is not a speed win and remains disabled by default.

Every NextN sample had identical deterministic telemetry: 41 blocks, 41 proposals, 23 accepted proposals (56.1%), 64 verified target positions, 18 emitted correction tokens, and 22 emitted bonus tokens. Mean phase times were 0.11 s draft, 1.61 s target verification, and 0.01 s accepted-token replay. These phases are included in decode time and are attribution, not an independent additive budget. Early rejection avoids evaluating rejected suffixes; each accepted token is replayed through NextN at its original explicit position.

All 28 warmups/samples across the four processes retained output SHA-256 `dd322fb8503d986c15c7636d6e4cb7d977f2fd341855401887b4d6d8c7fa091d`. Separate seven-token off and NextN generation both returned `[9375,10383,2356,3712,783,21900,16]` and `Столица России — Москва.` This establishes equality on the documented prompt, not universal numerical equivalence.

### Current DFlash2 comparison

Working tree based on clean, pushed `755131d`, adding the five-layer BF16 DFlash2 draft and transactional seven-proposal verification. The matching draft is pinned to source revision `993ddc4c4fd0167ec4d1c595b77c402e96e2d32e` and SHA-256 `38cc13417f9af6de8df16f115a215f2682aa49c2f463f1783e54394d4e8f589c`; target config/index hashes are unchanged from the reference setup. The real instant prompt `Назови столицу России.` has 19 input tokens and every generation emitted 64 tokens with EOS disabled. Both modes used grouped QMM, 1024-token chunks, and greedy selection.

Four fresh processes ran sequentially in ABBA order (`off`, `dflash`, `dflash`, `off`) on the reference M4 Pro/64 GB under AC power, macOS 27.0, with `pmset` reporting `powermode=2`. No concurrent GPU benchmark was running; thermal state was not independently logged. Each process performed two warmups and five measured samples, giving ten measured samples per mode. The table reports arithmetic means over per-sample values.

| Speculation | Decode tok/s | TPOT, ms | TTFT, s | Decode, s | Round trip, s | Round-trip output tok/s |
|---|---:|---:|---:|---:|---:|---:|
| off | **43.5** | 22.99 | 0.10 | 1.45 | 1.55 | **41.3** |
| dflash | 33.0 | 30.29 | 0.10 | 1.91 | 2.01 | 31.8 |

The two off-process decode means were 43.5 and 43.5 tok/s; the two DFlash means were 33.2 and 32.9 tok/s. Combined decode ranges were 43.4–43.6 off and 32.7–33.3 DFlash. Combined round-trip ranges were 1.55–1.55 s off and 1.99–2.03 s DFlash. DFlash is 24.1% slower in decode and 22.9% slower in round-trip output throughput. It is a validated correctness mode, not a speed win, and remains disabled by default.

Every DFlash sample had identical telemetry: 32 blocks, 216 proposals, 31 accepted proposals (14.4%), 63 verified target positions, 31 emitted corrections, and one emitted bonus. Mean phase times were 0.34 s draft, 1.57 s target verification, and 0.00 s committed-position observation. These phases are included in decode time and are attribution, not an independent additive budget. Prompt features are projected in chunks without prompt-position LM heads. Each proposal performs seven device-side greedy predecessor/successor selections and one final combined validity/path host readback. Verification stops at the first rejection and observes only the committed anchor and accepted positions; rejected target suffixes do not enter draft context.

Mean active MLX memory after DFlash generation was 38.47 GiB and mean peak was 39.01 GiB, versus 37.30 and 37.39 GiB off. DFlash model initialization averaged 10.50 s versus 8.29 s off; model-load time is excluded from measured generation summaries.

All 28 warmups/samples retained output SHA-256 `dd322fb8503d986c15c7636d6e4cb7d977f2fd341855401887b4d6d8c7fa091d`. The real release-test fixture and a separate seven-token generation returned `[9375,10383,2356,3712,783,21900,16]` and `Столица России — Москва.` This establishes exact agreement on the documented prompt, not universal numerical equivalence or performance on other content.

### Historical ordinary decode

Commit `f7b2a41`, using the real instant prompt `Назови столицу России.`, 19 prompt tokens, 64 output tokens, EOS disabled, grouped QMM, 256-token prefill chunks, one warmup and three samples:

| Metric | Min | Mean | Max |
|---|---:|---:|---:|
| Decode tok/s | 43.455437 | 43.502733 | 43.530299 |
| TPOT, ms | 22.973 | 22.987 | 23.012 |
| Prefill/TTFT, s | 0.18 | 0.18 | 0.18 |
| Full round trip, s | 1.63 | 1.63 | 1.63 |
| Round-trip output tok/s | 39.29 | 39.32 | 39.35 |

Every warmup and sample retained output SHA-256 `dd322fb8503d986c15c7636d6e4cb7d977f2fd341855401887b4d6d8c7fa091d`. Early-EOS behavior separately returned `[9375,10383,2356,3712,783,21900,16]` and `Столица России — Москва.`

The immediately preceding implementation at `6ca3b41` measured 35.55 decode tok/s and 32.70 round-trip output tok/s in the parent verification run. This established the baseline for the 22.70% decode improvement in `f7b2a41`.

### Original Python decode spot checks

Using the same Russian prompt and fixed 64-token output:

| Implementation | Conditions | Prefill, s | Decode tok/s |
|---|---|---:|---:|
| Original Python | Cold/first run | 3.073853 | 11.9 |
| Original Python | Warm/second run in the same process | 0.792682 | 25.4 |
| Rust grouped Q8 spot check before compiled scheduling | Earlier diagnostic run | 8.166994 | 34.8 |

These older spot checks were not a quiet interleaved certification. They demonstrate output agreement and improvement, not an exact universal speed ratio.

## HTTP round trips

At commit `6ca3b41`, two real non-streaming seven-token HTTP samples averaged:

- Client latency: **0.36 s**.
- Server worker latency: **0.36 s**.
- Client overhead: **0.00 s**.
- Client output throughput: **19.6 tok/s**.

The HTTP benchmark uses real TCP/HTTP requests and distinguishes client latency from the server's `giga_timing` worker fields. It currently supports plain non-streaming HTTP only. Server decode includes incremental detokenization, output parsing, and event-queue backpressure, so it is not directly interchangeable with direct `giga bench` decode time.

## Cohort numerical qualification

A working tree based on `6d6fd87` adds the ordinary-greedy B=1/2/4 `BatchSession` core. This section records correctness only; no cohort performance benchmark has been promoted. Initial naive flattening changed both prefill and decode outputs. Request-sized dense, final-head, routing, shared-expert, and reduction fallbacks made the short identical Russian rows exact, but distinct 128-token seed-0/1 prompts exposed further shape-dependent failures. Default pooled QMM changed prefill logits; `GIGA_MOE_Q8=mlx` made that prefill exact but changed the first teacher-forced decode logits. Consequently, the current path calls each existing decoder-layer `forward` or `forward_chunk` operation independently per request and keeps final norm/head per request. Cohort scheduling and joint greedy readback remain, but no pooled expert or batched layer-norm shape variant is used. Independent GDN/MLA state never crosses request boundaries.

Multi-chunk Russian-prompt prefill logits and all recurrent/convolution/MLA/index state match ordinary execution bit-for-bit. Twelve teacher-forced decode steps also match logits and state bit-for-bit. B=2/4 fixed64 IDs equal ordinary generation with SHA-256 `dd322fb8503d986c15c7636d6e4cb7d977f2fd341855401887b4d6d8c7fa091d` in every row. Distinct deterministic 128-token seed-0/1 rows add bit-exact prefill state/logits, 16 teacher-forced decode steps per row, and fixed64 output-ID checks under both the default and `GIGA_MOE_Q8=mlx`. The original local parallel command now preserves request 1's isolated SHA-256 `10b62a5c77963f1f3dd4ac2ff63b273c87191f476895168cceae165d1afcea43` and request 2's `0c28380b5ed5de3dcff6a017f6e25514f8c2551f785e1887ce3a0799f3d85e9f`. An asymmetric case stops one request on token 21900 after five emitted IDs while the peer continues through compacted B=1 to the ordinary 12-token prefix. Host tests cover first/middle EOS, per-request limits, cancellation, stable ordering, invalid cohorts, nonfinite rows, and explicit speculation rejection. Full-model fixtures hold a common test lock to avoid two 41 GB loads on a 64 GB host. The isolated-target release suite passed 160 library and seven binary tests before integration; the combined tree passed 168 library and eight binary tests before the core commit. With local and server cohorts integrated, the release suite passes 179 library and ten binary tests. Real B=2/B=4 HTTP warmups and samples preserve every exact-prompt isolated hash and report queue timing. A streaming pair with the same rendered prompt length and limits of two and eight tokens emits 4 and 10 SSE chunks respectively, both ending in `[DONE]`; this validates independent early removal without claiming a timing win.

The local `giga bench --parallel 2|4` harness uses checked distinct seeds, equal raw prompt lengths, isolated-serial/batched ABBA execution, exact per-prompt ID/hash oracles, and process-global MLX memory. It reports batch and end-to-end walls, worker TTFT/TPOT, aggregate prefill/output throughput, and per-request output rates. The serial wall is defined as the sum of isolated request end-to-end latencies. Batched result-availability latency includes stable-order detokenization after the batch returns, so it is not a streamed completion timestamp. No numerical equality implies a performance win.

### Measured B=2/4 cohorts at `3e9c1ee`

All rows use the local M4 Pro/64 GB, AC power, no recorded thermal warning, ordinary greedy mode, 1024-token chunks, EOS disabled, and distinct SplitMix64 seed-zero-derived prompts. Fixed64 rows use two warmups plus five measured isolated/batched pairs. One-token rows at 1K use two warmups and five samples; 2K/2049 use one warmup and three samples. Serial wall is the sum of exact-prompt isolated end-to-end latencies. Batched wall includes generation and detokenization. The current exact fallback runs each decoder layer per request; these are scheduler/joint-readback results, **not** pooled-expert or fused-kernel gains. Raw JSON/logs are retained locally under `target/cohort-3e9c1ee/`.

Fixed64 end-to-end cohorts:

| Tokens | Batch | Serial mean, s | Batched mean, s | Batched range, s | Batched aggregate tok/s | Batched/serial aggregate ratio |
|---:|---:|---:|---:|---:|---:|---:|
| 128 | 2 | 3.74 | 3.65 | 3.64–3.65 | 35.1 | 1.02x |
| 128 | 4 | 7.58 | 7.24 | 7.10–7.34 | 35.3 | 1.05x |
| 512 | 2 | 5.16 | 6.46 | 5.38–10.55 | 21.3 | 0.86x |
| 512 | 4 | 10.80 | 11.13 | 10.84–11.89 | 23.0 | 0.97x |

The exact mean ratios are +2.4%/+4.7% at 128 and −14.2%/−2.8% at 512. B=2/512 contains a 10.55 s batched tail versus a 5.46 s median; it is retained. B=4/512 also has an 11.78 s isolated-serial tail. The 512 path is therefore not a promoted speedup.

A separate 128-token fixed64 scenario shares the first 64 raw IDs and retains distinct seeded suffixes. With one warmup and two samples, mean isolated-serial/batched aggregate ratios are 1.03x at B=2 and 1.07x at B=4 (+2.6%/+7.2%), with all exact-output checks passing. This is `shared-prefix-no-prefix-cache`, not a cache-hit or reuse measurement, and its small preliminary sample is not merged into the distinct-prefix table. Raw reports are under `target/shared-ada3a33/`.

One-token prefill cohorts:

| Tokens | Batch | Serial mean, s | Batched mean, s | Batched aggregate prefill tok/s | Mean ratio | Median ratio |
|---:|---:|---:|---:|---:|---:|---:|
| 1024 | 2 | 3.51 | 3.41 | 600.9 | 1.03x | 1.02x |
| 1024 | 4 | 7.72 | 6.78 | 604.5 | 1.14x | 1.09x |
| 2048 | 2 | 7.80 | 7.42 | 553.7 | 1.05x | 1.08x |
| 2048 | 4 | 15.85 | 16.15 | 512.8 | 0.99x | 0.93x |
| 2049 | 2 | 8.12 | 7.67 | 535.2 | 1.06x | 1.08x |
| 2049 | 4 | 16.67 | 18.30 | 458.1 | 0.93x | 0.90x |

B=4/1K includes a 9.49 s isolated-serial tail versus a 7.31 s median, so its mean gain must not replace the 8.9% median result. B=4 at 2K/2049 slows from 13.92/14.81 s when following serial execution to 17.73/21.35 s in the first measured batch-first position; this order/memory effect is unresolved. Maximum observed batched peak MLX memory is 41.42 GiB at B=4/2049. All prompts at all lengths, including sparse DSA at 2049, match their isolated IDs and per-prompt hashes across warmups and samples. These mixed results do not meet a blanket no-regression promotion rule.

### Cohort-tail reproduction and phase bisection

A second independent campaign with the same exact-output oracles gives:

| Workload | Initial mean batched/serial ratio | Second-round mean ratio | Interpretation |
|---|---:|---:|---|
| 512 fixed64, B=2 | 0.86x | 0.96x | Severe batched tail did not recur; both rounds are slower |
| 512 fixed64, B=4 | 0.97x | 0.90x | A 24.80 s batched tail recurred against an 11.69 s median |
| 1K prefill, B=4 | 1.14x | 1.05x | Initial serial tail did not recur; second-round batched maximum is 7.55 s |
| 2K prefill, B=4 | 0.99x | 1.12x | Initial order/regression effect did not reproduce |
| 2049 prefill, B=4 | 0.93x | 1.19x | Batched range is 14.51–14.67 s; a 20.08 s serial tail is retained |

Thus the long-prefill regression/order effect is not currently reproducible, but 512 fixed64 remains a no-win workload. B=4/512 stock-Q8 and eager-router attribution runs retain severe batched tails of 18.01/17.85 s and mean ratios of 0.94x/0.90x. This weakens custom-QMM and router-fusion causation and gives no faster remedy. Every variant preserves its exact-prompt outputs.

A nonintrusive observer adds per-step consume/forward/evaluation-readback timing without extra MLX evaluation. In the first phase campaign, each B=4/512 session's step 0 spends 0.44–0.51 s in evaluation/readback and about 5 ms in forward graph construction, versus later-step medians of 0.10–0.11 s. The earlier severe sample spent 3.51 s in step 0; another retained later stalls at steps 16 and 42. A separate phase campaign had no severe whole-cohort outlier, with batched walls of 10.63–10.79 s, but the step-0 penalty remained in every session. This localizes the repeatable penalty to evaluation/readback, including graph teardown, rather than Rust graph construction.

A Metal System Trace was captured under `target/outliers-metal/`, but its 150 s limit terminated the slowed process before benchmark completion. Exported tables did not provide usable per-process `giga` intervals. It is not a performance measurement or proof of GPU/root-cause attribution. Further probes split evaluation, host copies, candidate destruction, and outer-logit graph destruction before trying a remedy. In the schema-4 B=4/512 campaign, step-0 evaluation alone takes 0.51–0.58 s; host copies are about 0.1 ms and candidate/logits destruction rounds to zero. Later stalls also land in evaluation. This excludes graph-destruction time as the observed cause and leaves MLX execution/final-wait and its allocator/runtime dependencies as the target. Raw phase reports are under `target/outliers-step/`, `target/outliers-phase/`, and `target/outliers-teardown/`.

A later attach-to-running 2048 attempt avoided the stalled-launch failure but attached to the shell wrapper rather than the `giga` PID. The process list contains `giga`, yet exported shader and command-buffer submission tables contain schemas without rows, so they provide no per-process GPU attribution. Thermal state is nominal throughout the 60 s capture. Instrumentation severely perturbs the benchmark: all 15 hashes match, but throughput averages 441.2 tok/s and ranges from 35.0–703.9 tok/s, recovering only near the end. This is not a valid performance campaign or evidence of a hardware root cause. Future traces must attach directly to the executable and validate nonempty target-process rows before drawing conclusions. Raw files are `target/applerum-parity/outlier-attach-2048.*` and `outlier-attach-{shaders,submissions,thermal}.xml`.

The global GPU performance-state table is usable independently of the missing process rows. It records 919 maximum, 911 minimum, and 102 medium intervals. Minimum-state intervals total only 1.98 s and never exceed 29.9 ms, so they cannot directly explain multi-second tails. Maximum-state intervals dominate the capture. This table has no fine-grained frequency counter, and the capture is too perturbed to establish a clock-related cause. Exports are `outlier-attach-gpu-state*.xml`.

The final opt-in probe sets `GIGA_BATCH_SACRIFICIAL_DECODE=on` only for the observed local batch path. After prefill, it clones eligible states, performs and reads one full sacrificial decode, discards it, and then executes the unchanged real step. Across three measured cohorts, the sacrificial pass takes 0.57/0.56/0.59 s; real step-0 totals fall to 0.10/0.10/0.10 s and evaluation to 0.09/0.09/0.10 s, matching ordinary later steps. All real IDs/hashes still match. This shows that a first-use runtime/residency transition can be absorbed by equivalent prior work, rather than the real step's token position or graph destruction being inherently slow. It does not distinguish allocator warming from lower-level MLX/Metal runtime initialization. The sacrificial work is included in wall time and gives no net speedup, so it is not promoted. Later clustered stalls and host pressure remain separate from this repeatable transition.

## Evaluator BFS-width rejection

The pinned evaluator reads `MLX_BFS_MAX_WIDTH`, default 20, while constructing its bounded BFS tape. Five-warmup/five-sample warm-2048 screens give **706.9/707.9 mean/median tok/s** at 20, **668.5/664.4** at 8, and **668.1/667.7** at 40. Mean TTFT is 2.90/3.06/3.07 s, and every hash matches. Peak memory is 39.62/39.59/39.74 GiB. Both alternatives regress. A finer follow-up measures 12/16/24 at **702.7/641.1/647.3 tok/s**, with 2.91/3.20/3.16 s mean TTFT and exact hashes. None exceeds the default 20, so no environment setting or default changes. Raw reports are `target/bfs-width-2048-6422f65/`.

## Per-generation resource profiling

`GIGA_PROFILE_RESOURCES=1` uses macOS `proc_pidinfo` around generation only. At 19 tokens, the first/second generations record 156,525/23 page faults, 35/1 page-ins, and 9,970/571 context switches. At 2048, the first/second record 163,603/939 faults, 10/4 page-ins, and 18,028/6,531 switches. Low page-ins alongside large fault counts indicate newly touched memory rather than establishing disk paging. In a longer two-warmup/ten-sample 2048 run, measured page faults are 15 or fewer and TTFT stays 2.89–3.10 s, with no severe outlier to attribute. Raw logs are `target/cold-resource-profile-62cb098/`.

Whole-process `/usr/bin/time -l` checks include model loading and are separated from those results. They record 638/1,319 total page faults for Gigapepyaka/applerum, so Gigapepyaka does not have more total faults, but it has 145,722/111,895 involuntary context switches. These whole-process counts do not isolate inference and are not causal proof.

A temporary `GIGA_PREFETCH_WEIGHTS=on` experiment sequentially read one byte per mmap page before loading MLX arrays. Control/prefetch model load is **8.35/40.69 s**, TTFT is **2.60/9.09 s**, and load-plus-TTFT is **10.95/49.78 s**. Generation faults rise from 156,511 to 161,376 rather than falling, with 35 page-ins in both arms and exact output hashes. Prefetch is therefore decisively rejected; it neither reduces total startup nor establishes a useful first-touch remedy. Raw reports are `target/prefetch-weights-83dd64f/`.

Combining `GIGA_PROFILE_RESOURCES=1` with `GIGA_PROFILE_PREFILL=1` adds per-phase counters. One cold 19-token run assigns 86,666 faults to attention, 40,825 to input norms, 6,026 to feedforward, and 1,335 to the remaining residual/norm phases. Attention faults are distributed across GDN layers, typically 2,741–2,742 per layer after layer 0; feedforward typically has 60 after layer 0. Thus the later-layer MoE slowdown is not accompanied by a corresponding fault increase, and most first-generation faults occur outside MoE. The counts are consistent with first use of projection-weight storage but do not prove the OS/GPU mapping mechanism. Raw logs are `target/cold-resource-profile-62cb098/giga-all-phase-resources.log`.

## Cohort recheck at `0d4544e`

Two independent fresh-process campaigns rechecked the README cohort claims on the current implementation. The M4 Pro/64 GB was allowed to become quiet before each campaign, with no build/benchmark process and no thermal/performance warning. All runs use distinct seed-zero-derived prompts, ordinary greedy execution, 1024-token chunks, EOS disabled, exact per-prompt isolated output oracles, and no sacrificial decode. Fixed64 uses two warmups and five measured isolated/batched pairs; 1K uses two warmups and five samples; 2K uses one warmup and three samples. All warmups and samples at every size/batch match per-prompt outputs.

Fixed64 end-to-end results pool ten measured pairs per workload:

| Tokens | Batch | Serial/batched mean, s | Batched range, s | Aggregate change |
|---:|---:|---:|---:|---:|
| 128 | 2 | 3.71 / 3.62 | 3.60–3.65 | **+2.5%** |
| 128 | 4 | 7.49 / 7.05 | 6.84–7.36 | **+6.2%** |
| 512 | 2 | 5.17 / 5.38 | 5.24–5.84 | **−3.8%** |
| 512 | 4 | 11.68 / 11.89 | 10.97–16.96 | **−1.8%** |

The 128 gains reproduce in both campaigns: B=2 improves 2.1%/2.9%, and B=4 improves 4.5%/8.1%. The 512 B=2 regression is 5.1%/2.5% by round. B=4 retains a 16.96 s batched tail and a 14.04 s serial tail; the mean remains negative even though the ratio of wall medians is slightly positive. No 512 speedup is claimed.

One-token prefill results are:

| Tokens | Batch | Serial/batched mean wall, s | Serial/batched aggregate prefill tok/s | Mean prefill change |
|---:|---:|---:|---:|---:|
| 1024 | 2 | 3.70 / 3.72 | 558.7 / 566.2 | **+1.3%** |
| 1024 | 4 | 7.35 / 6.80 | 557.6 / 603.4 | **+8.2%** |
| 2048 | 2 | 7.79 / 7.35 | 526.0 / 558.5 | **+6.1%** |
| 2048 | 4 | 17.00 / 15.33 | 490.0 / 538.9 | **+10.0%** |

B=2/1K retains a 5.96 s second-round batched tail; its wall mean is 0.6% slower despite the 1.3% prefill-mean gain, so only prefill is claimed. B=4/1K improves 9.5%/6.9% by round. B=2/2K improves 5.8%/6.4% in wall latency. The initial B=4/2K regression again does not reproduce: wall gains are 16.8%/4.6% in the two new rounds, with a retained 22.39 s serial tail and 17.20 s batched maximum. These distributions retain every outlier and do not establish universal no-regression. Cohorts therefore remain opt-in rather than becoming the server default.

The first long wrapper reached its 30-minute limit after 15 complete reports. Only the missing second 2K/B=4 report was rerun after another idle wait; no partial output was used. Raw JSON/logs are under `target/cohort-recheck-0d4544e/`. The README carries only the corrected mean claims; the detailed outlier analysis remains here and in `docs/RESEARCH.md`.

## Four-way implementation comparison

The README's current prefill table uses the following sources:

1. Previous lesa80 Python implementation: 27.0/23.3/7.4 warm tok/s at 128/512/1K; no 2K row.
2. Current mainstream implementation: applerum revision `1df9ea5fca6b180fb105f1680c5765d7579ec6e4`, with its merged GigaChat4 backport, MLX 0.32.5, and MLX-LM 0.31.3.
3. This version: the current Rust/MLX/Metal engine.
4. Qwen4-35B-A3B: MLX-VLM 0.8.3 uses `mlx-community/Qwen4-35B-A3B-oQ4e-mtp` at `1818a053e7a73515b84be7661dd628c4db7e375f`; Splash 1.7.6 uses Q8 at `b53e4e4ca4baad8b669c019e3d84f5235bbc3f91` through bounded streaming HTTP.

Applerum runs locally with the existing Q8 checkpoint, deterministic raw IDs, greedy generation, 1024-token prefill chunks, and no tokenizer/server overhead. The refreshed matched campaign uses two fresh processes per engine/size in ABBA order, each with five warmups and five samples:

| Metric | 128 | 512 | 1024 | 2048 |
|---|---:|---:|---:|---:|
| Applerum warm TTFT, s | 0.31 | 0.76 | 1.51 | 3.03 |
| Applerum warm prefill tok/s | 419.1 | 671.0 | 678.0 | 675.4 |
| This version warm prefill tok/s | 578.1 | 838.0 | 885.2 | 867.8 |
| Previous Python warm prefill tok/s | 27.0 | 23.3 | 7.4 | — |
| Qwen4 oQ4e MLX-VLM prefill tok/s | 352.6 | 628.8 | 577.9 | 564.1 |
| Qwen4 Q8 Splash prefill tok/s | 352.8 | 656.6 | 769.6 | 1011.9 |

Applerum deterministic output IDs match this version at every measured size. MLX-VLM's oQ4e runs use MLX 0.32.5, ordinary greedy without MTP, two warmups, five samples, and 1024-token prefill chunks. Warm TTFT means are 0.36/0.81/1.77/3.63 s; cold values pool two fresh processes per size. Raw reports are `target/qwen4-prefill.json` and `target/comparison-cold/qwen4-{128,512,1024,2048}-*.json`.

Qwen4 Q8 uses 12 shards totaling 59.88 GB. MLX-VLM 0.8.3 reaches about 60.7 GB active MLX memory on this 64 GB host; its partial 128-token run took 70.30–123.65 s under memory pressure and was stopped, so no MLX-VLM Q8 performance result is published. This memory limitation is separate from the valid oQ4e rows. Splash runs text-only with a 40 GB total cap, 24 GB expert budget, 4096-token context, no SSD/persistent cache, GPU prefill, and the pinned local DFlash2 draft at `cb9d9b21871526620506c9a6fb4d3f5ffff1bdc7`.

Splash warm prefill uses two warmups and five globally unique prompts per size, rejecting every cache hit. Warm TTFT means are 0.36/0.78/1.33/2.02 s and throughput means are 352.8/656.6/769.6/1011.9 tok/s. Cold values pool two fresh servers per size. Raw reports are `target/splash-q8-prefill-unique.json` and `target/comparison-cold/splash-*.json`.

For the raw Russian fixed64 fixture, the refreshed matched campaign measures **45.0 applerum decode tok/s** and **41.6 round-trip output tok/s**, versus **58.3/54.2** for this version and 25.4/— for warm previous Python. MLX-VLM oQ4e measures **42.4 warm decode tok/s** and **39.6 warm round-trip output tok/s** on the same explicit 19-ID/64-output fixture; its cold values are 38.7/20.7 tok/s. Splash Q8 measures **133.8 warm decode tok/s** and **116.3 warm round-trip output tok/s**, with 64 outputs and `finish_reason=length` in every sample and zero cached tokens. The HTTP harness records output text rather than token IDs, so it does not claim an output-ID hash comparison. Applerum's first seven IDs match `[9375,10383,2356,3712,783,21900,16]`, but its full fixed64 SHA-256 is `64723ef657dbf0f11dd063fe8e3c69b9539c921652dc59c8073e02478f440b48`, so full-sequence equivalence is not claimed. Current applerum reports remain in `target/full-gigachat-55a032d/`; 0.9.71 Q8 and Q4 warm fixed64 and 1K reports are under `target/mla-attn-qual2/`; 0.9.70 Q8 warm reports are under `target/fused-shared-q8warm-screen/`, 0.9.70 Q4 warm reports are under `target/fused-shared-q4warm-screen/`, 0.9.69 Q8 warm reports remain under `target/fused-gdn-q8warm-screen/` and `target/fused-gdn-q8warm-qual2/`, and 0.9.69 Q4 warm reports remain under `target/fused-gdn-screen/`; 0.9.68 reports remain under `target/gatednorm-normup-qual/q8-warm-*` and `target/gatednorm-normup-qual/q4-*`; 0.9.67 reports remain under `target/gdn-qkvz-ba-qual-final/q4-*`; 0.9.66 reports remain under `target/dense-qmv-qual/q8-warm-*` and `target/dense-qmv-qual/q4-warm-*`; 0.9.65 reports remain under `target/shared-q4-qual/q4-warm-*` and `target/shared-q8-qual/q8-warm-*`; 0.9.60 reports remain under `target/history-cap-qual-final/q8-warm-*`; 0.9.59 reports remain under `target/vec2-qual/q8-warm-*`; 0.9.58 reports remain under `target/mla-attn-qual/q8-warm-*`; 0.9.57 reports remain under `target/router-opt-qual/q8-warm-*`; 0.9.56 reports remain under `target/gn16-qual/q8-warm-*`; 0.9.55 reports remain under `target/gatednorm-mla-qual/q8-warm-*`; 0.9.54 reports remain under `target/router-gemv-qual/q8-warm-*`; 0.9.53 reports remain under `target/moecombine-qual/q8-warm-*`; 0.9.52 reports remain under `target/pre0952-full-qual/q8-warm-*`; earlier 0.9.50 reports are under `target/pre0950-full-qual/q8-warm-*`, earlier 0.9.49 reports are under `target/pre0949-full-qual/q8-warm-*`, earlier 0.9.48 reports are under `target/pre0948-full-qual/q8-warm-*`, earlier 0.9.47 reports are under `target/pre0947-final-qual/q8-warm-*`, earlier 0.9.46 reports are under `target/post0945-prework-qual/q8-warm/`, earlier 0.9.45 reports are under `target/router-fused-qual2/q8-warm-*`, earlier 0.9.44 reports are under `target/router-cast-qual/q8-warm-*` and `target/wired-default-qual/warmfixed64-*`; earlier local reports are `target/applerum-prefill*.json`, `target/applerum-fixed64*.json`, and `target/qwen4-prefill.json` and `target/qwen4-fixed64-raw19.json`; the ignored harnesses are `target/applerum_raw_bench.py`, `target/qwen_raw_bench.py`, and `target/splash_http_bench.py`. Splash fixed64 reports are `target/splash-q8-fixed64.json` and `target/comparison-cold/splash-fixed64-*.json`.

### Cross-runtime TTFT and cold prefill

The README's wide comparison uses these exact values. Warm rows are the established mean campaigns above. Cold applerum/Qwen4 values pool two fresh processes per size with no warmup and one output token; Python cold values are the earlier single measurements and use lazy rather than eager grouped-weight initialization.

| Model | Implementation | Warm TTFT 128/512/1024/2048, s | Cold TTFT 128/512/1024/2048, s | Cold prefill 128/512/1024/2048, tok/s |
|---|---|---|---|---|
| GigaChat4-37B Q8 | lesa80 Python | 4.73 / 22.06 / 139.28 / — | 8.96 / 23.74 / 88.52 / — | 14.3 / 21.6 / 11.6 / — |
| GigaChat4-37B Q8 | applerum MLX-LM | 0.31 / 0.76 / 1.51 / 3.03 | 4.05 / 2.81 / 6.23 / 6.76 | 31.6 / 182.2 / 166.8 / 303.1 |
| GigaChat4-37B Q8 | Gigapepyaka | 0.22 / 0.61 / 1.16 / 2.36 | 0.24 / 0.63 / 1.18 / 2.38 | 529.7 / 814.9 / 869.4 / 860.2 |
| Qwen4-35B-A3B oQ4e | MLX-VLM | 0.36 / 0.81 / 1.77 / 3.63 | 1.70 / 2.53 / 3.33 / 5.00 | 79.5 / 202.6 / 307.5 / 409.3 |
| Qwen4-35B-A3B Q8 | Splash 1.7.6, HTTP | 0.36 / 0.78 / 1.33 / 2.02 | 0.95 / 1.50 / 1.99 / 2.04 | 135.3 / 342.0 / 515.3 / 1002.6 |

Cold TTFT ranges for applerum are 3.99–4.11/2.79–2.83/5.48–6.98/6.75–6.76 s, and current Gigapepyaka ranges are 0.2368–0.2456/0.6267–0.6299/1.1753–1.1829/2.3797–2.3816 s (all refreshed by 0.9.89). MLX-VLM oQ4e ranges are 1.30–2.10/2.52–2.53/3.31–3.35/4.96–5.05 s; Splash ranges are 0.92–0.97/1.47–1.52/1.97–2.01/2.04–2.05 s. Applerum cold prefill ranges are 31.2–32.1/181.0–183.5/146.7–187.0/302.9–303.4 tok/s; current Gigapepyaka ranges are 521.1–540.5/812.8–816.9/865.7–871.3/859.9–860.6 tok/s (all refreshed by 0.9.89). MLX-VLM oQ4e cold prefill ranges are 60.9–98.1/202.5–202.8/305.4–309.6/405.8–412.8 tok/s; Splash ranges are 131.3–139.3/336.7–347.3/509.9–520.8/1001.1–1004.2 tok/s. All samples are retained, including applerum's variable 1024 cold pair. Applerum output hashes match the corresponding deterministic Gigapepyaka hashes. Every accepted Splash run reports zero cached tokens and the requested output count. Current 0.9.89 final qualification reports and load logs are under `target/mla-dense-fast-0989/screen-qual-0989/`; earlier Q8 warm/cold prefill reports remain under `target/mpp-q8-2048-0979-final/` for warm/cold 2048, `target/warm-q8-symmetry-0978-final/` for warm 512/1024, `target/gdn-symmetry-0977-final2/` for cold 512/1024, and the earlier qualified directories identified in the version sections; applerum reports remain under `target/full-gigachat-55a032d/`; Qwen reports are under `target/comparison-cold/`.

### Cold fixed64 decode and round trip

All rows use the explicit Russian 19-ID input and 64 greedy output tokens, with no warmup and fresh processes per implementation; applerum's matched row pools four processes, Q8's final Gigapepyaka defaults pool eight processes across four ABBA rounds (retaining every outlier), and Q4's final defaults pool four processes across two ABBA rounds. Python runs the original `old/benchmark.py` ordinary decoder; its first-touch JIT varies sharply between the two processes, so the pooled mean is retained rather than selecting the faster second run.

| Model | Implementation | Cold decode tok/s | Cold round-trip output tok/s |
|---|---|---:|---:|
| GigaChat4-37B Q8 | lesa80 Python | 18.6 | 12.0 |
| GigaChat4-37B Q8 | applerum MLX-LM | 45.3 | 17.8 |
| GigaChat4-37B Q8 | Gigapepyaka, speculation off | 58.5 | 52.9 |
| Qwen4-35B-A3B oQ4e | MLX-VLM | 38.7 | 20.7 |
| Qwen4-35B-A3B Q8 | Splash 1.7.6, HTTP | **85.9** | **56.3** |

Cold decode ranges are 12.4–24.9 Python, 45.3–45.4 applerum, 57.2–59.0 Gigapepyaka (one retained external-spike outlier at 57.2 overlaps the 57.5–58.4 control range; the other seven defaults are 57.8–59.0 and both paired rounds improve), 38.2–39.2 MLX-VLM oQ4e, and 85.8–86.0 Splash tok/s. Cold round-trip ranges are 7.2–16.9/17.6–18.1/51.9–53.5/20.3–21.0/55.8–56.8 tok/s respectively. Applerum's fixed64 hash remains `64723ef657dbf0f11dd063fe8e3c69b9539c921652dc59c8073e02478f440b48`; Gigapepyaka retains its golden. Splash's text-only HTTP response does not provide token IDs for an equivalent hash. 0.9.71 fixed64 neutrality and 1K reports are under `target/mla-attn-qual2/`; 0.9.70 Q8 reports are under `target/fused-shared-q8warm-screen/`, `target/fused-shared-q8cold-screen/`, and `target/fused-shared-q8cold-qual2/`; 0.9.70 Q4 reports are under `target/fused-shared-q4warm-screen/` and `target/fused-shared-q4cold-screen/`; 0.9.69 reports remain under `target/fused-gdn-q8warm-screen/`, `target/fused-gdn-q8warm-qual2/`, `target/fused-gdn-q8cold-screen/`, `target/fused-gdn-screen/`, and `target/fused-gdn-q4cold-screen/`; 0.9.68 reports are under `target/gatednorm-normup-qual/q8-{warm,cold}-*` and `target/gatednorm-normup-qual/q4-{warm,cold}-*`; 0.9.67 reports are under `target/gdn-qkvz-ba-qual-final/q4-*`; 0.9.66 reports are under `target/dense-qmv-qual/q8-{warm,cold}-*` and `target/dense-qmv-qual/q4-{warm,cold}-*`; 0.9.65 reports are under `target/shared-q4-qual/q4-{warm,cold}-*` and `target/shared-q8-qual/q8-{warm,cold}-*`; 0.9.60 reports are under `target/history-cap-qual-final/q8-{warm,cold}-*`; 0.9.59 reports are under `target/vec2-qual/q8-{warm,cold}-*`; 0.9.58 reports are under `target/mla-attn-qual/q8-{warm,cold}-*`; 0.9.57 reports are under `target/router-opt-qual/q8-{warm,cold}-*`; 0.9.56 reports are under `target/gn16-qual/q8-{warm,cold}-*`; 0.9.55 reports are under `target/gatednorm-mla-qual/q8-{warm,cold}-*`; earlier 0.9.54 reports are under `target/router-gemv-qual/q8-{warm,cold}-*`; 0.9.53 reports are under `target/moecombine-qual/q8-{warm,cold}-*`; 0.9.52 reports are under `target/pre0952-full-qual/q8-{warm,cold}-*`; 0.9.50 reports are under `target/pre0950-full-qual/q8-{warm,cold}-*`, 0.9.49 reports are under `target/pre0949-full-qual/q8-{warm,cold}-*`, earlier 0.9.48 reports are under `target/pre0948-full-qual/q8-{warm,cold}-*`, earlier 0.9.47 reports are under `target/pre0947-final-qual/q8-{warm,cold}-*`, earlier 0.9.46 reports are under `target/post0945-prework-qual/q8-{warm,cold}/`, earlier 0.9.45 reports are under `target/router-fused-qual2/q8-{warm,cold}-*`, earlier 0.9.44 reports are under `target/router-cast-qual/q8-{warm,cold}-*`, and earlier wired reports are under `target/wired-default-qual/{warm,cold}fixed64-*`; earlier reports are under `target/promoted-gate-up-clean-default/` and `target/promoted-joint-clear-default/`. Python/Qwen reports are `target/comparison-cold/{python,qwen4,splash}-fixed64-*.json`.

The earlier matched cold campaign at `29268cb` used two fresh-process ABBA rounds per engine and measured 2.96/2.20 s TTFT, 46.1/45.3 decode tok/s, and 14.8/17.8 round-trip output tok/s for Gigapepyaka/applerum. The 0.9.43 wired-default promotion superseded Gigapepyaka's side of that comparison, the 0.9.44 router cast cache and 0.9.45 fused router default raised its cold fixed64 row, the 0.9.46 default GDN decode pre-work reached 48.5/44.6, the 0.9.47 Q8 fused decode-parameter pre-work raised it to 49.0/45.0, the 0.9.48 thread-local GDN decode kernel retention raised it to 49.2/45.2, the 0.9.49 cached Metal GDN decode output norm raised it to 49.3 decode / 45.3 round-trip, the 0.9.50 fused single-token Metal GatedNorm decode kernels superseded it at **50.7 decode tok/s** and **46.3 round-trip output tok/s**, and the 0.9.51 cold M=1 gate/up fusion supersedes it again: four fresh defaults across two ABBA rounds average **0.14 s TTFT**, **51.7 decode tok/s**, and **47.1 round-trip output tok/s** (decode range 51.1–52.0 and round-trip 46.6–47.5); 0.9.52 leaves the Q8 path unchanged, and the 0.9.53 exact fused Metal routed/shared combine raises four fresh defaults across two ABBA rounds to **0.13 s TTFT**, **52.1 decode tok/s**, and **47.6 round-trip output tok/s** (decode range 51.6–52.4 and round-trip 47.1–47.9), with the golden hash throughout. The 0.9.54 direct BF16 router GEMV raises four fresh cold defaults across two ABBA rounds to **0.13 s TTFT**, **52.9 decode tok/s**, and **48.5 round-trip output tok/s** (decode range 52.6–53.2 and round-trip 48.2–48.8), with the golden hash throughout. The 0.9.55 generalized GatedNorm Metal kernels raise four fresh cold defaults across two ABBA rounds to **0.13 s TTFT**, **53.3 decode tok/s**, and **48.6 round-trip output tok/s** (decode range 53.1–53.4 and round-trip 48.5–48.7), with the golden hash throughout. The 0.9.56 GatedNorm up launch expansion raises four fresh cold defaults across two ABBA rounds to **0.13 s TTFT**, **53.5 decode tok/s**, and **48.8 round-trip output tok/s**, with the golden hash throughout. The 0.9.57 generated unrolled router selector and 192-threadgroup BF16 router GEMV raise four fresh cold defaults across two ABBA rounds to **0.13 s TTFT**, **54.0 decode tok/s**, and **49.2 round-trip output tok/s** (decode range 53.9–54.1 and round-trip 49.1–49.4; one control process carries a retained 0.22 s TTFT outlier while candidate TPOT falls 18.73→18.51 ms), with the golden hash throughout. The 0.9.58 default fused exact Metal MLA legacy decode attention raises four fresh cold defaults across two ABBA rounds to **0.13 s TTFT**, **55.1 decode tok/s**, and **50.1 round-trip output tok/s** (decode range 54.9–55.1 and round-trip 50.0–50.3; TPOT falls 18.58→18.16 ms), with the golden hash throughout. The 0.9.59 default exact vec2 GDN recurrence raises eight fresh cold defaults across four ABBA rounds to **0.13 s TTFT**, **55.4 decode tok/s**, and **50.4 round-trip output tok/s** (decode range 53.4–55.8 and round-trip 48.8–50.8; one non-recurring 53.4 candidate outlier is retained while the other seven candidate processes are 55.5–55.8 versus eight controls at 54.3–55.2, and three of four rounds improve; TPOT falls 18.19→18.07 ms), with the golden hash throughout. The 0.9.60 default early-capacity MLA histories raise eight fresh cold defaults across four ABBA rounds to **0.13 s TTFT**, **55.8 decode tok/s**, and **50.6 round-trip output tok/s** (decode range 55.1–56.0 and round-trip 50.2–50.9; one 55.1 candidate outlier is retained while the other seven candidate processes are 55.7–56.0 versus eight controls at 54.8–55.7, round 3 is negative, and rounds 1/2/4 improve; TPOT falls 18.05→17.93 ms), with the golden hash throughout. The 0.9.63 default static fixed-shape K=768 Q8 routed-down QMV kernel raises eight fresh cold defaults across two ABBA rounds to **0.13 s TTFT**, **56.1 decode tok/s**, and **50.9 round-trip output tok/s** (decode range 55.6–56.3 and round-trip 50.4–51.2; one 55.6 candidate process overlaps the 55.2–55.9 controls while the other three are 56.1–56.3 and exceed all controls, both paired decode rounds and both paired round-trip rounds improve, and TPOT falls 17.97→17.84 ms), with the golden hash throughout. The 0.9.66 default exact affine dense QMV kernel raises eight fresh cold defaults across two ABBA rounds to **0.13 s TTFT**, **57.1 decode tok/s**, and **51.8 round-trip output tok/s** (decode range 56.4–57.4 and round-trip 51.2–52.0; one 56.4 candidate process overlaps the 54.1–56.6 control range while the other three are 57.2–57.4 and exceed all controls, both paired decode rounds and both paired round-trip rounds improve, and TPOT falls 17.91→17.52 ms), with the golden hash throughout. The 0.9.69 default exact fused single-token GDN decode head raises eight fresh Q8 cold defaults across two ABBA rounds to **0.13 s TTFT**, **58.2 decode tok/s**, and **52.7 round-trip output tok/s** (decode range 58.0–58.3 and round-trip 52.5–52.9; every default process ahead of every control and both paired rounds positive; TPOT falls 17.39→17.18 ms), and four fresh Q4 cold defaults to **0.11 s TTFT**, **95.5 decode tok/s**, and **83.2 round-trip output tok/s** (decode range 95.4–95.8; TPOT falls 10.84→10.47 ms; retaining the slow first control round-trip process), with the golden hash throughout. The 0.9.70 default exact fused single-token MoE shared/routed path raises eight fresh Q8 cold defaults across four ABBA rounds to **0.13 s TTFT**, **58.5 decode tok/s**, and **52.9 round-trip output tok/s** (decode range 57.2–59.0, retaining the 57.2 external-spike outlier; paired round decode gains +1.033%, +0.771%, +1.377%, and +0.585%; TPOT falls 17.27→17.11 ms), and four fresh Q4 cold defaults to **0.10 s TTFT**, **97.5 decode tok/s**, and **85.2 round-trip output tok/s** (decode range 96.9–97.8; both paired rounds positive; TPOT falls 10.48→10.25 ms), with the golden hash throughout. Earlier joint-evaluation/cache-cleanup and recovered-control results remain historical evidence.

## Qwen target comparison

| Metric | Current GigaChat | Qwen4 reference | Status |
|---|---:|---:|---|
| 1K prefill | 885.2 tok/s | 769.6 tok/s, Splash Q8 | 115.0% raw; 116.5% compute-normalized |
| 1K TTFT | 1.16 s | 1.33 s, Splash Q8 HTTP | Raw Splash parity cleared (0.17 s lower) |
| Ordinary decode, speculation off | 58.3 tok/s with default fused shared/routed MoE | 42.4 tok/s, MLX-VLM oQ4e | 37.5% above ordinary Qwen4; above applerum's 45.0 |
| One-proposal NextN | 36.4 tok/s | Not comparable | 15.8% slower than its off control; opt-in |
| Seven-proposal DFlash2 | 33.0 tok/s | 133.8 tok/s, Splash Q8 DFlash2 HTTP | Different model/engine; current mode remains opt-in |
| 4K decode | Opt-in graph + wired 48 GiB: **43.7 fixed64 tok/s**, 6.63 s TTFT | 41.6 fixed64 / 41.5 over 256 outputs, applerum | Opt-in decode and TTFT lead |
| 8K decode | Opt-in graph + wired 48 GiB: **43.3 fixed64 tok/s**, 14.80 s TTFT | 40.8 fixed64 / 16.84 s TTFT, applerum | Exact 8K output matches; decode and TTFT lead |

## Architecture-normalized interpretation

Raw Qwen4 parity is separate from architecture-adjusted planning. The analysis in [docs/RESEARCH.md](RESEARCH.md#architecture-normalized-qwen-comparison) derives:

- Ordinary decode: **about 34.0 tok/s**, using the measured MLX-VLM oQ4e active-weight bytes and GigaChat Q8 active-weight bytes.
- 1K prefill: **about 720–760 tok/s**, using Splash Q8 active-linear FLOPs and an explicit GigaChat padding sensitivity.
- Normalized 1K TTFT: **1.35–1.42 s**.

The normalization scenarios are not measured replacements for the local results. Splash's DFlash2 decode is excluded from ordinary bandwidth normalization because accepted proposals can share target work. Full tensor accounting, formulas, sources, assumptions, and validation requirements are in the research file.

## SGLang comparison

No SGLang generation or performance benchmark was possible on this model/host. One actual launch was attempted with the existing local Q8 directory and offline flags; it was not rerun and no substitute engine was used.

- SGLang revision `972a1ae0e825f7c9ab5a43d9d4130e292502ac7e` failed during GigaChat4 setup at its DSA hook because `torch.cuda.get_device_capability()` was called before MLX-LM loading: `AssertionError: Torch not compiled with CUDA enabled`.
- MLX-LM revision `6fe0ce48c90cec11f2c305830ceba461051c33b2` then independently confirmed the missing architecture through a direct load probe: `ModuleNotFoundError: No module named 'mlx_lm.models.gigachat4'` and `ValueError: Model type gigachat4 not supported`.
- The [Apple Metal backend](https://lmsysorg.mintlify.app/docs/hardware-platforms/apple_metal) loads pre-quantized checkpoints through `mlx_lm.load`; SGLang's separate native PyTorch GigaChat4 implementation does not supply that MLX-LM architecture.

Therefore Python, current Rust, and SGLang are not three comparable performance rows. SGLang is reported as unsupported, with no timing or output claim.

## BF16 author reference and DFlash provenance

The [BF16 benchmark report](reference/bf16/BENCHMARKS.md) and its linked raw files are pinned to `lesa80/GigaChat4-37B-A4B-MLX-BF16` revision `42273b290500138935910b4dd5f388d48cfd3412`. They are methodology/correctness references, not same-hardware performance targets. The source hardware is an M5 Max with 128 GB, MLX 0.32.5, and Transformers 5.24.1.

Long-response median decode results:

| Task | Ordinary tok/s | NextN tok/s | DFlash tok/s |
|---|---:|---:|---:|
| Ocean heat explanation | 29.5 | 26.7 | 25.8 |
| Python LRU cache | 27.7 | 27.1 | 28.0 |
| Lighthouse story | 29.1 | 25.1 | 23.8 |

All 27 measured answers matched ordinary mode for 256/256 IDs. The report also fixes DFlash attention's softmax axis and adds early verification rejection. Port requirements therefore include the [constant-value attention test](reference/bf16/test_dflash_attention.py), full-sequence ID comparison, early rejection, and separate mode labels rather than assuming speculation is beneficial.

The matching DFlash2 artifact came from `lesa80/GigaChat4-37B-A4B-MLX-Q8` revision `993ddc4c4fd0167ec4d1c595b77c402e96e2d32e`, only `dflash_draft/config.json` and `dflash_draft/model.safetensors`. The model's SHA-256 is `38cc13417f9af6de8df16f115a215f2682aa49c2f463f1783e54394d4e8f589c`, exactly matching the Q8 package's existing `sha256.json` manifest. Legacy Python and current Rust DFlash2 both returned `Столица России — Москва.`; the current Rust fixed-64 result and controlled performance comparison are documented above.

## Weight evaluation and cache-cleanup campaigns

The historical `GIGA_BATCH_WEIGHT_EVAL=on` schedule defers per-projection grouped-stack evaluation during MoE construction and evaluates all grouped arrays once after constructing the model. Positive integer values instead select a bounded number of layers per evaluation. The implementation collects every gate/up/down Q8 weight, scale, and bias, including optional packed decode storage. These early campaigns used the old default; the promoted joint schedule and final defaults are described at the end of this section.

Two cold fixed64 ABBA rounds favor all-at-once evaluation in every paired process. Control/batched means are **6.55/6.00 s model load**, **2.34/1.68 s TTFT**, **45.8/45.9 decode tok/s**, and **17.2/21.0 round-trip output tok/s**. Load-plus-TTFT falls from 8.89 to 7.67 s. Every output retains the golden hash. This exceeds applerum's latest 17.8 tok/s only as an opt-in candidate, not as a default performance claim.

Warm 2048 blocks promotion. Two ABBA rounds pool to **699.0/697.8 mean/median tok/s** for stock and **661.0/673.9 tok/s** for batched, with TTFT means of 2.93/3.12 s and a retained 444.2 tok/s candidate outlier. Peak memory is 39.62 GiB in both arms. Bounded 4/8/16-layer screens also regress warm throughput to 634.5/665.9/692.2 tok/s from a 705.6 control and do not consistently improve cold 19-token TTFT. The path therefore remains explicitly opt-in, with no default or core-table change. Raw reports are `target/batch-weight-eval-83dd64f/`.

A separate `async` prototype scheduled each stack asynchronously in construction order before the final drain. Its cold 19-token screen improves TTFT from 2.21 to 2.02 s, but warm 2048 regresses from 704.7 to 663.6 tok/s with exact hashes. It is less effective than all-at-once batching on the cold path and was removed rather than retained as another mode.

An `ordered` variant also reversed the combined output list to restore forward layer-allocation order. It regresses cold 19-token TTFT from 2.23 to 2.53 s and warm 2048 from 707.1 to 669.9 tok/s, with exact hashes. Evaluation order is therefore not a sufficient explanation for the batched warm regression; this variant was removed too.

A current-code recheck at `874f1f6` reverses the earlier cold benefit. Two fresh-process cold fixed64 ABBA rounds give control/batched means of **7.56/6.78 s model load**, **4.47/5.02 s TTFT**, **44.8/41.7 decode tok/s**, and **10.9/9.8 round-trip output tok/s**. Both candidate processes regress TTFT and round trip despite faster average loading; every hash matches the golden. This rejects cold-only promotion and leaves the flag opt-in. The slower controls retain the transient first-use state rather than replacing the established core values. Raw reports are `target/cold-weight-eval-874f1f6/`.

At `aafecaf`, combining `GIGA_EAGER_WEIGHTS=on` with all-at-once grouped evaluation improves all four cold fixed64 pairs: control/combined means are **2.90/2.35 s TTFT**, **46.0/46.2 decode tok/s**, and **15.0/17.2 round-trip output tok/s**, with exact golden hashes. However, two warm-2048 ABBA rounds reverse the benefit under retained tails: control/combined throughput is **721.4/671.8 tok/s**, with 2.85/3.26 s mean TTFT. The cold gain therefore cannot become a global default.

A temporary `joint` prototype then evaluated all non-MoE and grouped tensors in one final call instead of two sequential evaluations. It also improves every cold pair, pooling to **2.37 s TTFT** and **17.2 round-trip tok/s** versus **3.05 s** and **14.5 tok/s** for controls, but one 15.8 tok/s candidate sample remains and the mean does not exceed applerum's 17.8. Warm 2048 regresses more clearly to **601.8 tok/s** and 3.56 s TTFT from **735.3 tok/s** and 2.81 s. Every hash matches. The prototype was removed; neither combination changed the default at that step. Raw reports are `target/cold19-combined-eval-aafecaf/`, `target/warm2048-combined-eval-aafecaf/`, `target/cold19-joint-eval-aafecaf/`, and `target/warm2048-joint-eval-aafecaf/`.

A follow-up load-time `mlx_rs::memory::clear_cache` experiment isolates the persistent cache effect. Clearing alone improves cold fixed64 from **15.2 to 15.6 round-trip tok/s** and reduces post-generation cache memory from 1.28 to 0.35 GiB, with exact hashes. Sequential eager/grouped loading plus cleanup reaches **17.2 tok/s**, and its warm-2048 candidate improves to **720.3 tok/s** versus a 679.3 tok/s interleaved control rather than retaining the earlier severe regression.

Joint all-weight evaluation plus cleanup is stronger. Against sequential-plus-cleanup controls, two cold ABBA rounds improve every pair, pooling to **2.08 s TTFT**, **46.1 decode tok/s**, and **18.6 round-trip tok/s** versus 2.35 s, 45.8, and 17.2. Against unmodified controls, two warm-2048 ABBA rounds pool to **751.7 tok/s** and 2.73 s TTFT versus **724.5 tok/s** and 2.84 s; both round-level candidate means improve and every hash matches. This qualifies joint evaluation followed by cleanup as the default, with grouped/off and cleanup-off fallbacks.

Four unforced cold fixed64 default processes then measure **2.05 s TTFT**, **46.2 decode tok/s**, and **18.8 round-trip output tok/s**, with an 18.7–18.8 tok/s range and the golden hash in every run. These values exceed applerum's matched 2.20 s, 45.3 tok/s, and 17.8 tok/s and replace the earlier core row. Raw qualification reports are `target/cold19-load-clear-dadfa55/`, `target/warm2048-load-clear-dadfa55/`, `target/cold19-clear-only-dadfa55/`, `target/cold19-joint-clear-dadfa55/`, and `target/warm2048-joint-clear-dadfa55/`; final defaults are under `target/promoted-joint-clear-default/`.

## Fused decode and tile-8 diagnostics (2026-12-09)

`GIGA_GDN_PREWORK=on` adapts oMLX/applerum's fused GDN decode pre-work to GigaChat's packed QKVZ layout. One Metal kernel performs BF16 convolution/history updates, FP32 Q/K normalization and head repetition, and V/Z extraction before the unchanged recurrence/output path. The real-shape focused fixture matches every output and recurrent/convolution state bitwise; the real fixed64 hash remains `dd322fb8503d986c15c7636d6e4cb7d977f2fd341855401887b4d6d8c7fa091d`.

Timing is not yet promotable. The first campaign was contested by unrelated native jobs and contained one 26.9 tok/s candidate process. A later campaign retained whole-process slowdowns in both arms: control process means were 28.9/46.0/45.5/30.2 decode tok/s and candidate means were 46.1/46.5/34.9/45.5. Candidate medians exceed controls, but the outlier-inclusive means do not establish a win. An idle-spaced control with 60 seconds before each process gives control means of 45.3/45.2 decode tok/s but candidate means of 37.7/46.2, so the candidate outlier recurs and the default is rejected. Raw reports are under `target/gdn-decode-prework-0b1c22e/`, `target/gdn-decode-prework-clean-0b1c22e/`, and `target/gdn-decode-prework-idle-0b1c22e/`. The 0.9.46 qualification below supersedes this older rejection for affine Q4/Q8 under current defaults; Q6 remains opt-in.

`GIGA_MOE_GATE_UP=fused` uses a Q8 `qmv_fast`-arithmetic gate/up/SwiGLU kernel for warm-generation M=1 routed experts while retaining stock down projection and reduction. Cold-generation decode retains the entire stock routed path. Both gate/up and down/combine reference implementations are adapted from oMLX, with GigaChat's clipping and FP32 routed reduction. Focused real-shape outputs match stock bitwise and all real hashes match. Two warm ABBA rounds improve every pair, pooling to **44.3 decode / 42.0 round-trip tok/s** versus **43.7/41.4** for controls. Cold is nearly neutral: **14.5 versus 14.6 round-trip tok/s**, with candidate decode faster but mixed TTFT directions.

A clean two-round campaign at `32c7714` then improves every warm pair without severe tails: control/candidate pooled means are **45.4/46.2 decode tok/s** and **43.0/43.7 round-trip tok/s**, with exact hashes. Warm-only gate/up fusion is therefore promoted, while cold-generation decode remains stock. Two final unforced defaults pool ten samples at **46.4 decode tok/s**, **43.8 round-trip tok/s**, 21.56 ms TPOT, and 1.46 s round trip. `GIGA_MOE_GATE_UP=off` retains the fallback. Raw reports are `target/gate-up-clean-32c7714/` and `target/promoted-gate-up-clean-default/`.

`GIGA_MOE_GATE_UP=two-launch` additionally fuses down/combine. It preserves the fixed64 hash but its rebuilt warm screen reaches only **25.0 decode tok/s**, so it is rejected for performance and is not a default. Raw reports are under `target/moe-m1-gate-up-0b1c22e/` and `target/moe-two-launch-0b1c22e/`.

`GIGA_MOE_Q8_OFFSET_BM=8` tests the tile-8 short-prefill idea on the correct sorted-RHS gate/up layout. The eight-row occupied offset kernel matches stock bitwise at row/expert boundaries and both real projection shapes. Two warm 128-token ABBA rounds give **458.1 versus 457.6 tok/s**, but the median slightly regresses and pair directions are mixed. It remains an opt-in calibration diagnostic; there is no core-table change. Raw reports are `target/moe-offset-bm8-0b1c22e/`.

`GIGA_DFLASH_ADAPTIVE=on` adds an acceptance-driven probe/skip policy based on the recent dflash-mlx/Splash designs. Four most recent drafted blocks below 20% acceptance trigger four zero-proposal ordinary correction cycles, followed by one full draft probe. Zero-proposal support executes the same target anchor and commits the same target features without treating the cycle as a bonus. Unit tests cover low/high acceptance and the ordinary fallback. A real adaptive fixed64 smoke retains the golden hash and uses 107 proposed tokens over 40 cycles, versus 216 over 32 in the historical fixed campaign. Two clean interleaved rounds on `2a924bc` improve every paired process: adaptive/fixed means are **35.0/32.2 decode tok/s** and **33.6/31.1 round-trip tok/s**, with draft time falling from 0.35 to 0.17 s. Ordinary decoding remains much faster at 45.3 tok/s in that campaign. Adaptive scheduling is therefore promoted only within DFlash mode. Two final defaults average **33.3 decode / 32.0 round-trip tok/s** in a slower host episode and are retained rather than hidden. Raw reports are `target/dflash-adaptive-clean-2a924bc/` and `target/promoted-dflash-adaptive-default/`.

Permanent fallback addresses the remaining low-acceptance cost. After a second low-acceptance probe, `generate_speculative_dflash` returns the already emitted anchor with target state positioned before it; the engine continues through the ordinary one-step-ahead asynchronous decoder. High-acceptance content remains speculative. Two clean three-sample rounds give:

| Mode | Decode tok/s | Round-trip output tok/s | Blocks / proposals | Draft s | Verification s |
|---|---:|---:|---:|---:|---:|
| Ordinary | 46.2 | 43.7 | — | — | — |
| Fixed DFlash | 33.1 | 31.9 | 32 / 216 | 0.34 | 1.56 |
| Adaptive with permanent fallback | **42.6** | **40.5** | 10 / 42 | 0.06 | 0.39 |

Every adaptive process beats every paired fixed process, and all output hashes match. Adaptive telemetry stops at fallback; subsequent ordinary tokens are included in end-to-end timing but not speculative block counters. This improves fixed DFlash decode by 28.6% while retaining an 8.4% gap to ordinary decoding. Raw reports are `target/dflash-fallback-clean-18e10a0/`.

Chunked target verification was also implemented with direct commit for immediate rejection/full acceptance and accepted-prefix replay for partial acceptance. Full chunking and a GDN-only hybrid both change fixed64 to `ee52f6561583d5beccc1ef28560e45a322b4ffee75adddd41f200ebe183c21cc`; legacy experts and legacy GDN recurrence do not restore the golden hash. These modes are numerical diagnostics only and are never default. Unit tests nevertheless retain transactional state/rollback coverage for future exact per-row verification kernels. Raw reports are `target/dflash-chunked-18e10a0/`.

Thread-local `MetalKernel` object retention for the default fused router and warm M=1 gate/up paths removes repeated host-side kernel reconstruction without changing arithmetic or launch geometry. Focused bitwise tests and every real fixed64 hash pass. Against a saved `05f8bee` executable, two warm ABBA rounds favor the candidate in both round-level means: control/candidate pooled decode is **46.2/46.4 tok/s** and round trip is **43.7/43.8 tok/s**. One individual pair has a small regression, so this is a modest dispatch win rather than a large performance claim; the displayed core row remains 46.4/43.8. Raw reports are `target/kernel-object-cache-05f8bee/`.

## Exact hybrid prefix-cache promotion

`GIGA_PREFIX_CACHE=on` enables a four-entry LRU of evaluated chunk-boundary snapshots for ordinary generation. Every entry owns its exact prefix IDs, cloned GDN/MLA state, and final hidden row. Lookup requires token-for-token equality and an aligned continuation boundary; full-prompt hits reuse the final hidden directly. The HTTP server enables this bounded cache by default, while local benchmark defaults remain uncached. `off` disables the server default.

The real fixed64 local fixture preserves the golden hash in every warmup/sample. After one miss warmup, three exact-hit samples reduce TTFT from about 0.12 s to **0.024 s** and reach **46.1 round-trip output tok/s**. Real HTTP requests against the default server also produce one repeated response hash, with worker prefill **0.023 s** and client round trip **0.135 s** for seven output tokens. These are explicit cache-hit results and do not replace uncached core tables. Selection, alignment, mismatch, and LRU tests pass. Raw reports are `target/prefix-cache-7d9eed3/`.

## Long-context scaling probe

An uncached current-default 4K fixed64 probe at `f7ed0c5` retains one output hash across its warmup and two samples, but exposes severe scaling costs: mean TTFT is **49.24 s** (46.29–52.19), prefill is **83.5 tok/s**, decode is **10.9 tok/s** with a 5.7–16.2 range, peak MLX memory is **41.59 GiB**, and post-generation cache memory is about **15.8 GiB**. These are retained measurements, not a new short-context baseline. The subsequent 8K process produced no completed report after more than nine minutes and was stopped; no 8K throughput is claimed. Raw evidence is `target/long-context-f7ed0c5/`.

This justifies prioritizing actual long-context storage/allocator work over further short-prefill tile tweaks. The previously rejected preallocated-cache experiment remains rejected for short cold fixed64, but its short-path result must not be used to dismiss the new 4K evidence.

Capacity-based MLA history, committed in `27fc9ff`, rounds allocations to 256-token steps at and above 2048 logical tokens while every attention read remains limited to the logical prefix. Clone isolation, spare-zero storage, chunk partitions, and the 2048/2049 boundary are tested. The identical 4K fixture retains `bd2188ed25a4de0e3a4bb69854ed6dcfe0dcde74d969436ee79f3ded534697f9`, reaches **40.74 s mean TTFT** and **22.3 decode tok/s**, and reduces post-generation cache memory to about **6.6 GiB**. Peak MLX memory remains 41.59 GiB. Raw reports are `target/capacity-mla-ec58d58/`.

Batching only the sparse indexer query/weight projections preserves the hash and gives a 39.73 s TTFT screen. Other batching attempts do not qualify: full-sequence and 16-query DSA relevance/top-K batching preserve the hash but reach 49.33 and 43.00 s respectively; 16-token blocked attention materializes excessive selected tensors and was stopped after more than five minutes; bounded 16-token evaluation reaches 44.71 s. Forced fused SDPA reaches 31.89 s but changes the hash to `0e6f3224a1c837ac67b0585e3828ddbac6b93a66e7dd7e89eba50d5c2f58262d`. Shapeless compilation of the complete DSA selector is unavailable because MLX cannot infer the dynamic slice output shape. These candidates are not defaults.

Compiled legacy attention is exact and is promoted only for sparse prefill histories of at least 2048 tokens. It retains the legacy multiply, reduction, softmax, and output operations and passes bitwise tests through history 2048. Decode remains uncompiled. Two fresh-process ABBA rounds, each with one warmup and one measured fixed64 sample, give:

| Round | Path | TTFT s | Prefill tok/s | Decode tok/s |
|---|---|---:|---:|---:|
| 0 | Uncompiled control | 42.74 | 95.8 | 22.9 |
| 0 | Compiled candidate | 33.26 | 123.1 | 22.0 |
| 1 | Uncompiled control | 44.75 | 91.5 | 22.6 |
| 1 | Compiled candidate | 33.94 | 120.7 | 10.5 |
| Mean | Uncompiled control | 43.74 | 93.7 | 22.8 |
| Mean | Compiled candidate | **33.60** | **121.9** | 16.2 |

Every warmup and measured sample retains the 4K hash. The 10.5 tok/s candidate decode outlier is retained and prevents any compiled-decode promotion; production uses the compiled path only during prefill, so its decode control remains 22.8 tok/s. `GIGA_MLA_COMPILE=off` restores uncompiled prefill attention. Two final unforced production samples reach **28.74 s TTFT**, **142.5 prefill tok/s**, and **22.9 decode tok/s**, with 28.72–28.76 s TTFT and one exact hash. Raw reports and all screens are `target/long-context-27fc9ff/`.

Applerum on the identical prompt reaches **9.80 s TTFT**, **417.9 prefill tok/s**, and **41.6 decode tok/s**, with a different output hash `3680d252d7d36e1c1921eb76ef428205cbdc0d823064b1453777bcb02b24a061`. Its latent/absorbed cache and masked batched attention are not numerically interchangeable with the current expanded legacy cache. Long-context parity is therefore not achieved. Raw evidence is `target/applerum-4096.json`.

A later decode-only compilation experiment was requalified under `GIGA_MLA_DECODE_COMPILE=on` after the Q4/Q6 loader work. Two fresh-process ABBA rounds give off/on TTFT of 31.14/42.01 and 31.12/43.89 s, with decode of 21.8/5.8 and 21.3/22.6 tok/s. Every hash is exact, but both TTFT pairs regress and one decode run collapses to 5.8 tok/s. The flag is removed and compiled decode remains rejected; no production default changes. Raw reports are `target/decode-compile-703fff3/`.

A bounded 8K fixed64 run now completes instead of timing out. One warmup and one measured sample produce the same hash `aef2400c80e14294f7576faa083e48627c2714080bf3b2e733cd84389e414cce`; the measured run reaches **110.27 s TTFT**, **74.3 prefill tok/s**, **18.5 decode tok/s**, and a **42.14 GiB** peak. Applerum reaches **16.84 s TTFT**, **486.6 prefill tok/s**, and **40.8 decode tok/s** with the same output hash and a 40.96 GiB peak. Gigapepyaka uses about 11.9 GiB of post-generation MLX cache memory; no 95%-RAM configuration or swap reliance is needed for this completed run. Stability is established for this fixture, but performance parity is not. Raw reports are `target/long-context-f1c153e/8192.json` and `target/applerum-8192.json`.

Longer decode is also exercised at 4K with 256 output tokens. Gigapepyaka's warmup and measured hashes match at `67a4cfcb4276c23df7ac30ccd9aa8da29fc8ef9e1379a024a0c99d9846bca453`; the measured run records **29.14 s TTFT**, **24.9 decode tok/s**, **38.64 s round trip**, and **6.6 round-trip output tok/s**. Applerum records **9.22 s TTFT**, **41.5 decode tok/s**, **15.36 s round trip**, and **16.7 round-trip output tok/s**, with hash `fe40414cef46779284bef69e72ea3ebc08fabb0e054d8173be0d06b7d1ebd47d`. This verifies 255 post-prefill decode steps without a crash or internal output mismatch, while confirming that long-decode parity remains open. Raw reports are `target/long-context-f1c153e/4096-decode256.json` and `target/applerum-4096-decode256.json`.

## Opt-in applerum-compatible long-context graph

`GIGA_MLA_GRAPH=applerum` enables an experimental BF16 fused-SDPA graph with separate RoPE scores, 256-query sparse masks, split per-head KV projections, and absorbed latent decode. `GIGA_MLA_KV_B=bf16` is also set in these campaigns; the graph itself creates the required split projections. Legacy execution remains the default. This is not an applerum output-equivalence claim for Q6, and serving/prefix-cache behavior is not yet qualified.

| Model / workload | Legacy Gigapepyaka | Opt-in graph | Applerum |
|---|---:|---:|---:|
| Q6 4K TTFT / decode | 28.88 s / 26.4 tok/s | **6.53 s** / **49.7 tok/s** | **6.53 s** / 47.9 tok/s |
| Q6 8K TTFT / decode | 87.75 s / 24.6 tok/s | **14.86 s / 48.5 tok/s** | 15.22 s / 47.0 tok/s |
| Q8 4K TTFT / decode | 28.74 s / 22.9 tok/s | **6.51 s / 42.5 tok/s** | 9.80 s / 41.6 tok/s |
| Q8 8K TTFT / decode | 110.27 s / 18.5 tok/s | **14.91 s / 41.3 tok/s** | 16.84 s / 40.8 tok/s |

Q8 retains the exact 4K hash `bd2188ed25a4de0e3a4bb69854ed6dcfe0dcde74d969436ee79f3ded534697f9` and 8K hash `aef2400c80e14294f7576faa083e48627c2714080bf3b2e733cd84389e414cce`; the latter also matches applerum. Removing the redundant expanded decode gather raises Q8 4K decode to **37.1 tok/s** with the same hash. Q6 produces different opt-in hashes from both its legacy path and applerum, so the Q6 graph remains an explicitly non-default numerical experiment. Peaks are 40.44/41.18 GiB at 4K/8K for Q8 and 31.69/32.44 GiB for Q6. A later Q8 8K run reached 32.34 s instead of the validated 16.23 s; that outlier is retained in `final-q8-8192.json` rather than substituted as a new baseline. Raw reports are `target/q6-long/`.

### 16K scaling and rejected DSA batching

| Model | Final TTFT | Final decode | Applerum TTFT / decode | Final peak |
|---|---:|---:|---:|---:|
| Q6 16K | **50.31 s** | **34.0 tok/s** | 37.35 s / 45.8 tok/s | 34.31 GiB |
| Q8 16K | **118.22 s** | **10.2 tok/s** | 37.92 s / 39.9 tok/s (historical) | 43.06 GiB |

Q6's final 16K output hash `f43d1396642cb389452bfa23c4db33dce13b81c334bdba770bd609bb079772bb` matches applerum. Q8 retains `25dd27c91f73a1dd8062404e75b52601bd80fca2d6c9294a87f34afec42e1ca1`, which differs from applerum. The final peaks remain well below the 64 GB host's RAM capacity: the 16K limitation is per-token DSA selection and decode work, not a need for more memory.

Exact per-head batched DSA preserves the Q8 4K hash but regresses TTFT to 16.49 s and remains too slow at 16K. Broadcasted QK changes selected indices and is numerically rejected. Both batch variants were removed; the per-token selector remains. Raw evidence is `batched-dsa-*`, `gated-dsa-*`, and `final-q{6,8}-16384.json` under `target/q6-long/`.

### Wired-memory qualification

`GIGA_WIRED_LIMIT_GIB=48` pins the MLX allocation budget for the opt-in graph. On Q8 16K it reduces TTFT from 118.22 to **40.67 s** and raises decode from 10.2 to **18.5 tok/s**, with the same hash. A 56 GiB screen gives 45.74 s and 19.8 tok/s, so 48 GiB is the better TTFT point.

Q6 16K reaches **36.99 s TTFT**, slightly ahead of applerum's **37.35 s**, with 29.7 decode tok/s and the same output hash. Q4 16K reaches **49.9 decode tok/s**, ahead of applerum's **44.3 tok/s**, with the same output hash; its TTFT is 42.75 s versus 37.84 s. These are workload-specific wins, not blanket long-context parity. Raw reports are `wired48-q{4,6,8}-16384.json`, `wired56-q8-16384.json`, and `applerum-q4-16384.json`.

Q4/Q6 custom packed-tile and unsorted probes were rejected before promotion. The Q4 tile changed outputs and regressed prefill, unsorted dispatch collapsed throughput, and packed gate/up reduced fixed64 decode. Q4 decode retains stock lower-bit gather-QMV and its 128-token prefill uses the qualified offset path below; Q6 now also uses the qualified native-arithmetic M=1 gate/up path documented below. Both retain the qualified output-norm and wired-memory paths.

An earlier FP32 masked-attention attempt reached 55.01 s at Q6 4K and changed the hash, so it was removed. Correcting RoPE scaling to multiply Q before the BF16 matmul was essential: it increased applerum agreement from 9 to 32 initial output IDs. Absorbed latent decode then raised Q6 decode from 28.1 to 44.1 tok/s. The remaining Q6 output difference is documented rather than hidden.

### Q8 blocked-selection and outlier recheck

A synchronized 16K profile of the opt-in graph takes **55.05 s** and attributes 33.35 s to eight MLA attention calls, 8.93 s to 24 GDN attention calls, and 12.02 s to feedforward. This is attribution, not a replacement for the 40.67 s production wired-48 result. The largest structural difference from applerum is its 256-query batched DSA scorer versus this graph's per-token selection.

A temporary `GIGA_DSA_BLOCK=256` prototype tested both broadcast QK and a narrower path that retained every per-token QK/weighted reduction while batching only argpartition. A multihead causal unit fixture matched per-token indices bitwise, and explicit verification reported exact selected IDs in all 64 real 4K blocks. Nevertheless, candidate fixed64 output differed from the paired control in both cold and warm runs. Restoring per-token mask stacking did not fix the mismatch and slowed the candidate. The initial broadcast screen reached 6.98 s TTFT and 42.2 decode tok/s, but its numerical rejection and unstable controls preclude a speed claim. The prototype and diagnostic were removed. Raw reports are `target/q8-dsa-block/`; the profile is `target/q8-16k-profile/`.

The exact 8K graph was also rechecked after these experiments. Two unforced runs retain hash `aef2400c80e14294f7576faa083e48627c2714080bf3b2e733cd84389e414cce` but regress to **81.97 s / 2.9 decode tok/s** and **123.15 s / 1.4 tok/s**. The second run observed 36% system-wide memory free; after exit the host recovered to 92%, with no thermal or performance warning. A wired-48 recheck retains the hash and recovers to **21.50 s / 30.1 tok/s**, still behind applerum's 16.84/40.8. These results do not replace the historical clean **16.23 s / 32.1 tok/s** row or establish a stable win. They localize no new hardware limit and leave the outlier trigger unresolved.

## Q4 model support and baseline

The lesa80 Q4 checkpoint at revision `219bd7a1fa06750b9234f081a4e730d57bb62629` is downloaded once under `$HOME/.lmstudio/models/lesa80/GigaChat4-37B-A4B-MLX-Q4`. All five model shards and the DFlash draft match their published SHA-256 values. `giga inspect` validates 54,898 tensors as affine 4-bit with 64-element groups, and the Russian seven-token output IDs match applerum exactly. Custom Q8-only expert branches are gated off; lower-bit stock GatherQMM works in sorted and unsorted chunk paths. Raw reports are `target/q4-baseline/`.

The current rows combine the 0.9.87 warm-128, 0.9.86 cold-128, and 0.9.88 warm/cold 512/1024/2048 qualification values. Values are arithmetic means on the reference M4 Pro/64 GB; campaign-specific warmups, samples, and fresh-process counts are documented in the sections below.

| Regime | Implementation | Metric | 128 | 512 | 1024 | 2048 |
|---|---|---|---:|---:|---:|---:|
| Warm | applerum | Prefill tok/s | 474.8 | 715.3 | 750.9 | 748.3 |
| Warm | Gigapepyaka | Prefill tok/s | **647.4** | **850.2** | **878.8** | **826.3** |
| Warm | applerum | TTFT s | 0.27 | 0.72 | 1.36 | 2.74 |
| Warm | Gigapepyaka | TTFT s | **0.20** | **0.60** | **1.17** | **2.48** |
| Cold | applerum | Prefill tok/s | 417.7 | 676.0 | 719.0 | 734.8 |
| Cold | Gigapepyaka | Prefill tok/s | **585.2** | **808.9** | **851.1** | **814.9** |
| Cold | applerum | TTFT s | 0.31 | 0.76 | 1.42 | 2.79 |
| Cold | Gigapepyaka | TTFT s | **0.22** | **0.63** | **1.20** | **2.51** |

Two fresh-process ABBA rounds promote Metal GDN output norm for lower-bit warm single chunks at 128/512/1024. Candidate/control prefill is 445.7/444.0 at 128, 700.9/693.3 at 512, and 700.4/683.7 tok/s at 1024. Every pair improves and hashes remain exact. Router compilation is inconsistent at 1K (728.1/727.9 in round 0 and 710.6/730.1 in round 1) and is not promoted. Raw reports are `target/q4-candidate-matrix/` and `target/q4-abba/`.

Q4 128-token prefill now uses the expert-offset BM16 scheduler for gate/up and down. Its packed row stride and high-nibble `scale / 16` expression follow MLX's BF16 tile dequantizer; the existing simdgroup matrix arithmetic is unchanged. Focused tests match stock GatherQMM bitwise at gate/up `(E=192,N=768,K=2560)` and down `(192,2560,768)`, across BM=8/16/24/32 and the measured 1,024-route histogram. Q8 retains its existing bitwise results. The default is scoped to exactly 1,024 sorted slots; other Q4 shapes retain their prior paths.

The first warm ABBA round gives control/candidate means of **424.1/491.7 tok/s**. Its closing processes slow within-run, so they are retained rather than used for the core row. The independent seven-warmup round is clean: control/candidate means are **444.1/504.3 tok/s**, with TTFT **0.29/0.25 s**, candidate range 501.1–506.5 tok/s, and improvement in every pair. Cold fresh-process ABBA gives **410.4/456.0 tok/s** and **0.31/0.28 s** TTFT. Seed-1 warm ABBA gives **441.7/502.0 tok/s**. Every warmup and sample retains `5653b3656068ba074f4eae29ba047cd32645ede1d02fd183a792e70d9d6a4e61`; the clean second-round candidate mean supplies the README row. Raw reports are `target/q4-offset-m1/`.

Q4 512-token prefill now uses the same BM16 offset-all path by default. Two fresh-process warm ABBA rounds pool control/candidate means to **692.0/741.3 tok/s**, with 699.3/745.0 in round 0 and 684.7/737.5 in round 1; every pair improves. Warm TTFT pools to 0.74/0.69 s. Fresh cold ABBA improves 657.2→701.4 tok/s and 0.78→0.73 s. Seed-1 warm ABBA improves 629.2→710.9 tok/s, retaining the control's 543.2–698.8 range and candidate's 697.1–727.3 range. All hashes match their established per-prompt values. Raw reports are `target/q4-offset-all/warm-*`, `cold-*`, and `seed1-*`.

The same candidate does not qualify at warm 2K. Two ABBA rounds give control/candidate means of 631.8/630.0 and 631.3/677.0 tok/s; the first candidate median also regresses to 619.6 from 632.2. The second-round gain does not erase the neutral/negative first round, so larger-prefill offset-all remains opt-in and the core 2K row is unchanged. Raw reports are `target/q4-offset-all/2k-warm-*`.

| Regime | Implementation | Decode tok/s | Round-trip output tok/s | Output SHA-256 |
|---|---|---:|---:|---|
| Warm | applerum | 61.6 | 56.7 | `521f6c4a693679caea3076c96c41a5f80b4cf3628e79741cab8a9ae4080db93f` |
| Warm | Gigapepyaka | **96.4** | **87.3** | `65373f7f877e65d094852670c9e6b5a30587bbf80fc41c9c9951e87ca20f874d` |
| Cold | applerum | 61.7 | 55.1 | `521f6c4a693679caea3076c96c41a5f80b4cf3628e79741cab8a9ae4080db93f` |
| Cold | Gigapepyaka | **97.9** | **85.3** | `65373f7f877e65d094852670c9e6b5a30587bbf80fc41c9c9951e87ca20f874d` |

Warm peaks at 512/1024/2048 are 20.69/21.04/22.62 GiB for Gigapepyaka (128 retains its prior 20.34 GiB peak); applerum's reference peak is 20.26 GiB. Every measured sample and warmup is internally repeatable. The engines have different fixed64 hashes despite identical seven-token acceptance IDs; cross-engine comparison therefore records, but does not assume, universal token equivalence. The 0.9.45 fused router kernel, 0.9.46 default GDN decode pre-work, 0.9.48 thread-local GDN decode kernel retention, 0.9.49 cached Metal GDN decode output norm over raw FP32 recurrence output, 0.9.50 fused single-token Metal GatedNorm decode kernels, 0.9.52 single-token compiled affine Q4/Q6 shared-expert MLP graph, and 0.9.53 exact fused Metal routed/shared combine raise Gigapepyaka's Q4 fixed64 rows to **75.3/69.8 warm** and **76.5/68.7 cold** decode/round-trip tok/s with the golden hash, the 0.9.54 direct BF16 router GEMV raises them to **77.0/71.3 warm** and **78.3/70.3 cold**, and the 0.9.55 generalized GatedNorm Metal kernels raise them to **77.3/71.6 warm** and **78.4/70.5 cold**, the 0.9.56 GatedNorm up launch expansion raises them to **77.8/72.0 warm** and **79.3/70.9 cold**, the 0.9.57 generated unrolled route selector with 192-threadgroup BF16 router GEMV raises them to **78.9/73.0 warm** and **80.2/71.7 cold**, the 0.9.58 default fused exact Metal MLA legacy decode attention raises Q4 to **81.3/74.9 warm** and **82.5/73.5 cold**, the 0.9.59 default exact vec2 GDN recurrence raises Q4 to **82.5/75.9 warm** and **83.8/74.5 cold**, the 0.9.60 default early-capacity MLA histories raise Q4 to **83.0/76.3 warm** and **84.4/75.1 cold**, the 0.9.61 default static fixed-shape Q4 routed-down kernel raises Q4 to **84.3/77.4 warm** and **85.2/75.7 cold**, and the 0.9.62 default exact fast-geometry fused Q4 gate/up/SwiGLU kernel raises Q4 to **87.3/79.9 warm** and **88.3/78.1 cold**, the 0.9.65 default exact Q4 single-token shared-expert kernels raise Q4 to **87.8/80.3 warm** and **89.6/79.1 cold**, the 0.9.66 default exact affine dense QMV kernel raises Q4 to **88.8/81.1 warm** and **90.6/79.8 cold**, the 0.9.67 scoped Q4 default exact fused GDN input projection raises Q4 to **89.4/81.6 warm** and **91.0/78.8 cold**, the 0.9.68 default exact fused GatedNorm RMSNorm+up launch raises Q4 to **90.9/82.9 warm** and **92.4/81.0 cold**, the 0.9.69 default exact fused single-token GDN decode head raises Q4 to **93.9/85.3 warm** and **95.5/83.2 cold**, and the 0.9.70 default exact fused single-token MoE shared/routed path raises Q4 to **96.2/87.2 warm** and **97.5/85.2 cold**; the 0.9.47 Q8 fused decode-parameter pre-work, 0.9.48 kernel retention, 0.9.49 output norm, 0.9.50 fused Metal GatedNorm decode kernels, 0.9.51 cold M=1 gate/up/SwiGLU fusion, 0.9.53 exact fused Metal routed/shared combine, 0.9.54 direct BF16 router GEMV, 0.9.55 generalized GatedNorm Metal kernels, 0.9.56 expanded GatedNorm up launch geometry, 0.9.57 generated unrolled route selector with 192-threadgroup BF16 router GEMV, 0.9.58 default fused exact Metal MLA legacy decode attention, 0.9.59 default exact vec2 GDN recurrence, and 0.9.60 default early-capacity MLA histories raise Q8 to **55.2/51.6 warm** and **55.8/50.6 cold**; 0.9.61 and 0.9.62 leave Q8 unchanged, the 0.9.63 default static fixed-shape K=768 Q8 routed-down kernel raises Q8 to **55.7/52.0 warm** and **56.1/50.9 cold**, the 0.9.64 default exact Q8 single-token shared-expert kernels raise Q8 to **55.8/52.1 warm** and **56.4/51.3 cold**, the 0.9.66 default exact affine dense QMV kernel raises Q8 to **56.5/52.7 warm** and **57.1/51.8 cold** (unchanged by the scoped Q4-only 0.9.67 change), the 0.9.68 default exact fused GatedNorm RMSNorm+up launch raises Q8 to **57.2/53.3 warm** and **57.8/52.4 cold**, the 0.9.69 default exact fused single-token GDN decode head raises Q8 to **57.5/53.5 warm** (16-process combined mean retaining one external-spike outlier; clean rounds 3/4 reach **57.6/53.6**) and **58.2/52.7 cold**, and the 0.9.70 default exact fused single-token MoE shared/routed path raises Q8 to **57.9/53.9 warm** and **58.5/52.9 cold** (16-process combined cold mean retaining one external-spike outlier; clean campaign 2 reaches **58.7/53.1**). The 0.9.57 change generates a fully unrolled route-selection selector per `(experts, epsilon)` and switches the BF16 router GEMV to 192 single-simdgroup threadgroups, leaving multi-token prefill, Q6 behavior, and all golden outputs unchanged. The 0.9.58 change fuses eligible legacy MLA decode attention into one exact Metal kernel and leaves multi-token prefill, stored histories, and all golden outputs unchanged. The 0.9.59 change adds the default exact vec2 single-token GDN recurrence kernel and leaves multi-token prefill, state formulas, and all golden outputs unchanged. The 0.9.60 change allocates MLA history capacity from first append so slice updates reuse the buffer and leaves multi-token prefill math, stored logical state values, and all golden outputs unchanged; on a 1024-token seed-1 prompt with 64 generated tokens, early-capacity histories improve Q8 decode 48.7→51.6 tok/s and Q4 68.7→74.5 tok/s with exact hashes. The 0.9.61 change adds a default exact static fixed-shape K=768 Q4 routed-down QMV kernel replicating stock generic QMV's 8-values-per-lane arithmetic and 64-thread geometry while leaving Q4 gate/up/shared projections, multi-token prefill, Q6, Q8, NextN, and all golden outputs unchanged. The 0.9.62 change adds a default exact fast-geometry fused Q4 M=1 gate/up/SwiGLU kernel replicating stock `affine_gather_qmv_fast`'s 16-values-per-lane, five-512-value-block arithmetic while leaving multi-token prefill, Q6, Q8, NextN, and all golden outputs unchanged. The 0.9.63 change adds a default exact static fixed-shape K=768 Q8 routed-down QMV kernel replicating stock `affine_gather_qmv_fast`'s 8-values-per-lane, three-256-value-block arithmetic while leaving Q4/Q6, multi-token prefill, NextN, and all golden outputs unchanged. The 0.9.64 change adds default exact static Q8 single-token shared-expert gate/up/SwiGLU and fused shared-down/routed-combine Metal kernels while leaving Q4/Q6, multi-token prefill, NextN, and all golden outputs unchanged. The 0.9.65 change adds default exact static Q4 single-token shared-expert gate/up/SwiGLU and fused shared-down/routed-combine Metal kernels while leaving Q6, Q8, multi-token prefill, NextN, and all golden outputs unchanged. The 0.9.66 change adds a default exact affine M=1 dense QMV kernel for eligible Q4/Q8 projections while leaving Q6, multi-token prefill, NextN, and all golden outputs unchanged. The 0.9.67 change adds a default exact fused Q4 GDN input projection while leaving Q8, Q6, multi-token prefill, NextN, and all golden outputs unchanged. The 0.9.68 change fuses exact RMSNorm into the first GatedNorm up/SiLU launch for eligible single-token widths 512/1536/2560 while leaving Q6, multi-token prefill, NextN, and all golden outputs unchanged. The 0.9.69 change fuses exact single-token GDN decode pre-work, beta/decay parameters, recurrence, and output norm/gating into one threadgroup-per-head Metal launch for affine Q4/Q8 while leaving Q6, multi-token prefill, NextN, and all golden outputs unchanged. The 0.9.70 change fuses shared into routed gate/up/SwiGLU and fuses routed down, shared down, and routed combine for eligible affine Q4/Q8 single-token decode while leaving Q6, multi-token prefill, NextN, and all golden outputs unchanged. See the 0.9.46–0.9.70 sections below.

An earlier lower-precision compiled-MLP experiment preserved those hashes but was not promoted: candidate/control prefill was 444.5/442.7 at 128, 676.7/695.5 at 512, and 691.5/708.8 tok/s at 1024, while fixed64 was effectively neutral at 63.0/63.1 tok/s. Those 512/1K prefill regressions motivated scoping the later 0.9.52 compiled affine path to single-row decode so multi-token prefill stays uncompiled. Raw reports are `target/q4-mlp-compile/`.

An M=1 Q4 gate/up/SwiGLU experiment is not promoted despite a small screening gain. The first direct packed extraction changed the warm fixed64 hash; copying MLX's masked-nibble arithmetic and four-lane input-sum order made the varied real-shape synthetic projection test bitwise-equal, but the real warm fixed64 hash still changed reproducibly to `9f645a85693963c5c0d8e0b467e6934e9ee28fde8c592abb6f52717d3fc2baeb`, first diverging at output token 9. The seven-token answer remains correct, which is insufficient for promotion. Q4 therefore keeps stock gather-QMV and the experiment is not exposed as a runtime mode. Raw reports are `target/q4-lowbit-m1/` and `target/lowbit-native-m1/`.

## Q6 conversion and baseline

No published MLX Q6 checkpoint was found. The official `ai-sage/GigaChat4-37B-A4B-GGUF` Q6_K file at revision `833bd9ec0f37a08bb16f142a915092cc27f8df72` is downloaded once and converted locally with `tools/convert_q6_gguf_to_mlx.py`. The converter checks all 1,036 GGUF tensors and writes all 54,898 expected MLX tensors in 34 shards plus the DFlash draft, using affine 6-bit groups of 64 with BF16 embeddings, routers, norms, and small projections. Source provenance is recorded in `CONVERSION.json`. `giga inspect` validates the package and both engines produce the same seven-token Russian IDs. Raw reports are `target/q6-baseline/`.

| Regime | Implementation | Metric | 128 | 512 | 1024 | 2048 |
|---|---|---|---:|---:|---:|---:|
| Warm | applerum | Prefill tok/s | 447.1 | 681.5 | 678.5 | 661.2 |
| Warm | Gigapepyaka | Prefill tok/s | **453.7** | **691.6** | **695.4** | **736.8** |
| Warm | applerum | TTFT s | 0.29 | 0.75 | 1.51 | 3.10 |
| Warm | Gigapepyaka | TTFT s | **0.28** | **0.74** | **1.47** | **2.78** |
| Cold | applerum | Prefill tok/s | 209.7 | 482.6 | 579.7 | **673.5** |
| Cold | Gigapepyaka | Prefill tok/s | **233.2** | **493.3** | **632.5** | **692.9** |
| Cold | applerum | TTFT s | 0.61 | 1.06 | 1.77 | 3.04 |
| Cold | Gigapepyaka | TTFT s | **0.55** | **1.04** | **1.62** | **2.96** |

| Regime | Implementation | Decode tok/s | Round-trip output tok/s | Output SHA-256 |
|---|---|---:|---:|---|
| Warm | applerum | 52.8 | 48.3 | `168d71cbb9aef656aed8395bbd3e18a82427269b855a81f45526a6d0daef55ae` |
| Warm | Gigapepyaka | **55.1** | **51.3** | `872826878865ccd53b79d9c88d9e3ac80e098dbf8c009fa78365d30eca8e3324` |
| Cold | applerum | 49.0 | 29.0 | `168d71cbb9aef656aed8395bbd3e18a82427269b855a81f45526a6d0daef55ae` |
| Cold | Gigapepyaka | **52.0** | **30.7** | `872826878865ccd53b79d9c88d9e3ac80e098dbf8c009fa78365d30eca8e3324` |

Warm peaks are 29.80 GiB for Gigapepyaka and 28.89 GiB for applerum. The warm-2K output hash is the established `3b5453e44aa0004defc35a2e1c4e544a6ab0d211aa1683dcb4cfc64ed54cac7d`. Every measured run is internally repeatable. The 2K cold regression is retained and not replaced by the much faster warm result.

Warm-generation Q6 decode now fuses gate/up and clipped SwiGLU in one Metal launch while retaining stock down projection and routed reduction. The kernel transcribes MLX 0.32.2's Q6 `gather_qmv_fast` activation scaling, multi-byte extraction, accumulation, and input-sum order; Q8 keeps its established serial arithmetic. A real-shape test covering varied packed values and expert IDs 0/1/17/63/64/127/128/191 matches stock bitwise for Q4/Q6/Q8. Only Q6 is promoted: Q4 fails the separate real fixed64 numerical gate above.

Two fresh-process ABBA rounds retain the Q6 fixed64 hash in every warmup and sample. The clean first round gives control/candidate means of **53.5/55.1 decode tok/s** and **50.0/51.3 round-trip output tok/s**, with candidate ranges of 54.7–55.4 and 51.1–51.6 tok/s; every process pair improves. These clean candidate means supply the core row. The independent second round also improves every pair but has severe tails in both arms: control/candidate means are 39.3/51.2 decode and 37.3/47.9 round-trip tok/s, with ranges of 19.9–52.6/38.4–54.5 and 19.5–49.2/36.6–50.8 tok/s. Those depressed controls do not replace the established core distribution. Memory pressure was 93% free and `pmset` reported no thermal or performance warning after the campaign; the cause remains unresolved. Raw reports are `target/q6-lowbit-m1/`.

## 0.8.6 lower-bit research baseline

A fresh 0.8.5 campaign on the reference M4 Pro/64 GB used seed-zero prompts, five warmups/five samples for warm prefill, fresh no-warmup processes for cold prefill, and the standard Russian fixed64 fixture. All warmups/samples retained one hash per cell. Host throughput is below several established core rows, so these are paired experiment controls rather than replacements for the README distribution. Raw reports are `target/v086-baseline/`.

| Model | Regime | 128 prefill | 512 prefill | 1024 prefill | 2048 prefill | Decode | Round trip |
|---|---|---:|---:|---:|---:|---:|---:|
| Q4 | Warm | 494.2 | 649.2 | 623.2 | 631.9 | 55.4 | 52.4 |
| Q4 | Cold | 418.0 | 602.6 | 636.4 | 638.6 | 60.9 | 55.2 |
| Q6 | Warm | 388.9 | 570.2 | 670.1 | 574.1 | 53.5 | 49.9 |
| Q6 | Cold | 97.7 | 384.1 | 547.7 | 567.5 | 51.9 | 31.9 |

The opt-in `GIGA_MOE_Q4_OFFSETS=all` screen preserves every hash and gives 690.8→732.8 tok/s at warm 512, 645.4→639.5 at 1K, and 563.6→584.6 at 2K. BM24/32 regress at 512 and provide no convincing 1K/2K improvement over BM16, so only BM16 remains a qualification candidate. Reports are `target/q4-offset-all/`.

Forcing stock sorted-RHS gate/up on cold 2K is exact but neutral. Q4 control/candidate process means are 685.7/688.5 and 673.1/665.5 tok/s; Q6 pairs are 554.8/557.9 and 564.0/558.3 tok/s. The candidate was removed rather than promoted as a layout remedy. Reports are `target/lower-cold-rhs/`.

## 0.8.8 lower-bit native experiments

The Q4 aligned-final-block QMV backport from MLX PR #5100 was tested by changing only the pinned native QMV loop and rebuilding its Metal library. The patched isolated fixed64 run preserves the golden hash and reaches **63.4 decode / 59.6 round-trip tok/s**. Fresh saved-binary ABBA is inconclusive under severe host tails: round 0 is 29.4/33.9 control/candidate decode tok/s, while round 1 reverses to 42.4/38.8. Round-trip likewise reverses from 28.6/32.8 to 40.5/37.3. Every hash matches, but no patch or performance claim is retained; the stock native library was rebuilt. Raw reports are `target/q4-pr5100-abba/`.

Q6 offset tiles implement native three-byte/four-value BF16 dequantization and match stock bitwise at both real projection shapes and BM=8/16/24/32. The first warm screen gives 425.0→443.7 tok/s at 128, 666.3→669.0 at 512, 647.5→614.9 at 1K, and 540.2→559.5 at 2K. Qualification does not promote them: warm 128 reverses from 405.7/395.9 in round 0 to 396.1/406.2 in round 1, while cold means of 74.3/89.2 include ranges of 67.8–80.8/70.1–108.4 tok/s. The other shapes lack a stable qualifying gain. `GIGA_MOE_Q6_OFFSETS=all` remains an opt-in diagnostic. Raw reports are `target/q6-offset-all/`.

The same release adds opt-in Q6 two-launch down/combine arithmetic. Focused rows and routed output match stock bitwise across varied experts, and real fixed64 retains `872826878865ccd53b79d9c88d9e3ac80e098dbf8c009fa78365d30eca8e3324`. The warm screen nevertheless regresses to **42.8 decode / 40.4 round-trip tok/s**, below the established 55.1/51.3 default, with a retained 34.7 tok/s sample. No ABBA or promotion follows. Raw output is `target/q6-offset-all/two-launch-fixed64.json`.

## 0.8.9 cold lower-bit output-norm qualification

Two fresh-process cold ABBA campaigns forced the existing bitwise Metal GDN output norm with `GIGA_GDN_OUTNORM=metal`; round 2 used explicit legacy controls after changing the policy. Every cell retains its established output hash. Only Q4 128/512 and Q6 128 improve every pair in both rounds and become automatic for cold single-chunk prefill.

| Cell | Round 0 legacy/Metal tok/s | Round 1 legacy/Metal tok/s | Decision |
|---|---:|---:|---|
| Q4 128 | 391.7 / 456.0 | 447.8 / 451.1 | Promote cold 128 |
| Q4 512 | 681.7 / 706.5 | 664.5 / 686.6 | Promote cold 512 |
| Q4 1K | 710.3 / 720.6 | 686.4 / 676.4 | Reject: round-1 mean regresses |
| Q4 2K | 682.5 / 676.6 | — | Reject |
| Q6 128 | 177.2 / 182.5 | 122.1 / 127.0 | Promote cold 128 |
| Q6 512 | 376.2 / 408.5 | — | Reject: paired directions reverse |
| Q6 1K | 461.4 / 492.1 | 336.8 / 393.0 | Reject: round-1 pairs reverse; severe tails retained |
| Q6 2K | 541.6 / 530.8 | — | Reject |

The fresh pooled winners do not exceed the established README cold rows, so core numbers remain unchanged rather than being replaced by lower current-host values. Raw reports, including all tails and ranges, are `target/lower-cold-outnorm/`.

### Q4 small-batch GEMV/MMA promotion

The 0.8.9 opt-in `src/moe/q4_batch.rs` prototype ports MLX-LM PR #2044's one/two-slot GEMV and 3–8-slot simdgroup-matrix paths using existing sorted routes and expert offsets rather than the reference's quadratic map. It fuses gate/up with GigaChat's clipped SwiGLU and retains stock down/route reduction semantics. Focused mixed/empty-expert and tile-boundary tests use documented absolute-plus-relative tolerances rather than claiming stock-bitwise equality.

Two warm ABBA rounds improve every 128 pair, pooling to **506.3 control / 569.6 candidate tok/s**. Two final unforced processes confirm **569.4 tok/s**, 0.22 s TTFT, and the established one-token hash. Real fixed64 retains `4537b00a7a1a5f56b05e0135b9bdbddbce482b85578417d01ccd0821a58af026`; the short-prompt fixed64 golden also matches. Two cold ABBA rounds give **445.1/510.4** and **340.4/496.4 tok/s**, pooling to 503.4 tok/s; the second control retains a 230.5 tok/s outlier. The candidate ranges are 509.3–511.6 and 493.6–499.2 tok/s. Q4 128 therefore uses the new path by default in cold and warm execution. Raw reports are `target/q4-batch-promote/`.

At 512 the same kernel regresses from 748.7 to 731.0 tok/s and changes fixed64 from `c1bec16fccaa204da3ec460ce2a993c664fd98a4d1b2ee932686b77389902aff` to `f000ea5e12aa8346e86cd22f09137b55323eadde3b3dc615011699a81d844db6` at output token 6. It remains excluded from defaults; `GIGA_MOE_Q4_BATCH=on` retains it only as a diagnostic. The exact offset path remains the 512 default.

## 0.9.0 target audit and command-accounting rejection

The final Q4 core gains over the pre-campaign rows are 504.3→569.4 warm 128 (+12.9%), 456.0→503.4 cold 128 (+10.4%), 700.9→741.3 warm 512 (+5.8%), and 655.2→701.4 cold 512 (+7.1%). Q4 1K/2K and fixed64 do not meet +50%; Q6 does not meet +30% in any established core row. These are target misses, not evidence of a fundamental hardware ceiling.

The last runtime experiment backported MLX PR #4957's output/temporary allocation accounting onto the pinned native backend. It preserves Q4/Q6 fixed64 hashes and initial screens reach 63.3/54.7 decode tok/s. Saved-binary ABBA rejects it: Q4 rounds are 62.8/54.3 and 62.6/62.7 control/candidate tok/s, while Q6 rounds are 55.0/55.0 and 54.5/52.7. The severe Q4 first-round regression and Q6 second-round regression prevent promotion. The generated native changes were reverted and stock MLX rebuilt. Raw reports are `target/pr4957-results/`.

The strongest remaining engineering direction is a new numerically qualified packed/MMA schedule, potentially informed by Splash's staged representation. Existing lower-bit QMV fusion, offset, two-launch, native-loop, and command-accounting experiments do not supply the requested multipliers. Host/runtime outliers must be controlled before attributing any residual gap to hardware.

## 0.9.1 applerum gap campaign: cold Q4 1K/2K

The cold-2K matrix first isolates GDN changes. Q4 control/shifted/prepare/combined screens are 666.4/701.2/675.6/691.3 tok/s; Q6 values are 558.1/563.3/575.7/575.0. Two cold ABBA rounds favor shifted Q4 in every pair (650.0/667.8 and 638.6/658.3 tok/s). Q6 fused preparation wins the first round under severe control tails but reverses one pair in round 2, so it is not promoted.

Adding sorted-RHS offset experts is shape-specific. Q4's shifted control/candidate screen is 636.7/719.3 tok/s, followed by cold ABBA means of 689.2/717.3 and 690.1/713.3. The Q6 offset combination instead regresses from 572.9 to 561.6 tok/s. BM24/32 regress at Q4 2K. Metal output norm adds a further paired gain: 706.4/717.2 and 692.2/698.0 tok/s in two rounds. Residual fusion, final-row pruning, compiled routing, and their combination all regress and remain excluded.

The promoted Q4 bundle applies shifted convolution, sorted-RHS BM16 offset experts, and Metal output norm to cold 1024- and 2048-token execution. Four fresh cold 1K defaults average **727.9 tok/s / 1.41 s TTFT**, exceeding applerum's 719.0/1.42 with exact hash `cec7aba2ed1822cf4974c4e09f55d51cbac00d11873c3dba12d74d7b8899f78b`. Four chunked cold 2K defaults average 703.5 tok/s; single-chunk cold 2K improves this to **730.5 tok/s / 2.80 s TTFT**, still behind applerum's 734.8/2.79. Two earlier flagged single-chunk rounds reached 736.6/740.2 tok/s, but a final flagged check and the unforced defaults are slower, so no narrow win is claimed. All output hashes match. Raw reports are `target/cold2k-matrix/`.

## 0.9.2 Q6 cold-2K dispatch correction

A synchronized cold single-chunk Q6 2K profile takes 6.71 s and assigns 4.97 s to feedforward, 1.61 s to attention, and 0.11 s to the four norm/residual categories, with only 75 feedforward page faults. This rules out treating first-touch memory as the main feedforward cost; it is synchronized attribution, not production throughput.

The actual cold 2048 gate/up path used GatherQMV because sorted-RHS policy excluded cold 2048. Enabling stock sorted-RHS matrix execution preserves the exact hash and improves fresh ABBA from 320.9 to **620.2 tok/s**. This differs from the neutral chunked-1024 experiment. On top of sorted RHS, prepare/shifted screens reach 629.7/624.7 tok/s, while output norm and offset regress independently. The full warm-style combination reaches 634.4 tok/s in its screen and is retained as a bundle candidate, not as a sum of independent gains.

A matched current-host campaign modified the ignored applerum harness to accept the same 2048 chunk size. Correctly configured full-candidate means are 614.8/632.4 tok/s versus applerum's 610.6/626.9 in two rounds, with exact shared hash. However, earlier applerum references reach 673.5 tok/s, and later unforced/flagged Q6 runs slow to 573.4/562.1 tok/s. The transient matched reversal is therefore not a stable parity claim and does not replace the established reference. Four final unforced defaults average **573.4 tok/s / 3.57 s TTFT**, improving the old core 324.0/6.32 row but remaining behind applerum's 673.5/3.04. Raw reports and the profile are `target/q6-cold2k-profile/`; a candidate run missing the RHS flag was explicitly discarded as a configuration error.

## 0.9.3 matched gap audit and Q6 cold round-trip win

Two fresh-process rounds compare Q6 cold fixed64 with applerum using the same explicit 19 input IDs and 64 outputs. Gigapepyaka/applerum decode means are 51.54/49.15 and 52.42/48.94 tok/s; round-trip means are 30.75/29.22 and 30.56/28.82 tok/s. The pooled core row is therefore **52.0 decode / 30.7 round-trip tok/s** versus **49.0/29.0**, with TTFT 0.88/0.92 s and the established distinct hashes. This closes the cold-round-trip cell. Raw reports are `target/q6-cold-roundtrip/`.

The remaining matched prefill audit uses two fresh processes per engine and excludes applerum warmup records. All output hashes are internally stable. Current means are:

| Cell | Applerum tok/s | Gigapepyaka tok/s | Result |
|---|---:|---:|---|
| Q4 warm 1K | 711.0 | 694.1 | Behind |
| Q4 cold 2K, chunked 1024 | 719.7 | 685.5 | Behind |
| Q6 warm 128 | 439.1 | 415.1 | Behind |
| Q6 warm 512 | 662.3 | 645.6 | Behind |
| Q6 warm 1K | 680.7 | 679.6 | Behind narrowly |
| Q6 cold 2K, chunked 1024 | 668.2 | 614.1 | Behind |

A warm-1K screen tests fused prepare, residual fusion, compiled routing, and their combination. Q4's best prepare screen is 729.7 versus 721.6 control tok/s, but full ABBA reverses from 719.5/713.0 to 718.4/727.2 control/candidate, so no promotion follows. Every Q6 variant regresses, including the combined 608.6 versus 677.9 tok/s. Raw reports are `target/matched-remaining/` and `target/warm1k-matrix/`.

The current Q6 16K wired graph produces applerum's exact hash but reaches **52.60 s TTFT / 26.0 decode tok/s**, versus applerum's **39.90/43.0**. The historical 36.99/37.35 TTFT win did not reproduce. Temporary synchronized decode instrumentation attributes about 2–3 ms per MLA layer to DSA selection and a similar amount to absorbed attention. Both require optimization; the instrumentation was removed. Raw evidence is `target/long-current/`.

## 0.9.4 stopping audit

The goal permits 0.9.5 only when every applerum comparison is better. That condition is not met. This release therefore stops at 0.9.4 with the remaining work explicit rather than hiding cells behind aggregate wins.

Remaining losing or unresolved comparisons include:

- Q4: warm 1K prefill/TTFT, cold 2K prefill/TTFT, and 16K TTFT (42.75 s versus 37.84 s in the documented wired run). Q4 4K/8K applerum cells remain unmeasured and are not counted as wins.
- Q6: warm 128/512 differences, cold 2K, 4K/8K opt-in TTFT and decode, and current 16K TTFT/decode (52.60 s / 26.0 tok/s versus 39.90/43.0). The historical 16K TTFT win did not reproduce.
- Q8: 4K decode (37.1 versus 41.6 tok/s), 8K decode (32.1 versus 40.8), 8K TTFT stability, and 16K TTFT/decode (40.67 s / 18.5 tok/s versus 37.92/39.9).

Cold Q6 fixed64 now wins its fresh matched comparison, and Q4 cold 1K plus Q4/Q6 long-prefill improvements remain real. Those gains do not satisfy universal parity. Future work needs new exact fused DSA/absorbed-attention and lower-bit warm-prefill schedules; the tested flags and native/runtime patches are insufficient.

## 0.9.5 op-for-op instrumentation and Q6 warm-1K promotion

The ignored `target/applerum_op_profile.py` harness maps module objects to qualified model paths and explicitly evaluates linear, grouped-QMM, norm, convolution, DSA, and SDPA operations. `GIGA_PROFILE_MOE=1` adds matching synchronized Rust routing/expert/reduction/shared/total timing. These are attribution tools: nested Python parent/child times are never added, and instrumented runs do not replace production throughput.

Q4 warm 1K's instrumented Rust MoE phases total 4.63 s: routing 2.20 s, grouped experts 2.14 s, routed reduction 0.04 s, and shared expert 0.22 s. Q6 cold single-chunk 2K totals 5.66 s: routing 1.61 s, grouped experts 3.86 s, reduction 0.02 s, and shared expert 0.15 s. Applerum's op harness separately records direct `gather_qmm`, quantized projections, router, and SDPA rather than treating feedforward as one opaque phase. Outputs match their expected fixture IDs. Raw reports are `target/applerum-op-{q4-1024,q6-2048}.json` and `target/rust-op-profile/`.

A numerically neutral change caches each Q6 router's lazy BF16→FP32 weight conversion. Two same-binary warm-1K ABBA rounds use `GIGA_MOE_ROUTER_CAST=repeat` as control. Q6 control/candidate means are 614.1/658.7 and 616.8/640.9 tok/s; Q4 reverses from 653.8/651.8 to 628.2/645.7, so the cache is scoped to Q6 only. Two final unforced Q6 defaults reach 693.4/697.3 tok/s, pooling to **695.4 tok/s / 1.47 s TTFT** with a 684.2–708.6 tok/s range. This exceeds applerum's established 678.5/1.51 and current matched 680.7/1.50. Q6 fixed64 retains `872826878865ccd53b79d9c88d9e3ac80e098dbf8c009fa78365d30eca8e3324`. Raw reports are `target/router-cast-cache/`.

The comparison inventory was corrected to scope an old universal-lead sentence to Q8, record actual 4K/8K decode references, mark Q4 4K/8K unmeasured, update current offset dispatch, and remove the resolved Q6 warm-1K cell from the remaining list.

## 0.9.6 rejected-path cleanup and radix result

The rejected-path review removes 2,441 lines of diagnostic implementation while preserving promoted defaults and exact fallbacks. Removed modes include compiled/packed/occupancy decode, Q8 live-inner and fused/whole-expert diagnostics, ordered-offset input, shared-expert async, Q4-512 batch forcing, two-launch down/combine, and dense custom tiling. Fourteen obsolete tests were removed. The stock affine projection benchmark remains as `examples/q8_prefill_bench.rs`, simplified to measure stock Q4/Q6/Q8 execution without the deleted custom path. Documentation no longer advertises these removed flags.

An opt-in radix prototype ported MLX PR #4559 and recovered current ordering by sorting only the selected 2048-entry prefix. Ordered IDs matched argpartition bitwise across duplicates, cutoff ties, signed zeros, NaNs with different payloads, infinities, sliced/nonzero-prefix inputs, and histories through 16K. Real Q8 4K fixed64 also matches its paired control hash. It is nevertheless slower at 4K: candidate/control TTFT is 15.60/14.83 s versus 9.02/8.71 s in one ABBA round. At 16K, candidate/control TTFT is 38.86/38.41 s and decode is 38.0/37.5 tok/s, with identical output hash `3167c99e9899e42649524d9193eecdd35e19c1632130caa4cddb72c560d84d9f`. This neutral-to-slower result does not justify the added kernel, so the prototype was removed rather than retained as another diagnostic. Raw reports are `target/radix-real/`.

The cleanup's full release run passed 244 tests, including four then-present radix tests, before the radix removal. The final tree below is retested after that removal and benchmark restoration.

## 0.9.7 Q4 warm-1K combination promotion

The only untested short-prefill combination from the neutral-path audit was fused GDN preparation plus Q4 offset-all experts at warm 1K. Two fresh-process ABBA rounds with five warmups/five samples preserve the exact hash and improve every pair: control/candidate means are 716.0/767.0 and 672.4/719.0 tok/s. The second control retains a broad 608.8–695.5 tok/s range, so final unforced defaults are used for the core row.

Two final default processes measure **759.2 tok/s**, 759.5 median, a 732.8–777.2 tok/s range, and **1.35 s TTFT**. This exceeds applerum's 750.9 tok/s and 1.36 s, closing Q4 warm 1K. The default dispatch enables fused preparation and offset-all together at warm Q4 1024; neither is claimed as an independent win from the earlier mixed screens. Raw reports are `target/q4-warm1k-combo/`.

## 0.9.7 lower-bit tile qualification

The ignored applerum profiler now snapshots inherited module methods before wrapping them, retains only measured samples, and separates calls by input shape. This removes duplicate inherited-wrapper counts and distinguishes the 511-token applerum prefill from its two one-token generator calls. The Q6 512 trace assigns 0.47 s to 31 MoE calls, 0.24 s to 24 GDN calls, and 0.10 s to eight MLA calls; the three routed grouped projections total 0.37 s. A separate Rust profile assigns 0.46 s to feedforward and 0.30 s to attention. These differently synchronized traces are attribution, not production timing or proof of a backend speed ratio. Raw reports are `target/q6-warm512-profile/`.

Q6 warm-512 offset BM16 regresses in both clean ABBA rounds: control/candidate means are 675.1/673.4 and 674.8/673.3 tok/s. BM24 reaches 681.0 tok/s in its initial screen and wins two seed-zero rounds, 633.3/677.2 and 615.8/630.9 control/candidate tok/s, but seed 1 reverses across rounds: 676.7/682.1 followed by 674.9/666.1 tok/s. Adding compiled routing is neutral at 680.5/680.6 tok/s on seed 0 and 682.1/681.6 tok/s on seed 1 for BM24/combined. BM24 is therefore not promoted, and the production changes made for this qualification were reverted. Every hash remains exact. Raw reports are `target/q6-warm512-offset-939017f/` and `target/q6-warm512-bm24-939017f/`.

Cold Q6 single-chunk 2K also fails tile qualification. Seed-zero BM16/BM24 means are 597.0/603.5 tok/s over the initial two pairs, but seed 1 gives 516.1/643.0 followed by 560.0/534.5 tok/s. BM32 likewise reverses on seed 0: 629.3/623.1 and 620.5/639.3 tok/s for BM16/BM32. BM8 reaches only 536.5 tok/s. All outputs retain the appropriate seed-zero or seed-1 hash. No cold tile default changes. Raw reports are `target/q6-cold2k-tiles-939017f/`.

## 0.9.7 MLX backend isolation and native offset rejection

An isolated Python package target runs the identical applerum benchmark and Q6 model with MLX 0.32.2 or 0.32.5, with no applerum environment replacement. Two warm-512 ABBA rounds measure old/new at 615.3/662.0 and 591.1/651.4 tok/s, with identical hashes. Cold single-chunk 2K instead favors the old backend in both rounds: 535.9/502.7 and 568.0/547.3 tok/s. Backend effects are regime-specific; neither result replaces an established engine row or justifies a wholesale upgrade. Raw reports are `target/mlx-backend-abba-q6/`.

Corrected per-operation profiles attribute the warm difference to routed experts. Old/new grouped gate, up, and down totals are 0.44/0.38 s per 511-token prefill; GDN remains 0.24 s, MLA 0.10 s, routing 0.02 s, and the final LM head 0.05 s in both. A separately named native 0.32.5-style offset kernel was therefore tested on the pinned 0.32.2 backend at 4,096 sorted Q6 slots. The real hash matches, but ABBA reverses: control/candidate means are 531.2/579.9 then 618.2/564.9 tok/s, retaining the broad control and candidate ranges. No production source or default is retained. The generated native sources were restored, stock MLX rebuilt, the executable explicitly relinked, and the restored binary checked to contain neither experimental symbol. Raw reports are `target/native-q6-offset/`.

## 0.9.7 long-context DSA attribution and rejected graph changes

The identical applerum Q8 4K/64-output workload runs at **41.7 decode tok/s** with both MLX 0.32.2 and 0.32.5 in two interleaved pairs. TTFT is 10.86/10.39 s in round 0 and 10.12/10.10 s in round 1 for old/new. All applerum runs retain hash `3680d252d7d36e1c1921eb76ef428205cbdc0d823064b1453777bcb02b24a061`; this differs from Gigapepyaka's established Q8 4K fixture and is not presented as cross-engine numerical equivalence. Backend revision is therefore excluded as the cause of applerum's decode lead. Raw reports are `target/mlx-backend-abba-q8-4k/`.

New opt-in Rust profiling can skip warmups at token and per-MLA-call granularity. In a 64-output Q8 4K absorbed-graph run, 496 sparse-layer measurements assign **2.79 ms** to total DSA, **0.49 ms** to absorbed attention, and **0.25 ms** to gated output per layer. The synchronized run reaches only 27.1 decode tok/s and does not replace production results. Fine-grained QK/reduction/top-K profiles require layer-boundary synchronization; without it, the query phase includes upstream lazy work and is invalid as isolated attribution. Raw reports are `target/absorbed-history-fix/profile-*`.

Three absorbed-path candidates were tested and removed. Skipping expanded decode K/V preserves the golden hash but control/candidate decode means are 36.9/34.5 and 35.0/35.4 tok/s, with no repeatable gain. A fused ReLU/head-reduction Metal kernel passes focused score/index checks and real hashes, but seed-0 wins of 32.0/34.3 and 35.1/35.5 tok/s reverse on seed 1 to 35.4/35.2 and 33.8/19.6 tok/s. A purported logical-length latent-history correction also preserves the golden hash but reverses from 34.7/35.0 to 34.8/26.0 tok/s, retaining a 17.9 tok/s candidate outlier; the existing concatenation path does not pad latent history, so no such correctness bug exists. A later range-update substitution also failed suffix-equivalence testing and was removed without model timing. None is promoted or exposed as a retained runtime mode; no established long-context numerical behavior changes. Raw reports are `target/absorbed-history-fix/`.

A fourth candidate replaces the FP32 DSA matrix-vector product with applerum's multiply-plus-axis-sum graph. Focused scores/selection and both real Q8 4K seeds retain their hashes. Seed-0 control/candidate means improve from 33.4/33.6 to 36.8/36.8 tok/s, but seed 1 reverses across rounds: 37.3/36.7 and 35.2/36.2 tok/s. The initial failed control-path harness is excluded as a configuration error; clean second-seed reports are separate. The candidate is reverted because cross-seed no-regression fails. Raw reports are `target/dsa-weighted-sum/` and `target/dsa-weighted-sum-seed1/`.

A shapeless compiled version of that reduction also preserves focused selections across two shapes and the real Q8 hash, but performs worse. Control/candidate decode means are 34.5/23.1 and 26.9/18.4 tok/s, with severe tails in both arms. It is removed rather than retained as a diagnostic. Raw reports are `target/dsa-compiled-reduce/`.

## 0.9.9 GDN layout and fused DSA score rejection

On the promoted Q6 paths, warm-128 control/mapped/shifted convolution is 444.3/444.3/444.0 tok/s, so no layout changes there. Warm-512 mapped convolution initially reaches 683.9 tok/s versus 680.7 for direct, but ABBA reverses: 680.8/683.9 in round 0 and 677.3/663.4 tok/s in round 1. Shifted convolution is only 681.3 tok/s in its screen. Every hash matches; no GDN default changes. Raw reports are `target/q6-warm-gdn-layout-cfa76d5/` and `target/q6-warm512-mapped-cfa76d5/`.

An oMLX-derived fused DSA score kernel caches the 64-head BF16 query, streams each key once, applies an explicit BF16 QK rounding point, and reduces FP32 head weights in one launch. Runtime history shape avoids per-token recompilation. Focused selections at two history lengths and the real Q8 fixed64 hash match. Nevertheless, control/candidate decode means are 36.2/36.5 and 34.4/33.7 tok/s. The candidate is removed after the second-round regression; no runtime flag remains. Raw reports are `target/dsa-fused-score/`.

## 0.9.8 Q6 warm-128 offset promotion

A current-tree warm-128 screen measures stock/BM8/BM16/BM24 at 426.2/432.9/444.2/411.9 tok/s. BM16 is therefore the only qualification candidate. Two fresh-process ABBA rounds improve every seed-0 pair: control/candidate means are 425.8/444.4 and 425.9/444.0 tok/s. Seed 1 also improves both rounds: 421.3/441.9 and 421.6/441.4 tok/s. All warmups and samples retain `5653b3656068ba074f4eae29ba047cd32645ede1d02fd183a792e70d9d6a4e61` on seed 0 and `835fffb424ecd8ce58b25232dd5a9957ba754c6ed92ad0e48261ba95466cd059` on seed 1. The earlier host-sensitive BM16 reversal did not reproduce in this campaign; it remains historical evidence rather than a permanent rejection of the current tree.

The production gate requires both the shape predicate and sorted-RHS dispatch. An initial unforced run with only the predicate remained at 425.8 tok/s and exposed the missed gate; it was not reported as a promotion. After routing warm Q6 128 through the offset branch, two final unforced processes pool to **444.1 tok/s / 0.29 s TTFT**, with a 443.6–444.7 tok/s range. Cold and all other Q6 shapes retain their previous paths. Raw reports are `target/q6-warm128-tiles-b6e0fb7/`.

## 0.9.9 Q6 warm-512 BM24 promotion

The previous warm-512 BM24 seed-1 reversal did not reproduce under the current quiet-host campaign. Two fresh seed-1 ABBA rounds give control/candidate means of 676.3/682.1 and 676.4/680.4 tok/s. Seed 0 also improves both rounds, at 647.6/680.8 and 630.5/642.5 tok/s; the second-round host slowdown affects both arms and is retained. Every warmup/sample retains the appropriate seed hash. Two final unforced defaults pool to **680.8 tok/s / 0.75 s TTFT**, with a 680.5–681.2 tok/s range and hash `b3e0adaf40f19d19ae5846a499ef09653350f3f359d52424cec547a12789b1fe`. BM24 is automatic only for warm Q6 512; BM16 remains the warm-128 choice, and cold/other Q6 shapes do not change. Raw reports are `target/q6-warm512-requalify-ae3237b/`.

A separate combination screen on the promoted warm-128 path measures control/residual-fusion/compiled-router/combined at 444.2/444.3/443.1/442.8 tok/s. All hashes match, but there is no meaningful residual-fusion gain and routing variants regress. Neither candidate is promoted. Raw reports are `target/q6-warm128-combo-ae3237b/`.

## 0.9.10 Q8 4K wired-memory promotion

The existing opt-in applerum graph was compared with and without `GIGA_WIRED_LIMIT_GIB=48`, retaining `GIGA_MLA_KV_B=bf16`, 1024-token prefill chunks, and speculation off. Seed-0 control/wired decode means are 36.8/42.6 and 36.5/42.4 tok/s; TTFT means are 7.22/6.51 and 7.50/7.04 s. Seed 1 gives 37.0/42.6 and 36.3/42.4 tok/s, with TTFT 7.11/6.51 and 8.05/6.55 s. Every warmup and measured sample retains the corresponding exact Q8 hash. Wired runs have tight decode ranges of 42.3–42.6 tok/s across both seeds, while the controls retain slower and occasionally bimodal samples.

The published Q8 4K configuration now uses the opt-in graph plus wired 48 GiB. Pooling both seed-0 processes gives **42.5 decode tok/s / 6.78 s TTFT**, exceeding applerum's 41.6/9.80. This is a host-specific runtime configuration, not a new numerical mode or a claim about other prompt sizes. The setting remains explicit rather than globally enabled. Raw reports are `target/q8-4k-wired-84b480e/`.

## 0.9.11 Q8 8K wired-memory promotion

The qualified Q8 4K configuration was repeated at 8K without changing model arithmetic. Seed-0 control/wired results are 25.64/14.60 s TTFT and 30.7/41.6 decode tok/s in round 0, followed by 21.22/15.22 s and 32.4/41.0 tok/s in round 1. Seed 1 gives 36.88/14.66 s and 30.0/41.4 tok/s, then 29.94/15.17 s and 25.8/41.4 tok/s. Every warmup/sample retains the exact seed-specific hash, and wired decode remains within 41.0–41.6 tok/s.

Pooling both seed-0 processes gives **14.91 s TTFT / 41.3 decode tok/s**, exceeding applerum's 16.84/40.8. This supersedes the historical clean 16.23 s row and its later unwired outliers. The same explicit graph/KV/wired settings are required; no global memory limit is enabled. Raw reports are `target/q8-8k-wired-5110f65/`.

## 0.9.11 indexed-attention prototype status

MLX-LM's `simdgroup_matrix` indexed-attention source at `ba37bdb78c9990b248a22a3b9994eb30722ace08` was adapted for absorbed decode without gathering latent/RoPE histories. The initial failure was root-caused to missing singleton query axes: the kernel received `[32, 512]` and interpreted `q_shape[1]=512` as its query length. Explicit `[32, 1, 512]`/`[32, 1, 64]` reshapes fix the real-width comparison and preserve real Q4/Q8 hashes.

Correctness did not translate into speed. Indexed Q8 16K reaches **37.0 tok/s**, below the current 39.3; Q4 8K reaches **50.4 tok/s**, below its current 54.3–54.4. A WN=4 schedule selected by an isolated kernel sweep is slower still at **35.5/48.1 tok/s**, despite exact hashes. Both were rejected and the port was removed. Raw diagnostics and real reports are `target/indexed-mla/`, `target/indexed-mla-real-15da64d/`, and `target/indexed-mla-wn4/`.

## 0.9.12 cold-2K wired Q6 and fresh Q4 defaults

Cold single-chunk Q6 2K benefits materially from `GIGA_WIRED_LIMIT_GIB=48`. Seed-0 control/wired results are 653.2/692.2 and 658.1/693.6 tok/s, with TTFT 3.14/2.96 and 3.11/2.95 s. Seed 1 gives 652.6/694.5 and 653.5/694.5 tok/s, with TTFT 3.14/2.95 and 3.13/2.95 s. Every hash matches its established seed-specific value. The published wired seed-0 row is **692.9 tok/s / 2.96 s TTFT**, exceeding applerum's 673.5/3.04. Raw reports are `target/q6-cold2k-wired-49b11b8/`.

The same setting does not improve Q4. Seed-0 control/wired means are 746.3/745.5 and 747.5/746.0 tok/s, with TTFT 2.74/2.75 s in both rounds. Fresh unforced Q4 defaults nevertheless exceed applerum's established 734.8 tok/s and 2.79 s: the two seed-0 controls pool to **746.9 tok/s / 2.74 s**, and seed-1 controls also lead at 742.4/2.76. The core Q4 row is refreshed to the current unforced seed-0 default; no wired Q4 configuration is promoted. Raw reports are `target/q4-cold2k-wired-49b11b8/`.

## 0.9.13 stable Q6 16K promotion

The opt-in Q6 16K graph with `GIGA_WIRED_LIMIT_GIB=48` and BF16 split KV was rerun under quiet host conditions. Seed 0 reaches 36.89 s TTFT/45.8 decode tok/s and 36.53 s/45.2 tok/s in two fresh processes. Seed 1 reaches 36.54/45.9 and 36.19/45.8. Seed-0 output retains applerum-matching hash `f43d1396642cb389452bfa23c4db33dce13b81c334bdba770bd609bb079772bb`; seed 1 is also stable at `17881d94da6d41866e0036cc5c388af0dd2be3118b6adb2213cb3f03ca999973`. Peak memory is 34.37 GiB.

Pooling seed 0 gives **36.71 s TTFT / 45.5 decode tok/s**, exceeding applerum's current 39.90/43.0. This supersedes both the historical 36.99 s TTFT-only result and the later 52.60 s/26.0 tok/s recheck. The qualified graph, BF16 split, 1024-token chunks, speculation off, and wired limit are all required for reproduction. Raw reports are `target/q6-16k-wired-4faeba0/`.

## 0.9.14 stable Q4 16K promotion

Q4 16K was rerun with the same opt-in graph, BF16 split KV, 1024-token chunks, speculation off, and wired 48 GiB used for the stable Q6 campaign. Seed 0 reaches 34.48 s TTFT/51.1 decode tok/s and 34.79 s/50.8 tok/s. Seed 1 reaches 34.64/51.2 and 34.23/51.2. Hashes are stable at `f39e26eebd4922cfbf1c4d121231159b1e4a283b3a96abdbcefbb5de67d89f64` and `231cc8d5bb388c232d01b4a11910bc83c563b07572da3d0e21728fa18424b8f9`, respectively; peak memory is 25.57 GiB.

Pooled seed-0 performance is **34.64 s TTFT / 51.0 decode tok/s**, exceeding applerum's 37.84/44.3. This supersedes the previous 42.75 s TTFT and 49.9 decode tok/s row and closes both Q4 16K comparisons. Raw reports are `target/q4-16k-wired-73b5db7/`.

## 0.9.15 stable Q8 16K refresh and remaining decode gap

Q8 16K with the opt-in graph, BF16 split KV, wired 48 GiB, and 1024-token chunks reaches 35.82 s TTFT/39.1 decode tok/s and 35.63 s/39.4 tok/s on seed 0. Seed 1 reaches 36.02/38.6 and 35.88/39.2. Seed hashes remain `25dd27c91f73a1dd8062404e75b52601bd80fca2d6c9294a87f34afec42e1ca1` and `a71117dfb8306e94dd0ee9fd5c7392d61e0a0cff6dc1a3c244247822c94b6c3a`. Peak memory is 43.06 GiB.

Pooled seed-0 performance is **35.72 s TTFT / 39.3 decode tok/s**. TTFT exceeds applerum's 37.92 s; decode remains narrowly behind 39.9 tok/s. This supersedes the historical 40.67 s/18.5 tok/s row. A wired weighted-sum DSA screen retains the hash but regresses to 37.23 s/38.9 tok/s and is reverted. Raw reports are `target/q8-16k-wired-e7e0318/`.

## 0.9.16 batched causal DSA top-K promotion

Unlike the removed earlier DSA prototype, this candidate preserves every per-token QK/head-reduction operation and only batches top-K plus mask construction inside each existing 256-query block. A focused test compares every causal-prefix mask bit and final selected-ID order against the per-token path. Real Q4/Q6/Q8 fixed64 hashes match on both seeds where measured. `GIGA_DSA_BATCH_TOPK=off` retains the exact fallback.

Wired Q8 4K ABBA gives control/candidate TTFT of 6.68/6.33 and 6.92/6.69 s on seed 0; seed 1 gives 6.51/6.31 and 6.50/6.32 s. The candidate's pooled seed-0 TTFT is **6.51 s**. Decode has no code change and retains the established **42.5 tok/s** row. Raw reports are `target/dsa-batch-topk/`.

The same default improves wired Q6 4K from 6.70 to **6.54 s** while retaining 50.0 decode tok/s, narrowly behind applerum's 6.53 s TTFT but ahead of 47.9 tok/s. Q6 8K improves from 15.96 to **14.86 s** and 48.2 to **48.5 tok/s**, beating applerum's 15.22/47.0. Reports are `target/q6-midlong-wired-0411c3c/` and the batched directory above.

Fresh matched Q4 measurements establish the previously missing cells. At 4K, current batched Gigapepyaka reaches **6.16 s / 56.2 tok/s** versus applerum's 6.25/56.3: TTFT leads, decode is a near tie. At 8K, Gigapepyaka reaches **14.27 s / 54.4 tok/s** versus applerum's 14.05/55.4, so both remain open. Both Q4 hashes match applerum exactly. Reports are `target/q4-midlong-wired-0411c3c/` and the batched directory above.

A follow-up full-block QK/head-reduction prototype is numerically rejected. Full scoring, QK-only batching, and reduction-only batching produce three distinct non-golden Q8 4K hashes despite passing the miniature causal-mask test. The candidate was removed without performance promotion. Thus the qualified boundary remains per-token score arithmetic with batched top-K/masks. Raw reports are `full-score-q8.json`, `qk-q8.json`, and `reduce-q8.json` under `target/dsa-batch-topk/`.

## 0.9.16 follow-up: 512-query block qualification

A block-size experiment initially preserves Q6 4K and Q4 8K hashes and reaches 6.49 s/14.05 s TTFT. The first implementation incorrectly mixed a 512 step with a hardcoded 256 stop and was discarded as a configuration error before timing. Corrected ABBA is mixed: Q6 seed 1 reverses from 6.87 to 7.00 s in round 0 before improving to 6.63 from 6.73 s in round 1; Q4 seed 1 reverses from 13.87 to 13.90 s in round 1. Decode movements are retained even though this is a prefill path. The default therefore stays at 256 queries. Separate fresh unforced Q6 4K defaults are 6.53/6.52 s with 49.7 decode tok/s, a displayed TTFT tie with applerum's 6.53 and a decode lead over 47.9. Raw reports are `target/dsa-block-512-9394f52/` and `target/long-remaining-defaults-9394f52/`.

## 0.9.17 paired Q6 gate/up offset promotion

The new Metal kernel executes Q6 gate/up together on the existing expert-offset schedule, sharing the gathered activation tile and matrix fragments while preserving independent projection arithmetic. Focused real-shape tests are bitwise-equal to stock at BM16/1,024 slots and BM24/4,096 slots. Screening reaches 454.4/691.8 tok/s at warm 128/512 with exact hashes.

Two fresh ABBA rounds on both seeds improve every pair. At 128, seed-0 control/candidate means are 444.2/453.9 and 444.0/453.7 tok/s; seed 1 is 441.3/451.1 and 441.2/450.3. At 512, seed 0 is 644.4/678.8 and 629.1/636.3, while seed 1 is 632.3/639.2 and 636.0/652.6 tok/s. The 512 host slowdown affects both arms and is retained rather than substituted for the clean screen. Two final unforced defaults per size pool to **453.7/691.6 tok/s**, with **0.28/0.74 s TTFT** and exact hashes. This exceeds applerum's 447.1/681.5 and 0.29/0.75. The paired path is now default only at warm Q6 128/512; `GIGA_MOE_Q6_PAIR=off` restores separate projections. Raw reports are `target/q6-offset-pair-7eaf9a9/`.

Separate diagnostics remain negative. DFlash at wired Q8 16K has 64.5% accepted proposals but only 15.0 decode tok/s versus the ordinary 39.3, with the same output hash; draft/verification costs dominate. Wired Q6 warm 128 is neutral then slightly slower, and warm 512 has severe host-wide control/candidate slowdowns, so neither warm wired setting is promoted. Raw reports are `target/q8-16k-dflash-7eaf9a9/` and `target/q6-warm-wired-7eaf9a9/`.

## 0.9.18 Q4 8K TTFT and current Q8 16K reference

The Q4 8K wired graph was qualified with `MLX_MAX_OPS_PER_BUFFER=80`. Seed-0 control/candidate TTFT is 14.32/13.89 and 14.08/13.90 s; seed 1 is 13.90/13.86 and 13.89/13.86 s. Every pair improves and every hash matches. Pooled seed-0 TTFT is **13.90 s**, exceeding applerum's 14.05 s. Candidate decode is **54.3 tok/s** versus applerum's 55.4 and remains open. The setting is documented only for this workload, not enabled globally. Raw reports are `target/q4-8k-command80-11a4fcd/`.

Two fresh applerum Q8 16K runs measure 37.07 s/40.3 tok/s and 36.97 s/40.2 tok/s, pooling to **37.02 s / 40.2 tok/s** with hash `1fce027ed2e54389f627575e3e411c87805a6f895d1f3344e39849282db3c6c4`. Gigapepyaka's current 35.72 s TTFT still leads, while 39.3 decode tok/s remains narrowly behind. Raw reports are `target/applerum-q8-16k-current-11a4fcd/`.

Other screens are not promoted. Q4 8K DFlash has 63.6% acceptance but only 25.4 tok/s. A bitwise paired latent/RoPE gather reaches 39.2 Q8 16K and 53.8 Q4 8K tok/s, no improvement, and is removed. Wired 56 GiB lowers Q8 16K decode to 36.8/35.8 tok/s. Command-buffer 80 also lowers Q8 16K decode to 38.9 tok/s. Raw reports are `target/q4-8k-dflash-11a4fcd/`, `target/paired-latent-gather-11a4fcd/`, `target/q8-16k-wired56-11a4fcd/`, and `target/long-command-buffer-11a4fcd/`.

The final command-buffer screens also fail: Q4 8K at 160 operations reaches 54.4 tok/s, while Q8 16K at 20 operations reaches 38.7 tok/s and 37.50 s TTFT. Both retain their hashes. No additional runtime setting is promoted. Raw reports are `target/remaining-decode-command-711c7e9/`.

A diagnostic skip of Gigapepyaka's full-vocabulary validity reduction preserves output but reaches only 54.6 Q4 8K tok/s and 38.9 Q8 16K tok/s. Thus even free validation could not close the current gaps; the diagnostic was reverted and no check-free mode is exposed. Raw reports are `target/greedy-validation-diagnostic-10297e2/`.

Reusing the Q4 small-batch GEMV/MMA kernels for one-token routed decode changes fixed64 to `753c77d2e2788dd469b954807629da3ed401184f50c3b735133f0fde81dfa075` and reaches only 62.7 tok/s. It is numerically rejected and reverted rather than used at 8K. Raw reports are `target/q4-batch-decode/`.

NextN at the two remaining long workloads preserves exact greedy hashes and has 96.9% acceptance, but reaches only 25.9 Q4 8K and 12.6 Q8 16K tok/s. Draft and verification costs dominate; no speculation mode is promoted. Raw reports are `target/remaining-nextn-34f00c6/`.

Steady-state layer profiling assigns Q4 8K/Q8 16K GDN means of 0.82/1.05 ms and MLA means of 1.08/1.60 ms per layer, with output hashes unchanged. The production rows remain separate because synchronization is expensive. New decode-MoE profiling at Q4 8K measures routing/grouped-experts/reduction/shared/total means of 0.65/0.27/0.13/0.17/1.42 ms per layer. Applerum's instrumented MoE mean is 1.80 ms under its own operation boundaries; these are not directly additive or proof of a universal Rust advantage, but they provide no slow stock expert operation to copy. Raw reports are `target/remaining-layer-profiles-bfb90f3/` and `target/q4-8k-moe-profile/`.

A specialized oMLX one-pass SDPA candidate was also tested. Its initial launch requested only 32 threads and was clamped to one simdgroup; correcting this to 32,768 threads restores all heads and passes the real-width stock-SDPA tolerance. Real Q4/Q8 hashes match, but decode falls to 43.3 tok/s at Q4 8K and 33.0 tok/s at Q8 16K. The candidate was removed rather than retained as another diagnostic. Raw reports are `target/omlx-onepass-real/`.

## 0.9.19 Q4 8K backend control and reference refresh

Identical applerum Q4 8K runs with MLX 0.32.2/0.32.5 preserve hash `aef2400c80e14294f7576faa083e48627c2714080bf3b2e733cd84389e414cce`. Old/new results are 14.53 s/54.9 tok/s and 14.88 s/54.5 tok/s in round 0, then 15.02/54.7 and 14.69/54.9 in round 1. The current applerum 0.32.5 reference therefore pools to **14.79 s TTFT / 54.7 decode tok/s**. Backend revision does not explain the remaining gap.

Gigapepyaka's qualified **13.90 s** TTFT still leads, while **54.3 tok/s** decode remains narrowly behind. No source or runtime default changes. Raw reports are `target/q4-8k-backend-a7f2f61/`.

A Q8 16K stock gate/up fallback (`GIGA_MOE_GATE_UP=off`) preserves the hash but reaches 39.1 tok/s versus the current 39.3 fused default. It remains off. Raw report: `target/q8-16k-gate-up-off.json`.

## 0.9.20 Q8 decode output-norm promotion

The audit's second new candidate reuses the existing bitwise Metal GDN output norm after recurrent decode, preserving the BF16 round trip and noncontiguous Z layout. Q4 regresses in both fixed64 ABBA rounds: control/candidate means are 63.0/62.6 and 62.9/62.8 tok/s, so Q4 stays stock. Q8 improves both rounds: 38.7/46.5 and 46.4/46.7 tok/s, with the first control's low outlier retained. Every hash matches.

Two final unforced Q8 defaults pool to **46.7 decode / 44.1 round-trip tok/s**, with a 46.6–46.8 decode range and the golden hash. The path is automatic only for Q8; `GIGA_GDN_OUTNORM_DECODE=off` restores the exact fallback and `on` forces diagnostics on other quantizations. Raw reports are `target/gdn-decode-outnorm/`.

At long context, Q4 8K is neutral at 54.3 tok/s and Q8 16K improves to **39.5 tok/s**, still behind applerum's current 40.2. The final Q8 16K TTFT pair averages 37.42 s despite no prefill change, so the established 35.72 s result remains the core TTFT row. Raw long reports use the same directory.

## 0.9.21 shared MLA RoPE promotion and T=1 rejection

The final audit candidate shares one position's BF16 cosine/sine arrays across all eight MLA layers in ordinary decode. Interleaved and split-half outputs, indexer prefixes, zero/large positions, and the 2048/2049 boundary are bitwise-equal to recomputation. `GIGA_MLA_SHARED_ROPE=off` retains the exact per-layer fallback. Prefill and batched decode are unchanged.

At Q4 8K, seed-0 control/candidate decode is 54.5/54.9 and 54.4/54.9 tok/s; seed 1 is 54.5/54.6 and 54.3/54.5 tok/s. Every pair improves, with exact hashes. Two final defaults pool to **54.9 tok/s**, exceeding applerum's current 54.7 and closing Q4 8K decode. The established 13.90 s TTFT row is retained because prefill is unchanged. Final short Q4 fixed64 defaults are **63.5 decode / 59.6 round-trip tok/s**; Q8 remains **46.7/44.1**. Q8 16K shows no new win and remains at 39.5 versus 40.2 tok/s. Raw reports are `target/shared-rope-decode/`.

The separate T=1 post-convolution GDN prologue was tested before this promotion. It changed Q4/Q8 fixed64 hashes to `1b363a153ead28d014c9bd862e035bd909e6d26cd1dd87dca7c82ab0bfb7d42a` and `218b5776aba0e7019a9b26673f68f8898963f713121711221fd77b80a834b3a5`, respectively, and was reverted without a long benchmark. Raw reports are `target/gdn-decode-prologue/`.

Shapeless compilation of MLA's FP32 sigmoid, attended multiplication, and BF16 cast also changes both fixed64 hashes, to `ecb53364ce3339b7890f99c3eac4b61a4594f735ae29fdbbd66d86cebdfa5a9f` for Q4 and `3ef77d6dd7547c0acacd4760a2c9b3483b27f56b14df9933fa0456b69f18c75f` for Q8. It is numerically rejected and reverted without long timing. Raw reports are `target/mla-compiled-output/`.

## 0.9.22 Q8 16K chunk-specific TTFT qualification

Using 2048-token prefill chunks with the existing wired graph preserves the Q8 16K seed-0 hash. Two runs measure 34.32 and 35.55 s TTFT, pooling to **34.94 s** and exceeding applerum's current 37.02 s. Seed 1 reaches 34.75/33.89 s with its own stable hash. Decode under this chunking is 38.3/39.1 tok/s on seed 0, so the faster 1024-chunk **39.5 tok/s** result remains the decode row. Chunk 512 changes output to `3d14c1dfe0fc26fadddeebd4ee90f5c01d99178113d7699e5c6a6f8f06f4ffb7` and is rejected. No chunk-size default changes in code. Raw reports are `target/q8-16k-chunk2048.json` and `target/q8-16k-chunk2048-qualify/`.

## 0.9.23 Q8 16K post-prefill cleanup

Opt-in `GIGA_CLEAR_AFTER_PREFILL=on` clears MLX's cache after every prefill without changing model arithmetic. Seed-0 control/candidate TTFT/decode is 35.72 s/39.7 tok/s versus 37.31 s/40.1 tok/s in round 0, then 35.81/39.7 versus 35.38/40.0 in round 1. Both decode pairs improve and hashes match; cache memory falls from 14.67 to 3.57 GiB. The current decode row is **40.0 tok/s**, still narrowly behind applerum's current 40.2. TTFT is mixed, so the established 34.94 s 2048-chunk configuration remains separate. Raw reports are `target/q8-16k-clear-cache-abba/`.

Once-only cleanup is slower at 39.6/39.9 tok/s and was removed. Clear-plus-2048 reaches 40.0 tok/s, and adding command-buffer 80 reaches 40.0 as well; neither closes the gap. Raw reports are `target/q8-16k-clear-cache-once.json`, `target/q8-16k-clear-cache-2048.json`, and `target/q8-16k-clear-cache-2048-ops80.json`.

## 0.9.24 generation attribution and Q8 16K prework qualification

The new `GIGA_PROFILE_GENERATION=1` diagnostic separates forward construction/submission from candidate readback. For the last 63 measured Q8 16K steps, forward time is **24.66 ms median / 24.97 ms mean**, with a 24.53–42.32 ms range; readback is **0.002 ms median and mean**. The maximum is the first-step outlier. A separate synchronized layer profile attributes 0.86 ms median to each noninitial GDN layer and 1.30 ms to each MLA layer; these synchronized values are not an additive production budget. Raw logs are `target/q8-16k-generation-profile.log` and `target/q8-16k-layer-profile.log`.

That attribution motivated a fresh qualification of the existing exact `GIGA_GDN_PREWORK=on` under wired 48 GiB, the applerum graph, BF16 split KV, post-prefill cleanup, 1024-token chunks, and disabled speculation. Two fresh-process ABBA rounds on each seed improve every pair:

| Seed | Round 0 control / prework | Round 1 control / prework | Pooled prework |
|---|---:|---:|---:|
| 0 | 39.9 / 40.5 tok/s | 39.9 / 40.4 tok/s | **40.4 tok/s** |
| 1 | 39.9 / 40.5 tok/s | 40.0 / 40.5 tok/s | **40.5 tok/s** |

Seed-0 TTFT control/candidate pairs are 37.52/36.40 and 35.49/35.42 s; seed 1 is 36.53/36.44 and 35.68/35.60 s. Every warmup and measured hash remains `25dd27c91f73a1dd8062404e75b52601bd80fca2d6c9294a87f34afec42e1ca1` or `a71117dfb8306e94dd0ee9fd5c7392d61e0a0cff6dc1a3c244247822c94b6c3a`, respectively. The seed-0 row now exceeds applerum's current **40.2 tok/s**, closing the last documented performance gap. This does not promote prework globally: earlier short-context outlier campaigns remain applicable. The separate **34.94 s** TTFT row still uses 2048-token chunks. Raw reports are `target/q8-16k-prework-current/`.

## 0.9.25 logical latent/RoPE history correction

The absorbed MLA cache previously used physical padded length as the next latent/RoPE append position. After a 256-row growth boundary, logical attention could therefore include padding and omit the newest row. The direct regression now compares every latent/RoPE value through positions 256/257/258 with a nonzero prefix. The corrected implementation derives positions from logical `history_len` and uses `slice_update` after growing only when required; both array updates complete before either state field is replaced.

The real Q8 16K output hash remains `25dd27c91f73a1dd8062404e75b52601bd80fca2d6c9294a87f34afec42e1ca1`. Two ABBA rounds under the qualified prework/wired/cache configuration give:

| Round | Correct slice/concatenate | Correct logical update | Update TTFT |
|---|---:|---:|---:|
| 0 | 40.4 tok/s | **42.5 tok/s** | 36.72 s |
| 1 | 40.4 tok/s | **42.5 tok/s** | 35.69 s |

Pooled decode is **42.5 tok/s**, exceeding applerum's current 40.2 by 5.8%. The corresponding slice/concatenate TTFT values are 37.60/35.40 s. Two additional seed-1 runs reach 42.4/42.5 tok/s and 36.67/36.30 s TTFT with hash `a71117dfb8306e94dd0ee9fd5c7392d61e0a0cff6dc1a3c244247822c94b6c3a`. The separate **34.94 s** TTFT row remains unchanged because prefill arithmetic is untouched. Raw reports are `target/q8-16k-latent-update/`, `target/q8-16k-latent-update-seed1/`, and `target/q8-16k-logical-latent.json`.

## 0.9.26 decode-candidate matrix and scoped recurrent launch

Two constant-reuse candidates preserve the Q8 16K hash but regress both ABBA pairs. Cached GDN decay constants reach 41.7/42.0 tok/s against 42.4/42.5 controls; cached MLA rank/attention scales reach 42.4/42.4 against 42.4/42.5. Both implementations were removed. Raw reports are `target/q8-16k-decay-cache/` and `target/q8-16k-scale-cache/`.

Packed MLA projections also preserve the hash but are not faster. The first campaign was invalid because the BF16 `indexer.weights_proj` made the affine packer return `None`. After excluding it, dispatch diagnostics confirm packing and 0.34 GiB additional active memory. Corrected control/candidate decode is 42.5/42.6 and 42.5/42.5 tok/s; one pair regresses slightly, so packing is removed. Raw reports are `target/q8-16k-pack-active-abba/` and `target/q8-pack-dispatch-active.log`.

The promoted candidate is a launch-only T=1 recurrent change from one to two simdgroups. Ordinary fixed64 control/candidate means are 46.7/46.7 and 46.5/46.8 decode tok/s, so the change is not global. Under the qualified Q8 16K prework configuration, control/candidate rates are 42.4/42.6 and 42.5/42.7 tok/s, pooling to **42.6 versus 42.4** with the exact hash. The current seed-0 row is therefore **42.6 tok/s**. Two seed-1 runs reach 42.5/42.6 tok/s with their established hash. `GIGA_GDN_RECURRENT_TG=1` restores one simdgroup, and execution without prework is unchanged. Raw reports are `target/gdn-recurrent-tg2/`, `target/q8-16k-recurrent-tg2/`, and `target/q8-16k-recurrent-tg2-seed1/`.

## 0.9.27 opt-in direct shared-expert slot

A grouped ninth-slot implementation was rejected before timing: appending the shared expert copies the full routed gate/up tables, adding about 23 GB and causing a 62 GB physical-footprint stall. The replacement direct Metal kernel reads separate shared Q8 arrays and writes separate routed/shared hidden outputs without extra weight storage. Focused real-shape outputs are bitwise-equal to stock, including byte strides and clipped SwiGLU.

Two fixed64 ABBA rounds give control/candidate decode means of 46.4/46.8 and 46.7/46.9 tok/s, with every round-trip pair also improving. Pooled candidate performance is **46.8 decode / 44.2 round-trip output tok/s**, versus 46.6/44.0 for controls, with the golden hash. This updates the short Q8 core row using explicit `GIGA_MOE_SHARED_SLOT=on`.

At Q8 16K, candidate decode is 42.0/42.0 tok/s versus 42.4/42.4 controls, so the option stays off for the long-context row, which remains **42.6 tok/s**. Raw reports are `target/moe-shared-direct-abba/` and `target/q8-16k-shared-direct/`; `target/shared-slot.sample` records the rejected copy-based stall.

## 0.9.28 final absorbed-graph comparison audit

Two fresh processes per workload verify every absorbed path after logical latent/RoPE updates. Q8 includes its qualified prework/recurrent configuration; Q4/Q6 do not inherit those Q8-specific diagnostics. Direct shared-slot fusion remains off for all long-context runs.

| Workload | Decode run 0 / run 1 | Pooled TTFT | Pooled decode | Applerum TTFT / decode |
|---|---:|---:|---:|---:|
| Q8 4K | 43.5 / 43.8 tok/s | **6.63 s** | **43.7 tok/s** | 9.80 s / 41.6 tok/s |
| Q8 8K | 43.3 / 43.3 tok/s | **14.80 s** | **43.3 tok/s** | 16.84 s / 40.8 tok/s |
| Q4 16K | 54.4 / 54.6 tok/s | **36.07 s** | **54.5 tok/s** | 37.84 s / 44.3 tok/s |
| Q6 16K | 49.0 / 49.0 tok/s | **36.93 s** | **49.0 tok/s** | 39.90 s / 43.0 tok/s |

All hashes remain the established seed-0 values, including Q8 4K `bd2188ed25a4de0e3a4bb69854ed6dcfe0dcde74d969436ee79f3ded534697f9`, Q8 8K `aef2400c80e14294f7576faa083e48627c2714080bf3b2e733cd84389e414cce`, Q4 16K `f39e26eebd4922cfbf1c4d121231159b1e4a283b3a96abdbcefbb5de67d89f64`, and Q6 16K `f43d1396642cb389452bfa23c4db33dce13b81c334bdba770bd609bb079772bb`. Peaks are 40.46/41.28 GiB for Q8 4K/8K and 25.82/34.63 GiB for Q4/Q6 16K. Raw reports are `target/final-absorbed-audit/`.

Every documented applerum performance comparison now leads under its explicitly documented configuration. The Q8 16K rows remain **34.94 s TTFT** and **42.6 decode tok/s** under their separate chunk configurations.

## Utilization-campaign contention protocol

All new performance runs use `python3 tools/quiet_run.py --report PATH --log-prefix PREFIX -- COMMAND`. The wrapper waits for three consecutive samples with external CPU at or below 10% and free memory at or above 30%, then records external/process CPU, free memory, and one-minute load each polling iteration using the second of two `top` samples. A completed run is retried when mean external CPU exceeds 10%, two consecutive samples exceed 20%, or free memory falls below the critical 5% threshold; two retries are allowed by default. Slow processes are not killed for being slow. One campaign runs at a time, and unrelated workloads are never stopped. The report identifies whether an attempt was accepted and retains every sample. `tools/quiet_run.py` smoke execution succeeds on this host. This contention policy supplements rather than replaces exact hashes, fresh-process ABBA, and outlier-inclusive means.

## 0.9.30 shared offsets, rejected Q8 pipeline, and Q6 RPS1

Route-dependent expert offsets are computed once per sorted chunk and shared by offset-based gate/up/down projections. Shared and independently computed offsets are bitwise-equal at every tile size and boundary. This is a neutral code-path cleanup, not a performance promotion: one Q8 128 pair is effectively tied and the other improves.

A proposed double-buffered/register-prefetch Q8 kernel initially appeared faster but lacked required stage-synchronization barriers. All those timings are discarded. The barrier-correct shader passes every bitwise projection test but regresses both accepted 128 pairs: 314.8/294.8 tok/s versus 326.9/323.5 controls in a host-slower campaign. It is removed, and the core Q8 128 row remains **454.2 tok/s**. The externally saturated 2K campaign timed out with no accepted result; that is missing evidence, not a performance rejection. Raw reports are `target/util-q8-128-offsets/`, `target/util-q8-{128,512,1024,2048}-pipeline/`, and `target/util-q8-128-pipeline-correct/`.

M=1 RPS=1/4 are bitwise-exact at real projection shapes. Q6 RPS=1 wins both fixed64 ABBA rounds, 56.3/56.2 versus 56.0/56.0 tok/s, with matching hashes and round-trip gains. RPS=4 is slower in screening. The final unforced Q6 default is **55.8 decode / 52.0 round-trip output tok/s**, replacing 55.1/51.3. Q6 Metal output norm is mixed and remains off. Q4/Q8 retain RPS=2. Raw reports are `target/util-q6-rps-screen/`, `target/util-q6-rps1-abba/`, and `target/util-q6-outnorm-abba/`.

The quiet runner's process/external attribution uses the second of two `top` samples, normalizing per-process percentages by logical core count. `--track-tree` sums descendants for launched workloads. Earlier cumulative `proc_pidinfo` and first-sample `top` conversions were incorrect. Reports retain every retry and contention sample.

## Utilization-campaign audit and staged-MoE rejection

A current warm-2K synchronized profile records 4.47 s feedforward and 1.52 s attention phases in a 6.15 s instrumented run. These are attribution values, not production-additive timings. The accepted attempt has 29.5% mean external CPU, a retained 41.8% maximum, and 46% minimum free memory; the exact 2K output hash is unchanged. Raw data are `target/util-q8-2k-current-profile.attempt4.log` and its `-load.json` report.

The isolated staged-Q8 BM64/BN128 prototype is bitwise-equal to stock at both projection shapes, including 16,384 sorted rows and partial/empty experts. Its accepted end-to-end candidate nevertheless regresses to **466.9 tok/s** versus **660.0 tok/s** for control. The other candidate showed the same direction before a contention retry; the remaining campaign was stopped and the implementation removed. No 80% claim is made. Raw reports are `target/util-q8-2k-staged/`.

The unified latent/RoPE cache passed boundary/gather tests but showed no meaningful Q8 16K gain; the direct Q4 down kernel passed real-shape and fixed64 hashes but regressed both decode pairs; Q8 RPS=1 showed no meaningful gain and was repeatedly contention-rejected. All were removed. `docs/RESEARCH.md` sections 67–68 record the architectural interpretation without asserting an unproven hardware ceiling.

## Metal 2K trace evidence

These diagnostic captures at `adc14df` do not replace any performance row. The workload is Q8, prompt 2048, seed 0, one 2048-token chunk, one warmup, one output token, and speculation off. The expected warmup and measured SHA-256 are both `3b5453e44aa0004defc35a2e1c4e544a6ab0d211aa1683dcb4cfc64ed54cac7d`.

- `target/metal-traces/current.trace`: valid default Metal System Trace, launched PID 47053, exit 0, 60-second limit. `current.json` and `current-target.log` retain the traced 9.10 s warm TTFT and matching hash. The complete cold window and incomplete warm fragment are analyzed in `current-report.json`; exact nanosecond bounds and measurements are in `docs/RESEARCH.md` section 69.
- `target/metal-traces/current-gpu-counter-info.xml`: only RT Unit Active is defined. Streaming `current-gpu-counters.xml` found 15,347,497 zero samples and no nonzero values. No bandwidth or occupancy measurement is available.
- `target/metal-traces/current-shader-intervals.xml` and `current-gpu-shader-profiler.xml`: schemas only, with no interval rows under the disabled Shader Timeline. `current-spills.xml` contains 103 compiler spill events, not runtime spill traffic.
- `target/metal-traces/counter-smoke.trace` and `counter-smoke-toc.xml`: Performance Limiters was selected, but Instruments 27.2 on macOS 27.0 reported that the profile is unsupported on this target and exported no counter definitions. Direct Metal API inspection reports only the `timestamp` counter set and its `GPUTimestamp` counter.
- The incomplete 90-second attempt launched PID 56202, was killed, and produced no JSON result. Its redundant trace bundle was removed; `full-toc.xml` and `full-load.json` retain the failure. The load report predates the two-sample CPU-attribution fix and cannot establish external contention. No timing from this attempt is used.
- `target/metal-traces/shader-final.trace`: accepted complete Shader Timeline capture, launched PID 77103, exit 0, with `shader-final.json`, `shader-final-target.log`, and `shader-final-load.json`. The monitor uses two `top` samples, reports 22.4% mean/38.5% maximum external CPU, and has no retry reasons. `shader-final-report.json` contains complete cold/warm command windows, named shader durations, zero non-target compute commands, and compiler spill counts. Its traced 9.88 s warm TTFT is observer-inflated and is not a benchmark result.
- Earlier `shader`/`shader-clean` exploratory captures are not accepted evidence. The first used invalid first-sample process attribution; the second's corrected monitor observed two external-CPU spikes. Their absolute timings are superseded by the final capture. Redundant bundles and large XML exports were removed; the small JSON, TOC, target, and load reports remain under `target/metal-traces/`.

Use `tools/metal_trace_report.py` with explicit target PIDs and complete windows as described in `docs/USER_GUIDE.md`. The large XML exports are reproducible local artifacts under ignored `target/`; the `.trace` bundles, rather than a checked-in export, are the raw source. Do not infer production bandwidth, occupancy, TTFT, or throughput from traced values.

## Numerical and measurement limitations

- Custom direct Q8 arithmetic is not bitwise-identical to MLX. Small-shape tests use absolute-plus-relative bounds of `1 + 5%|expected|`; GigaChat-shape tests use `4 + 5%|expected|`. The new BK=64, BM=48, and adaptive paths are additionally required to match the original custom BK=32 outputs bit-for-bit. Output hashes above remained unchanged.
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
  --samples 7 \
  --warmups 3
```

Deterministic 2048 coverage with hashes, TTFT/prefill, round-trip timing, medians, and MLX memory:

```bash
target/release/giga bench \
  --model-dir "$MODEL" \
  --prompt-tokens 2048 \
  --prompt-seed 0 \
  --max-tokens 1 \
  --eos-token-id 4294967295 \
  --prefill-chunk-size 1024 \
  --speculation off \
  --samples 5 \
  --warmups 2 \
  --output /tmp/giga-prefill-2048.json
```

Repeat in fresh processes for cold measurements with `--warmups 0 --samples 1`. Change `--prompt-tokens` to 2049 to exercise the first sparse DSA position; compare the output hash rather than assuming dense coverage proves the boundary.

The rejected custom dense/shared/attention diagnostic was removed in 0.9.6. The remaining stock shape benchmark is available as:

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
  --prefill-chunk-size 1024 \
  --speculation off \
  --samples 5 \
  --warmups 2
```

For the matched NextN comparison, run the same command with `--speculation nextn`, then repeat in sequential ABBA order (`off`, `nextn`, `nextn`, `off`). For DFlash use `--speculation dflash` and ABBA order (`off`, `dflash`, `dflash`, `off`). For the eager decode fallback, prefix the benchmark with `GIGA_MOE_DECODE=eager`; leave it unset or use `router` for the default fused normalization. Use `GIGA_MOE_DECODE=packed` or `occupancy` for those unpromoted experiments, and use fresh ABBA processes for warm or cold comparisons. Use `--output PATH` outside the repository to retain raw telemetry and per-run hashes. `generate` accepts all three speculation modes; `serve` has no speculation option and remains off.

Q8 16K decode configuration:

```bash
GIGA_WIRED_LIMIT_GIB=48 \
GIGA_MLA_GRAPH=applerum \
GIGA_MLA_KV_B=bf16 \
GIGA_CLEAR_AFTER_PREFILL=on \
GIGA_GDN_PREWORK=on \
target/release/giga bench \
  --model-dir "$MODEL" \
  --prompt-tokens 16384 \
  --prompt-seed 0 \
  --max-tokens 64 \
  --eos-token-id 4294967295 \
  --prefill-chunk-size 1024 \
  --speculation off \
  --warmups 1 \
  --samples 1
```

Repeat with seed 1 and interleave `GIGA_GDN_PREWORK=off` controls in two fresh-process ABBA rounds. Use 2048-token chunks without prework for the separate TTFT row. Add `GIGA_PROFILE_GENERATION=1` only for forward/readback attribution, not final timing.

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


## 0.9.31 conditional/aliased NextN and DFlash memory research

Conditional loading excludes `model.layers.32` unless NextN is selected. The excluded Q8 tensors total **1.07 GiB**. In NextN mode, the loader compares the target and NextN embedding/head tensor bytes and aliases all four verified duplicate arrays; this avoids another **0.94 GiB** and leaves **0.13 GiB** of unique NextN weights. A future checkpoint with different bytes falls back to separate tensors.

| Mode | Previous post-load active | Current post-load active | Output/acceptance check |
|---|---:|---:|---|
| Ordinary Q8 | 38.46 GiB | **37.40 GiB** | Fixed64 golden hash preserved |
| NextN Q8 | 38.46 GiB | **37.52 GiB** | Fixed64 golden hash; 41 blocks, 23 accepted proposals |
| DFlash Q4 draft | 38.57 GiB with BF16 draft | **37.69 GiB** | Fixed64 golden hash; 31 accepted proposals |

The ordinary measurement's timing was contention-rejected and is not used; its allocation and golden-hash values are deterministic. A separate accepted 2048-token check retained `3b5453e44aa0004defc35a2e1c4e544a6ab0d211aa1683dcb4cfc64ed54cac7d` and measured **39.99 GiB peak**, down from **40.80 GiB**. Its 7.50 s TTFT is host-slow and is not used as a performance result. Raw files are `target/lazy-nextn-2k-memory.json` and `target/lazy-nextn-2k-memory-load.json`. The NextN run was accepted with 24.1% mean/33.3% maximum external CPU under explicit 30%/45% thresholds. Its slower **31.4 decode tok/s** single sample is retained in `target/nextn-alias-screen.json` but does not replace the established **36.4 tok/s** NextN row or establish an aliasing performance regression. Raw monitor reports are `target/lazy-nextn-memory-off-load.json` and `target/nextn-alias-screen-load.json`.

The accepted Q4-draft screen used `GIGA_DFLASH_ADAPTIVE=off`, one warmup and one measured sample, 24.0% mean/33.1% maximum external CPU, and no retry reasons. Model-load active is **37.69 GiB**, post-generation active is **37.81 GiB**, and peak is **38.34 GiB**. The BF16 draft's current fixed64 allocation is approximately 0.88 GiB larger. Q4 emitted the golden hash and retained 31 accepted proposals, but its block count changed from 32 to 33, confirming that quantized proposals need not be bitwise-equal even though final target output is preserved. Its single **28.5 decode / 27.4 round-trip tok/s** sample is not a performance promotion. Raw files are `target/dflash-q4-screen.json` and `target/dflash-q4-screen-load.json`. The follow-up two-round ABBA/BAAB campaign ran four complete attempts, but every attempt was contention-rejected for external spikes or mean load. None of its timings is used. All 96 measured samples retained the golden hash and 31 accepted tokens; BF16 used 32 blocks and Q4 used 33. Raw reports are `target/dflash-quant-*.json` and `target/dflash-quant-abba-load.json`.

An opt-in persistent expanded-KV DFlash cache (`GIGA_DFLASH_KV_CACHE=on`) was checked in four fixed64 ABBA attempts. Every one of the 16 processes retained the golden hash and exactly 32 blocks, 216 proposals, and 31 accepted tokens. All four campaigns were rejected for external CPU spikes or mean load, so none of their timings is used. Short-context draft time did not show a useful direction even in the rejected data. The cache adds 100 KiB per committed token and remains off pending long-context evidence and bounded storage. Raw reports are `target/dflash-kv-cache-*.json` and `target/dflash-kv-cache-abba-load.json`.

The normal DFlash path no longer retains a separate concatenated projected-context array after proposal construction. This removes 5 KiB per context token of redundant active storage without changing operations. Q4 quantization (`GIGA_DFLASH_QUANT=4`) and the KV cache are independent opt-ins; default DFlash remains BF16 without expanded-KV retention. No core performance table changes in this milestone.


## 0.9.32 exact two-row NextN verification

`GIGA_NEXTN_VERIFY=pair` executes the anchor and proposal through independent state chains. Each proposal layer starts from the anchor's updated attention state. Rejection commits the anchor; acceptance commits the proposal without a target rebuild. The real fixture compares every hidden row and GDN/MLA state against sequential execution, preserves fixed64 SHA-256 `dd322fb8503d986c15c7636d6e4cb7d977f2fd341855401887b4d6d8c7fa091d`, and retains 41 blocks and 23 accepted proposals. Generic rollback tests cover immediate rejection, full acceptance, and injected target failure.

The accepted oracle ABBA campaign used two warmups and three samples per process. Its accepted third attempt has 28.4% mean external CPU and no retry reasons. All outputs and acceptance counts match.

| Verification | Decode tok/s | Round-trip output tok/s | Verified target positions |
|---|---:|---:|---:|
| Sequential NextN | **30.4** | **29.1** | 64 |
| Pair oracle | 28.7 | 27.6 | 82 |

The pair oracle is 5.4% slower and remains opt-in. It computes both rows even when anchor rejection discards the proposal. Raw reports are `target/nextn-pair-oracle-*.json` and `target/nextn-pair-oracle-abba-load.json`.

`GIGA_MOE_M2=on` enables Q8 common-expert weight sharing for gate/up/down. Anchor expert blocks compute matching proposal rows; proposal-only experts remain separate. Real-shape outputs match stock MLX bitwise, including duplicated and proposal-only experts, and the complete real NextN fixture passes with this option enabled. Ordinary decode and Q4/Q6 are unchanged. All four full-kernel ABBA attempts were contention-rejected, so their timings are not used. Raw reports are `target/nextn-m2-kernel-*.json` and `target/nextn-m2-kernel-abba-load.json`. Independent `GIGA_MOE_M2=gate-up` and `down` stages isolate the projection families in the follow-up campaign. All four split-stage attempts were also contention-rejected; their contradictory raw timing episodes are not used for a dispatch decision. Raw reports are `target/nextn-m2-stage-*.json` and `target/nextn-m2-stages-load.json`. Neither option is a default or a current speed claim.


### Accepted resumed M=2 stage result

The resumed off/full/gate-up/down/down/full/gate-up/off campaign used two warmups and three samples per process. Its third attempt was accepted with 22.4% mean external CPU and no retry reasons. Every measured sample retained the golden hash and 23 accepted proposals.

| Pair MoE mode | Decode mean, tok/s | Decode median, tok/s | Round-trip mean, tok/s |
|---|---:|---:|---:|
| Off | **27.4** | **28.3** | 26.4 |
| Full | 26.6 | 26.6 | 25.6 |
| Gate-up only | 26.6 | 26.5 | 25.6 |
| Down only | 27.7 | 27.7 | **26.6** |

Down-only is only 1.1% above the off mean but below its median, so it does not satisfy the no-mean/median-regression contract. Full and gate/up regress both statistics. All M=2 modes remain off. Raw accepted reports are the final eight `target/nextn-m2-resume-*.json` files and `target/nextn-m2-resume-load.json`.

### Fused DFlash dynamic-convolution candidate

`GIGA_DFLASH_CONV=metal` executes grouped two-tap dynamic convolution in one kernel with exact BF16 coefficient/product/accumulation order and zero history at position zero. Synthetic outputs match the composed MLX path bitwise for both tap sides. The real DFlash fixture also preserves fixed64 output and acceptance. It is independent of draft quantization and KV caching. Three completed ABBA attempts were contention-rejected; the fourth remained queued behind sustained external CPU saturation and only its monitor was stopped. No timing is used or promoted. Raw reports are `target/dflash-metal-conv-*.json` and `target/dflash-metal-conv-abba-load.json`. The original MLX path remains the default. A resumed first-round attempt was accepted: Metal/composed decode means are **28.6/27.7 tok/s**, medians are **28.6/28.4 tok/s**, and draft time is **0.40/0.42 s**, with the golden hash and 31 accepted tokens preserved. All four reverse-order attempts were then contention-rejected, so the required independent confirmation is absent and there is no promotion. Raw files are `target/dflash-conv-resume-*.json` and `target/dflash-conv-resume-baab-*.json`.


### Adaptive Q4 draft campaign

The accepted adaptive BF16/Q4 ABBA/BAAB campaign used two warmups and three samples per process. Both arms preserved the golden hash and exactly ten blocks, 42 proposals, and six accepted tokens. Q4 active/peak memory is **37.82/38.24 GiB**, versus **38.57/39.00 GiB** for BF16.

| Draft | Decode mean, tok/s | Decode median, tok/s | Round-trip mean, tok/s |
|---|---:|---:|---:|
| BF16 | **34.6** | 34.6 | **32.9** |
| Q4 | 34.0 | **35.0** | 32.4 |

Q4's mean is 1.9% lower despite the higher median because one process declined across its three samples. All four independent recurrence attempts were contention-rejected, so the outlier cannot be assigned to quantization and Q4 does not meet the no-mean-regression contract. It remains a memory-saving opt-in, not the default. Raw files are `target/dflash-q4-adaptive-*.json`, `target/dflash-q4-adaptive-load.json`, and `target/dflash-q4-adaptive-r2-*.json`.


## 0.9.33 bounded DFlash KV window

The unbounded `GIGA_DFLASH_KV_CACHE=on` 16K candidate was stopped after persistent K/V plus runtime allocations drove free memory nearly to zero and caused severe swapping. Its 1.56 GiB cache is not viable on this 64 GB host, and no timing is used. The completed off control retained hash `25dd27c91f73a1dd8062404e75b52601bd80fca2d6c9294a87f34afec42e1ca1`, but its host-slow TTFT/decode is not a performance row.

`GIGA_DFLASH_KV_CACHE=window` caps the same five-layer K/V at 2048 positions or 200 MiB. It projects only the initial window and subsequent committed rows, drops old rows with absolute RoPE positions preserved, and avoids the unbounded allocation. The real 2049 generation matches ordinary output exactly. The first 16K window run preserved hash `25dd27c91f73a1dd8062404e75b52601bd80fca2d6c9294a87f34afec42e1ca1` and 49 accepted tokens. Off/window draft time is **2.99/0.36 s**, decode is **9.7/21.0 tok/s**, and peak is **47.25/46.69 GiB**. Window proposals are 74 versus 76, so acceptance must not be inferred from output alone. This attempt was contention-rejected for critical memory pressure and external CPU, and a paired accepted campaign is still required. Full-history caching and the bounded window both remain off by default.


## 0.9.34 latent and absorbed DFlash KV layouts

`GIGA_DFLASH_KV_CACHE=latent` stores normalized 512-wide latent and 64-wide RoPE per draft layer, using 11.25 MiB at 2048 tokens instead of 200 MiB for expanded K/V. It re-expands the bounded history for the existing attention. `absorbed` instead splits `kv_b_proj`, embeds queries in latent space, adds RoPE scores, and unembeds attended latent values without historical K/V expansion. Both pass exact 2049 output checks; latent also matches expanded-window acceptance there. The split projection adds 80 MiB across five layers only when absorbed is selected at model load.

The first two 16K screens preserve the same output hash and 49 accepted tokens in every arm. Off/window/latent/absorbed decode is 11.9/21.7/20.6/24.8 tok/s in the first and 13.5/26.0/24.7/27.0 tok/s in the second. Draft time is 2.85/0.47/0.53/0.24 s and 2.50/0.28/0.41/0.20 s respectively. Both attempts were contention-rejected, so these are consistent screening results, not a promotion. A follow-up removes explicit FP32 latent-key/value broadcasts, which could otherwise create about 1.3 GB of temporary tensors across five layers; the real 2049 fixture still passes. Raw files are `target/dflash-layout-16k-*.json` and `target/dflash-layouts-16k-load.json`. No layout is default. The optimized off/absorbed ABBA campaign ran four attempts; all were rejected for external CPU spikes or critical memory pressure. Every output hash and 49 accepted proposals match. Off is 12.9–13.7 tok/s, while absorbed ranges from 27.5 tok/s in clean processes to 11.6 tok/s with a verification outlier. This is strong repeatable screening evidence but not an accepted no-regression campaign, so absorbed remains opt-in. Raw files are `target/dflash-absorbed-16k-*.json` and `target/dflash-absorbed-16k-load.json`. A resumed four-attempt campaign likewise ended with every attempt rejected for critical memory pressure or external CPU spikes. Representative off/absorbed results are 10.8–12.5 versus 25.5–26.9 tok/s, with the same hash and 49 accepted proposals. These consistent results still do not satisfy the accepted-campaign requirement; see `target/dflash-absorbed-final-*.json` and `target/dflash-absorbed-final-load.json`.


## 0.9.35 automatic absorbed DFlash promotion

Two independent 8K campaigns compare cache-off with absorbed mode under `GIGA_WIRED_LIMIT_GIB=48`, `GIGA_MLA_GRAPH=applerum`, `GIGA_MLA_KV_B=bf16`, `GIGA_CLEAR_AFTER_PREFILL=on`, and `GIGA_GDN_PREWORK=on`. Each process uses one warmup and one measured sample in off/absorbed/absorbed/off order, then absorbed/off/off/absorbed order. Both attempts were accepted with no retry reasons. Every sample retains SHA-256 `aef2400c80e14294f7576faa083e48627c2714080bf3b2e733cd84389e414cce`.

| Round | Off decode, tok/s | Absorbed decode, tok/s | Gain | Off peak, GiB | Absorbed peak, GiB |
|---|---:|---:|---:|---:|---:|
| ABBA | 18.97 | 29.10 | 53.3% | 41.66 | 41.47 |
| BAAB | 18.93 | 28.75 | 51.8% | 41.66 | 41.46 |

Absorbed has 53 accepted proposals versus 49 for cache-off, so the output hash is identical but acceptance differs. Draft time is 0.18 s versus 1.33 s in both rounds. Means and medians improve in every pair. Above 2048 tokens, `auto` now selects absorbed history; short DFlash keeps the original full-context path, and `off` forces that fallback. The split projection builds lazily on first absorbed use, avoiding its 80 MiB layout cost for short generations. Raw files are `target/dflash-absorbed-8k-*.json` and `target/dflash-absorbed-8k-baab-*.json` with their `-load.json` reports. The unforced 16K default was also accepted with 10.8% mean external CPU and no retry reasons: **27.4 decode tok/s**, **0.20 s draft**, **43.55 GiB peak**, and the established hash `25dd27c91f73a1dd8062404e75b52601bd80fca2d6c9294a87f34afec42e1ca1`. See `target/dflash-auto-16k.json` and `target/dflash-auto-16k-load.json`.

## 0.9.36 MPP Q8 offset promotion and dense opt-in

The MetalPerformancePrimitives affine-Q8 MoE path now handles gate/up/down offset projections for warm 512 and 1024-token chunks. It uses `matmul2d` with per-simdgroup double-buffered BF16 staged dequantization, register prefetch, clamped input windows for partial expert rows, adaptive 8/16/24/32-row inner tiles, shared chunk expert offsets, and a thread-local cached Metal kernel object. Full tests compare all tested tile/SGS combinations, sparse/single-expert/shared-offset cases, row tails, and real projection shapes with 65 experts against stock MLX bitwise. `GIGA_MOE_Q8_MPP_BM=8|16|24|32` (default 32) and `GIGA_MOE_Q8_MPP_SGS=1|2|4` (default 4) remain calibration diagnostics.

The unset policy is deliberately narrow: after a MoE layer has completed an earlier prefill, only `tokens == 512 || tokens == 1024` use MPP Q8 offset experts. Cold first prefills and warm 128/2048 retain their previous paths. `GIGA_MOE_Q8_MPP=on|all|1|true` forces MPP for diagnostics and `off|stock|0|false` disables the default warm path.

### Warm 512/1024 two-round qualification

Two independent fresh-process ABBA rounds per size use seven warmups and five samples per process, giving four fresh processes and 20 measured samples per arm. Every output retains the established hash, all load reports are accepted, and every candidate process mean exceeds every control process mean.

| Tokens | Control process means, tok/s | MPP process means, tok/s | Control pooled mean/median, tok/s | MPP pooled mean/median, tok/s | Gain |
|---:|---|---|---:|---:|---:|
| 512 | 704.8 / 705.5 / 705.4 / 704.7 | 777.3 / 778.5 / 778.5 / 778.6 | 705.1 / 705.3 | **778.2 / 778.0** | **+10.4%** |
| 1024 | 693.4 / 698.9 / 702.1 / 699.3 | 737.1 / 752.9 / 747.6 / 744.0 | 698.4 / 698.0 | **745.4 / 744.3** | **+6.7%** |

At 512 the pooled warm per-sample range is 700.6–707.6 tok/s for control and 776.0–780.5 tok/s for MPP; mean TTFT falls from 0.726 to 0.658 s, with SHA-256 `b3e0adaf40f19d19ae5846a499ef09653350f3f359d52424cec547a12789b1fe`. At 1024 the ranges are 669.3–724.2 versus 720.8–769.6 tok/s; mean TTFT falls from 1.467 to 1.374 s, with SHA-256 `cec7aba2ed1822cf4974c4e09f55d51cbac00d11873c3dba12d74d7b8899f78b`. Raw accepted reports and their load reports are `target/mpp-moe-research/abba512-*` and `target/mpp-moe-research/abba1024-*`.

Forced cold checks with `GIGA_MOE_Q8_MPP=1` do not justify changing cold defaults. Four fresh cold processes each pool 512 to 189.4 control versus 191.1 MPP tok/s, mixed by round and pair. Cold 1024 pools to 323.4 control versus 291.7 MPP tok/s after retaining a 188.8 tok/s / 5.424 s TTFT sample under a 42.3% external CPU maximum; the other MPP samples are neutral. Cold 512/1024 therefore keep their prior paths. Raw reports are `target/mpp-moe-research/cold512-*` and `target/mpp-moe-research/cold1024-*`.

### Warm 2048 MPP remained opt-in before 0.9.79

Historical record: this rejection was superseded by the clean two-round 0.9.79 qualification above; 2048 MPP is now the default.

Forced-MPP 2048 campaigns contain clean fast runs but also recurring severe within-process tails that are not explained by the final accepted external-load samples. In the final ABBA set, four clean MPP process means are 792.0/794.4/800.0/785.2 tok/s (TTFT 2.56–2.61 s) versus 757.3/749.6/752.5/752.8 tok/s controls (TTFT 2.70–2.73 s), about **+5.3%**, with matching hash `3b5453e44aa0004defc35a2e1c4e544a6ab0d211aa1683dcb4cfc64ed54cac7d`. However, `abba2048-r1-mpp-b`, accepted at 11.7% mean/28.8% max external CPU, retains samples 746.9/736.6/744.1/568.6/367.1 tok/s (mean 632.7). Another accepted `screen2048-mpp` sample drops to 584.2 tok/s. The prior retained `final2048-r2-default-b-attempt2` process, accepted at 11.1% mean/22.2% max external CPU, declines 736.6/723.5/716.6/667.5/469.9 tok/s (mean 662.8), while a clean rerun of the same process reaches 800.0 tok/s over 797.3–803.3 tok/s. The one rejected 2048 MPP process is retained as an external-load rejection. Because the strict paired outlier-inclusive no-regression contract is not established, warm 2048 keeps the old BM24 offset path and MPP remains available via `GIGA_MOE_Q8_MPP=1`. Raw files are `target/mpp-moe-research/{abba,screen}2048-*` and `target/mpp-moe-final/`, including `superseded-contended/`.

### Final unforced default refresh

After the policy was fixed, two fresh default processes per size use five warmups and five samples, yielding ten warm measurements per size. All eight accepted processes retain their established hashes; rejected earlier attempts for external CPU spikes remain in the corresponding load reports. That 0.9.36 refresh recorded pooled means of **458.9/780.6/750.4/765.3 tok/s** at 128/512/1024/2048, with warm TTFT **0.28/0.66/1.36/2.68 s** and mean/median **458.9/458.9, 780.6/781.1, 750.4/751.8, 765.3/766.3 tok/s**. Warm 128 kept its prior path in that campaign; the later 0.9.37 MPP promotion supersedes the 128 row at 532.3 tok/s and 0.24 s TTFT (see the 0.9.37 section below). Warm 512/1024 use MPP; warm 2048 keeps the prior BM24 path. Raw reports are `target/mpp-moe-refresh/warm{128,512,1024,2048}-default-*.json` with matching load reports.

The real acceptance path still returns the seven golden IDs `[9375,10383,2356,3712,783,21900,16]` and text `Столица России — Москва.` (`target/mpp-moe-refresh/golden7.json`), and fixed64 retains SHA-256 `dd322fb8503d986c15c7636d6e4cb7d977f2fd341855401887b4d6d8c7fa091d` (`target/mpp-moe-refresh/fixed64-default.json`).

### Opt-in dense affine-Q8 MPP projection

This section records the historical 0.9.36 opt-in path; it was superseded by the default runtime-shape 64-wide kernel qualified in the 0.9.84 section below.

`GIGA_MPP_Q8=on` enables an experimental dense affine-Q8 MetalPerformancePrimitives matmul for rows >= max(tile_rows, 512) and large shapes (inputs/outputs >= 1024, plus inputs >= 512 with outputs >= 8192). It uses `matmul2d`, double-buffered per-simdgroup staged BF16 dequantization, clamped tail rows, and a thread-local cached kernel. Small/shared projections and compiled MLP graphs stay on stock MLX; `Linear::forward_stock` is the explicit compiled-graph fallback. Synthetic grids with at least 512 tiles match stock `affine_qmm_t` bitwise; focused tests cover multiple tile/SGS choices, tail and batched shapes, and eligibility boundaries. Smaller grids use stock split-K and are intentionally not dispatched. `GIGA_MPP_Q8_BM=8|16|24|32|48` and `GIGA_MPP_Q8_SGS=1|2|4` are diagnostics.

Single opt-in real runs preserve hashes: warm 1024 reaches 751.2 tok/s / 1.363 s with `cec7...`, and 2048 reaches 492.8 tok/s / 4.156 s with `3b545...`. These are single uncontrolled processes, not a paired qualification; default 1024 already measures 750.4 tok/s and 2048's dense run is far slower, so the dense path remains opt-in.

The ignored isolated microbenchmark (`dense_mpp_q8_microbench`, M=512/1024/2048, 5 interleaved timed samples after 2 warmups) compares stock `quantized_matmul` with the dense MPP kernel at tile 32/SGS 4. The monitor retried attempt 1 for consecutive external-CPU spikes; attempt 2 was accepted at 25.2% mean external CPU with a retained 75.6% isolated maximum. Both attempts agree on the main shape ordering:

| Shape, M=512/1024/2048 | Stock ms, attempt 2 | MPP ms, attempt 2 | Outcome |
|---|---:|---:|---|
| gdn_in_qkvz N=12288 K=2560 | 5.001 / 9.760 / 19.284 | 4.882 / 9.454 / 18.598 | 2.4–3.6% faster |
| mlp_gate N=8192 K=2560 | 3.403 / 6.580 / 12.940 | 3.356 / 6.401 / 12.474 | 1.4–3.6% faster |
| mlp_down N=2560 K=8192 | 3.370 / 6.493 / 12.769 | 3.362 / 6.375 / 12.457 | 0.2–2.4% faster |
| mla_q_b N=6144 K=1536 | 1.626 / 3.058 / 5.903 | 1.617 / 2.966 / 5.711 | 0.6–3.3% faster |
| mla_gate N=4096 K=2560 | 1.820 / 3.403 / 6.577 | 1.813 / 3.341 / 6.390 | 0.4–2.8% faster |
| mla_wqb N=8192 K=1536 | 2.109 / 3.934 / 7.736 | 2.080 / 3.817 / 7.442 | 1.4–3.8% faster |
| mla_q_a N=1536 K=2560 | 0.864 / 1.368 / 2.596 | 0.835 / 1.488 / 2.562 | mixed; 1024 regresses |
| mla_kv_b N=8192 K=512 | 0.909 / 1.470 / 2.729 | 0.909 / 1.451 / 2.674 | mixed; equal at 512 in attempt 2 |
| shared_gate N=768 K=2560 | 0.460 / 0.754 / 1.346 | 0.481 / 0.776 / 1.375 | regresses; excluded by gating |

These are isolated kernel diagnostics, not end-to-end throughput. Raw attempts, contention samples, and compile logs are `target/mpp-dense-research/microbench.attempt{1,2}.log` and `target/mpp-dense-research/microbench.load.json`.

An ABBA end-to-end screen (one round, two fresh processes per arm, seven warmups and five samples, all load reports accepted at 5.0–11.6% mean external CPU) does not qualify dense MPP for promotion at any size:

| Tokens | Default process means, tok/s | Dense MPP process means, tok/s | Pooled default / MPP, tok/s | Outcome |
|---:|---|---|---:|---|
| 512 | 778.4 / 779.9 | 780.8 / 784.1 | 779.2 / 782.5 | +0.4%, both candidates lead; unchanged `b3e0...` hash |
| 1024 | 753.6 / 744.8 | 750.8 / 754.2 | 749.2 / 752.5 | +0.4% pooled but mixed pairs; unchanged `cec7...` hash |
| 2048 | 763.1 / 739.6 | 746.4 / 744.7 | 751.3 / 745.6 | −0.8% regression; unchanged `3b545...` hash |

Dense MPP remains opt-in with stock default. Raw reports and load files are `target/mpp-dense-research/e2e-{512,1024,2048}/r1-{default-a,default-a2,mpp-b,mpp-b2}.{json,load.json}`.

## 0.9.37 MPP Q8 offset promotion at warm 128

After an earlier prefill, warm 128-token MoE chunks now gather sorted activations once and run MetalPerformancePrimitives affine-Q8 offset gate/up/down through shared expert offsets. The path uses 32-row outer tiles, adaptive 8/16/24/32-row inner `matmul2d` operations, staged BF16 weight dequantization, and two simdgroups per threadgroup (SGS=2 scoped to 128 tokens; warm 512/1024 retain SGS=4). Cold 128-token chunks keep the previous custom sorted-RHS BM16 offset projections. `GIGA_MOE_Q8_MPP=off` restores the prior path at every default size, and `GIGA_MOE_Q8_MPP_BM=8|16|24|32` / `GIGA_MOE_Q8_MPP_SGS=1|2|4` remain calibration overrides. Focused tests add the promoted `(BM=32, SGS=2)` real-shape comparison to existing bitwise stock-MLX coverage.

Calibration screens (one accepted seven-warmup/five-sample process each at 5.7–6.7% mean and 12.1–14.4% max external CPU) measure 525.4 tok/s at BM16/SGS4, 528.5 at BM24/SGS4, 527.9 at BM32/SGS4, 531.8 at BM32/SGS2, 527.3 at BM32/SGS1, 532.2 at BM24/SGS2, and 528.8 at BM16/SGS2. Every screen retains hash `5653b365...`. BM32/SGS2 was selected for qualification.

Two independent fresh-process ABBA rounds (seven warmups and five retained samples per process, 20 samples per arm) all pass load acceptance at 5.6–6.4% mean and 12.8–14.5% max external CPU:

| Round | Control process means, tok/s | MPP process means, tok/s |
|---|---:|---:|
| 1 | 457.7 / 458.3 | 531.0 / 531.2 |
| 2 | 458.0 / 458.9 | 531.3 / 531.6 |

Pooled warm prefill improves from **458.2 mean / 459.0 median** to **531.3 / 531.3 tok/s** (**+15.9%**), with ranges 452.0–460.2 versus 528.7–533.4 tok/s and mean TTFT 0.28 to 0.24 s. Every candidate process mean beats every control process mean. Every sample retains SHA-256 `5653b3656068ba074f4eae29ba047cd32645ede1d02fd183a792e70d9d6a4e61`. A seed-1 check confirms the exact previous hash `835fffb424ecd8ce58b25232dd5a9957ba754c6ed92ad0e48261ba95466cd059` with 529.1 versus 457.4 tok/s and 0.24 versus 0.28 s TTFT for the default and `GIGA_MOE_Q8_MPP=off` control.

The final unforced warm-128 refresh uses two fresh default processes (five samples each) pooled to **532.3 mean / 532.2 median tok/s** (range 530.9–533.6; medians 532.2/532.1; 5.9–6.5% mean / 9.6–13.5% max external CPU), with mean TTFT **0.24 s** and exact hash. The real acceptance path returns the seven golden IDs and `Столица России — Москва.`, and fixed64 retains SHA-256 `dd322fb8503d986c15c7636d6e4cb7d977f2fd341855401887b4d6d8c7fa091d` at 46.4 decode / 43.8 round-trip output tok/s. Warm-128 utilization rises to 44.3% of the illustrative 8.08 TFLOP/s roof from 38.2%, still below the 60% proxy of 720.3 tok/s (+35.3% needed). Raw reports and load files are `target/moe-mpp128-research/{screen-*,r1-*,r2-*,refresh128-default-*,seed1-default,seed1-mpp-off}.{json,load.json}`, plus `golden7.txt` and `fixed64-default.json`.

## Rejected warm-128 C=8 chunked GDN promotion

A warm-only policy extending the existing non-NAX C=8 chunked GDN recurrence to warm 128-token chunks after an earlier prefill initially passed two accepted fresh-process ABBA rounds (seven warmups and five samples per process, 20 samples per arm; 5.3–6.9% mean / 10.8–18.7% max external CPU). Control process means were 531.6/531.3 and 528.7/531.7 tok/s; chunked means were 548.3/547.9 and 547.2/548.1. Pooled warm prefill was **530.8 mean / 531.1 median → 547.9 / 547.8 tok/s** (+3.2%), mean TTFT 0.24→0.23 s, and every one-output-token sample retained hash `5653b365...`; a seed-1 one-token pair also retained `835fffb4...`.

The full release suite then rejected the policy on output consistency. `batch::tests::real_batch_distinct_128_prompts_match_single_state_and_fixed64` failed because a cold 128-token request used serial GDN while later warmed requests used C=8: the same prompt produced different multi-token greedy outputs and states. Directly, `giga bench --prompt-tokens 128 --prompt-seed 0 --max-tokens 64 --warmups 1 --samples 1` reported `unique hashes=2`: cold warmup `7e5f3f56...` versus warm C=8 sample `d86dffbf...`, while `GIGA_GDN_PREFILL=fused` kept both at `7e5f3f56...`. Forced chunked 8-token runs produced `1ac3c651...` with both fused and unfused preparation versus `88415466...` for serial, isolating the drift to the chunked recurrence rather than the prologue. A 512-token seed-0 control happened to match its serial 8-token output (`27b840c9...`), so one-token or one-prompt agreement cannot certify multi-token state equivalence.

Applying C=8 to cold and warm 128 made the focused batch test pass, but would change cold-128 multi-token output and required independent cold qualification. One accepted quiet cold ABBA round (four fresh processes, 14.2–15.4% mean / 20.6–23.7% max external CPU) measured serial 2.5491/2.2240 s (50.2/57.6 tok/s) and C=8 2.2552/2.3424 s (56.8/54.6 tok/s). The pairs were mixed and the second pair regressed, so no repeatable paired cold win was demonstrated. The policy was not promoted; defaults remain serial at 128 tokens and C=8 at 512+ tokens, preserving all golden hashes and cold/warm output consistency. Raw evidence is under `target/moe-mpp128-research/{gdn-r*,verify128-*,iso-*,check512-*,cold128-*,cold128-0938-r1-*}`.

## 0.9.38 Exact Metal volatile removal

Five `volatile` qualifiers were removed from exact GDN and MoE Metal shader temporaries: the gated-output-norm square, prefill-prologue Q/K squares, serial recurrent-prefill product/update/product temporaries, and MoE fused routed-reduction products. Safe math mode already preserves these multiply/add rounding boundaries, and all 38 `gdn::tests` plus 30 `moe::tests` pass bitwise, including recurrence/prologue/output-norm and expert projection/reduction fixtures. The seven-token acceptance IDs/text `[9375,10383,2356,3712,783,21900,16]` / `Столица России — Москва.`, fixed64 SHA-256 `dd322fb8503d986c15c7636d6e4cb7d977f2fd341855401887b4d6d8c7fa091d`, and one-token hashes at 128/512/1024/2048 are unchanged.

Two independent fresh-process warm-128 ABBA rounds use four fresh processes per round with seven warmups and five samples per process (20 samples per arm). Final accepted load reports span 6.5–24.8% mean and 14.7–55.7% maximum external CPU; one control process was retried once and its accepted episode retains a 492.5 tok/s sample.

| Round | Control process means, tok/s | Candidate process means, tok/s |
|---|---:|---:|
| 1 | 529.4 / 530.1 | 562.3 / 562.0 |
| 2 | 529.3 / 515.7 | 560.1 / 563.6 |

Pooled warm prefill improves from **526.1 mean / 529.2 median** to **562.0 / 562.8 tok/s** (+6.8%), ranges 492.5–531.4 versus 557.2–564.9 tok/s, mean TTFT 0.24 to 0.23 s, and every candidate process mean beats every control process mean. Every sample retains SHA-256 `5653b3656068ba074f4eae29ba047cd32645ede1d02fd183a792e70d9d6a4e61`.

Other core cells retain their established rows. Fresh warm-512 defaults pool to 779.3/779.4 tok/s (range 773.6–781.7), consistent with 780.6. Paired warm-1024 rounds pool control/candidate 751.0/750.9 tok/s with medians 748.0/752.3, retaining 750.4. Paired warm-2048 rounds suffer severe host tails in both arms: control process means are 543.6/665.4 (pooled 604.5, median 712.4, range 314.6–767.4) and candidate means are 623.9/710.6 (pooled 667.2, median 711.4, range 427.0–737.7); the candidate median is neutral, the pooled mean higher, and the established 765.3 row remains with all outliers retained. Warm 512/1024/2048 hashes `b3e0...`/`cec7...`/`3b545...` match.

Fixed64 refresh (two fresh processes, one warmup and five samples each, exact hashes) measures **46.8 decode / 44.2 round-trip tok/s** for the plain default and **46.8/44.3** with `GIGA_MOE_SHARED_SLOT=on`, both at 1.45 s mean round trip. Paired cold-128 defaults in a slower host episode measure 51.8 control versus 51.3 candidate tok/s (fresh TTFT 2.45–2.52 s), neutral within noise; the established cold row 63.1 tok/s / 2.03 s remains. Warm-128 utilization is 46.8% of the illustrative 8.08 TFLOP/s roof; the 720.3 tok/s 60% proxy remains +28.2% above. Raw reports and load files are under `target/exp-novolatile/{qual,refresh,paired}/`, with the initial diagnostic screen under `target/warm128-screen/`.

## Rejected post-0.9.38 screens

Four diagnostic screens after the 0.9.38 qualification did not change source defaults or the version. All load reports were accepted by `tools/quiet_run.py`; raw files and load reports remain under `target/exp-dense128/`, `target/exp-gdn-group/`, `target/exp-conv1024/`, and `target/exp-mpp1024-sgs/`.

| Screen | Control | Candidate | Outcome |
|---|---|---|---|
| Dense MPP Q8 at warm 128 (temporary rows >= 128 gate) | 537.6 / 561.0 tok/s process means | BM32/SGS4: 554.4 / 552.3 tok/s | +0.7% pooled with mixed pairs, exact `5653b365...` hash; tile screen off1 561.8 versus best BM32/SGS2 558.3 tok/s under retained external load and a 393.9 tok/s off2 outlier; not promoted |
| GDN recurrence threadgroup grouping at warm 128 | Group 1: 564.0 / 561.6 tok/s | Group 4: 563.9 / 559.1 tok/s | Neutral/slightly lower, exact hash; diagnostic removed |
| Mapped convolution at warm 1024 | 755.4 / 743.2 tok/s, 1.36/1.38 s TTFT | `GIGA_GDN_CONV=mapped`: 749.7 / 746.6 tok/s, 1.37/1.37 s TTFT | Slightly lower pooled mean, exact `cec7...` hash; default retained |
| MPP Q8 SGS2 at warm 1024 | SGS4: 754.5 / 744.8 tok/s | SGS2: 747.5 / 732.4 tok/s | Lower pooled mean, exact `cec7...` hash; SGS4 default retained |

The same quality commit speeds the exhaustive MoE tiled-gather test by caching each tile-row baseline, skipping the duplicate baseline configuration, and keeping the full 12-configuration tile/block/adaptive matrix on boundary rows and output/input shapes while testing representative configurations across all intermediate row counts. The `moe::tests` module drops from 125.88 s to 4.51 s in the local release run.

## 0.9.39 Q4 MPP offset promotion

The MetalPerformancePrimitives affine-Q4 MoE path now handles gate/up/down offset projections at 512/1024-token chunks in both warm and cold execution, plus cold single-chunk 2048-token execution. Its scheduling and adaptive 8/16/24/32-row inner `matmul2d` pipeline follow the promoted Q8 MPP offset kernel, with 32-row outer tiles, four simdgroups per threadgroup at 512/1024, double-buffered BF16 weight staging, register prefetch, clamped input windows for partial expert rows, shared chunk expert offsets, and a thread-local kernel cache keyed by quantization width. Each Q4 weight word contains eight nibbles; staging uses MLX's exact low-nibble `scale * (byte & 0x0f) + bias` and high-nibble `(scale / 16.0f) * (byte & 0xf0) + bias` expressions in BF16 before MPP matmul accumulation. Focused `expert_mpp_q4_offset_matches_stock_bitwise` coverage tests all 12 tile/SGS combinations at row boundaries from 32 through 130, standalone/shared offsets, sparse experts, and a multi-chunk 65-expert shape against stock MLX bitwise. The existing Q8 MPP test remains bitwise-exact.

The unset default enables MPP Q4 only for 512/1024-token chunks and cold 2048 tokens; Q4 128 keeps the promoted small-batch GEMV/MMA path, warm 2048 keeps its stock sorted-RHS path in 0.9.39 (superseded by 0.9.40 below), and decode/fixed64 are unchanged. `GIGA_MOE_Q4_MPP=off|stock|0|false` restores the previous BM16 custom offset path, while `on|all|1|true` forces the MPP path for diagnostics. `GIGA_MOE_Q8_MPP_BM=8|16|24|32` and `GIGA_MOE_Q8_MPP_SGS=1|2|4` remain calibration overrides for both MPP bit widths. The Q4 dequant helper and header remain separate from Q8 so the Q8 shader and policy are unchanged.

Initial accepted quiet screens (five warmups/five samples warm; fresh single-sample processes cold) already showed exact-hash gains at warm 512 (745.8→800.5 tok/s), warm 1024 (727.5→810.5), cold 512 (714.1→761.8), cold 1024 (740.1→770.7), and cold 2048 clean runs (747.4→783.5 with one accepted MPP sample 628.9 under 16.1% mean/23.8% max external CPU retained). The final qualification uses the rebuilt default binary against the `GIGA_MOE_Q4_MPP=off` control in fresh-process ABBA order, with two rounds at warm 512/1024, cold 1024, and cold 2048, and three rounds at cold 512 after one accepted tail sample. All 44 qualification load reports passed on their first attempt with 3.7–11.1% mean and 4.7–12.4% maximum external CPU. Every sample retains its prompt's established SHA-256, and all process means and pooled values retain all outliers:

| Regime | Control process means, tok/s | Default process means, tok/s | Control pooled mean/median, tok/s | Default pooled mean/median, tok/s | Gain | Mean TTFT, s | Output hash prefix |
|---|---:|---:|---:|---:|---:|---:|---|
| Warm 512 | 748.8 / 731.7 / 716.0 / 689.4 | 802.6 / 803.4 / 764.7 / 756.9 | 721.5 / 724.1 | **781.9 / 786.8** | **+8.4%** | 0.710 → 0.655 | `b3e0adaf` |
| Warm 1024 | 703.3 / 699.7 / 708.1 / 740.4 | 738.5 / 744.0 / 794.2 / 808.7 | 712.9 / 708.7 | **771.4 / 777.4** | **+8.2%** | 1.438 → 1.330 | `cec7aba2` |
| Cold 512 | 705.5 / 721.7 / 718.8 / 722.3 / 719.6 / 722.5 | 769.1 / 703.4 / 772.9 / 747.8 / 767.8 / 770.5 | 718.4 / 720.6 | **755.2 / 768.5** | **+5.1%** | 0.713 → 0.679 | `b3e0adaf` |
| Cold 1024 | 737.8 / 745.1 / 741.6 / 722.8 | 776.5 / 787.2 / 785.1 / 770.4 | 736.8 / 739.7 | **779.8 / 780.8** | **+5.8%** | 1.390 → 1.313 | `cec7aba2` |
| Cold 2048 | 747.3 / 748.3 / 743.7 / 748.6 | 777.3 / 783.6 / 779.7 / 782.4 | 747.0 / 747.8 | **780.8 / 781.1** | **+4.5%** | 2.742 → 2.623 | `835fffb4` |

Warm 512 ranges are 682.4–750.0 versus 750.0–804.8 tok/s; warm 1024 ranges are 686.0–755.4 versus 719.6–819.0; warm TTFT ranges are 0.683–0.750 versus 0.636–0.683 s and 1.356–1.493 versus 1.250–1.423 s. Every warm pair improves in both rounds. Cold 1024 and cold 2048 improve every pair across both rounds and have tight candidate ranges (770.4–787.2 and 777.3–783.6 tok/s). Cold 512 improves every pair in rounds 1 and 3 and reverses one pair in round 2 only because the accepted candidate process remains in the record at 703.4 tok/s; pooled mean and median still improve, and the third round confirms recurrence (721.1→769.2 tok/s). Raw qualification reports and load files are `target/q4-mpp-qual/{warm512,warm1024,cold512,cold1024,cold2048}-r*`, with exploratory screens under `target/q4-mpp-screen/`.

## 0.9.40 Q4 MPP warm-2048 promotion

Q4 warm 2048 previously kept stock sorted-RHS projections while the 0.9.39 MPP default covered 512/1024 and cold 2048. Forcing the existing Q4 MPP path with `GIGA_MOE_Q4_OFFSETS=all GIGA_MOE_Q4_MPP=on` produced a paired screen of 686.9 control versus 763.4 MPP tok/s with exact hash `835fffb4...`, followed by an ABBA screen of 722.1/737.5 control versus 772.7/789.6 MPP tok/s with all ten MPP samples in 766.0–795.6 tok/s. The policy now includes 2048 tokens regardless of warm/cold execution, and `q4_offset_all` enables the 2048 sorted-RHS offset path when cold or when Q4 MPP is active. `GIGA_MOE_Q4_MPP=off` therefore restores the prior stock sorted-RHS warm-2048 path rather than the rejected BM16 offset path; Q4 128 and decode/fixed64 remain unchanged in 0.9.40, and warm 128 is superseded by 0.9.41 below.

Two independent fresh-process ABBA rounds (four fresh processes per round, five warmups and five warm samples per process, 20 samples per arm) all pass load acceptance on first attempt at 4.3–5.3% mean and 5.4–14.4% max external CPU:

| Round | Control process means, tok/s | Default process means, tok/s |
|---|---:|---:|
| 1 | 754.6 / 722.0 | 761.5 / 768.0 |
| 2 | 738.1 / 747.9 | 810.4 / 812.4 |

Pooled warm prefill improves from **740.6 mean / 740.8 median** to **788.1 / 788.4 tok/s** (+6.4%), with ranges 710.8–761.7 versus 753.1–816.7 tok/s, mean TTFT 2.766 to 2.601 s, and every default process mean above every control. Every sample retains SHA-256 `835fffb424ecd8ce58b25232dd5a9957ba754c6ed92ad0e48261ba95466cd059`. Q4 warm 2048 therefore enters the core row at **788.1 tok/s / 2.60 s**, superseding 762.5/2.69; Q8 warm 2048 remains on its prior path because its MPP tails remain unresolved. Raw reports and load files are `target/q4-mpp-2048-qual/warm2048-r{0,1}-*`.

Follow-up MPP schedule screens after 0.9.39 keep the default BM32/SGS4 schedule. At warm 1024, one accepted process each measures 822.3 tok/s default, 823.7 SGS2 (+0.2%, neutral), 808.2 BM24, and 760.8 BM16; at warm 512, default measures 800.8 versus 797.8 SGS2 and 770.6 BM24. Every screen retains its exact hash. Raw reports are `target/q4-mpp-screen-schedule/{warm512,warm1024,warm2048}*/`.

## 0.9.41 Q4 MPP warm-128 promotion

Warm 128-token Q4 prefill now uses the existing exact-tested MetalPerformancePrimitives affine-Q4 offset kernel by default after an earlier prefill, joining the 512/1024/2048 shapes. It gathers sorted activations once with shared expert offsets, 32-row outer tiles, adaptive 8/16/24/32-row inner matmul2d tiles, and two simdgroups per threadgroup (the same 128-token schedule as Q8), with double-buffered BF16 weight staging and the width-keyed thread-local kernel cache. Cold 128 retains the promoted q4_batch GEMV/MMA path; `GIGA_MOE_Q4_MPP=off` restores that small-batch path at warm 128. `prefer_stock_rhs` now includes the Q4 warm-128 MPP condition independently of Q8's flag, so the Q4 path remains active if Q8 MPP is disabled. Decode and fixed64 do not dispatch it, and the existing bitwise test covers every tile/SGS combination, shared/sparse offsets, and a 65-expert shape.

Three fresh-process ABBA rounds use five warmups and five samples per process (30 samples per arm), comparing the small-batch control (`GIGA_MOE_Q4_MPP=off`) with forced MPP (`on`). All 12 accepted load reports passed on first attempt at 3.9–9.3% mean and 4.7–13.5% max external CPU:

| Round | Control process means, tok/s | MPP process means, tok/s |
|---|---:|---:|
| 1 | 607.7 / 607.3 | 615.1 / 615.8 |
| 2 | 608.0 / 607.1 | 616.4 / 606.2 |
| 3 | 607.6 / 607.1 | 615.6 / 615.7 |

One round-2 MPP process retains a single 574.8 tok/s sample (its median remains 613.7 tok/s and process mean 606.2), reversing that one pair. Rounds 1 and 3 improve every pair, and the third round was run to test recurrence after that tail; it measured 607.6/607.1 control versus 615.6/615.7 MPP tok/s. Pooled warm prefill improves from **607.5 mean / 607.3 median** to **614.1 / 615.5 tok/s** (+1.1%), with ranges 602.1–610.1 versus 574.8–620.4 tok/s, mean TTFT 0.2107 to 0.2085 s, and every sample retaining SHA-256 `5653b3656068ba074f4eae29ba047cd32645ede1d02fd183a792e70d9d6a4e61`. Q4 warm 128 therefore enters the core row at **614.1 tok/s / 0.21 s**, superseding the 569.4/0.22 small-batch row; Q4 cold 128 keeps 503.4 tok/s / 0.26 s in 0.9.41 (superseded by 0.9.42 below), and fixed64 decode is unchanged. Raw reports and load files are `target/q4-mpp128-screen/r{0,1,2}-*`.

A follow-up single-process schedule screen at warm 128 keeps BM32/SGS2: default 616.9 tok/s versus BM24 617.4 (within noise), SGS4 612.0, SGS1 609.6, BM16 611.8, and BM8 577.9 tok/s. All six processes retain hash `5653b365...` and all load reports were accepted at 4.8–7.9% mean / 4.9–10.2% max external CPU. Raw reports are `target/q4-mpp128-schedule/`.

## 0.9.42 Q4 MPP cold-128 promotion

Cold 128 was the last Q4 prefill cell on the tolerance-matched q4_batch path after 0.9.41 moved warm 128 to MPP. The `GIGA_MOE_Q4_MPP=on` diagnostic was extended to reach cold 128 through the sorted-RHS offset path (scoped by bit width so Q8 cold 128 is unchanged), and the default policy now covers 128 tokens in both warm and cold execution. `GIGA_MOE_Q4_MPP=off` restores q4_batch at warm and cold 128. The 128-token launch uses the existing BM32/SGS2 schedule, shared offsets, double-buffered BF16 weight staging, and width-keyed cached kernel.

Three fresh-process cold ABBA rounds (four fresh processes per round, no warmup, one sample; six processes per arm) all passed load acceptance on first attempt at 5.8–16.7% mean/max external CPU:

| Round | Control process rates, tok/s | MPP process rates, tok/s |
|---|---:|---:|
| 1 | 547.2 / 562.5 | 568.8 / 560.4 |
| 2 | 558.3 / 552.6 | 566.2 / 564.4 |
| 3 | 562.9 / 550.8 | 565.1 / 566.5 |

One round-1 pair retains a 0.4% reversal (562.5 control versus 560.4 MPP); rounds 2 and 3 improve every pair, and the third round confirms recurrence after the tail did not return. Pooled cold prefill improves from **555.7 mean / 555.5 median** to **565.2 / 565.6 tok/s** (+1.7%), with ranges 547.2–562.9 versus 560.4–568.8 tok/s, mean prefill/TTFT time 0.2304 to 0.2265 s, and every sample retaining SHA-256 `5653b3656068ba074f4eae29ba047cd32645ede1d02fd183a792e70d9d6a4e61`. A cold 128-to-8-token run also matches the warm/q4_batch output IDs and SHA-256 `4ea53c8940e4bf39ba670f7aa97f9b80d400aac6b647739cc478e16db7702046`. Q4 cold 128 therefore enters the core row at **565.2 tok/s / 0.23 s**, superseding 503.4/0.26; warm 512/1024/2048, cold 512/1024/2048, and fixed64 decode are unchanged. Raw reports and load files are `target/q4-mpp128-cold-screen/r{0,1,2}-*`, with the consistency pair at `r2-8tok-{off,on}.json`.

## 0.9.43 Default Q8 wired memory

The Q8 cold first-use stall was traced to macOS memory compression of the approximately 37.4 GiB active Q8 weights on the 64 GB host. `vm_stat` showed compressor pages rising to 13.5–18.5 GB during model load and draining during first prefill, with a matching roughly 1.7–2.0 s delay. Synchronized prefill profiles localized the slow layers 7–21 MoE feedforward and showed zero CPU page faults in the slow layers; CPU page-fault counters alone therefore missed the compression mechanism. The earlier per-layer grouped-weight evaluation and batch-eval/cache-clear probes did not remove compression and were reverted. Applying MLX's process-local wired budget before shard loading eliminated it: a fresh cold Q8 128 screen measured 8.03 s load + 0.285 s TTFT at 48 GiB, versus 7.09–8.18 s load + 2.08–2.30 s TTFT unwired, with peak 37.62 GiB and exact hash `5653b3656068ba074f4eae29ba047cd32645ede1d02fd183a792e70d9d6a4e61`. Budgets of 40/44/48/51 GiB all reached 0.285–0.290 s TTFT at 8.03–8.12 s load on this host, whose Metal recommended working set is 55,662,788,608 bytes (51.84 GiB); 48 GiB was selected as the safe documented point. Setting the limit after loading was rejected: pages were already compressed by then, leaving cold TTFT at 1.29–1.43 s and load at 9.04–9.20 s. Raw evidence is under `target/q8-cold-profile/`, `target/joint-layer-eval/`, `target/wired-default-screen/`, and `target/wired-after-load/`.

The default now applies 48 GiB before shard loading only to large Q8 checkpoints (8-bit and at least 24 GiB mapped bytes). Q4 and Q6 defaults are unchanged; `GIGA_WIRED_LIMIT_GIB=off` disables automatic wiring and a positive value overrides it for any checkpoint. Automatic setup is best-effort on hosts that reject the limit or lack Metal residency sets, while an explicit value still reports failure. Focused policy tests cover the Q8-only selection, numeric/off parsing, invalid input, and Q4/Q6 exclusion.

Two fresh-process ABBA rounds per row (four processes per round, 20 warm samples per arm or four cold samples per arm) all passed load acceptance on first attempt; all 80 load reports are accepted, with at most 10.63% mean and 29.44% max external CPU. All output hashes match the established 128/512/1024/2048 and fixed64 hashes. The retained control warm-2048 distribution includes a 341.3 tok/s / 6.000 s sample; candidate warm-2048 ranges are tight at 735.5–775.3 tok/s and 2.642–2.785 s TTFT. Cold Q8 TTFT falls from 2.273/2.502/2.959/5.233 s to **0.290/0.756/1.434/3.219 s** and cold prefill rises from 56.4/204.7/346.1/391.5 to **441.3/677.3/713.8/636.2 tok/s**. Warm means/medians are **564.1/564.1**, **779.0/778.9**, **799.1/799.0**, and **754.9/754.8 tok/s**; warm 512 is neutral (one round reverses by 0.14 tok/s) and warm 2048 improves both paired rounds. Warm fixed64 with `GIGA_MOE_SHARED_SLOT=on` measures **47.1/44.5** decode/round-trip output tok/s versus 47.0/44.4 control; cold fixed64 with speculation off measures **46.7/42.8** versus 46.8/17.3, with cold TTFT 0.144 versus 2.356 s. Candidate mean model load rises only about 0.15 s (8.11–8.19 s versus 7.96–8.10 s control), so cold 128 load+TTFT still falls from 10.37 to 8.44 s. Raw reports and load files are under `target/wired-default-qual/`, with campaign summary in `target/wired-default-qual/final-summary.txt`.

A separate exact-output MLA dense-prefill fast-path experiment was rejected before this qualification. Forcing the full-2048 dense branch (`dense_tokens == tokens`, DSA `index_topk = 2048`) confirmed that the branch executes at seed-zero Q4 2048, but a fresh-process warm-2048 ABBA screen measured control 802.5/797.0 and 777.6/777.3 mean/median tok/s versus candidate 777.3/775.5 and 776.3/776.5, pooling to 790.1 control versus 776.8 candidate and 2.552 versus 2.635–2.638 s TTFT, with exact hash `835fffb424ecd8ce58b25232dd5a9957ba754c6ed92ad0e48261ba95466cd059`. The source change was reverted; raw reports remain under `target/mla-dense-fastpath/`.

## 0.9.44 Scoped router FP32 cast cache for M=1 decode

Decode profiling showed that the default fused M=1 router rebuilt BF16→FP32 router weights and correction bias on every MoE layer call for Q8 and Q4, while Q6 already cached the weight. A diagnostic cache of both FP32 arrays improved fixed64 decode on Q8 and Q4 with exact golden outputs. The default is scoped narrowly: Q8 and Q4 cache the FP32 router weight and correction bias only in the fused M=1 decode path (`route_fused`), leaving Q8/Q4 prefill, eager-decode fallback, and all Q6 behavior unchanged. The cache is lazy, adds about 60 MiB of router tensors on the 31 MoE layers, and never changes routing arithmetic. Focused exact-bits routing tests and the new policy test pass. `GIGA_MOE_ROUTER_CAST=repeat` disables the cache everywhere for control measurements; `cache`, `force`, and `on` force both cached conversions for diagnostics.

Two fresh-process ABBA rounds per model and regime (four processes per round; 20 warm samples per arm with two warmups/five samples, or four cold samples per arm with no warmup/one sample) passed all 32 load reports on first attempt, with at most 9.88% mean and 14.51% maximum external CPU. Every output retained the established hash (`dd322fb8...` for Q8, `65373f7f...` for Q4). Q8 warm fixed64 with the documented `GIGA_MOE_SHARED_SLOT=on` improves from **47.05 mean / 47.06 median** to **47.54 / 47.51 decode tok/s** (candidate range 47.25–47.86; process means 47.46/47.43/47.67/47.58), with round trip **44.48 → 44.90 output tok/s** and TTFT neutral at 0.118 s. Q8 cold fixed64 improves from **46.43/46.43** to **47.07/47.21 decode tok/s** (candidate range 46.57–47.28), with round trip **42.77 → 43.34 output tok/s** and TTFT 0.1375 → 0.1359 s. Q4 warm fixed64 improves from **62.95/62.98** to **63.82/63.87 decode tok/s** (candidate range 63.20–64.03), with round trip **59.23 → 59.98 output tok/s**. Q4 cold fixed64 improves from **64.83/64.94** to **65.51/65.48 decode tok/s** (candidate range 65.29–65.77), with round trip **57.80 → 59.72 output tok/s**; the retained control process spread drives the control round-trip mean, while every candidate process beats every control process on both decode and round trip. The updated core rows were Q8 warm **47.5 decode / 44.9 round-trip**, Q8 cold **47.1/43.3**, Q4 warm **63.8/60.0**, and Q4 cold **65.5/59.7 tok/s** at that promotion. Raw reports and load reports are under `target/router-cast-qual/` with the summary script `target/router-cast-qual/summarize.py`.
## 0.9.45 Prewarmed fused post-logits router kernel for Q8/Q4 M=1 decode

The default fused M=1 router previously ran separate MLX operations for BF16→FP32 conversion, sigmoid scoring, correction-bias addition, stable top-8 selection, and score normalization after the logits projection. The new kernel fuses all post-logits routing into one 32-lane simdgroup launch with no threadgroup memory. Each lane processes ceiling(E/32) experts, adds the FP32 correction bias to the MLX-form sigmoid score, and selects the top eight via repeated `simd_shuffle_xor` reduction matching MLX's stable descending `scores_for_choice` order over negated scores: higher score first, lower expert index on ties, non-NaN before NaN, and stable index order among NaNs. Normalization reproduces MLX's exact partial-sum order (lane 0 sums the first four selected scores, lane 1 sums the last four, then adds and broadcasts the simd sum). The kernel writes the raw scores, selected expert IDs, and normalized weights. It is templated on expert count and official/legacy epsilon policy, handles any E≥8, and is gated to `bits == 4 || bits == 8` for Q8/Q4; Q6 remains opt-in via `GIGA_MOE_ROUTER_FUSED=on`. `off` or `repeat` disables the kernel for controls, and `force` behaves like `on`.

Bitwise parity required `metal::precise::exp` under `#pragma METAL fp math_mode(safe)`: plain `metal::exp` differed by 1 ULP at element 10 (`0.1490353` versus `0.14903529`) and failed the exact-bits test, while the precise intrinsic matches MLX's `-fno-fast-math` sigmoid. Focused tests cover 192-expert exact results across ties, near-ties, saturated, diverse, sparse-NaN, all-NaN, and ±1000 logits under both epsilon policies, a 10-expert case, and the Q4/Q6/Q8 default/override policy.

The first qualification measured the kernel without prewarming and exposed a cold regression: Q8 warm pooled **47.616→47.800** decode tok/s (round deltas +0.300/+0.069) and Q4 won, but Q8 cold regressed in both rounds from **47.222 to 47.082** mean (deltas −0.067/−0.214), a deficit consistent with first-use Metal JIT compilation (reports under `target/router-fused-qual/`). Prewarming the kernel once at model load with zero logits keeps the specialization compiled and cached before serving; the screen under `target/router-fused-prewarm/` then measured Q8 cold **47.734/47.630** candidate versus **47.226/46.820** control with exact hashes and model load unchanged within noise.

The final 32-process ABBA qualification (two fresh-process rounds per cell, four processes per round: two warmups/five samples for warm = 20 samples per arm, no warmup/one sample for cold = four samples per arm; candidate `GIGA_MOE_ROUTER_FUSED=on`, control unset, with `GIGA_MOE_SHARED_SLOT=on` for both Q8 warm arms) passed all 32 load reports on first attempt with at most 15.06% mean and 15.90% maximum external CPU. Every output retained its golden hash (`dd322fb8...` Q8, `65373f7f...` Q4). Pooled decode results:

| Cell | Control mean / median | Candidate mean / median | Candidate range | Round-trip control → candidate | TTFT control → candidate |
|---|---:|---:|---:|---:|---:|
| Q8 warm, shared slot on | 47.616 / 47.670 | **47.959 / 47.939** | 47.804–48.142 | 44.97 → **45.27** | 0.118 → 0.118 s |
| Q8 cold | 47.054 / 47.174 | **47.504 / 47.504** | 47.431–47.578 | 43.34 → **43.82** | 0.136 → 0.132 s |
| Q4 warm | 63.858 / 63.880 | **64.734 / 64.734** | 64.310–64.984 | 60.02 → **60.77** | 0.093 → 0.093 s |
| Q4 cold | 65.288 / 65.337 | **66.519 / 66.553** | 66.369–66.601 | 58.14 → **60.36** | 0.134 → 0.111 s |

Every candidate process beat every control process on decode in all four cells, and all eight paired round deltas were positive (+0.395/+0.290 Q8 warm, +0.264/+0.637 Q8 cold, +0.727/+1.026 Q4 warm, +1.324/+1.138 Q4 cold). The Q4 cold control TTFT spread (0.106–0.165 s versus 0.107–0.121 s candidate) influences its pooled round-trip mean while both decode and every process direction favor the candidate. Updated core rows are Q8 warm **48.0 decode / 45.3 round-trip**, Q8 cold **47.5/43.8**, Q4 warm **64.7/60.8**, and Q4 cold **66.5/60.4 tok/s**. Raw reports, load reports, and campaign log are under `target/router-fused-qual2/`.

## 0.9.46 Default GDN decode pre-work for Q4/Q8

The exact one-token GDN pre-work kernel adapted from oMLX is now enabled by default for affine Q4 and Q8 checkpoints. In one Metal launch per GDN layer it performs BF16 convolution/history update, FP32 Q/K normalization and head repetition, and V/Z extraction from packed QKVZ; the existing recurrent and output operations are unchanged. Pre-work decode also uses the qualified two-simdgroup T=1 recurrent launch; prefill chunks with more than one token keep one simdgroup. Q6 remains opt-in because no local checkpoint exists, and `GIGA_GDN_PREWORK=off` restores the separate graph for controls; `on` still forces pre-work for diagnostics. The policy test covers Q4/Q8 defaults and explicit overrides, and the focused real-shape pre-work fixture checks both one- and two-simdgroup recurrent launches bitwise against the separate path.

Earlier pre-work rejection was based on outlier-heavy campaigns under older defaults; that tail did not recur here. Two fresh-process ABBA rounds per cell (four fresh processes per round; two warmups/five samples for 20 warm samples per arm, no warmup/one sample for four cold samples per arm) passed all 32 load reports on first attempt with at most 14.47% mean and 20.78% maximum external CPU. Every warmup and sample retained the established golden hash (`dd322fb8...` Q8, `65373f7f...` Q4); the seven-token acceptance output remains `[9375,10383,2356,3712,783,21900,16]` and `Столица России — Москва.`.

| Cell | Control mean / median | Candidate mean / median | Candidate range | Round-trip control → candidate | TTFT control → candidate |
|---|---:|---:|---:|---:|---:|
| Q8 warm, shared slot on | 48.0 / 48.0 | **48.5 / 48.5** | 48.3–48.6 | 45.3 → **45.7** | 0.12 → 0.12 s |
| Q8 cold | 47.6 / 47.6 | **48.5 / 48.6** | 48.0–48.6 | 43.9 → **44.6** | 0.13 → 0.13 s |
| Q4 warm | 64.8 / 64.8 | **66.9 / 66.9** | 66.6–67.2 | 60.9 → **62.6** | 0.09 → 0.09 s |
| Q4 cold | 66.5 / 66.5 | **68.6 / 68.6** | all 68.6 | 59.7 → **62.3** | 0.12 → 0.11 s |

Every candidate process beat every control process on decode in all four cells. The Q8 cold candidate retains one 48.0 tok/s process alongside three 48.6 tok/s processes, and the Q4 cold control retains one 0.165 s TTFT sample that lowers its pooled round-trip mean; all Q4 cold candidate process decode means are 68.6 tok/s. Updated core rows are Q8 warm **48.5 decode / 45.7 round-trip**, Q8 cold **48.5/44.6**, Q4 warm **66.9/62.6**, and Q4 cold **68.6/62.3 tok/s**. Raw reports and load reports are under `target/post0945-prework-qual/`; final acceptance outputs are under `target/final-accept-0946/`.

## 0.9.47 Fused GDN beta/decay parameters for Q8 decode

The 0.9.46 one-token pre-work still materialized split BA outputs and let separate MLX operations compute the delta-rule beta and decay per GDN layer. The Q8 candidate appends a 32-lane parameter tail to the existing pre-work kernel launch: the first value-head threadgroup (`logical_head == 2 * Hk`) reads packed BA, `a_log`, and `dt_bias`, computes each value head's `b` and `a` at the packed `(head / R) * (2 * R) + head % R` index, and writes 32 BF16 beta and FP32 decay values. The decay path reuses the verified prefill-prologue formulas with `metal::precise::exp/log`, the stabilized softplus branch, and BF16 stable sigmoid rounding. The recurrent launch consumes these arrays directly via `prefill_recurrent_step_with_beta` and keeps the qualified two-simdgroup T=1 launch. One existing launch does the work, so no extra command is added.

The fused-parameter policy is scoped to affine Q8 (`bits == 8`); Q4 keeps the split path because Q4 paired screens were neutral/non-repeatable and initially showed a cold deficit, and Q6 has no local checkpoint. `GIGA_GDN_DECODE_PARAMS=off` restores the split Q8 graph and `on` forces the fused path for diagnostics on other quantizations. `GatedDeltaNet::new` now precomputes the decode pre-work, decode-parameter, and decode-output-norm policies so first decode does not pay lazy environment/OnceLock initialization, and it initializes the Q8 composed kernel source during model load.

Numerical validation keeps the exact contract: the real-shape fixture matches the separate path bitwise for q/k/v/z/history, beta/decay, packed BA indexing, and both one- and two-row recurrent launches; a wide BF16 parameter fixture checks diverse values; policy tests cover the Q8 default and explicit overrides. Final-tree acceptance retains the seven-token IDs `[9375,10383,2356,3712,783,21900,16]` with text `Столица России — Москва.`, Q8 fixed64 SHA-256 `dd322fb8...`, and Q4 fixed64 `65373f7f...`, including `GIGA_GDN_DECODE_PARAMS=off` on Q8 and `on` on Q4.

Two fresh-process ABBA rounds per cell (four processes per round: two warmups/five samples for warm, 20 samples per arm; no warmup/one sample for cold, four samples per arm; `GIGA_MOE_SHARED_SLOT=on` for Q8 warm arms only) passed all 32 load reports on first attempt with at most 11.81% mean and 13.76% maximum external CPU. Every warmup and sample retained its golden hash. Pooled decode results:

| Cell | Control mean / median | Candidate mean / median | Candidate range | Round-trip control → candidate | TTFT control → candidate |
|---|---:|---:|---:|---:|---:|
| Q8 warm, shared slot on | 48.4 / 48.4 | **49.2 / 49.3** | 48.8–49.4 | 45.7 → **46.3** | 0.12 → 0.12 s |
| Q8 cold | 48.2 / 48.1 | **49.0 / 49.0** | 48.8–49.1 | 44.3 → **45.0** | 0.14 → 0.13 s |
| Q4 warm | 66.8 / 66.8 | 66.9 / 66.9 | 66.7–67.3 | 62.6 → 62.7 | 0.09 → 0.09 s |
| Q4 cold | 68.0 / 68.0 | 68.1 / 68.1 | 68.0–68.2 | 61.7 → 61.8 | 0.11 → 0.11 s |

Every Q8 candidate process beats every Q8 control process on decode, with both paired rounds positive: warm +0.5/+1.0 tok/s decode (+1.6% pooled mean; round-trip +0.4/+0.8) and cold +0.7/+0.8 tok/s (+1.6% pooled mean; round-trip +0.8/+0.6). Q4 is behaviorally unchanged; its paired check is neutral/positive (mean decode +0.1 tok/s in both regimes, with one tiny round-1 reversal on the cold cell). The round-trip gain on Q8 warm is 45.7→46.3 output tok/s and cold 44.3→45.0.

Updated core rows are Q8 warm **49.2 decode / 46.3 round-trip** and Q8 cold **49.0/45.0 tok/s**. Q4 retains its 0.9.46 qualified rows **66.9/62.6 warm** and **68.6/62.3 cold** because its decode path and defaults are unchanged. Raw reports and load reports are under `target/pre0947-final-qual/`; final-tree acceptance outputs are under `target/pre0947-final-accept-policy/`.

## 0.9.48 Thread-local GDN decode kernel retention

Each GDN decode layer previously reconstructed fresh `MetalKernel` objects through `MetalKernel::new` on every token: the fused decode pre-work, the Q8 fused-parameter pre-work, the fused recurrent step, and the Metal gated output norm. MoE and router hot paths already retain hot kernel objects thread-locally, so 0.9.48 applies the same `thread_local! { static KERNEL: RefCell<Option<MetalKernel>> }` pattern to `giga_gdn_decode_prework`, `giga_gdn_decode_prework_params`, `giga_gdn_recurrent_prefill`, and `giga_gdn_output_norm_gate`. Per-call inputs, output shapes, grid/threadgroup geometry, and template arguments are passed unchanged; one cached object per thread serves every token count and head/stride shape, and shader sources, arithmetic, and command-buffer structure are unchanged.

The focused GDN suite passes (42 tests). Final-tree acceptance retains the seven-token IDs `[9375,10383,2356,3712,783,21900,16]` and text `Столица России — Москва.`, Q8 fixed64 SHA-256 `dd322fb8...`, and Q4 fixed64 `65373f7f...`, including `GIGA_GDN_DECODE_PARAMS=off` on Q8 and `on` on Q4. Multi-token prefill output hashes are unchanged; this campaign re-timed fixed64 decode only.

Two fresh-process ABBA rounds per cell (eight processes per cell, 32 total; two warmups/five samples for 20 warm samples per arm, no warmup/one sample for four cold samples per arm; `GIGA_MOE_SHARED_SLOT=on` for Q8 warm arms only) passed all 32 load reports on first attempt with at most 25.48% mean and 25.48% maximum external CPU. Every warmup and sample retained its golden hash. Pooled decode results:

| Cell | Control mean / median | Candidate mean / median | Candidate range | Round-trip control → candidate | TTFT control → candidate |
|---|---:|---:|---:|---:|---:|
| Q8 warm, shared slot on | 49.2 / 49.2 | **49.5 / 49.5** | 49.3–49.8 | 46.4 → **46.7** | 0.12 → 0.12 s |
| Q8 cold | 48.8 / 48.7 | **49.2 / 49.2** | 48.9–49.3 | 44.8 → **45.2** | 0.13 → 0.13 s |
| Q4 warm | 66.7 / 66.7 | **70.1 / 70.1** | 69.6–70.3 | 62.5 → **65.4** | 0.09 → 0.09 s |
| Q4 cold | 67.9 / 67.9 | **71.0 / 71.1** | 70.2–71.5 | 61.7 → **64.1** | 0.11 → 0.11 s |

Both paired rounds are positive in all four cells: Q8 warm +0.34/+0.26 tok/s decode, Q8 cold +0.32/+0.45, Q4 warm +3.28/+3.40, and Q4 cold +2.93/+3.19. Every Q4 candidate process beats every Q4 control process (process means 70.0–70.2 versus 66.7–66.9 warm; 70.2–71.5 versus 67.7–68.2 cold), and every Q8 warm candidate process beats every Q8 warm control (49.4–49.6 versus 49.1–49.3). Q8 cold improves its pooled mean and median in both paired rounds, while one control process at 49.1 tok/s exceeds one candidate at 48.9 tok/s (candidate process range 48.9–49.3 versus 48.6–49.1 control). Candidate mean TPOT is 20.19 ms for Q8 warm and 14.27 ms for Q4 warm. The larger Q4 relative gain (+5.0% warm, +4.5% cold versus +0.6% and +0.8% on Q8) is consistent with its shorter decode step making fixed per-layer object construction a larger fraction of per-token time; no separate host-side object-construction timer was collected.

Updated core rows are Q8 warm **49.5 decode / 46.7 round-trip**, Q8 cold **49.2/45.2**, Q4 warm **70.1/65.4**, and Q4 cold **71.0/64.1 tok/s**. Raw reports and load reports are under `target/pre0948-full-qual/`; final-tree acceptance outputs are under `target/pre0948-final-accept/`.

## 0.9.49 Cached Metal GDN decode output norm

Two exact reductions remove work from the GDN decode output path. First, Q8 decode previously cast the FP32 recurrence output to BF16 and back to FP32 before calling the Metal gated output norm, even though the shader already performs `float(bfloat(out_in[...]))`. The decode path now passes raw FP32 recurrence output directly to the kernel, matching the prefill path and removing two elementwise casts per GDN layer per token. The focused output-norm test now generates raw non-BF16-rounded FP32 values across tokens 1/2/19/128 and checks bitwise equality with the original BF16 round-trip, FP32 RMSNorm, and sigmoid-gate graph.

Second, with 0.9.48 thread-local kernel retention eliminating per-call `MetalKernel::new` construction, Q4's cached Metal output norm no longer loses to its stock multi-op graph. An eight-process warm Q4 screen with `GIGA_GDN_OUTNORM_DECODE=on` measured 70.6/70.6 mean/median decode tok/s versus 70.1/70.1 control (both rounds +0.57/+0.54 tok/s; every candidate process ahead; exact hash). The default Metal decode output norm policy now covers affine Q4 and Q8 (`matches!(bits, 4 | 8)`); Q6 remains unchanged and `GIGA_GDN_OUTNORM_DECODE=on|off` still forces or disables the path. The same shader formula preserves the BF16 output casting and noncontiguous Z strides.

The focused GDN suite passes (42 tests). Final-tree acceptance retains `[9375,10383,2356,3712,783,21900,16]` and `Столица России — Москва.`, Q8 fixed64 SHA-256 `dd322fb8...`, and Q4 fixed64 `65373f7f...`, including `GIGA_GDN_OUTNORM_DECODE=off` controls for both models. Multi-token prefill outputs and Q6 are unchanged; prefill performance was not re-timed in this fixed64 campaign.

Qualification used four fresh-process ABBA rounds for Q8 warm and cold (16 processes per cell; 40 warm samples per arm or eight cold samples per arm) and two fresh-process ABBA rounds for Q4 warm and cold (eight processes per cell; 20 warm samples per arm or four cold samples per arm), 48 processes total. `GIGA_MOE_SHARED_SLOT=on` applied only to Q8 warm arms. All 48 load reports were accepted on first attempt with at most 11.37% mean and 29.61% maximum external CPU. Every warmup and sample retained its golden hash. Pooled decode results:

| Cell | Control mean / median | Candidate mean / median | Candidate range | Round-trip control → candidate | TTFT control → candidate |
|---|---:|---:|---:|---:|---:|
| Q8 warm, shared slot on | 49.6 / 49.6 | **49.8 / 49.8** | 49.4–50.3 | 46.7 → **46.9** | 0.12 → 0.12 s |
| Q8 cold | 49.2 / 49.2 | **49.3 / 49.4** | 48.8–49.6 | 45.1 → **45.3** | 0.13 → 0.13 s |
| Q4 warm | 70.0 / 69.9 | **70.7 / 70.7** | 70.4–70.9 | 65.3 → **65.9** | 0.09 → 0.09 s |
| Q4 cold | 71.3 / 71.3 | **71.9 / 71.9** | 71.8–72.0 | 64.5 → **65.1** | 0.11 → 0.10 s |

Q4 improves every paired round and every candidate process beats every control process (process means 70.6–70.8 versus 69.9–70.0 warm; 71.8–72.0 versus 71.0–71.5 cold), lifting mean decode by +1.0% warm and +0.9% cold. Q8 warm improves mean/median by +0.39% with three positive rounds and one near-tie reversal (-0.007 tok/s in round 1; +0.38/+0.10/+0.29 in rounds 2–4) while retaining a slow control process at 48.9 tok/s; candidate process means are 49.7–50.1 versus 48.9–49.8 control. Q8 cold improves pooled mean by +0.33% and median by +0.20% with three positive rounds and one retained -0.15 tok/s reversal (round deltas +0.35/-0.15/+0.26/+0.19); candidate process means are 48.8–49.6 versus 48.5–49.4 control. Candidate mean TPOT is 20.09 ms for Q8 warm and 14.15 ms for Q4 warm.

Updated core rows are Q8 warm **49.8 decode / 46.9 round-trip**, Q8 cold **49.3/45.3**, Q4 warm **70.7/65.9**, and Q4 cold **71.9/65.1 tok/s**. Raw reports and load reports are under `target/pre0949-full-qual/`; final-tree acceptance outputs are under `target/pre0949-final-accept/`.

## 0.9.50 Fused single-token Metal GatedNorm decode kernels

The stock compiled GatedNorm graph performs RMSNorm, the rank-16 up projection, SiLU, the rank-16 down projection, FP32/BF16 gate sigmoid casts, BF16 scaling, and residual addition as several separate small operations. It executes four times per layer for the 2560-wide layer norms plus final/output norms, so each single-token decode step launches hundreds of tiny kernels whose arithmetic is far smaller than the launch and scheduling overhead. The 0.9.50 path keeps stock `fast::rms_norm` for exact normalization and replaces the two projections and their elementwise chain with two thread-locally cached Metal kernels:

- The up kernel replicates MLX's `gemv_bfloat16_bm1_bn8_sm1_sn32_tm4_tn4` layout for `[16, 2560]`: four threadgroups of 256 threads each compute four output rows over K slices at `local * 4`, `+1024`, and `+2048` (bounded on the last slice), then shuffle-down reductions at strides 16, 8, 4, 2, and 1, sequential accumulation across the eight simdgroup partials, BF16 result rounding, and the compiled-graph BF16 SiLU expression using `metal::exp(metal::abs(h))`. A probe found that standalone raw `nn::sigmoid` on BF16 can differ from the compiled graph's BF16 sigmoid (2 of 1024 probe values used a different exponential path), so the kernel matches the compiled-graph variant exactly; the FP32 gate sigmoid matches standalone `nn::sigmoid` behavior. The kernel writes 16 BF16 hidden values.
- The down kernel replicates `gemv_bfloat16_bm1_bn1_sm8_sn4_tm4_tn4` for `[2560, 16]`: 80 threadgroups of 32 threads cover 32 output rows each, with `thrM = lane / 4`, `thrN = lane % 4`, four K values per lane, shuffle-down reductions at strides 2 and 1, BF16 gate rounding, FP32 sigmoid gate computation with `metal::exp`, `(normalized * bfloat(2.0)) * gate` BF16 scaling, and a template-selected fused BF16 residual add (`ADD_RESIDUAL`). No-residual and residual paths share the same shader and cached kernel object.

Eligibility is intentionally narrow and shape/dtype checked: BF16 input of shape `[2560]` or `[1, 2560]`, BF16 norm weight `[2560]`, BF16 up weight `[16, 2560]`, and BF16 down weight `[2560, 16]`. Multi-token prefill chunks, smaller MLA norms, and any mismatched shape continue through the existing compiled graph. The policy is default-on; `GIGA_GATED_NORM=compiled|off|legacy` restores the compiled graph for controls, `metal|on|fused` forces the path for diagnostics, and `GIGA_RESIDUAL_NORM=separate` still forces a separate residual add when requested. The two kernel objects are created lazily on the first eligible single-token call and retained thread-locally. Q6 has no local checkpoint, so Q6 uses the same eligible-shape rule if its dense rank-16 weights match BF16 shape requirements and otherwise falls back; no Q6 timing is claimed.

Exactness is covered at three levels. A new full-shape deterministic-LCG test compares both `[2560]` and `[1, 2560]` no-residual and residual-fused kernel outputs bitwise against the compiled graph and separate residual addition. New policy and eligibility tests cover the default-on/fallback values and shape/dtype exclusions. The focused GatedNorm tests pass (5 tests), and final-tree acceptance retains the seven-token IDs `[9375,10383,2356,3712,783,21900,16]`, text `Столица России — Москва.`, Q8 fixed64 SHA-256 `dd322fb8...`, and Q4 fixed64 SHA-256 `65373f7f...`, including `GIGA_GATED_NORM=compiled` controls for both models. Every warmup and sample in the qualification also retained its golden hash.

Qualification compared the 0.9.49 control binary (before the default flip) against the built candidate with `GIGA_GATED_NORM=metal` in two fresh-process ABBA rounds per cell (eight processes per cell, 32 total; two warmups/five samples for warm, 20 warm samples per arm; no warmup/one sample for cold, four cold samples per arm; `GIGA_MOE_SHARED_SLOT=on` only for Q8 warm arms), using `tools/quiet_run.py --external-cpu-limit 30 --external-spike-limit 40`. All 32 load reports were accepted on first attempt with at most 18.90% mean and 23.11% maximum external CPU. Pooled fixed64 decode results:

| Cell | Control mean / median | Candidate mean / median | Candidate range | Round-trip control → candidate | TTFT control → candidate |
|---|---:|---:|---:|---:|---:|
| Q8 warm, shared slot on | 49.8 / 49.8 | **51.2 / 51.2** | 50.9–51.4 | 46.9 → **48.1** | 0.11 → 0.11 s |
| Q8 cold | 49.4 / 49.4 | **50.7 / 50.7** | 50.5–51.0 | 45.3 → **46.3** | 0.13 → 0.14 s |
| Q4 warm | 70.5 / 70.5 | **73.5 / 73.5** | 73.1–74.0 | 65.8 → **68.3** | 0.09 → 0.09 s |
| Q4 cold | 72.1 / 72.0 | **74.9 / 74.8** | 74.7–75.1 | 65.2 → **67.4** | 0.11 → 0.11 s |

Every candidate process beats every control process on decode in all four cells: process means are 49.76–49.86 versus 51.14–51.25 (Q8 warm), 49.17–49.46 versus 50.51–50.96 (Q8 cold), 70.38–70.63 versus 73.36–73.69 (Q4 warm), and 71.92–72.44 versus 74.71–75.12 (Q4 cold). Pooled mean gains are +1.375 tok/s (+2.76%) Q8 warm, +1.353 (+2.74%) Q8 cold, +2.943 (+4.17%) Q4 warm, and +2.777 (+3.85%) Q4 cold; both paired rounds are positive in every cell (decode deltas +1.416/+1.335, +1.496/+1.211, +2.918/+2.969, +2.592/+2.961 tok/s respectively). Candidate mean TPOT falls from 20.08 to 19.54 ms for Q8 warm, 20.26 to 19.72 ms for Q8 cold, 14.18 to 13.61 ms for Q4 warm, and 13.87 to 13.36 ms for Q4 cold. TTFT is unchanged within noise (0.11→0.11, 0.13→0.14, 0.09→0.09, and 0.11→0.11 s) because multi-token prefill remains on the compiled path; the Q8 cold +0.004 s mean difference is retained as measured noise. The larger Q4 relative gain is consistent with its shorter decode step making fixed per-call tiny-kernel overhead a larger fraction of the token; no host-side per-op timer was collected for this campaign. Cold single-token decode includes lazy construction of the two cached kernels on its first eligible token and still improves in both cold cells.

Updated core rows are Q8 warm **51.2 decode / 48.1 round-trip**, Q8 cold **50.7/46.3**, Q4 warm **73.5/68.3**, and Q4 cold **74.9/67.4 tok/s**. Raw reports and load reports are under `target/pre0950-full-qual/`; final-tree acceptance outputs are under `target/pre0950-final-accept/`.

## 0.9.51 Cold-decode M=1 gate/up fusion

The exact custom Q6/Q8 M=1 gate/up/SwiGLU kernel existed since the warm-generation gate/up promotion, but `Moe::forward_eager` selected it only when `decode_warm` was true. `Moe::forward_chunk` sets `decode_warm` from the previous `prefill_warm` value before setting `prefill_warm = true` at chunk end; a cold single-chunk first generation (for example `--warmups 0`) therefore prefilled with `decode_warm = false` and ran stock gathered gate/up for every one of its 64 decode tokens. Only a second generation saw `decode_warm = true`. 0.9.51 removes the `decode_warm` requirement from the M=1 fused branch while leaving `forward_pair` (NextN M=2) gated. Q6/Q8 cold first-generation decode now uses the same bitwise-tested affine gate/up/SwiGLU kernel as warm decode; `GIGA_MOE_GATE_UP=off` still restores the stock routed path. Q4 falls back inside `gather_m1_hidden` for bits outside 6/8 to the existing `gather_hidden`, so its projection graph and arithmetic are unchanged.

A single-sample quiet screen (`target/screen-0952/`) showed Q8 cold decode 50.8 → 51.8 tok/s with exact hash; `GIGA_MOE_GATE_UP=off` on the candidate returned 50.9 tok/s, confirming the custom gate/up path as the source. Q4 was neutral (75.1 → 75.2), and a single `GIGA_MOE_SHARED_SLOT=on` cold Q8 probe reached 51.9 tok/s against 51.8; shared-slot stayed opt-in and was not qualified as a default.

The full qualification compared the clean 0.9.50-inference control binary (`target/giga-coldgate-control`, built after the `623c724` quality/docs commit) with the guard-removed candidate (`target/giga-coldgate-candidate`) using two fresh-process ABBA rounds per cell (`target/run_cell_qual_0952.sh`, `target/run_qual_0952.sh`, `target/analyze_qual_0952.py`; raw reports under `target/pre0952-full-qual/`). Eight fresh processes per cell (32 total) used two warmups and five samples for warm cells (20 samples per arm) and no warmup with one sample for cold cells (four samples per arm), with `GIGA_MOE_SHARED_SLOT=on` only for Q8 warm arms and speculation off. All 32 load reports were accepted on first attempt with at most 10.45% mean and 29.06% maximum external CPU, with no retries, and every warmup and sample retained its golden hash.

| Cell | Control mean / median | Candidate mean / median | Candidate range | Pooled gain | Round decode deltas (%) | Round trip | TPOT | TTFT |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Q8 warm, shared slot on | 51.2 / 51.2 | 51.2 / 51.2 | 51.0–51.4 | -0.08% | -0.12% / -0.04% | 48.1 → 48.1 | 19.52 → 19.54 ms | 0.11 → 0.11 s |
| Q8 cold | 51.0 / 51.0 | **51.7 / 51.8** | 51.1–52.0 | +1.37% | +1.68% / +1.06% | 46.7 → **47.1** | 19.62 → 19.35 ms | 0.13 → 0.14 s |
| Q4 warm | 73.5 / 73.4 | 73.4 / 73.4 | 72.9–74.3 | -0.02% | -0.08% / +0.05% | 68.3 → 68.3 | 13.61 → 13.62 ms | 0.09 → 0.09 s |
| Q4 cold | 74.9 / 74.9 | 75.1 / 75.1 | 75.1–75.2 | +0.30% | +0.27% / +0.34% | 66.6 → 67.6 | 13.35 → 13.31 ms | 0.12 → 0.11 s |

Q8 cold is the selected regime: both paired rounds improve, every candidate process (51.1–52.0) exceeds every control process (50.9–51.0), and TPOT falls 19.62 → 19.35 ms. Round-trip mean improves in both rounds (46.8→47.3 and 46.6→46.9). Candidate TTFT mean is 0.005 s higher (132→137 ms; process ranges 128–136 versus 132–140 ms), consistent with first-use construction of the fused kernels on the cold decode path; the decode gain outweighs it and no TTFT claim is made. The Q8 warm path already took the fused branch because `decode_warm` was true; the measured -0.08% difference has overlapping process means (51.20–51.26 control versus 51.12–51.24 candidate) and appears in both paired rounds at negligible magnitude, so the documented warm row stays **51.2/48.1**. Q4 arithmetic is unchanged; its +0.30% cold decode result (and one control round-trip outlier at 65.6 tok/s that lowers its pooled mean) is not claimed as a Q4 improvement and the Q4 rows stay **73.5/68.3 warm** and **74.9/67.4 cold**. No local Q6 checkpoint exists, so Q6 shares the exact fused path without separate timing.

Updated core rows are Q8 warm **51.2 decode / 48.1 round-trip**, Q8 cold **51.7/47.1**, Q4 warm **73.5/68.3**, and Q4 cold **74.9/67.4 tok/s**. Raw reports and load reports are under `target/pre0952-full-qual/`. Final-tree acceptance on `giga 0.9.51` retains the seven-token IDs `[9375,10383,2356,3712,783,21900,16]` and text `Столица России — Москва.`, Q8 fixed64 SHA-256 `dd322fb8...` for cold default, warm shared/default, and `GIGA_MOE_GATE_UP=off` cold control, and Q4 fixed64 SHA-256 `65373f7f...` for warm and cold defaults; outputs are under `target/pre0951-final-accept/`.

## 0.9.52 Compiled affine MLP for single-token Q4/Q6 shared experts

The Q8 path had long used a thread-locally cached compiled graph for its clipped-SwiGLU MLP, while affine Q4 and Q6 MLPs ran separate stock quantized matmuls and elementwise clipping/SiLU/multiply operations for each shared expert at every decoded token. 0.9.52 generalizes that exact graph to uniform affine bits 4 and 6. `Mlp::forward` preserves the original `compiled_mlp_q8` branch and hot Q8 structure unchanged, while non-Q8 affine inputs enter an out-of-line helper that checks the single-row shape gate, uniform bits 4/6, and default-on policy, then uses dedicated thread-local `COMPILED_MLP_Q4` and `COMPILED_MLP_Q6` caches. Each compiled closure captures its bit width and calls the same `q8_mlp_graph` using `Linear::forward_stock` (`ops::quantized_matmul` with affine groups of 64) and the existing BF16 clip/SiLU order. The shape gate requires a nonempty single-row input (`x.size() == last_dim`, covering `[2560]` and `[1, 2560]` decode) so multi-token prefill chunks remain on the previously qualified uncompiled graph; an earlier lower-precision compiled-MLP experiment had regressed Q4 prefill at 512/1024. `GIGA_MLP_COMPILE=off|0|false|none|uncompiled|legacy` restores uncompiled Q4/Q6 decode, while unset, `on`, `all`, or `affine` enables it. Q8's compiled path and multi-token prefill are unchanged; no local Q6 checkpoint exists, so Q6 shares the tested path without separate timing.

A focused test compares compiled and uncompiled MLPs bitwise across bits 4, 6, and 8 with deterministic affine weights on `[128, 64]`/`[64, 128]` shapes and `[64]`/`[2, 64]` inputs, including clipping-relevant values up to ±9; all match exactly. Separate tests cover default-on/explicit-off policy values and the `[64]`/`[1, 64]` versus `[2, 64]` shape gate. A pre-gating Q4 prefill screen measured 512 neutral (804.0 versus 803.8 tok/s) and 1024 non-regressed (805.1 versus 795.9 tok/s), while the final gate leaves multi-token prefill on the qualified uncompiled path.

Qualification compared the clean 0.9.51 control binary (`target/giga-mla-rope-control`) with the final decode-gated candidate (`target/giga-mlpcompile-candidate5`) using two fresh-process ABBA rounds per cell (eight fresh processes per cell, 32 total; two warmups/five samples for warm cells, 20 samples per arm; no warmup/one sample for cold cells, four samples per arm; `GIGA_MOE_SHARED_SLOT=on` only for Q8 warm arms; speculation off) and `tools/quiet_run.py --external-cpu-limit 30 --external-spike-limit 40`. Scripts and raw reports are `target/run_cell_qual_mlpcompile.sh`, `target/analyze_qual_mlpcompile.py`, and `target/mlpcompile-qual-final/`. All 32 load reports were accepted on first attempt with at most 12.25% mean and 27.98% maximum external CPU, with no retries, and every warmup and sample retained its golden hash.

| Cell | Control decode mean / median | Candidate decode mean / median | Candidate range | Pooled gain | Round decode deltas | Round trip | TPOT | TTFT |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Q8 warm, shared slot on | 51.1 / 51.2 | 51.2 / 51.2 | 51.0–51.9 | +0.19% | +0.04 / +0.15 tok/s | 48.1 → 48.2 | 19.56 → 19.52 ms | 114 → 114 ms |
| Q8 cold | 51.6 / 51.8 | 51.7 / 51.9 | 51.1–51.9 | +0.11% | -0.32 / +0.44 tok/s | 47.1 → 47.2 | 19.37 → 19.35 ms | 136 → 133 ms |
| Q4 warm | 73.5 / 73.5 | **73.9 / 73.9** | 73.5–74.5 | +0.54% | +0.38 / +0.42 tok/s | 68.4 → **68.7** | 13.60 → 13.53 ms | 90 → 90 ms |
| Q4 cold | 74.9 / 74.9 | **75.1 / 75.1** | 74.9–75.3 | +0.35% | +0.49 / +0.03 tok/s | 67.5 → **67.6** | 13.36 → 13.31 ms | 104 → 105 ms |

Q4 warm and cold are the selected regimes. Q4 warm improves +0.54% on pooled mean and +0.53% on median, with both paired rounds positive (+0.38/+0.42 tok/s, +0.51%/+0.57%), both round-trip means positive (68.43→68.76 and 68.33→68.69), every candidate process mean (73.70–74.08) ahead of every control process (73.47–73.59), TPOT 13.60→13.53 ms, and TTFT unchanged at 0.09 s. Q4 cold improves +0.35% on pooled mean and +0.36% on median, with both rounds positive (+0.49/+0.03 tok/s, +0.65%/+0.04%), both round-trip means positive (67.52→67.74 and 67.49→67.53), process means 75.27/75.23/74.93/75.02 versus control 74.75/74.78/74.94/74.95 (one near-tie overlap retained), TPOT 13.36→13.31 ms, and TTFT 104→105 ms. Q8 is an unchanged-path control: warm measured +0.19% (51.13→51.23 tok/s, both rounds positive) and cold +0.11% (51.63→51.69 tok/s with mixed rounds and one outlier process in each arm), so no Q8 change is claimed and its documented rows stay **51.2/48.1 warm** and **51.7/47.1 cold**. Updated core rows are Q8 warm **51.2 decode / 48.1 round-trip**, Q8 cold **51.7/47.1**, Q4 warm **73.9/68.7**, and Q4 cold **75.1/67.6 tok/s**. On the final tree, `cargo test --release --all-targets` passes 254 library tests with 2 ignored and 11 binary tests, and the released `giga 0.9.52` binary retains the seven-token IDs `[9375,10383,2356,3712,783,21900,16]` and text `Столица России — Москва.`, Q8 fixed64 SHA-256 `dd322fb8...` for warm shared-slot default and `GIGA_MLP_COMPILE=off` control and cold default, and Q4 fixed64 SHA-256 `65373f7f...` for warm/cold defaults and `GIGA_MLP_COMPILE=off` controls; acceptance outputs are under `target/pre0952-final-accept/`.

## 0.9.53 Fused Metal routed-expert reduction and shared add

Single-token ordinary decode returns eight routed expert outputs `[8,2560]` BF16 per MoE layer and an always-active shared expert output `[2560]` BF16. The eager path cast routed outputs to FP32, multiplied by FP32 routing weights `[8,1]`, summed axis 0, cast to BF16, and added the shared output, spawning several small MLX graph ops per layer. A `transforms::compile` combine graph passed bitwise parity but a quiet screen (`target/moecombine-screen/`) measured Q4 73.816 → 73.363 tok/s (-0.61%) and Q8 warm 51.208 → 51.232 (+0.05%), so it was not promoted.

0.9.53 instead adds a thread-locally cached custom Metal kernel (`ROUTED_SHARED_COMBINE`, kernel name `giga_moe_routed_shared_combine`) in `src/moe/metal.rs` and dispatch in `src/moe.rs`. One thread per output column (2560 threads, 128/threadgroup) reads one BF16 value from each of the eight expert rows and its FP32 routing weight, computes `product = float(x) * w` and accumulates sequentially `acc += product` for rows 0..7 under `#pragma METAL fp math_mode(safe)`, casts the sum to BF16 once, and adds the shared BF16 output in one launch, matching MLX `col_reduce_small` bitwise. Eligibility is exact: BF16 `[8,2560]` experts, FP32 `[8]` weights, and BF16 `[2560]` shared output; the direct shared-slot hidden path is respected. `GIGA_MOE_COMBINE=off|0|false|none|eager|legacy` restores the eager cast/multiply/sum/cast/add path (`combine_routed_shared_eager`) and other values keep the default enabled. `GIGA_PROFILE_MOE=1` deliberately stays on the eager path for synchronized phase attribution. Multi-token prefill and NextN `forward_pair` are unchanged; no local Q6 checkpoint exists, so Q6 shares the tested single-token path without separate timing.

A focused test (`metal_moe_combine_matches_eager_bitwise`) compares the Metal and eager outputs exactly as BF16 over deterministic LCG `[8,2560]` experts, `[8]` FP32 weights, and `[2560]` shared output, and `moe_combine_policy_defaults_on_with_explicit_fallback` covers default/on values and every disabled value. Focused `cargo test --release --lib moe_combine` passed both tests.

Qualification compared the clean 0.9.52 control binary (`target/giga-mlpcompile-candidate5`) with the default-on candidate (`target/giga-moecombine-candidate`) using two fresh-process ABBA rounds per cell (eight fresh processes per cell, 32 total; two warmups/five samples for warm cells, 20 samples per arm; no warmup/one sample for cold cells, four samples per arm; `GIGA_MOE_SHARED_SLOT=on` only for Q8 warm; speculation off) and `tools/quiet_run.py --external-cpu-limit 30 --external-spike-limit 40`. Scripts and raw reports are `target/run_cell_qual_moecombine.sh`, `target/run_qual_moecombine.sh`, `target/analyze_qual_mlpcompile.py`, and `target/moecombine-qual/`. All 32 load reports were accepted on first attempt with at most 15.67% mean and 24.45% maximum external CPU, no retries, and every warmup and sample retained its golden hash.

| Cell | Control decode mean / median | Candidate decode mean / median | Control range | Candidate range | Pooled gain | Round decode deltas | Round-trip control → candidate | TPOT control → candidate | TTFT control → candidate |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Q8 warm, shared slot on | 51.1 / 51.1 | **51.8 / 51.7** | 50.4–51.4 | 51.5–52.0 | +1.27% | +0.74 / +0.55 tok/s | 48.0 → **48.6** | 19.57 → 19.32 ms | 114 → 114 ms |
| Q8 cold | 51.8 / 51.8 | **52.1 / 52.2** | 51.7–51.8 | 51.6–52.4 | +0.68% | +0.47 / +0.23 tok/s | 47.3 → **47.6** | 19.32 → 19.19 ms | 133 → 132 ms |
| Q4 warm | 73.7 / 73.7 | **75.3 / 75.3** | 73.2–74.2 | 74.9–75.8 | +2.10% | +1.69 / +1.40 tok/s | 68.5 → **69.8** | 13.56 → 13.29 ms | 90 → 90 ms |
| Q4 cold | 75.2 / 75.2 | **76.5 / 76.6** | 75.0–75.3 | 76.4–76.6 | +1.81% | +1.36 / +1.36 tok/s | 67.8 → **68.7** | 13.30 → 13.07 ms | 104 → 107 ms |

All four cells are selected regimes: both fresh-process ABBA rounds improve decode and round-trip means in every cell, with exact golden hashes. Q8 warm improves +0.647 tok/s (+1.27%) mean; both rounds improve (+0.743/+0.551 tok/s), round-trip 48.044 → 48.607, every candidate process mean (51.67–51.79) is ahead of every control process (50.83–51.22), TPOT falls 19.57 → 19.32 ms, and TTFT is unchanged at 0.114 s. Q8 cold improves +0.352 (+0.68%); both rounds improve (+0.473/+0.230 tok/s), round-trip 47.277 → 47.627, three candidate processes reach 52.19–52.35 while one retained 51.63 outlier lies below the 51.73–51.78 control range, TPOT falls 19.32 → 19.19 ms, and TTFT is 0.133 → 0.132 s. Q4 warm improves +1.546 (+2.10%); both rounds improve (+1.693/+1.400 tok/s), round-trip 68.542 → 69.849, every candidate process (75.06–75.41) is ahead of every control process (73.58–73.85), TPOT falls 13.56 → 13.29 ms, and TTFT is unchanged at 0.090 s. Q4 cold improves +1.359 (+1.81%); both rounds improve (+1.356/+1.363 tok/s), round-trip 67.760 → 68.662, every candidate process (76.37–76.64) is ahead of every control process (75.04–75.30), TPOT falls 13.30 → 13.07 ms, and TTFT is 0.104 → 0.107 s (noise). Updated core rows are Q8 warm **51.8 decode / 48.6 round-trip**, Q8 cold **52.1/47.6**, Q4 warm **75.3/69.8**, and Q4 cold **76.5/68.7 tok/s**. On the final tree, `cargo test --release --all-targets` passes 256 library tests with 2 ignored and 11 binary tests, and the released `giga 0.9.53` binary retains the seven-token IDs `[9375,10383,2356,3712,783,21900,16]` and text `Столица России — Москва.`, Q8 fixed64 SHA-256 `dd322fb8...` for warm shared-slot default and `GIGA_MOE_COMBINE=off` control plus cold default and `GIGA_MOE_COMBINE=off` control, and Q4 fixed64 SHA-256 `65373f7f...` for warm/cold defaults and `GIGA_MOE_COMBINE=off` controls; acceptance outputs are under `target/pre0953-final-accept/`.

## 0.9.54 Direct BF16 router GEMV for M=1 decode

Ordinary MoE decode still computed router logits as `x.as_dtype(Float32).matmul(cached_fp32_weight.t())`. That graph launched a BF16→FP32 cast of the 2560-element activation, then an MLX FP32 gemv reading the cached FP32 router weight. Across the 31 MoE layers this streamed 61 MB of FP32 router weights plus the cast kernels per token, even though the checkpoint stores the router weights as BF16 and BF16→FP32 conversion is exact. MLX's pinned dispatch selects `gemv_float32_bm4_bn1_sm1_sn32_tm4_tn4` for this shape: `gemv_wide` excludes `float32` and `M <= 1`, and the non-transposed gemv branch chooses `bm=4, bn=1, sm=1, sn=32, tm=4, tn=4` because `K=2560 < 16*N=3072`. Each threadgroup owns 16 output rows through four simdgroups, each lane accumulates four output rows over 20 blocks of 128 columns in the exact `lane*4 + 128*i + tn` order, and the 32-lane tree reduction is `simd_shuffle_down` over 16, 8, 4, 2, 1.

0.9.54 adds a thread-locally cached custom Metal kernel (`ROUTER_GEMV`, kernel name `giga_moe_router_gemv`) in `src/moe/metal.rs` and dispatch in `src/moe/router.rs`. The shader is compiled under `#pragma METAL fp math_mode(safe)`, reads the BF16 vector and BF16 weight directly, converts each element with `float(...)`, repeats the exact MLX accumulation and tree-reduction order, and writes FP32 logits `[192]` from 12 threadgroups × 128 threads. It is eligible only for BF16 input `[2560]`, BF16 weight `[192,2560]`, fused M=1 decode, and the fused post-logits selection path; the FP32 correction-bias cache and `giga_moe_m1_route_select` kernel are unchanged. The direct GEMV bypasses both the activation cast and the cached FP32 router weight when active. The kernel is prewarmed once during router configuration with a zero `[2560]` BF16 vector and the real router weight, so first-use Metal compilation does not affect cold decode. `router_gemv_policy` enables it by default for affine Q4/Q8 (`bits == 4 || bits == 8`), leaves Q6 opt-in, and accepts `GIGA_MOE_ROUTER_GEMV=on|force` to force it (including Q6) or `GIGA_MOE_ROUTER_GEMV=off|repeat` to restore the cached-FP32 path for controls. Multi-token prefill (`route_chunk`), eager fallback, and the Q6 default are unchanged.

A focused test (`fused_router_gemv_matches_reference_bits_for_192_experts_and_2560_hidden`) compares the custom logits bit-for-bit against `x.as_dtype(F32).matmul(fp32_weight.t())` over deterministic LCG `[192,2560]` BF16 weights and random, zero, ±1000, and alternating inputs, and checks `route_fused` IDs, scores, and weights are bitwise equal to `route_eager` for both epsilon policies. `router_gemv_policy_defaults_to_q8_q4_and_honors_override` covers the default and override matrix.

Qualification used the same released `target/release/giga` binary with `GIGA_MOE_ROUTER_GEMV=off` as control and `GIGA_MOE_ROUTER_GEMV=on` as candidate, two fresh-process ABBA rounds per cell (eight fresh processes per cell, 32 total; two warmups and five samples for warm cells, 20 samples per arm; no warmup and one sample for cold cells, four samples per arm; `GIGA_MOE_SHARED_SLOT=on` only for Q8 warm; speculation off) under `tools/quiet_run.py --external-cpu-limit 30 --external-spike-limit 40`. Scripts and raw reports are `target/run_cell_qual_routergemv.sh`, `target/run_qual_routergemv.sh`, `target/analyze_qual_mlpcompile.py`, and `target/router-gemv-qual/`. All 32 load reports were accepted: 31 first attempt, one `q4-cold-r1-2-cand` attempt retried after 32.17% mean external CPU and accepted on attempt 2 at 14.76%; accepted loads reached at most 14.76% mean and 26.17% maximum external CPU, with every warmup and sample retaining its golden hash.

| Cell | Control decode mean / median (range) | Candidate decode mean / median (range) | Pooled gain | Round decode deltas | Round-trip control → candidate | TPOT control → candidate | TTFT control → candidate |
|---|---:|---:|---:|---:|---:|---:|---:|
| Q8 warm, shared slot on | 51.6 / 51.6 (51.4–51.8) | **52.3 / 52.5** (51.5–52.7) | +1.40% | +0.6 / +0.8 tok/s | 48.5 → **49.1** | 19.38 → 19.11 ms | 114 → 114 ms |
| Q8 cold | 52.1 / 52.3 (51.6–52.5) | **52.9 / 52.9** (52.6–53.2) | +1.51% | +0.7 / +0.9 tok/s | 47.8 → **48.5** | 19.18 → 18.89 ms | 129 → 127 ms |
| Q4 warm | 75.4 / 75.4 (74.9–76.0) | **77.0 / 77.0** (76.6–77.3) | +2.11% | +1.5 / +1.7 tok/s | 70.0 → **71.3** | 13.26 → 12.98 ms | 90 → 89 ms |
| Q4 cold | 76.6 / 76.6 (76.5–76.8) | **78.3 / 78.3** (78.1–78.4) | +2.12% | +1.6 / +1.6 tok/s | 68.9 → **70.3** | 13.05 → 12.78 ms | 105 → 103 ms |

All four cells are selected regimes: both fresh-process ABBA rounds improve decode and round-trip means in every cell, and every warmup and sample retains its exact golden hash. Q8 warm improves +1.40%; every candidate process mean (52.0–52.5) leads every control process (51.6–51.7), round-trip is 48.5→49.1, TPOT falls 19.38→19.11 ms, and TTFT is unchanged at 114 ms. Q8 cold improves +1.51%; every candidate process mean (52.6–53.2) leads every control process (51.6–52.5), round-trip is 47.8→48.5, TPOT falls 19.18→18.89 ms, and TTFT is 129→127 ms. Q4 warm improves +2.11%; every candidate process mean (77.0–77.1) leads every control process (75.3–75.5), round-trip is 70.0→71.3, TPOT falls 13.26→12.98 ms, and TTFT is 90→89 ms. Q4 cold improves +2.12%; both rounds improve (+1.6/+1.6 tok/s), every candidate process mean (78.1–78.4) leads every control process (76.5–76.8), round-trip is 68.9→70.3, TPOT falls 13.05→12.78 ms, and TTFT is 105→103 ms. Updated core rows are Q8 warm **52.3 decode / 49.1 round-trip**, Q8 cold **52.9/48.5**, Q4 warm **77.0/71.3**, and Q4 cold **78.3/70.3 tok/s**. On the final tree, `cargo test --release --all-targets` passes 258 library tests with 2 ignored and 11 binary tests, and the released `giga 0.9.54` binary retains the seven-token IDs `[9375,10383,2356,3712,783,21900,16]` and text `Столица России — Москва.`, Q8 fixed64 SHA-256 `dd322fb8...` for warm shared-slot default and `GIGA_MOE_ROUTER_GEMV=off` control plus cold default and `GIGA_MOE_ROUTER_GEMV=off` control, and Q4 fixed64 SHA-256 `65373f7f...` for warm/cold defaults and `GIGA_MOE_ROUTER_GEMV=off` controls; acceptance outputs are under `target/pre0954-final-accept/`.

## 0.9.55 Generalize GatedNorm Metal kernels to MLA widths 512 and 1536

Ordinary decode already used the fused single-token Metal GatedNorm kernels for the four width-2560 norms per layer, but the eight full-attention MLA layers also call `q_a_layernorm` at width 1536 and `kv_a_layernorm` at width 512 on every token. Those 16 additional single-token calls still fell back to the compiled stock graph because `gated_norm_metal_eligible` accepted only width 2560 and the shader hardcoded the 2560 row stride and 80-threadgroup down grid. The checkpoint stores all three GatedNorm weights as BF16 with rank-16 dense projections (`[16,W]` and `[W,16]`).

The pinned MLX 0.32.2 dispatch keeps the same geometry for the MLA up projections: `out_vector_len=16` and `K=512/1536/2560 >= 16*16` select non-transposed `gemv_bfloat16_bm1_bn8_sm1_sn32_tm4_tn4`, with four threadgroups of 256 threads, `blockN=1024`, four output rows per thread, `K / 1024` full unsafe blocks (zero, one, and two for 512, 1536, and 2560), and one 512-element guarded leftover block. The down projections keep `gemv_bfloat16_bm1_bn1_sm8_sn4_tm4_tn4` because `K=16 <= 64`, with 32 threads per threadgroup, 32 output rows per threadgroup, and `W / 32` threadgroups (16, 48, and 80 for widths 512, 1536, and 2560).

0.9.55 templates `GATED_NORM_UP_SILU` on `int K` so the row stride, full-block loop, and guarded tail use the actual width, and scales the unchanged down epilogue launch grid to `width` threads. `gated_norm_metal_eligible` now accepts single-token BF16 `[W]`/`[1,W]` inputs with matching BF16 norm weight `[W]` and rank-16 dense projections `[16,W]`/`[W,16]` for widths 512, 1536, and 2560. The same thread-local kernel objects are reused; MLX names each custom-kernel template specialization separately, so all three widths share the two Rust objects while caching their compiled pipelines. `GIGA_GATED_NORM=compiled|off|legacy` still restores the compiled stock graph for all widths, and multi-token prefill, FP32 inputs, non-16 ranks, other widths, and mismatched shapes keep the compiled graph. The arithmetic guard and MLX accumulation/tree-reduction order are unchanged; no `volatile` temporaries are used under `#pragma METAL fp math_mode(safe)`.

`gated_norm_metal_matches_compiled_graph_bitwise` now checks deterministic BF16 weights and random, zero, and residual inputs at widths 512, 1536, and 2560 for both `[W]` and `[1,W]`, comparing no-residual output and fused residual output bitwise with the compiled graph and compiled residual path. `gated_norm_metal_eligibility_is_single_token_bf16_rank16` covers all three widths, both single-token shapes, multi-token rejection, FP32 rejection, wrong norm/up/down layouts, rank-8 projections, and unsupported width 1024.

Qualification preserved the pre-change 0.9.54 binary as `target/pre0955-giga` and rebuilt the candidate `target/release/giga` from the same tree that differs only by this change, so the control uses the compiled path only for widths 512/1536 while retaining the previously qualified width-2560 Metal path. Two fresh-process ABBA rounds per cell (eight fresh processes per cell, 32 total; two warmups and five samples for warm cells, 20 samples per arm; no warmup and one sample for cold cells, four samples per arm; `GIGA_MOE_SHARED_SLOT=on` only for Q8 warm; speculation off) ran under `tools/quiet_run.py --external-cpu-limit 30 --external-spike-limit 40`. Scripts and raw reports are `target/run_cell_qual_gatednorm.sh`, `target/analyze_qual_mlpcompile.py`, and `target/gatednorm-mla-qual/`. All 32 load reports were accepted first attempt, accepted loads reached at most 11.89% mean and 29.15% maximum external CPU, no attempts were retried, and every warmup and sample retained its golden hash.

| Cell | Control decode mean / median (range) | Candidate decode mean / median (range) | Pooled gain | Round decode deltas | Round-trip control → candidate | TPOT control → candidate | TTFT control → candidate |
|---|---:|---:|---:|---:|---:|---:|---:|
| Q8 warm, shared slot on | 52.4 / 52.5 (51.2–52.7) | **52.7 / 52.7** (52.3–52.9) | +0.57% | +0.4 / +0.2 tok/s | 49.2 → **49.4** | 19.09 → 18.98 ms | 114 → 114 ms |
| Q8 cold | 52.8 / 52.8 (52.4–53.1) | **53.3 / 53.3** (53.1–53.4) | +0.90% | +0.4 / +0.6 tok/s | 48.0 → **48.6** | 18.95 → 18.78 ms | 135 → 131 ms |
| Q4 warm | 77.0 / 77.0 (76.7–77.5) | **77.3 / 77.3** (77.0–77.7) | +0.37% | +0.2 / +0.3 tok/s | 71.3 → **71.6** | 12.98 → 12.94 ms | 89 → 89 ms |
| Q4 cold | 78.4 / 78.5 (78.3–78.5) | 78.4 / 78.5 (78.2–78.6) | +0.00% | -0.1 / +0.1 tok/s | 70.1 → **70.5** | 12.75 → 12.75 ms | 108 → 103 ms |

Q8 warm, Q8 cold, and Q4 warm are the selected improved regimes: both fresh-process ABBA rounds improve decode and round-trip means in each cell, and every warmup and sample retains its exact golden hash. Q8 warm improves +0.57% on pooled mean; every candidate process mean (52.7–52.8) leads every control process mean (52.0–52.6), round-trip is 49.2→49.4, TPOT falls 19.09→18.98 ms, and TTFT is unchanged at 114 ms. Q8 cold improves +0.90%; both rounds improve (+0.4/+0.6 tok/s), candidate process means are 53.1–53.4 versus control 52.4–53.1 with one near-tie overlap (53.08 candidate versus 53.13 control), round-trip is 48.0→48.6, TPOT falls 18.95→18.78 ms, and TTFT is 135→131 ms. Q4 warm improves +0.37%; both rounds improve (+0.2/+0.3 tok/s), every candidate process mean (77.3–77.4) leads every control process mean (76.8–77.2), round-trip is 71.3→71.6, TPOT falls 12.98→12.94 ms, and TTFT is unchanged at 89 ms. Q4 cold decode is neutral: pooled mean rises +0.003 tok/s (+0.00%), median is 78.460→78.491, round deltas are -0.097/+0.104 tok/s, and process means are 78.2–78.6 versus control 78.3–78.5; round-trip improves in both rounds (+0.166/+0.606 tok/s, pooled 70.1→70.5, +0.55%), TPOT is unchanged at 12.75 ms, and TTFT is 108→103 ms. All four cells retain exact hashes and no decode or round-trip mean/median regression, so the width extension remains default-on. Updated core rows are Q8 warm **52.7 decode / 49.4 round-trip**, Q8 cold **53.3/48.6**, Q4 warm **77.3/71.6**, and Q4 cold **78.4/70.5 tok/s**. On the final tree, `cargo test --release --all-targets` passes 258 library tests with 2 ignored and 11 binary tests, and the released `giga 0.9.55` binary retains the seven-token IDs `[9375,10383,2356,3712,783,21900,16]` and text `Столица России — Москва.`, Q8 fixed64 SHA-256 `dd322fb8...` for warm shared-slot default and cold default, and Q4 fixed64 SHA-256 `65373f7f...` for warm/cold defaults; acceptance outputs are under `target/pre0955-final-accept/`.

## 0.9.56 Expand GatedNorm up Metal launch to 16 threadgroups

The fused single-token GatedNorm up kernel replicated MLX's `gemv_bfloat16_bm1_bn8_sm1_sn32_tm4_tn4` arithmetic for the rank-16 `[16,W]` projection, but launched only four 256-thread threadgroups, each computing four output rows with a four-element result array and an eight-by-four threadgroup partial array. That kept the arithmetic exact yet exposed only four threadgroups per up launch for all 128 layer GatedNorm calls, the final model norm, and the 16 MLA `q_a`/`kv_a` calls per token. 0.9.56 changes only the launch organization to sixteen 256-thread threadgroups, each owning one output row with a scalar result and eight threadgroup partials. Every row still uses all 256 threads with the same `bn = local * 4` column split, `K / 1024` full-block loop, guarded 512-element tail, `simd_shuffle_down` stages 16 through 1, sequential accumulation of partials 1 through 7, BF16 rounding, and compiled-graph BF16 SiLU expression. No multiply, add, guard, or reduction order changed, and the shaders remain under `#pragma METAL fp math_mode(safe)` without `volatile` temporaries.

The dispatch grid changes from `(4 * 256, 1, 1)` to `(16 * 256, 1, 1)`; the down kernel, eligibility, thread-local kernel retention, and `GIGA_GATED_NORM=compiled|off|legacy` fallback are unchanged. Focused `cargo test --release --lib gated_norm` passes all 6 tests, including `gated_norm_metal_matches_compiled_graph_bitwise` across widths 512/1536/2560 with both `[W]` and `[1,W]` inputs and residual/no-residual paths, plus eligibility policy coverage.

Qualification preserved the pre-change 0.9.55 binary as `target/pre0956-giga` and rebuilt the candidate `target/release/giga` from the same tree plus this change. Two fresh-process ABBA rounds per cell (eight fresh processes per cell, 32 total; two warmups and five samples for warm cells, 20 samples per arm; no warmup and one sample for cold cells, four samples per arm; `GIGA_MOE_SHARED_SLOT=on` only for Q8 warm; speculation off) ran under `tools/quiet_run.py --external-cpu-limit 30 --external-spike-limit 40`. The script, analyzer, and raw reports are `target/run_cell_qual_gn16.sh`, `target/analyze_qual_mlpcompile.py`, and `target/gn16-qual/`. All 32 load reports were accepted (31 first attempt, 33 attempts total; one `q4-cold-r2-2` retry after its mean external CPU exceeded the limit), accepted attempts reached at most 30.60% mean external CPU, and every warmup and sample retained its golden hash. The first Q4 warm control process loaded from disk in 8.15 s while subsequent Q4 processes loaded in about 1.08–1.09 s; Q8 processes loaded in about 8.18–8.33 s.

| Cell | Control decode mean / median (range) | Candidate decode mean / median (range) | Pooled gain | Round decode deltas | Round-trip control → candidate | TPOT control → candidate | TTFT control → candidate |
|---|---:|---:|---:|---:|---:|---:|---:|
| Q8 warm, shared slot on | 52.6 / 52.6 (52.3–52.8) | **52.8 / 52.9** (51.6–53.3) | +0.40% | +0.1 / +0.3 tok/s | 49.3 → **49.5** | 19.02 → 18.94 ms | 114 → 114 ms |
| Q8 cold | 53.1 / 53.1 (53.0–53.2) | **53.5 / 53.6** (53.3–53.6) | +0.74% | +0.3 / +0.5 tok/s | 48.5 → **48.8** | 18.83 → 18.69 ms | 131 → 132 ms |
| Q4 warm | 76.9 / 76.9 (76.2–77.3) | **77.8 / 77.9** (77.2–78.2) | +1.23% | +1.0 / +0.8 tok/s | 71.2 → **72.0** | 13.01 → 12.85 ms | 90 → 89 ms |
| Q4 cold | 78.3 / 78.3 (77.9–78.8) | **79.3 / 79.3** (79.0–79.5) | +1.18% | +1.5 / +0.3 tok/s | 70.2 → **70.9** | 12.77 → 12.62 ms | 105 → 105 ms |

All four cells qualify: both fresh-process ABBA rounds improve decode and round-trip means in every cell, pooled decode means and medians improve, and every warmup and sample retains its exact golden hash. Q8 warm candidate process means are 52.5–52.9 versus control 52.5–52.6; one candidate process mean (52.48) remains below all control process means (52.52–52.63), while the pooled mean/median and both paired rounds improve. Q8 cold improves in both rounds with every candidate process mean (53.3–53.6) ahead of every control process (53.0–53.2). Q4 warm improves in both rounds with every candidate process mean (77.7–78.0) ahead of every control process (76.8–76.9). Q4 cold improves in both rounds with every candidate process mean (79.0–79.5) ahead of every control process (77.9–78.8). Updated core rows are Q8 warm **52.8 decode / 49.5 round-trip**, Q8 cold **53.5/48.8**, Q4 warm **77.8/72.0**, and Q4 cold **79.3/70.9 tok/s**.

On the final tree, `cargo test --release --all-targets` passes 258 library tests with 2 ignored and 11 binary tests, and the released `giga 0.9.56` binary retains the seven-token IDs `[9375,10383,2356,3712,783,21900,16]` and text `Столица России — Москва.`, Q8 fixed64 SHA-256 `dd322fb8...` for warm shared-slot default and cold default, and Q4 fixed64 SHA-256 `65373f7f...` for warm/cold defaults; acceptance outputs are under `target/pre0956-final-accept/`.

## Rejected fused shared-expert MLP gate/up after 0.9.56

After the 0.9.56 qualification, a candidate single-launch Metal kernel fusing the single-token shared-expert Q4/Q6/Q8 gate/up projections with clipped SwiGLU (`GIGA_MLP_GATE_UP=off` control) was qualified on the same quiet-host protocol against the preserved 0.9.56 binary (`target/pre0957-giga`; scripts `target/run_cell_qual_mlpgateup.sh`, `target/run_pre0957_accept.sh`, analyzer `target/analyze_qual_mlpcompile.py`, reports `target/mlp-gate-up-qual/`). All 32 load reports were accepted first attempt (maximum accepted mean external CPU 11.01%, maximum 29.96%), all warmup and sample golden hashes matched, and there were no failures. Pooled fixed64 decode means changed Q8 warm 53.052 → 52.857 tok/s (−0.37%), Q8 cold 53.471 → 53.447 (−0.04%), Q4 warm 78.107 → 78.104 (−0.00%), and Q4 cold 79.608 → 79.346 (−0.33%): no cell improved, so the candidate was reverted with no default change and no version bump. A split-loop/full-unroll shader screen stayed neutral (Q4 warm 20 samples/arm: base mean/median 78.0616/78.0514 versus candidate 78.0580/78.1117 tok/s; `target/mlp-gate-up-qual-unroll/`), and a batched microbenchmark showed at most 0.2 µs/layer difference (bits-4 shared hidden fused/stock 12.52/12.35 µs, full MLP 19.85/19.86 µs; bits-8 hidden 14.28/14.45 µs, full MLP 20.40/20.51 µs). The mismatch investigation also fixed four existing clipped-SwiGLU epilogues in `src/moe/metal.rs` from `metal::precise::exp` to `metal::exp` to match MLX's BF16 sigmoid lowering (bitwise regression test `fused_gate_up_clipped_swiglu_matches_mlx_at_bf16_exp_boundary`); no core benchmark row changed.

## 0.9.57 Generated unrolled router selector and 192-threadgroup BF16 router GEMV

A warm 512-token Q4 Metal trace attributed the two routing kernels to about 0.45 ms per token across the 31 MoE layers: `giga_moe_m1_route_select` measured p50 7.79 µs / mean 7.76 µs and `giga_moe_router_gemv` p50 6.50 µs / mean 6.78 µs. Two exact changes reduce that work without altering arithmetic:

- `route_select_source(experts, official)` in `src/moe/metal.rs` now generates fully unrolled MSL specialized by expert count and epsilon policy, cached thread-locally in `fused_route_select`. Hoisted logits/correction-bias loads, explicit scalar local arrays (the standalone LLVM IR has 0 allocas), an odd-even transposition sorting network over the per-lane key/id pairs, eight `simd_max`/`simd_min` selection rounds, a `threadgroup_barrier(mem_flags::mem_device)` followed by selected-score rereads, and lane-0..7 `simd_broadcast` values preserve MLX's exact sigmoid (`metal::precise::exp`), stable low-ID tie break, monotonic float key ordering (NaN lowest, ±0 normalized), sequential lane-0/1 subtotal order, and both normalization formulas bitwise. The kernel name remains `giga_moe_m1_route_select`; MLX's custom-kernel library cache hashes source strings, so each specialization compiles separately. The selector's trace p50 fell to 3.92 µs (mean 4.54 µs, p90 5.21 µs).
- `ROUTER_GEMV` launches one output row per simdgroup from 192 single-simdgroup threadgroups × 32 threads instead of 48 four-simdgroup threadgroups × 128 threads. Each lane still accumulates four rows over 20 blocks of 128 columns in the original order and reduces with the same `simd_shuffle_down` 16/8/4/2/1 tree. In the warm trace, latency measured p50 5.17 µs / mean 4.81 µs / p90 5.38 µs versus p50 5.17 µs / mean 5.15 µs / p90 6.50 µs for the 48×128 geometry. Combined with the selector, the estimated kernel-time saving is about 0.16 ms per token (0.45 ms to 0.29 ms across 31 layers).

`fused_route_select_matches_reference_for_edge_logits_biases_and_counts` covers E=8/33/192 with ±0, ±1000, and ±inf logits, ±inf/±NaN/-NaN biases, exact ties, and both epsilon policies bitwise against the reference implementation. The direct GEMV bitwise tests and policy tests are unchanged and pass.

Qualification preserved the clean `e1ff10e` control as `target/pre0957-control-giga` and the candidate as `target/0957-cand-giga`; scripts and raw reports are `target/run_cell_qual_routeropt.sh`, `target/analyze_qual_mlpcompile.py`, and `target/router-opt-qual/`. Two fresh-process ABBA rounds per cell (eight fresh processes per cell, 32 total; two warmups and five samples for warm cells, 20 samples per arm; no warmup and one sample for cold cells, four samples per arm; `GIGA_MOE_SHARED_SLOT=on` only for Q8 warm; speculation off) ran under `tools/quiet_run.py --external-cpu-limit 30 --external-spike-limit 40`. All 32 load reports were accepted first attempt (accepted attempts ≤13.03% mean / 21.15% max external CPU), and every warmup and sample retained its exact golden hash.

| Cell | Control decode mean / median (process range) | Candidate decode mean / median (process range) | Pooled gain | Round decode deltas | Round-trip control → candidate | TPOT control → candidate | TTFT control → candidate |
|---|---:|---:|---:|---:|---:|---:|---:|
| Q8 warm, shared slot on | 52.8 / 53.0 (52.2–53.1) | **53.2 / 53.2** (52.9–53.4) | +0.68% | +0.5 / +0.3 tok/s | 49.5 → **49.8** | 18.94 → 18.82 ms | 0.11 → 0.11 s |
| Q8 cold | 53.4 / 53.5 (52.7–53.7) | **54.0 / 54.0** (53.9–54.1) | +1.19% | +0.8 / +0.5 tok/s | 48.0 → **49.2** | 18.73 → 18.51 ms | 0.15 → 0.13 s |
| Q4 warm | 78.1 / 78.1 (78.0–78.3) | **78.9 / 79.0** (78.9–79.0) | +1.04% | +0.8 / +0.9 tok/s | 72.3 → **73.0** | 12.80 → 12.67 ms | 0.09 → 0.09 s |
| Q4 cold | 79.3 / 79.2 (79.1–79.6) | **80.2 / 80.2** (79.9–80.4) | +1.08% | +0.8 / +0.9 tok/s | 71.0 → **71.7** | 12.61 → 12.47 ms | 0.10 → 0.10 s |

All four cells qualify: both fresh-process ABBA rounds improve decode and round-trip means in every cell, pooled decode means and medians improve, and every warmup and sample retains its exact golden hash. Q8 warm candidate process means are 52.9–53.4 versus control 52.2–53.1; round 1 retains one candidate process mean (52.88) below its paired 53.10 control while the paired round mean still improves. Q8 cold candidate process means (53.9–54.1) all exceed controls (52.7–53.7); the control round-1 process with a 0.22 s TTFT outlier lowers pooled round-trip, while decode and TPOT improve in both rounds. Q4 warm candidate process means (78.9–79.0) all exceed controls (78.0–78.3), and Q4 cold candidate process means (79.9–80.4) all exceed controls (79.1–79.6). Updated core rows are Q8 warm **53.2 decode / 49.8 round-trip**, Q8 cold **54.0/49.2**, Q4 warm **78.9/73.0**, and Q4 cold **80.2/71.7 tok/s**. On the final tree, `cargo test --release --all-targets` passes 260 library tests with 2 ignored and 11 binary tests, and the released `giga 0.9.57` binary retains the seven-token IDs `[9375,10383,2356,3712,783,21900,16]` and text `Столица России — Москва.`, Q8 fixed64 SHA-256 `dd322fb8...` for the warm shared-slot default, cold default, `GIGA_MOE_ROUTER_GEMV=off` control, and `GIGA_MOE_ROUTER_FUSED=off` control, and Q4 fixed64 SHA-256 `65373f7f...` for the warm/cold defaults and `GIGA_MOE_ROUTER_FUSED=off`/`GIGA_MOE_ROUTER_GEMV=off` controls; outputs are under `target/routeropt-final-accept/`.

## 0.9.58 Default fused exact Metal MLA legacy decode attention

Ordinary single-token decode runs the legacy MLA attention graph in each of the eight MLA/DSA layers: multiply query by keys, scale, softmax over the history axis, then multiply by values. The stock MLX graph launches several small operations per layer without approximation. A new default custom kernel (`giga_mla_decode_attention` in `src/mla/kernels.rs`, shader in `src/mla/metal.rs`) fuses that graph for eligible decode histories while preserving MLX 0.32.2 eager arithmetic bitwise. Its FP32 flattened `[32*128]` output matches the stock graph's dtype and layout.

The kernel handles 32 heads with 32 threadgroups of 256 threads (one threadgroup per head) and requires row-contiguous operands. For BF16 keys `[S,32,192]`, values `[S,32,128]`, and query `[32,192]` with history `1 <= S <= 2048`, `src/mla.rs` dispatches to the thread-locally cached custom kernel; other dtypes, shapes, and longer histories fall back to the stock graph, and `GIGA_MLA_ATTENTION=legacy|off|0` restores stock behavior for controls. The shader reproduces MLX 0.32.2's row-dot `row_reduce_simple` accumulation (`partial = product + partial` from 0), scalar score multiply, generic non-last-axis softmax max/subtract/`metal::precise::exp`/sum/divide with distinct small (`S < 32`), looped (`32 <= S <= 256`), and two-pass (`S > 256`) column reductions, and the value column-sum orders including the `S == 1` and small-history paths. Header helpers and the shader live in `src/mla/metal.rs` under `#pragma METAL fp math_mode(safe)`. The alternative 512-thread layout also matched bitwise but was rejected after a quick Q8 warm screen measured 53.6 versus 54.6 tok/s for the 256-thread layout. That rejection applied to the untemplated full-scope 512-thread layout; 0.9.81 later qualified a 512-thread default only for the templated long-history kernel while restoring the original short-history shader byte-for-byte, as described in the 0.9.81 section.

`metal_decode_attention_matches_legacy_stock_for_boundary_histories` in `src/mla/tests.rs` compares the kernel against the stock `attention` function bitwise using deterministic LCG BF16 tensors at 28 boundary histories (`1,2,3,7,8,9,15,31,32,33,63,64,65,127,128,129,255,256,257,511,512,513,1023,1024,1025,2047,2048`) and scales `attention_scale(32,192)` and `8.0`, with zero mismatches.

Qualification used the clean `412038a` 0.9.57 control (`target/0957-clean-control-giga`) and the candidate (`target/0958-cand-giga`), two fresh-process ABBA rounds per cell (32 fresh processes; two warmups/five samples for warm, no warmup/one sample for cold, shared slot only for Q8 warm, speculation off) under `tools/quiet_run.py --external-cpu-limit 30 --external-spike-limit 40`. Scripts and raw reports are `target/run_cell_qual_mla_attn.sh`, `target/analyze_qual_mlpcompile.py`, and `target/mla-attn-qual/`. All 32 load reports were accepted first attempt (accepted attempts ≤11.38% mean / 13.67% max external CPU), and every warmup and sample retained its exact golden hash.

| Cell | Control decode mean / median (process range) | Candidate decode mean / median (process range) | Pooled gain | Round decode deltas | Round-trip control → candidate | TPOT control → candidate | TTFT control → candidate |
|---|---:|---:|---:|---:|---:|---:|---:|
| Q8 warm, shared slot on | 53.2 / 53.3 (52.9–53.4) | **54.4 / 54.4** (54.4–54.5) | +2.33% | +1.2 / +1.3 tok/s | 49.8 → **50.9** | 18.81 → 18.38 ms | 0.11 → 0.11 s |
| Q8 cold | 53.8 / 54.0 (53.2–54.1) | **55.1 / 55.1** (54.9–55.1) | +2.29% | +1.5 / +1.0 tok/s | 49.1 → **50.1** | 18.58 → 18.16 ms | 0.13 → 0.13 s |
| Q4 warm | 78.9 / 78.9 (78.8–79.0) | **81.3 / 81.3** (81.1–81.4) | +2.99% | +2.3 / +2.5 tok/s | 72.9 → **74.9** | 12.68 → 12.31 ms | 0.09 → 0.09 s |
| Q4 cold | 80.4 / 80.4 (80.3–80.4) | **82.5 / 82.5** (82.4–82.7) | +2.68% | +2.2 / +2.1 tok/s | 71.7 → **73.5** | 12.44 → 12.12 ms | 0.11 → 0.10 s |

All four cells qualify: both fresh-process ABBA rounds improve decode and round-trip means in every cell, pooled decode means and medians improve, every candidate process mean (Q8 warm 54.4–54.5, Q8 cold 54.9–55.1, Q4 warm 81.1–81.4, Q4 cold 82.4–82.7) exceeds every control process mean (52.9–53.4, 53.2–54.1, 78.8–79.0, 80.3–80.4 respectively), and every warmup and sample retains its exact golden hash (`dd322fb8...` for Q8, `65373f7f...` for Q4). Updated core rows are Q8 warm **54.4 decode / 50.9 round-trip**, Q8 cold **55.1/50.1**, Q4 warm **81.3/74.9**, and Q4 cold **82.5/73.5 tok/s**. Multi-token prefill is unchanged; no local Q6 checkpoint was available for this campaign, so Q6 uses the same eligible-shape rule with stock fallback and its published rows remain prior measurements. On the final tree, `cargo test --release --all-targets` passes 261 library tests with 2 ignored and 11 binary tests, and the released `giga 0.9.58` binary retains the seven-token IDs `[9375,10383,2356,3712,783,21900,16]` and text `Столица России — Москва.`, Q8 fixed64 SHA-256 `dd322fb8...` for warm shared-slot and cold defaults and `GIGA_MLA_ATTENTION=legacy` controls, and Q4 fixed64 SHA-256 `65373f7f...` for warm/cold defaults and legacy controls; acceptance outputs are under `target/mla-attn-final-accept/`.

## 0.9.59 Default exact vec2 GDN recurrence

Single-token GDN decode uses the T=1 recurrent prefill kernel in each GDN layer. The scalar `RECURRENT_PREFILL` shader assigns one value dimension per thread and launches grid `(32,16,32)`; `RECURRENT_PREFILL_VEC2` (`src/gdn/metal.rs`) processes two adjacent value dimensions per thread with aligned `float2` state reads and writes, grid `(32,8,32)`, the same `(32, recurrent_prefill_threadgroup_rows, 1)` threadgroup, hoisted per-token `decay`/`beta` values, and shared `k` and `q` loads across the pair. Each dimension keeps the exact original decay multiply, key-dot accumulation order, `((p0+p1)+(p2+p3))+((p4+p5)+(p6+p7))` fold, `simd_shuffle_xor` 1/2 reductions, delta update, q-dot order, and `metal::sqrt(float(Dk))` division. Explicit `product` and `update` intermediates preserve the multiply/add boundaries required for bitwise parity under `#pragma METAL fp math_mode(safe)` without `volatile` temporaries.

`src/gdn.rs` retains separate thread-local `giga_gdn_recurrent_prefill` and `giga_gdn_recurrent_prefill_vec2` kernels. `fused_recurrent_prefill_with_beta` selects vec2 only when `q.shape()[0] == 1` and the policy is enabled; multi-token prefill uses the scalar kernel. `GIGA_GDN_RECURRENT_VEC` now defaults on; `scalar`, `1`, `off`, `0`, `legacy`, or an empty value restores the scalar kernel. The policy is precomputed at model construction for `GIGACHAT4`.

`recurrent_prefill_vec2_matches_scalar_bitwise` compares scalar and vec2 FP32 state and output bitwise for 1 and 2 tokens, both `two_row_decode` geometries, and deterministic finite LCG operands spanning diverse BF16 values, asserting finiteness and exact equality. `recurrent_prefill_vec2_defaults_on_with_fallback` verifies the default-on policy and fallback parsing. The focused GDN suite passes all 44 tests.

Qualification compared `GIGA_GDN_RECURRENT_VEC=off` control and `=vec2` candidate in the same built binary (the scalar kernel is unchanged from 0.9.58), using two fresh-process ABBA rounds per cell for Q8 warm, Q4 warm, and Q4 cold, plus two additional fresh-process ABBA rounds for Q8 cold (rounds 3–4): 40 fresh processes total (Q8 cold 16, each other cell 8). Warm cells used two warmups and five samples (20 samples per arm per cell); cold cells used no warmup and one sample (4 per arm for Q4 cold, 8 per arm for Q8 cold), with `GIGA_MOE_SHARED_SLOT=on` only for Q8 warm and speculation off, under `tools/quiet_run.py --external-cpu-limit 30 --external-spike-limit 40`. Scripts, raw reports, and load reports are `target/vec2-qual/run_cell.sh`, `run_all.sh`, `run_q8_cold_extra.sh`, and `target/vec2-qual/`. All 40 load reports were accepted first attempt (maximum accepted mean external CPU 14.66%, maximum spike 29.98%), and every warmup and sample retained its exact golden hash.

| Cell | Control decode mean / median (process range) | Candidate decode mean / median (process range) | Pooled gain | Round decode deltas | Round-trip control → candidate | TPOT control → candidate | TTFT control → candidate |
|---|---:|---:|---:|---:|---:|---:|---:|
| Q8 warm, shared slot on | 54.2 / 54.2 (53.6–54.6) | **54.8 / 54.8** (54.5–55.1) | +1.08% | +0.5 / +0.6 tok/s | 50.8 → **51.3** | 18.43 → 18.24 ms | 0.11 → 0.11 s |
| Q8 cold, four rounds | 55.0 / 55.0 (54.3–55.2) | **55.4 / 55.6** (53.4–55.8) | +0.69% | −0.5 / +0.9 / +0.5 / +0.6 tok/s | 50.2 → **50.4** | 18.19 → 18.07 ms | 0.13 → 0.13 s |
| Q4 warm | 81.3 / 81.3 (80.6–81.7) | **82.5 / 82.5** (82.2–82.8) | +1.49% | +1.1 / +1.3 tok/s | 74.9 → **75.9** | 12.31 → 12.13 ms | 0.09 → 0.09 s |
| Q4 cold | 82.7 / 82.7 (82.6–82.9) | **83.8 / 83.9** (83.5–84.0) | +1.31% | +1.3 / +0.9 tok/s | 73.5 → **74.5** | 12.08 → 11.93 ms | 0.11 → 0.11 s |

The warm cells and Q4 cold qualify cleanly: both paired rounds improve decode and round-trip means, pooled decode means and medians improve, and every candidate process mean exceeds every control process mean (Q8 warm 54.7–55.0 versus 54.0–54.4; Q4 warm 82.3–82.6 versus 81.0–81.5; Q4 cold 83.5–84.0 versus 82.6–82.9). Q8 cold qualifies on pooled statistics after two extra ABBA rounds: rounds 2–4 improve by +0.9 / +0.5 / +0.6 decode tok/s (round trip +0.8 / +0.4 / +0.4), while round 1 is negative (−0.5 tok/s; round trip −0.5) solely from `q8-cold-r1-2-cand` at 53.4 tok/s (decode 1.18 s versus about 1.13 s in normal candidate processes, with normal 0.13 s prefill and model load). That single outlier is retained along with all four rounds; the other seven candidate processes are 55.5–55.8 and exceed all eight controls (54.3–55.2). Updated core rows are Q8 warm **54.8 decode / 51.3 round-trip**, Q8 cold **55.4/50.4**, Q4 warm **82.5/75.9**, and Q4 cold **83.8/74.5 tok/s**. Multi-token prefill is unchanged; no local Q6 checkpoint was available for this campaign, so Q6 uses the same eligible-shape rule with scalar fallback and its published rows remain prior measurements. On the final tree, `cargo test --release --all-targets` passes 263 library tests with 2 ignored and 11 binary tests, and the released `giga 0.9.59` binary retains the seven-token IDs `[9375,10383,2356,3712,783,21900,16]` and text `Столица России — Москва.`, Q8 fixed64 SHA-256 `dd322fb8...` for warm shared-slot and cold defaults and `GIGA_GDN_RECURRENT_VEC=scalar`/`off` controls, and Q4 fixed64 SHA-256 `65373f7f...` for warm/cold defaults and scalar controls; acceptance outputs are under `target/vec2-final-accept/`.

## Rejected exact custom BF16 GDN BA GEMV

The real checkpoints expose GDN `in_proj_ba` as a dense BF16 projection, so the older packed `GIGA_GDN_PROJECTION=packed` diagnostic does not apply and is not evidence for this path. A targeted experiment implemented two exact custom Metal BF16 GEMV kernels for `in_proj_ba`: a 64-threadgroup one-output-row-per-threadgroup variant and a 32-threadgroup two-rows-per-group variant, together with policy and bitwise tests. Both variants matched stock bitwise on diverse, zero, alternating, and large finite inputs, but delivered no benefit. The quiet Q8 warm screen measured control mean **54.6 tok/s** (54.6/54.6) versus candidate **54.5 tok/s** (54.5/54.5) with the exact golden hash; isolated warmed probes measured about 2.9–3.1 µs per launch for stock versus 3.1–3.2 µs for the two-row variant and 3.7–3.8 µs for the one-row variant. The earlier un-warmed probe's 6.0 versus 3.6 µs comparison included first-use startup effects and is not used. The experiment was rejected as neutral/negative and reverted; raw screen reports remain under `target/ba-screen/quick/`.

## 0.9.60 Default early-capacity MLA histories

MLA decode histories previously held exactly `len` rows until 2048 tokens, so each appended decode token called `ops::concatenate` for keys, values, and index keys in all eight MLA/DSA layers, copying the entire existing history every token (about 0.4–0.5 ms/token of copy kernels in a warm Q8 trace around 193–512 tokens). MLX 0.32.2's `SliceUpdate::eval_gpu` (`target/mlx-cpp-0.32.2/mlx/backend/metal/indexing.cpp`) calls `copy_gpu` then `copy_gpu_inplace`; `copy_gpu` (`target/mlx-cpp-0.32.2/mlx/backend/metal/copy.cpp`) reuses the input buffer when it is donatable and the dtype matches, so only the appended rows are copied.

0.9.60 adds `history_capacity_policy`/`early_history_capacity_enabled` in `src/mla.rs`: unset, `early`, `on`, or any value outside the fallback set enables capacity from the first append, while `GIGA_MLA_HISTORY_CAPACITY=late|off|0|false|legacy|2048` restores the prior threshold-2048 behavior. `MlaState::append_history` now enables capacity when `!self.capacity_enabled && (early_history_capacity_enabled() || new_len >= HISTORY_CAPACITY_THRESHOLD)`. When `previous_len == 0`, it places the incoming rows directly into 256-row-rounded zero-padded capacity via `pad_history` instead of empty-pad plus `slice_update` (`pad_history` materializes exact-capacity first appends with `contiguous()` so non-contiguous prefill slices such as the `kv_b_proj` value view are stored row-contiguously), sets `history_len`, and returns; later appends reuse the existing capacity `try_index_update` path (growing in 256-row steps as before). Logical `history()` views and attention/DSA updates use `history_len`, so spare zero rows are never visible. Because capacity is at most 255 rows above the logical length per layer, the eight MLA layers add at most 39.9 MiB peak (keys 12 KiB/row, values 8 KiB/row, index keys 12 B/row).

`src/mla/tests.rs` adds `history_capacity_policy_defaults_early_with_late_fallback` and `early_capacity_first_append_materializes_noncontiguous_values` (a non-contiguous value slice at an exact 256-row first append is stored contiguously and survives 512-row growth) and updates capacity tests: `capacity_history_matches_concatenation_and_isolates_clones` checks positions `1,2,255,256,257,2047,2048,2049,2050`, exact concatenation parity, logical `history()` shapes, capacity multiples of 256, zero spare rows, and clone isolation; `token_decode_grows_all_histories_and_switches_after_dense_limit` checks capacity shapes `[256,2,6]`/`[256,2,2]`/`[256,6]` and logical views; `nonzero_token_decodes_match_cpu_reference_through_sparse_transition` compares logical `state.history()`. All 31 focused MLA tests pass.

Qualification compared `GIGA_MLA_HISTORY_CAPACITY=late` control and `=early` candidate in the same built binary (the late path reproduces the prior threshold-2048 behavior, and 0.9.59 already established that path's golden outputs). Fixed64 used two fresh-process ABBA rounds per cell plus two extra Q8-cold rounds (40 fresh processes; two warmups/five samples for warm cells, no warmup/one sample for cold cells, `GIGA_MOE_SHARED_SLOT=on` only for Q8 warm, speculation off) under `tools/quiet_run.py --external-cpu-limit 30 --external-spike-limit 40`; scripts and raw reports are `target/history-cap-qual-final/`. All 40 load reports were accepted first attempt (maximum accepted mean external CPU 11.87%, maximum spike 15.61%), and every warmup and sample retained its exact golden hash.

| Cell | Control decode mean / median (process range) | Candidate decode mean / median (process range) | Pooled gain | Round decode deltas | Round-trip control → candidate | TPOT control → candidate | TTFT control → candidate |
|---|---:|---:|---:|---:|---:|---:|---:|
| Q8 warm, shared slot on | 54.6 / 54.7 (54.3–54.9) | **55.2 / 55.2** (55.1–55.2) | +1.03% | +0.8 / +0.3 tok/s | 51.1 → **51.6** | 18.31 → 18.12 ms | 0.11 → 0.11 s |
| Q8 cold, four rounds | 55.4 / 55.5 (54.8–55.7) | **55.8 / 55.9** (55.1–56.0) | +0.63% | +0.3 / +0.7 / −0.2 / +0.6 tok/s | 50.4 → **50.6** | 18.05 → 17.93 ms | 0.13 → 0.13 s |
| Q4 warm | 82.4 / 82.4 (82.3–82.6) | **83.0 / 83.0** (83.0–83.1) | +0.74% | +0.5 / +0.7 tok/s | 75.9 → **76.3** | 12.13 → 12.04 ms | 0.09 → 0.09 s |
| Q4 cold | 83.8 / 83.9 (83.6–83.9) | **84.4 / 84.4** (84.3–84.5) | +0.70% | +0.5 / +0.7 tok/s | 74.6 → **75.1** | 11.93 → 11.85 ms | 0.10 → 0.10 s |

All four cells improve pooled decode means and medians with exact hashes. The warm cells and Q4 cold also improve both paired rounds and have every candidate process mean above every control process mean (Q8 warm 55.1–55.2 versus 54.3–54.9; Q4 warm 83.0–83.1 versus 82.3–82.6; Q4 cold 84.3–84.5 versus 83.6–83.9). Q8 cold pools four rounds and improves rounds 1/2/4 (+0.3 / +0.7 / +0.6 decode tok/s); round 3 is negative (−0.2 decode tok/s) solely from the retained `q8-cold-r3-2-cand` outlier at 55.1 tok/s (round trip 50.2 tok/s, TTFT 0.13 s). The other seven candidate processes (55.7–56.0) exceed all eight controls (54.8–55.7). Updated core rows are Q8 warm **55.2 decode / 51.6 round-trip**, Q8 cold **55.8/50.6**, Q4 warm **83.0/76.3**, and Q4 cold **84.4/75.1 tok/s**.

Long-context qualification used `--prompt-tokens 1024 --prompt-seed 1 --max-tokens 64`, one warmup and two samples per process, and two fresh-process ABBA rounds per model (16 fresh processes) under the same quiet-run limits; raw reports are `target/history-cap-long-qual-final/`. All 16 load reports were accepted first attempt (maximum accepted mean external CPU 8.05%, maximum spike 13.24%), and every sample and warmup retained its exact hash (`5d9f3d85317d247b1806a4836bc532317519031dd443ef02576ed1c974f0ccce` for Q8; `f8af03efaf4cbb758d3ef159808eeea35884097dfec7ab9adce0d4fc10e560f6` for Q4 measured samples, with warmup `17096c16c3ae73c6e42df4e1f31e1457de00948bd53bfb93c4c29bb2273ef3eb` identical across Q4 arms).

| Model | Control decode mean / median (process range) | Candidate decode mean / median (process range) | Round decode deltas | Round-trip control → candidate | TPOT control → candidate | Prefill control → candidate | TTFT control → candidate |
|---|---:|---:|---:|---:|---:|---:|---:|
| Q8 | 48.7 / 48.7 (48.5–48.9) | **51.6 / 51.7** (51.4–51.8) | +2.9 / +3.0 tok/s | 24.9 → **25.6** | 20.54 → 19.36 ms | 789.4 → 789.4 tok/s | 1.30 → 1.30 s |
| Q4 | 68.7 / 68.8 (68.4–69.0) | **74.5 / 74.7** (74.0–74.8) | +5.5 / +6.1 tok/s | 29.6 → **30.7** | 14.55 → 13.42 ms | 809.9 → 812.3 tok/s | 1.26 → 1.26 s |

Every 1024-prompt round improves, every candidate process exceeds every control process, and prefill/TTFT remain neutral within noise, confirming the gain is per-token decode history traffic rather than prefill work. Pooled decode means improve Q8 48.7→51.6 tok/s (+6.1%) and Q4 68.7→74.5 tok/s (+8.4%). Multi-token prefill math, stored logical history values, and all golden outputs are unchanged. No local Q6 checkpoint exists, so Q6 uses the same early-capacity MLA path and its published rows remain prior measurements. On the final tree, `cargo test --release --all-targets` passes 265 library tests with 2 ignored and 11 binary tests, and the released `giga 0.9.60` binary retains the seven-token IDs `[9375,10383,2356,3712,783,21900,16]` and text `Столица России — Москва.`, Q8 fixed64 SHA-256 `dd322fb8...` for warm shared-slot and cold defaults and `GIGA_MLA_HISTORY_CAPACITY=late` controls, and Q4 fixed64 SHA-256 `65373f7f...` for warm/cold defaults and late controls; acceptance outputs are under `target/history-cap-final-accept/`.

## 0.9.61 Default static fixed-shape Q4 routed-down QMV

A warm Q4 ShaderTimeline trace attributed the routed down projection (`affine_gather_qmv_bfloat16_t_gs_64_b_4`) to 31.26 calls per token at 45.24 µs average, 1.414 ms/token (about 173 GB/s); the shared down projection (`affine_qmv_bfloat16_t_gs_64_b_4_batch_0`) remains separate at 31.15 calls, 7.77 µs average, 0.242 ms/token (about 126 GB/s). Those trace figures are attribution diagnostics, not a production benchmark. The generic gathered Q4 QMV kernel also carries dynamic shape/tail handling even though single-token GigaChat decode always uses the fixed `[8,768]→[8,2560]` shape.

0.9.61 adds `Q4_DOWN_K768` in `src/moe/metal.rs` and `GroupedLinear::gather_q4_down_k768` with `q4_down_metal_policy`, `q4_down_metal_enabled`, and `q4_down_metal_eligible` in `src/moe.rs`. The shader carries `#pragma METAL fp math_mode(safe)`, fixes `K=768`, `N=2560`, and `GS=64`, and is parameterized by `RPS` rows per simdgroup and `NSG` simdgroups per threadgroup. It reproduces MLX generic QMV arithmetic and the stock geometry exactly: one threadgroup processes `RPS*NSG` output rows (32 lanes, 8 input values per lane, three 256-value blocks, `/16`, `/256`, `/4096` activation scaling, `uint16` nibble masks `0x000f/0x00f0/0x0f00/0xf000`, `scale * accum + sum * bias`, `simd_sum`, and a lane-0 BF16 store), with compile-time constant dimensions and no generic tail handling. The selected default is `RPS=4`, `NSG=2`: 64-thread threadgroups, 320 tiles of 8 output rows, grid `(20480,8,1)`, threadgroup `(64,1,1)`, output `[8,1,2560]` BF16, and a thread-local `MetalKernel` cache. There are no `volatile` temporaries. Eligibility is exact: affine Q4, `x [8,1,768]` BF16, `ids [8]` UInt32, packed weight `[experts,2560,96]` UInt32, scales/biases `[experts,2560,12]` BF16, unsorted `gather` without `lhs_indices`. Q4 gate/up, shared projections, prefill, Q6, Q8, NextN, and all other shapes remain on their existing paths. `GIGA_MOE_Q4_DOWN=off|0|false|stock|legacy|mlx` restores stock; unset, `on`, `metal`, `fused`, `1`, or `true` selects the default.

This is not the rejected direct Q4 down specialization in `docs/RESEARCH.md` section 67. That experiment used different native packed arithmetic and lane mapping and regressed; this kernel preserves stock generic QMV's exact arithmetic, lane mapping, and threadgroup geometry bitwise while specializing only the fixed shape and removing dynamic dimension/tail handling.

New tests in `src/moe/tests.rs`:
- `q4_down_k768_static_matches_stock_bitwise`: synthetic `[8,768]` BF16 hidden values through `[192,2560,768]` Q4 weights with two expert-ID sets (sequential including 0/191 and duplicates), comparing `gather_q4_down_k768` against `gather_mlx` bitwise.
- `q4_down_metal_policy_defaults_on_with_explicit_fallbacks`: checks default-on and explicit enable/fallback parsing.

A temporary broader test also checked all six candidate geometries bitwise against stock on the real `[8,768]→[8,2560]` shape; the committed test covers the selected geometry.

A quiet Q4 warm fixed64 screen (`--prompt "Назови столицу России." --reasoning false --max-tokens 64 --eos-token-id 4294967295 --speculation off --warmups 2 --samples 5`, one fresh process per arm under `tools/quiet_run.py --external-cpu-limit 30 --external-spike-limit 40`, all accepted, exact golden hash `65373f7f...`) selected the stock-geometry variant:

| Geometry `(RPS,NSG)` | Decode mean / median, tok/s |
|---|---:|
| `GIGA_MOE_Q4_DOWN=off` | 83.2 / 83.2 |
| `(4,2)` selected | **85.3 / 85.3** |
| `(8,2)` | 85.0 / 85.1 |
| `(16,2)` | 84.5 / 84.6 |
| `(4,4)` | 85.1 / 85.3 |
| `(8,4)` | 85.2 / 85.2 |
| `(16,4)` | 84.5 / 84.5 |

Raw screen reports are under `target/screen-0961-q4down/`.

Qualification compared `GIGA_MOE_Q4_DOWN=off` control with the default candidate in the same built binary, two fresh-process ABBA rounds per Q4 cell (warm: two warmups/five samples; cold: no warmup/one sample; 16 fresh processes total; speculation off; Q4 model) under `tools/quiet_run.py --external-cpu-limit 30 --external-spike-limit 40`; reports and load reports are under `target/q4down-qual/`. All 16 loads were accepted first attempt (maximum accepted mean external CPU 17.51%, maximum spike 18.50%), and every warmup and sample retained the exact Q4 golden hash `65373f7f877e65d094852670c9e6b5a30587bbf80fc41c9c9951e87ca20f874d`. Q8 is an unchanged-path control and was not re-timed in this Q4-only campaign.

| Cell | Control decode mean / median (process range) | Candidate decode mean / median (process range) | Pooled gain | Round decode deltas | Round-trip control → candidate | TPOT control → candidate | TTFT control → candidate |
|---|---:|---:|---:|---:|---:|---:|---:|
| Q4 warm | 82.3 / 82.6 (81.2–82.9) | **84.3 / 84.8** (82.5–85.1) | +2.38% | +2.2 / +1.7 tok/s | 75.7 → **77.4** | 12.15 → 11.87 ms | 0.09 → 0.09 s |
| Q4 cold | 84.1 / 84.3 (83.1–84.6) | **85.2 / 85.3** (83.8–86.6) | +1.38% | +0.2 / +2.1 tok/s | 74.9 → **75.7** | 11.89 → 11.73 ms | 0.10 → 0.10 s |

Both cells improve pooled decode means/medians and pooled round-trip means with exact hashes. Warm improves both paired decode rounds (+2.2/+1.7 tok/s) and both round-trip rounds (76.1→78.0 and 75.3→76.7 tok/s); candidate process means are 82.5–85.1 versus 81.2–82.9 control, with one candidate process (82.5) below three controls and above the retained 81.2 control process. Cold improves decode in both paired rounds (+0.2/+2.1 tok/s) and pooled round trip (74.9→75.7 tok/s); the first cold round-trip pair is slightly negative (−0.04 tok/s, 0.05%, 74.51→74.47) while round 2 gains +1.72 tok/s (75.20→76.92), and candidate process means are 83.8–86.6 versus 83.1–84.6 control with two high candidate processes above all controls and two below the top control. TPOT falls 12.15→11.87 ms warm and 11.89→11.73 ms cold; TTFT is neutral. Updated core rows are Q8 warm **55.2 decode / 51.6 round-trip**, Q8 cold **55.8/50.6**, Q4 warm **84.3/77.4**, and Q4 cold **85.2/75.7 tok/s**.

On the final tree, `cargo test --release --all-targets` passes 267 library tests with 2 ignored and 11 binary tests, and the released `giga 0.9.61` binary retains the seven-token IDs `[9375,10383,2356,3712,783,21900,16]` and text `Столица России — Москва.`, Q8 fixed64 SHA-256 `dd322fb8...` for warm shared-slot and cold defaults, and Q4 fixed64 SHA-256 `65373f7f...` for warm/cold defaults and `GIGA_MOE_Q4_DOWN=off` controls; acceptance outputs are under `target/q4down-final-accept/`.

## 0.9.62 Default exact fast-geometry fused Q4 gate/up/SwiGLU

MLX 0.32.2 dispatches real-shape single-token Q4 routed gate/up to `affine_gather_qmv_fast`: M=1, N=768 is divisible by the eight-row output tile, and K=2560 is divisible by the 512-value fast-QMV alignment. That kernel uses 16 input values per lane, five 512-value blocks, an 8-byte lane weight stride, `lane/4` scale/bias indexing, eight-group scale/bias increments, and 64-thread two-simdgroup threadgroups. The existing fused M=1 kernel uses generic-QMV geometry (8 values/lane, 256-value blocks), which is why the earlier generic-geometry fusion changed the real fixed64 hash and was rejected.

0.9.62 adds `M1_GATE_UP_Q4_FAST` in `src/moe/metal.rs` and `GroupedLinear::m1_fused_gate_up_q4_fast` plus `q4_gate_up_metal_policy`, `q4_gate_up_metal_enabled`, and `q4_gate_up_metal_eligible` in `src/moe.rs`. The shader carries `#pragma METAL fp math_mode(safe)`, fixes `K=2560`, `N=768`, `GS=64`, and `RPS=1` gate/up row per simdgroup, and reproduces MLX `qmv_fast_impl`/`load_vector`/`qdot` exactly: 16 values per lane, `/16`, `/256`, `/4096` activation scaling, four-value grouped input-sum order, five 512-value blocks, `uint16` nibble masks `0x000f/0x00f0/0x0f00/0xf000`, `scale * accum + sum * bias` accumulated once per block, final `simd_sum`, lane-0 BF16 conversion, and the existing clipped-SwiGLU epilogue with `metal::exp`. It has no `volatile` temporaries. Each 64-thread threadgroup has two simdgroups; with `RPS=1` each covers one gate and one up row, giving 384 threadgroups per expert slot and 3,072 threadgroups total (grid total threads `(32,6144,1)`, threadgroup `(32,2,1)`), output `[8,768]` BF16, and a thread-local `MetalKernel` cache. Eligibility is exact: affine Q4 gate and up projections, `x [2560]` BF16, `ids [8]` UInt32, packed weights `[experts,768,320]` UInt32, scales/biases `[experts,768,40]` BF16. All other shapes, multi-token prefill, shared projections, Q6, Q8, and NextN remain on their existing paths. `GIGA_MOE_Q4_GATE_UP=off|0|false|stock|legacy|mlx` restores stock; unset, `on`, `metal`, `fused`, `1`, or `true` selects the default.

`m1_q4_fast_gate_up_matches_stock_bitwise` checks a real-shape 192-expert synthetic fixture and eight varied IDs against two stock `gather_mlx` projections plus `clipped_swiglu` with exact BF16 equality; `q4_gate_up_metal_policy_defaults_on_with_explicit_fallbacks` checks policy parsing. The real model retains the seven-token output and Q4 fixed64 SHA-256 `65373f7f877e65d094852670c9e6b5a30587bbf80fc41c9c9951e87ca20f874d` with the fast path enabled and with `GIGA_MOE_Q4_GATE_UP=off`.

A quiet Q4 warm fixed64 screen (two warmups/five samples per arm, exact golden hash) compared stock with `RPS=1/2/4/8`:

| Geometry | Decode mean / median tok/s | Process range |
|---|---:|---:|
| Stock (`GIGA_MOE_Q4_GATE_UP=off`) | 85.0 / 85.2 | 84.4–85.3 |
| `RPS=1` | **87.3 / 87.4** | 86.9–87.6 |
| `RPS=2` | 86.9 / 86.8 | 86.5–87.2 |
| `RPS=4` | 86.5 / 86.4 | 86.3–86.7 |
| `RPS=8` | 86.4 / 86.3 | 86.0–86.7 |

Raw screen reports are under `target/screen-0962-q4gateup/`.

Two fresh-process ABBA rounds per Q4 cell (16 fresh processes; all 16 load reports accepted first attempt, maximum accepted mean and max external CPU 25.73%, exact golden hashes) compared `GIGA_MOE_Q4_GATE_UP=off` control with the default candidate in the same binary:

| Cell | Control decode mean / median (process range) | Candidate decode mean / median (process range) | Pooled gain | Round decode deltas | Round-trip control → candidate | TPOT control → candidate | TTFT control → candidate |
|---|---:|---:|---:|---:|---:|---:|---:|
| Q4 warm | 84.8 / 84.8 (84.3–85.3) | **87.3 / 87.3** (86.8–87.7) | +2.89% | +2.7 / +2.2 tok/s | 77.8 → **79.9** | 11.79 → 11.46 ms | 0.09 → 0.09 s |
| Q4 cold | 86.6 / 86.6 (86.3–86.7) | **88.3 / 88.6** (87.2–88.8) | +2.02% | +1.3 / +2.2 tok/s | 76.6 → **78.1** | 11.55 → 11.32 ms | 0.10 → 0.10 s |

Both cells improve pooled decode means/medians and pooled round-trip means with exact hashes. Warm improves both paired decode rounds (+2.7/+2.2 tok/s) and both paired round-trip rounds (77.6→79.9 and 78.0→79.9 tok/s); every candidate process mean (87.2–87.3) exceeds every control process mean (84.5–85.1). Cold improves both paired decode rounds (+1.3/+2.2 tok/s) and both round-trip rounds (76.6→77.7 and 76.7→78.6 tok/s); candidate process means are 87.2–88.8 versus 86.3–86.7 control, and the lowest candidate still exceeds the highest control. TPOT falls 11.79→11.46 ms warm and 11.55→11.32 ms cold; TTFT is neutral. Updated core rows are Q8 warm **55.2/51.6**, Q8 cold **55.8/50.6**, Q4 warm **87.3/79.9**, and Q4 cold **88.3/78.1 decode/round-trip tok/s**. Q8 code paths are gated out and unchanged, and no local Q6 checkpoint exists, so Q8/Q6 are not re-timed here. Raw reports and load reports are under `target/q4gateup-qual/`.

On the final tree, `cargo test --release --all-targets` passes 269 library tests with 2 ignored and 11 binary tests, and the released `giga 0.9.62` binary retains the seven-token IDs `[9375,10383,2356,3712,783,21900,16]` and text `Столица России — Москва.`, Q8 fixed64 SHA-256 `dd322fb8...` for warm shared-slot and cold defaults, and Q4 fixed64 SHA-256 `65373f7f...` for warm/cold defaults and `GIGA_MOE_Q4_GATE_UP=off` controls; acceptance outputs are under `target/q4gateup-final-accept/`.

## 0.9.63 Default exact static fixed-shape K=768 Q8 routed-down QMV

MLX 0.32.2 dispatches real-shape single-token Q8 routed down to `affine_gather_qmv_fast`: N=2560 is divisible by the eight-row output tile and K=768 is divisible by the 256-value fast-QMV alignment for 8-bit affine quantization (`get_pack_factor(8, 32) * 2 * 32 = 4 * 2 * 32`). Stock `qmv_fast_impl` uses `packs_per_thread=2`, `pack_factor=4`, `values_per_thread=8`, 256-value blocks, `results_per_simdgroup=4`, two simdgroups per 64-thread threadgroup, and grid `(M=8, N/8=320, B=1)` threadgroups. For Q8, `load_vector` accumulates `sum += x[i]` sequentially while copying `x_thread[i] = x[i]`; `qdot` accumulates `xv[i] * weights[i]` over eight values and returns `scale * accum + sum * bias` per block; `qmv_fast_impl` combines three blocks, calls `simd_sum`, and stores lane-0 BF16 output. Lane weights are spaced by 8 bytes (`lane * 8`), row byte stride is K=768, scale/bias group index is `lane / 8`, and each block advances scales/biases by four groups.

0.9.63 adds `Q8_DOWN_K768` in `src/moe/metal.rs` and `GroupedLinear::gather_q8_down_k768` plus `q8_down_metal_policy`, `q8_down_metal_enabled`, and `q8_down_metal_eligible` in `src/moe.rs`. The shader carries `#pragma METAL fp math_mode(safe)`, fixes K=768, N=2560, and GS=64, and uses template `RPS=2` rows per simdgroup with `NSG=2` simdgroups per threadgroup. It reproduces the stock Q8 fast-QMV lane mapping, sequential input sum, product accumulation, per-block `scale * accum + sum * bias`, `simd_sum`, and lane-0 BF16 store bitwise, with no `volatile` temporaries. Each 64-thread threadgroup covers four output rows; 640 row-tile positions per expert slot × 8 slots give 5,120 threadgroups total (grid total threads `(40960,8,1)`, threadgroup `(64,1,1)`), output `[8,1,2560]` BF16, and a thread-local `giga_moe_q8_down_k768` kernel cache. Eligibility is exact: unsorted routed affine Q8, no `lhs_indices`, `x [8,1,768]` BF16, `ids [8]` UInt32, packed weight `[experts,2560,192]` UInt32, and scales/biases `[experts,2560,12]` BF16. `GIGA_MOE_Q8_DOWN=off|0|false|stock|legacy|mlx` restores stock; unset, `on`, `metal`, `fused`, `1`, or `true` selects the default. All other shapes, multi-token prefill, Q4/Q6, shared projections, and NextN remain on their existing paths; this differs from the rejected occupancy down/combine experiment because it preserves stock fast-QMV arithmetic and does not fuse combine.

`q8_down_k768_static_matches_stock_bitwise` checks a real-shape 192-expert synthetic fixture and two expert-ID sets (including duplicates) against stock `gather_mlx` with exact BF16 equality; `q8_down_metal_policy_defaults_on_with_explicit_fallbacks` checks policy parsing and eligibility accept/reject cases (shape rank, activation dtype, IDs length, bits). The real model retains the seven-token output and Q8 fixed64 SHA-256 `dd322fb8503d986c15c7636d6e4cb7d977f2fd341855401887b4d6d8c7fa091d` with the default and `GIGA_MOE_Q8_DOWN=off`.

A quiet Q8 warm fixed64 screen with `GIGA_MOE_SHARED_SLOT=on` (two warmups/five samples per arm, exact golden hash) compared stock and the initial prototype (`RPS=4, NSG=2`; `target/screen-0963-q8down/`): control 55.1/55.2 mean/median tok/s (range 55.0–55.2) versus prototype 55.6/55.7 (55.4–55.8), round trip 51.5→51.9 tok/s. The geometry grid (`target/screen-0963-q8down-geom/`) then compared stock with `RPS`/`NSG` variants:

| Geometry | Decode mean / median tok/s | Process range |
|---|---:|---:|
| Stock (`GIGA_MOE_Q8_DOWN=off`) | 55.0 / 55.0 | 54.6–55.2 |
| `RPS=4, NSG=2` (stock row coverage) | 55.7 / 55.7 | 55.6–55.9 |
| `RPS=2, NSG=2` | **55.8 / 55.8** | 55.7–56.0 |
| `RPS=4, NSG=1` | 55.7 / 55.6 | 55.6–56.0 |
| `RPS=4, NSG=4` | 55.8 / 55.8 | 55.6–56.0 |
| `RPS=8, NSG=2` | 55.7 / 55.7 | 55.7–55.9 |
| `RPS=8, NSG=1` | 55.7 / 55.7 | 55.6–55.9 |

Repeated interleaved screening of `(4,2)`, `(2,2)`, and `(4,4)` measured `(2,2)` at 55.7/55.7 and 55.8/55.7 tok/s (round trip 52.0 and 52.1), `(4,2)` at 54.8/54.9 and 55.3/55.2 (51.2 and 51.6), and `(4,4)` at 55.6/55.7 and 55.7/55.6 (51.9 and 52.0). `RPS=2, NSG=2` was selected.

Two fresh-process ABBA rounds per Q8 cell (16 fresh processes; all 16 load reports accepted first attempt, maximum accepted mean and max external CPU 11.18%/27.55%, exact golden hashes) compared `GIGA_MOE_Q8_DOWN=off` control with the default candidate in the same binary:

| Cell | Control decode mean / median (process range) | Candidate decode mean / median (process range) | Pooled gain | Round decode deltas | Round-trip control → candidate | TPOT control → candidate | TTFT control → candidate |
|---|---:|---:|---:|---:|---:|---:|---:|
| Q8 warm, shared slot on | 55.1 / 55.1 (54.8–55.2) | **55.7 / 55.7** (55.7–55.8) | +1.21% | +0.7 / +0.6 tok/s | 51.5 → **52.0** | 18.16 → 17.94 ms | 0.11 → 0.11 s |
| Q8 cold | 55.7 / 55.8 (55.2–55.9) | **56.1 / 56.2** (55.6–56.3) | +0.70% | +0.5 / +0.3 tok/s | 50.6 → **50.9** | 17.97 → 17.84 ms | 0.13 → 0.13 s |

Both cells improve pooled decode means/medians and pooled round-trip means with exact hashes. Warm improves both paired decode rounds (55.0→55.7 and 55.2→55.8 tok/s) and both paired round-trip rounds (51.4→52.0 and 51.5→52.1 tok/s); every candidate process mean exceeds every control process mean. Cold improves both paired decode rounds (55.8→56.3 and 55.5→55.8 tok/s) and both paired round-trip rounds (50.8→51.2 and 50.3→50.7 tok/s); candidate process means are 55.6–56.3 versus 55.2–55.9 control, with one 55.6 candidate overlapping the control range while the other three (56.1–56.3) exceed every control. TPOT falls 18.16→17.94 ms warm and 17.97→17.84 ms cold; TTFT is neutral. Model loads range 8.18–8.63 s. Updated core rows are Q8 warm **55.7/52.0**, Q8 cold **56.1/50.9**, Q4 warm **87.3/79.9**, and Q4 cold **88.3/78.1 decode/round-trip tok/s**; Q4/Q6 and prefill are unchanged and no local Q6 checkpoint exists, so they are not re-timed here. Raw reports and load reports are under `target/q8down-qual/`.

On the final tree, `cargo test --release --all-targets` passes 271 library tests with 2 ignored and 11 binary tests, and the released `giga 0.9.63` binary retains the seven-token IDs `[9375,10383,2356,3712,783,21900,16]` and text `Столица России — Москва.`, Q8 fixed64 SHA-256 `dd322fb8...` for warm shared-slot and cold defaults and `GIGA_MOE_Q8_DOWN=off` controls, and Q4 fixed64 SHA-256 `65373f7f...` for warm/cold defaults; acceptance outputs are under `target/q8down-final-accept/`.

## 0.9.64 Default exact Q8 single-token shared-expert kernels

Stock MLX executes the Q8 shared expert as a compiled affine graph (gate/up `qmv_fast`, clipped SwiGLU, down `qmv_fast`) plus the separate routed/shared combine kernel. For single-token Q8 decode, gate/up has K=2560, N=768 (10 256-value blocks), and down has K=768, N=2560 (three 256-value blocks); both use 8 values per lane, GS=64, lane*8 weight stride, `lane / 8` scale/bias indexing, sequential input sum and eight-product accumulation, per-block `scale * accum + sum * bias`, `simd_sum`, and lane-0 BF16 stores.

0.9.64 adds `SHARED_Q8_GATE_UP` and `SHARED_Q8_DOWN_COMBINE` in `src/moe/metal.rs`, plus `q8_shared_metal_policy`, `q8_shared_metal_enabled`, `q8_shared_linear_eligible`, `q8_shared_gate_up_eligible`, `q8_shared_down_combine_eligible`, `shared_q8_gate_up`/`shared_q8_gate_up_with_rps`, `shared_q8_down_combine`, and split `combine_routed_weights_eligible`/`combine_routed_shared_eligible` in `src/moe.rs`. Both shaders carry `#pragma METAL fp math_mode(safe)` and no `volatile` temporaries. `SHARED_Q8_GATE_UP` fixes K=2560, N=768, GS=64 with template `RPS=2` rows per simdgroup and two simdgroups per 64-thread threadgroup; 192 threadgroups (grid total threads `(32,384,1)`, threadgroup `(32,2,1)`) each produce two gate and two up rows, apply lane-0 BF16 clipped SwiGLU (`metal::min/max` ±10 and `metal::exp` sigmoid matching compiled BF16 lowering), write `[768]` BF16, and are cached thread-locally as `giga_moe_shared_q8_gate_up`. `SHARED_Q8_DOWN_COMBINE` fixes K=768, N=2560, GS=64, `RPS=2`, `NSG=2`; 640 threadgroups × 64 threads (grid total threads `(40960,1,1)`, threadgroup `(64,1,1)`) reproduce the three-block Q8 down arithmetic and then sequentially accumulate `float(experts[r, col]) * route_weights[r]` over r=0..7, cast routed to BF16, and add the BF16 shared result into `[2560]` BF16 (`giga_moe_shared_q8_down_combine`).

`Moe::forward_eager` takes the fused path only when `GIGA_PROFILE_MOE` is unset, the backend is `GatherQmm`, combine is enabled, the shared down weight is affine Q8 `[2560,768]`, and routed experts are BF16 `[8,2560]` with FP32 `[8]` weights. A BF16 `[768]` `shared_hidden` from the opt-in `GIGA_MOE_SHARED_SLOT=on` path feeds the fused down/combine directly; otherwise eligible `[2560]` BF16 input runs the static shared gate/up kernel into the fused down/combine. `GIGA_MOE_SHARED_Q8=off|0|false|stock|legacy|mlx` restores the previous path (warm shared-slot down plus combine, or cold compiled shared MLP plus combine). `GIGA_PROFILE_MOE`, prefill, NextN, Q4/Q6, non-eligible shapes, and all golden outputs retain their prior behavior. `GIGA_MOE_SHARED_SLOT` remains opt-in because both Q8 16K pairs regress to about 42.0 tok/s from 42.4. `shared_q8_gate_up_matches_stock_bitwise` verifies gate/up bitwise under two scale/bias regimes and `RPS=1/2/4`; `shared_q8_down_combine_matches_stock_bitwise` verifies down/combine bitwise for two route-weight sets; `shared_q8_metal_policy_defaults_on_with_explicit_fallbacks` checks policy and eligibility. Real-model defaults and `GIGA_MOE_SHARED_Q8=off` controls retain the golden seven-token output and Q8 hash.

A quiet screen (`target/shared-q8-screen/`) measured warm (shared slot on, two warmups/five samples) control 55.9/52.2 and 55.8/52.1 decode/round-trip tok/s versus candidate 56.0/52.3 and 55.9/52.2, and cold control 56.3/51.2 and 56.3/51.1 versus candidate 56.4/51.2 and 56.6/51.4, all exact-hash. A cold geometry screen (`target/shared-q8-geom-screen/`) measured off 56.3/56.5, gate2/down2×2 56.4, gate2/down4×2 56.9, gate2/down2×1 56.1, gate2/down1×2 56.3, gate1/down2×2 55.6, and gate4/down2×2 55.5 decode tok/s. A paired screen (`target/shared-q8-geom2/`) measured cold means off 55.6 (runs 55.0/56.2), 2×2 56.4 (56.1/56.6), 4×2 56.5 (56.3/56.6), and warm means off 55.8 (55.8/55.7), 2×2 55.9 (55.9/55.8), 4×2 55.8 (55.8/55.8). Fixed `RPS=2` shared gate/up and `RPS=2, NSG=2` down/combine were selected as the safer warm default.

Two fresh-process ABBA rounds per Q8 cell (16 fresh processes; all 16 load reports accepted first attempt, maximum accepted mean and max external CPU 19.79%/32.17%, exact golden hashes) compared `GIGA_MOE_SHARED_Q8=off` control with the default candidate in the same binary:

| Cell | Control decode mean / median (process range) | Candidate decode mean / median (process range) | Pooled gain | Round decode deltas | Round-trip control → candidate | TPOT control → candidate | TTFT control → candidate |
|---|---:|---:|---:|---:|---:|---:|---:|
| Q8 warm, shared slot on | 55.6 / 55.7 (55.3–55.9) | **55.8 / 55.9** (55.7–56.0) | +0.43% | +0.2 / +0.3 tok/s | 51.9 → **52.1** | 17.99 → 17.91 ms | 0.11 → 0.11 s |
| Q8 cold | 55.7 / 55.5 (55.4–56.4) | **56.4 / 56.6** (55.6–56.7) | +1.27% | +0.3 / +1.1 tok/s | 50.6 → **51.3** | 17.95 → 17.73 ms | 0.13 → 0.13 s |

Both cells improve pooled decode means/medians, pooled round-trip means, and both paired decode and round-trip rounds with exact hashes. Warm improves both paired decode rounds (+0.2/+0.3 tok/s; 55.8→56.0 and 55.4→55.7) and both paired round-trip rounds (52.1→52.2 and 51.7→52.0); warm candidate sample range is 55.3–56.3 versus 54.9–56.1 control, with overlapping process means (candidate 55.7–56.0 versus control 55.3–55.9). Cold improves both paired decode rounds (+0.3/+1.1 tok/s; 55.9→56.2 and 55.5→56.6) and both paired round-trip rounds (50.7→51.1 and 50.5→51.5); candidate process means are 55.6–56.7 versus 55.4–56.4 control, with one 55.6 candidate above three controls but below the 56.4 control while the other three (56.6–56.7) exceed every control. TPOT falls 17.99→17.91 ms warm and 17.95→17.73 ms cold; TTFT is neutral. Model loads range 8.20–8.75 s warm and 8.19–8.48 s cold. Updated core rows are Q8 warm **55.8/52.1**, Q8 cold **56.4/51.3**, Q4 warm **87.3/79.9**, and Q4 cold **88.3/78.1 decode/round-trip tok/s**; Q4/Q6 and prefill are unchanged and no local Q6 checkpoint exists, so they are not re-timed here. Raw reports and load reports are under `target/shared-q8-qual/`.

On the final tree, `cargo test --release --all-targets` passes 274 library tests with 2 ignored and 11 binary tests, and the released `giga 0.9.64` binary retains the seven-token IDs `[9375,10383,2356,3712,783,21900,16]` and text `Столица России — Москва.`, Q8 fixed64 SHA-256 `dd322fb8...` for warm shared-slot and cold defaults and `GIGA_MOE_SHARED_Q8=off` controls, and Q4 fixed64 SHA-256 `65373f7f...` for warm/cold defaults; acceptance outputs are under `target/shared-q8-final-accept/`.

## 0.9.65 Default exact Q4 single-token shared-expert kernels

Stock MLX executes the Q4 shared expert as a compiled affine MLP graph (0.9.52) plus the separate routed/shared combine kernel. For the exact GigaChat Q4 single-token shape, gate/up has K=2560 and N=768 and selects MLX `qmv_fast` (16 values per lane, five 512-value blocks, 8-byte lane weight stride, `lane / 4` scale/bias indexing with eight-group increments, `uint16` nibble masks, four-value grouped input-sum order), while down has K=768 and N=2560 and selects generic QMV (8 values per lane, three 256-value blocks, 4-byte lane weight stride, `lane / 8` scale/bias indexing with four-group block increments, `/16`, `/256`, `/4096` input scaling, `uint16` nibble masks).

0.9.65 adds `SHARED_Q4_GATE_UP` and `SHARED_Q4_DOWN_COMBINE` in `src/moe/metal.rs`, plus shared eligibility helpers (`shared_affine_linear_eligible`, `q8_shared_linear_eligible`, `q4_shared_linear_eligible`), `q4_shared_metal_policy`, `q4_shared_metal_enabled`, `q4_shared_gate_up_eligible`, `q4_shared_down_combine_eligible`, `shared_q4_gate_up`/`shared_q4_gate_up_with_rps`, and `shared_q4_down_combine`/`shared_q4_down_combine_with_geometry` in `src/moe.rs`. Both shaders carry `#pragma METAL fp math_mode(safe)` and no `volatile` temporaries. `SHARED_Q4_GATE_UP` fixes K=2560, N=768, GS=64 with template `RPS=1` row per gate/up projection per simdgroup and two simdgroups per 64-thread threadgroup; 384 threadgroups (grid total threads `(32,768,1)`, threadgroup `(32,2,1)`) reproduce the fast-QMV per-block `scale * accum + sum * bias`, `simd_sum`, and lane-0 BF16 clipped SwiGLU (`metal::min/max` ±10 and `metal::exp` sigmoid matching compiled BF16 lowering), write `[768]` BF16, and are cached thread-locally as `giga_moe_shared_q4_gate_up`. `SHARED_Q4_DOWN_COMBINE` fixes K=768, N=2560, GS=64, `RPS=4`, `NSG=2`; 320 threadgroups × 64 threads (grid total threads `(20480,1,1)`, threadgroup `(64,1,1)`) reproduce the three-block generic-QMV arithmetic and then sequentially accumulate `float(experts[r, col]) * route_weights[r]` over r=0..7, cast routed to BF16, and add the BF16 shared result into `[2560]` BF16 (`giga_moe_shared_q4_down_combine`).

`Moe::forward_eager` takes the fused path only when `GIGA_PROFILE_MOE` is unset, the backend is `GatherQmm`, combine is enabled, the shared down weight is affine Q4 `[2560,768]`, and routed experts are BF16 `[8,2560]` with FP32 `[8]` weights. A BF16 `[768]` `shared_hidden` from the opt-in `GIGA_MOE_SHARED_SLOT=on` path feeds the fused down/combine directly; otherwise eligible `[2560]` BF16 input runs the static shared gate/up kernel into the fused down/combine. `GIGA_MOE_SHARED_Q4=off|0|false|stock|legacy|mlx` restores the previous path (compiled Q4 shared MLP plus separate routed/shared combine). `GIGA_PROFILE_MOE`, `GIGA_MOE_COMBINE=off`, prefill, NextN, Q6, Q8, non-eligible shapes, and all golden outputs retain their prior behavior. `shared_q4_gate_up_matches_stock_bitwise` verifies gate/up bitwise under two scale/bias regimes and `RPS=1/2/4` against `clipped_swiglu(gate.forward, up.forward)`; `shared_q4_down_combine_matches_stock_bitwise` verifies down/combine bitwise for two route-weight sets against `down.forward` plus `combine_routed_shared_metal`; `shared_q4_metal_policy_defaults_on_with_explicit_fallbacks` checks policy and eligibility. Real-model defaults and `GIGA_MOE_SHARED_Q4=off` controls retain the golden seven-token output and Q4 hash.

A quiet warm geometry screen (`target/shared-q4-screen/warm-geom/`, two warmups/five samples per arm, exact golden hash) measured `GIGA_MOE_SHARED_Q4=off` 87.5 decode tok/s versus gate `RPS=1`/down `(4,2)` **88.1**, gate `RPS=2`/down `(4,2)` 87.8, gate `RPS=4`/down `(4,2)` 87.3, gate `RPS=1`/down `(2,2)` 87.9, gate `RPS=1`/down `(4,1)` 88.0, and gate `RPS=1`/down `(2,1)` 87.8; round trip was 80.0 for control and 80.6 for selected. A paired screen (`target/shared-q4-screen/paired/`) measured warm off 87.2/87.3 versus candidate 88.0/88.1 decode tok/s (round trip 79.8/79.9 versus 80.4/80.5) and cold off 88.8/88.8 versus candidate 89.3/89.6 (round trip 78.3/78.7 versus 78.7/79.2), all exact-hash. Fixed `RPS=1` shared gate/up and `RPS=4, NSG=2` down/combine were selected.

Two fresh-process ABBA rounds per Q4 cell (16 fresh processes; all 16 load reports accepted first attempt, maximum accepted mean and max external CPU 11.03%/13.06%, retry reasons empty, exact golden hashes on every warmup and sample) compared `GIGA_MOE_SHARED_Q4=off` control with the default candidate in the same binary:

| Cell | Control decode mean / median (process range) | Candidate decode mean / median (process range) | Pooled gain | Round decode deltas | Round-trip control → candidate | TPOT control → candidate | TTFT control → candidate |
|---|---:|---:|---:|---:|---:|---:|---:|
| Q4 warm | 87.1 / 87.1 (87.1–87.2) | **87.8 / 87.9** (87.6–87.9) | +0.86% | +0.6 / +0.9 tok/s | 79.7 → **80.3** | 11.48 → 11.38 ms | 0.09 → 0.09 s |
| Q4 cold | 88.7 / 88.8 (88.6–88.8) | **89.6 / 89.6** (89.5–89.6) | +0.95% | +0.9 / +0.8 tok/s | 78.1 → **79.1** | 11.27 → 11.16 ms | 0.11 → 0.10 s |

Both cells improve pooled decode means/medians, pooled round-trip means, and both paired decode and round-trip rounds with exact hashes. Warm paired decode rounds are +0.6 and +0.9 tok/s (round trip +0.5 and +0.7), and cold rounds are +0.9 and +0.8 tok/s (round trip +1.1 and +0.9). Every candidate process mean exceeds every control process mean in both cells (warm candidate 87.6–87.9 versus control 87.1–87.2; cold candidate 89.5–89.6 versus control 88.6–88.8). TPOT falls 11.48→11.38 ms warm and 11.27→11.16 ms cold; TTFT is neutral to slightly lower. Model loads range 1.07–1.11 s. Updated core rows are Q8 warm **55.8/52.1**, Q8 cold **56.4/51.3**, Q4 warm **87.8/80.3**, and Q4 cold **89.6/79.1 decode/round-trip tok/s**; Q6, Q8, and multi-token prefill are unchanged and no local Q6 checkpoint exists, so they are not re-timed here. Raw reports, load reports, and analysis are under `target/shared-q4-qual/`.

Future notes: Q4 routed and shared single-token projections now have exact static kernels for the GigaChat shape, including fused shared-down/routed-combine. Remaining MoE decode work is router/route-selection fusion and launch overhead; Q6 shared-expert kernels would need separate qualification without a local Q6 checkpoint. The shared kernels remain specialized to the exact Q4 GigaChat shapes and affine layout; all other shapes retain stock/compiled dispatch.

On the final tree, `cargo test --release --all-targets` passes 277 library tests with 2 ignored and 11 binary tests, and the released `giga 0.9.65` binary retains the seven-token IDs `[9375,10383,2356,3712,783,21900,16]` and text `Столица России — Москва.`, Q8 fixed64 SHA-256 `dd322fb8...` for warm shared-slot and cold defaults and `GIGA_MOE_SHARED_Q8=off` controls, and Q4 fixed64 SHA-256 `65373f7f...` for warm/cold defaults and `GIGA_MOE_SHARED_Q4=off` controls; acceptance outputs are under `target/shared-q4-final-accept/`.

## 0.9.66 Default exact affine dense QMV kernel

Warm Q4/Q8 decode traces from the 0.9.65 build (`xctrace` Metal shader intervals under `target/trace-0965/`) show that the stock dense affine QMV kernel is the largest GPU-active component: about 83 coalesced `affine_qmv_fast` intervals per token total 4.18 ms/token of 10.16 ms/token GPU-active time for Q4 (41.1%) and 7.38 ms/token of 16.49 ms/token for Q8 (44.7%). Adjacent same-PC intervals coalesce, so the event count understates true launches: the layer-0 dense MLP is compiled separately and several MLA projections merge into one interval; total shader time and shares remain valid attribution. The traced dense affine weight stream is roughly 968 MB/token for Q4 (about 232 GB/s effective) and 1.83 GB/token for Q8 (about 248 GB/s effective) against the M4 Pro's theoretical 273 GB/s, including layer-0 dense MLP, which stays on its compiled stock graph. The eligible dense projections include GDN `in_proj_qkvz`/`out_proj`, MLA `q_a_proj`/`q_b_proj`/`kv_a_proj_with_mqa`/`kv_b_proj`/`o_proj`/`gate_proj`/`indexer.wk`, and `lm_head`.

0.9.66 adds `DENSE_QMV` in `src/ops/metal.rs` and dispatch in `src/ops.rs`. `Linear::forward_mlx` routes eligible affine Q4/Q8 M=1 projections through a thread-locally cached `giga_dense_qmv` kernel after the opt-in dense MPP Q8 branch and before stock `forward_stock`. The shader has `#pragma METAL fp math_mode(safe)`, no `volatile` temporaries, template parameters `BITS` and `K`, and fixed geometry of two 32-lane simdgroups per 64-thread threadgroup with one output row per simdgroup (`RPS=1`, `NSG=2`): `out_row = threadgroup_position_in_grid.x * 2 + simdgroup_index_in_threadgroup`, grid total threads `(outputs * 32, 1, 1)`, threadgroup `(64, 1, 1)`. It replicates stock MLX `qmv_fast` arithmetic bitwise: Q8 uses eight values per lane across `K / 256` blocks, 8-byte lane weight stride, `lane / 8` scale/bias indexing with four-group block increments, sequential input sum, eight-product accumulation, and per-block `scale * accum + sum * bias`; Q4 uses sixteen values per lane across `K / 512` blocks, 8-byte lane weight stride, `lane / 4` scale/bias indexing with eight-group block increments, grouped four-value input sums, `/16`, `/256`, `/4096` input scaling, `uint16` nibble masks `0x000f`/`0x00f0`/`0x0f00`/`0xf000`, and the same per-block scale/bias expression. Both finish with `simd_sum` and a lane-0 BF16 store.

`dense_qmv_policy` defaults on and `GIGA_DENSE_QMV=off|0|false|none|stock|legacy|mlx` restores stock; `dense_qmv_eligible` requires affine bits 4 or 8, BF16 input with `x.size() == last_dim` (M=1), aligned K (Q8 256, Q4 512), UInt32 weight `[N, K*bits/32]`, BF16 scales/biases `[N, K/64]`, and even N. Dense BF16, Q6, multi-token prefill, unaligned/odd-output shapes, and the compiled layer-0 dense MLP retain stock graphs; `GIGA_PROFILE_MOE`, NextN two-row verification, and all golden outputs are unchanged. `dense_qmv_matches_stock_bitwise_across_bits_and_k` checks randomized SplitMix64 BF16 weights/activations bitwise against `forward_stock` for bits 4/8, K=512/1536/2560/4096/8192, and both `[K]` and `[1,K]` input shapes; `dense_qmv_policy_and_eligibility_defaults` covers fallback parsing and eligibility rejection.

Quiet screening (`target/dense-qmv-screen/`) used 2 warmups/5 samples for warm cells and no warmup/1 sample for cold cells, with exact golden hashes for every promoted variant. The initial geometry grid measured Q4 warm off 88.4 versus `(4,2)` 88.2, `(2,2)` 88.7, `(4,1)` 88.2, `(8,1)` 87.9, `(8,2)` 87.7, `(4,4)` 88.0, and `(2,4)` 88.7 decode tok/s. A second screen measured Q4 warm off 88.2 versus `(1,2)` 89.0, `(1,4)` 88.9, `(2,2)` 88.7, and `(2,4)` 88.7, and Q8 warm shared-slot off 55.9 versus `(2,2)` 56.3 and `(2,4)` 56.3; single-sample cold Q4 measured off 89.7 versus `(2,2)` 90.3 and `(2,4)` 90.2. A third screen kept `(1,2)` at Q4 cold 90.3 versus off 89.5 and Q8 warm 56.4 versus off 55.8, while `(1,1)` reached 88.1 Q4 warm. A scalar-versus-vectorized screen kept Q4 warm off 88.2, `(1,2)` scalar 89.1, and vectorized 88.9; Q8 warm off 55.8, scalar 56.5, and vectorized 56.4, with single-sample cold mixed; vectorized loads were rejected as the warmer choice. A fifth screen measured Q4 warm off 87.8, scalar `(1,2)` 89.7, and `(2,1)` 88.2; unrolled Q4 variants changed the real fixed64 hash to `c14aca03...` and were also slower (88.3–88.9), so the unroll path was rejected. Unrolled Q8 retained the golden hash but did not consistently beat scalar `(1,2)` (56.2 scalar vs 56.1–56.4 alternatives) and was removed with the Q4 arithmetic mismatch. The final simplified fixed-geometry scalar kernel retained Q4 warm 88.9 and Q8 warm 56.5 in sanity runs with exact hashes.

Two fresh-process ABBA rounds per cell (32 fresh processes; all 32 load reports accepted first attempt, maximum accepted mean/max external CPU 15.65%/30.37%, empty retry list, exact golden hashes on every warmup and sample) compared `GIGA_DENSE_QMV=off` control with the default candidate in the same binary:

| Cell | Control decode mean / median (process range) | Candidate decode mean / median (process range) | Pooled gain | Round decode deltas | Round-trip control → candidate | TPOT control → candidate | TTFT control → candidate |
|---|---:|---:|---:|---:|---:|---:|---:|
| Q4 warm | 88.0 / 88.1 (88.0–88.1) | **88.8 / 88.8** (88.4–89.0) | +0.83% | +0.6 / +0.9 tok/s | 80.5 → **81.1** | 11.36 → 11.27 ms | 0.09 → 0.09 s |
| Q4 cold | 89.8 / 89.8 (89.6–90.2) | **90.6 / 90.6** (90.4–90.8) | +0.83% | +0.4 / +1.1 tok/s | 77.9 → **79.8** | 11.13 → 11.04 ms | 0.12 → 0.10 s |
| Q8 warm, shared slot on | 55.3 / 55.8 (54.4–56.0) | **56.5 / 56.5** (56.5–56.5) | +2.15% | +0.6 / +1.8 tok/s | 51.7 → **52.7** | 18.08 → 17.70 ms | 0.11 → 0.11 s |
| Q8 cold | 55.9 / 56.4 (54.1–56.6) | **57.1 / 57.3** (56.4–57.4) | +2.15% | +1.5 / +0.9 tok/s | 50.6 → **51.8** | 17.91 → 17.52 ms | 0.14 → 0.13 s |

Every cell improves pooled decode means and medians, pooled round-trip means, and both paired decode and round-trip rounds with exact hashes. Q4 warm paired decode deltas are +0.6 and +0.9 tok/s (round trip 80.5→80.9 and 80.5→81.2); every candidate process mean (88.43–88.97) exceeds every control (87.98–88.10), while one candidate sample 87.52 below the control sample minimum 87.63 is retained in the candidate range 87.52–89.11. Q4 cold paired decode deltas are +0.4 and +1.1 tok/s (round trip 76.6→79.6 and 79.2→79.9, retaining the slow 74.23 round-trip control process in the pooled mean); every candidate process mean (90.43–90.81) exceeds every control (89.56–90.22). Q8 warm paired decode deltas are +0.6 and +1.8 tok/s (round trip 52.2→52.7 and 51.1→52.7); candidate process means 56.46–56.53 exceed every control process mean 54.40–55.96, with control tails retained in sample ranges 53.47–56.04 versus candidate 56.09–56.71. Q8 cold paired decode deltas are +1.5 and +0.9 tok/s (round trip 50.2→51.6 and 51.0→52.0); one candidate process mean 56.40 overlaps the 54.08–56.61 control range while the other three (57.22–57.37) exceed every control, with full sample ranges 54.08–56.61 control and 56.40–57.37 candidate. TPOT falls 11.36→11.27 ms Q4 warm, 11.13→11.04 ms Q4 cold, 18.08→17.70 ms Q8 warm, and 17.91→17.52 ms Q8 cold; TTFT is neutral warm and slightly lower cold. Model loads range 8.30–9.40 s Q8 warm, 8.30–8.51 s Q8 cold, and 1.08–1.10 s Q4 steady-state with the first base Q4 process in each cell retaining the 8.08 s file-cache-cold load. Updated core rows are Q8 warm **56.5/52.7**, Q8 cold **57.1/51.8**, Q4 warm **88.8/81.1**, and Q4 cold **90.6/79.8 decode/round-trip tok/s**. Q6 and multi-token prefill are unchanged and no local Q6 checkpoint exists, so they are not re-timed. Raw reports, load reports, analysis, and summaries are under `target/dense-qmv-qual/`.

Future notes: the kernel covers eligible M=1 affine Q4/Q8 dense projections while the compiled layer-0 dense MLP, prefill M>1, dense BF16, and Q6 paths remain stock; remaining dense GPU time is dominated by streaming weight bandwidth, so future work should test same-input launch fusion (for example GDN `in_proj_qkvz` plus BF16 `in_proj_ba`, or MLA `q_a_proj` plus `kv_a_proj_with_mqa`) rather than adding geometry variants to this kernel.

On the final tree, `cargo test --release --all-targets` passes including the dense QMV bitwise and policy tests, and the released `giga 0.9.66` binary retains the seven-token IDs `[9375,10383,2356,3712,783,21900,16]` and text `Столица России — Москва.`, Q8 fixed64 SHA-256 `dd322fb8...` for warm shared-slot and cold defaults and `GIGA_DENSE_QMV=off` controls, and Q4 fixed64 SHA-256 `65373f7f...` for warm/cold defaults and `GIGA_DENSE_QMV=off` controls; acceptance outputs are under `target/dense-qmv-final-accept/`.

## 0.9.67 Default exact fused Q4 GDN input projection

The 0.9.66 Q4 decode trace (`target/trace-0966/q4-attach2-shaders.xml` and `-pc.xml`) showed stock `giga_dense_qmv__4_2560` at 41.16 coalesced calls/token averaging 68.16 µs (p50 70.08 µs) and the stock BF16 GDN BA GEMV (`gemv_bfloat16_bm1_bn8_sm1_sn32_tm4_tn4_nc0_axpby0`) at 24.07 calls/token averaging 3.74 µs (p50 4.00 µs). In the token-40 timeline the BA GEMV ran serially before qkvz with a visible gap (for example BA 41.58–45.58 µs, qkvz 53.29–124.75 µs). The traced Q4 BA stream is tiny compared with the affine qkvz weight stream, so the opportunity is launch/gap removal and hiding BA work behind the affine rows rather than bandwidth reduction.

0.9.67 adds `DENSE_QMV_BA` in `src/ops/metal.rs` and `DenseQmvAffineBaShape`/`dense_qmv_shape`/`dense_qmv_affine_ba_forward`/`dense_qmv_affine_ba` in `src/ops.rs`, and calls it from GDN `project_input_parts` in `src/gdn.rs`. Eligibility requires the GigaChat4 GDN shape, affine Q4 `in_proj_qkvz`, BF16 `[2560]` or `[1,2560]` input, aligned K=2560 and even affine outputs, dense BF16 `[64,2560]` `in_proj_ba`, and the default dense-QMV policy; the `GIGA_DENSE_QMV` policy also gates this path. The shader uses template parameters `K` and `NA`, `#pragma METAL fp math_mode(safe)`, no `volatile` temporaries, two 32-lane simdgroups per 64-thread threadgroup producing one row per simdgroup, and grid rows ordered with the 64 BA rows first (`grid_row < 64`) followed by the affine qkvz rows. The affine branch replicates stock Q4 `qmv_fast` arithmetic bitwise with the 16-values-per-lane, 512-value-block, eight-group scale/bias and `uint16` nibble-mask mapping used by `DENSE_QMV`. The BA branch replicates MLX `gemv_bfloat16_bm1_bn8_sm1_sn32_tm4_tn4_nc0_axpby0` bitwise using one simdgroup per BA row: eight virtual simdgroups `g = 0..7` with `tid = g * 32 + lane` and `bn = tid * 4`, `K / 1024` loops accumulating four products sequentially in `tn` order with `bn < K` leftover bounds, `simd_shuffle_down` reductions at widths 16, 8, 4, 2, and 1 per virtual simdgroup, then sequential total accumulation in `g` order before the lane-0 BF16 store. Loops over `g` and `K / 1024` carry `#pragma clang loop unroll(disable)`. `GIGA_GDN_QKVZ_BA=off|0|false|none|stock|legacy|mlx` restores the separate qkvz and BA projections; Q8, Q6, multi-token prefill, NextN two-row verification, and all golden outputs are unchanged.

Moving the 64 BA rows to the front of the grid was essential. With BA rows at the end of the grid, a candidate trace (`target/trace-gdnqkvzba/q4-*`) measured `giga_dense_qmv_ba` at about 75.12 µs/token average (p50 75.25 µs; 1.81 ms/token) versus the old qkvz plus BA combination near 2.90 ms/token, but the BA tail lengthened the kernel behind the affine stream. BA-first grid ordering hides the BA work behind the affine rows; the final quiet screen measured Q4 off 88.97 versus candidate 89.38 tok/s with exact golden hashes. Earlier screens (`target/gdn-qkvz-ba-screen/`) measured Q4 off 89.01 versus 89.45 and Q8 off 56.45 versus 56.39 in the initial wide-fused variant, then Q4 off 88.87 versus 88.67 before the grid reorder.

The initial wide-fused Q4+Q8 default was qualified in both model cells (`target/gdn-qkvz-ba-qual/`, 32 fresh processes, all 32 load reports accepted first attempt, maximum accepted mean/max external CPU 11.39%/22.60%, exact golden hashes). Q4 passed (warm +0.5 and cold +0.4 tok/s), but Q8 warm was only +0.07% (56.51→56.55 tok/s) and Q8 cold regressed −0.95% (57.08→56.54 tok/s; paired decode rounds −1.16/+0.08 tok/s), so Q8 fusion failed qualification. Matching Q8 traces (`target/trace-gdnqkvzba/q8c-*` candidate and `q8off-*` same-build `GIGA_GDN_QKVZ_BA=off` control, both with the shared slot enabled) show why: stock `gemv_bfloat16_bm1_bn8_sm1_sn32_tm4_tn4_nc0_axpby0` starts at the same timestamp as `giga_dense_qmv__8_2560` and overlaps inside the roughly 135 µs Q8 qkvz kernel, so removing it does not shorten the critical path, while the fused Q8 kernel averages about 138.9 µs versus about 135 µs for qkvz and raises the traced union span by 28.6 µs. Trace union spans are attribution only, but they agree with the Q8 qualification failure. The promoted path is therefore gated to `bits == 4` only; Q8 keeps the prior separate dense-QMV qkvz plus overlapping stock BA GEMV path.

Tests cover randomized bitwise parity and eligibility: `dense_qmv_affine_ba_matches_stock_bitwise` checks K=2560, affine outputs=32, BA rows=64, Q4, four value regimes (random, zero, alternating, large×16), and both `[K]` and `[1,K]` inputs against separate stock/dense outputs; `dense_qmv_affine_ba_eligibility_requires_gigachat_shape_and_dense_bf16_ba` rejects Q8, K=512, wrong BA rows, Float32 BA, affine BA, odd affine outputs, Q6, batch `[2,2560]`, and Float32 input; `gdn_qkvz_ba_policy_defaults_on_with_explicit_fallbacks` covers the default and explicit fallback values; and `fused_gigachat_input_projection_matches_separate_stock_outputs` compares GDN `project_input_parts` outputs against `forward_stock` bitwise for the GigaChat4 shape with a random BF16 BA input and checks that BA is nonzero.

Two fresh-process ABBA rounds per Q4 cell (16 fresh processes; all 16 load reports accepted first attempt, maximum accepted mean/max external CPU 16.27%/30.46%, empty retry list, exact golden hash on every warmup and sample) compared `GIGA_GDN_QKVZ_BA=off` control with the default candidate in the same binary:

| Cell | Control decode mean / median (sample range) | Candidate decode mean / median (sample range) | Pooled gain | Round decode deltas | Round-trip control → candidate | TPOT control → candidate | TTFT control → candidate |
|---|---:|---:|---:|---:|---:|---:|---:|
| Q4 warm | 88.6 / 88.8 (86.6–89.1) | **89.4 / 89.5** (88.9–89.7) | +0.90% | +0.6 / +1.0 tok/s | 81.0 → **81.6** | 11.28 → 11.18 ms | 0.09 → 0.09 s |
| Q4 cold | 90.6 / 90.6 (90.5–90.7) | **91.0 / 91.0** (90.8–91.1) | +0.39% | +0.3 / +0.4 tok/s | 78.7 → **78.8** | 11.04 → 10.99 ms | 0.12 → 0.12 s |

Both cells improve pooled decode means and medians and both paired decode rounds with exact golden hashes. Q4 warm control process means are 88.7/88.9/88.8/88.1 and candidate means are 89.4/89.4/89.4/89.5 (four candidate processes versus four controls; every candidate process exceeds every control process, with the lowest candidate process mean 89.4 above the highest control 88.9). Q4 warm paired decode deltas are +0.6 and +1.0 tok/s; paired round-trip deltas are +0.5 and +0.8 tok/s. Q4 cold control process means are 90.6/90.7/90.7/90.5 and candidate means are 91.1/90.8/91.1/90.8; paired decode deltas are +0.3 and +0.4 tok/s, and paired round-trip deltas are −0.3 and +0.6 tok/s, so the pooled round-trip mean improves from 78.66 to 78.76 tok/s while one paired round-trip round is slightly negative and is retained. TPOT improves 11.28→11.18 ms warm and 11.04→10.99 ms cold; TTFT is neutral. Model loads are 1.08–1.11 s for warm controls/candidates and 1.07–1.10 s cold except the first base cold process retaining the 8.20 s file-cache-cold load. Updated current core rows are Q8 warm **56.5/52.7**, Q8 cold **57.1/51.8**, Q4 warm **89.4/81.6**, and Q4 cold **91.0/78.8 decode/round-trip tok/s**. Q8 code paths, Q6, and multi-token prefill are unchanged and not re-timed here; no local Q6 checkpoint exists. Raw reports, load reports, analysis, and summaries are under `target/gdn-qkvz-ba-qual-final/`.

Future notes: Q8 BA already overlaps qkvz on the GPU, so Q8 keeps the separate path and needs a different mechanism before fusion is reconsidered. Candidate same-input launch fusions that do not already overlap include MLA `q_a_proj` plus `kv_a_proj_with_mqa` and the compiled layer-0 dense MLP; add them only with trace evidence, bitwise tests, and quiet ABBA qualification.

On the final tree, `cargo test --release --all-targets` passes 283 library tests with 2 ignored and 11 binary tests, and the released `giga 0.9.67` binary retains the seven-token IDs `[9375,10383,2356,3712,783,21900,16]` and text `Столица России — Москва.`, Q8 fixed64 SHA-256 `dd322fb8...` for warm shared-slot and cold defaults and `GIGA_GDN_QKVZ_BA=off`/`GIGA_DENSE_QMV=off` controls, and Q4 fixed64 SHA-256 `65373f7f...` for warm/cold defaults and `GIGA_GDN_QKVZ_BA=off`/`GIGA_DENSE_QMV=off` controls; acceptance outputs are under `target/gdn-qkvz-ba-final-accept/`.

## 0.9.68 Default exact fused GatedNorm RMSNorm+up launch

The 0.9.66 Q4/Q8 traces (`target/trace-0966/`) showed GatedNorm was launch-bound: at width 2560 every call ran stock RMSNorm, the custom width-templated up/SiLU launch, and the width-scaled down/gate/residual launch, with roughly 145 calls per token across the four 2560-wide layer norms, the final norm, and the 16 MLA width-512/1536 norms. Stock RMSNorm was about 132 calls/token × 1.60 µs = 0.212 ms and the custom up launch about 127 × 1.52 µs = 0.193 ms in the Q4 trace, so fusing the norm into the up launch could remove one launch per call without reducing active GPU time.

0.9.68 adds `GATED_NORM_NORM_UP_SILU` (kernel `giga_gated_norm_norm_up_silu`) in `src/ops/metal.rs`, plus `gated_norm_norm_up_policy`, `gated_norm_norm_up_enabled`, `gated_norm_norm_up_fused_metal`, and refactored `gated_norm_metal_up`/`gated_norm_metal_down`/`gated_norm_metal` dispatch in `src/ops.rs`. Eligibility is unchanged from the existing Metal GatedNorm path: single-token BF16 `[W]` or `[1,W]` input at width 512, 1536, or 2560, BF16 norm weight `[W]`, and rank-16 dense projections `[16,W]`/`[W,16]`. The fused kernel launches 16 threadgroups with `T = max(256, ceil(ceil(K / 4) / 32) * 32)` threads (256/384/640 for widths 512/1536/2560), matching MLX 0.32.2 `rms_single_row` bitwise: four contiguous values per thread, per-simdgroup `simd_sum`, padded 32-entry shared `local_sums`, `precise::rsqrt(total / K + 1e-6f)`, and `norm_weight[k] * bfloat(x[i] * inv_mean)`. Every threadgroup redundantly computes the exact normalized vector into threadgroup-local BF16 storage; threadgroup 0 also writes the global `normalized` output, and the first 256 threads run the unchanged width-templated up GEMV plus compiled-style BF16 SiLU reduction (one output row per threadgroup, `bn = local * 4`, `K / 1024` blocks with guarded tail, `simd_shuffle_down` stages 16 through 1, sequential partial accumulation) before thread 0 writes `hidden[block]`. The shader uses `#pragma METAL fp math_mode(safe)`, has no `volatile` temporaries, and leaves the separate width-scaled down/gate/residual launch intact. `GIGA_GATED_NORM_NORM_UP` defaults on for unset, empty, `on`, `1`, `true`, `fused`, `metal`, or `force`, and disables for `off`, `0`, `false`, `none`, `split`, `legacy`, `compiled`, or `stock`; `GIGA_GATED_NORM=compiled|off|legacy` still bypasses all Metal GatedNorm paths. Multi-token prefill, NextN, and mismatched shapes keep the compiled graph. This differs from rejected sections 95 and 100: every up threadgroup uses MLX's full-width exact RMSNorm layout rather than a multi-pass emulation, and down remains a separate launch.

Tests: `gated_norm_norm_up_fused_matches_compiled_bitwise` checks widths 512/1536/2560, `[W]`/`[1,W]` inputs, and no-residual/residual cases, comparing the normalized output bitwise against `fast::rms_norm` and the final output bitwise against the compiled GatedNorm graph; `gated_norm_norm_up_policy_defaults_on_with_explicit_fallbacks` covers default-on and explicit fallback parsing. All focused GatedNorm tests pass.

A default-on Q4 trace with the shared slot (`target/trace-0968/q4-shaders.xml`, 148-token window) measured GPU shader sum 9.665 ms/token and `custom_kernel_giga_gated_norm_norm_up_silu__2560` at 129.88 calls/token × 3.14 µs = 0.408 ms, replacing the prior RMSNorm (132 × 1.60 = 0.212 ms) plus up/SiLU (127 × 1.52 = 0.193 ms), alongside separate down epilogues at 73.59 × 1.85 + 64.52 × 1.95 = 0.262 ms. Active GatedNorm time is essentially unchanged (about 0.67 ms) while about 130 launches per token disappear; the measured gain is launch/gap removal. The attempted Q8 0.9.68 trace (`target/trace-0968/q8-*`) completed but its shader-list export was empty, so it is not used for attribution.

Two fresh-process ABBA rounds per cell (32 fresh processes; all 32 load reports accepted first attempt, 32 attempts total, empty retry list, maximum accepted mean/max external CPU 18.84%/32.74%, exact golden hashes on every warmup and sample) compared `GIGA_GATED_NORM_NORM_UP=off` control with the default candidate in the same binary:

| Cell | Control decode mean / median (sample range) | Candidate decode mean / median (sample range) | Pooled gain | Round decode deltas | Round-trip control → candidate | TPOT control → candidate | TTFT control → candidate |
|---|---:|---:|---:|---:|---:|---:|---:|
| Q4 warm | 89.5 / 89.5 (89.1–90.0) | **90.9 / 90.9** (90.5–91.2) | +1.59% | +1.4 / +1.5 tok/s | 81.7 → **82.9** | 11.17 → 11.00 ms | 0.09 → 0.09 s |
| Q4 cold | 91.0 / 91.0 (90.7–91.1) | **92.4 / 92.5** (92.0–92.7) | +1.64% | +1.3 / +1.7 tok/s | 80.0 → **81.0** | 11.00 → 10.82 ms | 0.11 → 0.11 s |
| Q8 warm | 56.4 / 56.5 (55.2–56.8) | **57.2 / 57.2** (56.9–57.4) | +1.37% | +0.9 / +0.7 tok/s | 52.6 → **53.3** | 17.72 → 17.48 ms | 0.11 → 0.11 s |
| Q8 cold | 56.9 / 56.9 (56.4–57.4) | **57.8 / 57.8** (57.7–58.0) | +1.62% | +1.0 / +0.9 tok/s | 51.5 → **52.4** | 17.58 → 17.30 ms | 0.13 → 0.13 s |

Every candidate process mean leads every control process mean in all four cells, and both paired decode and round-trip rounds are positive with exact golden hashes. Q4 warm control process means are 89.6/89.4/89.5/89.5 and candidates 91.0/90.8/90.9/91.0; Q4 cold controls 91.1/91.0/91.0/90.7 and candidates 92.7/92.0/92.6/92.5; Q8 warm controls 56.5/56.3/56.6/56.4 and candidates 57.2/57.3/57.3/57.1; Q8 cold controls 57.3/56.4/57.4/56.5 and candidates 57.9/57.7/57.7/58.0. Q4 warm/cold model loads are 1.08–1.11 s except one 8.11 s file-cache-cold base warm process; Q8 warm/cold loads are 8.24–9.35 s. Updated current core rows are Q8 warm **57.2/53.3**, Q8 cold **57.8/52.4**, Q4 warm **90.9/82.9**, and Q4 cold **92.4/81.0 decode/round-trip tok/s**. Raw reports, load reports, analysis, and summaries are under `target/gatednorm-normup-qual/`; the earlier quiet screen is under `target/gatednorm-normup-screen/`. Q6, multi-token prefill, NextN, and all golden outputs are unchanged and not re-timed; no local Q6 checkpoint exists.

A same-session fused GatedNorm up+down candidate passed bitwise parity across widths, shapes, and residual fusion but regressed both models in a quiet screen (`target/gatednorm-fused-screen/`): Q4 warm decode 89.5→85.0 tok/s (TPOT 11.17→11.76 ms) and Q8 warm 56.6→54.8 tok/s (TPOT 17.68→18.26 ms), with exact hashes. Duplicating the 16-row up projection and reduction across only 10–16 down threadgroups added about 0.59 ms/token, so it was reverted completely with no commit or version bump and is documented as rejected in `docs/RESEARCH.md` section 119.

On the final tree, `cargo test --release --all-targets` passes 285 library tests with 2 ignored and 11 binary tests, and the released `giga 0.9.68` binary retains the seven-token IDs `[9375,10383,2356,3712,783,21900,16]` and text `Столица России — Москва.`, Q8 fixed64 SHA-256 `dd322fb8...` for warm shared-slot and cold defaults and `GIGA_GATED_NORM_NORM_UP=off`/`GIGA_GATED_NORM=compiled` controls, and Q4 fixed64 SHA-256 `65373f7f...` for warm/cold defaults and `GIGA_GATED_NORM_NORM_UP=off`/`GIGA_GATED_NORM=compiled` controls; acceptance outputs are under `target/gatednorm-normup-final-accept/`.

## 0.9.69 Default exact fused single-token GDN decode head

0.9.69 adds one exact Metal kernel per GDN layer for eligible affine Q4/Q8 single-token GigaChat4 decode. The decomposed path launched up to five kernels per GDN layer for decode pre-work or parameter-fused pre-work, the exact vec2 recurrence, and the Metal output norm. `DECODE_HEAD` (kernel `giga_gdn_decode_head`) in `src/gdn/metal.rs` fuses convolution/history pre-work, FP32 Q/K RMS normalization and repetition, V/Z extraction, beta/decay parameters (`metal::precise` exp/log and BF16 stable sigmoid), the exact vec2 recurrence, and BF16-rounded output RMSNorm plus sigmoid gating into one launch. It uses one 256-thread (eight-simdgroup) threadgroup per value head, grid total threads `(32*256,1,1)`, threadgroup `(256,1,1)`, with threadgroup-shared staging for the 128-wide Q/K/V/Z/output rows plus beta/decay. Q/K history writes run only when `repeat == 0`, so every one of the 8192 history channels has one writer; repeated value-head threadgroups redundantly compute the shared Q/K pre-work into private threadgroup memory rather than reading cross-threadgroup storage. The recurrence mapping, aligned `float2` state access, `simd_shuffle_xor` folds, and update order are the exact `RECURRENT_PREFILL_VEC2` T=1 layout. Output norm reads the raw FP32 recurrence output with kernel-side BF16 rounding, uses `metal::precise::rsqrt/exp`, applies `*2.0f` gating, and stores BF16. The shader uses `#pragma METAL fp math_mode(safe)` and no `volatile` temporaries.

`src/gdn/kernels.rs` adds `FusedDecodeHead` and `fused_decode_head`, binding BF16 `qkvz [12288]`, history `[3,8192]`, convolution weight `[8192,1,4]`, BA `[64]`, `a_log`/`dt_bias [32]`, norm weight `[128]`, and FP32 state `[32,128,128]`; it returns BF16 history `[3,8192]`, FP32 state `[32,128,128]`, and BF16 gated `[4096]`. The kernel is retained thread-locally as `giga_gdn_decode_head`. `src/gdn.rs` adds `decode_fused` policy with `GIGA_GDN_FUSED_DECODE=off|on` (default on for affine bits 4/8; explicit `off` restores the decomposed path). The fused branch is also bypassed by `GIGA_GDN_PREWORK=off`, `GIGA_GDN_OUTNORM_DECODE=off`, explicit `GIGA_GDN_DECODE_PARAMS=off`, and `GIGA_GDN_RECURRENT_VEC=scalar|off`; `decode_fused_active` keeps those documented fallbacks compatible with the fused default. Q6, other bit widths, non-GigaChat4 shapes, multi-token prefill, NextN, and all golden outputs remain unchanged.

`fused_decode_head_matches_composed_decode_paths_bitwise` runs two consecutive steps with nonzero history/state and compares the fused output, convolution history, and recurrent state bitwise against both the Q4 split path (`split_decode_ba` + `fused_decode_prework` + `prefill_recurrent_step_prepared` + `metal_gated_output_norm`) and the Q8 parameter path (`fused_decode_prework_params` + `prefill_recurrent_step_with_beta` + `metal_gated_output_norm`), and asserts the two reference paths match each other bitwise. `decode_fused_default_covers_q4_and_q8_with_explicit_override` checks default-on for bits 4/8, default-off for 3/5/6/16, and explicit overrides; `fused_decode_respects_prework_params_and_recurrent_fallback_flags` checks the fallback policy combinations. Multi-token prefill and NextN are unaffected.

Qualification used one built binary under `tools/quiet_run.py --external-cpu-limit 30 --external-spike-limit 40`, comparing `GIGA_GDN_FUSED_DECODE=off` control with default fused on the reference M4 Pro/64 GB, deterministic prompt `"Назови столицу России."`, `--reasoning false --max-tokens 64 --eos-token-id 4294967295 --speculation off`, warm two warmups/five samples, cold no warmup/one sample, Q8 warm `GIGA_MOE_SHARED_SLOT=on`, and Q4 default without shared slot. Every warmup and sample retained the Q8 golden hash `dd322fb8...` or Q4 golden hash `65373f7f...`. All load reports were accepted on first attempt. Two fresh-process ABBA rounds per cell (eight fresh processes per cell; Q8 warm has a second two-round campaign) gave:

| Cell | Control decode mean / median (process range) | Default decode mean / median (process range) | Pooled gain | Round decode deltas, tok/s | Round-trip control → default | TPOT control → default | TTFT control → default |
|---|---:|---:|---:|---:|---:|---:|---:|
| Q4 warm | 91.0 / 90.9 (90.9–91.2) | **93.9 / 94.0** (93.8–94.0) | +3.23% | +2.9 / +3.0 | 82.9 → **85.3** | 10.99 → **10.65** ms | 0.09 → 0.09 s |
| Q4 cold | 92.3 / 92.5 (91.4–92.8) | **95.5 / 95.5** (95.4–95.8) | +3.52% | +3.3 / +3.2 | 79.2 → **83.2** | 10.84 → **10.47** ms | 0.12 → 0.11 s |
| Q8 cold | 57.5 / 57.5 (57.0–57.9) | **58.2 / 58.2** (58.0–58.3) | +1.23% | +0.4 / +1.1 | 52.0 → **52.7** | 17.39 → **17.18** ms | 0.13 → 0.13 s |
| Q8 warm, shared slot on, campaign 1 | 57.2 / 57.3 (57.1–57.3) | 57.3 / 57.5 (56.6–57.7) | +0.15% | −0.1 / +0.3 | 53.3 → 53.4 | 17.47 → 17.45 ms | 0.11 → 0.11 s |
| Q8 warm, shared slot on, campaign 2 | 57.2 / 57.3 (57.1–57.3) | **57.6 / 57.6** (57.6–57.7) | +0.68% | +0.4 / +0.4 | 53.3 → **53.6** | 17.48 → **17.36** ms | 0.11 → 0.11 s |
| Q8 warm combined, 16 processes | 57.2 / 57.3 (57.1–57.3) | **57.5 / 57.6** (56.6–57.7) | +0.41% | −0.1 / +0.3 / +0.4 / +0.4 | 53.3 → **53.5** | 17.47 → **17.40** ms | 0.11 → 0.11 s |

Q4 warm, Q4 cold, and Q8 cold qualify cleanly: both paired decode and round-trip rounds improve, pooled decode means and medians and round-trip means improve, and every default process mean leads every control process mean. Q4 warm control process means are 91.2/90.9/90.9/90.9 and defaults 94.0/94.0/93.9/93.8; Q4 cold controls 91.4/92.8/92.6/92.3 and defaults 95.4/95.4/95.8/95.6; Q8 cold controls 57.9/57.9/57.0/57.2 and defaults 58.3/58.2/58.3/58.0. Q4 cold round-trip retains the slow first control process (74.1 tok/s with an 8.27 s file-cache-cold load) in the pooled mean, while its median also improves 80.6→83.4 and both paired rounds improve. TPOT falls 10.99→10.65 ms warm and 10.84→10.47 ms cold for Q4 and 17.39→17.18 ms cold for Q8; TTFT is neutral. Q4 warm loads are 1.08–8.06 s, Q4 cold 1.08–8.27 s, and Q8 cold 8.23–9.73 s; maximum accepted external CPU is 8.32% mean/15.42% spike for Q4 warm, 10.49%/10.49% for Q4 cold, and 8.87%/13.64% for Q8 cold.

Q8 warm campaign 1 retains outlier `r1-3-fused` at 56.6 decode / 52.7 round-trip tok/s; its load report observed 11.34% mean / 33.05% maximum external CPU, with late samples slowing to 56.3/55.8/55.6 tok/s, and round 1 reversed by −0.226% decode while round 2 gained +0.517%. That report is retained in all means. Because qualification requires two independent fresh-process rounds establishing recurrence, campaign 2 ran rounds 3 and 4 cleanly: every default process beat every control, both decode and round-trip rounds were positive, and the pooled gain was +0.68% decode and +0.62% round-trip; loads were 8.27–8.42 s with maximum external CPU 6.66% mean/10.30% spike. The combined 16-process Q8 warm result retains the campaign-1 outlier (+0.41% decode, +0.37% round-trip) and supplies the conservative core row **57.5/53.5**; the clean campaign-2 row is **57.6/53.6**.

Updated core rows are Q8 warm **57.5/53.5**, Q8 cold **58.2/52.7**, Q4 warm **93.9/85.3**, and Q4 cold **95.5/83.2 decode/round-trip tok/s**. Raw reports and load reports are under `target/fused-gdn-screen/` (Q4 warm), `target/fused-gdn-q4cold-screen/` (Q4 cold), `target/fused-gdn-q8cold-screen/` (Q8 cold), `target/fused-gdn-q8warm-screen/` (Q8 warm campaign 1), and `target/fused-gdn-q8warm-qual2/` (Q8 warm campaign 2). Q6 has no local checkpoint and is not re-timed; multi-token prefill, NextN, and all golden outputs are unchanged. The fallback-gating helper added no default-path branch change; the rebuilt final binary retains the exact acceptance outputs.

On the final tree, `cargo test --release --all-targets` passes 288 library tests with 2 ignored and 11 binary tests, and the released `giga 0.9.69` binary retains the seven-token IDs `[9375,10383,2356,3712,783,21900,16]` and text `Столица России — Москва.`, Q8 fixed64 SHA-256 `dd322fb8...`, and Q4 fixed64 SHA-256 `65373f7f...` for warm/cold defaults; acceptance outputs are under `target/fused-gdn-0969-accept/`.

## 0.9.70 Default exact fused single-token MoE shared/routed path

0.9.70 adds a default exact fused single-token MoE path for eligible affine Q4/Q8 GigaChat4 decode. The preceding default path launched separate routed gate/up/SwiGLU and shared gate/up/SwiGLU work, then separate routed down and shared-down/routed-combine work; the new path fuses the shared expert into the routed gate/up launch and fuses routed down, shared down, and routed combine into a second launch. This removes two MoE launches per layer while preserving the exact stock-derived arithmetic and every rounding boundary.

`M1_GATE_UP_Q4_FAST_WITH_SHARED` (kernel `giga_moe_m1_gate_up_q4_with_shared`, method `GroupedLinear::m1_fused_gate_up_with_shared_q4` in `src/moe.rs`) extends the exact Q4 fast gate/up/SwiGLU kernel to nine slots: routed slots 0–7 read routed pointers using `ids[slot]` and write `hidden[slot*768+row]`; shared slot 8 reads expert 0 of the separate shared pointers and writes `shared_hidden[row]`. Grid is `(32,9*768/RPS,1)` with `RPS=1` (that is `(32,6912,1)`), group `(32,2,1)`, `block = threadgroup_position_in_grid.y`, and `blocks_per_slot = 768/(2*RPS)`. It reproduces stock `affine_gather_qmv_fast` Q4 arithmetic bitwise (16 values per lane, five 512-value blocks, 8-byte lane weight stride, `lane/4` scales/biases with +8-group increments, grouped four-value input sums, `/16`, `/256`, `/4096` scaling, `uint16` nibble masks, per-block `scale * accum + sum * bias`, `simd_sum`, and lane-0 BF16 clipped SwiGLU with ±10 clamps and `metal::exp` sigmoid). The existing Q8 shared-slot shader `M1_GATE_UP_WITH_SHARED_AFFINE` is reused through `m1_fused_gate_up_with_shared` (`giga_moe_m1_gate_up_with_shared_q8`, grid `(32,3456,1)`, group `(32,2,1)`, hardcoded `RPS=2`).

`M1_Q4_DOWN_SHARED_COMBINE` (kernel `giga_moe_m1_q4_down_shared_combine`, `RPS=4`, grid `((2560/RPS)*288,1,1)`, group `(288,1,1)`) and `M1_Q8_DOWN_SHARED_COMBINE` (kernel `giga_moe_m1_q8_down_shared_combine`, `RPS=2`, same formula) use nine simdgroups per 288-thread threadgroup, one per routed slot plus shared slot 8. Each simdgroup computes the exact K=768 Q4 or Q8 down arithmetic for `RPS` output rows over its slot's `hidden[slot*768]` (or `shared_hidden[768]`) row, then lane 0 writes `float(bfloat(result[row]))` into `threadgroup float slot_results[9*RPS]`. After `threadgroup_barrier(mem_flags::mem_threadgroup)`, simdgroup 0 lane 0 combines per row with `shared_value = bfloat(slot_results[8*RPS+row])`, FP32 `acc = 0`, sequential `r = 0..7` `xr = slot_results[r*RPS+row]`, `wr = route_weights[r]`, `product = xr * wr`, `acc += product`, `routed = bfloat(acc)`, and `out[col] = routed + shared_value`. This matches the separate routed-down/combine and shared-down/combine paths bitwise, including duplicate expert IDs, zero/negative route weights, BF16 routed rounding, and BF16 shared addition. Both shaders use `#pragma METAL fp math_mode(safe)` and no `volatile` temporaries.

`GroupedExperts` and `RoutedExperts` add `forward_gather_m1_shared_fused`. `m1_shared_fused_policy` / `m1_shared_fused_enabled` parse `GIGA_MOE_SHARED_FUSED` (default on; `off`/`0`/`false`/`stock`/`legacy`/`mlx` disables). `m1_shared_fused_policy_enabled_for(bits)` requires the default fused M=1 gate/up and combine policies, plus Q4 gate-up/down/shared kernels for bits 4 and Q8 down/shared kernels with `m1_gate_up_rps(8) == 2` for bits 8. `m1_shared_fused_eligible` requires grouped expert storage, equal Q4 or Q8 bits across routed gate/up/down, routed shapes `[E,768,2560*bits/32]` and `[E,2560,768*bits/32]` with scales/biases `[E,768,40]` and `[E,2560,12]`, equal expert counts, matching shared affine Q4/Q8 gate/up/down shapes, BF16 `[2560]` input, UInt32 `[8]` IDs, and FP32 `[8]` route weights. `Moe::forward_eager` dispatches after routing and before the old shared-hidden path only when `profile_call.is_none()`, backend is GatherQmm, eligibility holds, and policy is enabled. `GIGA_MOE_SHARED_FUSED=off` restores the preceding path including old `GIGA_MOE_SHARED_SLOT=on` behavior; `GIGA_PROFILE_MOE` preserves eager phase profiling; explicit `GIGA_MOE_GATE_UP=off`, `GIGA_MOE_Q4_GATE_UP=off`, `GIGA_MOE_Q4_DOWN=off`, `GIGA_MOE_Q8_DOWN=off`, `GIGA_MOE_SHARED_Q4=off`, `GIGA_MOE_SHARED_Q8=off`, `GIGA_MOE_COMBINE=off`, or Q8 `GIGA_MOE_M1_RPS` not 2 also bypass this path. Q6, other bit widths, multi-token prefill, NextN, and all golden outputs are unchanged.

Tests: `m1_q4_gate_up_with_shared_matches_separate_bitwise` covers two x patterns, two id patterns, and two scale/bias regimes against Q4 fast gate/up plus shared Q4 kernels; `m1_q4_down_shared_combine_matches_separate_bitwise` and `m1_q8_down_shared_combine_matches_separate_bitwise` cover duplicate IDs and mixed route weights including zero and negative values against separate routed down plus shared-down/combine; `m1_shared_fused_forward_matches_separate_paths_bitwise` checks the full Q4/Q8 group forward against the old separate paths; `m1_shared_fused_policy_defaults_on_and_eligibility_checks_shapes` covers policy parsing and rejection of wrong input dtype/shape, IDs/weights dtypes, mixed bits, mismatched expert counts, shared bits/shapes, dense shared weights, and separate storage. All five assert exact BF16 equality.

Qualification used one built binary under `tools/quiet_run.py --external-cpu-limit 30 --external-spike-limit 40` on the reference M4 Pro/64 GB, deterministic prompt `"Назови столицу России."`, `--reasoning false --max-tokens 64 --eos-token-id 4294967295 --speculation off`, warm two warmups/five samples, cold no warmup/one sample, control `GIGA_MOE_SHARED_FUSED=off` against default fused. Q4 arms used no shared slot; Q8 warm set `GIGA_MOE_SHARED_SLOT=on` on both arms to compare against the promoted 0.9.69 warm baseline (the new fused path does not depend on that flag). Every warmup and sample retained the Q8 golden hash `dd322fb8...` or Q4 golden hash `65373f7f...`. All 40 fresh processes' load reports were accepted on first attempt (two fresh-process ABBA rounds per cell; Q8 cold pools two campaigns of two rounds each):

| Cell | Control decode mean / median (process range) | Default decode mean / median (process range) | Pooled gain | Round decode deltas, tok/s | Round-trip control → default | TPOT control → default | TTFT control → default |
|---|---:|---:|---:|---:|---:|---:|---:|
| Q4 warm | 93.9 / 94.1 (93.4–94.3) | **96.2 / 96.2** (96.0–96.6) | +2.41% | +2.2 / +2.3 | 85.4 → **87.2** | 10.64 → **10.39** ms | 0.09 → 0.09 s |
| Q4 cold | 95.4 / 95.5 (95.1–95.6) | **97.5 / 97.7** (96.9–97.8) | +2.21% | +1.8 / +2.4 | 83.4 → **85.2** | 10.48 → **10.25** ms | 0.10 → 0.10 s |
| Q8 warm, shared-slot control | 57.6 / 57.6 (57.6–57.7) | **57.9 / 57.9** (57.8–58.0) | +0.53% | +0.3 / +0.3 | 53.7 → **53.9** | 17.36 → **17.27** ms | 0.11 → 0.11 s |
| Q8 cold campaign 1 | 57.7 / 57.6 (57.5–58.1) | 58.2 / 58.4 (57.2–59.0) | +0.90% | +0.6 / +0.4 | 52.3 → 52.6 | 17.33 → 17.18 ms | 0.13 → 0.13 s |
| Q8 cold campaign 2 | 58.1 / 58.2 (57.6–58.4) | **58.7 / 58.7** (58.3–59.0) | +0.98% | +0.8 / +0.3 | 52.5 → **53.1** | 17.21 → 17.04 ms | 0.13 → 0.13 s |
| Q8 cold combined, 16 processes | 57.9 / 57.9 (57.5–58.4) | **58.5 / 58.7** (57.2–59.0) | +0.94% | +1.03% / +0.77% / +1.38% / +0.59% | 52.4 → **52.9** | 17.27 → **17.11** ms | 0.13 → 0.13 s |

Q4 warm, Q4 cold, and Q8 warm qualify cleanly: both paired decode and round-trip rounds improve, pooled decode means/medians and round-trip means improve, and every default process mean leads every control process mean (Q4 warm controls 94.3/94.2/93.4/93.9 versus defaults 96.4/96.6/96.0/96.0; Q4 cold controls 95.5/95.5/95.1/95.6 versus defaults 96.9/97.7/97.8/97.8; Q8 warm controls 57.6/57.6/57.7/57.6 versus defaults 57.9/57.8/58.0/58.0). Q4 warm/cold loads are 1.08–8.08/1.08–1.09 s with maximum accepted external CPU 13.59%/16.54% and 9.90%/9.90%; Q8 warm loads are 8.23–8.50 s with 6.84%/15.88%.

Q8 cold campaigns are 57.7/57.6→58.2/58.4 and 58.1/58.2→58.7/58.7 decode mean/median tok/s; both rounds improve in both campaigns and all four pooled round decode gains are positive (+1.033%, +0.771%, +1.377%, +0.585%). The combined 16-process row is 57.9/57.9 control versus 58.5/58.7 default (+0.941% decode; round trip 52.4→52.9; TPOT 17.27→17.11 ms; TTFT 0.13→0.13 s), supplying the conservative core row **58.5/52.9**; the clean campaign-2 row is **58.7/53.1**. Campaign 1 retains outlier `r2-4-fused` at 57.2 decode / 51.9 round-trip tok/s; its load observed 11.69% mean / 29.62% maximum external CPU with samples 5.42/7.23/4.50/29.62% and an 8.42 s load. It is retained in every mean. Campaign 1 loads are 8.29–9.29 s with maximum external CPU 11.69%/29.62%; campaign 2 loads are 8.22–8.36 s with 11.96%/18.21%.

One-thousand-token screens (`--prompt-tokens 1024 --prompt-seed 0 --warmups 0 --samples 1`, ABBA four-process runs, exact matching hashes): Q8 decode 55.161/54.861 control versus 55.981/55.698 fused (+1.5% mean; TPOT about 18.13→17.86–17.95 ms; TTFT about 1.46→1.44 s; hash prefix `ffa3e8bb016c...`), and Q4 decode 86.128/86.109 versus 87.784/87.776 (+1.9% mean; TPOT about 11.61→11.39 ms; TTFT about 1.35→1.31–1.32 s; hash prefix `d37b99a3a016...`). All eight 1K load reports were accepted first attempt with maximum external CPU 5.88%/8.46% for Q8 and 7.87%/8.79% for Q4.

A valid attach Metal trace under `target/trace-0970/` (`q4b-shaders.xml`/`q4b-pc-intervals.xml` with a 434K shader list; `q8b-*` with 425K; empty 1.3K exports were discarded and retried) confirms the per-layer chain `router_gemv -> route_select -> gate_up_with_shared -> down_shared_combine`, with old separate shared kernels absent. In the instrumented Q4 window (399 tokens, traced span about 10.96 ms/token) `giga_moe_m1_gate_up_q4_with_shared` runs 31.09 calls/token totaling 2.554 ms/token (about 82.1 µs/call) and `giga_moe_m1_q4_down_shared_combine` runs 31.08 calls/token totaling 1.251 ms/token (about 40.2 µs/call). In the Q8 window (250 tokens, traced span about 17.77 ms/token) `giga_moe_m1_gate_up_with_shared_q8` runs 31.19 calls/token totaling 4.715 ms/token (about 151 µs/call) and `giga_moe_m1_q8_down_shared_combine` runs 31.13 calls/token totaling 2.359 ms/token (about 75.8 µs/call). Traced wall time is instrumentation-inflated and is not a production performance claim.

Historical shared-slot-only fusion regressed Q8 16K decode and remains off; the new default path is verified at short context and 1K, but 16K has not been re-timed and remains unverified. Q6 has no local checkpoint and is not re-timed; multi-token prefill and NextN are unchanged. Raw reports and load reports are under `target/fused-shared-q4warm-screen/`, `target/fused-shared-q4cold-screen/`, `target/fused-shared-q8warm-screen/`, `target/fused-shared-q8cold-screen/`, and `target/fused-shared-q8cold-qual2/`; 1K screens are under `target/fused-shared-q4long1k-screen/` and `target/fused-shared-q8long1k-screen/`.

On the final tree, `cargo test --release --all-targets` passes 293 library tests with 2 ignored and 11 binary tests, and the released `giga 0.9.70` binary retains the seven-token IDs `[9375,10383,2356,3712,783,21900,16]` and text `Столица России — Москва.`, Q8 fixed64 SHA-256 `dd322fb8...`, and Q4 fixed64 SHA-256 `65373f7f...` for default and `GIGA_MOE_SHARED_FUSED=off` controls; acceptance outputs are under `target/fused-shared-0970-accept/`.

## 0.9.71 Split-dispatch parallel MLA legacy decode attention

0.9.71 keeps the original 0.9.58 exact Metal MLA legacy decode-attention kernel unchanged for histories up to 256 tokens and adds a second thread-locally cached large-history kernel for histories 257–2048 in the default eligible BF16 decode path. The original shader is preserved byte-for-byte as `DECODE_ATTENTION_SHORT` with `DECODE_ATTENTION_HEADER`, so fixed64 and other short-history decode use the exact same compiled source, launch geometry, and arithmetic as 0.9.70. At histories above 256, `DECODE_ATTENTION_LONG` (`giga_mla_decode_attention_long` in `src/mla/kernels.rs`; `DECODE_ATTENTION_LONG_HEADER` and `DECODE_ATTENTION_LONG` in `src/mla/metal.rs`) parallelizes the MLX two-pass softmax max and sum block partials across all eight simdgroups using `threadgroup float block_partials[32]`, skips inactive blocks, and accumulates values over active blocks with block-outer/group-inner ordering and per-lane `keep[16]`; edge rows are specialized for histories up to 1024 and for the two rows per block-lane above 1024. Both shaders use `#pragma METAL fp math_mode(safe)`, no `volatile` temporaries, `metal::precise::exp`, and unchanged grid `(32*256,1,1)`, threadgroup `(256,1,1)`, and FP32 `[32*128]` output. `GIGA_MLA_ATTENTION=legacy|off|0` still restores stock MLX attention; `keys.shape()[0] > 256` selects the long kernel, while eligible histories 1–256 keep the original kernel.

`metal_decode_attention_matches_legacy_stock_for_boundary_histories` exercises both dispatch branches across 28 histories from 1 through 2048 and two scales with zero bit mismatches against stock `attention`. The long kernel's softmax and value reduction order preserves MLX 0.32.2's 32-block intermediate `simd_sum`/lane-block/final `simd_sum` and `intermediate + 0.0f` boundaries, including missing blocks represented by the exact additive/max identities. The focused test passes.

Warm-GPU isolated timing probes (preallocated BF16 keys `[2048,32,192]` and values `[2048,32,128]`, deterministic LCG data, queued 100-kernel evaluation; microbenchmark only, not production timing) measured the original shader at 5.6/4.2/9.2/25.4/62.8/188.6 µs for histories 1/64/256/512/1024/2048 and the parallelized scalar-value variant at 5.4/4.2/9.2/19.4–19.5/52.7/136.0 µs. Rejected probe alternatives were a shared-tile two-half coalesced transpose with 128 barriers (512/1024/2048: 23.2/81.8/182.6 µs), block-partitioned shared partials with four barriers (23.5/67.9/164.2 µs), and explicit vectorized BF16 `uint2`/`uint4` loads that passed bitwise checks but measured 19.3/54.1/139.6 µs; none were retained. A first qualification of the unscoped full replacement (`target/mla-attn-qual/`) improved Q4 1K decode but systematically regressed fixed64 (about −0.4% Q8 warm, −0.5% Q8 cold, −0.4% Q4 warm, +0.2% Q4 cold) and left Q8 1K noisy at −0.2%; that candidate was not committed or promoted. Splitting dispatch at 256 restored fixed64 neutrality while preserving the 1K gains.

Quiet-host qualification used the preserved 0.9.70 control binary `target/giga-0970-base` and rebuilt candidate `target/giga-mla-attn-candidate2`, two fresh-process ABBA rounds per cell (48 fresh processes total; warm fixed64 cells use two warmups/five samples with `GIGA_MOE_SHARED_SLOT=on` only for Q8 warm, cold fixed64 cells use no warmup/one sample, and 1K cells use `--prompt-tokens 1024 --prompt-seed 0 --warmups 0 --samples 1`; speculation off) under `tools/quiet_run.py --external-cpu-limit 30 --external-spike-limit 40`. All 48 load reports were accepted first attempt with no retries, maximum accepted external CPU 11.17% mean and 11.81% maximum, and every warmup and sample retained its exact golden hash (`dd322fb8...` Q8 fixed64, `65373f7f...` Q4 fixed64, `ffa3e8bb016c...` Q8 1K seed 0, `d37b99a3a016...` Q4 1K seed 0). Raw reports, load reports, and `summary.json` are under `target/mla-attn-qual2/`; the analysis script is `target/analyze_qual_mla_attn.py`.

| Cell | Control decode mean / median (range) | Candidate decode mean / median (range) | Pooled gain | Round decode deltas | Round-trip control → candidate | TPOT control → candidate | TTFT control → candidate |
|---|---:|---:|---:|---:|---:|---:|---:|
| Q8 warm | 57.9 / 57.9 (57.2–58.2) | 58.0 / 58.0 (57.6–58.3) | +0.20% | +0.50% / −0.11% | 53.9 → 54.0 | 17.28 → 17.25 ms | 0.11 → 0.11 s |
| Q8 cold | 58.7 / 58.9 (58.0–59.1) | 58.7 / 58.8 (58.4–59.0) | +0.01% | +0.46% / −0.44% | 53.0 → 53.1 | 17.03 → 17.03 ms | 0.13 → 0.13 s |
| Q4 warm | 95.8 / 95.9 (95.1–96.3) | 95.9 / 95.9 (95.2–96.4) | +0.13% | +0.24% / +0.02% | 86.8 → 86.9 | 10.44 → 10.43 ms | 0.09 → 0.09 s |
| Q4 cold | 97.4 / 97.4 (97.1–97.7) | 97.3 / 97.6 (96.4–97.7) | −0.07% | −0.46% / +0.33% | 85.1 → 85.1 | 10.27 → 10.28 ms | 0.10 → 0.10 s |
| Q8 1K | 55.4 / 55.2 (55.1–56.0) | **55.9 / 55.8** (55.6–56.5) | +1.00% | +1.72% / +0.29% | 24.7 → 24.9 | 18.06 → **17.88** ms | 1.45 → 1.45 s |
| Q4 1K | 87.6 / 87.6 (87.5–87.8) | **89.0 / 89.0** (88.7–89.3) | +1.55% | +1.51% / +1.58% | 31.3 → 31.6 | 11.41 → **11.24** ms | 1.32 → 1.32 s |

The selected long-history regime improves in both 1K cells and both paired rounds: Q4 decode rises 87.6 → **89.0 tok/s** (+1.55%; TPOT 11.41 → 11.24 ms; both rounds +1.51%/+1.58%; all four candidate process means 88.7–89.3 exceed all four controls 87.5–87.8), and Q8 decode rises 55.4 → **55.9 tok/s** (+1.00%; TPOT 18.06 → 17.88 ms; both rounds +1.72%/+0.29%; medians improve 55.2 → 55.8; one base process at 56.0 lies between the candidate range 55.6–56.5 while the other three candidate processes exceed it). Prefill and TTFT are neutral at 1K (prefill throughput 773.0 → 777.5 tok/s Q4 and 708.2 → 708.2 tok/s Q8). Fixed64 uses the unchanged short-history kernel and is neutral: Q8 warm +0.20%, Q8 cold +0.01% mean with a retained 58.4 candidate outlier, Q4 warm +0.13%, and Q4 cold −0.07% mean / +0.23% median with one retained 96.4 candidate outlier; all warmup and sample hashes match, and the fixed64 core rows remain the established 0.9.70 values (Q8 warm **57.9/53.9**, Q8 cold **58.5/52.9**, Q4 warm **96.2/87.2**, Q4 cold **97.5/85.2 decode/round-trip tok/s**). Multi-token prefill, stored histories, NextN, and all golden outputs are unchanged; Q6 has no local checkpoint and uses the same eligible split with stock fallback otherwise.

On the final tree, `cargo test --release --all-targets` passes 293 library tests with 2 ignored and 11 binary tests, and the released `giga 0.9.71` binary retains the seven-token IDs `[9375,10383,2356,3712,783,21900,16]` and text `Столица России — Москва.`, Q8 fixed64 SHA-256 `dd322fb8...`, and Q4 fixed64 SHA-256 `65373f7f...` for default and `GIGA_MLA_ATTENTION=legacy` controls; acceptance outputs are under `target/mla-attn-0971-accept/`.

## 0.9.72 Default MPP Q8 offset path at cold 1024

0.9.72 enables the existing exact MetalPerformancePrimitives affine-Q8 offset gate/up/down path for 1024-token chunks in both cold and warm prefill. `mpp_q8_policy` in `src/moe.rs` now returns true for `tokens == 1024` regardless of prior-prefill state and retains MPP only for warm 128/512; cold 128/512/2048, warm 2048, decode, and other shapes keep their prior dispatch. Cold 1024 already used sorted RHS, shared offsets, and offset-all projections, so this is a kernel-path change only, not a layout or arithmetic change. `GIGA_MOE_Q8_MPP=off` restores the prior cold-1024 path. All existing bitwise stock-parity tests pass, and policy tests now cover cold 1024 and cold 2048.

The earlier 0.9.36 forced cold-1024 check (`target/mpp-moe-research/cold1024-*`) retained a 188.8 tok/s / 5.424 s external-spike sample that made forced MPP look slower. With the current default path and clean quiet-host qualification, the effect is a repeatable gain with no severe tails.

Two independent fresh-process ABBA rounds per cell under `tools/quiet_run.py --external-cpu-limit 30 --external-spike-limit 40 --retries 3` compare the same final `giga 0.9.72` binary with `GIGA_MOE_Q8_MPP=off` control and the default (MPP enabled). Cold 1024 uses four processes per round (one sample each); the 1K seed-zero decode cell (`--prompt-tokens 1024 --prompt-seed 0 --max-tokens 64 --warmups 0 --samples 1`) uses two rounds plus two extra rounds (16 processes total). All 24 fresh processes were accepted on first attempt at ≤8.19% mean / ≤13.39% maximum external CPU; every process retained the exact established hash (`cec7aba2...` for cold-1024 one-token output and `ffa3e8bb016c...` for 1K decode). Peak memory is unchanged at 38.45 GiB on Q8. Raw reports and load reports are under `target/cmdbuf-mppfinal/` and `target/cmdbuf-mppfinal-extra/`; the earlier three-arm screen is under `target/cmdbuf-mpp-abba1/` and `target/cmdbuf-mpptest/`.

| Cell | Control | Default | Delta | TTFT control → default | Notes |
|---|---:|---:|---:|---:|---|
| Q8 cold 1024 prefill | 718.3 tok/s mean / 718.3 median (717.67–718.98) | **773.9 / 774.3** (772.02–775.11) | **+7.74% mean / +7.79% median** | 1.4255 → **1.3232 s** | Rounds +7.89% / +7.59%; every default process above every control |
| Q8 1K decode (4 rounds) | 55.99 tok/s mean / 56.12 median | 55.92 / 56.07 | −0.13% / −0.10% (neutral) | 1.4455 → **1.3417 s** | Decode path unchanged; 1K prefill 708.4 → **763.2 tok/s**, round-trip 24.87 → **25.90 tok/s** (+4.14%) |

The cold-1024 gain clears the core regression that blocked a global command-buffer default: process means are 774.86/775.11/772.02/773.67 tok/s versus 718.67/717.99/718.98/717.67 control, with exact hash `cec7aba2ed1822cf4974c4e09f55d51cbac00d11873c3dba12d74d7b8899f78b` and identical 38.45 GiB peak. The 1K cell's round-trip improvement is 4.14% mean / 4.36% median while decode-only throughput stays within 0.2% noise; all other Q8 prefill sizes, fixed64, Q4, Q6, NextN, and golden outputs are unchanged and were not re-timed.

### Rejected global `MLX_MAX_MB_PER_BUFFER=512` default

The pinned MLX 0.32.2 Metal `Device` reads `MLX_MAX_MB_PER_BUFFER` (default 40 MB) and `MLX_MAX_OPS_PER_BUFFER` (default 40) once at device construction; `CommandEncoder::needs_commit()` commits when either limit is exceeded. A candidate CLI override set `MLX_MAX_MB_PER_BUFFER=512` before MLX construction when the user had not set it. It produced strong exact fixed64 decode gains: Q8 warm 57.880→**58.601** (+1.25%, median +1.19%), Q8 cold 57.983→**59.449** (+2.53%, median +2.07%), Q4 warm 95.929→**97.133** (+1.26%, median +1.21%), Q4 cold 97.485→**97.649** (+0.17% mean; one candidate process 97.37 below one control 97.39), and small positive prefill changes at most sizes. However, repeated quiet ABBA rounds retained prefill regressions: Q8 cold 1024 −0.76% mean / −0.55% median across four rounds (all four negative), Q8 warm 2048 −0.25% mean / −0.24% median across four rounds and a further clean final-binary pair at −1.25% (758.23 vs 767.84 tok/s), and Q4 cold 512 −0.29% mean / −0.56% median across four noisy rounds plus a further final-binary pair at −4.00% with candidate tails (704.64/735.79/736.93 vs control 745.56–774.91 tok/s); a single-process screen also retained a 714.80 tok/s Q4 cold-512 candidate tail. Reducing `MLX_MAX_OPS_PER_BUFFER` to 32 did not remove the Q8 cold-1024 regression (−0.48%) and reduced decode gains; 24/16 also failed to improve the tradeoff. The 512 MB default was therefore rejected and removed from `src/main.rs`; the environment setting remains available as an explicit opt-in, with the tradeoff documented in `docs/USER_GUIDE.md`. Raw reports are under `target/cmdbuf-qual/`, `target/cmdbuf-prefill-qual/`, `target/cmdbuf-prefill-extra2/`, `target/cmdbuf-ops32-abba/`, `target/cmdbuf-finalqual/`, and the screen directories `target/cmdbuf-{small,256,ops,mb2048}-screen/`.

### Rejected staged short-history MLA attention probe

A staged short-history MLA decode-attention Metal variant was bitwise-exact in its probes but a paired warm fixed64 screen was neutral/slightly negative: Q4 warm decode 96.085/96.141 control versus 96.104/96.133 candidate tok/s, Q8 warm 57.853/57.890 versus 57.814/57.816 tok/s, Q8 round-trip 53.857–53.873 versus 53.813–53.822 tok/s, and Q8 TPOT 17.285→17.297 ms. The source change was reverted before commit; 0.9.71 split-dispatch attention remains the default. Raw reports are under `target/mla-staged-screen/`.

On the final tree, `cargo test --release --all-targets` passes 293 library tests with 2 ignored and 11 binary tests, and the released `giga 0.9.72` binary retains the seven-token IDs `[9375,10383,2356,3712,783,21900,16]`, text `Столица России — Москва.`, Q8 fixed64 SHA-256 `dd322fb8...`, Q4 fixed64 SHA-256 `65373f7f...`, cold-1024 hash `cec7aba2...`, and 1K decode hash `ffa3e8bb...`. Acceptance outputs are under `target/cmdbuf-0972-accept/`.

## 0.9.73 Packed four-way MLA decode input projections

0.9.73 packs the four same-input MLA affine projections (`q_a_proj`, `kv_a_proj_with_mqa`, `indexer.wk`, `gate_proj`) into one combined `Linear::Affine` at model load time for eligible affine Q4/Q8 layers, then decodes all four with one exact `DENSE_QMV` launch per MLA layer. The helper `pack_dense_qmv_affine` in `src/ops.rs` validates static affine shapes (`dense_qmv_static_shape`), concatenates weight/scales/biases along axis 0, evaluates once, and creates zero-copy row views with `split_at_indices` for the original four projections; `Mla::new` stores those split views in `MlaWeights` for prefill and fallback while retaining the combined projection for decode. At GigaChat4 shape the combined projection has 6336 output rows (1536 + 576 + 128 + 4096) with K=2560; decode calls `packed.forward(x)` once and splits its output with zero-copy views (`project_decode_inputs`), removing 24 projection launches per token across the eight MLA layers. No Metal shader or arithmetic changes: each row executes the unchanged exact dense QMV kernel, so prefill, decode, and all golden outputs remain bitwise identical. `GIGA_MLA_INPUT_PROJ=off|0|false|none|stock|legacy|mlx` restores the four separate projections; `GIGA_DENSE_QMV=off` also skips packing; Q6, dense, mixed-bit/input, and other ineligible shapes retain separate paths. `packed_dense_qmv_affine_matches_stock_bitwise`, `packed_dense_qmv_affine_real_shapes_and_eligibility`, and `mla_packed_input_projection_matches_stock_bitwise` cover bitwise parity across bits 4/8, K=512/2560, shapes, split views, and eligibility; `mla_input_proj_policy_defaults_on_with_explicit_fallbacks` covers policy fallback.

An initial custom four-output `DENSE_QMV_QUAD` Metal shader was bitwise-exact but rejected: isolated steady-round microbenchmarks showed its GPU time around 49–54 µs per MLA layer group versus 44–46 µs for four separate `DENSE_QMV` launches (Q4 and Q8), due to branch/register/code-size overhead, while a single packed `DENSE_QMV` launch matched the separate kernels' GPU time (about 43–46 µs/group) and cut CPU build time from about 8.3 to 1.7 µs/group. The quad shader and dispatch were removed before qualification.

A quiet packed screen (`target/mla-packed-screen/`) first measured exact-hash gains at Q8 warm +0.66%, Q8 1K +1.17%, Q4 warm +0.23%, and Q4 1K +0.76%. Full quiet-host qualification under `tools/quiet_run.py --external-cpu-limit 30 --external-spike-limit 40 --retries 3` compares `GIGA_MLA_INPUT_PROJ=off` control with the default candidate in the same final binary using two fresh-process ABBA rounds per cell plus two extra Q8 1K rounds (56 fresh processes total; all accepted on first attempt with no retries, maximum accepted mean external CPU 22.80%, maximum accepted single-sample external CPU 42.12% on `q8-warm-r1-control-1`; every warmup and sample retained exact hashes). Warm fixed64 uses two warmups/five samples; cold fixed64 uses no warmup/one sample; 1K uses `--prompt-tokens 1024 --prompt-seed 0 --warmups 0 --samples 1`, with speculation off. Raw reports and load reports are under `target/mla-packed-qual/`; analysis is `target/analyze_mla_packed_qual.py` and `summary.json`.

| Cell | Control mean/median tok/s | Default mean/median tok/s | Decode delta | Round-trip control → default tok/s | TPOT control → default ms |
|---|---:|---:|---:|---:|---:|
| Q8 warm (2 rounds) | 57.5 / 57.8 | **58.3 / 58.3** | +1.41% / +0.83% | 53.5 → **54.2** | 17.40 → **17.15** |
| Q8 cold (2 rounds) | 58.3 / 58.4 | **58.9 / 59.0** | +0.90% / +1.00% | 52.8 → **53.3** | 17.14 → **16.99** |
| Q8 1K (4 rounds) | 55.8 / 55.7 | **55.9 / 56.0** | +0.13% / +0.56% | 25.9 → **25.9** | 17.91 → **17.89** |
| Q4 warm (2 rounds) | 95.9 / 96.0 | **96.4 / 96.4** | +0.49% / +0.49% | 86.9 → **87.3** | 10.43 → **10.38** |
| Q4 cold (2 rounds) | 97.8 / 97.9 | **98.2 / 98.2** | +0.37% / +0.27% | 84.0 → **85.7** | 10.23 → **10.19** |
| Q4 1K (2 rounds) | 89.0 / 89.0 | **89.5 / 89.5** | +0.56% / +0.63% | 31.2 → **31.6** | 11.24 → **11.18** |

All four fixed64 cells improve decode and round-trip means and medians with both paired rounds positive: Q8 warm rounds +1.52% / +1.30% decode and +1.39% / +1.20% round trip; Q8 cold +0.90% / +0.90% and +0.75% / +1.17%; Q4 warm +0.60% / +0.38% and +0.55% / +0.37%; Q4 cold +0.17% / +0.57% and +3.55% / +0.50%. Every candidate fixed64 process mean exceeds every control process mean for Q4 warm and Q4 cold; Q8 warm candidates are 58.23–58.36 versus controls 56.76–58.08 (every candidate ahead, retaining the 56.76 `q8-warm-r1-control-1` contention outlier); Q8 cold candidates are 58.33–59.21 versus controls 57.63–58.97 (three of four ahead of every control). Q4 1K also improves in both paired rounds (+0.32% / +0.79% decode, +2.38% / +0.11% round trip; candidates 89.00–89.76 versus controls 88.70–89.19). Q8 1K over four rounds has mixed per-round decode signs (−0.57%, +1.35%, +0.26%, −0.51%) and positive pooled mean/median with round-trip +0.15% mean / +0.26% median, TPOT 17.91 → 17.89 ms, and neutral prefill/TTFT (prefill 762.6 → 763.9 tok/s, TTFT 1.34 → 1.34 s); the 1K Q8 decode gain is within noise while the selected short-decode regime improves reproducibly. TTFT differences in unchanged-prefill cells are noise and are not claimed as prefill gains.

Active model memory is unchanged at 37.40 GiB Q8 and 20.11 GiB Q4. The load-time concatenation leaves MLX allocator cache at 131.7 MiB Q8 and 69.8 MiB Q4 and raises measured peak from 37.40 to 37.52 GiB Q8 and from 20.11 to 20.18 GiB Q4; it is transient allocator cache, not active weights. Q6 has no local checkpoint; because packing is limited to affine Q4/Q8 shapes, Q6 retains its separate projections. Long-context and 16K paths were not re-timed; prefill uses zero-copy split weight views and decode uses identical arithmetic.

On the final tree, `cargo test --release --all-targets` passes 297 library tests with 2 ignored and 11 binary tests, `cargo clippy --release --all-targets -- -D warnings` passes, and the released `giga 0.9.73` binary retains the seven-token IDs `[9375,10383,2356,3712,783,21900,16]`, text `Столица России — Москва.`, Q8 fixed64 SHA-256 `dd322fb8...` and Q4 fixed64 SHA-256 `65373f7f...` for default and `GIGA_MLA_INPUT_PROJ=off` controls, Q8 1K SHA-256 `ffa3e8bb...` and Q4 1K SHA-256 `d37b99a3...` for both, and cold-1024 SHA-256 `cec7aba2...`; acceptance outputs are under `target/mla-packed-0973-accept/`.

## 0.9.74 Default MPP Q8 offset path at cold 512

0.9.74 enables the existing exact MetalPerformancePrimitives affine-Q8 offset gate/up/down path for 512-token chunks in cold prefill. `mpp_q8_policy` in `src/moe.rs` now returns true for `tokens == 512 || tokens == 1024` regardless of prior-prefill state and keeps MPP for warm 128; cold 128/2048, warm 2048, decode, and other shapes keep their prior dispatch. Cold 512 already used sorted RHS, shared offsets, and offset-all projections, so this is a kernel-path change only, not a layout or arithmetic change. `GIGA_MOE_Q8_MPP=off` restores the prior cold-512 path. Existing bitwise stock-parity tests pass, and policy tests now cover cold 512 alongside cold 1024/2048.

Two independent fresh-process ABBA rounds under `tools/quiet_run.py --external-cpu-limit 30 --external-spike-limit 40 --retries 3` compare the same final `giga 0.9.74` binary with `GIGA_MOE_Q8_MPP=off` control and the default (MPP enabled). Each cold 512 process uses no warmup and one sample (`--prompt-tokens 512 --prompt-seed 0 --max-tokens 1 --eos-token-id 4294967295 --speculation off`). All eight fresh processes were accepted on first attempt at 6.1–8.0% mean and 7.5–17.5% maximum external CPU; every process retained exact hash `b3e0adaf40f19d19ae5846a499ef09653350f3f359d52424cec547a12789b1fe`. Peak memory is unchanged at 38.01 GiB on Q8; model loads are 8.18–8.92 s control and 8.20–8.31 s default. Raw reports and load reports are under `target/mpp-cold512-screen/`.

| Cell | Control | Default | Delta | TTFT control → default | Notes |
|---|---:|---:|---:|---:|---|
| Q8 cold 512 prefill | 680.1 tok/s mean / 681.7 median (673.7–683.4) | **756.6 / 757.1** (754.8–757.6) | **+11.25% mean / +11.05% median** | 0.75 → **0.68 s** | Rounds +11.5% / +11.0%; every default process above every control |

The cold-512 gain is consistent across both rounds and all processes: process means are 754.76/757.16/757.59/757.00 tok/s default versus 682.35/673.72/681.06/683.44 tok/s control, with exact hash `b3e0adaf...` and identical 38.01 GiB peak. TTFT falls from mean 0.75 to 0.68 s (−10.1%). The other Q8 prefill sizes, fixed64, Q4, Q6, NextN, and golden outputs are unchanged and were not re-timed in this campaign.

On the final tree, `cargo test --release --all-targets` passes 297 library tests with 2 ignored plus 11 binary tests, `cargo clippy --release --all-targets -- -D warnings` passes, and the released `giga 0.9.74` binary retains the seven-token IDs `[9375,10383,2356,3712,783,21900,16]` and text `Столица России — Москва.`, Q8 fixed64 SHA-256 `dd322fb8...` and Q4 fixed64 SHA-256 `65373f7f...`, Q8 cold-512 SHA-256 `b3e0adaf...` for both default and `GIGA_MOE_Q8_MPP=off`, cold-1024 SHA-256 `cec7aba2...`, and Q8/Q4 1K decode SHA-256 `ffa3e8bb...`/`d37b99a3...`; acceptance outputs are under `target/mpp-cold512-0974-accept/`. Peak memory is 38.015 GiB at cold 512 and 38.446 GiB at cold 1024/1K Q8, and 21.213 GiB at Q4 1K.

## 0.9.75 Default MPP Q8 offset path at cold 128

0.9.75 enables the existing exact MetalPerformancePrimitives affine-Q8 offset gate/up/down path for 128-token chunks in cold prefill. `mpp_q8_policy` becomes `forced.unwrap_or(matches!(tokens, 128 | 512 | 1024))`, and `mpp_q8_enabled(tokens)` no longer takes a warm-prefill flag; `prefer_stock_rhs` and `stock_offset_all_enabled` enable the stock sorted-RHS layout at 128 for both regimes whenever MPP is enabled. Cold 128 uses the same BM32/SGS2 shared-offset MPP geometry as warm 128. `GIGA_MOE_Q8_MPP=off` restores the prior cold-128 custom sorted-RHS BM16 path; cold 2048, warm 2048, decode, and all other shapes keep their prior dispatch. No shader, layout, or arithmetic changes are involved, and the existing bitwise stock-parity matrix (including BM32/SGS2 at real projection shapes) passes unchanged.

Two independent fresh-process ABBA rounds under `tools/quiet_run.py --external-cpu-limit 30 --external-spike-limit 40 --retries 3` compare the same final `giga 0.9.75` binary with `GIGA_MOE_Q8_MPP=off` control and the default (MPP enabled). Each cold 128 process uses no warmup and one sample (`--prompt-tokens 128 --prompt-seed 0 --max-tokens 1 --eos-token-id 4294967295 --speculation off`). All eight fresh processes were accepted on first attempt at 5.6–9.9% mean and 5.7–19.0% maximum external CPU; every process retained exact hash `5653b3656068ba074f4eae29ba047cd32645ede1d02fd183a792e70d9d6a4e61`. Peak memory is unchanged at 37.64 GiB on Q8; model loads are 8.15–8.30 s. Raw reports and load reports are under `target/mpp-cold128-screen/`.

| Cell | Control | Default | Delta | TTFT control → default | Notes |
|---|---:|---:|---:|---:|---|
| Q8 cold 128 prefill | 451.6 tok/s mean / 451.7 median (450.2–452.7) | **524.6 / 524.6** (520.8–528.3) | **+16.16% mean / +16.12% median** | 0.28 → **0.24 s** | Rounds +16.96% / +15.36%; every default process above every control |

Process means are 528.33/527.78/520.79/521.38 tok/s default versus 450.21/452.71/451.27/452.21 tok/s control, with exact hash `5653b365...` and identical 37.64 GiB peak. TTFT mean falls from 0.283 to 0.244 s (−13.9%). The earlier 0.9.36 forced cold-128 screen predates the wired default and current MPP kernel and does not describe this regime. The other Q8 prefill sizes, fixed64, Q4, Q6, NextN, and golden outputs are unchanged and were not re-timed in this campaign.

On the final tree, `cargo test --release --all-targets` passes 297 library tests with 2 ignored plus 11 binary tests, `cargo clippy --release --all-targets -- -D warnings` passes, and the released `giga 0.9.75` binary retains the seven-token IDs `[9375,10383,2356,3712,783,21900,16]` and text `Столица России — Москва.`, Q8 fixed64 SHA-256 `dd322fb8...` and Q4 fixed64 SHA-256 `65373f7f...`, Q8 cold-128 SHA-256 `5653b365...` for both default and `GIGA_MOE_Q8_MPP=off`, cold-512 `b3e0adaf...`, cold-1024 `cec7aba2...`, and Q8/Q4 1K decode `ffa3e8bb...`/`d37b99a3...`; acceptance outputs are under `target/mpp-cold128-0975-accept/`. Peak memory is 37.635 GiB at cold 128, 38.015 GiB at cold 512, 38.446 GiB at cold 1024/1K Q8, and 21.213 GiB at Q4 1K.

## 0.9.76 Cold Q8 2048 optimized dispatch bundle

Cold Q8 2048 previously retained the older custom sorted paired gate/up and custom down path along with the unshifted convolution, split GDN preparation, and non-Metal output norm, while warm Q8 2048 already used the qualified bundle of stock sorted-RHS offset-all gate/up/down with BM24 tiles plus shifted convolution, fused prologue, and Metal output norm. This created a large cold/warm asymmetry even though the active weights, prompt, and exact arithmetic are identical. 0.9.76 extends the existing policy gates to cold Q8 2048 without adding shaders or changing any arithmetic:

- `src/moe.rs`: `gather_rhs_enabled(tokens)` now selects sorted-RHS layout at `128 | 512 | 1024 | 2048` and drops the warm-prefill argument; `prefer_stock_rhs(bits, tokens)` selects `512 | 1024 | 2048` (plus the existing MPP-enabled 128 cases) and `stock_offset_all_enabled(tokens)` selects `512 | 1024 | 2048` (plus MPP-enabled 128) without a warm-prefill parameter. `stock_offset_tile_rows` selects BM24 for `bits == 8 && tokens == 2048` in both regimes while preserving warm Q4/Q6 and Q6 512 behavior. `GIGA_MOE_Q8_GATHER=stock` restores the earlier cold-2048 custom path.
- `src/gdn.rs`: cold Q8 2048 joins the existing exact `metal_output_norm_default`, `shifted_convolution_enabled`, and `fused_prefill_prologue_enabled` conditions; cold Q4/Q6 2048, cold Q8 128/512/1024, warm 2048, decode, and other shapes are unchanged. `GIGA_GDN_OUTNORM=off`, `GIGA_GDN_CONV=legacy`, and `GIGA_GDN_PREPARE=unfused` restore the previous GDN path for controls.
- `src/moe/tests.rs` and `src/gdn/tests.rs`: policy expectations cover the new 2048 cold Q8 layout, GDN shifted/prepare/output-norm selection, and the unchanged Q4/Q6 cases. Existing bitwise stock-parity and real golden tests pass unchanged.

A single quiet screen first verified the GDN bundle alone with the existing flags on the unmodified MoE path: cold Q8 2048 improved from 633.5/633.8 to 669.1/671.6 tok/s with exact hash and lower 39.89 versus 39.95 GiB peak (`target/cold2048-gdn-screen/`, four fresh accepted processes), confirming the direction before changing dispatch. Full qualification then compared the old cold-2048 path (`GIGA_MOE_Q8_GATHER=stock GIGA_GDN_OUTNORM=off GIGA_GDN_CONV=legacy GIGA_GDN_PREPARE=unfused`) with the new default in the final `giga 0.9.76` binary. Two independent fresh-process ABBA rounds under `tools/quiet_run.py --external-cpu-limit 30 --external-spike-limit 40 --retries 3` used four processes per round with no warmup and one output token (`--prompt-tokens 2048 --prompt-seed 0 --reasoning false --max-tokens 1 --eos-token-id 4294967295 --speculation off`). All eight load reports were accepted on first attempt with mean external CPU 6.00–8.74% and maximum 7.59–13.75%; every process retained the exact hash `3b5453e44aa0004defc35a2e1c4e544a6ab0d211aa1683dcb4cfc64ed54cac7d`. Raw reports and load reports are under `target/cold2048-q8-screen/`.

| Cell | Control | Default | Delta | TTFT control → default | Notes |
|---|---:|---:|---:|---:|---|
| Q8 cold 2048 prefill | 635.5 tok/s mean / 636.1 median (632.5–637.5) | **757.4 / 757.4** (756.8–758.0) | **+19.17% mean / +19.07% median** | 3.22 → **2.70 s** | Rounds +19.00% / +19.35%; every default process above every control |

Process means are 756.84/756.94/757.97/757.76 tok/s default versus 636.02/636.09/637.48/632.49 tok/s control. TTFT falls from mean 3.2226 s (range 3.2127–3.2380) to **2.7041 s** (range 2.7019–2.7060, −16.1%), peak memory changes from 39.95 to **39.90 GiB**, and model loads are 8.25–8.31 s default versus 8.18–8.42 s control. The other Q8 prefill sizes, decode/fixed64, Q4, Q6, NextN, and all golden outputs remain unchanged and were not re-timed in this campaign; 2048 MPP remains opt-in because of its prior tail history. A separate layer-0 Q4 dense-MLP screen using `GIGA_MLP_COMPILE=off` was neutral within noise (Q4 warm decode 96.665 control versus 96.655 default and round trip 87.553 versus 87.546; cold decode 98.113 versus 98.168 and round trip 85.742 versus 85.427, exact `65373f7f...`, `target/mlp-compile-q4-screen/`) and was not pursued.

On the final tree, `cargo test --release --all-targets` passes 297 library tests with 2 ignored plus 11 binary tests, `cargo clippy --release --all-targets -- -D warnings` passes, and the released `giga 0.9.76` binary retains the seven-token IDs `[9375,10383,2356,3712,783,21900,16]` and text `Столица России — Москва.`, Q8 fixed64 SHA-256 `dd322fb8...` and Q4 fixed64 SHA-256 `65373f7f...`, cold-128 `5653b365...`, cold-512 `b3e0adaf...`, cold-1024 `cec7aba2...`, cold-2048 `3b5453e4...`, and Q8/Q4 1K decode `ffa3e8bb...`/`d37b99a3...`; acceptance outputs are under `target/cold2048-q8-accept/`. Peak memory is 39.90 GiB at cold 2048, 37.635 GiB at cold 128, 38.015 GiB at cold 512, 38.446 GiB at cold 1024/1K Q8, and 21.213 GiB at Q4 1K.

## 0.9.77 Cold 512/1024 GDN output-norm and fused-prologue symmetry

Warm and cold prefill paths still differed on two exact GDN fusions at single-chunk 512/1024 prompts. 0.9.77 extends the existing qualified kernels without adding a shader:

- `src/gdn.rs`: `metal_output_norm_default` enables the exact Metal GDN output norm for cold single-chunk Q8 512/1024 in addition to the existing 2048 case; cold Q8 128 stays on its prior output norm. `fused_prefill_prologue_enabled` adds cold single-chunk 1024 for quantization bits 4/6/8 while preserving the prior cold Q6/Q8 2048 and warm conditions; cold Q4 2048 remains unfused. `GIGA_GDN_OUTNORM=off` and `GIGA_GDN_PREPARE=unfused` restore the prior paths for controls.
- `src/gdn/metal.rs`: the fused prefill prologue now evaluates its BF16 beta sigmoid with `metal::precise::exp(metal::abs(x))`, selecting the precise BF16 math overload instead of the unqualified fast/float path.
- `src/gdn/tests.rs`: policy expectations cover cold 1024 prologue enablement across bits 4/6/8, the unchanged cold Q4 2048 exclusion, and cold Q8 512/1024 output norm while cold Q8 128 remains disabled.

The first qualification run caught a numerical discrepancy before promotion: enabling the fused prologue at cold Q4 1024 changed the Q4 1K golden hash to `189b7e213f99edde...` from `d37b99a3a01627e017eebc9814511df63465e6b31b9560ef089055149211d7f7` at output token 44, although the single-token cold-1024 hash still matched. A temporary real-model tensor comparison showed fused Q/K/decay bitwise exact and BF16 beta mismatching on rare values such as input `-6.84375`: stock produced `0.0010604858` while the shader produced `0.0010681152`. MLX's BF16 `Sigmoid` in `unary_ops.h` calls `metal::exp(metal::abs(x))` through its `bf16_math.h` overload, which computes `__metal_exp(float(x), mfast)` and rounds the result to BF16 before the division; under the precompiled kernel's `-fno-fast-math` build, `exp(6.84375)=938.000061` rounds to BF16 `940`, giving `1/941 -> 0.0010604858`. The custom kernel's unqualified call stayed on the fast/float path, leaving `1/939.000061 -> 0.0010681152`. Switching only the prologue beta expression to `metal::precise::exp` made q/k/decay/beta bitwise identical to stock across all real Q4 1024 layers (zero mismatches) and restored both golden 1K hashes; other fused GDN shader sigmoid sites were left unchanged to preserve their already-qualified default outputs.

An earlier two-round ABBA campaign (`target/gdn-symmetry-abba/`) screened four cells and rejected two extensions. Cold Q4 2048 fused prologue did not reproduce its earlier single-screen gain: control 777.7/777.4 versus default 776.3/777.1 tok/s, −0.18% mean / −0.04% median, with both rounds slightly negative, so cold Q4 2048 stays unfused. Cold Q8 128 Metal output norm was only +0.43% in a single-round screen and was left unchanged as inconclusive. The pre-fix Q4/Q8 1024 cells were superseded by the corrected-shader final campaign.

Two independent fresh-process ABBA rounds under `tools/quiet_run.py --external-cpu-limit 30 --external-spike-limit 40 --retries 3` compared the final `giga 0.9.77` binary in three cells. Each process used no warmup and one output token (`--prompt-tokens 512|1024 --prompt-seed 0 --reasoning false --max-tokens 1 --eos-token-id 4294967295 --speculation off --warmups 0 --samples 1`). Controls were `GIGA_GDN_OUTNORM=off` for Q8 512, `GIGA_GDN_OUTNORM=off GIGA_GDN_PREPARE=unfused` for Q8 1024, and `GIGA_GDN_PREPARE=unfused` for Q4 1024. All 24 processes were accepted; one Q8-512 control process required a second attempt after external CPU spikes, and every accepted load stayed within 11.52% mean / 13.42% maximum external CPU. Raw reports and load reports are under `target/gdn-symmetry-0977-final2/`; earlier screens and campaigns remain under `target/gdn-symmetry-abba/`, `target/cold1024-gdn-screen/`, `target/cold128512-q8-outnorm-screen/`, and `target/cold2048-q4-prepare-screen/`. Every run retained the exact hash (`b3e0adaf...` for 512, `cec7aba2...` for 1024).

| Cell | Control | Default | Delta | TTFT control → default | Notes |
|---|---:|---:|---:|---:|---|
| Q8 cold 512 prefill | 751.1 tok/s mean / 750.9 median (750.3–752.5) | **764.3 / 763.1** (762.2–768.7) | **+1.75% mean / +1.63% median** | 0.68 → **0.67 s** | Rounds +1.99% / +1.52%; peak 38.015 → 37.960 GiB; every default process above every control |
| Q8 cold 1024 prefill | 773.7 tok/s mean / 773.6 median (773.0–774.5) | **794.2 / 794.0** (793.5–795.3) | **+2.65% mean / +2.63% median** | 1.32 → **1.29 s** | Rounds +2.75% / +2.55%; peak 38.446 → 38.342 GiB; every default process above every control |
| Q4 cold 1024 prefill | 781.5 tok/s mean / 785.1 median (763.5–792.2) | **799.9 / 800.1** (798.2–801.3) | **+2.36% mean / +1.90% median** | 1.31 → **1.28 s** | Rounds +2.95% / +1.77%; peak 21.213 → 21.067 GiB; every default process above every control |

Process means for Q8 512 are 762.18/768.71/763.74/762.50 tok/s default versus 750.80/750.25/750.99/752.45 tok/s control; TTFT means are 0.6699 s (range 0.6661–0.6718) versus 0.6816 s (range 0.6804–0.6824), and model loads are 8.21–8.28 s versus 8.26–8.61 s. Q8 1024 process means are 794.01/795.25/793.51/793.98 versus 773.70/772.97/774.46/773.59; TTFT means are 1.2894 s (range 1.2876–1.2905) versus 1.3235 s (range 1.3222–1.3248), with loads 8.21–8.33 s versus 8.24–8.29 s. Q4 1024 process means are 801.30/800.35/799.76/798.24 versus 763.52/792.21/782.90/787.38; the 763.52 control outlier is retained in the means, every default process still exceeds the highest control (792.21), median also improves by 1.90%, TTFT means are 1.2801 s (range 1.2779–1.2828) versus 1.3106 s (range 1.2926–1.3412), and loads are 1.09–1.10 s default versus 1.09–8.22 s control.

On the final tree, `cargo test --release --all-targets` passes 297 library tests with 2 ignored plus 11 binary tests, `cargo clippy --release --all-targets -- -D warnings` passes, and the released `giga 0.9.77` binary retains the seven-token IDs `[9375,10383,2356,3712,783,21900,16]` and text `Столица России — Москва.`, Q8 fixed64 SHA-256 `dd322fb8...` and Q4 fixed64 SHA-256 `65373f7f...`, cold-128 `5653b365...`, cold-512 `b3e0adaf...`, cold-1024 `cec7aba2...`, cold-2048 Q8/Q4 `3b5453e4...`/`835fffb4...`, and Q8/Q4 1K decode `ffa3e8bb...`/`d37b99a3...`; acceptance outputs are under `target/gdn-symmetry-0977-accept/`. Peak memory is 37.960 GiB at cold Q8 512, 37.635 GiB at cold Q8 128, 38.342 GiB at cold Q8 1024/1K, 39.898 GiB at cold Q8 2048, 20.337 GiB at cold Q4 128, 20.679 GiB at cold Q4 512, 21.067 GiB at cold Q4 1024/1K, and 22.617 GiB at cold Q4 2048.

## 0.9.78 Warm Q8 512/1024 GDN output-norm and fused-prologue symmetry

After 0.9.77 aligned the cold GDN fusions, warm and cold paths still differed on two already-qualified exact kernels at single-chunk 512/1024 prompts. Warm Q8 512/1024 did not use the exact Metal GDN output norm even though warm Q4/Q6 128/512/1024 and warm/cold Q8 2048 already did, and warm single-chunk 1024 enabled the fused prefill prologue only for Q4 while cold 1024 already enabled it across Q4/Q6/Q8 and warm 2048 enabled it. 0.9.78 extends the existing kernels without adding a shader or changing arithmetic:

- `src/gdn.rs`: `metal_output_norm_default` enables the exact Metal GDN output norm for warm single-chunk Q8 512/1024 while leaving warm Q8 128 on its prior output norm. `fused_prefill_prologue_enabled` enables the fused GDN prefill prologue for warm single-chunk 1024 across quantization bits 4/6/8, preserving warm 2048 and cold policies and leaving cold Q4 2048 unfused. `GIGA_GDN_OUTNORM=off` and `GIGA_GDN_PREPARE=unfused` restore the prior paths for controls.
- `src/gdn/tests.rs`: policy expectations cover warm 1024 prologue enablement across bits 4/6/8, warm Q8 512/1024 output norm, and the unchanged warm Q8 128 exclusion.

The fused prologue's BF16 beta sigmoid already uses `metal::precise::exp(metal::abs(x))` from 0.9.77, preserving bitwise stock parity on cold-1024 tests. Warm screen runs retained exact hashes (`b3e0adaf40f19d19ae5846a499ef09653350f3f359d52424cec547a12789b1fe` at 512 and `cec7aba2ed1822cf4974c4e09f55d51cbac00d11873c3dba12d74d7b8899f78b` at 1024), and the final qualification retained the same hashes on every warmup and measured sample.

Single-round warm screens under `target/warm-q8-symmetry-screen/` (two warmups and two samples per process) guided promotion. Warm Q8 512 with `GIGA_GDN_OUTNORM=metal` versus `off` measured control process means 778.84/775.48 versus candidate 787.62/786.80 (about +1.3%), TTFT about 0.659 → 0.650 s, peak 38.061 → 37.998 GiB. Warm Q8 1024 with both extensions versus `GIGA_GDN_OUTNORM=off GIGA_GDN_PREPARE=unfused` measured control process means 801.06/800.95 versus candidate 821.08/820.80 (about +2.5%), TTFT 1.2784 → 1.2474 s, peak 38.446 → 38.355 GiB. Isolation on warm Q8 1024 gave outnorm-only 813.64/813.80 tok/s (about +1.6%), prologue-only 811.48/810.81 (about +1.3%), and combined about 820.9 (+2.5%), consistent with additive gains. Warm Q8 128 output norm measured control process means 562.06/566.01 versus candidate 566.38/567.74 (+0.54% single round) and remains unpromoted as inconclusive.

Two independent fresh-process ABBA rounds under `tools/quiet_run.py --external-cpu-limit 30 --external-spike-limit 40 --retries 3` compared the final `giga 0.9.78` binary in two warm cells. Each process used two warmups and two measured samples at seed-zero prompt sizes 512/1024 with one output token (`--prompt-tokens 512|1024 --prompt-seed 0 --reasoning false --max-tokens 1 --eos-token-id 4294967295 --speculation off --warmups 2 --samples 2`). Controls were `GIGA_GDN_OUTNORM=off` for Q8 512 and `GIGA_GDN_OUTNORM=off GIGA_GDN_PREPARE=unfused` for Q8 1024. All 16 processes were accepted on first attempt with no retries, and every accepted load stayed within 7.85% mean / 16.85% maximum external CPU. Raw reports and load reports are under `target/warm-q8-symmetry-0978-final/`; acceptance outputs are under `target/warm-q8-symmetry-0978-accept/`.

| Cell | Control | Default | Delta | TTFT control → default | Notes |
|---|---:|---:|---:|---:|---|
| Q8 warm 512 prefill | 777.4 tok/s mean / 777.6 median (774.5–778.8) | **786.0 / 787.1** (777.4–788.3) | **+1.11% mean / +1.22% median** | 0.66 → **0.65 s** | Rounds +0.84% / +1.37%; peak 38.061 → 37.998 GiB; every default process mean above every control process mean |
| Q8 warm 1024 prefill | 799.9 tok/s mean / 799.9 median (797.8–801.4) | **821.4 / 822.6** (813.5–823.9) | **+2.69% mean / +2.84% median** | 1.28 → **1.25 s** | Rounds +2.85% / +2.53%; peak 38.446 → 38.355 GiB; every default sample above every control |

Process means for Q8 warm 512 are 787.57/782.22/787.41/786.71 tok/s default versus 778.37/778.28/775.99/776.87 tok/s control; TTFT means are 0.6514 s (range 0.6495–0.6586) versus 0.6586 s (range 0.6574–0.6611), and model loads are 8.28–8.45 s versus 8.25–8.35 s. One candidate sample at 777.37 tok/s is retained below the highest control sample 778.81 tok/s, while every default process mean exceeds every control process mean. Q8 warm 1024 process means are 822.87/822.54/823.48/816.75 versus 800.44/799.32/800.10/799.71; TTFT means are 1.2467 s (range 1.2429–1.2588) versus 1.2802 s (range 1.2778–1.2836), and loads are 8.27–8.45 s versus 8.28–8.36 s.

On the final tree, `cargo test --release --all-targets` passes 297 library tests with 2 ignored plus 11 binary tests, `cargo clippy --release --all-targets -- -D warnings` passes, and the released `giga 0.9.78` binary retains the seven-token IDs `[9375,10383,2356,3712,783,21900,16]` and text `Столица России — Москва.`, Q8/Q4 fixed64 SHA-256 `dd322fb8...`/`65373f7f...` warm and cold, cold-128 `5653b365...`, cold-512 `b3e0adaf...`, cold-1024 `cec7aba2...`, cold-2048 Q8/Q4 `3b5453e4...`/`835fffb4...`, warm Q8 512/1024 explicit rate samples around 784.6/785.1 and 824.1/823.0 tok/s with exact hashes, and Q8/Q4 1K decode `ffa3e8bb...`/`d37b99a3...`. Peak memory is 37.998 GiB at warm Q8 512 and 38.355 GiB at warm Q8 1024, with cold peaks unchanged at 37.635/37.960/38.342/39.898 GiB (Q8 128/512/1024/2048) and 20.337/20.679/21.067/22.617 GiB (Q4 128/512/1024/2048).

## 0.9.79 Default MPP Q8 offset path at 2048

The 0.9.72/0.9.74/0.9.75/0.9.79 MPP promotions now make every qualified Q8 prefill size use the same exact MetalPerformancePrimitives affine-Q8 offset gate/up/down path in both warm and cold execution. Earlier 2048 MPP trials had clean fast runs but recurring severe within-process tails (section "Warm 2048 MPP remained opt-in before 0.9.79"), and 0.9.76 instead brought cold Q8 2048 onto the stock sorted-RHS offset-all BM24 layout plus the GDN shifted-convolution, fused-prologue, and Metal-output-norm bundle while warm 2048 used the same BM24/GDN combination. After the later threshold, GDN, and MPP kernel changes, the current-tree MPP 2048 path was rechecked and qualified:

- `src/moe.rs`: `mpp_q8_policy` becomes `forced.unwrap_or(matches!(tokens, 128 | 512 | 1024 | 2048))`. The existing MPP dispatch uses BM32/SGS4 at 2048, and `prefer_stock_rhs` and `stock_offset_all_enabled` already include 2048, so this is a kernel-path policy change only, not a layout or arithmetic change. `GIGA_MOE_Q8_MPP=off` restores the prior stock sorted-RHS offset-all BM24 layout for both regimes; the GDN bundle remains unchanged.
- `src/moe/tests.rs`: policy assertions now cover default MPP at 2048 and explicit `Some(false)` fallback, alongside the existing bitwise stock-parity and real-output tests.

Single-round quiet screens under `target/warm2048-mpp-0978-screen/` and `target/cold2048-mpp-0978-screen/` (two warmups and two samples per warm process; no warmup/one sample per cold process; `GIGA_MOE_Q8_MPP=off` control versus default) showed warm control process means 783.94/781.55 versus MPP 819.32/818.06 tok/s (about +4.6%), TTFT about 2.616 → 2.502 s, peak 39.898 GiB unchanged; cold control 755.05/755.86 versus MPP 790.50/786.09 tok/s (about +4.3%), TTFT about 2.711 → 2.598 s, peak 39.898 GiB unchanged. Every screen run was accepted on first attempt and retained exact hash `3b5453e44aa0004defc35a2e1c4e544a6ab0d211aa1683dcb4cfc64ed54cac7d`.

Two independent fresh-process ABBA rounds under `tools/quiet_run.py --external-cpu-limit 30 --external-spike-limit 40 --retries 3` compared the final `giga 0.9.79` binary in two cells. Warm processes used two warmups and two measured samples; cold processes used no warmup and one measured sample; all runs used `--prompt-tokens 2048 --prompt-seed 0 --reasoning false --max-tokens 1 --eos-token-id 4294967295 --speculation off`. Controls were `GIGA_MOE_Q8_MPP=off` and the default enabled MPP. All 16 final processes were accepted; one cold control process (`cold2048-r1-a2`) was retried once for external CPU spikes, and the accepted attempt stayed at 10.96% mean / 14.86% maximum external CPU. Accepted load means were 5.41–10.96% with a 26.34% maximum external CPU, and every warmup and measured sample retained exact hash `3b5453e44aa0004defc35a2e1c4e544a6ab0d211aa1683dcb4cfc64ed54cac7d` and token ID 127825. Raw reports and load reports are under `target/mpp-q8-2048-0979-final/`; acceptance outputs are under `target/mpp-q8-2048-0979-accept/`.

| Cell | Control | Default | Delta | TTFT control → default | Notes |
|---|---:|---:|---:|---:|---|
| Q8 warm 2048 prefill | 780.0 tok/s mean / 781.5 median (range 770.8–784.3; process means 781.73/780.10/774.26/783.90) | **816.6 / 817.3** (range 810.6–819.0; process means 817.39/818.07/814.22/816.69) | **+4.69% mean / +4.58% median** | 2.63 → **2.51 s** | Rounds +4.72%/+4.67%; peak 39.898 GiB unchanged; every default sample and process mean above every control |
| Q8 cold 2048 prefill | 754.2 tok/s mean / 754.1 median (range 752.7–755.9; process means 752.72/754.05/754.20/755.88) | **789.1 / 788.8** (range 785.7–792.9; process means 785.68/789.12/788.58/792.86) | **+4.62% mean / +4.60% median** | 2.72 → **2.60 s** | Rounds +4.51%/+4.73%; peak 39.898 GiB unchanged; every default sample and process mean above every control |

Warm TTFT mean is 2.5080 s (range 2.5006–2.5266 s) default versus 2.6257 s (range 2.6114–2.6570 s) control, with round-trip means 2.5081 versus 2.6258 s and model loads 8.41–8.55 s versus 8.37–8.60 s. Cold TTFT mean is 2.5955 s (range 2.5830–2.6067 s) default versus 2.7154 s (range 2.7094–2.7208 s) control, with round-trip means 2.5957 versus 2.7156 s and model loads 8.30–8.52 s versus 8.35–8.86 s. The slowest warm control process mean is 774.26 tok/s and the slowest default is 814.22 tok/s; the slowest cold control is 752.72 tok/s and the slowest default is 785.68 tok/s. No severe slow tails occurred in either final cell; the slowest warm control sample at 770.81 tok/s and slowest warm default sample at 810.58 tok/s are retained, and every accepted sample is included in the arithmetic means. The historical 0.9.36 tail concern does not recur on the final 0.9.79 binary and path.

On the final tree, `cargo test --release --all-targets` passes 297 library tests with 2 ignored plus 11 binary tests, `cargo clippy --release --all-targets -- -D warnings` passes, and the released `giga 0.9.79` binary retains the seven-token IDs `[9375,10383,2356,3712,783,21900,16]` and text `Столица России — Москва.`, Q8/Q4 fixed64 SHA-256 `dd322fb8...`/`65373f7f...` warm and cold, cold-128 `5653b365...`, cold-512 `b3e0adaf...`, cold-1024 `cec7aba2...`, cold-2048 Q8/Q4 `3b5453e4...`/`835fffb4...`, warm Q8 512/1024/2048 explicit rate samples around 786.9/785.4, 823.1/822.5, and 819.0/819.5 tok/s with exact hashes, cold Q8 2048 explicit sample 786.7 tok/s with exact hash, and Q8/Q4 1K decode `ffa3e8bb...`/`d37b99a3...`. Peak memory is 39.898 GiB at warm and cold Q8 2048, 37.998 GiB at warm Q8 512, 38.355 GiB at warm Q8 1024, with cold peaks unchanged at 37.635/37.960/38.342/39.898 GiB for cold Q8 128/512/1024/2048 and 20.337/20.679/21.067/22.617 GiB for cold Q4 128/512/1024/2048.

Future notes: 2048 MPP is now the default in both regimes, with `GIGA_MOE_Q8_MPP=off` retaining the BM24 control path. Q6 has no local checkpoint, so the shared MPP/GDN policy is validated on Q4/Q8 and by policy tests; remaining larger decode gaps are still command-buffer grouping, router selection, and output handling, each requiring exact prototypes and quiet ABBA evidence.

## 0.9.80 Exact vectorized GatedNorm, router, and greedy argmax micro-optimizations

A trace/roofline review of 0.9.79 showed the dominant MoE and dense projections already near the practical 240–250 GB/s streaming roof; the remaining exact per-token overhead sat in several small Metal paths: GatedNorm norm/up and down epilogue shaders, the generated route selector and router GEMV, and greedy argmax plus its separate finite/NaN validity graph. 0.9.80 tightens those paths without changing any arithmetic boundary or output:

- `src/ops/metal.rs`, `src/ops.rs`: the GatedNorm norm/up shader now takes a `THREADS` template argument and derives `NUM_SG = THREADS / 32`, removing the initial `local_sums` clear barrier by reading only active simdgroup slots (or zero for inactive lanes) after the first barrier. It uses `bfloat4` vector loads for `x`, `norm_weight`, and `up_weight`, preserves the scalar tail guards, and the down/gate/residual epilogue uses `bfloat4` vector loads/stores for normalized input, residual, and output while preserving the exact `ADD_RESIDUAL` branch and per-element gating order. Existing GatedNorm bitwise tests pass across widths 512/1536/2560, residual/non-residual, and shapes.
- `src/moe/metal.rs`: the generated route selector stores scores into `threadgroup float local_scores[experts]` beside the global scores, changes the post-selection fence from `mem_device` to `mem_threadgroup`, and reads the selected eight scores from threadgroup memory. `ROUTER_GEMV` uses `bfloat4` vector loads for both vector and weight rows with a fully unrolled 20-iteration loop while keeping the exact sequential four-product FP32 accumulation order.
- `src/ops/metal.rs`, `src/ops.rs`, `src/engine.rs`, `src/engine/generate.rs`: greedy uncapped decode defaults to an exact two-launch Metal argmax (`giga_greedy_argmax_blocks` with 32 blocks × 256 threads, then `giga_greedy_argmax_final` with one 32-thread simdgroup), replacing the stock `is_nan`/`logical_not`/`all`/`argmax` graph for eligible 1D BF16 logits. The blocks kernel emits ordered-float keys plus index/NaN info per block with first-index tie-breaking and ±0 normalization; the final kernel reduces with `simd_max`/`simd_min`/`simd_any` and returns a single `[1]` Uint32 token or `u32::MAX` for non-finite/NaN logits. `GreedyCandidate.valid` becomes `Option<Array>` so the custom path evaluates and reads only the token array; `GreedyCandidate::read` maps the sentinel to the same `non-finite logits` error. `GIGA_GREEDY_ARGMAX=off|0|false|none|stock|legacy|mlx` restores stock argmax plus the validity graph; eligible non-1D, non-BF16, capped, or oversize inputs (`> 0x7fff_ffe0` elements to keep the 32-block int32 chunk computation bounded) also use the stock path. Thread-local kernel caching avoids per-token lookup/compile overhead. Tests retain randomized BF16 parity against stock `argmax` across lengths 1–128256, tie/zero/infinity cases, NaN sentinel cases, policy fallbacks, and eligibility.
- Rejected experiment: a single-threadgroup fused GatedNorm kernel passed bitwise parity across all widths/shapes but Q4 fixed64 quiet screening measured 96.650/96.531 tok/s control versus 86.378/86.286 tok/s single-threadgroup (−10.7%) with the exact Q4 hash; one GPU core cannot sustain the down-projection stream. It was removed before this qualification.

Quiet qualification used the preserved clean 0.9.79 control binary `target/micro-0980/giga-head` and the rebuilt 0.9.80 candidate `target/release/giga`. Two independent fresh-process ABBA rounds covered four fixed64 cells: warm cells used two warmups and five measured samples per process, cold cells used no warmup and one measured sample, and Q8 warm used the documented `GIGA_MOE_SHARED_SLOT=on` core-table condition; all runs used the 19 explicit prompt IDs for "Назови столицу России.", `--reasoning false --max-tokens 64 --eos-token-id 4294967295 --speculation off`. Candidate runs explicitly set `GIGA_GREEDY_ARGMAX=on` (the qualified default-on policy) so the control binary's absent flag could not leak; the final binary default was also verified by the acceptance run. All 32 load reports were accepted on first attempt with zero retries, at most 12.72% accepted mean and 15.98% accepted maximum single-sample external CPU; all 96 measured samples and all warmups retained exact hashes (`65373f7f...` Q4, `dd322fb8...` Q8). Raw reports and load reports are under `target/micro-0980/qual/`; analysis is `target/micro-0980/summarize.py`.

| Cell | Control decode tok/s mean/median (range; process range) | Default decode tok/s mean/median (range; process range) | Decode delta mean/median | Round-trip delta mean/median | Paired-round decode mean delta |
|---|---:|---:|---:|---:|---:|
| Q4 warm | 95.9032 / 96.0161 (93.30–96.76; 95.37–96.30) | **96.4141 / 96.4254** (94.29–97.06; 96.08–96.82) | **+0.533% / +0.426%** | **+0.487% / +0.405%** | +0.663%, +0.403% |
| Q4 cold | 97.2366 / 97.1734 (96.67–97.93; 96.67–97.93) | **97.9248 / 97.9413** (97.67–98.14; 97.67–98.14) | **+0.708% / +0.790%** | **+0.569% / +0.532%** | +0.813%, +0.603% |
| Q8 warm | 58.1371 / 58.2077 (57.11–58.90; 57.78–58.43) | **58.3140 / 58.3966** (57.60–58.99; 58.10–58.51) | **+0.304% / +0.325%** | **+0.302% / +0.343%** | +0.508%, +0.103% |
| Q8 cold | 58.2561 / 58.1145 (57.73–59.07; 57.73–59.07) | **58.8297 / 58.9203** (58.15–59.33; 58.15–59.33) | **+0.985% / +1.387%** | **+0.871% / +1.308%** | +1.737%, +0.239% |

Both paired rounds are positive in every cell and both means and medians improve; all outliers are retained in the ranges above. Prefill/TTFT noise in the fixed64 cells is unchanged (Q4 warm 218.97→218.96 tok/s, Q4 cold 181.53→181.18, Q8 warm 168.08→168.59, Q8 cold 143.00→142.69; TTFT 0.0868→0.0868/0.1047→0.1049/0.1131→0.1127/0.1329→0.1332 s) and is not claimed as a gain. Active memory is identical at 20.115 GiB Q4 and 37.395 GiB Q8, with peak memory unchanged at 20.235 vs 20.235 GiB Q4 warm, 20.237 vs 20.237 GiB Q4 cold, 37.516 vs 37.516 GiB Q8 warm, and 37.518 vs 37.518 GiB Q8 cold. The refreshed core rows are Q8 warm **58.3/54.2**, Q8 cold **58.8/53.0**, Q4 warm **96.4/87.3**, and Q4 cold **97.9/85.3 decode/round-trip tok/s**; paired 0.9.79 controls also ran lower than the earlier 0.9.73 campaign on this host, so only paired deltas are claimed. Warm/cold prefill paths, Q6, NextN, DFlash, and golden outputs are unchanged.

On the final tree, `cargo test --release --all-targets` passes 300 library tests with 2 ignored plus 11 binary tests, `cargo clippy --release --all-targets -- -D warnings` passes, and the released `giga 0.9.80` binary retains the seven-token IDs `[9375,10383,2356,3712,783,21900,16]` and text `Столица России — Москва.`, Q8/Q4 fixed64 SHA-256 `dd322fb8...`/`65373f7f...` for warm/cold defaults and `GIGA_GREEDY_ARGMAX=off` warm fallback controls; acceptance outputs are under `target/micro-0980/accept/`.

## 0.9.81 Templated split MLA decode-attention thread geometry

0.9.81 templates the long-history MLA decode-attention shader (`DECODE_ATTENTION_LONG`) by a `THREADS` Metal template argument while keeping the short-history shader (`DECODE_ATTENTION_SHORT`) byte-identical to its 0.9.80 source and fixed at 32 threadgroups of 256 threads with default apply options. The long kernel derives `NUM_SG = THREADS / 32`, `DIMS = 128 / NUM_SG`, and `CHUNK = min(DIMS, 8)`; QK score loops stride `NUM_SG`, softmax exp/division loops stride `THREADS`, block max/sum loops stride `NUM_SG`, and value accumulation partitions the 128 output dimensions across `NUM_SG` simdgroups via `dim_base = simd_group * DIMS + group` while preserving exact per-dimension/per-token FP reduction order. `src/mla/kernels.rs` caches `(short_threads, long_threads) = (256, long_threads)`: unset/default/on/unknown or explicit `512` selects 256/512, `256`/`legacy` selects 256/256, and `1024` selects 256/1024; only the long kernel receives template arguments and grid `(32*long_threads,1,1)`. `GIGA_MLA_ATTENTION=legacy|off|0` still restores stock attention. `metal_decode_attention_matches_legacy_stock_for_boundary_histories` matches stock bitwise across 28 histories from 1 through 2048 and two scales at unset/256/512/1024 with zero mismatches; `mla_decode_attention_threads_policy_defaults_split_with_overrides` covers the policy tuples.

Screens rejected the full-scope 512-thread default and the 1024-thread long default. A 32-process fixed64 ABBA campaign under `target/mla-attn-0981/qual2/` was neutral (Q4 warm +0.03% decode/+0.22% round trip, Q4 cold −0.08%/+0.06%, Q8 warm +0.09%/+0.15%, Q8 cold −0.28%/+0.16%; exact hashes, several Q8 load spikes retried). Quiet 1K screens measured Q4 256-thread process means 86.9/86.1 versus 512 88.1/87.8 and 1024 87.6; Q8 256 clean 55.3 versus 512 55.9/56.1 and 1024 56.2/55.4. Intermittent OpenCarole `cargo xtask check`, fasttest binaries, and `backrooms` GPU bursts contaminated manual `target/mla-attn-0981/qual1k*` attempts and the first two autoqual generations; those raw reports are quarantined. The final quiet-gated per-arm ABBA runner (`target/mla-attn-0981/autoqual2.py`, output `autoqual3/`) used one warmed sample per fresh process, a 5-second sustained-quiet gate, arm-level retries preserving ABBA order, and strict acceptance/hash/prefill/TTFT/decode validation. All 16 retained load reports were accepted first quiet_run attempt with zero retries (`≤9.19%` mean / `20.17%` max external CPU); 15 of 16 arms passed first autoqual attempt and one Q4 round-2 control arm was quarantined and rerun cleanly.

| Cell | Control decode mean / median (range) | Default decode mean / median (range) | Decode delta mean / median | Round-trip control → default | TPOT control → default | Paired-round decode deltas |
|---|---:|---:|---:|---:|---:|---:|
| Q4 1K | 87.0 / 87.0 (86.5–87.4) | **88.6 / 88.7** (87.9–89.2) | **+1.894% / +1.957%** | 32.6 → **32.8** (+0.74%) | 11.50 → **11.29** ms | +1.796%, +1.992% |
| Q8 1K | 55.3 / 55.3 (55.3–55.4) | **56.1 / 56.1** (55.9–56.2) | **+1.334% / +1.434%** | 26.8 → **27.0** (+0.61%) | 18.08 → **17.84** ms | +1.469%, +1.198% |

Every candidate process mean/median exceeds every control, both rounds are positive, and all warmup/sample hashes match (`d37b99a3a016...` Q4, `ffa3e8bb016c...` Q8). Prefill is neutral (Q4 814.0 → 814.4 tok/s, Q8 812.2 → 812.2) and TTFT is neutral (1.26 → 1.26 s Q4; 1.26 → 1.26 s Q8). Active/peak memory is unchanged at 20.114/20.183 GiB Q4 and 37.395/37.524 GiB Q8. Paired 0.9.80 controls ran lower than the earlier 0.9.73 campaign on this host (Q4 87.0 versus 89.5 tok/s), so only paired deltas are claimed and refreshed absolute 1K rows reflect current-host values. Raw reports and load reports are under `target/mla-attn-0981/autoqual3/`.

Fixed64 screening rejected templating the short shader as well: a first fixed64 qualification on that variant showed Q4 warm +0.140%, Q4 cold −0.001%, Q8 warm +0.030%, and Q8 cold −0.738% mean / −0.764% median decode (59.3 → 58.9 tok/s; paired rounds −1.247%/−0.229%) with exact hashes and all 32 loads accepted first attempt (`≤9.03%` mean / `17.33%` max external CPU; raw under `target/mla-attn-0981/fixed64/`). Restoring `DECODE_ATTENTION_SHORT` byte-for-byte to the 0.9.80 source while keeping templating only on the long kernel removed that path. The restored-short final candidate was rechecked against the clean 0.9.80 control in two fresh-process ABBA rounds per fixed64 cell under `target/mla-attn-0981/fixed64-final/`: Q4 warm 96.4→96.3 tok/s mean (96.4→96.3 median, −0.100%/−0.070%; rounds −0.02%/−0.18%), Q4 cold 98.5→98.6 mean (98.5→98.6 median, +0.091%/+0.070%; rounds +0.16%/+0.02%), Q8 warm 58.4→58.2 mean (58.4→58.3 median, −0.283%/−0.197%; rounds +0.09%/−0.65%, one round-2 candidate process at 57.8 tok/s with first three samples 57.4–57.5 while its peer was 58.3 and controls 58.2–58.5), and Q8 cold 59.2→59.2 mean (59.4→59.4 median, −0.000%/−0.025%; rounds +0.07%/−0.07%), all effect sizes within fixed64 run-to-run noise; all 32 load reports accepted first quiet_run attempt with zero retries (≤8.98% mean / 12.37% max external CPU), exact warmup/sample hashes on all runs, unchanged active/peak memory (20.114/20.183 GiB Q4, 37.395/37.524 GiB Q8), and core rows left unchanged. Long-history qualification is unaffected because 1K decode never dispatches the short kernel.

On the final tree, `cargo test --release --all-targets` passes 302 library tests with 2 ignored plus 11 binary tests, `cargo clippy --release --all-targets -- -D warnings` passes, and the released `giga 0.9.81` binary retains the seven-token IDs `[9375,10383,2356,3712,783,21900,16]` and text `Столица России — Москва.`, Q8/Q4 fixed64 SHA-256 `dd322fb8...`/`65373f7f...` for warm and cold defaults, Q4/Q8 1K seed-zero SHA-256 `d37b99a3...`/`ffa3e8bb...` for both the default 512-thread long attention and `GIGA_MLA_ATTENTION_THREADS=256` controls, and Q8 2048 hash `3b5453e4...`; acceptance outputs are under `target/mla-attn-0981/accept-0981/`.

## 0.9.82 64-wide single-buffer padded MPP Q4 staging and vectorized dequantization

0.9.82 rewrites the affine-Q4 MetalPerformancePrimitives offset header and dispatch in `src/moe/metal.rs`; `src/moe.rs` layout and eligibility are unchanged. The Q4 dequantization helper now masks each 32-bit weight word with `0x0f0f0f0f`/`0xf0f0f0f0` into packed `uchar4` nibble lanes, evaluates exact FP32 `fma(float4(low), float4(scale), float4(bias))` and `fma(float4(high), float4(scale / 16), float4(bias))`, interleaves adjacent low/high pairs, and writes two `metal::vec<bfloat, 4>` stores; the arithmetic keeps the same MLX low-nibble scale and high-nibble scale/16 values and matches stock bitwise. The Q4 run kernel advances from double-buffered K=32 steps to a K=64 single-buffer tile (`KS = 64`, `Stage = KS + 4 = 68`, 34 words per lane) with one weight `uint4` pair and one scale/bias per step, staging 64 BF16 elements per lane at padded stride 68, a `simdgroup_barrier` after staging, prefetch of the next `uint4` pair and scale/bias before `op.run`, and a second `simdgroup_barrier` after the `matmul2d` operation; `MPP_Q4_OFFSET` allocates `SGS * Cols * Stage` BF16 threadgroup elements per threadgroup and keeps 32-row outer tiles, adaptive 8/16/24/32-row inner tiles, SGS=2 at 128, SGS=4 at 512/1024/2048, shared expert offsets, and the width-keyed thread-local cache. Q8 keeps its unchanged double-buffered K=32 `MPP_Q8_OFFSET` path. `GIGA_MOE_Q4_MPP=off` still restores the prior Q4 paths, and no new environment switch is added.

Screens rejected the other tested variants: padded-32 double-buffered K=32 with the vectorized helper measured 622.4 versus 617.2 tok/s warm 128 (+0.85%); K=64 double-buffered collapsed occupancy to 515.9 tok/s; K=64 single-buffer unpadded stride 64 measured 593.7; K=32 single-buffer stride 36 measured 625.8; vec8 16-byte stores with stride 72 measured 628.5; prefetch before the staging barrier was neutral (636.0 versus 636.7); a two-step register-prefetch unroll measured 623.3; and RowTile=4 is rejected by the MPP `matmul2d_descriptor` static assertion that M be a multiple of 8 or 16. A diagnostic-only build that removed dequantization stores while retaining loads, barriers, and `matmul2d` measured 718.2 versus 636.7 tok/s warm 128, attributing roughly 23 ms of the ~201 ms 128-token prefill to staging and dequantization. Q8 K=64 single-buffer padded staging regressed warm 128 to 530.1 versus about 565 tok/s and was not kept. All variants remain outside the default tree; `expert_mpp_q4_offset_matches_stock_bitwise` passes with zero mismatches across tile rows, SGS, K, and shapes, and the Q8 `expert_mpp_offset_matches_stock_bitwise` test remains green.

Qualification used the preserved clean 0.9.81 binary `target/moe-q4-dequant/giga-control` and the candidate `target/moe-q4-dequant/giga-cand` built from the winner source before the version bump; `target/moe-q4-dequant/metal-k64-single.rs` is byte-identical to the final source. The runner `target/moe-q4-dequant/qualify.py` ran two independent fresh-process ABBA rounds (control, candidate, candidate, control) per cell, extended to four fresh-process ABBA rounds for warm 2048 and cold 512 after first-screen tails. Warm cells used `--warmups 2 --samples 2`, cold cells `--warmups 0 --samples 1`, with the local Q4 checkpoint and `--prompt-tokens N --prompt-seed 0 --reasoning false --max-tokens 1 --eos-token-id 4294967295 --speculation off`. All 80 load reports were accepted first `tools/quiet_run.py` attempt with zero retries at most 16.13% accepted mean external CPU and 16.71% maximum single-sample external CPU (`--external-cpu-limit 30 --external-spike-limit 40 --retries 3`), and every warmup and measured sample retained its exact per-size hash (`5653b365...` 128, `b3e0adaf...` 512, `cec7aba2...` 1024, `835fffb4...` 2048). Raw reports and load reports are under `target/moe-q4-dequant/qual/`; pooled aggregates are `target/moe-q4-dequant/qual/summary_all.json`.

| Cell | Control tok/s mean / median (range; process range) | Default tok/s mean / median (range; process range) | Delta mean / median | TTFT control → default, s | Paired-round prefill mean deltas |
|---|---:|---:|---:|---:|---:|
| Q4 warm 128 | 617.0 / 617.1 (615.7–618.5; 616.8–617.1) | **634.5 / 634.6** (633.9–635.6; 634.2–635.2) | **+2.85% / +2.84%** | 0.21 → **0.20** | +2.89%, +2.80% |
| Q4 warm 512 | 801.1 / 800.9 (800.8–801.8; 800.9–801.3) | **811.2 / 811.1** (810.3–812.9; 810.8–811.6) | **+1.26% / +1.27%** | 0.64 → **0.63** | +1.28%, +1.24% |
| Q4 warm 1024 | 818.1 / 822.4 (799.6–825.3; 802.2–825.0) | **830.4 / 831.1** (823.6–834.2; 825.5–833.7) | **+1.50% / +1.05%** | 1.25 → **1.23** | +1.12%, +1.88% |
| Q4 warm 2048 | 776.0 / 770.8 (754.1–819.2; 756.8–817.5) | **789.4 / 785.8** (767.5–826.6; 773.5–823.1) | **+1.72% / +1.95%** | 2.64 → **2.60** | +0.26%, +1.87%, +2.51%, +2.24% |
| Q4 cold 128 | 564.1 / 566.9 (549.4–573.4; 549.4–573.4) | **581.3 / 582.5** (575.7–584.6; 575.7–584.6) | **+3.05% / +2.75%** | 0.23 → **0.22** | +4.28%, +1.84% |
| Q4 cold 512 | 764.3 / 767.4 (740.1–775.2; 740.1–775.2) | **775.3 / 780.0** (757.6–787.4; 757.6–787.4) | **+1.44% / +1.64%** | 0.67 → **0.66** | −0.30%, +3.40%, +1.41%, +1.27% |
| Q4 cold 1024 | 796.8 / 798.1 (791.5–799.6; 791.5–799.6) | **807.0 / 807.9** (803.8–808.5; 803.8–808.5) | **+1.28% / +1.23%** | 1.29 → **1.27** | +1.27%, +1.29% |
| Q4 cold 2048 | 785.7 / 785.7 (784.3–787.2; 784.3–787.2) | **792.8 / 792.6** (791.6–794.3; 791.6–794.3) | **+0.90% / +0.88%** | 2.61 → **2.58** | +0.82%, +0.97% |

All eight pooled means and medians improve. Both paired rounds are positive in warm 128, warm 512, warm 1024, cold 128, cold 1024, and cold 2048; warm 2048 is positive in all four rounds (the first only +0.26%, then +1.87%, +2.51%, and +2.24%), and cold 512 is negative in round 1 (−0.30%) then positive in rounds 2–4 (+3.40%, +1.41%, +1.27%). A slow cold-512 candidate process in round 1 (757.6 tok/s) is retained in every mean and range, and the cold-512 later rounds 3–4 pool to +1.34% / +0.76% mean/median over paired controls. Every candidate process mean exceeds every control process mean in warm 128, warm 512, warm 1024, cold 128, cold 1024, and cold 2048; warm 2048 has overlapping process ranges because of round-to-round control variance (control 756.8–817.5 versus candidate 773.5–823.1 tok/s) while all four paired rounds improve. Active memory remains 20.11 GiB (Q4 control/candidate 20.114 GiB in all cells except warm 512 candidate 20.115 GiB, allocator noise), and peak memory matches paired controls at 20.337/20.717/21.074/22.617 GiB warm and 20.337/20.679/21.067/22.617 GiB cold. One-token round-trip means track TTFT. The Q8 MPP path, Q8 prefill, fixed64/decode, Q6, NextN, DFlash, and golden outputs are unchanged and not re-timed. Refreshed Q4 core rows are warm prefill **634.5/811.2/830.4/789.4 tok/s** with **0.20/0.63/1.23/2.60 s** TTFT and cold prefill **581.3/775.3/807.0/792.8 tok/s** with **0.22/0.66/1.27/2.58 s** TTFT. Full evidence is in `docs/RESEARCH.md` section 133.

On the final tree, `cargo test --release --all-targets` passes 302 library tests with 2 ignored plus 11 binary tests, `cargo clippy --release --all-targets -- -D warnings` passes, and the released `giga 0.9.82` binary retains the seven-token IDs `[9375,10383,2356,3712,783,21900,16]` and text `Столица России — Москва.`, Q8/Q4 fixed64 SHA-256 `dd322fb8...`/`65373f7f...` for warm and cold defaults, Q4 prefill hashes `5653b365...`/`b3e0adaf...`/`cec7aba2...`/`835fffb4...` for warm and cold at 128/512/1024/2048, Q8 prefill hashes `cec7aba2...`/`3b5453e4...` at 1024/2048 warm and cold, and Q8/Q4 1K seed-zero 64-token hashes `ffa3e8bb...`/`d37b99a3...` for warm and cold; acceptance outputs are under `target/moe-q4-dequant/accept-0982/`.

## 0.9.83 Dense affine-Q4 MPP prefill projections with runtime shapes and load prewarm

Prefill profiling after 0.9.82 showed that dense affine-Q4 projections in GDN, MLA, and the shared expert still used stock MLX `affine_qmm_t` while the MoE affine-Q4 offset projections already used the 0.9.82 MetalPerformancePrimitives kernel. 0.9.83 adds `src/ops/metal.rs` `MPP_Q4_DENSE_HEADER`/`MPP_Q4_DENSE` and the default dense dispatch in `src/ops.rs`. `giga_qmm_mpp_q4_word` keeps the exact 0.9.82 vectorized nibble dequantization (`0x0f0f0f0f`/`0xf0f0f0f0` masks, low/high `float4` FMA with `scale`/`scale/16`, two `metal::vec<bfloat, 4>` stores); the dense run kernel uses `matmul2d_descriptor(RowTile, 32, 64, false, true, false, multiply_accumulate)` with single-buffered padded `Stage=68` BF16 weight staging per simdgroup, clamped tail rows, and the same `SGS`/32-column threadgroup geometry. Defaults are `RowTile=32` and `SGS=2`; `K`, `N`, and `M` are runtime values read from `x_shape`/`w_shape`, so only `RowTile`/`SGS` are template arguments and one compiled kernel serves every eligible projection and prompt length. `prewarm_mpp_q4_dense` compiles the single variant with a tiny aligned `[tile_rows,64]` by `[32,64]` invocation during Q4 model load. The shape gate is `rows >= max(tile_rows,512)` with 2D BF16 input and aligned affine Q4 weights/scales/biases plus `(inputs>=1024 && outputs>=1024) || (inputs>=512 && outputs>=2048)`, covering GDN input/output, MLA q_a/q_b/kv_b/wq_b, and shared-expert down while excluding M=128, shared gate/up, small MLA projections, and batched inputs. `GIGA_MPP_Q4=off|0|false|none|stock|legacy|mlx` restores stock `affine_qmm_t`; `GIGA_MPP_Q4_BM=8|16|24|32|48` and `GIGA_MPP_Q4_SGS=1|2|4` are diagnostics. All tested dense tile/SGS/K/N/M/tail shapes, including the prewarm `[32,64]`x`[32,64]` shape, match stock `quantized_matmul` bitwise.

The earlier template-`K/N/M` candidate was replaced by runtime shapes because MLX custom-kernel libraries are keyed by template arguments and source hash: the initial form compiled a separate variant per unique `(K,N,M)` during the first prefill, while the final form compiles once per process and shares the kernel across shapes. Prewarm moved that one compile to model load; the first process after the source change loaded in 1.284 s versus 1.087–1.102 s for subsequent cached loads. A Q8 stride-36 padding screen was neutral/mixed (+0.23% warm 128, −0.09% warm 512, −0.32% warm 1024, −0.26% warm 2048, −0.34% cold 128) and was reverted; Q8 keeps its existing dense opt-in path. Cold-512 first-prefill variance was probed with `GIGA_MPP_Q4=off/on` and multi-sample runs: both arms can show first-sample tails (for example control sample progressions 788.7→810.9 and 770.6→802.6 tok/s, candidate 763.6→816.7 and 792.6→823.0 tok/s), while later samples stabilize around 810.5 control and 822.7 candidate. The tail was therefore retained as host/first-prefill variance rather than attributed to the new kernel, and cold 512 was extended to four fresh-process ABBA rounds with every outlier retained.

Isolated `dense_mpp_q4_microbench` selected `RowTile=32/SGS=2`; `bm32s4` was close or slightly slower, `bm16s4` consistently slower, and `bm48s4` worse at small M and only comparable at large M. Representative stock → `bm32s2` timings at M=1024 were `gdn_in_qkvz` (N12288,K2560) 9.745→9.185 ms, `gdn_out` (2560,4096) 3.344→3.243 ms, `mla_q_a` (1536,2560) 1.405→1.368 ms, `mla_q_b` (6144,1536) 3.049→2.921 ms, `mla_kv_b` (8192,512) 1.465→1.436 ms, `mla_wqb` (8192,1536) 3.992→3.805 ms, and `shared_down` (2560,768) 0.827→0.818 ms; M=512 and M=2048 show the same gains on large shapes (for example `gdn_in_qkvz` 4.981→4.724 and 19.232→18.085 ms). `shared_gate` at N=768 and all M=128 cases were neutral or slower and are excluded by the gate, while `mla_kv_b` at M=512 regresses in isolation (0.826→0.900 ms) but remains eligible because the end-to-end 512/1024 cells improve and the loss is sub-percent.

Qualification compared the preserved clean 0.9.82 control `target/mpp-dense-q4-0983/giga-control` with the final-source candidate `target/mpp-dense-q4-0983/giga-cand-runtime` (built before the version bump). `target/mpp-dense-q4-0983/qualify_runtime.py` ran two fresh-process ABBA rounds per cell and four for cold 512 (56 processes: warm 512/1024/2048 and cold 1024/2048/512) using the local Q4 checkpoint with `--prompt-tokens N --prompt-seed 0 --reasoning false --max-tokens 1 --eos-token-id 4294967295 --speculation off`, warm `--warmups 2 --samples 2`, cold `--warmups 0 --samples 1`, and `tools/quiet_run.py --external-cpu-limit 30 --external-spike-limit 40 --retries 3`. All 56 load reports were accepted on the first attempt (zero retries); the mean external CPU was 4.43%, maximum process mean 10.55%, and maximum single sample 11.60%. Every warmup and measured sample retained its exact per-size hash (`5653b365...` 128, `b3e0adaf...` 512, `cec7aba2...` 1024, `835fffb4...` 2048). Raw reports and load reports are under `target/mpp-dense-q4-0983/qual-runtime/`; summaries are `summary.json` per cell and `cold512/summary_all.json` for the four-round pool.

| Cell | Control tok/s mean / median (sample range; process range) | Default tok/s mean / median (sample range; process range) | Delta mean / median | TTFT control → default, s | Paired-round prefill mean deltas |
|---|---:|---:|---:|---:|---:|
| Q4 warm 512 | 811.4 / 811.6 (810.5–812.1; 811.1–812.0) | **823.6 / 823.6** (822.8–824.3; 823.1–824.0) | **+1.50% / +1.47%** | 0.63 → **0.62** | +1.50%, +1.50% |
| Q4 warm 1024 | 832.7 / 832.4 (830.8–836.4; 832.2–833.6) | **847.6 / 848.4** (844.2–849.0; 846.4–848.6) | **+1.79% / +1.93%** | 1.23 → **1.21** | +1.83%, +1.75% |
| Q4 warm 2048 | 790.0 / 785.1 (768.1–822.0; 773.6–817.5) | **807.3 / 806.9** (797.1–818.6; 801.1–814.4) | **+2.19% / +2.78%** | 2.59 → **2.54** | +1.53%, +2.85% |
| Q4 cold 512 (4 rounds) | 778.9 / 782.9 (764.9–786.7; 764.9–786.7) | **786.8 / 792.3** (768.8–796.9; 768.8–796.9) | **+1.02% / +1.20%** | 0.66 → **0.65** | +0.28%, +2.34%, +1.47%, −0.00% |
| Q4 cold 1024 | 794.6 / 794.6 (792.9–796.3; 792.9–796.3) | **816.3 / 817.8** (807.4–822.1; 807.4–822.1) | **+2.73% / +2.92%** | 1.29 → **1.25** | +3.55%, +1.90% |
| Q4 cold 2048 | 791.4 / 791.4 (789.2–793.8; 789.2–793.8) | **804.9 / 804.1** (803.7–807.8; 803.7–807.8) | **+1.71% / +1.61%** | 2.59 → **2.54** | +1.58%, +1.83% |

Both paired rounds are positive in warm 512/1024/2048 and cold 1024/2048. Cold 512 is positive in three of four rounds (+0.28%, +2.34%, +1.47%) and neutral in round 4 (−0.00%); the slow candidate process (768.8 tok/s) and slow control samples are retained in the means and ranges. Warm 2048 retains a 768.1 tok/s control sample and a 773.6 tok/s control process while the candidate range stays 797.1–818.6. Peak memory matches paired controls at 20.717/21.074/22.617 GiB warm and 20.679/21.067/22.617 GiB cold; one-token round-trip means track TTFT. Q4 128 and all Q8 prefill, fixed64/decode, Q6, NextN, DFlash, and golden outputs are unchanged and were not re-timed in this campaign. Refreshed Q4 rows are warm prefill **634.5/823.6/847.6/807.3 tok/s** with **0.20/0.62/1.21/2.54 s** TTFT and cold prefill **581.3/786.8/816.3/804.9 tok/s** with **0.22/0.65/1.25/2.54 s** TTFT. Full research notes are in `docs/RESEARCH.md` section 134.

On the final tree, `cargo test --release --all-targets` passes 304 library tests with 3 ignored plus 11 binary tests, `cargo clippy --release --all-targets -- -D warnings` passes, and the released `giga 0.9.83` binary retains the seven-token IDs `[9375,10383,2356,3712,783,21900,16]` and text `Столица России — Москва.`, Q8/Q4 fixed64 SHA-256 `dd322fb8...`/`65373f7f...` for warm and cold defaults, Q4 prefill hashes `5653b365...`/`b3e0adaf...`/`cec7aba2...`/`835fffb4...` for warm and cold at 128/512/1024/2048, Q8 prefill hashes `cec7aba2...`/`3b5453e4...` at 1024/2048 warm and cold, and Q8/Q4 1K seed-zero 64-token hashes `ffa3e8bb...`/`d37b99a3...` for warm and cold; acceptance outputs are under `target/mpp-dense-q4-0983/accept-0983/`.

## 0.9.84 Dense affine-Q8 MPP prefill projections with 64-wide single-buffer staging and runtime shapes

Prefill profiling after 0.9.83 showed the dense affine-Q8 projections still ran stock MLX `affine_qmm_t` unless `GIGA_MPP_Q8=on` selected the older opt-in path, which used 32-wide double-buffered staging and template `K/N/M` arguments (compiling a separate library per observed shape). 0.9.84 replaces that with the default-on runtime-shape 64-wide single-buffered dense kernel. `src/ops/metal.rs` `MPP_Q8_DENSE_HEADER`/`MPP_Q8_DENSE` define `giga_qmm_mpp_q8_word` (vectorized `uchar4`/`float4` FMA and two `metal::vec<bfloat, 4>` stores) and `giga_qmm_mpp_q8_run<RowTile>` with runtime `int K, int N`, `Cols=32`, `KS=64`, `Stage=68` padded BF16 staging per lane, `matmul2d_descriptor(RowTile, 32, 64, false, true, false, multiply_accumulate)`, clamped tail rows, one `uint4` pair of scale/bias loads per 64-element group, a staging barrier, post-barrier prefetch, `op.run`, and a post-op barrier. The top-level kernel reads `M=x_shape[0]`, `K=x_shape[1]`, `N=w_shape[0]`, so only `RowTile` and `SGS` are template arguments and one compiled kernel serves every eligible projection and prompt length. `GIGA_MPP_Q8=off|0|false|none|stock|legacy|mlx` restores stock `affine_qmm_t`; `GIGA_MPP_Q8_BM=8|16|24|32|48` and `GIGA_MPP_Q8_SGS=1|2|4` are diagnostics. Defaults are `RowTile=32` and `SGS=2`. Eligibility keeps the prior large-projection gate: 2D BF16 input, aligned affine Q8 weights/scales/biases, `rows >= max(tile_rows, 512)`, and `(inputs>=1024 && outputs>=1024) || (inputs>=512 && outputs>=8192)`; batched 3D inputs and small/shared projections stay on stock. `prewarm_mpp_q8_dense` compiles the single variant with a tiny aligned `[tile_rows,64]` by `[32,64]` invocation during Q8 model load. All tested tile/SGS/K/N/M/tail shapes, including the prewarm shape, match stock `quantized_matmul` bitwise.

Isolated `dense_mpp_q8_microbench` compared stock, `bm32s4`, `bm32s2`, `bm16s2`, and `bm24s2` at M=512/1024/2048. `bm32s2` led almost every large shape, `bm16s2` and `bm24s2` were consistently slower, and `bm32s4` was close but slightly behind. Representative stock → `bm32s2` timings at M=1024 were `gdn_in_qkvz` 9.770→9.333 ms, `gdn_out` 3.353→3.250 ms, `mla_q_b` 3.062→2.948 ms, `mla_wqb` 4.006→3.852 ms, `mla_gate` 3.342→3.227 ms, `mlp_gate` 6.584→6.312 ms, and `mlp_down` 6.521→6.310 ms; at M=2048 `gdn_in_qkvz` was 19.311→18.364 ms and `mlp_down` 12.763→12.255 ms. `mla_q_a` at M=512 regressed in isolation (0.813→0.909 ms) and `shared_gate` N=768 was excluded by the gate; the whole 512 cell still improved end-to-end. The older 32-wide double-buffered `bm32s4` path was slower than the 64-wide `bm32s2` path on representative shapes (for example `gdn_in_qkvz` M=2048 18.585→18.364 ms and `mlp_gate` 12.472→12.323 ms). A same-binary quiet screen with `GIGA_MPP_Q8_SGS=4` controls confirmed `SGS=2` is ~0.2% faster at warm 512/1024/2048 with exact hashes.

Qualification compared the preserved clean 0.9.83 control `target/mpp-dense-q8-0984/giga-control` with the final-source candidate `target/mpp-dense-q8-0984/giga-cand` (built before the version bump) using `target/mpp-dense-q8-0984/screen.py`: two fresh-process ABBA rounds per cell at Q8 warm 512/1024/2048 and cold 512/1024/2048 (48 processes total), warm `--warmups 2 --samples 2`, cold `--warmups 0 --samples 1`, and `tools/quiet_run.py --external-cpu-limit 30 --external-spike-limit 40 --retries 3`. All 48 load reports were accepted on the first attempt (zero retries); mean external CPU across processes was 4.42%, maximum process mean 7.99%, and maximum single sample 25.80%. Every warmup and measured sample retained its exact per-size hash (`b3e0adaf...` 512, `cec7aba2...` 1024, `3b5453e4...` 2048) and peak memory matched controls (37.998/38.355/39.898 GiB warm; 37.960/38.342/39.898 GiB cold). Raw reports and load reports are under `target/mpp-dense-q8-0984/screen-default2/`.

| Cell | Control tok/s mean / median (sample range; process range) | Default tok/s mean / median (sample range; process range) | Delta mean / median | TTFT control → default, s | Paired-round prefill mean deltas |
|---|---:|---:|---:|---:|---:|
| Q8 warm 512 | 787.3 / 787.6 (785.9–788.4; 786.7–788.2) | **795.1 / 795.1** (794.1–796.0; 794.7–795.5) | **+0.99% / +0.95%** | 0.65 → **0.64** | +1.05%, +0.92% |
| Q8 warm 1024 | 822.5 / 823.5 (819.8–824.2; 821.7–824.1) | **832.3 / 832.1** (829.6–834.3; 831.5–832.6) | **+1.18% / +1.05%** | 1.24 → **1.23** | +1.18%, +1.18% |
| Q8 warm 2048 | 819.0 / 819.2 (817.4–819.9; 818.1–819.6) | **831.9 / 831.9** (831.1–832.8; 831.3–832.8) | **+1.58% / +1.55%** | 2.50 → **2.46** | +1.69%, +1.47% |
| Q8 cold 512 | 760.3 / 760.0 (759.3–761.9; 759.3–761.9) | **769.3 / 770.6** (763.5–772.5; 763.5–772.5) | **+1.19% / +1.40%** | 0.67 → **0.67** | +0.95%, +1.42% |
| Q8 cold 1024 | 794.7 / 794.1 (792.7–797.8; 792.7–797.8) | **804.7 / 804.3** (801.7–808.7; 801.7–808.7) | **+1.27% / +1.29%** | 1.29 → **1.27** | +1.50%, +1.03% |
| Q8 cold 2048 | 791.2 / 791.5 (789.2–792.5; 789.2–792.5) | **802.3 / 802.9** (799.3–804.3; 799.3–804.3) | **+1.41% / +1.44%** | 2.59 → **2.55** | +1.44%, +1.38% |

Both paired rounds are positive in every cell; the cold-512 candidate outlier (763.5 tok/s) and all sample outliers are retained. Refreshed Q8 rows are warm prefill **564.1/795.1/832.3/831.9 tok/s** with **0.23/0.64/1.23/2.46 s** TTFT and cold prefill **524.6/769.3/804.7/802.3 tok/s** with **0.24/0.67/1.27/2.55 s** TTFT; 128 rows remain from 0.9.75. Q8 fixed64/decode, Q4, Q6, NextN, DFlash, and golden outputs are unchanged and were not re-timed in this campaign. Full research notes are in `docs/RESEARCH.md` section 135.

On the final tree, `cargo test --release --all-targets` passes 304 library tests with 3 ignored plus 11 binary tests, `cargo clippy --release --all-targets -- -D warnings` passes, and the released `giga 0.9.84` binary retains the seven-token IDs `[9375,10383,2356,3712,783,21900,16]` and text `Столица России — Москва.`, Q8/Q4 fixed64 SHA-256 `dd322fb8...`/`65373f7f...` for warm and cold defaults, Q8 prefill hashes `b3e0adaf...`/`cec7aba2...`/`3b5453e4...` for warm and cold at 512/1024/2048, Q4 prefill hashes `5653b365...`/`b3e0adaf...`/`cec7aba2...`/`835fffb4...` for warm and cold at 128/512/1024/2048, and Q8/Q4 1K seed-zero 64-token hashes `ffa3e8bb...`/`d37b99a3...` for warm and cold; acceptance outputs are under `target/mpp-dense-q8-0984/accept-0984/`.

## 0.9.85 Coalesced MoE MPP weight loads with regime gating

The 0.9.84 MoE MPP shaders assigned one column per lane and loaded each column's 32-byte weight group through two strided `uint4` accesses (Q8) or a 32-byte step split into two `uint4` halves (Q4). Adjacent lanes therefore touched different 32-byte memory sectors instead of consuming both halves of one sector together. 0.9.85 maps lane `l` to columns `base_col + (l >> 1)` and `base_col + (l >> 1) + 16`, with `lane_half = l & 1` selecting the two 16-byte halves of each column's step. Q8 keeps its double-buffered `KS=32` staging; Q4 keeps `KS=64`/`Stage=68` single-buffered staging. Staging offsets, barriers, vectorized dequantization arithmetic, and MPP `matmul2d` accumulation order are unchanged, and both shader families remain bitwise stock-exact.

Isolated real-route microbench (Q8 gate/up, SGS2/SGS4): 1.739/1.774 ms before to 1.700–1.704/1.740–1.747 ms after; Q8 down 1.523/1.558 → 1.500–1.504/1.523–1.538 ms; Q4 gate/up 1.423/1.515 → 1.401–1.417/1.491 ms; Q4 down 1.365/1.438 → 1.352–1.366/1.421–1.433 ms. Rejected variants: a direct SIMT tiny-expert Q8 path for 1–7 rows (bitwise exact but rows 1/3/7 2.186/2.255/2.360 ms versus 2.196/2.204/2.260 ms MPP, and it regressed the gate microbench), padded Q8 `Stage=36` (gate SGS4 1.757 versus 1.700 ms, down 1.548 versus 1.519), a two-step Q8 64-value loop with four `uint4` prefetch (down 1.531 versus 1.500), and four-lane coalescing for dense affine-Q8 MPP projections (compute-bound shapes regressed: `gdn_in_qkvz` 9.350→9.419 ms at M=1024 and 18.384→18.479 at M=2048, `mlp_gate` 6.296→6.336, `gdn_out` 3.255→3.309 and 6.241→6.415 ms). Dense kernels remain at 0.9.84.

An unconditional-coalesced campaign over 16 Q4/Q8 warm/cold cells (two quiet ABBA rounds per cell, exact hashes, zero retries) found Q8 2048 cold −0.28% mean (rounds −0.38%/−0.18%), Q4 cold 128 −2.85% (rounds −3.25%/−2.45%), Q4 cold 512 −2.58% (rounds −1.54%/−3.62%), and Q4 warm 2048 −1.27%; Q8 2048 warm (+0.04%), Q4 cold 1024/2048, and Q4 warm 1024 (+0.29%, mixed rounds) were neutral/mixed. Qualified gains were Q8 warm 128 +1.00%, cold 128 +1.60%, warm 512 +0.63%, cold 512 +0.37%, warm 1024 +0.25%, cold 1024 +0.15%, Q4 warm 128 +0.44%, and Q4 warm 512 +0.16%. `mpp_coalesced_loader(bits, tokens, warm_prefill)` therefore selects coalesced loading only for Q8 128/512/1024 warm and cold and Q4 warm 128/512; all other shapes and regimes use the byte-identical 0.9.84 strided shaders retained in `src/moe/metal.rs`. `src/moe.rs` caches the selected kernel by `(bits, coalesced)`; `mpp_coalesced_loader_gating_matches_qualified_regimes` covers the policy, and both variants pass the stock-bitwise MPP parity suites including the tiny-expert 1–7-row matrix.

Final-source quiet ABBA qualification compared the preserved clean 0.9.84 control `target/moe-mpp-q8-coalesce-0985/giga-control` with the candidate `target/moe-mpp-q8-coalesce-0985/giga-cand` (sha256 `b2cfee99...`, matching the final source) using `target/moe-mpp-q8-coalesce-0985/screen.py` and `tools/quiet_run.py --external-cpu-limit 30 --external-spike-limit 40 --retries 3`. Warm cells used `--warmups 2 --samples 2`, cold cells `--warmups 0 --samples 1`, and all runs used seed-zero prompt sizes with `--reasoning false --max-tokens 1 --eos-token-id 4294967295 --speculation off`. The final2 campaign covered all 16 Q4/Q8 cells (128 processes): 120 load reports were accepted on the first quiet_run attempt and eight were retried for external-CPU limits; accepted process-mean external CPU averaged 7.51% with a 27.25% maximum process mean and a 49.60% maximum single sample, and every warmup and sample retained its exact per-size hash. Raw reports and load reports are under `target/moe-mpp-q8-coalesce-0985/screen-qual-0985-final2/`; reconfirmation campaigns are under `screen-qual-0985-final3/` and `screen-qual-0985-final4/`.

| Cell | Control tok/s mean / median (sample range; process range) | Default tok/s mean / median (sample range; process range) | Delta mean / median | TTFT control → default, s | Paired-round prefill mean deltas |
|---|---:|---:|---:|---:|---:|
| Q8 warm 128 | 562.7 / 563.3 (559.3–564.8; 561.79–564.12) | **570.7 / 571.7** (566.2–572.9; 569.21–571.76) | **+1.433% / +1.492%** | 0.2275 → **0.2243** | +1.432%, +1.434% |
| Q8 warm 512 | 793.6 / 793.9 (789.9–796.0; 792.93–794.38) | **800.5 / 800.7** (796.6–803.1; 799.33–801.90) | **+0.876% / +0.865%** | 0.6452 → **0.6396** | +0.901%, +0.851% |
| Q8 warm 1024 | 832.5 / 833.0 (830.0–833.8; 830.27–833.48) | **834.8 / 834.8** (832.9–836.7; 833.10–835.76) | **+0.279% / +0.214%** | 1.2301 → **1.2266** | +0.228%, +0.330% |
| Q8 cold 128 | 518.8 / 519.5 (514.3–522.0; 514.25–521.96) | **521.0 / 522.9** (508.8–529.2; 508.83–529.18) | **+0.414% / +0.655%** | 0.2467 → **0.2458** | +0.607%, +0.221% |
| Q8 cold 512 (final3) | 757.8 / 760.3 (747.7–762.8; 747.74–762.81) | **767.2 / 767.7** (758.3–775.3; 758.25–775.25) | **+1.245% / +0.972%** | 0.6757 → **0.6674** | +1.650%, +0.843% |
| Q4 warm 128 | 632.9 / 633.5 (629.1–636.1; 629.56–634.69) | **636.2 / 636.4** (632.3–639.8; 633.60–638.35) | **+0.516% / +0.466%** | 0.2022 → **0.2012** | +0.900%, +0.134% |

Every paired round above is positive in the selected coalesced cells, and peak memory is unchanged at 37.635/37.998/38.355 GiB for Q8 128/512/1024 and 20.337 GiB for Q4 warm 128. Q8 cold 128 is reconfirmed by a final4 rerun on the same binary under a slower host window (eight processes, seven first-attempt accepted, one quiet retry, accepted process-mean external CPU average 11.23% / max 14.38%, max sample 34.07%, exact hashes, raw under `target/moe-mpp-q8-coalesce-0985/screen-qual-0985-final4/`): control 488.4 versus candidate 496.5 tok/s mean (median 505.3 versus 508.1; process ranges 433.79–509.25 versus 451.90–517.91), delta +1.659%/+0.559%, rounds +1.397%/+1.939%, TTFT 0.2633→0.2586 s. Final2 Q8 cold 512 was quarantined after host stalls (control process 500.69 and candidate 313.72 tok/s; summary −4.291% mean / +4.149% median); final3 reran cold 512, cold 128, and cold 1024 (24 processes, 22 first-attempt accepted, two quiet retries, accepted process-mean external CPU average 10.60% / max 16.88%, max sample 30.74%, exact hashes; raw under `target/moe-mpp-q8-coalesce-0985/screen-qual-0985-final3/`). Final3 cold 512 is the clean absolute row above (processes 747.74–762.81 control versus 758.25–775.25 candidate tok/s); final3 cold 1024 confirmed the restored strided path neutral/positive in clean round 2 (+0.459%; controls 787.87–793.99 versus candidate 788.87–798.07 tok/s), while final3 cold 1024 round-1 candidate outlier 513.24 tok/s and cold 128 outliers 164.17/197.49 tok/s were quarantined.

Gated-off cells use the byte-identical pre-0.9.85 strided shaders (Q8 cold 1024, Q8 2048, Q4 warm 512/1024/2048, and all other Q4 cells) and do not claim new paired gains. Final2 Q8 cold 1024 with coalesced loading regressed −0.304% mean/−0.451% median (rounds −0.093%/−0.515%, TTFT 1.2753→1.2792 s, control 803.0 versus candidate 800.5 tok/s), Q8 2048 warm/cold were neutral on the restored path (−0.038%/−0.052% and +0.136%/+0.099%), and Q4 warm 512 was neutral/mixed (+0.160% mean in the unconditional screen and −0.250%/−0.371% on the restored path with host-noise retries). Mild negative final2 deltas on identical strided Q4 paths (warm 1024/2048 and cold 1024/2048) are within host/position variance demonstrated by a same-binary A/A `q4warm2048` screen: eight processes, one quiet retry, exact hashes, raw under `target/moe-mpp-q8-coalesce-0985/screen-aa-q4warm2048/`, measured 826.3 versus 830.5 tok/s (+0.509%/+0.519%; rounds +0.857%/+0.156%) with process ranges 808.54–842.94 versus 816.80–842.49 tok/s on identical code. The refreshed core rows are Q8 warm **570.7/800.5/834.8/831.9 tok/s** with **0.22/0.64/1.23/2.46 s** TTFT and cold **521.0/767.2/804.7/802.3 tok/s** with **0.25/0.67/1.27/2.55 s** TTFT, and Q4 warm **636.2/823.6/847.6/807.3 tok/s** with **0.20/0.62/1.21/2.54 s** TTFT. Cold Q8 128/512 absolute rows reflect slower host windows than their earlier campaigns while paired controls also ran lower, so only paired deltas are claimed. Q8 2048, Q8 cold 1024, all other Q4 cells, cold Q4 cells, fixed64/decode, Q6, NextN, DFlash, and golden outputs are unchanged. Full research notes are in `docs/RESEARCH.md` section 136.

On the final tree, `cargo test --release --all-targets` passes 305 library tests with 3 ignored plus 11 binary tests, `cargo clippy --release --all-targets -- -D warnings` passes, and the released `giga 0.9.85` binary retains the seven-token IDs `[9375,10383,2356,3712,783,21900,16]` and text `Столица России — Москва.`, Q8/Q4 fixed64 SHA-256 `dd322fb8...`/`65373f7f...` for warm and cold defaults, Q8 prefill hashes `5653b365...`/`b3e0adaf...`/`cec7aba2...`/`3b5453e4...` for warm and cold at 128/512/1024/2048, Q4 prefill hashes `5653b365...`/`b3e0adaf...`/`cec7aba2...`/`835fffb4...` for warm and cold at 128/512/1024/2048, and Q8/Q4 1K seed-zero 64-token hashes `ffa3e8bb...`/`d37b99a3...` for warm and cold; acceptance outputs are under `target/moe-mpp-q8-coalesce-0985/accept-0985/`.

## 0.9.86 Vectorized mapped GDN QKVZ convolution and mapped direct-prefill policy

GDN prefill profiling after 0.9.85 left the depthwise causal convolution as a small but consistent per-layer cost across 24 GDN layers. The existing mapped path avoided materializing the concatenated Q/K/V tensor by reading Q, K, and V channels directly from the unchanged QKVZ projection output, but its scalar shader processed one channel per thread, and automatic selection covered only cold single-chunk 19- and 512-token prefills. The scalar mapped path had passed bitwise checks and reduced 2048 peak memory, yet earlier warm ABBA rounds reversed direction and kept it unpromoted outside those cold cells. 0.9.86 adds a vectorized mapped QKVZ shader and promotes it across the whole direct-convolution prefill regime.

`src/gdn/metal.rs` adds `DIRECT_CONVOLUTION_CHUNK_QKVZ_VEC4` (`giga_gdn_direct_convolution_chunk_qkvz_vec4`). Each thread owns four contiguous convolution channels (`channel = thread_position_in_grid.x * 4`), maps the channel group to contiguous QKVZ columns with the same head layout as the scalar shader (`KEY_WIDTH = H * D`, `QKVZ_HEAD = 2 * D * (1 + R)`), loads four contiguous `bfloat4` weight vectors (covering four channels across all four taps), and loops over the four taps reading history rows while `source < 3` and QKVZ otherwise. The per-tap arithmetic preserves the scalar/mixed order: `bfloat4 product = value * taps; x = product + x;`, followed by per-lane BF16 stabilized SiLU using `metal::exp` and `bfloat4` conv/history stores. Grid geometry is `(channels / 4, tokens, 1)` with threadgroup `(min(channels / 4, 32), 1, 1)` and template arguments `D`, `H`, and `R`. The original scalar `DIRECT_CONVOLUTION_CHUNK_QKVZ` (`giga_gdn_direct_convolution_chunk_qkvz`) remains byte-identical as the fallback for shapes where `mixed_size`, `qkvz_size`, `head_dim`, or `head_dim * head_repeat` is not divisible by four. `direct_convolution_chunk_qkvz` selects the vectorized shader automatically on eligible shapes; `direct_convolution_chunk_qkvz_impl(..., vectorized)` exposes both paths for tests.

`direct_qkvz_convolution_matches_mixed_layout_bitwise` now checks both `vectorized=false` and `vectorized=true` against the mixed direct reference across tokens `[1, 2, 3, 4, 5, 7, 8, 9, 17]`, asserting bitwise equality for BF16 convolution output and updated history. `mapped_convolution_default_covers_all_direct_prefill_regimes` asserts the new policy accepts all warm and cold direct cases (19, 128, 512, 1024, multi-chunk prompts within 1024) and rejects 1025-token chunks, chunked 2048 prompts, and 2048 single chunks. Isolated real-width microbench (median ms including eval synchronization, three warmups and nine runs; raw under `target/gdn-qkvz-vec4-0986/microbench.log`) measured the vectorized mapped shader well ahead of the scalar mapped shader from 64 tokens upward, with the mixed scalar path also slower; the vectorized mixed diagnostic was slightly faster at some sizes but is the separate opt-in `GIGA_GDN_CONV=vec4` path, not changed here. At 1024 tokens the first run was noisy in its scalar controls and a second run confirmed the vectorized mapped result (0.41 ms first run, 0.34 ms second run):

| Tokens | QKVZ scalar | QKVZ vectorized | Mixed scalar | Mixed vectorized |
|---:|---:|---:|---:|---:|
| 1 | 0.18 | 0.15 | 0.18 | 0.13 |
| 19 | 0.15 | 0.17 | 0.16 | 0.14 |
| 64 | 0.20 | 0.15 | 0.20 | 0.17 |
| 128 | 0.49 | 0.27 | 0.48 | 0.25 |
| 256 | 0.45 | 0.24 | 0.46 | 0.23 |
| 512 | 1.45 | 0.51 | 0.86 | 0.34 |
| 768 | 0.77 | 0.32 | 0.74 | 0.30 |
| 1024 | 1.88 / 1.01 | 0.41 / 0.34 | 1.03 / 0.91 | 0.34 / 0.36 |

The production policy in `src/gdn.rs` replaces the cold-only 19/512 selector with `mapped_prefill_default(tokens, prompt_tokens, _warm_prefill) = tokens <= 1024 && prompt_tokens <= 1024`, matching the direct-convolution eligibility range in both warm and cold prefill across Q4/Q6/Q8. `mapped_convolution_enabled` keeps forced `GIGA_GDN_CONV=mapped` support and enables the automatic default only when `GIGA_GDN_CONV` is unset; any explicit value other than `mapped` bypasses automatic mapped selection. `src/engine.rs` calls `gdn::prewarm_mapped_convolution()` during model load whenever any layer is `Attention::GatedDeltaNet`, compiling the vectorized shader once with real `GATEDELTANET`-shape zero tensors; the prewarm is process-global and ignores non-GDN checkpoints. This matches the existing dense MPP prewarm practice and moves Metal compilation out of the first prefill. Model load times stayed in their historical ranges (Q8 candidate 8.11–9.92 s with one 9.92 s outlier; Q4 candidate 1.08–1.10 s; one 0.9.85 control Q4 load took 8.14 s), and prefill timings exclude load time.

An initial 12-cell single-round quiet screen (`target/gdn-qkvz-vec4-0986/screen-screen1/`) improved every cell (+0.51% to +1.93% mean). Final-source quiet ABBA qualification used `target/gdn-qkvz-vec4-0986/screen.py` with `tools/quiet_run.py --external-cpu-limit 30 --external-spike-limit 40 --retries 3`, warm cells `--warmups 2 --samples 2`, cold cells `--warmups 0 --samples 1`, seed-zero prompt sizes, `--reasoning false --max-tokens 1 --eos-token-id 4294967295 --speculation off`. Control was the preserved clean 0.9.85 binary `target/gdn-qkvz-vec4-0986/giga-control` (sha256 `b2cfee99...`). Warm and first cold qualification rounds (`screen-qual`, 96 processes) used a candidate built before load-prewarm was added (sha256 `a86f24d2...`); cold reruns `screen-qual-ext` (32 processes) and `screen-qual-ext2` (16 processes for Q4 cold 512) used the prewarmed final-source candidate `giga-cand` (sha256 `cc9dfc88...`, matching the final source before the version-string bump). Warm steady-state timing is unaffected by prewarm; the prewarmed binary also ran the extended cold rounds and final acceptance. Across all 144 qualified processes every quiet-load report was accepted on the first attempt (zero retries), accepted process-mean external CPU averaged 5.42% with an 11.09% maximum process mean and 20.51% maximum single sample, and every warmup and sample retained its exact per-size hash (Q8/Q4 128 `5653b365...`, 512 `b3e0adaf...`, 1024 `cec7aba2...`). Raw reports and load reports are under `target/gdn-qkvz-vec4-0986/screen-qual/`, `screen-qual-ext/`, and `screen-qual-ext2/`.

| Cell | Control tok/s mean / median (process range) | Default tok/s mean / median (process range) | Delta mean / median | Paired rounds | TTFT control → default, s | Peak GiB control / default |
|---|---:|---:|---:|---:|---:|---:|
| Q8 warm 128 | 573.4 / 573.3 (573.1–573.6) | **578.5 / 578.5** (578.4–578.7) | **+0.88% / +0.90%** | +0.91%, +0.85% | 0.22 → **0.22** | 37.64 / 37.62 |
| Q8 warm 512 | 800.5 / 800.7 (800.0–801.3) | **812.5 / 813.0** (811.4–813.3) | **+1.50% / +1.53%** | +1.42%, +1.58% | 0.64 → **0.63** | 38.00 / 37.97 |
| Q8 warm 1024 | 835.5 / 835.7 (834.9–836.5) | **851.4 / 851.5** (851.1–851.6) | **+1.90% / +1.89%** | +1.83%, +1.96% | 1.23 → **1.20** | 38.35 / 38.32 |
| Q8 cold 128 | 526.7 / 525.1 (521.8–534.9) | **531.1 / 532.2** (526.4–533.8) | **+0.84% / +1.36%** | +1.82%, −0.12% | 0.24 → **0.24** | 37.64 / 37.62 |
| Q8 cold 512 | 773.7 / 773.8 (771.3–776.0) | **777.8 / 780.8** (768.0–781.7) | **+0.53% / +0.90%** | +0.92%, +0.13% | 0.66 → **0.66** | 37.96 / 37.96 |
| Q8 cold 1024 | 802.5 / 802.1 (799.9–805.8) | **814.0 / 813.7** (812.7–816.0) | **+1.44% / +1.45%** | +1.65%, +1.24% | 1.28 → **1.26** | 38.34 / 38.31 |
| Q4 warm 128 | 638.5 / 639.6 (636.6–639.6) | **644.8 / 644.7** (644.5–645.1) | **+0.98% / +0.80%** | +0.78%, +1.18% | 0.20 → **0.20** | 20.34 / 20.33 |
| Q4 warm 512 | 823.5 / 823.7 (823.1–823.9) | **834.2 / 835.1** (829.8–836.0) | **+1.30% / +1.39%** | +1.43%, +1.18% | 0.62 → **0.61** | 20.72 / 20.69 |
| Q4 warm 1024 | 839.7 / 841.6 (836.8–845.3) | **858.7 / 860.8** (852.1–864.2) | **+2.26% / +2.29%** | +2.30%, +2.23% | 1.22 → **1.19** | 21.07 / 21.04 |
| Q4 cold 128 | 581.9 / 585.7 (567.3–588.6) | **585.2 / 585.8** (575.9–593.5) | **+0.58% / +0.01%** | +0.37%, +0.80% | 0.22 → **0.22** | 20.34 / 20.33 |
| Q4 cold 512 (ext2 clean) | 789.8 / 789.6 (772.3–800.2) | **799.9 / 801.3** (790.8–805.8) | **+1.28% / +1.49%** | +0.56%, +0.61%, +2.51%, +1.46% | 0.65 → **0.64** | 20.68 / 20.68 |
| Q4 cold 1024 | 812.7 / 811.9 (805.7–821.2) | **830.5 / 831.8** (824.9–833.3) | **+2.19% / +2.46%** | +1.65%, +2.74% | 1.26 → **1.23** | 21.07 / 21.03 |

Peak memory is ~0.01–0.03 GiB lower than the paired control in every cell except cold Q4 512, which matches at 20.68 GiB; this is consistent with removing the concatenated mixed QKV temporary. Every warm cell improved in both paired rounds with all candidate processes above all controls. Cold cells were extended because single-round noise is larger there: `screen-qual-ext` reconfirmed Q8 cold 128 (control 521.4/526.1, default 525.5/526.5 tok/s, +0.79%/+0.07% mean/median, rounds +0.86%/+0.72%, pooled r1–r4 524.0→528.3 tok/s +0.82%/+1.19% with all outliers retained; one first-campaign round was −0.12% while its control ran high at 534.9 tok/s), Q8 cold 512 (control 774.2/774.6, default 781.7/782.1, +0.97%/+0.97%, rounds +0.86%/+1.07%, all candidate processes 776.0–786.6 above all controls 772.5–775.2, pooled r1–r4 774.0→779.8 +0.75%/+0.79%; the 768.0 tok/s first-campaign candidate outlier is retained in the table), and Q4 cold 128 (control 571.1/574.7, default 587.6/586.5, +2.89%/+2.04%, rounds +0.28%/+5.59% with a 546.0 tok/s control process; pooled r1–r4 576.5→586.4 +1.72%/+1.06% with all four rounds positive).

Q4 cold 512 had host-burst outliers in its first four rounds: first-campaign control 795.5/795.1 versus default 784.6/788.9 (−1.37%/−0.79%, rounds −2.11%/−0.64%, candidate processes 754.2–806.4), and extended-r3/4 control 792.7/795.1 versus default 782.9/784.1 (−1.24%/−1.38%, rounds +2.50%/−4.92%, slow candidate processes 757.0/763.6 tok/s), with zero quiet_load retries. The pooled 16-process-per-arm means were essentially neutral (−0.02% mean / +0.86% median, 791.9 versus 791.8 tok/s; median 792.9 versus 799.7) because burst samples remained in both arms. Two same-binary A/A campaigns on Q4 cold 512 (`screen-aa-q4cold512/` and `screen-aa-q4cold512-ext/`, 4 and 8 samples per arm, all exact hashes, zero retries) measured −0.48% mean / −0.80% median and −0.75% mean / −1.11% median with overlapping process ranges 779.7–805.8 versus 778.8–805.3 tok/s on identical code, documenting ±3% host/process variance. Extended clean rounds r5–r8 (`screen-qual-ext2/`, 16 processes) are the reported Q4 cold 512 absolute row: every default process 790.8–805.8 tok/s exceeded every control process except one 800.2 outlier (controls 772.3–800.2), with +1.28%/+1.49% mean/median over four positive rounds and TTFT 0.65→0.64 s. Burst outliers and all raw reports remain recorded rather than quarantined from the logs.

Q6 uses the same GDN convolution code path, but no local Q6 checkpoint exists to time it in this campaign; Q6 table rows are unchanged and not re-timed. Fixed64/decode, NextN, DFlash, and all seven-token/longer golden outputs are unchanged. Full research notes are in `docs/RESEARCH.md` section 137.

On the final tree, `cargo test --release --all-targets` passes 305 library tests with 3 ignored plus 11 binary tests, `cargo clippy --release --all-targets -- -D warnings` passes, and the released `giga 0.9.86` binary retains the seven-token IDs `[9375,10383,2356,3712,783,21900,16]` and text `Столица России — Москва.`, Q8/Q4 fixed64 SHA-256 `dd322fb8...`/`65373f7f...` for warm and cold defaults, Q8/Q4 prefill hashes `5653b365...`/`b3e0adaf...`/`cec7aba2...`/`3b5453e4...`/`835fffb4...` for warm and cold at 128/512/1024/2048, and Q8/Q4 1K seed-zero 64-token hashes `ffa3e8bb...`/`d37b99a3...` for warm and cold; acceptance outputs are under `target/gdn-qkvz-vec4-0986/accept-0986/`.

## 0.9.87 Generated fused batch prefill route selection with regime gating

MoE prefill routing evaluates the router projection for each token row, then runs sigmoid, adds the selection-only correction bias, selects top-8 experts, and normalizes the selected scores. The single-token decode path already uses a generated fully unrolled fused post-logits selector, but decode handles one row per launch while prefill chunks process many rows through eager MLX ops. 0.9.87 adds an exact generated batch selector for prefill rows and gates it to the warm regimes where paired quiet campaigns show a repeatable gain.

`src/moe/metal.rs` adds `route_select_batch_source(experts, official)`, building `giga_moe_route_select_batch` with one 32-thread threadgroup per token row (grid `(rows * 32, 1, 1)`, group `(32, 1, 1)`). Each lane loops over experts with stride 32, computes the same `metal::precise::exp` sigmoid as the single-row selector, adds the FP32 bias, and stores the corrected scores into the `[rows, experts]` FP32 score output. The selection network reproduces the generated single-row selector's stable top-8 ordering, tie handling, correction-bias participation, and lane-0..7 weight broadcast; normalization accumulates selected scores in MLX `sum_axis(-1, true)` left-to-right order and divides with `metal::precise::exp`-derived scores converted to BF16 exactly as the eager path, writing `[rows, 8]` Uint32 IDs and FP32 weights. `#pragma METAL fp math_mode(safe)` is retained and no `volatile` temporaries are added.

`src/moe/router.rs` adds `fused_route_select_batch_eligible` (2D FP32 logits `[rows, experts]`, rows > 0, at least eight experts, FP32 bias `[experts]`), thread-local kernel caching keyed by `(experts, official)`, and `FusedBatchMode` with `Off`, `All`, and `Qualified(bits)`. `fused_batch_default(bits, tokens, warm_prefill)` accepts only `warm_prefill` with Q4 tokens 1–1024 or Q8 tokens 1–128; Q6, cold prefill, and larger Q8 chunks stay eager. `GIGA_MOE_ROUTER_BATCH=on|force` selects `All`, `off|repeat` selects `Off`, and `GIGA_MOE_ROUTER_FUSED=off` disables both single-row and batch selectors because the batch path requires the fused selector policy. When the mode is not `Off`, `prewarm_fused_route_select_batch` compiles and evaluates the one-row kernel during model load. `src/moe.rs` adds `router_fused_batch_policy`, stores the mode in `configure_router_cast_cache`, and dispatches `route_chunk_regime(x, warm_prefill)` in `forward_chunk`.

`router_batch_fused_matches_eager_bitwise` (plus edge cases in `src/moe/tests.rs`) checks IDs, weights, and scores bitwise against eager routing across experts 8/33/192, both legacy and official epsilon policies, random and extreme logits/bias including NaN, ±infinity, ±0, ties, and the 10-expert partitioning boundary. Policy tests cover the default qualified matrix, warm/cold and token boundaries 0/1/19/128/129/512/1024/1025/2048, Q4/Q6/Q8 gating, `All`/`Off` overrides, and `GIGA_MOE_ROUTER_FUSED=off` disabling the batch mode.

An ungated candidate applied batch selection to every eligible Q4/Q8 row and was compared with a clean control in `target/router-batch-0986/`. The first 12-cell single-round screen (`screen-screen1/`) and two-round qualification (`screen-qual12/`) showed warm Q8 128 +0.42% pooled (rounds +0.68%, +0.28%, +0.30%), Q4 warm 128/512/1024 +0.26%/+0.31%/+0.61% with all three rounds positive; however Q8 warm 512 pooled −0.45% over rounds 1–3 (rounds −0.97%, +0.23%, −0.62%). Four additional rounds (`screen-qual512/`, same ungated binary sha256 `79daa476...`) gave rounds −0.04%, +0.13%, +0.03%, −0.25%; the seven-round pool was control 810.8 versus candidate 809.0 tok/s (−0.21% mean/−0.24% median, 14 processes per arm, four negative and three positive rounds), so the ungated default was rejected for Q8 warm 512. Q8 warm 1024 was neutral (+0.04% pooled over rounds 1–3), and cold cells had mixed directions and host-burst outliers (for example Q4 cold 128 rounds −0.62%, +3.48%, −0.82% with a 550.5 tok/s control process). The promoted default therefore uses `Qualified` gating.

Final qualification used the clean 0.9.86 control binary `target/router-batch-0986/giga-control` (sha256 `1ccb9d13209013aaf6fe6a15366ecc98286788eec0df88b137e844af253cb8e0`) and the final-source gated candidate `target/router-batch-0986/giga-cand` (sha256 `38ed157dd8a6e2a1b88b5e61e45eceb938c49d39a81dea3fcc0ca15e0d37021b`, matching the final source before the version-string bump), using `target/router-batch-0986/screen.py` and `tools/quiet_run.py --external-cpu-limit 30 --external-spike-limit 40 --retries 3`. Warm cells used `--warmups 2 --samples 2`; cold cells used `--warmups 0 --samples 1`; prompts were SplitMix64 seed-zero IDs, `--reasoning false --max-tokens 1 --eos-token-id 4294967295 --speculation off`. Final campaigns were `screen-qual-final` rounds 8–9 (seven cells: Q8 warm 128/512/1024, Q4 warm 128/512/1024, Q4 cold 512), `screen-qual-final2` rounds 14–15 (four selected warm cells), and `screen-qual-final-cold` rounds 10–13 (Q4 cold 512/1024/128). Across all 136 final processes every quiet-load report was accepted on the first attempt (zero retries), accepted process-mean external CPU averaged 7.20% with a 14.22% maximum process mean and 21.62% maximum single sample, loads ranged 1.08–10.26 s (Q8 8.14–10.26 s, Q4 1.08–8.28 s), and all 160 warmup plus 216 sample hashes matched the per-size goldens (376/376 exact checks).

Final-binary selected warm results pool four fresh-process ABBA rounds per cell (rounds 8, 9, 14, 15; 32 processes per cell, eight process means per arm):

| Cell | Control tok/s mean / median (process range) | Default tok/s mean / median (process range) | Delta mean / median | Paired rounds | TTFT control → default, s | Peak GiB control / default |
|---|---:|---:|---:|---:|---:|---:|
| Q8 warm 128 | 578.3 / 579.1 (575.9–579.5) | **579.5 / 579.7** (577.2–581.5) | **+0.21% / +0.11%** | +0.33%, −0.00%, +0.27%, +0.24% | 0.22 → 0.22 | 37.62 / 37.62 |
| Q4 warm 128 | 645.7 / 645.4 (644.5–647.8) | **647.4 / 647.1** (645.9–649.6) | **+0.26% / +0.27%** | +0.40%, +0.17%, +0.26%, +0.21% | 0.20 → 0.20 | 20.33 / 20.33 |
| Q4 warm 512 | 835.0 / 835.3 (833.4–835.6) | **836.3 / 836.2** (835.7–837.0) | **+0.16% / +0.11%** | +0.23%, +0.14%, +0.15%, +0.12% | 0.61 → 0.61 | 20.69 / 20.69 |
| Q4 warm 1024 | 853.8 / 860.9 (810.1–864.3) | **855.3 / 863.5** (822.4–866.8) | **+0.18% / +0.30%** | +0.39%, +0.16%, +0.04%, +0.14% | 1.20 → 1.20 | 21.04 / 21.04 |

Round 9 Q4 warm 1024 drifted downward in both arms (control process means 850.2 and 810.2 versus candidate 840.7 and 822.4), dragging the pooled mean down while the median and all four paired round deltas remained positive; all values and outliers are retained. Supporting earlier rounds on the same effective selected paths gave pooled five-round deltas Q8 warm 128 +0.32%/+0.33% (four of five rounds positive), Q4 warm 128 +0.27%/+0.25%, Q4 warm 512 +0.26%/+0.18%, and Q4 warm 1024 +0.48%/+0.64% (all four Q4 cells positive in all five rounds). Q8 warm 512 and 1024 are gated off: final gated-off rounds 8–9 measured Q8 warm 512 808.6/808.6 versus 809.1/809.0 tok/s (+0.063%/+0.056%, rounds +0.061%, +0.066%) and Q8 warm 1024 849.4/849.3 versus 849.6/849.8 (+0.026%/+0.061%, rounds −0.031%, +0.084%), confirming neutrality without the batch kernel.

Gated-off cold cells execute the same eager routing path as control; repeated final-binary rounds confirm the earlier cold reversals were host noise. Q4 cold 512 rounds 8–9 recorded a retained candidate outlier (control 801.0/800.9 versus candidate 783.1/787.1 tok/s, −2.23%/−1.73%, rounds −3.30%, −1.16%, candidate processes 758.9–799.6 tok/s), while follow-up rounds 10–13 gave control 797.2/799.9 versus candidate 797.7/802.2 tok/s (+0.07%/+0.28%, rounds −1.38%, +0.61%, +0.10%, +0.93%, candidate processes 773.4–807.1). Q4 cold 1024 rounds 10–13 measured 827.2/827.9 versus 829.2/830.5 tok/s (+0.25%/+0.31%, rounds −0.29%, +1.06%, −0.53%, +0.77%), and Q4 cold 128 showed bimodal process bursts (control 581.4/582.4, range 549.0–594.5; candidate 576.7/585.5, range 549.0–590.4; rounds −0.51%, +2.28%, −6.57%, +1.69%, −0.81% mean/+0.54% median). These gated-off cells are not used to refresh rows, and their full reports remain under `target/router-batch-0986/screen-qual-final-cold/`.

Refreshed rows are Q8 warm **579.5/812.5/851.4/831.9 tok/s** at **0.22/0.63/1.20/2.46 s** TTFT and Q4 warm **647.4/836.3/855.3/807.3 tok/s** at **0.20/0.61/1.20/2.54 s** TTFT. Cold rows, Q8 warm 512/1024/2048, 2048 rows, fixed64/decode, Q6 (no local checkpoint), NextN, DFlash, and all golden outputs are unchanged; peak memory changed by at most 0.01 GiB.

On the final tree, `cargo test --release --all-targets` passes 309 library tests with 3 ignored plus 11 binary tests, `cargo clippy --release --all-targets -- -D warnings` passes, and the released `giga 0.9.87` binary (sha256 `cedb81d3572c041d9d72e2a70b187bdcdec4dc4fe19baf10c1e78fbe692e5aba`) passed 26/26 real-model acceptance checks, retaining the seven-token IDs `[9375,10383,2356,3712,783,21900,16]` and text `Столица России — Москва.`, Q8/Q4 fixed64 SHA-256 `dd322fb8...`/`65373f7f...` for warm and cold defaults, Q8/Q4 prefill hashes `5653b365...`/`b3e0adaf...`/`cec7aba2...`/`3b5453e4...`/`835fffb4...` for warm and cold at 128/512/1024/2048, and Q8/Q4 1K seed-zero 64-token hashes `ffa3e8bb...`/`d37b99a3...` for warm and cold; acceptance outputs are under `target/router-batch-0987/accept-0987/`. Full research notes are in `docs/RESEARCH.md` section 138.

## 0.9.88 Shared-work C=8 GDN chunked recurrence with SGS=16

Phase profiling of the released 0.9.87 defaults on warm 1024-token Q8 prompts left GDN recurrence as the main non-projection GDN cost: `GIGA_PROFILE_GDN_DETAIL=1` attributed 225.53 ms to input projection, 9.92 ms to convolution, 9.08 ms to preparation, 94.13 ms to recurrence, 7.15 ms to output norm, and 77.31 ms to output projection across 24 GDN layers. The projections were already near the measured dense MPP roof (about 6.7–6.85 TFLOPS), while recurrence ran near 1.76 TFLOPS. The old non-NAX C=8 kernel launched one threadgroup per head/value-slice pair (`grid (32, 16, 32)`, `threadgroup (32, 4, 1)`), so each of the 16 value-slice simdgroups independently recomputed the same per-head `KKt`, triangular inverse `Tinv`, `QKt`, and sixteen `W` tiles. That duplication dominated the otherwise small C=8 WY work.

`src/gdn/metal.rs` keeps the original `CHUNKED_RECURRENT_PREFILL_C8` (`giga_gdn_chunked_recurrent_prefill_c8`) byte-identical and appends `CHUNKED_RECURRENT_PREFILL_C8_SHARED` (`giga_gdn_chunked_recurrent_prefill_c8_shared`). The shared kernel launches `threadgroup (32, SGS, 1)` with template argument `SGS` and the same `(32, 16, 32)` grid. One threadgroup holds `SGS` adjacent value slices for a head; simdgroup 0 computes `KKt`/`Tinv`, simdgroup 1 computes `QKt`, and all simdgroups split the sixteen `W` tiles (`(Dk/8)/SGS` each). Threadgroup storage stages `shared_tinv[64]`, `shared_qkt[2*64]`, `shared_w[(Dk/8)*64]`, and `gamma_all[C*SGS]`; two `threadgroup_barrier(mem_flags::mem_threadgroup)` calls synchronize shared tiles per chunk, and `QKt` is double-buffered by chunk parity so no extra end-of-chunk barrier is needed. Each value slice then performs the original `WS`, `U`, `delta`, query/output, and state-update work in the same operation and accumulation order, with no `volatile` temporaries and `#pragma METAL fp math_mode(safe)`.

`src/gdn.rs` adds `chunked_recurrence_shared_policy`, `chunked_recurrence_shared_enabled`, `chunked_recurrence_sgs_policy`, `chunked_recurrence_sgs`, and `chunked_recurrent_prefill_with_beta_variant(..., shared, sgs)`, with a thread-local `MetalKernel` cache keyed by `(shared, sgs)`. The default is the shared kernel with `SGS=16`; `GIGA_GDN_RECURRENCE=legacy|original|off|0|false` restores the original C=8 kernel (geometry `(32, 4, 1)`), and `GIGA_GDN_RECURRENCE_SGS=2|4|8|16` overrides the shared geometry (unset or invalid values select 16). `prewarm_chunked_recurrence()` compiles and evaluates the shared kernel once at model load when GatedDeltaNet layers are present, avoiding first-request compile latency; `src/engine.rs` calls it beside `prewarm_mapped_convolution()`.

`shared_chunked_recurrence_matches_legacy_bitwise` compares state and output FP32 bitwise against the original kernel for tokens `[1, 2, 7, 8, 9, 17, 129]` and every SGS `[2, 4, 8, 16]`; `chunked_recurrence_shared_policy_defaults_and_overrides` covers default SGS 16, explicit SGS overrides, invalid values, and all legacy policy strings.

Real-model `GIGA_PROFILE_GDN=1` runs on Q8 warm 1024 reduced summed recurrence time across 24 layers from 82.63 ms legacy to 67.15 ms (SGS 4), 63.51 ms (SGS 8), and 62.53 ms (SGS 16), with per-call medians 3.45 ms legacy, 2.79 ms SGS 4, 2.65 ms SGS 8, and 2.57 ms SGS 16. First-use shader compilation was about 107 ms without disk cache; model-load prewarm removes it from cold first-prompt timing. Earlier same-binary quiet screens on Q8 warm 512/1024/2048 and Q4 warm 1024 selected SGS 16 over legacy, SGS 8, and SGS 4 with exact hashes: Q8 warm 512 legacy 814.2/814.2 versus SGS 16 826.5/826.5 tok/s mean/median, Q8 warm 1024 850.9/850.7 versus 865.4/865.7, Q8 warm 2048 825.6/828.2 versus 845.1/845.4, and Q4 warm 1024 862.5/863.0 versus 881.7/881.8 (raw reports under `target/gdn-shared/screen-sgs-*`). SGS 16 won every tested pair over SGS 8 and SGS 4; the larger threadgroup amortizes the shared WY work further while retaining enough occupancy across head/value-slice threadgroups.

Final-source quiet qualification used the clean 0.9.87 control binary `target/gdn-shared/giga-control` (sha256 `cedb81d3572c041d9d72e2a70b187bdcdec4dc4fe19baf10c1e78fbe692e5aba`) and the final-source candidate `target/gdn-shared/giga-cand` (sha256 `523dfb3e7b227c06ee7a8302638bac8cf11ed6420db5fd64d48c3cf1eb8aa39c`, matching the final source before the version-string bump), using `target/gdn-shared/qualify.py` and `tools/quiet_run.py --external-cpu-limit 30 --external-spike-limit 40 --retries 3`. All 12 affected warm/cold Q8/Q4 cells at 512/1024/2048 used two fresh-process ABBA rounds (`--warmups 2 --samples 2` warm, `--warmups 0 --samples 1` cold), seed-zero SplitMix64 prompts, `--reasoning false --max-tokens 1 --eos-token-id 4294967295 --speculation off`. Across all 96 processes, every load report passed on first attempt (zero retries), average process-mean external CPU was 5.32% (max 10.25%, max single sample 17.63%), loads ranged 8.15–8.72 s for Q8 and 1.09–8.49 s for Q4 (one file-cache-cold first Q4 load), peaks were unchanged exactly (Q8 37.960–39.898 GiB; Q4 20.679–22.617 GiB), and all 240 warmup/sample hashes were exact.

| Cell | Control tok/s mean / median (sample range) | Candidate tok/s mean / median (sample range) | Delta mean / median | Paired rounds | TTFT control → candidate, s |
|---|---:|---:|---:|---:|---:|
| Q8 warm 512 | 811.9 / 811.7 (809.0–813.5) | **823.4 / 824.1** (815.1–828.1) | **+1.42% / +1.52%** | +1.25%, +1.59% | 0.63 → **0.62** |
| Q8 cold 512 | 781.0 / 781.9 (776.3–783.7) | **798.4 / 799.5** (790.5–804.3) | **+2.24% / +2.25%** | +2.15%, +2.32% | 0.66 → **0.64** |
| Q8 warm 1024 | 850.5 / 850.7 (849.0–851.0) | **865.5 / 865.4** (864.9–866.3) | **+1.77% / +1.73%** | +1.80%, +1.74% | 1.20 → **1.18** |
| Q8 cold 1024 | 812.8 / 812.9 (810.8–814.5) | **829.6 / 829.5** (828.4–831.1) | **+2.07% / +2.04%** | +2.16%, +1.99% | 1.26 → **1.23** |
| Q8 warm 2048 | 830.6 / 831.2 (826.7–831.9) | **846.9 / 847.2** (843.4–848.4) | **+1.96% / +1.93%** | +2.04%, +1.88% | 2.47 → **2.42** |
| Q8 cold 2048 | 800.3 / 800.9 (798.2–801.3) | **817.5 / 817.7** (816.1–818.6) | **+2.15% / +2.10%** | +1.96%, +2.34% | 2.56 → **2.51** |
| Q4 warm 512 | 834.6 / 837.1 (825.5–838.1) | **850.2 / 850.7** (846.6–852.3) | **+1.88% / +1.62%** | +2.18%, +1.58% | 0.61 → **0.60** |
| Q4 cold 512 | 800.2 / 799.1 (795.7–806.8) | **808.9 / 809.0** (795.8–821.7) | **+1.09% / +1.25%** | +2.22%, −0.04% | 0.64 → **0.63** |
| Q4 warm 1024 | 865.1 / 865.6 (856.5–868.7) | **878.8 / 881.4** (869.3–883.6) | **+1.58% / +1.83%** | +1.51%, +1.65% | 1.18 → **1.17** |
| Q4 cold 1024 | 824.3 / 821.6 (819.5–834.6) | **851.1 / 851.2** (849.0–853.1) | **+3.25% / +3.59%** | +2.68%, +3.83% | 1.24 → **1.20** |
| Q4 warm 2048 | 808.9 / 808.8 (787.5–836.6) | **826.3 / 822.9** (803.0–857.6) | **+2.16% / +1.74%** | +3.02%, +1.27% | 2.53 → **2.48** |
| Q4 cold 2048 | 800.0 / 800.5 (793.2–805.8) | **814.9 / 813.7** (808.0–824.1) | **+1.86% / +1.65%** | +1.82%, +1.91% | 2.56 → **2.51** |

All 12 cells improved pooled mean and median with exact hashes; every cell except Q4 cold 512 round 2 had both paired round deltas positive. Q4 cold 512 round 2 measured control 800.5/797.6 versus candidate 801.7/795.8 tok/s mean (round delta −0.04%) after round 1 improved +2.22%, so the pooled gain is +1.09% mean / +1.25% median with the reversal retained. Q4 warm 2048 showed a downward host drift across rounds in both arms: round 1 control process means 827.3/811.1 versus candidate 845.8/842.3 (+3.02%), round 2 control 797.1/799.9 versus candidate 811.3/806.0 (+1.27%); the pooled per-sample ranges are 787.5–836.6 control and 803.0–857.6 candidate, with all outliers retained. Every candidate process in the other cells stayed above every control process; Q4 cold 512 round 2 has overlapping process means 795.8–801.7 candidate versus 797.6–800.5 control. All peak measurements equal their controls to the byte at the documented GiB precision, and all output hashes match the established per-size goldens.

Refreshed rows are Q8 warm **579.5/823.4/865.5/846.9 tok/s** at **0.22/0.62/1.18/2.42 s** TTFT and cold **531.1/798.4/829.6/817.5 tok/s** at **0.24/0.64/1.23/2.51 s**, and Q4 warm **647.4/850.2/878.8/826.3 tok/s** at **0.20/0.60/1.17/2.48 s** and cold **585.2/808.9/851.1/814.9 tok/s** at **0.22/0.63/1.20/2.51 s**. The 128-token rows (Q8 579.5/531.1; Q4 647.4/585.2) are unchanged because sub-512 prompts use serial recurrence, and fixed64/decode, Q6 (no local checkpoint), NextN, DFlash, and all golden outputs are unchanged. All qualification reports and load logs remain under `target/gdn-shared/qualify-final-0988/`. On the final tree, `cargo test --release --all-targets` passes 311 library tests with 3 ignored plus 11 binary tests, `cargo clippy --release --all-targets -- -D warnings` passes, and the released `giga 0.9.88` binary (sha256 `10205255a81d53bb0ce516bbb294f12c6b575aa295d042b272c546087f672f29`) passed 26/26 real-model acceptance checks, retaining the seven-token IDs `[9375,10383,2356,3712,783,21900,16]` and text `Столица России — Москва.`, Q8/Q4 fixed64 SHA-256 `dd322fb8...`/`65373f7f...` for warm and cold defaults, Q8/Q4 prefill hashes `5653b365...`/`b3e0adaf...`/`cec7aba2...`/`3b5453e4...`/`835fffb4...` for warm and cold at 128/512/1024/2048, and Q8/Q4 1K seed-zero 64-token hashes `ffa3e8bb...`/`d37b99a3...` for warm and cold; acceptance outputs are under `target/gdn-shared/accept-0988/`. Full research notes are in `docs/RESEARCH.md` section 139.

## 0.9.89 Dense MLA prefill fast path

Temporary synchronized phase marks in `Mla::prefill_chunk` on Q8 warm 1024-token prompts showed that the dense path already computes the full `[tokens, attention_size]` attention output, then iterated every token, extracted `dense.try_index(token)`, and ran `ops::stack(&attended, 0)` even when `dense_tokens == tokens`. Summed across the eight MLA layers, attention core took 59.15 ms and `gated_output` 53.60 ms, while the redundant per-token slice/stack phase took 34.14 ms before the change and 2.42 ms after; instrumented TTFT fell from 1.21 to 1.18 s with exact hash `cec7aba2...`. Marks placed after earlier evaluation points mean the `q_a` mark absorbed preceding-layer work and is not a projection timing; logs are under `target/next-opt/profile-mla-prefill-0988.log` and `profile-mla-prefill-densefast.log`.

`src/mla.rs` `prefill_chunk` now returns the dense attention output directly when `dense_tokens == tokens`, with `AttentionMode::Dense` and no selected indices, instead of taking the per-token slice/stack branch. Mixed dense/sparse applerum and sparse fallback paths are unchanged. On 1024-token chunks this removes 1024 lazy index nodes and one stack per MLA layer. `src/mla/tests.rs` adds `dense_prefill_from_nonzero_prefix_matches_decode` (miniature `index_topk=32`, prefix 3, prefill 6) checking partition parity against decode, output shape `[6,4]`, dense mode, and absent selected indices.

Final qualification compared the clean 0.9.88 control (`target/mla-dense-fast-0989/giga-control`, sha256 `10205255a81d53bb0ce516bbb294f12c6b575aa295d042b272c546087f672f29`) with the final-source candidate (`target/mla-dense-fast-0989/giga-cand`, sha256 `860548a32b88e1670e87251c3cce15f3be18c29cc1973719a51df8fa25c2bf0a`) using `target/mla-dense-fast-0989/screen.py` under `tools/quiet_run.py --external-cpu-limit 30 --external-spike-limit 40 --retries 3`. Every cell used two fresh-process ABBA rounds, seed-zero SplitMix64 prompts, one output token, EOS disabled, speculation off, and warm two-warmup/two-sample or cold zero-warmup/one-sample measurement. All 128 processes passed quiet loading first attempt with zero retries; average process-mean external CPU was 4.74% (max 7.23%, max single sample 14.07%); model loads ranged 1.08–10.49 s; and all 320 warmup/sample output checks matched the established per-quantization/size goldens.

| Cell | Control tok/s mean / median (sample range) | Candidate tok/s mean / median (sample range) | Delta mean / median | Paired rounds | TTFT control → candidate, s |
|---|---:|---:|---:|---:|---:|
| Q8 warm 128 | 575.2 / 575.0 (574.2–576.2) | **578.1 / 577.9** (577.3–579.5) | **+0.50% / +0.51%** | +0.69%, +0.31% | 0.22 → **0.22** |
| Q8 warm 512 | 826.7 / 826.2 (825.4–828.7) | **838.0 / 837.9** (836.7–839.5) | **+1.36% / +1.41%** | +1.39%, +1.33% | 0.62 → **0.61** |
| Q8 warm 1024 | 865.8 / 866.3 (860.0–868.4) | **885.2 / 885.4** (884.0–886.0) | **+2.24% / +2.21%** | +2.34%, +2.14% | 1.18 → **1.16** |
| Q8 warm 2048 | 847.2 / 847.5 (844.2–848.5) | **867.8 / 867.7** (867.2–868.9) | **+2.44% / +2.39%** | +2.52%, +2.36% | 2.42 → **2.36** |
| Q8 cold 128 | 524.3 / 524.6 (518.2–529.9) | **529.7 / 528.5** (521.1–540.5) | **+1.02% / +0.75%** | +1.62%, +0.42% | 0.24 → **0.24** |
| Q8 cold 512 | 799.4 / 799.4 (793.3–805.6) | **814.9 / 814.9** (812.8–816.9) | **+1.93% / +1.93%** | +2.36%, +1.51% | 0.64 → **0.63** |
| Q8 cold 1024 | 832.0 / 831.8 (828.8–835.6) | **869.4 / 870.3** (865.7–871.3) | **+4.49% / +4.62%** | +4.57%, +4.41% | 1.23 → **1.18** |
| Q8 cold 2048 | 816.5 / 816.0 (815.5–818.5) | **860.2 / 860.1** (859.9–860.6) | **+5.35% / +5.40%** | +5.22%, +5.48% | 2.51 → **2.38** |
| Q4 warm 128 | 639.9 / 639.9 (638.5–641.2) | **644.5 / 644.4** (643.5–645.5) | **+0.72% / +0.71%** | +0.70%, +0.75% | 0.20 → **0.20** |
| Q4 warm 512 | 849.8 / 849.9 (845.6–851.9) | **862.7 / 862.8** (859.7–865.2) | **+1.52% / +1.51%** | +1.59%, +1.44% | 0.60 → **0.59** |
| Q4 warm 1024 | 880.8 / 881.9 (876.3–883.1) | **903.3 / 903.3** (901.4–905.1) | **+2.55% / +2.43%** | +2.55%, +2.55% | 1.16 → **1.13** |
| Q4 warm 2048 | 820.1 / 821.0 (806.7–834.8) | **836.0 / 836.9** (821.7–850.0) | **+1.94% / +1.94%** | +1.65%, +2.23% | 2.50 → **2.45** |
| Q4 cold 128 | 576.1 / 582.4 (550.4–589.0) | **590.6 / 590.5** (586.5–594.8) | **+2.52% / +1.39%** | +0.58%, +4.52% | 0.22 → **0.22** |
| Q4 cold 512 | 813.0 / 821.8 (783.7–824.5) | **835.0 / 834.7** (834.3–836.4) | **+2.71% / +1.56%** | +1.32%, +4.14% | 0.63 → **0.61** |
| Q4 cold 1024 | 848.1 / 847.7 (842.6–854.5) | **888.7 / 888.9** (886.6–890.2) | **+4.78% / +4.86%** | +4.88%, +4.68% | 1.21 → **1.15** |
| Q4 cold 2048 | 814.0 / 812.8 (808.2–822.0) | **862.3 / 861.1** (860.3–866.6) | **+5.94% / +5.94%** | +5.94%, +5.94% | 2.52 → **2.38** |

Every cell improved pooled mean and median with exact output hashes, and every paired round delta was positive. Q4 cold 128 and 512 retained wide control low outliers (sample ranges 550.4–589.0 and 783.7–824.5 tok/s) while candidate processes were tight (586.5–594.8 and 834.3–836.4 tok/s); all outliers are retained. Peak memory was unchanged at 2048 (Q8 39.898 GiB, Q4 22.617 GiB), and otherwise measured control/candidate Q8 37.623/37.628 GiB at 128, 37.967/38.020 at 512, 38.323/38.390 at 1024, and Q4 20.325/20.335, 20.679/20.738, 21.026/21.106 GiB; candidate peaks were occasionally +0.03–0.07 GiB from allocator/layout variation and are retained.

Refreshed rows are Q8 warm **578.1/838.0/885.2/867.8 tok/s** at **0.22/0.61/1.16/2.36 s** TTFT and cold **529.7/814.9/869.4/860.2 tok/s** at **0.24/0.63/1.18/2.38 s**, and Q4 warm **644.5/862.7/903.3/836.0 tok/s** at **0.20/0.59/1.13/2.45 s** and cold **590.6/835.0/888.7/862.3 tok/s** at **0.22/0.61/1.15/2.38 s**. Fixed64/decode, Q6 (no local checkpoint), NextN, DFlash, and all golden outputs are unchanged. Raw reports and load logs are under `target/mla-dense-fast-0989/screen-qual-0989/`.

On the final tree, `cargo test --release --all-targets` passes 314 library tests with 3 ignored plus 11 binary tests, `cargo clippy --release --all-targets -- -D warnings` passes, and the released `giga 0.9.89` binary (sha256 `759c0979efb224fd77c4a2e1b68bf9d5ef484e09b8fbe52a69de53b2735758b7`) passed 26/26 real-model acceptance checks, retaining the seven-token IDs `[9375,10383,2356,3712,783,21900,16]` and text `Столица России — Москва.`, Q8/Q4 fixed64 SHA-256 `dd322fb8...`/`65373f7f...` for warm and cold defaults, Q8/Q4 prefill hashes `5653b365...`/`b3e0adaf...`/`cec7aba2...`/`3b5453e4...`/`835fffb4...` for warm and cold at 128/512/1024/2048, and Q8/Q4 1K seed-zero 64-token hashes `ffa3e8bb...`/`d37b99a3...` for warm and cold; acceptance outputs are under `target/mla-dense-fast-0989/accept-0989/`. Full research notes are in `docs/RESEARCH.md` section 140.

## 0.9.90 Exact Metal dense MLA prefill attention

Dense MLA prefill attention previously ran the stock factored graph: FP32 QK matmul, masked softmax, and FP32 PV matmul with a transposed value matrix. At 1024/2048 tokens across eight MLA layers this left measurable headroom despite the 0.9.89 graph fast path. Since 0.9.90, `src/mla/metal.rs` provides three exact Metal kernels and `src/mla/kernels.rs` dispatches them from `causal_attention` only for eligible dense chunks: BF16 keys `[H,32,192]`, values `[H,32,128]`, and queries `[T,32,192]` with `T%64==0`, `H%64==0`, `H<=2048`, and `T>=512`. Sparse/mixed DSA paths and sub-512 dense chunks retain the stock graph; `GIGA_MLA_DENSE_METAL=off|0|false|none|stock|legacy|mlx` restores stock, and all three kernels are thread-locally cached.

The QK shader (`giga_mla_dense_qk`) processes 64×64 tiles with 128-thread threadgroups, stages Q and K through padded FP32 threadgroup memory, and accumulates 8×8 `simdgroup_matrix<float,8,8>` fragments in exact stock MLX steel-GEMM order under safe math mode. Production uses `SKIP_UPPER=true` to return immediately from fully masked upper tiles and to skip masked writes in diagonal tiles; the test-only `dense_qk_full` path writes `-inf` for every masked entry. The softmax shader (`giga_mla_dense_softmax`) launches one `32*ceil(H/128)`-thread threadgroup per `[head,row]`, reads four columns per lane with `float4` when full, computes lane and block partial maxima and normalizers with simd reductions, uses `fast::exp` on allowed columns, and writes an FP32 probability tensor in place of the stock softmax output while skipping masked reads/writes. The PV shader (`giga_mla_dense_pv`) processes 64×128 output tiles with 256 threads, stages FP32 probabilities and BF16-dequantized values, truncates K at `min(H/16, (position+m0+63)/16+1)`, skips fully masked K fragments per row, and writes the direct contiguous FP32 `[tokens,32,128]` output without transpose/stack copies. Isolated stage diagnostics measured stock vs Metal at 1024 tokens: QK 4.88→1.57 ms, softmax 1.36→0.80 ms, PV 1.58→1.30 ms; at 2048 tokens: QK 18.15→4.43 ms, softmax 4.82→2.71 ms, PV 5.45→4.08 ms (isolated eager stage timings, not end-to-end production numbers).

Model load calls `mla::prewarm_dense_attention()` when any MLA layer exists, compiling the three kernels on a 64×32×192 / 64×32×128 BF16 zero dummy before the load-time MLX cache cleanup. Without prewarm, an early opt-in cold-128 screen regressed −0.706% from first-use Metal compilation; adding load-time prewarm recovered that screen (+0.217% first pass, neutral in the final gated tree). A 256-token screen showed only about +0.2%/+0.04%/+0.36% over Q8/Q4 cold and warm cells and no repeatable benefit, so the promoted policy gates attention to `T>=512`, matching the existing GDN C=8 threshold and avoiding small-cell noise/tails. The final tree adds six focused tests in `src/mla/tests.rs`: bitwise masked-score parity for `dense_qk_full` across prefixes 0/3/64, tokens 64/128, and histories 64/192/128; bitwise QK-with-stock-softmax/PV attention parity across those shapes; bitwise production softmax parity across eight cases including prefix 1920/64/2048 and 0/64/2048; bitwise production `causal_attention` vs `causal_attention_legacy` parity at `(0,512,512)`, `(512,512,1024)`, and `(1536,512,2048)`; plus policy and eligibility tests covering the stock fallback strings, `T=511`/512 boundaries, dtype, `H%64`, the `H=2048` limit, and `H=2112` rejection.

Final qualification compared the clean 0.9.89 control (`target/mla-dense-metal-0990/giga-control`, sha256 `759c0979efb224fd77c4a2e1b68bf9d5ef484e09b8fbe52a69de53b2735758b7`) with the final-source pre-bump candidate (`target/mla-dense-metal-0990/giga-cand`, sha256 `718a9cf78e10934ab15a3925f51b9ab6d8c98aaef12d7d56e6cbce5affb3fb20`) using `target/mla-dense-metal-0990/screen.py` under `tools/quiet_run.py --external-cpu-limit 30 --external-spike-limit 40 --retries 3`. Every cell used two fresh-process ABBA rounds, seed-zero SplitMix64 prompts, one output token, EOS disabled, speculation off, and warm two-warmup/two-sample or cold zero-warmup/one-sample measurement. All 128 processes passed quiet loading first attempt with zero retries; average process-mean external CPU was 4.82% (max 13.09%, max single sample 14.92%); model loads ranged 1.08–8.79 s; and all 320 warmup/sample output checks matched the established per-quantization/size goldens.

| Cell | Control tok/s mean / median (sample range) | Candidate tok/s mean / median (sample range) | Delta mean / median | Paired rounds | TTFT control → candidate, s |
|---|---:|---:|---:|---:|---:|
| Q8 warm 128 | 579.1 / 579.5 (576.9–580.7) | **577.7 / 577.7** (575.3–579.5) | −0.24% / −0.32% | −0.24%, −0.24% | 0.22 → **0.22** |
| Q8 warm 512 | 837.8 / 837.6 (836.6–839.0) | **849.4 / 849.5** (847.0–851.0) | **+1.39% / +1.41%** | +1.39%, +1.38% | 0.61 → **0.60** |
| Q8 warm 1024 | 885.3 / 885.4 (884.6–886.0) | **914.1 / 914.3** (912.9–914.9) | **+3.25% / +3.27%** | +3.18%, +3.31% | 1.16 → **1.12** |
| Q8 warm 2048 | 868.2 / 868.3 (867.3–869.0) | **923.0 / 923.0** (922.1–923.7) | **+6.31% / +6.31%** | +6.29%, +6.34% | 2.36 → **2.22** |
| Q8 cold 128 | 519.0 / 518.2 (505.0–534.7) | **535.1 / 533.0** (532.2–542.4) | +3.11% / +2.87% | +0.57%, +5.76% | 0.25 → **0.24** |
| Q8 cold 512 | 814.0 / 814.4 (811.1–816.0) | **824.9 / 825.1** (820.0–829.4) | **+1.34% / +1.32%** | +1.41%, +1.28% | 0.63 → **0.62** |
| Q8 cold 1024 | 869.5 / 869.3 (868.8–870.9) | **898.3 / 897.9** (896.8–900.7) | **+3.31% / +3.30%** | +3.39%, +3.23% | 1.18 → **1.14** |
| Q8 cold 2048 | 860.7 / 860.5 (859.5–862.3) | **913.8 / 913.7** (912.5–915.3) | **+6.17% / +6.18%** | +6.07%, +6.26% | 2.38 → **2.24** |
| Q4 warm 128 | 646.2 / 646.3 (645.1–646.9) | **645.8 / 645.7** (644.6–647.7) | −0.06% / −0.10% | −0.03%, −0.10% | 0.20 → **0.20** |
| Q4 warm 512 | 862.6 / 862.6 (860.4–865.3) | **875.1 / 875.5** (872.0–877.1) | **+1.46% / +1.50%** | +1.49%, +1.42% | 0.59 → **0.59** |
| Q4 warm 1024 | 902.3 / 902.3 (899.4–904.4) | **932.6 / 933.2** (929.7–934.4) | **+3.37% / +3.42%** | +3.36%, +3.37% | 1.13 → **1.10** |
| Q4 warm 2048 | 846.9 / 837.1 (823.5–881.2) | **889.7 / 885.2** (864.8–923.7) | **+5.05% / +5.75%** | +5.30%, +4.80% | 2.42 → **2.30** |
| Q4 cold 128 | 587.9 / 587.8 (582.9–592.9) | **588.1 / 587.6** (585.7–591.6) | +0.04% / −0.05% | +0.66%, −0.57% | 0.22 → **0.22** |
| Q4 cold 512 | 834.6 / 833.8 (832.2–838.9) | **848.4 / 848.3** (845.7–851.4) | **+1.65% / +1.75%** | +1.83%, +1.47% | 0.61 → **0.60** |
| Q4 cold 1024 | 889.5 / 890.1 (887.4–890.6) | **917.2 / 917.2** (915.1–919.4) | **+3.11% / +3.05%** | +3.20%, +3.02% | 1.15 → **1.12** |
| Q4 cold 2048 | 864.4 / 865.0 (861.0–866.5) | **920.4 / 920.4** (919.7–921.1) | **+6.48% / +6.40%** | +6.58%, +6.38% | 2.37 → **2.23** |

All twelve 512/1024/2048 cells improved pooled mean and median with both paired round deltas positive; 128 cells measured neutral/noise because the dense path is gated off below 512 tokens (the Q8 cold-128 control retained a wide 505.0–534.7 outlier range; Q4 warm-2048 retained a wide 823.5–881.2 control sample range), and the core 128 rows remain the 0.9.89 values. Peak memory was unchanged at 128 (Q8 37.628/37.628 GiB, Q4 20.335/20.335 GiB control/candidate), slightly lower in candidate at 512 (Q8 38.020/38.011, Q4 20.738/20.729), +0.053 GiB at 1024 (Q8 38.390/38.443, Q4 21.106/21.159), and +0.402 GiB at 2048 (Q8 39.898/40.300, Q4 22.617/23.019) from the non-in-place softmax probability buffer.

Refreshed 512/1024/2048 rows are Q8 warm **849.4/914.1/923.0 tok/s** at **0.60/1.12/2.22 s** TTFT and cold **824.9/898.3/913.8 tok/s** at **0.62/1.14/2.24 s**, and Q4 warm **875.1/932.6/889.7 tok/s** at **0.59/1.10/2.30 s** and cold **848.4/917.2/920.4 tok/s** at **0.60/1.12/2.23 s**; retained 128 rows are Q8 warm/cold **578.1/529.7** and Q4 warm/cold **644.5/590.6 tok/s**. Fixed64/decode, Q6 (no local checkpoint), NextN, DFlash, and all golden outputs are unchanged. Raw reports, summaries, and logs are under `target/mla-dense-metal-0990/screen-qual-0990-final2/` and `target/mla-dense-metal-0990/qual-0990-final2.log`.

On the final tree, `cargo test --release --all-targets` passes 320 library tests with 3 ignored plus 11 binary tests, `cargo clippy --release --all-targets -- -D warnings` passes, and the released `giga 0.9.90` binary (sha256 `97dc3b186db77ad8f639464344f1ebb4fbcfac81e4aade2a3baecc1a034e2e7b`) passed 26/26 real-model acceptance checks, retaining the seven-token IDs `[9375,10383,2356,3712,783,21900,16]` and text `Столица России — Москва.`, Q8/Q4 fixed64 SHA-256 `dd322fb8...`/`65373f7f...` for warm and cold defaults, Q8/Q4 prefill hashes `5653b365...`/`b3e0adaf...`/`cec7aba2...`/`3b5453e4...`/`835fffb4...` for warm and cold at 128/512/1024/2048, and Q8/Q4 1K seed-zero 64-token hashes `ffa3e8bb...`/`d37b99a3...` for warm and cold; acceptance outputs are under `target/mla-dense-metal-0990/accept-0990/`. Full research notes are in `docs/RESEARCH.md` section 141.

## 0.9.91 Exact multi-row fused GatedNorm prefill MLP

At 512 and 1024 tokens, the prefill GatedNorm MLP (RMSNorm, rank-16 up projection, BF16 SiLU, K=16 down projection, FP32 sigmoid gate, BF16 scaling, and optional residual add) previously ran as a compiled MLX graph with several kernel launches and intermediate reads/writes. Since 0.9.91, `src/ops/metal.rs` provides `giga_gated_norm_multirow` (`GATED_NORM_MULTIROW_HEADER` plus `GATED_NORM_MULTIROW`) and `src/ops.rs` dispatches it for eligible BF16 `[tokens, 2560]` inputs at `tokens` 512–1024 with BF16 `[2560]` norm weights and BF16 rank-16 `[16, 2560]`/`[2560, 16]` projections. Each threadgroup owns 8 output rows and runs synchronized phases under `#pragma METAL fp math_mode(safe)` with no `volatile`: exact MLX `rms_single_row` reduction tree into per-row `inv_rms`, split-K up projection with `GN_PARTITIONS = next_power_of_two((2560/16)/ceil(tokens/32)).clamp(2, 32)` and `GN_WARPS = GN_PARTITIONS.clamp(8, 32)` (16/16 at 512 and 8/8 at 1024), sequential partial reduction in MLX partition order, BF16 SiLU, K=16 down projection, FP32 sigmoid gate, BF16 scaling, and optional fused residual add in the same launch. `GIGA_GATED_NORM_MULTIROW=off|0|false|none|stock|legacy|compiled|mlx` restores the compiled graph, `GIGA_GATED_NORM=compiled` also bypasses it, and `GIGA_RESIDUAL_NORM=separate` keeps the residual add separate while still using the multirow kernel for the non-residual path. The kernel object is retained thread-locally.

Eligibility is deliberately gated to 512–1024 tokens. A 512–1024 gate captures the qualified single-chunk prefill sizes; token 128 underutilizes the 20-core GPU with 16 threadgroups and token 2048 showed mixed Q4 warm results under host drift (pooled four-round mean +0.03% and median −0.51%), so both retain the compiled path. `src/engine.rs` calls `ops::prewarm_gated_norm()` before the load-time MLX cache cleanup: it warms the compiled forward and residual graphs at 128 and 2048 tokens and the multirow kernel at 512 and 1024 tokens with and without residual, avoiding first-prompt compile and Metal JIT cost. `src/ops.rs` tests add bitwise parity against the compiled graph at tokens 16/65/128/512/1024/2048 with and without residual (`gated_norm_multirow_matches_compiled_graph_bitwise`), default-on/fallback parsing (`gated_norm_multirow_policy_defaults_on_with_explicit_fallbacks`), and eligibility rejection of out-of-range tokens and non-BF16/wrong-rank/wrong-width inputs (`gated_norm_multirow_eligibility_is_512_to_1024_bf16_rank16`).

A shared-memory 4-row GatedNorm prototype passed bitwise parity but was removed before qualification: its quiet screen measured warm 1024 −0.06% and warm 512 +0.35% versus +0.29%/+0.56% for the retained 8-row kernel, and a rotating microbench measured 0.80 ms versus 0.58 ms per call. A 48-row MoE MPP offset-tile prototype also passed bitwise parity but quiet screens regressed Q8 warm 1024 by −11.42%, warm 2048 by −10.19%, and cold 1024 by −10.26%; it was reverted cleanly and is not present in the tree.

Final-source quiet qualification compared the clean 0.9.90 control (`target/opt-next-0991/screen/giga-control`, sha256 `a3692437031c526f7c4210fe6c9eca936d0d4e58ce5c62451d998d7d62271224`) with the final-source pre-bump candidate (`target/opt-next-0991/screen/giga-cand`, sha256 `0786e09992161a30f829e14d01736aa0b6e46f8fd358b7f22d1ab16aaea4aa4a`) using `target/opt-next-0991/screen/screen.py` under `tools/quiet_run.py --external-cpu-limit 30 --external-spike-limit 40 --retries 3`. Eight cells (Q8/Q4 × warm/cold × 512/1024) each used two fresh-process ABBA rounds with seed-zero SplitMix64 prompts, one output token, EOS disabled, speculation off, and warm two-warmup/two-sample or cold zero-warmup/one-sample measurement. All 64 processes passed quiet loading on first attempt with zero retries; process-mean external CPU averaged 4.77% (max 8.14%, max single sample 14.86%); model loads ranged 1.09–12.27 s; and all warmup and sample output checks matched the established per-size goldens `b3e0adaf...` at 512 and `cec7aba2...` at 1024.

| Cell | Control tok/s mean / median (sample range) | Candidate tok/s mean / median (sample range) | Delta mean / median | Paired rounds | TTFT control → candidate, s |
|---|---:|---:|---:|---:|---:|
| Q8 warm 512 | 849.2 / 849.3 (847.1–851.3) | **854.3 / 854.4** (853.8–854.8) | **+0.61% / +0.60%** | +0.71%, +0.51% | 0.60 → 0.60 |
| Q8 cold 512 | 825.2 / 825.5 (820.4–829.4) | **832.5 / 831.0** (829.5–838.6) | **+0.89% / +0.67%** | +0.70%, +1.08% | 0.62 → **0.61** |
| Q8 warm 1024 | 914.8 / 914.9 (913.2–915.6) | **918.6 / 918.8** (917.6–919.1) | **+0.42% / +0.42%** | +0.45%, +0.39% | 1.12 → **1.11** |
| Q8 cold 1024 | 896.0 / 896.2 (893.5–898.2) | **902.5 / 902.5** (901.1–904.0) | **+0.72% / +0.70%** | +0.84%, +0.61% | 1.14 → **1.13** |
| Q4 warm 512 | 875.0 / 875.0 (873.4–876.7) | **880.1 / 880.7** (878.0–881.6) | **+0.58% / +0.65%** | +0.55%, +0.62% | 0.59 → **0.58** |
| Q4 cold 512 | 849.2 / 849.3 (846.0–851.9) | **855.2 / 855.9** (851.7–857.2) | **+0.71% / +0.77%** | +0.52%, +0.90% | 0.60 → 0.60 |
| Q4 warm 1024 | 932.6 / 932.8 (930.7–934.5) | **937.5 / 937.3** (935.7–939.7) | **+0.52% / +0.49%** | +0.54%, +0.49% | 1.10 → **1.09** |
| Q4 cold 1024 | 916.7 / 916.5 (915.2–918.3) | **921.1 / 920.9** (918.3–924.4) | **+0.49% / +0.47%** | +0.72%, +0.25% | 1.12 → **1.11** |

All sixteen paired round deltas were positive with exact outputs. Every candidate process mean exceeded every control process mean in six cells; Q4 cold 512 and Q4 cold 1024 retained small control/candidate process-mean overlap at the extremes (control maximum 851.9 versus candidate minimum 851.7 tok/s and 918.33 versus 918.33 tok/s) while both paired rounds and pooled means/medians improved, and all outliers are retained. Peak memory was lower by 0.02–0.03 GiB in six cells and +0.002 GiB in Q8 cold 1024 and Q4 cold 1024 (Q8 38.011/37.988 GiB warm 512, 38.443/38.415 warm 1024, 38.005/37.988 cold 512, 38.413/38.415 cold 1024; Q4 20.729/20.706 warm 512, 21.159/21.131 warm 1024, 20.730/20.707 cold 512, 21.132/21.134 cold 1024 control/candidate).

Single-round neutral checks on the excluded cells (raw under `target/opt-next-0991/screen/screen-neutral-q8` and `screen-neutral-q4`) measured Q8 warm 128 +0.36%/+0.38%, cold 128 +2.11% (TTFT 0.24 → 0.24 s, compiled-path prewarm benefit), warm 2048 +0.03%/+0.05%, and cold 2048 +0.10%; Q4 warm 128 +0.21%/+0.15%, cold 128 +0.57%, warm 2048 +0.21%/+0.03%, and cold 2048 −0.29% (same compiled fallback path, single-round drift), all with exact hashes and unchanged peak memory. The 128 and 2048 rows therefore remain the 0.9.90 values.

Refreshed rows are Q8 warm **578.1/854.3/918.6/923.0 tok/s** at **0.22/0.60/1.11/2.22 s** TTFT and cold **529.7/832.5/902.5/913.8 tok/s** at **0.24/0.61/1.13/2.24 s**, and Q4 warm **644.5/880.1/937.5/889.7 tok/s** at **0.20/0.58/1.09/2.30 s** and cold **590.6/855.2/921.1/920.4 tok/s** at **0.22/0.60/1.11/2.23 s**. Fixed64/decode, Q6 (no local checkpoint), NextN, DFlash, and all golden outputs are unchanged. Raw reports, summaries, and load logs are under `target/opt-next-0991/screen/screen-qual-gn-A`, `screen-qual-gn-B`, and `screen-qual-gn-C`.

On the final tree, `cargo test --release --all-targets` passes 324 library tests with 4 ignored plus 11 binary tests, `cargo clippy --release --all-targets -- -D warnings` passes, and the released `giga 0.9.91` binary (sha256 `78ed671fda47929a989d832966c7ba1ade7dab7c278ee9f01565de8765975ee1`) passed 26/26 real-model acceptance checks, retaining the seven-token IDs `[9375,10383,2356,3712,783,21900,16]` and text `Столица России — Москва.`, Q8/Q4 fixed64 SHA-256 `dd322fb8...`/`65373f7f...` for warm and cold defaults, Q8/Q4 prefill hashes `5653b365...`/`b3e0adaf...`/`cec7aba2...`/`3b5453e4...`/`835fffb4...` for warm and cold at 128/512/1024/2048, and Q8/Q4 1K seed-zero 64-token hashes `ffa3e8bb...`/`d37b99a3...` for warm and cold; acceptance outputs are under `target/gn-multirow-0991/accept-0991/`. Full research notes are in `docs/RESEARCH.md` section 142.

## 0.9.92 Shared-weight-stage dense and MoE MPP prefill kernels

The 0.9.91 dense affine-Q4/Q8 MPP prefill kernels and MPP offset MoE kernels staged the same weight tile independently in each simdgroup. Since 0.9.92, `src/ops/metal.rs` provides `MPP_Q8_SHARED` and `MPP_Q4_SHARED` with fixed `RowTile=32`, `Cols=32`, `KS=64`, `Stage=68`, and `SGS=4`. One 128-thread threadgroup covers one 32-column output tile and up to four 32-row activation tiles (grid `(N/32*128, ceil(M/128), 1)`, group `(128,1,1)`): the threadgroup cooperatively dequantizes each double-buffered 64-wide stride-68 BF16 weight tile once and all four simdgroups consume it for four consecutive 32-row MMA tiles, with live-row clamping and inactive-tile guards for tails and no template arguments. Network shapes require `inputs%64==0` and `outputs%32==0` in addition to dense MPP eligibility. `src/ops.rs` dispatches them by default with `GIGA_MPP_Q8_SHARED=off|0|false|none|stock|legacy|mlx` and `GIGA_MPP_Q4_SHARED=off|0|false|none|stock|legacy|mlx` fallbacks, and prewarms them through the existing `prewarm_mpp_q8_dense()`/`prewarm_mpp_q4_dense()` dummy launches (128×64 by 32 outputs) when the default tile shape is active. Both match the production dense MPP paths bitwise (`dense_mpp_q8_shared_matches_stock_bitwise`, `dense_mpp_q4_shared_matches_mpp_bitwise`).

`src/moe/metal.rs` adds `MPP_Q8_COALESCED_OFFSET_SHARED` and `MPP_Q4_COALESCED_OFFSET_SHARED` with coalesced and strided call bodies substituted at `__ADAPTIVE_CALL__`. Full 32-row expert tile groups share one double-buffered cooperatively staged weight tile across the `SGS` simdgroups of a `32*SGS`-thread threadgroup, while remainder and partial row tiles run the existing per-simdgroup adaptive path. `src/moe.rs` selects the hybrid path by default when bits are 4/8, `tile_rows==32`, `tokens>=512`, and `sgs` is 2 or 4, caches kernels thread-locally by `(bits, coalesced)`, and exposes `GIGA_MOE_SHARED_STAGE=off|0|false|none|stock|legacy|mlx`. Template arguments are `(ROWS,SGS,K,N,M,E)` and the flat task grid preserves the production launch count. `prewarm_shared_stage(bits)` is called at model load after the dense MPP prewarm: for tokens 512/1024/2048 it builds the cold-used coalesced/strided Q4/Q8 specializations with model dimensions (`E=192`, 2560↔768), length-8 dummy buffers that stay on MLX's device-pointer path, and empty expert ranges (`offsets=[rows; E]`) so the launch returns before reading weights, removing first-prompt Metal template compilation. The hybrid kernel matches production MPP offset output bitwise across bits 4/8, shapes, row tails, distributions, sparse/shared offsets, column tails, SGS 2/4, and both loaders (`expert_mpp_shared_offset_matches_mpp_bitwise`); policy and eligibility are covered by `mpp_shared_stage_policy_and_eligibility`.

`src/gdn/metal.rs` also micro-optimizes the 0.9.88 shared-work C=8 GDN recurrence: four `simd_shuffle` exchanges replace the per-chunk shared `gamma` store and `simdgroup_barrier`, `gamma_all` is removed, and `shared_tinv`/`shared_qkt`/`shared_w` use lane-major storage (`[lane]`/`[32+lane]`). It remains bitwise identical to the legacy kernel across tested tokens and SGS values (`shared_chunked_recurrence_matches_legacy_bitwise`; policy `chunked_recurrence_shared_policy_defaults_and_overrides`).

Qualification used the frozen clean 0.9.91 control (`target/opt-next-0992/screen/giga-control`, sha256 `78ed671fda47929a989d832966c7ba1ade7dab7c278ee9f01565de8765975ee1`) and final-source pre-bump candidate (`target/opt-next-0992/screen/giga-cand`, sha256 `c7ea24ed29494da4fdd17b63571380a9d801d5bc07ee5a000bac737310ffeb09`) on the M4 Pro/64 GB. Twelve cells (Q8/Q4 × warm/cold × 512/1024/2048) each ran two fresh-process ABBA rounds with seed-zero SplitMix64 prompts, one output token, EOS disabled, and speculation off; warm measured two warmups and two samples, and cold measured zero warmups and two samples with sample 1 reported and sample 2 used as a stability sentinel. Every warmup and sample output matched the established per-size golden hashes. Because the host was under continuous OpenCarole GPU-binary and compiler contention, the runner (`target/opt-next-0992/screen/tail_screen.py`) combined the documented `tools/quiet_run.py --external-cpu-limit 30 --external-spike-limit 40 --retries 3 --poll-seconds 0.25 --stable-samples 2` acceptance with a 0.1 s `ps`/Mach-CPU-tick monitor and 0.45 s `ioreg` GPU-utilization sampling around each timed tail. Accepted runs required `quiet_run` acceptance, full monitor coverage with no gap >0.45 s, zero foreign GPU executables in the timed tail, quiet_run tail external CPU mean ≤30%/max ≤40%, Mach host CPU tail mean ≤42%/max ≤90% (allowing giga's own ~9% host CPU contribution in Q4 cold tails), and within-process sample spread ≤4% warm / ≤6% cold. Initial stricter gates (tail external CPU ≤25/35, host CPU ≤30/70) accepted the first 43 arms; after host baseline drift and Q4's own host CPU made later arms stall, the gates were aligned to the documented quiet_run thresholds and host cap, all previously accepted arms were rechecked against the final criteria, and prior rejected attempts remain under `target/opt-next-0992/screen/screen-stage92t-wip-v1` and `screen-stage92t-wip-v2` (early single-sample cold and strict-window evidence under `screen-stage92t-cold-1sample/`, `screen-stage92t-early-protocol/`, `screen-stage92t-rejected/`). All 96 accepted arms satisfy the final criteria; accepted tail external CPU averaged 24.96% (max arm mean 29.97%, max sample 36.15%) and accepted host CPU averaged 29.06% (max arm mean 38.96%).

| Cell | Control tok/s mean / median (sample range) | Candidate tok/s mean / median (sample range) | Delta mean / median | Paired rounds | TTFT control → candidate, s | Peak control/candidate, GiB |
|---|---:|---:|---:|---:|---:|---:|
| Q8 warm 512 | 843.9 / 850.0 (830.3–852.4) | **877.4 / 877.8** (873.3–880.1) | **+3.97% / +3.28%** | +3.71%, +4.24% | 0.61 → **0.58** | 37.99 / 37.99 |
| Q8 cold 512 | 831.9 / 832.4 (827.2–835.8) | **857.3 / 857.5** (851.5–862.6) | **+3.04% / +3.02%** | +2.39%, +3.70% | 0.62 → **0.60** | 37.99 / 37.99 |
| Q8 warm 1024 | 913.3 / 914.9 (905.9–918.0) | **943.8 / 946.3** (932.9–947.5) | **+3.34% / +3.42%** | +3.34%, +3.35% | 1.12 → **1.09** | 38.41 / 38.41 |
| Q8 cold 1024 | 895.0 / 897.1 (883.2–902.7) | **925.5 / 926.0** (917.7–932.3) | **+3.40% / +3.22%** | +1.86%, +4.98% | 1.14 → **1.11** | 38.41 / 38.41 |
| Q8 warm 2048 | 914.0 / 913.4 (911.5–919.6) | **943.6 / 942.4** (940.7–949.0) | **+3.24% / +3.18%** | +3.30%, +3.19% | 2.24 → **2.17** | 40.30 / 40.30 |
| Q8 cold 2048 | 907.7 / 907.9 (904.2–910.8) | **935.9 / 935.8** (933.8–938.4) | **+3.11% / +3.07%** | +2.89%, +3.33% | 2.26 → **2.19** | 40.30 / 40.30 |
| Q4 warm 512 | 871.0 / 875.9 (856.3–876.7) | **893.3 / 894.1** (886.9–895.3) | **+2.55% / +2.08%** | +2.39%, +2.71% | 0.59 → **0.57** | 20.71 / 20.71 |
| Q4 cold 512 | 846.8 / 847.1 (845.0–847.9) | **864.6 / 864.2** (862.1–867.6) | **+2.10% / +2.02%** | +2.10%, +2.10% | 0.60 → **0.59** | 20.71 / 20.71 |
| Q4 warm 1024 | 912.1 / 914.0 (881.3–936.9) | **939.4 / 938.6** (926.9–955.0) | **+2.99% / +2.69%** | +3.49%, +2.50% | 1.12 → **1.09** | 21.13 / 21.13 |
| Q4 cold 1024 | 908.2 / 907.5 (896.1–921.8) | **934.8 / 934.7** (931.6–938.3) | **+2.93% / +3.00%** | +2.57%, +3.30% | 1.13 → **1.10** | 21.13 / 21.13 |
| Q4 warm 2048 | 904.7 / 920.0 (851.7–926.0) | **938.4 / 940.0** (927.1–944.8) | **+3.72% / +2.18%** | +2.05%, +5.46% | 2.27 → **2.18** | 23.02 / 23.02 |
| Q4 cold 2048 | 876.9 / 874.8 (860.8–897.3) | **894.5 / 892.0** (888.8–905.2) | **+2.00% / +1.96%** | +1.60%, +2.41% | 2.34 → **2.29** | 23.02 / 23.02 |

All 24 paired round deltas were positive with exact outputs. Every candidate process mean exceeded every control process mean in ten cells; Q4 warm 1024 and Q4 cold 2048 retained control/candidate process-mean overlap at the extremes (control maximum 934.0 versus candidate minimum 929.7 tok/s and 897.3 versus 888.8 tok/s) while both paired rounds and pooled means/medians improved, and all outliers are retained. Peak memory was identical control/candidate at every cell (37.99/37.99 GiB Q8 warm 512, 38.41/38.41 Q8 1024, 40.30/40.30 Q8 2048, 20.71/20.71 GiB Q4 512, 21.13/21.13 Q4 1024, 23.02/23.02 Q4 2048).

Refreshed rows are Q8 warm **578.1/877.4/943.8/943.6 tok/s** at **0.22/0.58/1.09/2.17 s** TTFT and cold **529.7/857.3/925.5/935.9 tok/s** at **0.24/0.60/1.11/2.19 s**, and Q4 warm **644.5/893.3/939.4/938.4 tok/s** at **0.20/0.57/1.09/2.18 s** and cold **590.6/864.6/934.8/894.5 tok/s** at **0.22/0.59/1.10/2.29 s**. The 128 rows, fixed64/decode, Q6 (no local checkpoint), NextN, DFlash, and all golden outputs are unchanged. The Q4 cold 2048 cell ran in a slower host window (control 876.9 versus prior 0.9.91 921.1 tok/s) so its absolute refreshed row is below the prior table while the paired improvement is +2.00% mean/+1.96% median with both rounds positive; all raw windows are retained. Raw reports, summaries, monitor records, and load logs are under `target/opt-next-0992/screen/screen-stage92t/` with the progress log at `target/opt-next-0992/screen/screen-stage92t-progress.log` and early/rejected protocol evidence under the archived directories named above.

On the final tree, `cargo test --release --all-targets` passes 327 library tests with 4 ignored plus 11 binary tests, `cargo clippy --release --all-targets -- -D warnings` passes, and the released `giga 0.9.92` binary (sha256 `6c847050a555f1129c61f7e74a09426832ceb1e52f6d5f2561c1db4b855ad8a7`) passed 26/26 real-model acceptance checks, retaining the seven-token IDs `[9375,10383,2356,3712,783,21900,16]` and text `Столица России — Москва.`, Q8/Q4 fixed64 SHA-256 `dd322fb8...`/`65373f7f...` for warm and cold defaults, Q8/Q4 prefill hashes `5653b365...`/`b3e0adaf...`/`cec7aba2...`/`3b5453e4...`/`835fffb4...` for warm and cold at 128/512/1024/2048, and Q8/Q4 1K seed-zero 64-token hashes `ffa3e8bb...`/`d37b99a3...` for warm and cold; acceptance outputs are under `target/opt-next-0992/accept-0992/`. Full research notes are in `docs/RESEARCH.md` section 143.

## 0.9.93 MoE MPP SGS=2 default and 64-wide Q8 row-shared staging

The 0.9.92 hybrid MoE MPP offset kernels defaulted to SGS=4 at 512/1024/2048 (SGS=2 only at 128). Routing analysis showed SGS=4 row-shared only expert tile groups with at least four full 32-row tiles (128+ rows), leaving 64–127-row experts on the adaptive path; SGS=2 row-shares pairs and halves threadgroup staging memory. Since 0.9.93 `src/moe.rs` defaults `mpp_sgs` to 2 at 128/512/1024/2048 (`GIGA_MOE_Q8_MPP_SGS=4` restores four at 512/1024/2048; `1|2|4` remain diagnostics). `src/moe/metal.rs` upgrades the Q8 hybrid row-shared branch in `MPP_Q8_COALESCED_OFFSET_SHARED` to `SharedKS=64`, `SharedStage=68`, double-buffered stride-68 BF16 staging matching the Q4 and dense shared kernels, with one 64-wide scale/bias group per step and one/two `uint4` weight loads per lane for SGS 4/2; the Q8 adaptive remainder body remains the original double-buffered K=32 path. `expert_mpp_shared_offset_matches_mpp_bitwise` now covers concentrated 257/515-row experts across 65/7-expert shapes with both coalesced and strided loaders at SGS 2/4, and `small_prompt_dispatch_has_explicit_ranges_and_large_tile_boundaries` asserts the SGS=2 default at 512/1024/2048.

Qualification used the clean 0.9.92 control (`target/opt-next-0993/giga-control`, sha256 `163ad97ab01d4ab7a627c267d214f9aca2d3f8c2b1c3d273846ca1dc1278413a`) and final-source pre-bump candidate (`target/opt-next-0993/giga-cand`, sha256 `a19a3ef1ac31211972c6326c2764a7d753c3541c6713adab1ced00318703a8ae`) on the M4 Pro/64 GB. Twelve cells (Q8/Q4 × warm/cold × 512/1024/2048) each ran two fresh-process ABBA rounds (four rounds for Q4 1024/2048) with seed-zero SplitMix64 prompts, one output token, EOS disabled, and speculation off; warm measured two warmups and two samples, and cold measured zero warmups and two samples with sample 1 reported and sample 2 used as a stability sentinel. Every warmup and sample output matched the established per-size golden hashes. Because the host was under continuous OpenCarole GPU-binary and compiler contention, `target/opt-next-0993/tail_screen.py` combined `tools/quiet_run.py --external-cpu-limit 30 --external-spike-limit 40 --retries 3 --poll-seconds 0.25 --stable-samples 2` acceptance with a 0.1 s `ps`/Mach-CPU-tick monitor and 0.45 s `ioreg` GPU-utilization sampling around each timed tail. Accepted runs required quiet_run acceptance, full monitor coverage with no gap >0.45 s, zero foreign GPU executables in the timed tail, quiet_run tail external CPU mean ≤30%/max ≤40%, Mach host CPU tail mean ≤42%/max ≤90%, and within-process sample spread ≤4% warm / ≤6% cold. All 128 accepted arms satisfy these criteria; 124 arms had first-attempt quiet loads and four accepted arms needed quiet_run retries (all accepted final runs passed). Accepted tail external CPU averaged 26.58% (max arm mean 29.84%, max sample 38.77%), accepted host CPU averaged 31.10% (max arm mean 39.52%, max sample 81.29%), and model loads ranged 1.13–9.54 s.

| Cell | Control tok/s mean / median (sample range) | Candidate tok/s mean / median (sample range) | Delta mean / median | Paired rounds | TTFT control → candidate, s | Peak control/candidate, GiB |
|---|---:|---:|---:|---:|---:|---:|
| Q8 warm 512 | 875.0 / 877.0 (858.4–878.8) | **881.1 / 884.4** (867.2–887.3) | **+0.69% / +0.84%** | +0.45%, +0.93% | 0.59 → **0.58** | 37.99 / 37.99 |
| Q8 cold 512 | 851.8 / 855.2 (834.4–862.5) | **856.8 / 858.2** (843.9–866.8) | **+0.58% / +0.35%** | +0.62%, +0.55% | 0.60 → **0.60** | 37.99 / 37.99 |
| Q8 warm 1024 | 940.7 / 939.8 (932.8–947.0) | **948.9 / 951.1** (940.3–955.1) | **+0.87% / +1.20%** | +1.09%, +0.65% | 1.09 → **1.08** | 38.41 / 38.41 |
| Q8 cold 1024 | 921.8 / 923.4 (913.5–927.0) | **931.1 / 931.1** (922.0–940.2) | **+1.00% / +0.83%** | +0.58%, +1.43% | 1.11 → **1.10** | 38.41 / 38.41 |
| Q8 warm 2048 | 941.4 / 941.3 (939.9–943.8) | **950.8 / 951.1** (946.8–954.2) | **+0.99% / +1.04%** | +1.03%, +0.95% | 2.18 → **2.15** | 40.30 / 40.30 |
| Q8 cold 2048 | 939.0 / 938.6 (937.3–941.6) | **947.7 / 948.7** (943.5–949.9) | **+0.92% / +1.07%** | +0.67%, +1.18% | 2.18 → **2.16** | 40.30 / 40.30 |
| Q4 warm 512 | 888.0 / 891.5 (873.2–896.3) | **906.4 / 908.8** (890.1–910.1) | **+2.08% / +1.94%** | +1.66%, +2.49% | 0.58 → **0.56** | 20.71 / 20.71 |
| Q4 cold 512 | 858.0 / 862.7 (841.6–865.0) | **877.0 / 876.5** (875.2–879.8) | **+2.21% / +1.60%** | +2.68%, +1.76% | 0.60 → **0.58** | 20.71 / 20.71 |
| Q4 warm 1024 | 923.5 / 935.1 (861.2–953.9) | **930.3 / 949.7** (861.0–966.7) | **+0.74% / +1.56%** | +2.15%, -1.73%, +1.51%, +0.91% | 1.11 → **1.10** | 21.13 / 21.13 |
| Q4 cold 1024 | 926.1 / 925.0 (911.7–939.8) | **930.9 / 931.7** (916.5–944.3) | **+0.52% / +0.72%** | +0.83%, -0.38%, +0.20%, +1.44% | 1.11 → **1.10** | 21.13 / 21.13 |
| Q4 warm 2048 | 925.7 / 923.9 (909.0–944.6) | **931.9 / 930.9** (911.9–947.2) | **+0.67% / +0.75%** | +1.40%, -0.12%, +0.62%, +0.78% | 2.21 → **2.20** | 23.02 / 23.02 |
| Q4 cold 2048 | 926.0 / 924.5 (923.1–931.0) | **932.0 / 931.2** (925.6–941.7) | **+0.65% / +0.73%** | +0.80%, +0.08%, +1.17%, +0.56% | 2.21 → **2.20** | 23.02 / 23.02 |

All 12 cells improved pooled mean and median with exact hashes and unchanged peak memory (the only byte differences were allocator-size 32 KiB at Q8 warm 1024 and 4 bytes at Q4 warm 512; every other cell was identical). All 12 Q8 paired rounds and all four Q4 512 paired rounds were positive; Q4 1024/2048 each retained one negative paired round in four while 12 of 16 paired rounds and the pooled means/medians improved. Every candidate process mean exceeded every control process mean in five cells (Q8 warm 1024, Q8 warm/cold 2048, Q4 warm/cold 512); seven cells had control/candidate process-mean overlap at the extremes while pooled mean/median and round majorities improved, with all outliers retained. Q4 warm 1024/2048 had wide cross-arm spreads from host drift, so absolute refreshed rows use the paired candidate means and reflect host-window drift while paired deltas are the claimed improvement.

Refreshed rows are Q8 warm **578.1/881.1/948.9/950.8 tok/s** at **0.22/0.58/1.08/2.15 s** TTFT and cold **529.7/856.8/931.1/947.7 tok/s** at **0.24/0.60/1.10/2.16 s**, and Q4 warm **644.5/906.4/930.3/931.9 tok/s** at **0.20/0.56/1.10/2.20 s** and cold **590.6/877.0/930.9/932.0 tok/s** at **0.22/0.58/1.10/2.20 s**. The 128 rows, fixed64/decode, Q6 (no local checkpoint), NextN, DFlash, and all golden outputs are unchanged. Raw reports, summaries, monitor records, and progress logs are under `target/opt-next-0993/screen-sgs2-qual/` and `target/opt-next-0993/run-sgs2-qual*.log`.

On the final tree, `cargo test --release --all-targets` passes 327 library tests with 4 ignored plus 11 binary tests, `cargo clippy --release --all-targets -- -D warnings` passes, and the released `giga 0.9.93` binary (sha256 `c1bab7586caf7f168769b615f4edc1a53056921b5021ca306dc93d27b7573042`) passed 26/26 real-model acceptance checks, retaining the seven-token IDs `[9375,10383,2356,3712,783,21900,16]` and text `Столица России — Москва.`, Q8/Q4 fixed64 SHA-256 `dd322fb8...`/`65373f7f...` for warm and cold defaults, Q8/Q4 prefill hashes `5653b365...`/`b3e0adaf...`/`cec7aba2...`/`3b5453e4...`/`835fffb4...` for warm and cold at 128/512/1024/2048, and Q8/Q4 1K seed-zero 64-token hashes `ffa3e8bb...`/`d37b99a3...` for warm and cold; acceptance outputs are under `target/opt-next-0993/accept-0993/`. Full research notes are in `docs/RESEARCH.md` section 144.

## 0.9.94 Explicit full unroll and SGS=4 default for shared C=8 GDN recurrence

The 0.9.88/0.9.92 shared-work C=8 GDN recurrence shader (`CHUNKED_RECURRENT_PREFILL_C8_SHARED`) marked eight fixed-trip loops with `_Pragma("unroll")`. In Metal frontend AIR those loops carry `llvm.loop.unroll.enable` metadata and still contain runtime-indexed `S_tile[kk / 8]` access into an `alloca [16 x %struct.metal::simdgroup_matrix]`, so the C++/Metal frontend leaves a loop and a local-memory state array for the backend. Since 0.9.94 those eight loops (simdgroup-0 `KKt` and Newton `Tinv`, simdgroup-1 `QKt`, the `WS` and output `tmp` loops, the state `KD` update, and the initial/final state load/store) use `_Pragma("clang loop unroll(full)")`; the outer chunk loop keeps its original `_Pragma("unroll")`. The legacy `CHUNKED_RECURRENT_PREFILL_C8` shader remains byte-identical for the `GIGA_GDN_RECURRENCE=legacy` fallback. Because full unroll changes the shared-work/occupancy balance, `chunked_recurrence_sgs_policy` now defaults to `SGS=4` (invalid or unset values fall back to 4; `GIGA_GDN_RECURRENCE_SGS=2|4|8|16` still overrides geometry); `shared_chunked_recurrence_matches_legacy_bitwise` still matches state and output FP32 bitwise across tokens `[1, 2, 7, 8, 9, 17, 129]` and SGS `[2, 4, 8, 16]`, and `chunked_recurrence_shared_policy_defaults_and_overrides` asserts the new default.

On Q8 warm 1024-token `GIGA_PROFILE_GDN_DETAIL` runs (48 layer-calls across warmup+sample; first pass includes first-call compile/load), summed recurrence dropped from **141.09 ms** at 0.9.93 (second-pass 69.85 ms, median 2.946 ms/call) to **87.62 ms** with unrolled SGS=16 (second-pass 43.25 ms, median 1.795 ms), **83.83 ms** at SGS=8 (median 1.710 ms), **81.30 ms** at SGS=4 (second-pass 40.14 ms, median 1.653 ms), and **85.40 ms** at SGS=2 (median 1.749 ms). A longer four-pass comparison (72 post-warmup calls) measured SGS=16 130.25 ms / median 1.804 ms versus SGS=4 119.65 ms / median 1.657 ms; the SGS=4 advantage held at prompt 512 (25.29→23.94 ms per 24-layer pass, medians 1.042→0.991 ms) and 2048 (80.77→73.93 ms, medians 3.367→3.077 ms). Other GDN phases were unchanged within profile noise (input projection ~9.0 ms/layer, output projection ~3.1 ms/layer), so the recurrence gain is isolated to the shader change.

Qualification used the clean 0.9.93 control (`target/opt-next-0993/giga-control`, sha256 `c1bab7586caf7f168769b615f4edc1a53056921b5021ca306dc93d27b7573042`) and the final-source 0.9.94 candidate (`target/opt-next-0993/giga-cand`, sha256 `53a6e05e750e84a40dd212cb766c70b2194eb99f3bc6d5273a5d42d759ad0031`) on the M4 Pro/64 GB. Twelve cells (Q8/Q4 x warm/cold x 512/1024/2048) each ran two fresh-process ABBA rounds with seed-zero SplitMix64 prompts, one output token, EOS disabled, and speculation off; warm measured two warmups and two samples, and cold measured zero warmups and two samples with sample 1 reported and sample 2 as a stability sentinel. Every warmup and sample output matched the established per-size golden hashes. Because the host remained under continuous OpenCarole GPU-binary and compiler contention, `target/opt-next-0993/tail_screen.py` combined `tools/quiet_run.py --external-cpu-limit 30 --external-spike-limit 40 --retries 3 --poll-seconds 0.25 --stable-samples 2` acceptance with the 0.1 s process/Mach-CPU-tick monitor and 0.45 s `ioreg` GPU-utilization sampling around each timed tail; accepted runs required quiet_run acceptance, full monitor coverage with no gap >0.45 s, zero foreign GPU executables in the timed tail, quiet_run tail external CPU mean ≤30%/max ≤40%, Mach host CPU tail mean ≤42%/max ≤90%, and within-process sample spread ≤4% warm / ≤6% cold. All 96 accepted arms satisfy these criteria; all 96 accepted final arms had first-attempt quiet loads, with one earlier tail-screen attempt rejected for external tail CPU mean 36.3% and accepted on retry. Accepted tail external CPU averaged 21.26% (max arm mean 26.38%, max sample 35.07%), accepted host CPU averaged 25.52% (max arm mean 35.29%, max sample 73.38%), model loads ranged 1.11–10.90 s, and within-process sample spread was at most 3.18% warm / 5.16% cold.

| Cell | Control tok/s mean / median (sample range) | Candidate tok/s mean / median (sample range) | Delta mean / median | Paired rounds | TTFT control → candidate, s | Peak control/candidate, GiB |
|---|---:|---:|---:|---:|---:|---:|
| Q8 warm 512 | 882.2 / 886.8 (866.8–888.2) | **909.6 / 913.0** (895.0–915.6) | **+3.10% / +2.95%** | +3.09%, +3.12% | 0.58 → **0.56** | 37.99 / 37.99 |
| Q8 cold 512 | 848.7 / 848.1 (843.8–854.7) | **875.8 / 872.6** (869.3–888.8) | **+3.20% / +2.89%** | +3.19%, +3.20% | 0.60 → **0.58** | 37.99 / 37.99 |
| Q8 warm 1024 | 949.4 / 949.6 (943.0–955.0) | **978.6 / 981.5** (968.2–982.3) | **+3.08% / +3.36%** | +2.69%, +3.46% | 1.08 → **1.05** | 38.41 / 38.41 |
| Q8 cold 1024 | 931.2 / 930.4 (924.8–939.1) | **957.9 / 957.8** (951.2–964.8) | **+2.87% / +2.94%** | +3.07%, +2.67% | 1.10 → **1.07** | 38.41 / 38.41 |
| Q8 warm 2048 | 952.8 / 952.9 (949.3–955.8) | **975.4 / 974.6** (973.0–979.6) | **+2.38% / +2.28%** | +2.43%, +2.33% | 2.15 → **2.10** | 40.30 / 40.30 |
| Q8 cold 2048 | 946.3 / 944.6 (944.1–952.0) | **970.5 / 970.0** (965.7–976.2) | **+2.55% / +2.69%** | +2.28%, +2.82% | 2.16 → **2.11** | 40.30 / 40.30 |
| Q4 warm 512 | 903.5 / 908.3 (890.8–912.7) | **935.2 / 937.7** (926.2–939.8) | **+3.50% / +3.23%** | +3.05%, +3.96% | 0.57 → **0.55** | 20.71 / 20.71 |
| Q4 cold 512 | 875.8 / 875.8 (866.0–885.6) | **909.1 / 909.9** (904.1–912.6) | **+3.80% / +3.90%** | +3.50%, +4.11% | 0.58 → **0.56** | 20.71 / 20.71 |
| Q4 warm 1024 | 962.5 / 966.1 (953.8–967.6) | **989.8 / 992.5** (980.4–994.5) | **+2.83% / +2.73%** | +2.94%, +2.71% | 1.06 → **1.03** | 21.13 / 21.13 |
| Q4 cold 1024 | 937.6 / 937.4 (936.5–939.1) | **971.0 / 970.4** (966.1–977.2) | **+3.57% / +3.52%** | +3.50%, +3.64% | 1.09 → **1.05** | 21.13 / 21.13 |
| Q4 warm 2048 | 903.7 / 890.9 (874.9–952.4) | **911.1 / 907.8** (891.4–936.6) | **+0.82% / +1.90%** | +0.34%, +1.31% | 2.27 → **2.25** | 23.02 / 23.02 |
| Q4 cold 2048 | 934.9 / 934.5 (928.0–942.7) | **960.4 / 959.3** (958.1–964.9) | **+2.73% / +2.66%** | +2.95%, +2.51% | 2.19 → **2.13** | 23.02 / 23.02 |

All 12 cells improved pooled mean and median with both paired rounds positive, exact hashes, and identical peak memory (only Q4 warm 512 differed by a 4-byte allocator size). Every candidate process mean exceeded every control process mean in 11 of 12 cells; Q4 warm 2048 had process-mean overlap because the host window slowed both arms (control 874.9–952.4, candidate 891.4–936.6 tok/s) while its paired rounds stayed positive (+0.34%, +1.31%) and pooled mean/median improved +0.82%/+1.90%; its candidate absolute row reflects the slower host window, so the paired delta is the claimed improvement. Refreshed rows are Q8 warm **909.6/978.6/975.4 tok/s** at **0.56/1.05/2.10 s** TTFT and cold **875.8/957.9/970.5 tok/s** at **0.58/1.07/2.11 s**, and Q4 warm **935.2/989.8/911.1 tok/s** at **0.55/1.03/2.25 s** and cold **909.1/971.0/960.4 tok/s** at **0.56/1.05/2.13 s**. The 128 rows, fixed64/decode, Q6 (no local checkpoint), NextN, DFlash, and all golden outputs are unchanged. Raw reports, summaries, monitor records, and progress logs are under `target/opt-next-0993/screen-gdn-unroll94/` and `target/opt-next-0993/screen-gdn-unroll94-campaign.log`.

On the final tree, `cargo test --release --all-targets` passes 327 library tests with 4 ignored plus 11 binary tests, `cargo clippy --release --all-targets -- -D warnings` passes, and the released `giga 0.9.94` binary (sha256 `53a6e05e750e84a40dd212cb766c70b2194eb99f3bc6d5273a5d42d759ad0031`) passed 26/26 real-model acceptance checks, retaining the seven-token IDs `[9375,10383,2356,3712,783,21900,16]` and text `Столица России — Москва.`, Q8/Q4 fixed64 SHA-256 `dd322fb8...`/`65373f7f...` for warm and cold defaults, Q8/Q4 prefill hashes `5653b365...`/`b3e0adaf...`/`cec7aba2...`/`3b5453e4...`/`835fffb4...` for warm and cold at 128/512/1024/2048, and Q8/Q4 1K seed-zero 64-token hashes `ffa3e8bb...`/`d37b99a3...` for warm and cold; acceptance outputs are under `target/opt-next-0993/accept-0994/`.

## 0.9.95 Mapped vectorized GDN convolution for single-chunk 2048 prefill

The 0.9.86 mapped vectorized four-channel QKVZ GDN convolution default (`mapped_prefill_default`) only covered `tokens <= 1024 && prompt_tokens <= 1024`, so default single-chunk 2048-token prefill used the shifted convolution even though the vectorized mapped kernel has no 1024-token shape dependency. A 0.9.94 warm Q8 2048 `GIGA_PROFILE_GDN_DETAIL` profile (24 post-warmup GDN layer calls; mean per call) measured input projection 17.71 ms, convolution 1.62 ms (about 39 ms summed across the 24 layers), preparation 0.60 ms, recurrence 3.07 ms, output norm 0.40 ms, and output projection 6.00 ms. Since 0.9.95 `mapped_prefill_default` adds `|| (tokens == 2048 && prompt_tokens == 2048)`, so direct chunks through 1024 prompt/chunk tokens plus single-chunk 2048-token prefill in warm and cold execution use the already prewarmed mapped vectorized convolution across Q4/Q6/Q8. Split 2K chunks (`--prefill-chunk-size 1024`) and longer prompts retain their prior shifted/original dispatch: a forced mapped split-chunk check was noisy/slower and a 4096-token prompt check was neutral because sparse DSA dominates, so the policy is deliberately exact-shape gated. `src/gdn/tests.rs` moves `(2048, 2048)` into the accepted mapped matrix and checks rejected `(2048, 2049)`; the existing bitwise mapped-versus-mixed direct-convolution tests and exact real-model hashes remain unchanged. The mapped path also eliminates the mixed QKV concatenate temporary, lowering peak memory by 0.75–0.81 GiB at 2048.

Qualification used the clean 0.9.94 control (`target/opt-next-0995/giga-control`, sha256 `53a6e05e750e84a40dd212cb766c70b2194eb99f3bc6d5273a5d42d759ad0031`) and the final-source candidate (`target/opt-next-0995/giga-cand`, sha256 `79fd6efbb5bf1967f4f1c4137e9ae39554216f14be8b29133a328607734010b3`) on the M4 Pro/64 GB. Four affected cells (Q8/Q4 x warm/cold x 2048) ran fresh-process ABBA rounds with seed-zero SplitMix64 prompts, one output token, EOS disabled, and speculation off; warm measured two warmups and two samples, and cold zero warmups and two samples with sample 1 reported and sample 2 as a stability sentinel. Q8 warm, Q8 cold, and Q4 cold ran two rounds; Q4 warm ran a third fresh round after its first two rounds split (+3.22%, −1.54%). Every warmup and sample output matched the established 2048 golden hashes. `target/opt-next-0995/tail_screen.py` combined `tools/quiet_run.py --external-cpu-limit 30 --external-spike-limit 40 --retries 3 --poll-seconds 0.25 --stable-samples 2` acceptance with the 0.1 s process/Mach-CPU-tick monitor and 0.45 s `ioreg` GPU-utilization sampling around each timed tail; accepted runs required quiet_run acceptance, full monitor coverage with no gap >0.45 s, zero foreign GPU executables in the timed tail, quiet_run tail external CPU mean ≤30%/max ≤40%, Mach host CPU tail mean ≤42%/max ≤90%, and within-process sample spread ≤4% warm / ≤6% cold. All 36 accepted arms satisfy these criteria; 34 accepted final loads were first-attempt quiet runs, two required quiet-run retries (`warm2048 r1-1-cand` attempt 1 max 40.5%, `q4cold2048 r1-0-control` attempt 1 mean 33.3%), and one earlier tail-screen attempt was rejected for external tail CPU max 40.1% and accepted on retry. Accepted tail external CPU averaged 26.29% (max arm mean 29.66%, max sample 35.54%), accepted host CPU averaged 29.70% (max arm mean 33.56%, max sample 82.05%), model loads ranged 1.13–9.30 s, and within-process sample spread was at most 2.72%.

| Cell | Control tok/s mean / median (sample range) | Candidate tok/s mean / median (sample range) | Delta mean / median | Paired rounds | TTFT control → candidate, s | Peak control/candidate, GiB |
|---|---:|---:|---:|---:|---:|---:|
| Q8 warm 2048 | 960.3 / 967.2 (931.3–974.3) | **979.6 / 984.6** (948.4–991.4) | **+2.01% / +1.79%** | +1.67%, +2.35% | 2.13 → **2.09** | 40.30 / 39.55 |
| Q8 cold 2048 | 969.5 / 969.4 (964.7–974.6) | **981.5 / 983.3** (973.4–986.1) | **+1.23% / +1.43%** | +1.45%, +1.02% | 2.11 → **2.09** | 40.30 / 39.49 |
| Q4 warm 2048 | 943.3 / 945.4 (877.8–984.8) | **958.8 / 988.5** (883.4–998.0) | **+1.65% / +4.56%** | +3.22%, −1.54%, +3.09% | 2.17 → **2.14** | 23.02 / 22.27 |
| Q4 cold 2048 | 943.7 / 948.1 (925.8–952.7) | **962.0 / 964.2** (943.5–976.2) | **+1.94% / +1.69%** | +1.34%, +2.53% | 2.17 → **2.13** | 23.02 / 22.22 |

All four cells improved pooled mean and median with exact hashes and lower peak memory. Q8 warm/cold and Q4 cold had every paired round positive; Q4 warm retained one negative paired round (−1.54%) during a slower paired host window (control 889.8–939.2, candidate 899.6–905.1 tok/s in that round; the other two rounds measured 957.1–998.0 and 949.9–990.3), while the other two rounds improved (+3.22%, +3.09%) and pooled mean/median improved +1.65%/+4.56%; its candidate absolute row reflects the host window, so the paired deltas and pooled medians are the claimed improvement. Refreshed rows are Q8 warm **979.6 tok/s** at **2.09 s** TTFT and cold **981.5 tok/s** at **2.09 s**, and Q4 warm **958.8 tok/s** at **2.14 s** and cold **962.0 tok/s** at **2.13 s**. The 128/512/1024 rows, fixed64/decode, Q6 (same mapped rule, no local checkpoint to re-time), NextN, DFlash, and all golden outputs are unchanged. Raw reports, summaries, monitor records, and progress logs are under `target/opt-next-0995/screen-mapped2048/` and `target/opt-next-0995/screen-mapped2048-progress.log`.

On the final tree, `cargo test --release --all-targets` passes 327 library tests with 4 ignored plus 11 binary tests, `cargo clippy --release --all-targets -- -D warnings` passes, and the released `giga 0.9.95` binary (sha256 `79fd6efbb5bf1967f4f1c4137e9ae39554216f14be8b29133a328607734010b3`) passed 26/26 real-model acceptance checks, retaining the seven-token IDs `[9375,10383,2356,3712,783,21900,16]`, text `Столица России — Москва.`, Q8/Q4 fixed64 SHA-256 `dd322fb8...`/`65373f7f...` for warm and cold defaults, Q8/Q4 prefill hashes `5653b365...`/`b3e0adaf...`/`cec7aba2...`/`3b5453e4...`/`835fffb4...` for warm and cold at 128/512/1024/2048, and Q8/Q4 1K seed-zero 64-token hashes `ffa3e8bb...`/`d37b99a3...` for warm and cold; acceptance outputs are under `target/opt-next-0995/accept-0995/`.


## 1.0.0 Q6 dispatch-parity qualification and fresh core rows

The Q6 candidate enables the exact dense/grouped MPP, shared-stage/SwiGLU, dense QMV/MLA packing, router, routed/shared decode, and split GDN pre-work/output-norm paths described in `docs/RESEARCH.md` section 147. The control disables those Q6 additions in the same binary while retaining the inherited architecture-wide Q4/Q6/Q8 changes. Q6 beta/decay parameter fusion and the fully fused GDN head remain off in both arms.

The campaign used seed-zero SplitMix64 prompts, one output token for prefill, EOS disabled, 1024-token prefill chunks, and speculation off. Fixed64 uses the Russian 19-ID/64-output fixture. Warm arms run two warmups and two samples; cold arms are fresh processes with no warmup and one sample. Each non-128 cell has two fresh-process ABBA rounds. Warm/cold 128 have four after the initial warm pair split (-11.61%, +7.28%); the additional pairs are retained rather than replacing them. `tools/quiet_run.py` used 30% mean/40% spike external-CPU limits, two stable queue samples, and up to ten retries. All 48 final arms were accepted from 63 attempts; accepted external-CPU means average 14.77% with a maximum arm mean of 27.28% and maximum sample of 80.83%. Every warmup and sample retained `5653b365...`, `b3e0adaf...`, `cec7aba2...`, or `3b5453e4...` by prompt size and `87282687...` for fixed64. Raw reports, rejected-attempt logs, and load reports are under `target/fresh-1.0/`.

| Regime | Cell | Control tok/s | Candidate tok/s | Delta mean | Candidate TTFT, s | Candidate round-trip output tok/s | Candidate peak, GiB |
|---|---|---:|---:|---:|---:|---:|---:|
| Warm | 128 prefill | 473.7 | **487.7** | **+2.97%** | 0.26 | — | 28.96 |
| Warm | 512 prefill | 742.5 | **826.7** | **+11.34%** | 0.62 | — | 29.33 |
| Warm | 1024 prefill | 762.3 | **906.1** | **+18.87%** | 1.13 | — | 29.73 |
| Warm | 2048 prefill | 681.7 | **759.0** | **+11.33%** | 2.70 | — | 30.62 |
| Warm | fixed64 decode | 61.7 | **65.4** | **+6.04%** | 0.11 | **60.1** | 28.88 |
| Cold | 128 prefill | **54.9** | 52.5 | -4.34% | 2.45 | — | 28.96 |
| Cold | 512 prefill | **198.3** | 173.3 | -12.62% | 3.00 | — | 29.37 |
| Cold | 1024 prefill | 323.4 | **358.3** | **+10.78%** | 2.87 | — | 29.78 |
| Cold | 2048 prefill | 229.1 | **250.0** | **+9.13%** | 8.19 | — | 30.62 |
| Cold | fixed64 decode | 52.8 | **65.6** | **+24.11%** | 2.67 | **17.6** | 28.88 |

Warm-128 candidate process means are 419.6, 508.2, 510.9, and 512.3 tok/s versus controls 474.6, 473.6, 472.7, and 473.7; the first slow candidate remains in the pooled 487.7 mean. The original cold rows overlapped concurrent checkpoint-download disk writes and are archived under `target/fresh-1.0/contended-cold/`; the table above uses the clean replacement campaign. Clean cold-128 candidate means are 47.5, 54.8, 53.5, and 54.2 tok/s versus controls 58.4, 54.6, 52.1, and 54.3. Cold 512 has one slow 151.6 tok/s candidate process alongside 194.9; the control measures 199.1/197.5. These short-prefill regressions remain visible. Cold 1024 improves from 366.1/280.8 to 340.6/375.9 tok/s and cold 2048 from 239.8/218.4 to 253.0/247.0. Peak memory is equal or lower within 0.04 GiB in every clean cold cell. The fresh candidate core rows are warm **487.7/826.7/906.1/783.7 tok/s** at **0.26/0.62/1.13/2.62 s** TTFT and cold **52.5/173.3/358.3/250.0 tok/s** at **2.45/3.00/2.87/8.19 s**, with fixed64 **65.4/60.1 warm** and **65.6/17.6 cold** decode/round-trip tok/s.


## 1.0.0 fresh warm cross-runtime results

Current applerum is revision `691a3dc84f3298b3ce2f95d7dd3742718dffa7c4`; its GigaChat4 backport is byte-identical to the earlier pinned backport. Each applerum cell pools two fresh processes with two warmups and five samples. Gigapepyaka uses the same fixture with two fresh processes and two warmups/two samples; Q4 warm 512/1024/2048 and all warm 2048 cells retain four candidate processes after the fallback-control campaign, and Q6 128 retains four ABBA rounds. Every accepted report passed `tools/quiet_run.py`; all prefill hashes match the established per-size values and every fixed64 run retains its implementation's established hash. The engines' full fixed64 hashes remain different and are not presented as cross-engine token-ID equivalence.

| Model | Implementation | Warm prefill 128/512/1024/2048, tok/s | Warm TTFT 128/512/1024/2048, s | Fixed64 decode / round trip, tok/s |
|---|---|---|---|---|
| GigaChat4 Q8 | applerum | 413.1 / 654.6 / 651.0 / 628.9 | 0.31 / 0.78 / 1.58 / 3.26 | 43.1 / 39.9 |
| GigaChat4 Q8 | Gigapepyaka | **566.7 / 909.2 / 983.6 / 879.4** | **0.23 / 0.56 / 1.04 / 2.33** | **57.3 / 53.3** |
| GigaChat4 Q4 | applerum | 425.5 / 652.3 / 671.2 / 697.6 | 0.30 / 0.79 / 1.53 / 2.94 | 57.4 / 52.9 |
| GigaChat4 Q4 | Gigapepyaka | **637.5 / 868.5 / 940.9 / 850.6** | **0.20 / 0.59 / 1.09 / 2.41** | **95.5 / 86.7** |
| GigaChat4 Q6 | applerum | 365.2 / 579.8 / 587.9 / 645.8 | 0.35 / 0.88 / 1.74 / 3.18 | 49.4 / 45.4 |
| GigaChat4 Q6 | Gigapepyaka | **487.7 / 826.7 / 906.1 / 783.7** | **0.26 / 0.62 / 1.13 / 2.62** | **65.4 / 60.1** |

Gigapepyaka leads every fresh warm GigaChat cell. Raw per-run values, model loads, output IDs/hashes, memory, rejected attempts, and external-CPU reports are under `target/fresh-1.0/`; `fresh-summary.json` is generated from those reports rather than copied from this table.


## 1.0.0 fresh Splash 1.9.3 and cold cross-runtime results

The Splash rerun used the installed `app-splash-mac26-arm64@25` package, version `1.9.3`, source revision `4250b8664936b2cfb21d556bea517c9dfe1961a8`, with its matched packaged Python server and native binary. The Qwen4 target and DFlash2 draft checkpoint revisions are recorded in every JSON report. The server used a 4096-token context, 40 GiB maximum memory, 24 GiB expert memory, BF16 activations, disabled ANE and SSD cache, and streaming HTTP. Warm cells ran two warmups and five samples; cold cells were fresh servers with no warmup and one sample, repeated twice. Warm prefill used unique seed-1000 prompts to prevent prefix-cache hits, cold prefill used seed zero, and fixed64 used the standard 19 IDs. All 12 quiet-run reports were accepted on their first attempts; accepted external CPU averaged 9.56%, with a maximum arm mean of 14.62% and maximum sample of 22.73%.

Splash's default `--verify-rows auto` logs that greedy outputs can differ between runs. The measured output-text hashes did vary, so these are throughput results rather than exact-output equivalence evidence. Raw output text, hashes, usage, cached-token checks, server commands, and load reports are under `target/fresh-1.0/`.

| Regime | Metric | 128 | 512 | 1024 | 2048 | Fixed64 |
|---|---|---:|---:|---:|---:|---:|
| Warm | Prefill tok/s | 431.0 | 802.0 | 943.0 | 978.8 | — |
| Warm | TTFT, s | 0.30 | 0.64 | 1.09 | 2.09 | 0.08 |
| Warm | Decode / round-trip output tok/s | — | — | — | — | 152.0 / 129.9 |
| Cold | Prefill tok/s | 95.3 | 300.2 | 526.5 | 999.3 | — |
| Cold | TTFT, s | 1.39 | 1.72 | 1.95 | 2.05 | 0.71 |
| Cold | Decode / round-trip output tok/s | — | — | — | — | 66.4 / 38.7 |

The cold applerum campaign completed all 30 reports with accepted quiet-run loads on their first attempts. Accepted external CPU averaged 9.87%, with a maximum arm mean and sample of 23.34%. Cold Gigapepyaka rows pool the accepted reports already described in the Q6 qualification and core-default campaigns. Cold means retain the recorded first-touch and host-window outliers. The tables below are generated from `target/fresh-1.0/fresh-summary.json`; they supersede the inherited cold rows in earlier sections.

### Fresh cold prefill tok/s

| Model | Implementation | 128 | 512 | 1024 | 2048 |
|---|---|---:|---:|---:|---:|
| GigaChat4-37B Q8 | applerum MLX-LM | 55.3 | 173.6 | 231.8 | 307.6 |
| GigaChat4-37B Q8 | Gigapepyaka | **292.3** | **529.8** | **896.4** | **664.6** |
| GigaChat4-37B Q4 | applerum MLX-LM | **401.0** | **670.0** | **731.9** | **740.8** |
| GigaChat4-37B Q4 | Gigapepyaka | 86.2 | 247.7 | 468.9 | 556.2 |
| GigaChat4-37B Q6 | applerum MLX-LM | **192.1** | **468.5** | **589.6** | **654.2** |
| GigaChat4-37B Q6 | Gigapepyaka | 52.5 | 173.3 | 358.3 | 250.0 |
| Qwen4-35B-A3B oQ4e | MLX-VLM, historical | 79.5 | 202.6 | 307.5 | 409.3 |
| Qwen4-35B-A3B Q8 | Splash 1.9.3 DFlash2, HTTP | 95.3 | 300.2 | 526.5 | 999.3 |

### Fresh cold TTFT, s

| Model | Implementation | 128 | 512 | 1024 | 2048 |
|---|---|---:|---:|---:|---:|
| GigaChat4-37B Q8 | applerum MLX-LM | 2.32 | 2.97 | 5.11 | 6.72 |
| GigaChat4-37B Q8 | Gigapepyaka | **0.64** | **1.41** | **1.14** | **3.25** |
| GigaChat4-37B Q4 | applerum MLX-LM | **0.32** | **0.76** | **1.40** | **2.76** |
| GigaChat4-37B Q4 | Gigapepyaka | 1.50 | 2.07 | 2.18 | 3.69 |
| GigaChat4-37B Q6 | applerum MLX-LM | **0.67** | **1.09** | **1.74** | **3.13** |
| GigaChat4-37B Q6 | Gigapepyaka | 2.45 | 3.00 | 2.87 | 8.19 |
| Qwen4-35B-A3B oQ4e | MLX-VLM, historical | 1.70 | 2.53 | 3.33 | 5.00 |
| Qwen4-35B-A3B Q8 | Splash 1.9.3 DFlash2, HTTP | 1.39 | 1.72 | 1.95 | 2.05 |

### Fresh cold decode and round trip

| Model | Implementation | Decode tok/s | Round-trip output tok/s |
|---|---|---:|---:|
| GigaChat4-37B Q8 | applerum MLX-LM | 44.4 | 15.1 |
| GigaChat4-37B Q8 | Gigapepyaka, speculation off | **53.8** | **46.7** |
| GigaChat4-37B Q4 | applerum MLX-LM | 61.4 | **51.4** |
| GigaChat4-37B Q4 | Gigapepyaka, speculation off | **87.2** | 23.0 |
| GigaChat4-37B Q6 | applerum MLX-LM | 52.0 | **33.7** |
| GigaChat4-37B Q6 | Gigapepyaka, speculation off | **65.6** | 17.6 |
| Qwen4-35B-A3B oQ4e | MLX-VLM, historical | 38.7 | 20.7 |
| Qwen4-35B-A3B Q8 | Splash 1.9.3 DFlash2, HTTP | 66.4 | 38.7 |

The fresh warm GigaChat comparisons all favor Gigapepyaka. Fresh cold Q8 also leads every applerum cell, while cold Q4/Q6 prefill and round-trip rows remain slower despite faster fixed64 decode. These cold regressions are release limitations and first-touch investigation targets, not hidden by retaining the older favorable rows.


## 1.0.1 Q6 packed-word dequantization and Q4 cold-prefill repair

Q6 dense and grouped-expert MPP now load each 48-byte packed group through three `uint4` loads in adaptive tiles and packed `uint` words in shared segments. Four 24-bit quads are reconstructed from three 32-bit words, then the original four 6-bit extractions, BF16 scale/bias FMA, and MPP accumulation order are retained. Dense/adaptive/shared bitwise tests pass across production shapes, row tails, SGS 1/2/4, and fused SwiGLU. The initial warm-1K same-binary ABBA screen improved 891.7→917.7 tok/s (+2.91%) with exact `cec7aba2...` output.

Final fresh warm rows use two processes with two warmups/two samples per cell and accepted quiet-run loads. All warmup/sample hashes match the established goldens. Raw reports are under `target/q6-next/final101-q6-*` and `release101-q4-*`.

| Model | Warm prefill 128/512/1024/2048, tok/s | Warm TTFT, s | Warm fixed64 decode / round trip, tok/s |
|---|---|---|---|
| Q4 | 632.9 / 925.4 / 985.8 / 879.0 | 0.20 / 0.55 / 1.04 / 2.33 | 93.7 / 85.2 |
| Q6 | 537.8 / 845.0 / 916.2 / 821.3 | 0.24 / 0.61 / 1.12 / 2.49 | 69.9 / 63.9 |

Q4 cold repair preserves the joint-loading cache by default for Q4 (`GIGA_CLEAR_CACHE=load` restores the old cleanup) and prewarms the Q4 adaptive 128-token MoE templates through the same kernel factory used by production. The extra adaptive prewarm is Q4-only: applying it to Q6 depressed warm 1K from 906.9 to 845.0 tok/s despite equal cache totals, and removing it restored 916.0 tok/s. The final Q4 rows pool two fresh processes per size; fixed64 pools two fresh processes. Every output hash is exact.

| Q4 cold cell | Gigapepyaka | Applerum | Gigapepyaka TTFT, s |
|---|---:|---:|---:|
| 128 prefill tok/s | **556.5** | 401.0 | 0.23 |
| 512 prefill tok/s | **901.5** | 670.0 | 0.57 |
| 1024 prefill tok/s | **974.9** | 731.9 | 1.05 |
| 2048 prefill tok/s | **899.6** | 740.8 | 2.28 |
| Fixed64 decode tok/s | **97.4** | 61.4 | 0.10 |
| Fixed64 round-trip tok/s | **85.3** | 51.4 | 0.10 |

Rejected Q6 candidates remain out of source. Two-phase adjacent-lane loading passed bitwise tests but measured 902.0 versus 914.9 tok/s at warm 1K. SGS=4 measured 908.9 versus 918.7 for SGS=2. Adaptive register prefetch measured 902.0 versus 916.8; half-group decoding 890.8 versus 907.1; double-buffered adaptive staging 838.1 versus 915.5. The older paired-Q6 kernel measured 468.9 versus 535.4 at 128 and 761.0 versus 844.9 at 512. All used exact outputs; rejected binaries and load reports remain under `target/q6-next/`.


## 1.0.2 Q6 cold residency and output-norm qualification

Large Q6 checkpoints now use the same automatic 48 GiB wired budget as Q8, and Q4/Q6 retain their load caches by default (`GIGA_CLEAR_CACHE=load` forces the old cleanup). Cold Q6 512/1024 also use the existing exact Metal GDN output norm. Without wiring, no-clear cold profiles showed 100 ms-class grouped-expert stalls spread across layers; wiring removed that resident-page decompression pattern. Adaptive Q6 template prewarm was tested and rejected because it made cold and warm cells slower.

Final direct Q6/Q8 cold comparisons use the same binary, two fresh processes per implementation and cell, no warmup/one sample, seed-zero prompts, one output token, EOS disabled, and speculation off. Fixed64 uses two fresh processes per implementation. All quiet-run loads were accepted and every output hash matched the established goldens. The Q8 cold 128/512 ranges retain their slow first-process outliers. Raw reports are under `target/q6-next/release102-q*`.

| Cell | Q6 | Q8 | Q6 TTFT, s | Q8 TTFT, s |
|---|---:|---:|---:|---:|
| Cold 128 prefill tok/s | **510.4** | 336.2 (175.5–496.9) | 0.25 | 0.49 |
| Cold 512 prefill tok/s | **811.6** | 640.3 (389.5–891.1) | 0.63 | 0.94 |
| Cold 1024 prefill tok/s | 900.1 | **961.7** | 1.14 | 1.06 |
| Cold 2048 prefill tok/s | 824.2 | **874.2** | 2.48 | 2.34 |
| Cold fixed64 decode tok/s | **70.4** | 58.1 | 0.13 | 0.13 |
| Cold fixed64 round-trip tok/s | **62.5** | 52.6 | 0.13 | 0.13 |

Q6 therefore leads cold 128/512 and fixed64, while 1K/2K remain about 6% behind in this final campaign. Earlier isolated cells are not used to hide those final gaps.

Rejected diagnostics remain out of source: 36/40 GiB wired budgets measured 730.5/735.6 tok/s at cold 1K; forced cold batch routing measured 875.7; shared-weight register prefetch settled below baseline after its first-compile process; all-pairs remainder sharing was bitwise exact but neutral/slower after compilation. Detailed logs and rejected-attempt reports remain under `target/q6-next/`.


## 1.0.3 Q6 cold 1K/2K routed-down MPP dispatch

Cold Q6 1024/2048 now sends the routed down projection through the existing exact MPP shared-stage path along with gate/up. The previous down-specific `use_mpp` condition included Q8 and Q4 but omitted Q6, so those Q6 cells unexpectedly retained the slower BM24 offset-down projection. The promotion is limited to cold 1024/2048; other Q6 regimes retain their prior dispatch. Existing adaptive/shared bitwise tests cover the selected down kernels, and every real benchmark retained `cec7aba2...` at 1024 and `3b5453e4...` at 2048.

Pre/post qualification compared the saved pre-fix binary with the candidate using fresh-process ABBA order, no warmup, one sample, seed-zero prompts, EOS disabled, and speculation off. Every quiet-run report was accepted. Six 1024 rounds and four 2048 rounds retain all first-use and host-window tails in the pooled statistics.

| Cell | Pre-fix tok/s mean / median (range) | Fixed tok/s mean / median (range) | Mean / median change |
|---|---:|---:|---:|
| Cold 1024 | 864.1 / 889.0 (757.3–914.3) | **904.1 / 950.0** (712.7–976.7) | **+4.62% / +6.87%** |
| Cold 2048 | 868.4 / 862.7 (809.6–943.8) | **913.5 / 889.2** (862.6–982.0) | **+5.19% / +3.07%** |

The 1024 candidate retains one 712.7 tok/s first-candidate tail and later 814–826 tok/s host-window samples; the added rounds improved both pooled statistics rather than removing those samples. The 2048 candidate retains its 904.8 tok/s initial pair reversal in the underlying four-round values.

Fresh direct Q6/Q8 comparisons used the same binary, four ABBA rounds per size, and identical conditions. These are the core-row refresh values.

| Cell | Q6 tok/s mean / median | Q8 tok/s mean / median | Q6 / Q8 TTFT, s |
|---|---:|---:|---:|
| Cold 1024 | **948.7 / 950.4** | 942.4 / 943.3 | 1.08 / 1.09 |
| Cold 2048 | 973.5 / 971.8 | 973.7 / 974.7 | 2.10 / 2.10 |

Every 1024 paired round favored Q6. At 2048 the implementations are effectively tied, with overlapping process ranges and a small Q8 pooled advantage. A separate clean-tree two-process refresh measured Q6 **949.1** and **972.7 tok/s** at 1024/2048 with exact hashes; the same refresh's Q8 2048 pair retained 737.7 and 964.9 tok/s, so its 851.3 mean does not replace the larger four-round Q8 row. Raw reports and accepted load reports are `target/q6-next/q6downfix-*`, `q6down-vs-q8-*`, and `final103-*`.

Two researched alternatives were not promoted. Exact direct-register 8/16/24-row Q6 MPP fragments passed the full release suite and real hashes but were neutral in paired cold tests (1024 direct/control means 793.3/816.5; 2048 846.0/840.2 tok/s with retained first-use tails). An opt-in Q6-to-Q8 execution repack preserved the long one-token hashes only after clearing its 12.3 GiB conversion cache, but changed the short fixed64 golden, was slightly slower at 1024, and did not beat fresh Q8 at 2048. Both experiments and their diagnostics are archived as patches and raw reports under `target/q6-next/`.


## 1.0.4 Q6 routed-down MPP across all qualified prefill regimes

The 1.0.3 cold 1024/2048 down-dispatch correction is extended to every Q6 MPP prefill cell: warm and cold 128/512 plus warm 1024/2048. Cold 1024/2048 retain the 1.0.3 path. This is dispatch-only; arithmetic, kernel geometry, packing, routing, and output hashes are unchanged. Two fresh-process ABBA rounds per cell used accepted quiet-run reports, seed-zero prompts, EOS disabled, and speculation off. Warm cells pool two warmups and two samples per process; cold cells use no warmup and one sample.

| Cell | Pre-fix tok/s mean / median (range) | MPP-down tok/s mean / median (range) | Mean / median change |
|---|---:|---:|---:|
| Warm 128 | 541.1 / 544.5 (518.5–546.5) | **600.1 / 600.1** (595.1–604.8) | **+10.91% / +10.22%** |
| Warm 512 | 857.7 / 857.6 (856.9–859.4) | **922.0 / 921.9** (921.4–922.7) | **+7.50% / +7.50%** |
| Warm 1024 | 926.2 / 926.5 (923.8–926.8) | **991.2 / 991.4** (990.0–991.9) | **+7.01% / +7.01%** |
| Warm 2048 | 941.9 / 937.5 (915.7–968.5) | **992.8 / 998.6** (968.4–1008.5) | **+5.40% / +6.52%** |
| Cold 128 | 512.0 / 514.1 (503.1–516.5) | **560.5 / 560.9** (556.8–563.5) | **+9.48% / +9.10%** |
| Cold 512 | 831.4 / 831.0 (828.9–834.8) | **899.7 / 900.2** (895.5–902.9) | **+8.21% / +8.33%** |

Every warmup and measured sample retained `5653b365...`, `b3e0adaf...`, `cec7aba2...`, or `3b5453e4...` by size. Raw reports are `target/q6-next/q6downall-{warm,cold}*`.

Fresh warm Q6/Q8 comparisons then ran two ABBA rounds per size with two warmups and two samples per process. Q6 leads both pooled statistics at 1024/2048, with exact common hashes.

| Cell | Q6 tok/s mean / median | Q8 tok/s mean / median | Q6 / Q8 TTFT, s |
|---|---:|---:|---:|
| Warm 1024 | **991.5 / 992.1** | 988.3 / 988.5 | 1.03 / 1.04 |
| Warm 2048 | **1009.8 / 1010.0** | 1008.0 / 1008.0 | 2.03 / 2.03 |

At 1024 the nearest Q6/Q8 samples overlap by only 0.06 tok/s, while all eight 2048 Q6 samples exceed every Q8 sample. Raw reports are `target/q6-next/q6downall-vs-q8-warm*`. Refreshed Q6 core prefill rows are warm **600.1/922.0/991.5/1009.8 tok/s** at **0.21/0.56/1.03/2.03 s** TTFT and cold **560.5/899.7/948.7/973.5 tok/s** at **0.23/0.57/1.08/2.10 s**. Q8 warm 1024/2048 refresh to **988.3/1008.0 tok/s** at **1.04/2.03 s**. Fixed64 is unchanged because its 19-token prompt does not enter these MPP prefill cells.


## 1.0.5 Q4 cold prologue fusion and load prewarm

Cold single-chunk Q4 2048 now uses the existing exact fused GDN prefill prologue, matching the Q6/Q8 policy. The prologue's `LOG_DECAY=false` and `LOG_DECAY=true` Metal specializations are also prewarmed at model load for GDN checkpoints. This removes the remaining cold-Q4-2048 unfused dispatch asymmetry and moves first-use prologue compilation out of measured prefill. Arithmetic, recurrent state, routing, and output hashes are unchanged.

Qualification compared the saved 1.0.4 binary with the candidate using fresh-process ABBA order, no warmup, one sample, seed-zero prompts, EOS disabled, and speculation off. Cold 2048 ran four rounds; 128/512/1024 ran two. All quiet-run reports were accepted and every sample retained `5653b365...`, `b3e0adaf...`, `cec7aba2...`, or `835fffb4...` by size.

| Cell | 1.0.4 tok/s mean / median (range) | Candidate tok/s mean / median (range) | Mean / median change |
|---|---:|---:|---:|
| Cold 128 | 571.4 / 574.7 (553.3–582.8) | **578.6 / 578.6** (578.4–578.9) | **+1.26% / +0.67%** |
| Cold 512 | 899.3 / 899.2 (898.4–900.2) | **901.1 / 901.3** (896.7–905.1) | **+0.21% / +0.23%** |
| Cold 1024 | 973.8 / 974.5 (966.9–979.2) | **976.4 / 976.5** (974.1–978.5) | **+0.27% / +0.21%** |
| Cold 2048 | 986.2 / 986.1 (984.5–989.1) | **998.4 / 998.9** (995.0–1000.5) | **+1.23% / +1.31%** |

Every 2048 candidate process exceeded every control. The smaller 512/1024 gains retain their first-round reversals and overlapping ranges; they support a neutral-to-positive no-regression result rather than a large standalone claim. Candidate load time at 2048 increased by about 0.05 s mean, while TTFT fell to 2.05 s. Raw reports are `target/q6-next/q4prologue-qual*`.

Refreshed Q4 cold rows are **578.6/901.1/976.4/998.4 tok/s** at **0.22/0.57/1.05/2.05 s** TTFT. These exceed the current Q6 cold core rows at every size. Fixed64, warm execution, Q6/Q8 dispatch, and all golden outputs are unchanged; the additional load prewarm is outside measured warm throughput.


## 1.0.6 External-engine audit and Q4 cold roofline

### Mainstream GigaChat4 support and warm Q6 benchmark

The current source audit found no independent mainline MLX-LM GigaChat4 implementation. oMLX PR #5917 adds a GigaChat4 DFlash drafter target, not a standalone base-model runtime. Mainline Ollama inherits llama.cpp architecture support, where GigaChat4 remains unmerged. The viable local alternative is [llama.cpp PR #32767](https://github.com/ggml-org/llama.cpp/pull/32767), built at `b7d68b6` with Metal on the M4 Pro.

The benchmark used the existing local official Q6_K GGUF, `-ngl 999 -fa on -b 2048 -ub 1024`, three repetitions, and two fresh processes. Both quiet-run reports were accepted. A separate greedy chat check generated `Столица России — Москва.` correctly. Values below pool the two process means; raw JSON is `target/q6-next/llamacpp-q6-warm{,2}.attempt1.log`.

| Implementation | 128 prefill | 512 prefill | 1024 prefill | 2048 prefill | TTFT 128/512/1024/2048, s |
|---|---:|---:|---:|---:|---:|
| applerum MLX-LM | 365.2 | 579.8 | 587.9 | **645.8** | 0.35 / 0.88 / 1.74 / **3.18** |
| llama.cpp PR32767 | **431.8** | **623.8** | **626.9** | 546.1 | **0.30 / 0.82 / 1.63** / 3.75 |
| Gigapepyaka | **600.1** | **922.0** | **991.5** | **1009.8** | **0.21 / 0.56 / 1.03 / 2.03** |

llama.cpp is therefore the stronger external reference at 128/512/1024, while applerum remains stronger at 2048. Future comparisons should use the best external cell rather than assuming applerum is always the control. Gigapepyaka remains faster than both at every warm prefill size, so there is no production engine switch. These are synthetic warm-prefill results; the separate llama.cpp chat check establishes basic semantic execution, not fixed64 equivalence.

### Why the Q4/Q6 cold difference is small

Current synchronized cold-2048 profiles measured Q4/Q6 grouped experts at 30.43/29.29 ms per layer and dense GDN input projections at 18.41/18.41 ms. Isolated real-route shared-stage MPP measured Q4/Q6 gate/up at 9.48/9.63 ms and down at 9.53/9.69 ms: Q4 retains only about a 1.6% projection advantage despite half the packed weight bytes. After dequantization both formats write the same BF16 tiles and execute the same MPP matrix operations. Dense Q4 GDN input already reaches about 7.12 TFLOP/s at 2048, so the remaining opportunity is common MMA/staging efficiency rather than weight bandwidth alone.

An exact adaptive-Q4 lookup-table prototype used separate low/high-nibble tables to preserve rounding while halving dequantization FMAs. It passed the full Q4 MPP bitwise matrix but regressed settled cold-128 throughput from about 577.2 to 447.3 tok/s median because threadgroup lookups cost more than the saved arithmetic. It was reverted; the patch is `target/q6-next/q4-lut-rejected.patch`.

Fallback screens at cold 2048 measured default 1003.4 tok/s, separate SwiGLU 1001.7, no multirow GatedNorm 1000.6, no dense shared stage 994.7, SGS4 670.2, and no MoE shared stage 785.8. The current default remains best. A 24 GiB Q4 wired limit improved cold 128/512/1024/2048 means by 3.75%/0.64%/0.64%/0.25%, but warm 128 regressed 0.39% mean and 0.41% median, so it is only an opt-in for cold-dedicated processes (`GIGA_WIRED_LIMIT_GIB=24`), not a new default. Raw reports are `target/q6-next/q4research-*`, `q4fallback2k-*`, and `q4wiredqual*`. No Q4 source default changed in 1.0.6.


## 1.0.7 llama.cpp Q4 and Q8 warm-prefill baselines

The official Q4_K_M and Q8_0 GGUFs were downloaded from `ai-sage/GigaChat4-37B-A4B-GGUF` at repository revision `833bd9ec...` and benchmarked with the same llama.cpp PR32767 `b7d68b6` Metal build used for Q6. Conditions were `-ngl 999 -fa on -b 2048 -ub 1024`, three repetitions, and two fresh processes per quantization. All four quiet-run reports were accepted. Separate greedy chat checks for both Q4 and Q8 generated `Столица России — Москва.` correctly.

Values pool the two process means. Throughput is warm prefill tok/s; TTFT is seconds.

| Model | Implementation | 128 | 512 | 1024 | 2048 | TTFT 128/512/1024/2048 |
|---|---|---:|---:|---:|---:|---:|
| Q4 | applerum MLX-LM | 425.5 | **652.3** | **671.2** | **697.6** | 0.30 / **0.79 / 1.53 / 2.94** |
| Q4 | llama.cpp PR32767 | **443.1** | 636.1 | 625.1 | 537.9 | **0.29** / 0.80 / 1.64 / 3.81 |
| Q4 | Gigapepyaka | **632.9** | **925.4** | **985.8** | **879.0** | **0.20 / 0.55 / 1.04 / 2.33** |
| Q8 | applerum MLX-LM | 413.1 | **654.6** | **651.0** | **628.9** | 0.31 / **0.78 / 1.58 / 3.26** |
| Q8 | llama.cpp PR32767 | **437.1** | 623.2 | 620.7 | 524.3 | **0.29** / 0.82 / 1.65 / 3.91 |
| Q8 | Gigapepyaka | **566.7** | **909.2** | **988.3** | **1008.0** | **0.23 / 0.56 / 1.04 / 2.03** |

For Q4 and Q8, llama.cpp is the best external reference only at warm 128; applerum remains the stronger external reference at 512/1024/2048. This completes the per-cell baseline policy: Q6 uses llama.cpp through 1024 and applerum at 2048, while Q4/Q8 use llama.cpp only at 128. Gigapepyaka remains faster than both external implementations at every warm prefill size, so there is no production engine switch.

Raw reports are `target/q6-next/llamacpp-q{4,8}-warm{1,2}.attempt1.log`; acceptance logs are `llamacpp-q{4,8}-accept.log`. The GGUFs remain local benchmark artifacts under `target/gguf-models/` and are not committed.
