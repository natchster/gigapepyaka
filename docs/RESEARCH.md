# MLX and Metal optimization research

This is a living research backlog for Gigapepyaka. External speedups come from different models and GPUs and are evidence of mechanisms, not additive forecasts. The current Q8 core measurements are **799.1 warm prefill tok/s at 1K** and **51.8 decode tok/s** with the documented shared-slot row. Local Qwen4 references are 769.6 prefill tok/s with Splash Q8 and 42.4 ordinary decode tok/s with MLX-VLM oQ4e; the size-aware comparison below keeps quantization and speculative execution separate.

## Current implementation facts

- `mlx-rs 0.34` currently resolves a native MLX 0.32.2 build; backend changes need independent numerical qualification.
- At warm 128-token prefill after an earlier prefill, MoE gathers sorted activations once and routes all three expert projections through the MetalPerformancePrimitives affine-Q8 offset kernel with two simdgroups; cold 128 retains the exact expert-offset BM16 sorted-RHS implementation. At 512/1024 tokens it uses offset-all projections after the same sorted-RHS gather (MPP at warm 512/1024). `GIGA_MOE_Q8_GATHER=rhs` forces this layout elsewhere and `stock` restores the previous path. `GIGA_MOE_Q8=mlx` only disables the custom tiled path and is not a general layout selector; the pre-`c23ba38` comparison retained generic-LHS gate/up, while the current 128/512 defaults select sorted RHS independently.
- MoE prefill uses exact one-thread-per-slot inverse-route scatter for 768–1,408 slots (96–176 tokens) and 2048–3072 slots (256–384 tokens) after combined warm/cold qualification. `GIGA_MOE_INVERSE=scatter` forces it elsewhere; `argsort` restores the fallback. Promotion above 176 is blocked by the 191 cold regression and the earlier 1K warm regression.
- Ordinary MoE decode fuses post-selection router normalization by default; Q8/Q4 M=1 decode additionally defaults to a prewarmed single-simdgroup fused post-logits router kernel (`GIGA_MOE_ROUTER_FUSED=off` disables; Q6 opt-in) that computes sigmoid, correction bias, stable top-8 selection, and normalization bitwise with MLX. Q6/Q8 M=1 decode also fuse gate/up and clipped SwiGLU with native-equivalent arithmetic for both cold first-generation and warm decode since 0.9.51; down projection, weighted reduction, and shared-expert addition remain separate. Q4 retains stock gathered projections. A fixed-shape full-MoE compiled graph is available through `GIGA_MOE_DECODE=compiled`, but remains unpromoted after a repeatable warm fixed64 regression. Decode-only gate/up packing and custom M=1 down/combine occupancy are available through `GIGA_MOE_DECODE=packed` and `occupancy`, but remain unpromoted after warm and cold fixed64 regressions.
- GDN prefill uses fused serial token recurrence below 512 tokens and non-NAX C=8 chunked recurrence at 512+. `GIGA_GDN_PREFILL=fused` forces serial execution; `chunked` forces C=8 for diagnostics. This avoids the short-text fixed64 drift observed when C=8 was forced globally. Direct depthwise convolution avoids the sliding-window stack by default only when total prompt and chunk lengths are both at most 1024 tokens. Decode and longer prompts retain the original convolution; `GIGA_GDN_CONV=legacy` forces the original prefill fallback.
- GDN splits and reconcatenates Q/K/V around convolution in decode and prefill.
- MLA decode concatenates complete K/V/index histories on every token; prefill concatenates once per chunk.
- Ordinary decode already has one-step-ahead asynchronous evaluation.
- Multi-chunk prefill synchronously drains state at every chunk boundary.

## 1. Preallocated MLA/DSA caches

A complete candidate based on `6bd85bb` passed bitwise state/output, growth, DSA, donation, clone-isolation, and speculative-rollback checks, but was removed after fixed64 cold ABBA decode and round-trip regressions. Warm fixed64 and prefill controls were neutral to positive. See the rejected-candidate evidence in `docs/BENCHMARKS.md`; a retry must address first-touch cost rather than promote on warm results alone.

Replace growing concatenation with logical-length-plus-capacity storage and slice updates. Allocate in 256-position increments, donate newly produced arrays during initial prefill, and expose only the logical prefix to attention/DSA.

[MLX issue #3886](https://github.com/ml-explore/mlx/issues/3886) demonstrates an allocator pathology: growing allocations can miss Metal's buffer-reuse window and degrade unrelated later work. Current MLX-LM uses stepwise allocation and slice updates in its [KV cache](https://github.com/ml-explore/mlx-lm/blob/main/mlx_lm/models/cache.py).

Requirements:

- Test 255/256/257 growth, nonzero prefixes, multiple prefill partitions, and DSA 2048/2049/2050.
- Verify dropped DSA positions can be selected again and that the newest token appears exactly once.
- Use copy-on-write/branch arenas for cloned or speculative states; shared mutable capacity must not leak between branches.
- Require exact output/state agreement with concatenating decode.
- Measure allocation counts, active/cache/peak memory, and 1K/4K/8K behavior, not only short-prompt TPOT.
- Verify actual MLX donation in a trace; an API named `slice_update` is not proof that allocation was avoided.

## 2. Non-NAX chunked GDN prefill

The current serial kernel corresponds to [mlx-lm PR #1559](https://github.com/ml-explore/mlx-lm/pull/1559). A newer [MLX PR #4020](https://github.com/ml-explore/mlx/pull/4020) includes sequential, non-NAX simdgroup chunk, and NAX chunk implementations. Its non-NAX C=8 path supports GigaChat's exact Hk=16, Hv=32, Dk=Dv=128 shape.

The WY/chunkwise algorithm resolves triangular in-chunk corrections using matrix operations and transfers recurrent state once per chunk. [Prysm's Apple implementation](https://prysmlabs.ai/blog/gated-deltanet-apple-silicon) reports 1.54× end-to-end prefill at 4K on M4 Max, not M4 Pro.

Port requirements:

- Start with non-NAX C=8, not NAX C=16.
- Preserve GigaChat state layout, Q/K repetition, readout scaling, BF16 value/beta behavior, FP32 decay/state, and BF16 rounding before output RMS norm.
- Retain pre-exponential log-decay rather than taking a logarithm of an already rounded value near one. [mlx-lm PR #1870](https://github.com/ml-explore/mlx-lm/pull/1870) documents cumulative-decay underflow and bounded-ratio precautions.
- Do not automatically adopt upstream FP32 beta changes such as [MLX PR #4760](https://github.com/ml-explore/mlx/pull/4760); GigaChat currently uses BF16 beta.
- Test nonzero prefixes, zero-norm heads, strong/weak decay, ragged tails, chunk partitions, NaN/Inf, and real token hashes.
- Keep the serial path for exact fallback and initial speculative verification.

Chunking changes reduction order and must not be assumed bitwise-identical.

The initial port passed synthetic state/output checks at `1e-5` absolute-or-relative tolerance and retained the deterministic 128/512/1024/2048 hashes and tested real partitions. Forcing it on the short-text fixture changed fixed64, which blocked global promotion. The later shape-gated policy uses C=8 only at 512+ tokens and preserves the serial short-text golden. Fresh clean warm ABBA rounds initially improve 512/1024/2048 to 620.1/608.5/624.2 tok/s from 587.4/560.4/571.8; the later single-512 fused prologue and 1024 stock-RHS combination reached 701.7/698.4/667.9 in that campaign; the current Q8 defaults now report 564.1/779.0/799.1/754.9 at 128/512/1024/2048 after the 0.9.36/0.9.37 MPP qualifications and the 0.9.43 automatic 48 GiB wired-memory policy; warm 128/512/1024 use MPP Q8 offset experts while 2048 retains the prior BM24 path. Adding stock sorted-RHS experts at single-chunk 1024 reached 656.9 tok/s in its earlier campaign with neutral cold behavior. `GIGA_GDN_PREFILL=fused` retains the serial fallback and `chunked` forces the diagnostic everywhere. Full conditions, memory, hashes, and cold/warm tables are in `docs/BENCHMARKS.md`.

The C=8 prologue can also reuse the existing fused Q/K/decay/beta Metal kernel by returning log-decay before exponentiation. Focused inputs and recurrent state/output match bitwise. Repeated warm and cold qualification promotes it only for a single 512-token prompt, reaching **633.8 warm tok/s** with neutral cold behavior. The 1024 campaign gains only 0.3% and has a round-level regression; 2048 regresses in screening, so both retain separate preparation.

## 3. Compile larger stateless decode regions

The engine currently compiles individual norms/MLPs. [MLX's compilation guidance](https://ml-explore.github.io/mlx/build/html/usage/compile.html) recommends compiling the outermost useful pure function for common-work elimination and fusion.

Rapid-MLX has direct M4 Pro evidence for larger stateless decode blocks in [PR #5920](https://github.com/raullenchai/Rapid-MLX/pull/5920) and small-chain fusion in [PR #5919](https://github.com/raullenchai/Rapid-MLX/pull/5919). Do not add their percentages together.

Experiment:

1. Compile the fixed-shape M=1 MoE block, including router, gathered experts, clipped SwiGLU, weighted combine, and shared expert.
2. Keep dynamic cache mutation outside the compiled region.
3. Consider stateless GDN/MLA projection/output chains around the state boundary.
4. Use fixed rather than shapeless routing compilation and warm every specialization before measuring.
5. Preserve eager fallback and compare exact/near-tie routing and real output IDs.

[MLX PR #4461](https://github.com/ml-explore/mlx/pull/4461) changed compiled sigmoid precision. A backend upgrade can therefore change results even without a Giga code change.

The full fixed-shape M=1 grouped-Q8 MoE graph is implemented behind `GIGA_MOE_DECODE=compiled`. It includes router selection/normalization, gathered experts, clipped SwiGLU, weighted combine, and the shared expert, with separate legacy/official specializations and no dynamic state. Exact/near-tie IDs, tested BF16 outputs, extreme epsilon behavior, seven-token IDs, and fixed64 hash match eager execution. However, warm ABBA means regress from 43.4 to 43.0 decode tok/s and from 41.2 to 40.8 round-trip output tok/s; cold fixed64 does not improve. First synchronized compiled-call evaluation costs 131.96–220.96 ms in four fresh processes. It therefore remains opt-in, with full conditions in `docs/BENCHMARKS.md`. Revisit only with a backend change or a demonstrated fusion benefit, not on isolated graph-construction timing.

## 4. Replace the inverse `argsort` with scatter

For route order `order[j]`, the inverse mapping is:

```text
restore[order[j]] = j
```

Use a zeroed `u32[slots]` array, scatter `arange(slots)` at `order`, or a one-thread-per-slot Metal kernel. Assert exact equality with the second `argsort` for balanced, skewed, repeated-expert, and all-one-expert routes. Require bit-identical MoE output and real hashes.

A fixed 192-bin counting sort is a later experiment, not the starting point.

The one-thread-per-slot `u32` Metal scatter is the default for 1,024-route permutations and can be forced elsewhere with `GIGA_MOE_INVERSE=scatter`; `argsort` restores the fallback. It matches the former inverse exactly for balanced, skewed, repeated-expert, and all-one-expert routes, preserves bit-identical tested MoE outputs and real hashes, and improves isolated route preparation. Full 512/2K prefill is neutral, and outlier-inclusive 1K means regress across 30 samples per arm, so it remains shape-gated. See `docs/BENCHMARKS.md` for measurements and the validated 128 combination.

## 5. Direct GDN convolution and projection layout

### Decode convolution

Fuse history append, four-tap convolution, stabilized SiLU, and next-history output into one kernel. [mlx-lm PR #1741](https://github.com/ml-explore/mlx-lm/pull/1741) reported a large micro-kernel reduction but only 1.7–2.2% end-to-end improvement on M3 Ultra. [Rapid-MLX PR #5918](https://github.com/raullenchai/Rapid-MLX/pull/5918) is related M4 Pro evidence but does not isolate convolution alone.

Preserve materialization/FMA order, accumulation dtype, and BF16 rounding points. Safe math mode alone does not guarantee identical contraction or transcendental behavior.

### Prefill convolution

Replace the token-slice/stack loop with one depthwise causal-convolution kernel over `[tokens,channels]`. Each output reads at most three history values and three earlier in-chunk values. A small epilogue writes the final three history rows. This removes the 64 MiB logical window tensor at 1K per GDN layer.

An exact `as_strided` window view was also tested, avoiding per-token host slices and the stack while retaining the legacy multiply/sum. It is bitwise on focused and real 2048 checks but regresses to 677.8 tok/s from 707.3, with no memory reduction. Host slice construction is therefore not the dominant legacy convolution cost; the variant was removed.

`GIGA_GDN_CONV=shifted` is a distinct exact-output diagnostic: four shifted 2D views feed a fixed-shape compiled BF16 multiply/add chain, eliminating the window tensor and reduction without changing SiLU/history. It initially reaches 719.6 tok/s and preserves real hashes, but three ABBA rounds give only a 672.6 versus 668.6 mean gain, with a median regression and recurring candidate tails. Adding a 10 MB command-buffer limit regresses to 615.0 tok/s. It remains unpromoted. Two cold-512 ABBA rounds also regress to 150.9 tok/s from 155.8, so there is no cold-only shifted promotion. A later cold fixed64 campaign improves round 0 but regresses round 1, pooling to 15.1/15.3 control/shifted round-trip tok/s with exact hashes; that marginal mixed result is also unpromoted. Combining shifted convolution with Metal output norm initially wins every warm-2048 ABBA process and pools to 723.0 tok/s, but unforced defaults regress to 692.0/538.3 tok/s with a 388.3 outlier. The automatic dispatch was reverted; paired candidate wins alone did not establish a stable default. Full evidence is in `docs/BENCHMARKS.md`.

Applerum instead calls stock MLX `nn.Conv1d`. A pinned `ops::conv1d` probe with equivalent depthwise shapes is numerically rejected: at real-width length 1, channel 0, it produces 29.25 versus the required 29.375 after SiLU, with many other BF16 differences. No real-model timing was run. Stock convolution cannot replace the current BF16 per-tap accumulation under the exact-output contract.

Exact token-blocked direct kernels were also tested at T=2/4/8, reusing four convolution weights across tokens without constructing windows. All real hashes match and 2048 peak memory falls to 38.86 GiB, but mean throughput is 665.0/640.2/643.5 tok/s versus a 707.1 legacy control. T=4 has a favorable 720.3 median but severe retained outliers and a 640.2 mean. Weight reuse and fewer launches do not make this direct design competitive; all variants were removed.

A distinct 16-token register-ring variant then removed the remaining overlapping activation rereads while preserving bitwise BF16 output/state and both real hashes. It also lowers 2048 peak memory to 38.86 GiB, but a clean five-sample screen regresses from 708.7 to 684.7 mean tok/s, with disjoint 700.4–715.2 control and 675.0–697.6 candidate ranges. Reuse within this scalar per-channel organization is therefore exhausted as a performance direction; lowering memory or nominal loads is insufficient without addressing execution efficiency. The variant was removed after the screen. Full measurements are in `docs/BENCHMARKS.md`.

Cold short-prefill behavior was also measured directly on the 19-token fixed64 fixture. Two ABBA rounds reject legacy convolution: TTFT rises from 2.79 to 3.02 s and round-trip output throughput falls from 15.3 to 14.6 tok/s, with unchanged golden hashes. This rules out the legacy window graph as a cold round-trip remedy and avoids extrapolating the longer-prompt direct/legacy tradeoff to cold text generation.

Forced residual/GatedNorm fusion likewise does not transfer its cold-512 gain to cold fixed64. Two ABBA rounds have mixed paired directions and regress pooled round-trip output from 15.1 to 14.8 tok/s, with TTFT rising from 2.88 to 2.94 s and exact hashes. It remains default only at 512-row prefill; neither graph fusion nor legacy convolution closed the cold short-text gap before the later loader promotion.

On the later mapped-convolution baseline, forced GDN preparation is also neutral in two cold fixed64 ABBA rounds: pooled TTFT is 2.77 s in both arms and round-trip output is 15.4 tok/s at displayed precision, with opposite paired directions. It remains shape-gated to its existing validated ranges rather than being added to the cold 19-token path.

Packed QKVZ+BA projection likewise fails cold fixed64 qualification despite reducing launches. Two ABBA rounds reverse both TTFT and round-trip directions; pooled values are 3.03/2.96 s and 14.6/14.7 tok/s for separate/packed, with exact hashes. This small pooled difference is process variability, not evidence for a new default.

The remaining applerum-style MoE tail was also tested at `29e40df`: sorted RHS plus gather-based route restoration and stock MLX weighted reduction. Real-width parity and all fixed64 hashes pass, but one cold pair regresses and pooled round trip only changes from 14.5 to 14.7 tok/s while decode falls from 46.1 to 45.9 tok/s. The temporary prototype was removed; custom versus stock reduction does not explain the cold gap.

### QKVZ row layout

The existing custom dense BM=64 kernel was also isolated to QKVZ at M=2048, a cell missing from the earlier 128–1024-row campaign. It preserves the real hash and 39.62 GiB peak but reaches only 657.8 mean tok/s versus 705.6 for stock MLX. The smaller-shape rejection therefore extends to 2048 QKVZ; the source change was removed.

A load-time `in_proj_qkvz` row permutation was first tested with an incorrect per-head-Q/K/V layout, which changed the real hash; the synthetic fixture initially shared that wrong assumption. Correcting it to global Q heads, global K heads, global V heads, then Z, with `D*R`-wide V heads, makes synthetic mixed/Z/BA outputs bitwise and restores every real 2048 hash. Performance still fails: corrected mixed and mixed+direct average 620.9/616.2 tok/s against a clean closing control of 685.0 tok/s, and mixed-only peak memory rises from 39.62 to 40.36 GiB because original and reordered weights coexist. Both variants were removed. Do not cite the earlier hash change as an inherent row-reordering limitation; the controlling rejection is now measured performance. Raw evidence is in `docs/BENCHMARKS.md`.

`GIGA_GDN_CONV=mapped` is a separate exact-output diagnostic that reads convolution channels directly from the unchanged QKVZ projection. The layout is global Q heads, global K heads, then global V heads; V heads are `D*R` wide. A per-head-Q/K/V mapping or D-wide V indexing is incorrect. Real-shape bitwise probes and real 2048/fixed64 hashes pass, and peak 2048 memory falls from 39.62 to 38.86 GiB. However, two ABBA rounds reverse direction: mapped/control means are 680.5/662.2 then 649.1/657.0 tok/s. The pooled 664.8 tok/s did not replace the then-current 667.9 core result despite a favorable 691.6 median. It remains unpromoted for long prompts. An early cold-512 ABBA campaign reversed direction (178.9/176.0 then 145.5/151.3 control/mapped tok/s), with only a 0.9% pooled difference, and did not promote it on the old MoE baseline. On the later cold offset-all baseline, two new ABBA rounds favor mapped in both rounds, pooling to 181.5 versus 178.0 tok/s; two unforced defaults then average 182.4 tok/s and 2.81 s TTFT, narrowly exceeding applerum's 182.2 tok/s. Cold single-chunk 512 therefore now selects mapped convolution. Cold fixed64 is a distinct qualified exception: two ABBA rounds improve TTFT from 2.95 to 2.82 s and round-trip output from 14.8 to 15.3 tok/s, and two unforced defaults reproduce 45.9 decode/15.7 round-trip tok/s. Only the measured cold single-chunk 19- and 512-token paths are automatic. See `docs/BENCHMARKS.md`.

Direct prefill convolution is implemented with total-prompt and chunk-length dispatch. Tests establish bitwise output/history parity at the real channel width, including nonzero prefixes and ragged partitions, and all real hashes match. The initial all-shape experiment reached 331.9/545.0/536.3/514.8 warm tok/s at 128/512/1K/2K, but cold 2K regressed from 217.6 to 204.7 tok/s. Direct fixed64 decode also regressed from 43.4 to 43.0 warm and 18.4 to 18.2 cold. The promoted dispatch therefore uses direct prefill only through 1024 total/chunk tokens, retains legacy decode and 2K, and provides `GIGA_GDN_CONV=legacy`; see `docs/BENCHMARKS.md` for the follow-up ABBA evidence.

A compiled GDN output-norm/gating graph was tested with identical cast and multiplication order. Moving reshapes outside the compiled region was necessary for execution, but the real-width 19-token result failed bitwise equality. No real-model timing was run and the prototype was removed. This phase remains eager by default.

A separate `GIGA_GDN_OUTNORM=metal` kernel reproduces MLX's 32-lane/four-value RMS reduction and handles Z strides directly. Precise FP32 exponential is required: ordinary `metal::exp` caused a one-ULP mismatch. Focused and real hashes now pass. Three warm-2048 ABBA rounds give a small 668.2 versus 657.8 tok/s mean gain but a median regression to 680.2 from 690.6, so warm 2048 remains unpromoted. Cold fixed64 instead improves in both ABBA rounds, pooling to 2.75 versus 2.82 s TTFT and 15.5 versus 15.3 round-trip tok/s with exact hashes; two unforced defaults reproduce 45.7 decode/15.5 round-trip tok/s. It is automatic for cold single-chunk 19-token prefill and warm single-chunk 2048 in the later three-way promotion; other shapes retain their existing graph. A four-row/shared-weight variant also regresses to 676.5 tok/s against a clean 707.5 control and was reverted. Full distributions are in `docs/BENCHMARKS.md`.

## 6. Decode-specific grouped-Q8 MoE work

Prefill packing/fusion results do not answer the M=1 decode case.

### Router fusion

A decode-specific kernel can fuse score gathering and normalization, initially leaving stock `argpartition` untouched. GigaChat needs 192-expert support; upstream kernels limited to 128 experts are not drop-in. Preserve corrected-score selection versus raw-score normalization, `argpartition` order/ties, legacy zero-denominator behavior, and official epsilon handling.

Relevant small-scale evidence: [Rapid-MLX PR #5962](https://github.com/raullenchai/Rapid-MLX/pull/5962), [PR #5974](https://github.com/raullenchai/Rapid-MLX/pull/5974), and [oMLX PR #5315](https://github.com/jundot/omlx/pull/5315).

The M=1 implementation fuses only post-selection raw-score gathering and normalization. It reproduces MLX all-reduce's two four-value partials followed by SIMD reduction; simpler one-value-per-lane and scalar reductions were rejected after real-router comparisons exposed one-ULP weight differences. Exact/near-tie/diverse/extreme tests are bitwise for scores, IDs/order, and weights at 192 experts. Two warm ABBA rounds improve fixed64 from 43.5 to 43.6 decode tok/s and from 41.3 to 41.4 round-trip output tok/s; two cold ABBA pairs also show no regression. The fused router is now the default, with `GIGA_MOE_DECODE=eager` for the original operations.

### Decode-only projection packing

Pack routed gate/up along the output axis for one M=1 stock grouped call. This is not a rerun of rejected multi-row packing. [Rapid-MLX PR #5965](https://github.com/raullenchai/Rapid-MLX/pull/5965) found same-input projection packing worthwhile on M5 Max with bit-identical output. Only pack projections with compatible Q8 formats; do not quantize sensitive BF16 projections to enable packing.

The decode-only implementation is available behind `GIGA_MOE_DECODE=packed`. Packed weights, scales, and biases are shared with contiguous gate/up views for unchanged prefill/fallback execution, avoiding a retained duplicate allocation. Exact/near-tie IDs, both epsilon policies, tested BF16 outputs, prefill outputs, seven-token IDs, and fixed64 hash match the eager path. Nevertheless, warm ABBA means regress from 43.4 to 43.2 decode tok/s and from 41.2 to 41.0 round-trip output tok/s; cold fixed64 also regresses. It therefore remains opt-in, with full conditions in `docs/BENCHMARKS.md`. Router-normalization fusion and custom M=1 down/combine occupancy are now evaluated separately.

### M=1 grouped GEMV/down-combine occupancy

[MLX issue #4509](https://github.com/ml-explore/mlx/issues/4509) found stock M=1 gathered experts achieved much lower effective bandwidth than M=4 on M3 Ultra. [oMLX PR #4055](https://github.com/jundot/omlx/pull/4055) changed only down/combine occupancy and gained 2.3% on M5 Ultra. That setting is not an M4 Pro recommendation, but it is a concrete initial arm.

Preserve per-row Q8 arithmetic, FP32 routed product/sum, BF16 rounding, and the shared-expert addition point.

The `GIGA_MOE_DECODE=occupancy` experiment assigns one eight-simdgroup threadgroup to each output column, with one simdgroup per selected expert, BF16 row rounding, and ordered FP32 weighting/reduction in the same launch. Shared-expert addition remains outside. Synthetic small-shape rows stay within one BF16 ULP and combined/shared outputs within two ULPs; the real K=768 shape uses the established `4 + 5%|expected|` row and `1 + 5%|expected|` routed tolerances. Its different dot-reduction order changes the real fixed64 hash. Warm ABBA regresses from 43.4 to 42.6 decode tok/s and from 41.2 to 40.5 round-trip output tok/s; cold also regresses. It remains an unpromoted diagnostic arm rather than an M4 Pro win.

## 7. Qualify a newer MLX backend separately

[MLX 0.32.3](https://github.com/ml-explore/mlx/releases/tag/v0.32.3) added expert-aware row scheduling through [PR #4572](https://github.com/ml-explore/mlx/pull/4572), with improvements measured on M5 Ultra, not M4 Pro. The custom prefill path already assigns expert-specific ranges, so this is not a new technique to copy into it. Upgrades may help stock fallback/dense/shared paths and later evaluators.

Other relevant work includes custom-kernel source/hash caching in [PR #4568](https://github.com/ml-explore/mlx/pull/4568) and optional rejection of unexpected runtime compilation in [PR #4908](https://github.com/ml-explore/mlx/pull/4908). The latter can serve as a steady-state JIT qualification check.

Upgrade independently of Giga changes. [MLX issue #4631](https://github.com/ml-explore/mlx/issues/4631) documents numerical differences in 4-bit grouped QMM, not a proven Q8 bug; reproduce the test at Giga's Q8 shapes without assuming either a bug or bitwise guarantee.

### M4 Pro qualification at `3c17f50`

The default remains crates.io `mlx-rs 0.34.0` / `mlx-sys 0.7.0` with MLX 0.32.2, native commit `1f8e74e3f12f31365464a6867c6579f0e9b29d85`. At evaluation time crates.io had no newer `mlx-rs`; upstream `oxiglade/mlx-rs` main revision `f64029a0cfb778fd9fba5309e31b08c7450ddde7` supplies `mlx-sys 0.8.0`, mlx-c `a26f2d584a14ec619ae8db9a09be03becd47598a`, and MLX 0.32.4 at `36969c094354086e15d2a327a9c50feb20b9cf11`. This is the current supported upstream tuple, not a published crates.io release. MLX 0.32.5 is newer at `cfc675e9e59cb6ee29a647cf8fe87ef844eff879`, but neither released `mlx-sys 0.7.0` nor upstream mlx-c 0.8.0 supports it.

An initial isolated vendored `mlx-sys 0.7.0` source override to the full 0.32.5 commit failed in mlx-c `fast.cpp:642`: the new native `scaled_dot_product_attention` signature expects an integer `window_size` where mlx-c passes its string `mask_mode`. Thus `MLX_SYS_PREBUILT` is not an escape hatch: `mlx-sys` deliberately requires the exact native version pinned by mlx-c.

A later isolated worktree added the missing attention `window_size`, grouped-QMM `global_scale`, and IOKit link compatibility arguments to the vendored mlx-c build. This made MLX 0.32.5 compile and link without changing Giga model sources, but it is not a supported backend patch. The full release run passed 194 library tests and reported four failures: direct convolution again differed by one BF16 ULP at prefill length 1, element 5997 (`-0.0073242188` versus `-0.0072631836`), ordinary fixed64 SHA-256 changed to `76f05b7dd459224bc72f1b56dcc11c5903e81191ea81dbe9d7c6643b8f9b9fb6`, and two later real-model tests failed through the poisoned shared test lock. The changed golden output independently rejects the backend; no cold/warm benchmark or performance claim is permitted. The compatibility patches and records remain only under ignored `target/` worktrees.

The upstream 0.32.4 tuple compiled with unchanged Giga model code on the M4 Pro/64 GB, macOS 27.0 (26A428), Xcode 27.2 (27B52), Rust 1.100.0. Its full release run passed 147 library tests and failed two. `direct_convolution_matches_fallback_with_diverse_gigachat_width_values` failed at prefill length 1, element 5997: direct output was -0.0073242188 versus fallback -0.0072631836, one BF16 ULP. The focused single-thread rerun failed identically. The real fixture preserved seven-token IDs `[9375,10383,2356,3712,783,21900,16]` and `Столица России — Москва.`, confirmed again through `giga generate`, but ordinary fixed64 SHA-256 changed from `dd322fb8503d986c15c7636d6e4cb7d977f2fd341855401887b4d6d8c7fa091d` to `76f05b7dd459224bc72f1b56dcc11c5903e81191ea81dbe9d7c6643b8f9b9fb6`. The DFlash fixed64 assertion was not reached after the ordinary-hash failure, and binary tests did not run after the library suite failed. Cold/warm and idle-server benchmarks were therefore not run; this is a numerical rejection, not a no-gain result. The unchanged default subsequently passed all 149 library and seven binary tests, including the real-model golden fixture. Raw build/test/probe records are under `target/mlx-backend-3c17f50/`.

A later 0.32.4 real fixed64 run with `GIGA_GDN_CONV=legacy` still produces the same non-golden `76f05b7dd459224bc72f1b56dcc11c5903e81191ea81dbe9d7c6643b8f9b9fb6`. Direct convolution is therefore not the sole backend incompatibility; no performance campaign or relaxation of the numerical rejection follows.

A standalone deterministic probe used unsorted affine Q8, group size 64, eight experts, M=1/2/4/8/16, and Giga's `(N=768,K=2560)` and `(N=2560,K=768)` shapes. Stock `gather_qmm` was bitwise-identical between 0.32.2 and 0.32.4 at every tested shape. M=1 also matched per-expert `quantized_matmul` exactly on both versions; M=2/4/8 did not, on either version. At M=16, 0.32.4 changed per-expert `quantized_matmul` but not `gather_qmm`: against the FP32-dequantized reference, per-expert RMSE at the two shapes improved from 0.237401/0.098976 to 0.084071/0.045357, while gathered RMSE stayed 0.116054/0.062866. All outputs were finite. These results reproduce the issue's path distinction at Q8 without asserting a Q8 bug or bitwise contract; the existing sorted stock/custom Giga-shape tests passed on 0.32.4.

The custom-kernel source/hash cache and `MLX_METAL_RUNTIME_COMPILE=0` are both absent from 0.32.4 and first appear in the numerically rejected 0.32.5 source. Source inspection also shows that the 0.32.5 generated-source cache belongs to the closure returned by one `metal_kernel` construction. Giga currently constructs `MetalKernel` anew for each operation call, so that cache would not persist across those calls without a separate engine change; the existing per-process compiled-library cache is a different mechanism. No custom-kernel caching or runtime-JIT performance result is claimed.

A separate pinned-0.32.2 audit rejects wrapper-only caching as a sufficient remedy. `MetalKernel::new` only constructs the native closure; every `apply` builds a fresh config, and the native closure regenerates the signature/source and constructs a new `CustomKernel` for the lazy array. Reusing the Rust `MetalKernel` would avoid attribute discovery during construction but would not reuse the generated source or native node. A meaningful host-side cache therefore needs a native/backend design, while JIT remains part of cold measurements. No timing campaign is justified for wrapper caching alone.

For residency, 0.32.4 adds optional `MLX_METAL_RESIDENCY_REFRESH_INTERVAL_MS`, default 0, while the MLX wired limit remains 0 unless explicitly set. Giga does not set either. The 0.32.5 change that avoids wiring caller-owned buffers was inspected but not benchmarked because the patched backend failed numerical qualification. No wired/cache limit or global `sysctl` setting was changed, and no idle-TTFT or steady-state residency gain is claimed. M5/NAX scheduling and kernel results do not transfer to this M4 Pro qualification.

The 2026-12-06 open-PR audit adds three source-derived candidates. [PR #4852](https://github.com/ml-explore/mlx/pull/4852) tracks in-flight buffer uses by stream and reuses released storage with reader/writer fences. Its small-model results reduce temporary memory sharply but have mixed wall times and no GigaChat evidence. The 423-addition allocator/encoder change was isolated as a native candidate for first-use/allocation stalls, not assumed to be a safe drop-in. A pinned-backend adaptation compiled and preserved both real hashes and all 214 library/11 binary tests, but both warm-2048 candidate processes regressed, pooling to 627.8 versus 694.3 tok/s with unchanged peak memory. It is therefore rejected rather than retained as a tail remedy; the partial old-API adaptation and raw patch are documented in `docs/BENCHMARKS.md`. [PR #5026](https://github.com/ml-explore/mlx/pull/5026) optimizes Metal kernel-name string construction and could reduce host overhead, but publishes no GigaChat or large-model speedup. An isolated pinned-source application failed around matmul/quantized/reduce/attention/sort context, including overlapping quantized hunks that could not be applied safely with fuzzy matching. No candidate binary or benchmark resulted, so this is a compatibility limitation rather than a performance rejection; the stock build is unchanged. [PR #5046](https://github.com/ml-explore/mlx/pull/5046) works around compiled scalar BF16 casts and may affect numerics; its timing is not a performance result. None is enabled or presented as an adopted optimization.

The extended audit excludes two nearby paths. [PR #5073](https://github.com/ml-explore/mlx/pull/5073) explicitly leaves prefill accounting unchanged when every expert is read, so it is not a warm-2048 prefill remedy. [PR #3596](https://github.com/ml-explore/mlx/pull/3596) coalesces sub-256-byte Metal cache buckets; an isolated exact-output build passes all tests but regresses warm 2048 from 705.2 to 695.7 tok/s and cold fixed64 from 15.8 to 15.2 round-trip tok/s, with unchanged peak memory. It is rejected after those screens, with the native patch retained under `target/small-alloc-results/`.

A source-derived dispatch audit covers the dominant warm-2048 QKVZ projection `(M=2048,N=12288,K=2560)`, BF16 activations, affine Q8/group 64, transposed weights, and biases. NAX is unavailable because the M4 Pro is below the native generation-17 predicate. Split-K targets approximately 512 threadgroups, but this shape already has thousands of BM32/BN32 tiles, so `split_k=1` falls through to the ordinary non-NAX `qmm_t` BM32/BN32/BK32 path. The 0.32.4 changes primarily affect QMV, NAX, and split-K reduction rather than this matrix cell. Therefore a whole-backend upgrade offers no source-supported QKVZ performance remedy even before its numerical rejection; future dense work must change the actual non-NAX kernel or model graph.

The direct non-NAX kernel experiment is [MLX PR #4826](https://github.com/ml-explore/mlx/pull/4826), which adds 64×64 large-M affine QMM tiles and reports a 9.8% isolated M4 Max gain at 8-bit/M=2048. A pinned-0.32.2 adaptation preserves the real 2048 hash but fails end-to-end: candidate process means are 663.0/672.0 tok/s against a clean opening control of 711.1, with pooled median regressing from 700.6 to 663.8. The closing control also has an outlier, retained in the 669.1/667.5 pooled means. No second round or promotion is justified; stock MLX was rebuilt. This rejects the tested end-to-end cell, not the PR's isolated M4 Max evidence. The related [PR #4204](https://github.com/ml-explore/mlx/pull/4204) 128×64 configuration also regresses to 658.6 mean tok/s versus 693.1 for a clean control, with both candidate processes slower. Larger non-NAX tiles are therefore exhausted at this shape; do not add 128×128 or broader tile variants without a new mechanism.

## 8. Bounded asynchronous multi-chunk prefill

The implementation is available behind `GIGA_PREFILL_ASYNC=on`; unset, `off`, and other values retain synchronous prefill. For ordinary prompts larger than one chunk, it retains one boundary snapshot containing hidden output and recurrent/attention state, schedules it with `async_eval`, constructs only the next host graph, then drains the previous snapshot before scheduling another. The final chunk is synchronously evaluated before logits construction/readback, and a later construction error drains the outstanding prefix. Single-chunk and NextN/DFlash prefill retain the synchronous path.

Forced async/sync comparisons at 512/1024 chunks on a real 2K prompt match logits and every state array bitwise and retain the single-chunk greedy token; a ragged 2049-token partition also matches sparse selections/state, and a second-chunk invalid-token failure preserves the evaluated 1K prefix. Nevertheless, warm 2K improves only from 518.5 to 520.1 tok/s, cold 2K regresses from 307.2 to 293.0 tok/s, and peak memory is unchanged at 39.01 GiB warm and 38.68 GiB cold. The single-chunk 128/512/1K controls confirm run variability rather than a general gain. It therefore remains unpromoted. Full cold/warm, round-trip, memory, hash, and failure-handling evidence is in `docs/BENCHMARKS.md`.

A separate `GIGA_MOE_SHARED_ASYNC=on` experiment overlaps the independent shared-expert MLP with routed work on another GPU stream. It passes a bitwise synthetic check and all real 2048 hashes. Two ABBA rounds pool to 667.4 async versus 652.2 sequential tok/s with neutral medians, but paired directions reverse and both retain severe tails. The mapped-convolution combination also trails a clean control, 682.1 versus 693.9 tok/s. It remains an opt-in diagnostic, not a parity remedy. Cold 512 also regresses to 152.1 versus 159.7 tok/s, and a thread-local persistent-stream revision regresses warm 2048 to 629.0 versus a clean 705.3 control. Cold fixed64 adds a severe first-round regression to 12.1 round-trip tok/s from 13.6, followed by a neutral-to-positive second round; exact hashes do not overcome that instability. No cold or persistent-stream promotion follows. Full evidence is in `docs/BENCHMARKS.md`.

## 9. Fused SDPA after cache storage is fixed

Evaluate [MLX fused scaled-dot-product attention](https://ml-explore.github.io/mlx/build/html/python/_autosummary/mlx.core.fast.scaled_dot_product_attention.html) for dense M=1 decode, dense causal prefill, and selected sparse K/V sets. Probe QK width 192 and V width 128 explicitly and verify lower-right causal alignment with nonzero prefixes.

Compare attention output, final state, DSA sets, and real IDs. Do not combine this change with cache preallocation in one experiment.

The `GIGA_MLA_SDPA=fast` experiment preserves FP32 accumulation/output and the original path under unset or `legacy`. MLX 0.32.2's vector kernel supports the actual QK=192/V=128 shape for M=1 and sparse selections, but full prefill over eight query rows falls back to ordinary MLX operations at this mismatched width. Lower-right causal alignment requires slicing K/V to `position + query_rows` before the call, especially when a mixed dense/sparse chunk contains a suffix beyond the dense queries.

Synthetic dense, causal-partition, and 2048/2049 DSA probes are finite and match within `2e-6`; MLA histories and ordered DSA indices are bitwise unchanged. Seven-token real output also matches. However, forced-fast fixed64 changes SHA-256 from `dd322fb8503d986c15c7636d6e4cb7d977f2fd341855401887b4d6d8c7fa091d` to `2ef4af747dee9b74c6b40fcc78b44cf8d3a7c4bbdcd4019eb6a21bce8fbd9b73`, first diverging at token 10. It therefore remains an unpromoted diagnostic. The later full-prefill 2048 ABBA result and its rejection are in `docs/BENCHMARKS.md`. An eight-row blocked variant reaches the vector kernel with correct tested outputs but takes 73.58 s at 2048 (27.8 tok/s), so hundreds of small calls are not a viable substitute for a fused large-prefill kernel. All blocked code was reverted.

## 10. December 2026 GigaChat and 128-token updates

### Official model/runtime changes

The current official models are [GigaChat4-37B-A4B](https://huggingface.co/ai-sage/GigaChat4-37B-A4B) revision `af4aac63c24348e7bcfce5c3b8fd57824364fb65` and the larger [GigaChat4-708B-A41B](https://huggingface.co/ai-sage/GigaChat4-708B-A41B) revision `4606462222c96128c055763cebb5285a99c8f0e2`, both updated 2026-12-01. The 37B model retains 32 layers and 192 routed experts; 708B has 64 layers and 256 experts. The [technical report](https://github.com/salute-developers/gigachat4/blob/81b0dd849dcbbd4c2f909214386c7e5e90680327/GigaChat_4.pdf) and [SGLang integration](https://github.com/sgl-project/sglang/pull/50613) provide GDN/MLA mechanisms, not Apple results. The official 708B cookbook uses 16×H100 with 8192-token inputs; no 37B, M4 Pro, or 128-token benchmark was found.

The official dense-prefill/K-only-indexer handoff skips query-side DSA work through 2048 tokens. Current `Mla::prefill_chunk` already has this property: `sparse_history` performs query projection, relevance scoring, and top-K only after the boundary. The compiled DSA head-sum update in [mlx-lm PR #2046](https://github.com/ml-explore/mlx-lm/pull/2046) therefore offers no 128-token win here. Sparse MLA in [PR #2027](https://github.com/ml-explore/mlx-lm/pull/2027) is long-context work, and approximate indexer-head pruning is quality-affecting and excluded.

GDN projection/prologue/layout fusion and factored GatedNorm are plausible secondary experiments, but official evidence is CUDA/H800 and mostly larger shapes. One reported 128-row prologue microkernel gain produced only 0.364% end-to-end improvement at 1K on a different model. A C=64 WY recurrence would change reduction order and requires a separate opt-in; it is not a default candidate. Preserve `gdn_round_beta_to_input_dtype=True`, recurrent state, BF16 convolution products, FP32 statistics, and all reduction/cast boundaries. NVIDIA FlashInfer, DeepGEMM, FP8-KV, TP/EP scheduling, and warp-tile settings are not portable recommendations.

The open [MLX PR #5074](https://github.com/ml-explore/mlx/pull/5074), refreshed 2026-12-06, targets NAX C=16 with masked Neumann/residual inversion, WS reassociation, fewer K loads, and less scaling. Its reported M5 gains do not transfer directly to M4 Pro. I tested only the C=8-compatible WS reassociation, `K·S` before `Tinv·(K·S)`: tests and real hashes passed, but full ABBA candidate means were 666.4/680.1 tok/s and the pooled median regressed, so it was reverted. A separate C=8 K-fragment reuse probe removed one global load with unchanged arithmetic but reached only 668.9 tok/s and was reverted; register pressure is unconfirmed without a hardware counter. The remaining NAX inversion and scaling changes have not been ported and require their own exact-output experiments. Kernel-level profiling limits their expected value: C=8 recurrence totals 0.165 s across 24 layers in one recurrent probe and 0.180 s in the detailed run, while input projection/convolution take 0.537/0.235 s. A true C=16 kernel is therefore lower priority than dense Q8 projection and convolution work, not an assumed parity remedy. However, the existing packed-input/direct-convolution alternatives are not remedies either: current-path screens average 661.4/584.8 tok/s and 601.6 combined, versus 691.1 control. Future work needs a different dense-Q8 or convolution implementation, not simply enabling those flags.

### Model and backend pins

The Q8 repository remains at `993ddc4c4fd0167ec4d1c595b77c402e96e2d32e`; BF16 methodology remains at `42273b290500138935910b4dd5f388d48cfd3412`. No newer weights, `generate.py`, benchmark scripts, or DFlash artifacts exist to adopt. DFlash hashes still match the pinned artifact.

There is no compatible released Rust backend upgrade: `mlx-rs` remains 0.34.0 with native MLX 0.32.2. Upstream pins MLX 0.32.4 and mlx-c 0.8.0; unmodified MLX 0.32.5 does not compile through that tuple. A locally patched 0.32.5 build now has the same numerical rejection as 0.32.4. Relevant source mechanisms include:

- [PR #4572](https://github.com/ml-explore/mlx/pull/4572), expert-offset grouped-Q8 row scheduling in 0.32.3. The custom large-prefill path already has expert ranges; the useful experiment is the stock small-M path, not copying the same scheduling again.
- [PR #4787](https://github.com/ml-explore/mlx/pull/4787), non-NAX small-M dense affine QMM. It does not establish a grouped-MoE win at GigaChat's 5.33 rows/expert.
- [PR #4760](https://github.com/ml-explore/mlx/pull/4760), FP32 GDN beta. GigaChat requires BF16 beta behavior, so this is not a compatible numerical update.
- [PR #4568](https://github.com/ml-explore/mlx/pull/4568), custom-kernel source caching. Giga recreates `MetalKernel` per operation and would need object retention to benefit; host construction is only about 1% of 128 TTFT.

### Hardware model for the 128 ceiling

Each routed/shared expert has 5,898,240 parameters, or 6.27 MB in affine Q8 including scales/biases. Across 31 MoE layers, one pass over all 192 routed experts plus one shared expert is **37.49 GB** before attention, activations, and temporary state. This is a once-per-expert model, not a measured DRAM counter; heavy experts can require more reads.

| Tokens | Mean routed rows/expert | Routed+shared traffic | Useful MoE arithmetic intensity | Profiled pre-`c23ba38` path |
|---:|---:|---:|---:|---|
| 128 | 5.33 | ≈37.32 GB | 11.29 FLOP/B | Generic-LHS gate/up; stock BM16 down |
| 512 | 21.33 | ≈37.49 GB | 44.94 FLOP/B | Custom paired gate/up |
| 1024 | 42.67 | ≈37.49 GB | 89.88 FLOP/B | Custom separate projections |
| 2048 | 42.67 per chunk | ≈74.99 GB across two chunks | 89.88 FLOP/B | Two 1K chunks |

The 128 instrumented feedforward time of 324.60 ms corresponds to an effective **115 GB/s**, only 42% of theoretical M4 Pro bandwidth, not a hardware counter. The absolute once-per-expert stream floor is **137.34 ms** at 273 GB/s, or **249.72 ms** at 55% efficiency before GDN/MLA. Thus 128 should not be expected to reach 1K throughput by scheduling alone. A sorted-RHS BM16 tile model produces only about 33% useful rows at the average 5.33-row occupancy. Larger prompts reuse the same expert bank and increase useful rows to 21.33/42.67, while 2K streams it twice and adds recurrent/causal work.

### Measured routing skew

`GIGA_MOE_ROUTE_STATS=on` replaces the uniform estimate for the 128 seed-zero prompt. Across 31 MoE layers, distinct experts range from 79 to 181 (mean 119.16). Mean rows/expert range from 5.66 to 12.96, and the largest expert ranges from 41 to 127 rows. Thus BM16 useful fraction ranges from 35% to 81% (mean 56%), not a uniform 33%. This is a mixed heavy/light occupancy problem, not merely average padding.

Only 3,694 expert-layer banks are selected, versus 5,952 in the full-bank upper bound. Routed+shared traffic under the measured selection model is **23.34 GB**, giving an **85.51 ms** ideal floor at 273 GB/s and **155.47 ms** at 55% efficiency. The 324.60 ms instrumented feedforward time corresponds to **71.9 GB/s**, about 26% of theoretical bandwidth. This is not a DRAM counter, but it demonstrates substantial headroom from tile occupancy, reduction latency, and dispatch before the physical ceiling.

### Experiment order

1. A stock-derived BM=8/BN=32/BK=32 small-M grouped kernel was implemented and rejected. Sorted RHS/down probes passed, but gate/up used generic gathered QMM rather than `gather_qmm_rhs`; its different tile geometry broke stock parity. The implementation was removed without real-model or performance runs. Do not rerun rejected BM32/64 small-M variants unchanged. That custom-kernel rejection did not test or reject a stock gate/up call with pre-gathered activations and no `lhs_indices`; section 17 records that missing control and the later sorted-RHS promotion.
2. If BM=8 remains below the useful 50–55% bandwidth region, a separate weight-stationary 4–8-row split-K experiment is justified only with per-operation tolerances and real golden checks.
3. GDN normalization/decay preparation passes exact output/state checks. Alone, warm ABBA changes by −0.005% and cold effects are inconsistent. It is promoted for 96–176 and 256–384-token chunks in the validated combinations; `GIGA_GDN_PREPARE=fused` forces it elsewhere and `unfused` restores separate operations. Factored GatedNorm and C=64 recurrence are independent higher-risk work.
4. Reject any claim based solely on dense small-M Q8, M5/NAX results, cold first-touch, or an isolated microkernel. Stock MLX already beats the existing direct dense custom tiles at the tested small shapes.

## 11. Qwen4, Splash, and GigaChat refresh (2026-12-05)

### New GigaChat evidence

The official 37B FP8 repository advanced from `af4aac63c24348e7bcfce5c3b8fd57824364fb65` to [`1b4ca599016ae8171b67e288811146219c93eea7`](https://huggingface.co/ai-sage/GigaChat4-37B-A4B/commit/1b4ca599016ae8171b67e288811146219c93eea7) on 2026-12-02. Only license text changed; weights, configuration, chat template, and inference code did not. The new Noncommercial License 1.0 allows noncommercial use by individuals and organizations, while still prohibiting commercial use and commercially generated outputs. The local Q8 checkpoint remains pinned separately; read the license supplied with the actual checkpoint. BF16/GGUF official repositories have corresponding license-only revisions. The 708B model remains at `4606462222c96128c055763cebb5285a99c8f0e2`, and the technical-report repository remains at `81b0dd849dcbbd4c2f909214386c7e5e90680327`.

SGLang GigaChat files did not change through `3571abd8b2465977759348b441e0fcc896209b06`. Its new [causal-convolution prefetch](https://github.com/sgl-project/sglang/pull/54463) uses an eight-token register ring and T=16 blocks, with bitwise BF16 output/state checks. It improved one large SM107 microkernel but regressed tiny 1–4-token cases and produced only 0.990–0.994 end-to-end TTFT ratios for another model. This justifies a later Metal prefetch experiment, not a claimed GigaChat/M4 gain. [DSA ShardQ](https://github.com/sgl-project/sglang/pull/53167) starts at 2048 rows and regresses at 512, so it is not a 128-token candidate.

[MLX PR #4922](https://github.com/ml-explore/mlx/pull/4922) adds accepted-prefix GDN state outputs useful for transactional DFlash verification, but requires a newer backend and has no short-prefill benefit. The unmerged [oMLX GigaChat DFlash PR #5917](https://github.com/jundot/omlx/pull/5917) reports 1.32×/1.43× M5 Max decode gains without raw throughput or exact full-output comparisons; “128” is a decode fixture, not prompt prefill. M5-only INT8-activation Q8 gather in [oMLX PR #5945](https://github.com/jundot/omlx/pull/5945) explicitly excludes M1–M4 and short verification. No reproducible 37B/708B 128-token prefill result was found.

### Qwen4 native architecture and measured scope

[Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B/tree/849378c8db0d4537b7c6731738147378729d8920) is a real 2026-12 release, not a Qwen3.5 alias. It has 40 layers in ten 3×GDN+1×QSA groups, 256 routed experts with top-8 plus shared, intermediate width 512, hidden width 2048, and the same GDN head geometry as GigaChat. It also has hyper-connections, a 20.48B-parameter n-gram table, and MTP; those have no direct GigaChat equivalent. QSA block attention is not drop-in MLA/DSA.

Day-0 Apple support is in [mlx-vlm PR #2897](https://github.com/Blaizzy/mlx-vlm/pull/2897), with [oMLX 0.8.5](https://github.com/jundot/omlx/releases/tag/v0.8.5) providing the optimized runtime. Its fused GDN prework and grouped expert scheduling are relevant; QSA direct-index kernels, hyper-connection fusion, PLE offload, and MTP are not 128-token GigaChat remedies. Public M4 Pro Qwen4 results use oQ3e/oQ4e with MTP and sometimes 48 GB/offload, so they are not a new Q8 ordinary-decode parity target.

### Splash mechanisms and local mapping

Splash [`847c53d85470b526ad7cd7e7893ea25e27c69c4c`](https://github.com/incoai/splash/commit/847c53d85470b526ad7cd7e7893ea25e27c69c4c) supports Qwen4 through its Qwen4Exp path. Its [Qwen4 PR #951](https://github.com/incoai/splash/pull/951) reuses existing templated Metal kernels rather than adding a Qwen4-specific engine. Published M5 Pro throughput includes DFlash and newer hardware and is not M4 Pro evidence.

The transferable short-prefill mechanisms are:

1. M32 outer expert tiles with live M8/M16/M32 inner products and indirect dispatch over occupied tiles only. This differs from the rejected BM=8 outer-tile and rejected small-M BM32/64 variants. The actual 128 route log has 1,409 banks with 1–2 rows, 1,392 with 3–8, 450 with 9–16, 251 with 17–32, and 192 with at least 33. Stock BM16 needs 4,604 tiles at 43.1% aggregate useful rows. M32 outer tiles need 3,989 tiles (13.4% fewer weight-streaming tiles); live inner rows reach 62.7% useful occupancy. A separate <=2-row column path would reach 77.1%, but changes reduction order and must remain a separate numerical arm. The local fixed-grid live-inner version is implemented behind `GIGA_MOE_Q8_LIVE=on`; it matches the original custom kernel bitwise in synthetic tests but changes fixed64 and reaches only 265.9 warm 128 tok/s. It is rejected and does not implement Splash's indirect dispatch.
2. Final-layer read-row pruning, reported at 1–2.3% prefill in Splash's history. GigaChat computes all final-layer MoE rows before selecting the last hidden row. Pruning 127 of 128 rows in one of 31 MoE layers represents about 10.4 ms of the 324.60 ms instrumented feedforward budget. The local opt-in implementation preserves tested state and real output hashes but has bounded final-hidden drift (0.125 absolute after the sorted-RHS default; 0.0625 before it) and fails warm outlier-inclusive performance qualification; see `docs/BENCHMARKS.md`.
3. Full packed QKVZ+BA GDN projection and broader prologue/output fusion. These extend, rather than repeat, the neutral mixed-Z and fused-prepare probes. They are secondary because GDN is 83.70 ms versus 324.60 ms feedforward in the instrumented 128 profile.
4. Startup pipeline/shape warmup can move first-use work before readiness, but does not reduce warm execution or eliminate the physical first-touch cost.

Do not revive stock gate/up packing, whole-expert fusion, INT8 activation on Apple9, SSD streaming, sparse long-context attention, or speculation from this evidence. Splash keeps gate/up and down separate on the initial live-tile path, which avoids confounding scheduling with fusion.

### Exact isolated expert-offset result

MLX [PR #4572](https://github.com/ml-explore/mlx/pull/4572), included in 0.32.3+, assigns sorted BM16 row tiles by expert offsets. The custom large-prefill path already has expert ranges, but the 128-token stock path does not. An isolated probe compared the pinned 0.32.2 control with the previously built 0.32.4 backend at E=192, 1,024 sorted slots, group 64 Q8, and the first real 128 route histogram. It used `(N=768,K=2560)` with reversed gather indices and `(N=2560,K=768)` without gather, five warmups and 20 samples in each of four ABBA processes per backend. Output FNV-1a hashes matched exactly at both shapes and all values were finite.

| Projection | MLX 0.32.2, ms | MLX 0.32.4, ms | Change |
|---|---:|---:|---:|
| Gate/up `(768,2560)` | 3.67 mean; 3.65 median | 3.63 mean; 3.61 median | 1.0% less time |
| Down `(2560,768)` | 3.02 mean; 3.00 median | 2.46 mean; 2.43 median | 18.5% less time |

The combined two-gate/up-plus-down time falls 6.1%. This is a kernel-only result, not an end-to-end claim or permission to upgrade the numerically rejected whole backend. Because the probe holds operand layouts fixed while changing backends, its down-dominated result scopes the backend/scheduler comparison to those layouts; it does not compare generic-LHS gate/up with pre-gathered sorted-RHS gate/up. The resulting down-only `GIGA_MOE_Q8_OFFSETS=down` port matches stock bitwise at boundary and real shapes. Alone, one two-warmup process has repeated multi-second tails, and seven-warmup rounds produce only 0.9% pooled mean gain with one paired-process regression. In the exact 128-token combination with fused prepare and scatter, it passes repeated warm/cold no-regression and becomes the default at 1,024 slots. Gate/up remained generic-LHS stock in that campaign; `c23ba38` subsequently applies pre-gathered sorted RHS and the offset scheduler to gate/up at 128. Full tables are in `docs/BENCHMARKS.md`; raw reports are under `target/research-qwen4-scheduling/`.

### Updated experiment order

1. The down-only expert-offset BM16 port has bitwise stock and real-hash checks. It was inconsistent alone but passes in the exact 128-token prepare/scatter combination and is now shape-gated default behavior at 96–176 tokens after the follow-up range campaign. Do not extend this promotion to live-row or other fusion changes.
2. The fixed-grid M32/live-inner candidate is implemented and rejected after fixed64 drift and a 265.9 tok/s warm 128 screen. A future retry needs genuine indirect occupied-tile dispatch and a new numerical qualification; keep the <=2-row column path separate because of reduction order.
3. Final-row pruning remains `GIGA_FINAL_MOE=last-row` for diagnosis only; severe warm tails and mean regressions block promotion despite exact tested output/state. A later cold fixed64 campaign is also neutral at 15.4 tok/s displayed round-trip throughput, with opposite TTFT directions and exact hashes, so it is not a cold-text remedy. A recovered-host requalification regresses from 15.6 to 15.5 tok/s, confirming that pruning should remain off.
4. Broader GDN projection/prologue fusion and causal-convolution prefetch are later, independent experiments. Preserve GigaChat's BF16 beta, FP32 Q/K/decay/state, and exact fallback.

## 12. Opt-in inventory and combined 128-token promotion

All existing experimental paths were audited before combining them. “Excluded” does not imply a newly repeated failure; it records the controlling earlier evidence.

| Candidate | Scope and controlling evidence | Combined test decision |
|---|---|---|
| `GIGA_MOE_Q8_OFFSETS=down` | Exact stock parity; inconsistent alone at 128 | Included at 128; promoted at 768–1,408 slots after the range campaign |
| `GIGA_MOE_INVERSE=scatter` | Exact; neutral at 512/2K, regressive at 1K | Included at 128; promoted at 768–1,408 routes after the range campaign |
| `GIGA_GDN_PREPARE=fused` | Exact; neutral warm, inconsistent cold alone | Included at every size; promoted for 96–176-token chunks after the range campaign |
| `GIGA_MOE_Q8_SWIGLU=fused` | Exact custom-kernel policy; mixed 512 result, 1K no-win | Included at 512; combination regressed |
| `GIGA_MOE_Q8_SWIGLU=whole` | Exact tested hashes; severe occupancy loss | Excluded |
| `GIGA_PREFILL_ASYNC=on` | Bitwise state/output; neutral warm and regressive cold | Included at 2K, the only multi-chunk core size; combination regressed |
| `GIGA_GDN_PREFILL=chunked` | Warm 1K/2K gain, but fixed64 drift and cold non-recurrence | Not promotion-eligible; excluded |
| `GIGA_FINAL_MOE=last-row` | Bounded hidden drift and recurrent warm tails | Excluded |
| `GIGA_MOE_Q8_LIVE=on` | Fixed64 drift and 265.9 tok/s at 128 | Excluded |
| `GIGA_DENSE_Q8=tiled` | Exact tested hashes but all-shape dense regressions | Excluded |
| `GIGA_MLA_SDPA=fast` | Fixed64 drift; no qualified timing | Excluded |
| `GIGA_MOE_DECODE=compiled|packed` | Exact decode hashes but warm/cold regressions | Decode-only; not combined with prefill |
| `GIGA_MOE_DECODE=occupancy` | Decode regression and fixed64 drift | Decode-only and numerically ineligible |
| `GIGA_GDN_RECURRENT=fused` | Decode-only diagnostic | Not a prefill candidate |
| `GIGA_BATCH_SACRIFICIAL_DECODE=on` | Extra diagnostic work; no net speedup | Not an optimization candidate |
| Preallocated MLA/DSA caches | Removed after cold decode regression | No source available to combine |
| BM=8 small-M and NAX tiles | Removed after numerical/instability failures | No source available to combine |
| Small-batch offset scheduling | Removed after fixed64 changed to `2ef4af747dee9b74c6b40fcc78b44cf8d3a7c4bbdcd4019eb6a21bce8fbd9b73` | Numerically ineligible; no timing campaign |

Fallback-only switches (`GIGA_MOE_Q8=mlx`, `GIGA_MOE_PREFILL=unsorted`, `GIGA_MOE_Q8_PAIR=separate`, `GIGA_GDN_CONV=legacy`, and eager decode) are controls for their specific branches, not disabled performance candidates or evidence that every stock operand layout was tested. In particular, `GIGA_MOE_Q8=mlx` does not itself choose an operand layout: the pre-`c23ba38` diagnostic campaign retained generic-LHS gate/up and was not equivalent to applerum's pre-gathered sorted-RHS `SwitchGLU`; the current 128 default now selects sorted RHS independently. Route statistics are instrumentation. A later cold fixed64 test of `GIGA_MOE_PREFILL=unsorted` is also neutral-to-slower at 14.2/13.9 control/unsorted round-trip tok/s, with late outliers in both arms and exact hashes; it is not a sorting-overhead or outlier remedy.

The exact 128 combination of offset-down + fused prepare + scatter passes two warm ABBA rounds and two cold ABBA rounds, improving warm mean throughput from 330.4 to 340.1 tok/s and cold from 31.3 to 31.9 tok/s. Independent `stock`/`unfused`/`argsort` fallbacks remain. The subsequent 1–256 campaign extends this default to 96–176 tokens, and section 14 adds 256–384. The 512, 1K, and 2K combinations are not promoted. Full raw conditions and distributions are in `docs/BENCHMARKS.md`.

## 13. Small-prompt dispatch research (1–256 tokens)

Optimal small-prefill dispatch cannot be inferred from the 128 point alone. The relevant native regimes are:

- Below 96 tokens, fewer than four sorted slots per expert disable the stock RHS matrix path for a call without `lhs_indices`; tiny shapes also have different recurrent/prologue overhead. This predicate did not describe the old gate/up calls: supplying `lhs_indices` made them ineligible for that RHS branch at every token count.
- From 96 through 191 tokens, the exact expert-offset down kernel is technically eligible. Outside the 128 sorted-RHS promotion, gate/up retain the generic-LHS stock layout; at 128 they are pre-gathered and use the offset BM16 implementation too. The combined small-M default uses offset down only through 176 because 191 has a repeatable cold regression. The later independent 512 promotion uses stock sorted-RHS projections rather than this custom small-M path.
- At 192 tokens, the existing large custom Q8 path starts; offset-down no longer runs. Gate/up co-scheduling applies in this medium-occupancy regime.
- Fused GDN preparation and inverse scatter have independent shape costs, so their 128-token promotion does not justify a range-wide default.

The sweep uses seed-zero IDs at 1, 8, and every 16 tokens from 16 through 256, followed by fresh-process ABBA at low/negative controls and the 96/160/176/191/192/256 boundaries. Screening retains all warm outliers; promotion requires repeated mean and median no-regression, exact output IDs, a second seed, and separate cold controls. [MLX issue #4246](https://github.com/ml-explore/mlx/issues/4246) independently shows that sorted grouped execution is mandatory for small expert groups, but its M3 Ultra/Q4 shapes are not a GigaChat-Q8 performance forecast.

The initial unit-test campaign covers every token count from 1 through 256; section 14 extends the same policy tests through 512. The tested policy includes offset eligibility, the large-tile boundary, inverse-scatter selection, and fused GDN preparation. The initial default range is **96–176 tokens inclusive**, with a second 256–384 range added in section 14. The one-token seed-0 gain does not reproduce on seed 1; 192 is unchanged and 256 is resolved by the later transition campaign; 191 fails both cold rounds and blocks promotion through 191. Cold direction flips at 96/176 rather than producing a repeatable regression, while 160 improves cold. Detailed distributions are in `docs/BENCHMARKS.md`.

## 14. Inference-path switch graph through 512 tokens

The current dispatch is deliberately discontinuous: token count changes the native grouped-QMM regime, and GDN/scatter have independent measured costs. The final policy is:

```text
Stock small-M                 Combined small-M              Large custom Q8
1 ───────────── 95 │ 96 ───────────── 176 │ 177 ─ 191 │ 192 ───────────── 255 │ 256 ───── 384 │ 385 ───── 512
Separate + argsort │ Offset + fused + scatter│ Stock       │ Separate + argsort       │ Fused + scatter │ Separate + argsort
                   │                         │ 191 cold ↓  │                         │ validated       │ 512 seed 1 ↓
```

| Tokens | Down/MoE execution | GDN prepare / inverse route | Why this switch exists |
|---:|---|---|---|
| 1–95 | Stock small-M | Separate / `argsort` | Fewer than four sorted slots per expert; no validated combined gain |
| 96–176 | Expert-offset BM16 down; generic-LHS gate/up except at 128 | Fused / scatter | Repeated warm gains, seed-1 agreement, no repeatable cold regression |
| 177–191 | Stock down | Separate / `argsort` | Warm gains continue, but 191 cold throughput regresses in both rounds |
| 192–255 | Existing large custom Q8 | Separate / `argsort` | Large-tile regime starts at 192; prepare/scatter is neutral through 240 and not qualified at 255 |
| 256–384 | Existing large custom Q8 | Fused / scatter | Seed-1 warm gains are 3.0%/2.3% at 256/384; cold is neutral/positive |
| 385–512 | Existing large custom Q8 | Separate / `argsort` | No range-wide qualification; at 512 seed-1 warm throughput regresses despite a cold gain |

Section 16 adds a 128-only exception to this historical switch graph: sorted activations are materialized once, `lhs_indices` is omitted, and gate/up join down on the exact offset BM16 implementation. The other points in 96–176 retain generic-LHS gate/up. This later change does not extend sorted RHS to other sizes without their own campaigns.

The 256–384 addition uses slots 2048–3072 for scatter. Offset-down remains limited to its validated 768–1,408-slot range because larger prompts already use the custom large path. The second regime improves small GDN/route overhead without reintroducing fused SwiGLU, which caused the earlier 512 regression.

Policy tests cover every token count from 1 through 512, including both combined ranges, both fallback gaps, and the 192 large-tile transition. Benchmark tables at every measured step, warm process ranges, second-seed controls, and cold results are in `docs/BENCHMARKS.md`. Other hardware still requires local calibration rather than copying these thresholds.

## 15. Mainstream MLX support and Qwen4 comparison

Current upstream [MLX-LM](https://github.com/ml-explore/mlx-lm) and MLX-VLM contain no `gigachat4` model module. oMLX's open [PR #5917](https://github.com/jundot/omlx/pull/5917) adds DFlash target hooks, but its dependency is an MLX-LM revision without the base architecture, so that PR alone is not a runnable alternative.

A merged implementation does exist in [applerum](https://github.com/motsognirr/applerum): revision `1df9ea5fca6b180fb105f1680c5765d7579ec6e4` vendors `applerum/engine/backports/gigachat4.py`, assembled from MLX-LM GDN/MLA components. The source explicitly notes that no MLX-LM release carries this architecture. It runs the existing local Q8 checkpoint through MLX 0.32.5 and MLX-LM 0.31.3 without downloading weights.

The comparison harness bypasses tokenizer/server code and calls `generate_step` with the same raw SplitMix64 seed-zero IDs, greedy argmax, 1024-token prefill chunks, one output token for prefill, and two warmups plus five samples. At 128/512/1K/2K, output IDs match Gigapepyaka's deterministic outputs.

| Tokens | Previous Python | Applerum MLX-LM | Gigapepyaka |
|---:|---:|---:|---:|
| 128 | 27.0 | 419.1 | 564.1 |
| 512 | 23.3 | 671.0 | 779.0 |
| 1024 | 7.4 | 678.0 | 799.1 |
| 2048 | — | 675.4 | 754.9 |

The matched applerum campaigns use two fresh-process ABBA rounds, five warmups, and five samples per engine/size. Current Gigapepyaka Q8 defaults use two fresh-process ABBA rounds per size (four fresh processes per round, 20 samples per arm, five warmups and five samples) after the 0.9.43 automatic 48 GiB wired-memory policy. Applerum warm TTFT means are 0.31/0.76/1.51/3.03 s. The current warm-128 path reaches 564.1 tok/s and 0.23 s mean TTFT (range 561.2–565.7 tok/s); warm-1024 reaches 799.1 tok/s and 1.28 s TTFT; warm-2048 reaches 754.9 tok/s and 2.71 s mean TTFT (range 735.5–775.3 tok/s, retaining a control 341.3 tok/s / 6.000 s outlier). Warm 128/512/1024 use the MPP Q8 offset path. Gigapepyaka leads every measured warm size.

For raw Russian acceptance IDs with 64 greedy outputs, the matched applerum campaign measures **45.0 decode tok/s**, **1.54 s round trip**, and **41.6 round-trip output tok/s**, versus current shared-slot Gigapepyaka **51.2/1.33/48.1**. The seven-token answer `[9375,10383,2356,3712,783,21900,16]` matches, but applerum fixed64 SHA-256 is `64723ef657dbf0f11dd063fe8e3c69b9539c921652dc59c8073e02478f440b48`, not Gigapepyaka's legacy golden. Full-sequence equivalence is therefore not claimed.

The current local comparison uses two explicitly labeled Qwen4 quantization classes. MLX-VLM 0.8.3 runs `mlx-community/Qwen4-35B-A3B-oQ4e-mtp` at `1818a053e7a73515b84be7661dd628c4db7e375f` with MLX 0.32.5, ordinary greedy without MTP, two warmups, and five samples. Its warm prefill is **352.6/628.8/577.9/564.1 tok/s** at 128/512/1K/2K, with warm fixed64 **42.4 decode / 39.6 round-trip tok/s**. Cold prefill is **79.5/202.6/307.5/409.3 tok/s**, and cold fixed64 is **38.7/20.7 tok/s**.

Splash 1.7.6 runs `mlx-community/Qwen4-35B-A3B-8bit` at `b53e4e4ca4baad8b669c019e3d84f5235bbc3f91` with bounded expert streaming. Its valid warm prefill is **352.8/656.6/769.6/1011.9 tok/s** at 128/512/1K/2K, with warm fixed64 **133.8 decode / 116.3 round-trip tok/s**. Cold prefill is **135.3/342.0/515.3/1002.6 tok/s**, and cold fixed64 is **85.9/56.3 tok/s**. All accepted Splash runs report zero cached tokens and the requested output counts. The separate MLX-VLM Q8 attempt reaches about 60.7 GB active memory on the 64 GB host and produces swap-dominated partial timings, so it has no valid Q8 result; that limitation does not invalidate the oQ4e rows.

## 16. Applerum performance analysis and sorted-RHS promotion

Applerum is not simply faster because it uses newer MLX. Its vendored GigaChat4 implementation uses MLX-LM `SwitchGLU`: routes are sorted, activations are gathered once, and stock grouped projections run on the sorted RHS. Gigapepyaka instead passed `lhs_indices` to gate/up, selecting generic gathered QMM. Its custom large-prefill path remains relevant because forcing the previous stock graph on MLX 0.32.2 was much slower: 216.5/323.0/354.7/322.0 tok/s at 128/512/1K/2K in the diagnostic campaign. That fallback retained generic-LHS gate/up, so these numbers are not a stock-versus-stock bound on the applerum-equivalent sorted-RHS layout.

A forced-evaluation applerum profile at 128 assigned 263.74 ms to MoE, 81.87 ms to GDN, 86.46 ms to GatedNorm, and 33.72 ms to MLA in a 460.24 ms instrumented run. Routed execution is therefore the first target, followed by GDN/norm work. Applerum also dequantizes `kv_b_proj` while splitting its per-head layout and compiles router selection; those are independent later experiments, not assumed wins.

The extended applerum profile at 1024 records 1.01 s MoE, 0.47 s GDN, 0.19 s GatedNorm, and 0.16 s MLA in a 1.84 s instrumented run. At 2048 the corresponding phases are 2.23/0.90/0.45/0.36 s in 3.95 s. MLX's generator makes three model calls for a single-chunk one-token benchmark (pre-fill, final prompt token, and one precomputed decode), and four at 2048; these are not three duplicate prefill passes. Forced per-phase evaluation inflates production time and supplies attribution only. It motivated requalifying chunked GDN above the short-text numerical boundary. Raw records are `target/applerum-profile-{128,1024,2048}.json`.

A temporary Rust profile of the current third warm 2048 prefill assigns 1.49 s to attention and 1.49 s to feedforward, versus 0.14 s across all GatedNorm/residual boundaries. Attention comprises 0.97 s GDN and 0.53 s MLA. This is synchronized attribution with the required hash intact, not a new production result; the instrumentation was removed. It rules out GatedNorm as the easiest remaining 2048 target and prioritizes attention/feedforward.

The sorted-RHS port gathers activations once and applies the exact-tested expert-offset scheduler to gate/up as well as down. Direct stock-RHS output is bitwise at both real projection shapes; real hashes and Russian acceptance pass. After separating first-use tails with seven warmups, two fresh ABBA rounds improve 128 warm prefill from 341.3 to **450.7 tok/s**, **32.1%** over the prior path and **6.6%** above applerum's 422.6 baseline. Cold round directions are mixed, with means of 28.1/27.8 tok/s. Only 128 is promoted by this step; other ranges require their own campaigns.

Use `GIGA_MOE_Q8_GATHER=rhs` to force the path at other sizes and `stock` for the prior implementation. The default fixed64 hash is unchanged. A later cold fixed64 test confirms that forcing sorted RHS alone at 19 tokens preserves the hash but is neutral-to-slower at 15.4/15.3 control/RHS round-trip tok/s, so it is not promoted below 96 tokens. Full failed-initial and successful-repeat evidence is in `docs/BENCHMARKS.md`.

The follow-up 512 experiment tests the actual applerum-equivalent **stock** sorted-RHS graph instead of feeding the custom large-tile path. Four clean ABBA rounds improve the pooled mean from 520.1 to **559.2 tok/s**, every round favors the candidate, seed 1 improves from 549.8 to 592.3, and cold is neutral at 165.1 versus 164.8 tok/s. It is now the exact-512 default with the previous custom path available through `GIGA_MOE_Q8_GATHER=stock`. A contested pair under four unrelated CPU jobs is retained separately. The initial 1K ABBA campaign had severe tails in both arms and was not promoted. A later quiet two-round rerun was clean in both arms and improved warm 1K from 541.5 to **596.5 tok/s** (+10.2%), with matching hashes. However, cold 1K regressed from 228.2 to 219.7 tok/s in both rounds, so single-chunk 1K retains custom execution. Multi-chunk 1024-token execution is promoted at 2048: two clean rounds improve warm throughput from 524.2 to **560.0 tok/s** (+6.8%) and cold from 226.6 to **233.0 tok/s**, with matching hashes and no severe tails. This demonstrates that custom tiling is not inherently superior to the correctly dispatched stock layout.

A later C=8 plus stock-RHS campaign supersedes the single-chunk 1K restriction: two clean rounds give **656.9 versus 613.1 tok/s** warm (+7.2%), and cold is neutral at 224.5 versus 224.7 tok/s with opposite round directions. Single-chunk 1024 therefore now uses stock sorted RHS too. The 1K result remains below applerum's 676.9 tok/s.

The prefill-only BF16 `kv_b_proj` experiment dequantizes once at load, splits the weights into per-head key/value matrices, and avoids requantization. Focused dense-layout tests match the composed rows within the existing BF16 tolerance, and real seven-token acceptance passes, but fixed64 changes to `e983295dec9e5efa84336717df93596b829c06646a3efcb6069f971b984129d7`. It therefore remains `GIGA_MLA_KV_B=bf16` diagnostic-only. A 2048 ABBA round preserves that shape's required hash but has conflicting paired directions, a pooled-median regression from 690.5 to 663.5 tok/s, and no candidate sample above 675.0 tok/s. It does not close the applerum gap. Applerum's absorbed decode cache representation is a separate, untested redesign.

The C=8 plus stock-RHS combination removes the single-chunk 1K cold blocker and becomes the default at 656.9 warm tok/s. Forcing expert-offset down on stock sorted RHS improves warm 512 from 634.6 to 644.9 tok/s in both rounds, but cold regresses from 137.8 to 133.7 tok/s in both rounds. Per-layer first-chunk state now selects stock down for cold 512 and offset down for warm 512, preserving the warm win without accepting the cold regression. Forcing remains available for diagnostics; 1024/2048 regress in screening and do not use this warm dispatch.

The follow-up `GIGA_MOE_Q8_OFFSETS=all` arm applies the same exact stock-derived offset scheduler to gate/up as well as down on sorted-RHS inputs. Two clean ABBA rounds improve warm 512/1024/2048 to **701.7/698.4/652.7 tok/s** from 645.5/660.6/611.9. A separate two-round cold-512 campaign also improves every round, pooling to **165.2 versus 160.5 tok/s**, with exact hashes and 3.10 versus 3.19 s TTFT. This combined cold result is distinct from the rejected down-only path. Offset-all is automatic for cold/warm 512/1024 and warm 2048 (and, through the later MPP policy, warm 128 as described in section 78); cold 2048 retains the prior path, and forcing remains available for diagnostics. The subsequent BM24/shifted-convolution/Metal-output-norm promotion closes warm 2048 at 752.8 tok/s; the later mapped-composition campaign below closes cold 512 by a narrow margin.

At warm 2048, a single stock offset-all chunk with fused C=8 prologue wins both longer 15-sample ABBA rounds, pooling to **667.9 tok/s** versus 617.3 for two-chunk execution, with all tails retained. Automatic warm 2048 uses this path; cold 2048 retains custom experts and separate preparation. Three final automatic processes pool to 665.7 tok/s and do not establish parity with applerum's 704.0. A later isolated `GIGA_MOE_Q8_OFFSETS=stock` control regresses to 656.5 tok/s versus 688.7 for offset-all, so stock-only single-chunk execution is not the missing optimization. Applerum-style packed gate/up was also tested on the new graph: packed offset-all regresses to 640.2 tok/s versus 684.0 for separate offset projections, while stock-packed/down and stock-packed/offset-down screens reach only 668.0/671.2 tok/s. Exact hashes and focused bitwise checks pass, but no packed variant is promoted and the candidate code is reverted. A BM16/BN64/BK64 offset-kernel variant also matches stock bitwise but reaches only 589.0 tok/s in its 2048 screen, so larger output/K tiles do not improve the current scheduler. Isolating BN64 with BK32 did not resolve this: existing synthetic tests were bitwise, but real 2048 hashes changed and varied across runs, and candidate throughput averaged 680.4 tok/s. The variant was removed; the real-model failure takes precedence over the synthetic result, and the control's retained 355.3 tok/s outlier is not used to claim a win. A later BM32/BN32/BK32 row-reuse variant also matches stock bitwise at boundaries and both real projection shapes, but regresses from 706.7 to 693.7 mean tok/s with unchanged memory; it was removed after the screen. Larger row, output, or K tiles are therefore all rejected for this offset scheduler. Replacing scalar packed-weight byte loads with aligned 16-byte vector loads is also bitwise-exact but regresses from 694.6 to 671.1 mean tok/s, so that memory-access variant was removed too. Co-scheduling gate/up as paired offset-kernel projection grids likewise passes focused and real hashes but regresses from 708.6 to 659.6 tok/s and raises peak memory by 0.15 GiB; it was removed rather than combined with the slower SwiGLU epilogue. Skipping the second MMA fragment for tiles with at most eight live rows is likewise bitwise-exact but reaches only 662.6 tok/s. Both candidates were reverted. Offset-scheduled gate/up/SwiGLU fusion also passed its epilogue parity check and reached 719.7 tok/s in a short screen, but full ABBA regressed to 676.1 tok/s versus 684.8 for separate projections. It was reverted. A current single-chunk 2048 inverse-scatter screen briefly reached 708.6 tok/s, but its full ABBA campaign regressed to 641.3 tok/s versus 689.5 for argsort with all outliers retained. The apparent applerum lead was not repeatable and no default changed. Four additional unchanged-current processes under applerum's exact two-warmup protocol pooled to 694.3 tok/s: the first two exceeded 704.0, while the later two declined to 686.2/675.9. This is not sustained parity. AC `powermode=2` and absent thermal/performance warnings were recorded, but no hardware cause is inferred. A second four-process campaign with 60 seconds idle before every process pooled to 677.6 tok/s and retained 537.1–716.2 tok/s tails, so waiting alone is not a remedy. A 40 GiB process-local MLX wired limit also failed qualification: its 722.4 tok/s screen became a neutral 678.8 versus 676.7 tok/s ABBA result with opposite paired directions. No residency remedy or default setting is claimed. Precasting FP32 router weights/bias once per layer also preserved outputs but reached only 660.7 tok/s after seven warmups; it was reverted rather than treated as a warm-path optimization. Intermediate 1536/1792 chunk limits also preserve hashes but regress to 600.2/537.5 tok/s versus a 698.8 automatic control, with the 1792 arm retaining a 321.1 outlier; they do not reduce tails and remain unselected.

Retesting compiled chunk routing on the C=8/stock-RHS default gives 627.1/660.0/598.2 tok/s at 512/1024/2048. The old 1K tails do not recur, but the 1K gain is only 0.5% and 2K regresses; it remains unpromoted and does not close the applerum gap.

Cold 2048 also rejects the warm sorted-RHS/offset-all combination in two ABBA rounds, regressing from 407.0 to 395.0 tok/s with exact hashes and slightly lower memory. Cold custom execution therefore remains selected at 2048; warm/cold sharing is not justified by the cold-512 win. In contrast, cold 1024 improves in both offset-all ABBA rounds from 299.9 to 305.9 tok/s, and two unforced defaults average 307.4 tok/s with exact hashes, so that shape now uses offset-all in both regimes.

Further parity work should close the remaining warm gaps and evaluate absorbed MLA decode independently.

## 17. Dispatch-equivalence postmortem: why sorted RHS was missed

### Confirmed failure chain

The delayed discovery is explained by incomplete experiment coverage, not by a demonstrated hardware or backend ceiling:

1. **The old graph sorted expert IDs but not the activations consumed by gate/up.** Before `c23ba38`, `forward_gather_chunk_ordered` sorted `ids` and `token_indices`, then passed the latter as `lhs_indices` to gate/up. Down received already-sorted hidden rows and omitted `lhs_indices`. Thus gate/up and down were not equivalent native calls even though both used the Rust `gather_qmm` wrapper with `sorted_indices=true`.
2. **The pinned API makes index presence part of sorted-RHS dispatch.** In native MLX 0.32.2 at `1f8e74e3f12f31365464a6867c6579f0e9b29d85`, `mlx/ops.cpp` constructs `GatherQMM` with `right_sorted = sorted_indices && !lhs_indices_`. The Metal evaluator's specialized RHS branch also requires `M == 1`, `B >= 16`, and `B / E >= 4`. Supplying explicit LHS gather indices therefore makes the RHS branch ineligible; setting the sorted flag alone does not establish sorted-RHS execution.
3. **The available “stock” control retained the same blind spot.** `GIGA_MOE_Q8=mlx` bypassed custom tiled execution but did not remove gate/up `lhs_indices` or materialize sorted activations. Its 128/512/1K/2K diagnostic results consequently compare custom execution with the old generic-LHS stock graph, not with applerum's stock graph. Calling this arm simply “stock MLX” hid the untested operand-layout cell.
4. **Earlier work observed the distinction but did not make it an independent candidate.** The BM=8 rejection explicitly records generic gathered gate/up versus `gather_qmm_rhs`, but compares a custom gate/up kernel with the old generic-LHS output and stops when tile geometry changes numerics. The later 0.32.2/0.32.4 expert-offset probe likewise keeps gate/up gather indices and down RHS fixed while changing backend and scheduler. Neither committed experiment includes the stock-to-stock arm “gather sorted activations, omit `lhs_indices`, keep the backend unchanged.” The numerical rejection remains valid for the rejected custom kernel; it was not evidence against that missing stock arm.
5. **The cross-implementation comparison could generate, but not isolate, the hypothesis.** Applerum's `_gather_sort` returns gathered, sorted activations and `QuantizedSwitchLinear` supplies only `rhs_indices`. Its end-to-end comparison also changes MLX 0.32.2 to 0.32.5 and uses a different model implementation. Reading `SwitchGLU` exposed the missing graph/layout arm; the original throughput gap alone could not assign the cause to backend, layout, scheduler, or another model difference.

The first-use campaign is a separate validation issue, not an explanation for the earlier discovery gap. After the candidate had been identified, its first screen reached 445.7 tok/s, but the initial two-warmup ABBA campaign had first-measurement tails in both arms and failed outlier-inclusive promotion. Seven-warmup fresh-process ABBA rounds then established 341.3 to **450.7 warm tok/s** without deleting outliers. This supports retaining a candidate through properly warmed replication, not retrospectively blaming warm tails for the earlier missing dispatch coverage.

The **32.1%** result belongs to the whole `c23ba38` change: pre-gathering, omission of gate/up `lhs_indices`, and the resulting expert-offset BM16 execution. Existing records do not separately measure stock sorted-RHS gate/up versus offset-BM16 sorted-RHS gate/up, so they do not decompose the gain among those mechanisms. They do establish that MLX 0.32.5 was not necessary for this win on the pinned 0.32.2 backend.

### Required experiment protocol

1. **Inventory dispatch before selecting kernels.** For each projection and representative token/chunk size, record `M/N/K`, batch and expert counts, dtypes, quantization/transpose mode, operand contiguity, index presence, and sorted flags. Follow those values through the pinned native constructor and evaluator predicates. Confirm the executed kernel with a Metal trace or native kernel log where available; otherwise label the conclusion source-derived rather than claiming a trace.
2. **Fill a layout matrix before custom work.** At minimum compare (a) unsorted activations plus explicit `lhs_indices`, (b) pre-gathered sorted activations with no `lhs_indices`, and (c) any custom candidate fed the same layout as the stock reference. Run gate/up `(N=768,K=2560)` and down `(N=2560,K=768)` separately at the real route histogram, then test the full graph including gather/restore costs. Cover both sides of native thresholds rather than extrapolating from 128 tokens.
3. **Order controlled comparisons by one changed factor.** First compare stock layouts on one backend; then scheduler on one layout; then fusion on that scheduler; then backend revision with graph and layouts fixed. An external implementation supplies candidate call paths and hypotheses. Its different backend, model code, and end-to-end throughput are not a controlled ablation.
4. **Make negative results addressable.** Name the exact operand layout, native branch, shape, and numerical or performance failure that was tested. “Custom BM8 differs from generic-LHS gate/up” is a valid rejection; “sorted MoE gate/up is rejected” is broader than the evidence. Maintain a short list of untested equivalent-stock cells so a custom-kernel failure cannot silently close them.
5. **Propagate promoted dispatch back into old summaries.** Update current-facts, switch graphs, and earlier experiment scopes when a later commit changes a path. Historical tables must be labeled by revision, and a fallback flag's name must not be treated as a complete description of its graph.

This retrospective establishes process corrections, not individual motives. It does not show that examining applerum was theoretically necessary: a native predicate audit plus the matrix above could have exposed the same missing arm. Nor does it predict that every stock-derived layout will win; each cell still requires numerical qualification and repeatable end-to-end evidence.

## 18. `mlx-metal-kernels` reference audit

Reviewed [manishklach/mlx-metal-kernels](https://github.com/manishklach/mlx-metal-kernels) at `9fc1d38a0076a017ac8521653d3ab469abcc22bf` as a correctness-first kernel reference. Its README explicitly publishes no verified benchmark numbers, so it supplies mechanisms rather than performance evidence.

Relevant techniques:

- `q8_gate_up_matvec_tiled.metal` shares each activation load across gate/up and uses independent accumulators. Gigapepyaka already co-schedules paired gate/up at medium occupancy and has rejected slower decode packing; any new use must preserve affine-Q8 packing and BF16 rounding rather than copying this kernel's unpacked/scalar layout.
- `fast_attention_threadgroup.metal` uses Q cached in threadgroup memory and streaming softmax without a full score matrix. This is a possible later long-context MLA/DSA memory experiment, not an exact-output default: its per-query serial reduction, FP32 conversion, and softmax order differ from the current implementation, and it has no MLA mismatched-head/DSA specialization. MLX-LM's newer indexed-attention kernel shares key rows across 16 heads, but GigaChat's dense prefill has per-head K/V rather than the absorbed/shared-cache layout; it is not a drop-in 2048 candidate.
- `rmsnorm_residual.metal` fuses residual addition with norm-input generation. Giga's GatedNorm also includes two low-rank projections and a sigmoid gate and is already compiled, so only a measured residual boundary remains relevant. The resulting compiled residual/GatedNorm experiment is promoted only at 512 rows: warm improves from 641.2 to 646.0 tok/s and cold from 99.7 to 104.5 tok/s, while 1024/2048 remain separate.
- The paged/sparse/offload schedulers are scaffolding with simulated—not real SSD/DMA—latency. They are not solutions to the current single-prompt prefill gap.
- The local backend registry/autotune cache reinforces machine-specific calibration. Gigapepyaka should retain explicit shape/phase dispatch and verify it on each 64+ GB Mac rather than treating these configurations as universal.

The later 2048 chunk screen shows why phase and layout must be separated: one custom-expert 2048 chunk is warm-unstable (592.3 versus 600.4 tok/s with a retained 374.3 outlier), but cold throughput improves from 245.4 to **367.5 tok/s** in both rounds. Automatic serial dispatch therefore uses 2048 only for the first/cold 2048-token prefill and retains 1024 warm; explicit CLI overrides and fixed batch behavior are preserved.

No source from this repository is currently copied into the engine. Any future port needs an MLX reference comparison, exact required output hashes, and local ABBA measurements.

## 19. Qwen4 Q8 and Splash comparison protocol

The Qwen comparison explicitly separates quantization classes and engines. MLX-VLM retains the recorded [`mlx-community/Qwen4-35B-A3B-oQ4e-mtp`](https://huggingface.co/mlx-community/Qwen4-35B-A3B-oQ4e-mtp/tree/1818a053e7a73515b84be7661dd628c4db7e375f) results; no Q4 rerun is needed. Splash uses [`mlx-community/Qwen4-35B-A3B-8bit`](https://huggingface.co/mlx-community/Qwen4-35B-A3B-8bit) at `b53e4e4ca4baad8b669c019e3d84f5235bbc3f91`, including its own tokenizer and vision configuration. The Q8 checkpoint is stored once in ignored `target/models/Qwen4-35B-A3B-8bit`; MLX-VLM's memory-limited Q8 attempt is documented separately and does not replace its valid oQ4e rows.

[Splash 1.7.6](https://github.com/incoai/splash/releases/tag/1.7.6) supports Qwen4-35B-A3B, local MLX directories, and affine 2–8-bit targets. The machine's existing Splash 1.0 is too old and remains untouched; a checksum-verified release with SHA-256 `c46573ebf623a2a7e54c9a1a8b676783bdca6a9ff013a47cf26743f75ef93765` is staged locally under `target/`; its packaged native engine and documented no-network local launcher were found. `model-check` on the downloaded Q8 config returns `{"family":"Qwen4-35B-A3B"}` before weights finish downloading.

Splash's [`/v1/completions` API](https://github.com/incoai/splash/blob/main/docs/api.md) accepts one explicit token-ID array and supports `ignore_eos`, so its runs can use the same deterministic IDs and fixed64 output length. The ignored `target/splash_http_bench.py` harness records streaming TTFT, per-token decode time, round trip, finish reason, and usage. This is an HTTP measurement and will be labeled separately from in-process MLX-VLM; cache hits, DFlash state, and actual token counts must be recorded. Those checks have now run: Splash reports zero cached tokens and the requested output count in every accepted warm/cold sample. Warm prefill reaches 352.8/656.6/769.6/1011.9 tok/s at 128/512/1024/2048, with 0.36/0.78/1.33/2.02 s TTFT. Fresh-server cold prefill reaches 135.3/342.0/515.3/1002.6 tok/s. Fixed64 warm decode/round trip is 133.8/116.3 tok/s and cold is 85.9/56.3 tok/s. Raw reports are `target/splash-q8-{prefill-unique,fixed64}.json` and `target/comparison-cold/splash-*.json`.

## 20. Splash 1.7.6 kernel-source findings

Reviewed [incoai/splash](https://github.com/incoai/splash) source at `26e237fdc067d1f0622bba42a063835ef9656b2f` after the local Q8 benchmark. The strongest transferable MoE mechanism is its GPU-written `MoeTileDescriptor`/`MoeTileCount` layout: grouping produces occupied tiles and the gate/up and down grids, then `MTLDispatchThreadgroupsIndirectArguments` launches only those live tiles. `moe_live_rows` chooses 8/16/32/64-row matmuls, and gate/up share one pass. This differs materially from Gigapepyaka's fixed-grid live-inner diagnostic. A local pinned-MLX native prototype has now implemented actual indirect dispatch with GPU-written descriptors/grids. It passes focused bitwise and real-hash checks but reaches only 658.5/679.3 tok/s in fully warmed ABBA candidate processes, below applerum's 704.0 tok/s. The prototype was reverted and stock MLX rebuilt; ignored patches and all outliers are documented in `docs/BENCHMARKS.md`. Indirect dispatch alone is not the missing parity mechanism.

A fixed-grid stepping-stone was tested and rejected at warm 2048: GPU-generated BM16 descriptors replaced the repeated expert-search loop but retained the same maximum grid and arithmetic. It preserved the required hash and focused bitwise outputs, yet pooled throughput regressed from 668.9 to 605.0 tok/s. Descriptor generation plus fixed-grid dispatch is therefore not a proxy for indirect dispatch. The subsequent genuine indirect prototype also failed to reach parity, as described above. Both implementations were reverted; raw evidence is in `docs/BENCHMARKS.md`.

Splash's GDN prefill scan stages 16 tokens in threadgroup memory and prefetches the next block into registers. It uses BF16 Q/K inputs and eight lanes per output row, unlike Giga's FP32 prepared Q/K and exact four-lane reduction. Copying it would change required numerics; only threadgroup staging with the existing arithmetic could be considered, and current long prompts already use C=8. The current WY implementation is structurally tied to 8×8 tiles, so C=16 requires a real multi-tile kernel rather than changing one constant. A 2048 threadgroup-occupancy screen with identical C=8 arithmetic reached 603.5/584.9/663.2 tok/s for one/two/eight simdgroups versus 701.2 for the initial four-group control; all variants were reverted. Disabling full unrolling of the outer C=8 loop also passed tests and screened at 710.3 tok/s, but full ABBA regressed to 670.8 versus 681.5 tok/s. The rolled specialization was reverted too.

Its INT8 activation passes and reduced-precision state/cache options are not exact-output candidates. Expert streaming is why the Q8 target fits this host, not a speed optimization for the resident GigaChat model. The local occupied-tile result does not establish a GigaChat benefit, and Splash's Qwen throughput does not transfer directly to GigaChat.

## 21. Next distinct candidate: factorized full MLA SDPA

The route-scheduling probes do not close 2048. A counting-sort kernel replacing both argsorts and inverse construction preserved all mappings/hashes but reached only 661.9 tok/s in its pooled ABBA candidate result and was reverted. Thin LTO with one codegen unit also failed: round 0 favored it at 699.7 versus 689.1 tok/s, but round 1 reversed to 670.5 versus 699.7. Across both rounds it averaged 685.1 versus 694.4 tok/s, so the normal Cargo profile remains unchanged.

Applerum's factorized MLA attention was the strongest remaining candidate. Current code concatenates Q/K to width 192 and uses separate FP32 QK, mask, softmax, and PV operations in `src/mla.rs`. Source inspection confirmed that existing 192/128 fast attention falls outside the multi-row fused predicate, while 128/128 is eligible. Applerum computes a separate 64-wide RoPE score and invokes SDPA on 128-wide non-RoPE Q/K/V in `target/applerum-main/applerum/engine/backports/gigachat4.py:575-592`.

The opt-in no-prefix dense-2048 implementation retained Q8 `kv_b_proj`, scaled FP32 RoPE scores, additive causal masking, and FP32 output. Synthetic outputs passed within `2e-5`, and all real 2048 hashes matched. Nevertheless, full ABBA pooled to 648.7 tok/s versus 667.3 for legacy, with a median regression and retained outliers in both arms. The source was reverted. This was a source-derived dispatch conclusion; no valid native trace confirmed the executed kernel, and no further factorized campaign is justified from these measurements.

The 2026-12-06 upstream refresh found no additional M4-Pro-ready 2048 remedy. Post-0.32.5 MLX changes are state-output work, NAX-only INT8 activation QMM, or other-shape SDPA fixes; Splash source HEAD remains `26e237fdc067d1f0622bba42a063835ef9656b2f`. Applerum remains `1df9ea5fca6b180fb105f1680c5765d7579ec6e4`. No newer stock inference path was substituted for the documented baselines.

## 22. Lithos Metal native-engine audit

Reviewed [lithos-metal](https://github.com/lithos-ai/lithos-metal) at `46b2bc4cda57826c072d94afe90a58633aaeb6d9`, including its [GDN optimization study](https://github.com/lithos-ai/lithos-metal/blob/46b2bc4cda57826c072d94afe90a58633aaeb6d9/docs/research/m5max-gdn-mixer-optimization.md) and backend qualification. Its layer-wise compiler partitions GDN state, combines normalization/projections/convolution/recurrence/output projection into persistent-worker tasks, and connects regions through pre-encoded indirect command buffers. These are credible native mechanisms if MLX dispatch or intermediate traffic remains a measured bottleneck.

The strongest caveat is its matched control: optimized fusion averages 599.72 µs per complete GDN layer on the tested M5 Max, while matched packed multi-dispatch is slightly faster at 596.02 µs. Much of the improvement over MLX-LM therefore comes from lossless operand packing and projection geometry, not fusion itself. The selected recipe is static T=8, M5/Apple10, FP8/BF16 with commuted normalization and a specific Qwen shape. Its numerical policy uses cosine/relative-L2 gates and reports a failed synthetic 64-layer stress case; that is not compatible with Gigapepyaka's required golden-output and state checks. Current backend documentation also leaves M4 Pro without an automatic measured megakernel recipe.

Actionable order for a future native experiment is therefore: first port and measure operand layout/projection tiling under exact arithmetic, then persistent task scheduling, and only then layer fusion. Do not assume the published 6.6–7.2% complete-layer improvements transfer to M4 Pro or Q8. Any production path that bypasses mlx-rs must identify the unsupported operation and reason in a separate `docs/NATIVE.md`, preserve the MLX fallback, and require exact outputs plus repeated end-to-end gains; a claimed 10% kernel improvement alone is not sufficient without that qualification.

An immediate native fusion probe combined mapped convolution, history, Q/K normalization, decay, and beta into one dispatch with exact bitwise output/state and both real hashes. It reduced warm 2048 peak memory to 38.86 GiB but regressed mean/median throughput from 704.5/705.6 to 699.4/698.9 tok/s and was neutral on cold fixed64. The source was removed. This supports Lithos's matched-control warning: fusion itself is not a substitute for faster projection geometry or better execution efficiency.

## Memory-residency guidance

- Expose active/cache/peak memory and wired/cache limits in profiling before changing allocation policy.
- MLX wired limits apply only to memory allocated by MLX, not caller-owned wrapped arrays. Do not modify global `sysctl` settings for an experiment.
- Apple's [`recommendedMaxWorkingSetSize`](https://developer.apple.com/documentation/metal/mtldevice/recommendedmaxworkingsetsize) is an approximation, not free VRAM or a throughput guarantee.
- [MLX PR #4633](https://github.com/ml-explore/mlx/pull/4633) concerns pages becoming unwired after idle time. Test idle-server TTFT separately; do not claim steady-state decode gains.
- Rapid-MLX's expert-bank view work was measured off on M4 Pro in [PR #5728](https://github.com/raullenchai/Rapid-MLX/pull/5728). Do not prioritize it without a local trace showing the same command-buffer splits.

## Hardware boundaries

### M4 Pro and M1–M4

Use conventional simdgroup matrices, C=8 chunked GDN, compilation, preallocated caches, and custom Q8 decode kernels. No NAX-only implementation or performance result is acceptable without an M4 Pro fallback and local ABBA evidence.

### M5/NAX

C=16 GDN, Metal tensor operations, NAX gather tiles, and NAX-specific fusions are separate implementations. Use `MLX_ENABLE_TF32=0` for exact reference testing where relevant. NAX results are not M4 Pro forecasts.

### NVIDIA-only mechanisms

The WY/chunked GDN algorithm transfers algorithmically, but CUDA warp specialization, H100/H200 tile choices, Triton schedules, tensor-memory layouts, and NVIDIA acceptance results do not transfer directly. Token-major expert-weight rereads and persistent warp specialization are not goals for the current M4 Pro prefill regime.

## Suggested execution order

1. Add allocation/command/memory tracing; inverse-permutation scatter is promoted at 96–176 and 256–384 tokens and remains a forced diagnostic elsewhere.
2. Implement preallocated MLA/DSA caches.
3. Optimize GDN decode convolution and QKVZ layout; the full compiled M=1 MoE block is already an unpromoted opt-in.
4. Tune the promoted shape-gated non-NAX C=8 GDN prefill and its stock-RHS interaction.
5. Decode-specific router fusion is promoted after repeated warm and cold no-regression; projection packing and custom M=1 down/combine occupancy remain unpromoted after warm/cold regressions.
6. Evaluate a newer MLX backend separately, followed by fused SDPA. Bounded async prefill is implemented as an opt-in but remains unpromoted after neutral warm and regressive cold measurements.

Every experiment requires release tests, real acceptance IDs, the fixed 64-token output hash, per-operation/state checks, cold/warm separation, and repeated interleaved measurements. Follow the documentation display convention: at most two digits after the decimal for times and one for tok/s. Raw JSON and pinned external references retain their original precision.


## Architecture-normalized Qwen comparison

Raw Qwen throughput remains an external comparison, not an architecture-adjusted requirement. This normalization uses the actual local Qwen4-35B-A3B checkpoints and the existing GigaChat Q8 checkpoint. The obsolete public comparison is retired: Qwen4 has a different hybrid architecture, and both local engines have now been measured.

Sources:

- [Official Qwen4-35B-A3B config](https://huggingface.co/Qwen/Qwen4-35B-A3B/tree/849378c8db0d4537b7c6731738147378729d8920), revision `849378c8db0d4537b7c6731738147378729d8920`.
- [MLX-VLM oQ4e checkpoint](https://huggingface.co/mlx-community/Qwen4-35B-A3B-oQ4e-mtp/tree/1818a053e7a73515b84be7661dd628c4db7e375f), revision `1818a053e7a73515b84be7661dd628c4db7e375f`: 42.4 ordinary fixed64 decode tok/s and 577.9 warm 1K prefill tok/s.
- [Splash Q8 checkpoint](https://huggingface.co/mlx-community/Qwen4-35B-A3B-8bit/tree/b53e4e4ca4baad8b669c019e3d84f5235bbc3f91), revision `b53e4e4ca4baad8b669c019e3d84f5235bbc3f91`: 133.8 DFlash2 fixed64 decode tok/s and 769.6 warm 1K prefill tok/s through [Splash 1.7.6](https://github.com/incoai/splash/releases/tag/1.7.6).
- [GigaChat model card](https://huggingface.co/ai-sage/GigaChat4-37B-A4B), [official config](https://huggingface.co/ai-sage/GigaChat4-37B-A4B/blob/main/config.json), and [local Q8 card](https://huggingface.co/lesa80/GigaChat4-37B-A4B-MLX-Q8).
- [Apple M4 Pro announcement](https://www.apple.com/newsroom/2024/10/apple-introduces-m4-pro-and-m4-max/) for 273 GB/s theoretical memory bandwidth.

### Model-size accounting

| Quantity | Qwen4-35B-A3B | GigaChat4 Q8 |
|---|---:|---:|
| Published total parameters | 35B | 37.0B |
| Published active parameters, rounded | 3.3B | 4.0B |
| Q8 tensor payload | 59.88 GB | 41.30 GB |
| Active matrix parameters/token | 3.321709B | 3.37B |
| Active linear storage/token, Q8 | 3.529315 GB | 3.64 GB |
| Active linear storage/token, measured MLX-VLM oQ4e | 2.914588 GB | — |
| Active linear arithmetic/token | 6.643417 GFLOP | 6.73 GFLOP |
| MoE layers | 40: 30 GDN plus 10 full attention | 31 plus one dense FFN |
| Routed experts / selected | 256 / 8 plus shared | 192 / 8 plus shared |

The Qwen audit enumerates the local index and every SafeTensors header. Matrix multiplication is counted as two FLOPs per logical parameter per token. The total includes active attention, eight selected routed experts per layer, shared experts, routers, hyperconnection projections, PLE key/value projections, and LM head:

| Component | Active matrix parameters | Arithmetic/token |
|---|---:|---:|
| 30 GDN layers | 1.010565B | 2.021130 GFLOP |
| 10 full-attention layers | 0.285737B | 0.571474 GFLOP |
| Selected routed experts | 1.006633B | 2.013266 GFLOP |
| Shared experts and routers | 0.146883B | 0.293765 GFLOP |
| Hyperconnections | 0.342360B | 0.684720 GFLOP |
| PLE projections | 0.020972B | 0.041943 GFLOP |
| LM head | 0.508559B | 1.017119 GFLOP |
| **Total** | **3.321709B** | **6.643417 GFLOP** |

For MLX affine Q8/group 64, packed weights plus BF16 scales/biases occupy 1.0625 bytes per logical matrix parameter. The oQ4e build mixes four-, six-, and eight-bit matrices, so its storage is summed from actual tensor bytes rather than inferred from Q8. Embedding lookup, the 20.48B-parameter PLE n-gram table, vision tensors, elementwise work, activation traffic, inactive routed experts, and MTP/speculative execution are excluded. GigaChat's 3.64 GB and 6.73 GFLOP values come from its existing local audit.

### Decode normalization

Decode cannot amortize expert weight reads across prompt rows. The ordinary baseline must use the measured oQ4e checkpoint's bytes, not Q8 bytes. On identical hardware, theoretical bandwidth cancels:

```text
GigaChat tok/s = MLX-VLM oQ4e tok/s × oQ4e active bytes / GigaChat Q8 active bytes
               = 42.4 × 2.914588 / 3.64
               = 34.0 tok/s
```

This active-weight-only scenario corresponds to 29.45 ms TPOT. It excludes recurrent state, attention history, allocator behavior, and different kernel efficiency, so it is not a measured 1K forecast.

Active-weight equivalents are not measured DRAM counters:

- MLX-VLM oQ4e: 42.4 × 2.914588 = 123.6 GB/s, 45.3% of theoretical bandwidth.
- Current GigaChat Q8 with the qualified direct shared slot and 0.9.50 defaults: 51.19 × 3.64 = 186.3 GB/s, 68.2%.

Current GigaChat therefore exceeds raw ordinary MLX-VLM decode by 20.8% and this weight-only scenario by 50.6%. Both use the documented local fixed64 workload; no unmeasured 4K/8K Qwen target is inferred.

Splash's 133.8 tok/s uses DFlash2 and streaming HTTP. Multiplying it by Q8 active bytes would imply 472.2 GB/s, above M4 Pro's theoretical bandwidth, because multiple accepted outputs can share target work. It is not an ordinary-decode bandwidth baseline and is excluded from this normalization.

### Prefill normalization

Splash's prefill does not depend on its speculative decode acceptance. At equal effective active-linear compute throughput:

```text
GigaChat prefill tok/s = 769.6 × 6.643417 / 6.73
                       = 759.7 tok/s
```

This corresponds to 1.35 s TTFT at 1024 tokens. Effective active-linear compute rates are 5.11 TFLOP/s for Splash Qwen4 and 5.38 TFLOP/s for current GigaChat. Current GigaChat reaches 105.2% of this compute-normalized reference, compared with 103.8% of raw Splash throughput.

Expert reuse differs at 1K:

```text
Qwen4 average rows/expert = 1024 × 8 / 256 = 32.0
GigaChat average rows/expert = 1024 × 8 / 192 = 42.67
```

GigaChat offers one-third more average rows per routed-expert weight tile, although actual routing is nonuniform. Qwen4's selected routed experts account for 2.013266 GFLOP/token, versus 2.93 for GigaChat; both also evaluate a shared expert. Qwen4's 30 GDN and ten full-attention layers are not interchangeable with GigaChat's 24 GDN and eight MLA/DSA layers.

One explicit padding sensitivity illustrates the remaining scheduling uncertainty. If GigaChat's average 42.67-row range is padded to 48 rows, routed work rises 12.5%. Routed experts are 43.5% of GigaChat's active-linear work, so dividing the equal-compute result by that additional work gives **720.5 tok/s** and **1.42 s TTFT**. No causal-attention allowance is carried over from the old dense-attention comparison: both current architectures are hybrids, and their score/value work is shape-dependent.

The resulting planning band is **about 720–760 prefill tok/s at 1K**, or **1.35–1.42 s TTFT**. The simplest single-number normalization is **759.7 tok/s**. Current 799.1 tok/s clears this planning band, the 720.5 padding scenario, the 759.7 equal-compute point (+5.2%), and Splash's 769.6 raw throughput (+3.8%).

### Required validation

- Retain the exact Qwen4 checkpoint and engine revisions above.
- Keep oQ4e ordinary decode and Q8 Splash DFlash2 results in separate comparison rows.
- Use identical prompt IDs, output lengths, warmup policy, cache state, and synchronization for any refreshed local campaign.
- Measure actual expert-row histograms, cache/state traffic, and per-phase GPU time before refining the scenarios.
- Keep raw throughput separate from architecture-normalized planning estimates.


## Final-stage parallel-prompt benchmark

Run this only after the DFlash implementation and best validated single-prompt performance are complete. It is a throughput and scheduling experiment, not a way to claim lower single-request latency.

### Workload

- Use 2 and 4 independent prompts at identical token lengths.
- Give every prompt a distinct prefix; disable cross-request prefix reuse for the primary cold scenario.
- Include shared-prefix variants separately to measure cache benefit rather than mixing it into the cold workload.
- Use identical output lengths and fixed sampling settings for every request.
- Measure end-to-end batch latency, per-request TTFT/TPOT, aggregate output tok/s, per-request output tok/s, model-load state, memory pressure, and output hashes.
- Compare against the same prompts run serially and against one request alone.

### Optimization opportunities

- Packed prefill across independent requests with no causal or state leakage.
- Continuous decode batching with independent recurrent/attention state ownership.
- Grouping token/expert assignments across requests to improve expert-weight reuse.
- Bounded scheduler queues, memory admission, and fairness between prefill and decode.
- Optional one-outstanding-chunk scheduling without retaining unbounded lazy graphs.
- Cancellation and error isolation between requests.

### Correctness

- Every result must equal the corresponding isolated request by token ID, within the documented numerical policy.
- Test equal and unequal prompt lengths, distinct prefixes, early EOS in one request, cancellation, and OOM/admission failures.
- Ensure no prefix, recurrent state, DSA selection, draft state, sampling RNG, or output text crosses request boundaries.
- Use separate labels for batch size 1, 2, and 4, and for cold/shared-prefix cache scenarios. Do not compare aggregate throughput directly with single-request tok/s without saying so.

### Scheduler references and implementation boundary

Upstream `mlx-lm` `BatchGenerator` at revision `6fe0ce48c90cec11f2c305830ceba461051c33b2` separates prompt and generation batches, filters cache/request metadata together, prioritizes decode before admitting more prefill, and uses a dedicated generation stream. Its cache merge/filter API is a useful correctness model, but GigaChat must retain independent DeltaNet and MLA state rather than flattening sequences across convolution, recurrence, RoPE, or causal attention. Source: <https://github.com/ml-explore/mlx-lm/blob/6fe0ce48c90cec11f2c305830ceba461051c33b2/mlx_lm/generate.py>.

The independent `vllm-mlx` guide at revision `93d58b1fd5b547991614ac534b02b8e87e1ccb22` keeps simple serial mode as the default for single-user speed and makes continuous batching opt-in. Its external M4 Max results suggest batching can improve aggregate throughput, but they use other models/hardware and are not local evidence or forecasts. Source: <https://github.com/waybarrios/vllm-mlx/blob/93d58b1fd5b547991614ac534b02b8e87e1ccb22/docs/guides/continuous-batching.md>.

The implemented HTTP harness measures isolated and concurrent cohorts in alternating order, checks equal prompt lengths and per-prompt isolated hashes, and labels the worker as serialized-or-batched rather than inferring fusion. The current execution milestone keeps every decoder-layer operation per request because pooled QMM and other shape variants failed exact distinct-prompt qualification. Any future pooling of generic rows or MoE assignments requires shape-invariant numerical evidence beyond identical short prompts while keeping stateful attention serial per request. Further GDN/MLA batch-axis kernels require separate numerical and performance qualification.

## Warm-tail recurrence and bisection

### Historical evidence

Severe warm tails are recurrent historically but not tied to one candidate kernel:

| Campaign | Evidence | Interpretation |
|---|---|---|
| Fresh baseline `755131d` | 1K/2K warm CV was 30.3%/36.2%, with ranges 1.81–4.65/3.84–9.44 s | Severe tails followed warmups; cause unknown |
| Direct convolution `f00869c` | Severe 1K/2K tails occurred in unchanged control arms | Not direct-kernel-specific; cold regressions still blocked all-shape dispatch |
| Shape-limited dispatch `f00869c` | Moderate candidate and identical-path control tails remained | Numerical dispatch promotion was separate from tail elimination |
| Async prefill `4a08e4f` | Twenty warm samples per length had no sample above 1.15x its round median | Non-recurrence in one round, not a fix |
| Scatter `9302575` | Candidate retained 2.80/4.93 s 1K tails and lost 3.9% in mean throughput | Fails no-regression promotion without proving causation |
| Router fusion `3c17f50` | Two ABBA rounds and both cold pairs favored the exact-output candidate | Existing qualified small-win model; already promoted |

Cold first-touch is a different workload. The controlled 128 profile measured 3.18 s first-generation feedforward evaluation versus 0.32 s steady, with slower second-warmup behavior. This does not explain later warm tails. A fresh Rust process also does not imply cold OS/shader caches. Raw outlier processes show unchanged post-generation MLX active/cache/peak counters; this does not exclude transient allocation or buffer-reuse stalls.

MLX lazy evaluation makes graph boundaries and implicit scalar readback relevant to attribution: <https://ml-explore.github.io/mlx/build/html/usage/lazy_evaluation.html>. Use per-phase attribution only in a separate instrumented run because forced synchronization changes production timing.

### Pre-registered decision rules

- Flag Tukey fences and severe TTFT above 1.25x the shape median; retain every flagged sample.
- Call tails recurring only when they appear in at least two fresh processes, preferably in different ABBA positions or rounds. Multiple tails in one process can be process-local.
- Require candidate tails/slowdowns in both independent rounds and above same-path A/A variability before attributing them to a candidate.
- Call non-reproducing only after two clean rounds without severe tails or systematic lead-in/late-run trend. One clean async campaign is insufficient.
- For warm promotion, use two ABBA rounds, four fresh processes and 20 warm measured samples per arm, with consistent paired process means and no mean or median regression. Collect another round if process-level uncertainty remains.
- For cold promotion, use two fresh-process ABBA rounds and four cold samples per arm, with no repeatable paired regression beyond same-path noise.
- Preserve every shape hash, the seven-token answer, and fixed64 golden. Chunked GDN, occupancy, and fast SDPA currently fail numerical gates; async, scatter, compiled/packed MoE, and other slower diagnostics are not candidate remedies.

### Minimal bisection order

1. Reproduce at 128/512/1024/2048 with seed-zero IDs, one output token, EOS disabled, 1024-token chunks, and speculation off. Use fresh A→B→B→A processes, where B explicitly selects the same defaults. Seven recorded samples expose the first two as lead-in without deleting them; repeat the full round before classification.
2. Capture Git/binary/native revisions, `GIGA_*` modes, timestamps, power/thermal state, load, process snapshot, memory pressure, `vm_stat`, raw phases/hashes, and MLX memory before/after each process. Never change global `sysctl`, clear caches between samples, or stop unrelated processes.
3. At 2K, bisect 2048 single-chunk, 1024 synchronous, and 1024 with `GIGA_PREFILL_ASYNC=on`. At 1K, async on/off is an identical-path negative control.
4. Bisect custom MoE with `GIGA_MOE_Q8=mlx`; at 512 compare `GIGA_MOE_Q8_PAIR=separate`. Use scatter only for attribution. Feedforward/MoE has priority because it dominates controlled phase timing.
5. At no more than 1K compare direct versus `GIGA_GDN_CONV=legacy`; 2K is an unchanged-path control. Compare serial fused recurrence with `GIGA_GDN_PREFILL=legacy` only as a family-level fallback. Chunked recurrence is attribution-only while its fixed64 hash differs.
6. If tails persist, capture Metal System Trace around a reproduced tail. Do not claim warm JIT merely from cold JIT evidence; there is no qualified runtime-compile toggle in the supported backend. A 2026-12-06 attach attempt targeted the shell wrapper, produced no target-process shader/submission rows, and distorted throughput to 35.0–703.9 tok/s. Repeat tracing only with the direct executable PID and verified nonempty rows; nominal thermal state during that capture is not root-cause evidence.

Post-cohort fresh-process results are recorded in `docs/BENCHMARKS.md`. Two single-prompt A/A rounds had zero severe warm tails, so their bisection trigger was not reached. A recurring B=4/512 cohort tail survives stock-Q8 and eager-router controls. Nonintrusive observers place the repeatable step-0 penalty in evaluation/readback rather than host graph construction; severe and later stalls remain potentially distinct runtime/host events. Finer probes assign the step-0 cost to the existing `transforms::eval`, with negligible host-copy and candidate/logit-destruction time. A cloned-state sacrificial decode absorbs 0.56–0.59 s and reduces real step 0 to 95–102 ms with matching outputs. This supports a first-use runtime/residency transition at prefill→decode, not token-position work or graph destruction. It is not a net remedy. Further attribution requires native allocator/command-buffer counters or signposted Metal traces; state pooling, cache clearing, and async batching remain unproven remedies.

The two-campaign `0d4544e` recheck preserves every per-prompt output and retains a 16.96 s B=4/512 batched tail plus a 5.96 s B=2/1K tail. The 512 fixed64 means remain negative, while 128, 1K, and 2K means improve. The old B=4/2K regression again does not reproduce. These are updated mixed-results evidence, not a new outlier remedy or a reason to enable cohorts by default; full distributions are in `docs/BENCHMARKS.md`.

The opt-in `GIGA_PROFILE_PREFILL=1` long 2048 run shows gradual cross-phase growth rather than one isolated kernel: from the first stable run to the last, GDN attention rises from 0.98 to 1.02 s, MLA from 0.52 to 0.57 s, and feedforward from 1.49 to 1.57 s. Forced evaluation makes this attribution-only. The existing attached trace's global GPU table has 919 maximum, 911 minimum, and 102 medium intervals, but minimum intervals never exceed 29.9 ms and cannot directly explain multi-second tails. No frequency counter or causal hardware attribution is available. A first-two-step cold decode profiler assigns 0.547 s to the first layer-evaluation pass and 0.030 s to the second, with the cost spread across GDN/MLA layers rather than one dominant layer. Legacy-recurrence and eager-router controls do not isolate a remedy; eager ABBA regresses to 36.0 decode/14.7 round-trip tok/s from 36.9/15.1. This is first-use runtime work, not evidence for a specific custom-kernel defect.

The successful remedy is scheduling rather than a new kernel: ordinary cold single-chunk generation now pipelines the final prefill boundary, initial candidate, and first following candidate before readback, matching applerum's existing graph overlap. Two cold ABBA rounds improve from 37.1 to 45.9 decode tok/s and 15.5 to 15.6 round-trip tok/s, with exact hashes and unchanged memory. Fresh defaults reproduce 46.0/15.5. Warm forcing has a slight unrounded round-trip regression, so the default is cold-only; `off` retains the fallback and `on` is diagnostic. The matched applerum cold round-trip reference is 17.8 tok/s; the earlier Gigapepyaka side measured 14.8. Later mapped-convolution promotions closed cold 512, the three-way promotion closed warm 2048, and the final joint-loading/cache-cleanup campaign below closes cold fixed64 round trip at 18.8 tok/s. Raw conditions are in `docs/BENCHMARKS.md`.

Cold 512 needs further runtime attribution, not another shape-blind flag. Per-layer profiling shows MoE feedforward rising from about 20 ms early to 150–190 ms later despite already-evaluated grouped weights. The host reports 95% free memory and no throttling; available `ps` counters do not establish page faults. No causal hardware or allocator claim is made. `powermetrics` requires superuser access and was not run with it; IOKit inspection exposes GPU identity/utilization but no established frequency counter for this investigation.

A later cold fixed64 recheck also exhibits this pattern after a large native rebuild: four interleaved Gigapepyaka processes average 5.15 s TTFT and 9.7 round-trip tok/s while applerum remains at 2.61 s/16.0 tok/s, and two settled Gigapepyaka processes remain slower at 4.77/4.24 s TTFT with normal 45.5 decode tok/s. A synchronized cold profile assigns about 130–180 ms to MoE feedforward across layers 12–27 versus about 12 ms in early layers, with additional late GDN spikes. These raw runs are retained under `target/matched-cold-fixed64-8b53486/`, but they do not replace the established core values while the unchanged binary's first-use state is unresolved. The profile's output hash is exact. This is evidence against blaming decode and against assuming grouped-weight evaluation eliminated first-use work; it is not yet proof of paging, JIT, allocator behavior, or a hardware limit.

A later unchanged-default campaign recovers to 2.64 s TTFT and 45.9/15.9 decode/round-trip tok/s across four fresh controls, so the severe slowdown was transient and does not replace the current baseline. Interleaved compiled chunk routing is neutral at 15.9 tok/s and remains opt-in. The recovery supports retaining all raw episodes without treating one changing host/runtime state as a permanent hardware limit; the actual trigger remains unknown.

An earlier matched two-round campaign gave 2.96/2.20 s TTFT and 46.1/45.3 decode tok/s for Gigapepyaka/applerum, with applerum's round trip faster at 17.8 versus 14.8 tok/s. Those matched values replaced the earlier cross-engine cold comparison without erasing the recovery evidence, and are now superseded on Gigapepyaka's side by the final loader promotion below. Fresh processes do not imply identical OS shader-cache state; no hardware limit was inferred from the former gap.

The new `GIGA_PROFILE_RESOURCES=1` profiler isolates generation with `proc_pidinfo`. First 19-token generation records 156,525 page faults but only 35 page-ins; the next records 23/1. First 2048 records 163,603 faults and 10 page-ins, falling to 939/4 next. This strongly marks first-use memory initialization, but low page-ins do not establish disk I/O. A longer 2048 run has no severe outlier and at most 15 faults per measured sample, so later warm tails cannot be assigned the same cause without a captured outlier. Whole-process `time -l` totals include model loading and remain separate.

Per-phase instrumentation goes further: attention records 86,666 of 156,057 first-generation faults, input norms 40,825, and feedforward 6,026. GDN attention layers after layer 0 typically record 2,741–2,742 faults each, while MoE feedforward typically records 60, including layers whose evaluation is slow. Later-layer MoE stalls therefore do not correlate with additional faults. The attention counts are consistent with first use of projection-weight storage, but the exact Metal/VM mapping mechanism remains unproven and no remedy is promoted from correlation.

Explicit mmap prefetch is not that remedy. One-byte-per-page sequential reads increase model load from 8.35 to 40.69 s and TTFT from 2.60 to 9.09 s, with 49.78 s total load-plus-TTFT versus 10.95 s for the control. Generation faults increase rather than decrease, with unchanged page-ins and exact hashes. The experiment was removed; moving or warming pages is not a performance win by itself.

A more effective scheduling candidate is batched grouped-weight evaluation after model construction. Two cold fixed64 ABBA rounds improve load from 6.55 to 6.00 s, TTFT from 2.34 to 1.68 s, and round trip from 17.2 to 21.0 tok/s with exact hashes. However, warm 2048 regresses from 699.0 to 661.0 tok/s, including a 444.2 outlier. Layer groups of 4/8/16 do not recover both directions. A current-code cold recheck reverses the benefit: batching lowers mean load from 7.56 to 6.78 s but regresses TTFT from 4.47 to 5.02 s and round trip from 10.9 to 9.8 tok/s in both pairs. `GIGA_BATCH_WEIGHT_EVAL=on` or a positive layer count remains an opt-in diagnostic, with neither default nor cold-only promotion. Raw conditions are in `docs/BENCHMARKS.md`.

An asynchronous construction-order variant also regresses warm 2048 from 704.7 to 663.6 tok/s while improving cold 19-token TTFT only from 2.21 to 2.02 s. It is weaker than all-at-once batching on the cold path and was removed. Before load-time cache cleanup, no scheduler variant preserved the cold gain without a warm regression. Reversing the combined output list to restore forward allocation order also fails: cold 19-token TTFT rises from 2.23 to 2.53 s and warm 2048 falls from 707.1 to 669.9 tok/s. That ordered variant was removed, so output ordering alone does not explain the regression.

The open [MLX PR #4957](https://github.com/ml-explore/mlx/pull/4957) command-buffer accounting change was adapted to the pinned backend with same-binary controls. It preserves real hashes but regresses pooled 2048 throughput from 654.7 to 612.2 tok/s, with candidate tails in both ABBA rounds and unchanged peak memory. Command-buffer input overcounting is not a demonstrated remedy for the current tails; the native patch was removed and stock MLX rebuilt. The related `MLX_MAX_MB_PER_BUFFER=10` setting initially exceeds applerum in round 0, but two later rounds reverse and a third-round candidate process falls to 517.0 tok/s. Three-round pooled mean/median regress to 654.0/673.1 from 668.2/681.1. Neither that setting nor 20 MB is promoted; no environment setting was changed. `MLX_MAX_OPS_PER_BUFFER=80|160` also regresses to 652.5/607.6 tok/s versus a 691.8 default control. The default 40-operation limit remains unchanged.

The separate `MLX_BFS_MAX_WIDTH` scheduler control also fails. Width 8/40 reaches 668.5/668.1 tok/s versus 706.9 for the default 20, with exact hashes and no useful memory reduction. This is a direct evaluator-scheduling rejection, not an arithmetic or hardware conclusion. Fine-grained 12/16/24 follow-ups also reach only 702.7/641.1/647.3 tok/s, so width 20 remains default. Raw reports are in `docs/BENCHMARKS.md`.

The newer [MLX PR #5073](https://github.com/ml-explore/mlx/pull/5073) is more targeted than the rejected generic accounting patch: it counts only the selected fraction of gather-matmul weight tables when B<E. Its own description explicitly says prefill is unaffected when a gather reads every expert. That does not provide a demonstrated 2048 prefill remedy, so it was not ported or benchmarked as one. Separately, combining mapped QKVZ convolution with exact Metal output norm regresses pooled warm 2048 from 653.8 to 632.5 tok/s despite lowering peak memory from 39.62 to 38.96 GiB. The candidate retains a 360.0 tok/s outlier; all hashes match and both flags remain opt-in.

An occupied offset-BM32 variant preserves stock-bitwise arithmetic. Earlier timing is discarded under the corrected rebuild protocol. Rebuilt ABBA/BAAB gives 648.6/674.0 control/candidate mean tok/s and 685.2/688.1 median tok/s, with exact hashes and unchanged memory. One BAAB pair slightly regresses and the candidate remains narrowly below applerum's 675.4 tok/s, so it remains opt-in. Adding Metal output norm regresses decisively to 618.2 tok/s versus a 695.0 control.

The original BM24 campaigns were invalidated by a non-test executable that was not explicitly rebuilt after source edits. A rebuilt BM24 + Metal-output-norm ABBA control/candidate comparison gives 615.7/654.3 tok/s mean and 688.7/686.6 tok/s median, with exact hashes. The candidate remains below applerum and is not promoted. All earlier BM24 performance claims are discarded.

Small-M dense Q8 is numerically rejected. The rebuilt `tiled-small` candidate changes the fixed64 hash to `c23f41aa22173f313bdf4c9004c9cfa29c50c18466cd97dce43a28e74b8fdb11` and regresses cold TTFT/round trip. Earlier hash-preservation claims came from a stale executable; the source was removed.

A rebuilt three-way BM24 + shifted-convolution + Metal-output-norm combination is promoted for warm single-chunk 2048. ABBA/BAAB qualification reached 734.0 tok/s versus a 658.1 control and won every paired process. The subsequent joint-loading/cache-cleanup default refresh reported 755.2 tok/s with 2.71 s TTFT and exact hashes. This superseded all unrebuilt three-way rejections before the 0.9.36 refresh. Cold and other prompt shapes retain their prior compute dispatch.

A four-channel vectorized direct-convolution kernel preserves bitwise output/history and both real hashes. Earlier timing is discarded under the rebuild protocol. The rebuilt warm-2048 comparison is mixed at 682.1/681.0 control/candidate mean tok/s and 687.0/682.1 median tok/s, despite lower candidate memory. Cold fixed64 is also mixed at 2.80/2.77 s TTFT and 15.4/15.4 round-trip tok/s at displayed precision. `GIGA_GDN_CONV=vec4` remains diagnostic only.

Order-indexed offset inputs remove the sorted activation temporary without changing arithmetic. Direct tests are bitwise and real hashes match. The original campaigns used an executable not explicitly rebuilt after source edits and are discarded. A rebuilt warm-2048 ABBA comparison instead regresses from 687.6 to 672.1 tok/s mean and from 690.9 to 689.2 tok/s median. `GIGA_MOE_Q8_ORDERED=on` remains opt-in; earlier output-norm combination claims are also discarded.

Bounded one-layer-ahead cold prefill preserves acceptance IDs and the golden fixed64 hash. Earlier timing without an explicit non-test rebuild is discarded; the rebuilt candidate regresses in both cold pairs, with TTFT rising from 2.87 to 3.12 s and round trip falling from 15.1 to 14.3 tok/s. `GIGA_LAYER_PIPELINE=on` remains an opt-in scheduler diagnostic. Warm 2048 also clearly rejects the same mechanism at 601.8 versus 691.1 tok/s, so the temporary warm-specific path was removed.

Eagerly evaluating every non-routed parameter matches applerum's `lazy=False` loading semantics and preserves the golden hash. Earlier results without an explicit non-test rebuild are discarded. The rebuilt cold ABBA candidate regresses in both pairs: TTFT rises from 2.70 to 2.87 s, load-plus-TTFT from 11.04 to 11.68 s, and round trip falls from 15.7 to 15.1 tok/s. `GIGA_EAGER_WEIGHTS=on` remains opt-in.

At `aafecaf`, sequential eager non-MoE plus all-at-once grouped evaluation improves every cold pair to 17.2 round-trip tok/s but regresses warm 2048 from 721.4 to 671.8 tok/s. A one-call joint evaluation of all non-MoE and grouped tensors likewise reaches 17.2 cold tok/s but collapses warm 2048 to 601.8 tok/s versus 735.3 for controls. All hashes match; neither schedule was promoted without cleanup.

Load-time MLX cache cleanup addresses that persistent effect. Cleanup alone gives only 15.6 cold round-trip tok/s, while joint evaluation plus cleanup reaches 18.6 tok/s in the matched campaign and restores warm 2048 to 751.7 tok/s versus 724.5 for interleaved controls. Both warm round means favor the candidate. Four final unforced cold defaults reproduce 2.05 s TTFT and 46.2/18.8 decode/round-trip tok/s with exact hashes, exceeding applerum's 2.20 s and 45.3/17.8. Joint evaluation followed by cleanup is now the default; `GIGA_BATCH_WEIGHT_EVAL=off` and `GIGA_CLEAR_CACHE=off` retain the respective fallbacks. This is allocator/cache scheduling evidence, not proof of a hardware cause for earlier tails.


Predequantized BF16 QKVZ is not a dense-projection remedy. The rebuilt, dispatch-verified candidate preserves the real hash but raises peak memory from 39.62 to 41.02 GiB and regresses warm-2048 ABBA from 680.1 to 609.3 tok/s mean and from 697.7 to 663.9 tok/s median. The prototype was removed. Earlier stale-binary measurements were discarded rather than reported as candidate evidence.

## 18. DFlash failure analysis and fast-engine patterns

The original fixed seven-proposal mode cannot win on the local fixed64 fixture by acceptance alone. It proposes 216 tokens but accepts only 31 (14.4%), verifies 63 target positions, and performs 32 draft calls. Ordinary decoding needs the same 63 post-prefill target steps without draft work. Fixed DFlash therefore adds 0.34 s of draft time and uses synchronous per-position verification, reaching 33.0 tok/s against 43.5 ordinary tok/s in its original campaign. Speculation is only useful when accepted tokens reduce target passes enough to cover both draft cost and lost asynchronous overlap.

The first adaptive policy halved draft time but retained 40 synchronous target cycles and did not restore the ordinary decoder's one-step-ahead graph overlap. Permanent fallback attacks both costs: four low-acceptance observations trigger four zero-draft ordinary corrections and one probe; a second low burst exits speculation and continues with ordinary asynchronous generation. In the controlled campaign, fixed/adaptive/ordinary decode is 33.1/42.6/46.2 tok/s, with exact hashes. Adaptive telemetry records only ten blocks and 42 proposals before fallback. This is a workload-dependent remedy, not a claim that DFlash acceptance itself improved.

Recent fast engines use more detailed policies. [dflash-mlx](https://github.com/bstnxbt/dflash-mlx) has full/reduced block bursts, early probes, acceptance and tokens-per-cycle thresholds, and resume probes; its adaptive example uses 75% drop and 80% resume thresholds, which are not appropriate to copy blindly onto GigaChat's 14.4% fixture. [Splash's VerifyBudget](https://github.com/incoai/splash/blob/main/runtime/model/VerifyBudget.cpp) fits a regularized logistic acceptance model over proposal position and confidence features, instead of using only a global acceptance average. [Splash's DFlash draft](https://github.com/incoai/splash/blob/main/runtime/model/DFlashDraft.cpp) also uses persistent draft KV rings, bounded context windows, fused projection/convolution graphs, vocabulary subsets, and tree candidates. Those mechanisms explain why Splash's throughput cannot be inferred from the standalone draft model's cost.

Exact chunked verification remains the missing high-acceptance optimization. Generic prefill chunks, legacy-expert and legacy-GDN controls, and a GDN-only hybrid all change the real output hash, so they cannot be justified by tolerances or faster isolated kernels. A future implementation needs per-row decode-equivalent arithmetic with expert reuse, such as an exact Q8 adaptation of [dflash-mlx's verification kernels](https://github.com/bstnxbt/dflash-mlx/blob/main/dflash_mlx/verify_qmm.py), plus transactional state reconstruction. Until then, adaptive permanent fallback is the qualified low-acceptance solution. Further work should benchmark several content types, add position/confidence-based budgeting, and only then evaluate tree verification and fused persistent draft state.

## 19. Long-context storage and M5 dispatch status

The current 4K probe changes the priority of cache work. Uncached 4K fixed64 reaches only 83.5 prefill tok/s and 10.9 decode tok/s, with 49.24 s mean TTFT and about 15.8 GiB of post-generation MLX cache memory. The 8K probe did not complete and supplies no timing. Earlier preallocated MLA/DSA caches were correctly rejected for short cold fixed64, but that decision is shape-limited and no longer justifies delaying a long-context-specific storage redesign. [MLX-LM's new cache API](https://github.com/ml-explore/mlx-lm/pull/2135) is the relevant reference for separated token storage, per-forward handles, rollback, and recurrent state; any port needs new 4K/8K ABBA evidence rather than another short-context claim.

Capacity-based logical-prefix storage now avoids whole-history concatenation at and above 2048 tokens. It reduces the 4K cache footprint from about 15.8 to 6.6 GiB and improves TTFT/decode from 49.24 s/10.9 tok/s to 40.74 s/22.3 tok/s without changing the fixture hash. Exact sparse-indexer projection batching gives only a small additional screen gain, so repeated query projections were not the main bottleneck.

Full and 16-query DSA relevance/top-K batching are exact but slower, and blocked selected-attention tensors are nonviable. Compiling the legacy attention expression is the first effective dispatch change: paired fresh-process TTFT falls from 43.74 to 33.60 s at 4K. It is promoted only for sparse prefill because compiled-decode outliers prevent a decode claim. A separate decode-only ABBA recheck regresses TTFT in both rounds and includes a 5.8 tok/s decode outlier, so that path is removed rather than retried as a default. Final default 4K samples reach 28.74 s TTFT and 22.9 decode tok/s, while applerum reaches 9.80 s and 41.6 tok/s. Its compressed latent cache, absorbed decode projections, and masked batched prefill avoid the current expanded per-head gather graph; matching its graph would change established numerics and needs a separately qualified implementation rather than an assumption that stock SDPA is equivalent.

The completed 8K comparison bounds the remaining problem rather than hiding it behind a timeout: Gigapepyaka takes 110.27 s TTFT and decodes at 18.5 tok/s versus applerum's 16.84 s and 40.8 tok/s, with the same output hash and a 42.14 GiB peak. A 4K/256-output run completes at 24.9 decode tok/s versus 41.5 tok/s. Current scaling is therefore stable on the tested fixtures but not competitive. The next meaningful work is the compressed/absorbed MLA redesign in milestone 4, not another claim based on allocator capacity or short-prompt throughput.

[MLX PR #5095](https://github.com/ml-explore/mlx/pull/5095) reports 26–28% lower short-prefill TTFT for OLMoE Q4 on M5 by changing GatherQMM selection. The reference machine is M4 Pro, no M5 is available for local verification, and the current Q8/custom dispatch differs from that OLMoE path. No M5 branch or performance claim is adopted without physical hardware calibration; existing portable M4 paths remain unchanged.

## 20. Q4 execution and lower-precision graph compilation

The real lesa80 Q4 package validates completely and produces the same seven-token IDs as applerum. Q4 fixed64 decode is 63.1 versus 61.6 tok/s, and warm 2K prefill is 762.5 versus 748.3 tok/s. Q4 small-batch tiles at 128 and exact offset tiles at 512 now lead at 569.4/741.3 versus 474.8/715.3 tok/s; 1K remains behind at 700.4 versus 750.9 tok/s. Cold 2K has improved to 730.5 versus 734.8 tok/s but remains behind, so warm-2K success must not be generalized.

A Q8-only offset-down branch initially escaped the non-Q8 gather guard and failed the real 512 run. The corrected dispatch requires 8-bit weights for every custom whole-expert, paired, ordered-offset, and offset-down branch; lower-bit sorted and unsorted chunks use stock GatherQMM. This is a required correctness fix, not an optimization assumption.

Compiling the complete MLP graph with explicit Q4/Q6 bit widths is not a general answer. It is neutral at 128 and fixed64 but regresses 512 and 1K by about 2–3%, so it is removed. Further Q4 work should target measured cold/warm dispatch differences and memory behavior rather than enabling every existing Q8 optimization by analogy.

## 21. Q6 conversion and lower-bit output-norm promotion

The official Q6_K GGUF is the only located Q6 source; no MLX Q6 checkpoint was published. The local converter maps all 1,036 source tensors into the 54,898-tensor MLX schema, including packed experts, NextN, GDN QKVZ/BA layouts, and split MLA key/value projections. Real inspection caught and fixed the convolution shape before any benchmark. Both engines produce the same seven-token acceptance IDs, but universal fixed64 equivalence is not assumed.

Metal GDN output norm is numerically identical to the original BF16/FP32 graph and benefits Q4 warm prefill in every ABBA pair: 445.7/444.0 at 128, 700.9/693.3 at 512, and 700.4/683.7 tok/s at 1024. It is therefore enabled automatically only for lower-bit warm single chunks at those sizes. Q8 behavior and lower-bit cold behavior remain unchanged. Router compilation has opposing 1K pair directions and is not promoted.

Q6 reaches 736.8 versus 661.2 warm-2K prefill tok/s. Native-arithmetic M=1 gate/up fusion now raises the clean fixed64 result from a paired 53.5 control to 55.1 decode tok/s, versus applerum's established 52.8. Cold 128/512/1K also leads applerum, while cold 2K has improved to 573.4 versus 673.5 tok/s. The remaining cold-2K gap across Q4/Q6 remains a target; it must not be hidden by stronger warm or fixed64 results.

## 22. Opt-in sparse-SDPA and absorbed-latent long-context graph

A direct FP32 masked-attention fallback is both slower and numerically different, so it was removed. The useful mechanism is instead applerum's graph: BF16 fused SDPA with separate RoPE scores, sparse masks over complete K/V, split per-head KV projections, and latent absorbed decode. Correct RoPE ordering is critical: Q must be scaled before the BF16 RoPE matmul, not after it. That change increases applerum agreement from 9 to 32 initial output IDs at Q6 4K.

The opt-in graph cuts Q8 4K TTFT from 28.74 to 7.31 s while preserving the exact golden hash. At 8K it reaches 16.23 s versus applerum's 16.84 s with the same hash. Q6 improves 4K TTFT from 28.88 to 7.22 s and decode from 26.4 to 44.1 tok/s; at 8K it improves from 87.75 to 16.65 s and 24.6 to 42.4 tok/s. Q6 output nevertheless differs from both legacy and applerum, so the graph is not promoted to the default and is not yet qualified for serving or prefix-cache use.

The current implementation retains expanded histories as well as latent histories, so it is a performance experiment rather than the final memory-optimal cache redesign. Further work should remove duplicated expanded decode work without breaking prefill/state continuity, qualify longer contexts, and only then consider a default based on exact-output evidence.

## 23. Decode gather removal and 16K limits

Absorbed decode no longer gathers expanded K/V solely to compute indices that it already uses for latent attention. This raises Q8 4K decode to 37.1 tok/s with the exact hash and Q6 16K decode to 34.0 tok/s while matching applerum's hash. It does not solve scaling: Q8 16K remains 118.22 s TTFT and 10.2 tok/s versus applerum's 37.92 s and 39.9 tok/s.

Exact per-head DSA batching preserves the Q8 4K hash but regresses TTFT to 16.49 s and remains too slow at 16K. A single broadcasted QK matmul changes selected indices and is rejected. These failed variants are removed rather than hidden behind the successful 4K/8K results. At 43.06 GiB for Q8 and 34.31 GiB for Q6, 16K peaks do not approach the 64 GB RAM limit. The blocker is DSA selection and decode dispatch, not available memory. A later 32.34 s Q8 8K outlier is retained but does not replace the validated 16.23 s baseline.

## 24. Quantization-specific research and wired-memory result

The pinned MLX 0.32.2 native source maps actual dispatch rather than public API labels. Non-batched transposed projections can use split-K QMM with a target of about 512 threadgroups; sorted grouped experts use `gather_qmm_rhs` only when the selected rows are at least four per expert and the batch is large enough. Its non-NAX sorted-RHS tile is BM16/BN32/BK32 with two simdgroups. Lower-bit stock paths already have Q4/Q6 packing support, so a custom path must improve extraction/schedule rather than duplicate a public API call.

[MLX's `quantized.h`](https://github.com/ml-explore/mlx/blob/v0.32.2/mlx/backend/metal/kernels/quantized.h) uses masked nibble extraction for Q4 and explicit multi-byte packing for Q6. [Open-TQ-Metal](https://arxiv.org/html/2604.16957v1) uses the same register-level idea for fused INT4 attention, plus split-K online softmax and wired memory. Its 48x attention result is for a different Llama KV-cache format and is not a GigaChat DSA performance claim. [llama.cpp's conversion source](https://github.com/ggml-org/llama.cpp/blob/0541e50e2f/conversion/gigachat4.py) supplied the GGUF layout mapping used by the Q6 converter.

A direct custom Q4 tile, unsorted grouped dispatch, and packed lower-bit gate/up were all tested and rejected for speed or output reasons. The useful low-level improvements are Q6's native-arithmetic gate/up fusion and bounded wired memory: Q8 16K TTFT improves from 118.22 to 40.67 s, Q6 reaches 36.99 s versus applerum's 37.35 s, and Q4 reaches 49.9 versus 44.3 decode tok/s, with the documented hash checks. This follows Open-TQ-Metal's memory-pinning result but is independently measured on the M4 Pro and does not assume its kernel results transfer.

The example `q8_prefill_bench --bits 4|6|8` now creates real MLX affine tensors. At 128 tokens and a 2560x2560 projection, stock Q4 takes 1.37 ms versus 0.60 ms for Q6 and 0.51 ms for Q8, demonstrating why lower bit width alone does not guarantee lower latency.

A fused M=1 gate/up probe initially decoded Q4/Q6 as ordinary integer nibbles/bytes and changed Q4 fixed64. Native `qmv_fast` instead scales Q4 activation lanes by 1/16/256/4096 and Q6 lanes by 1/64/16/4, then multiplies masked packed values in a specific four-value accumulation order; its input sum also groups four values. Transcribing those operations produces bitwise synthetic Q4/Q6/Q8 parity across varied experts, but real Q4 fixed64 still changes at output token 9 and remains rejected. The same Q6 path preserves every real hash and improves every ABBA process pair. Its clean round gives 55.1 decode and 51.3 round-trip tok/s versus 53.5/50.0 for stock. A second round retains severe tails in both arms despite 93% system-wide memory free and no thermal warning, so those depressed absolute controls are not substituted for the core row. This is a launch-fusion win, not evidence that approximate lower-bit arithmetic is acceptable.

Q4 prefill instead benefits from the stock-derived expert-offset tile. Unlike the rejected direct QMV fusion, this path dequantizes each packed value to BF16 before the unchanged simdgroup matrix operation, including the high nibble's `scale / 16` expression. It is bitwise at both real projection shapes and all four tile sizes. The default was initially limited to exactly 128 tokens and now extends to 512 after independent qualification. At 128, clean warm ABBA reaches 504.3 versus 444.1 stock tok/s and cold reaches 456.0 versus 410.4. At 512, two warm rounds pool to 741.3 versus 692.0 and cold reaches 701.4 versus 657.2, with seed-1 gains as well. Warm 2K remains unpromoted after one neutral/negative and one positive round. This is both a scheduling and low-level packed-load change; it does not justify enabling other Q4 shapes without their own sweep.

## 25. Q8 16K DSA selection and stability recheck

The synchronized 16K opt-in profile assigns 33.35 of 55.05 instrumented seconds to eight MLA attention calls, versus 8.93 s for 24 GDN calls and 12.02 s to feedforward. Applerum's indexer uses 256-query BF16 QK blocks, FP32 weighted head reduction, causal masking, and one two-dimensional argpartition per block. Gigapepyaka's opt-in graph still selects each token independently.

Two blocked implementations were tested. Broadcast QK is fast in isolation but changes fixed64. Keeping each per-token QK/weighted reduction and batching only argpartition also changes fixed64, even though a synthetic causal fixture and all 64 real 4K blocks report exact selected IDs. Restoring the original mask stack neither repairs output nor improves speed. Earlier exact per-head batching remains rejected for performance. Thus no selection batching is retained, and the evidence does not assign the drift to QK arithmetic, top-K ordering, or mask construction individually. A future candidate needs per-layer hidden/state comparison under identical cold/warm and memory conditions, not another selected-ID-only gate.

The current host also does not reproduce the historical clean 16.23 s Q8 8K TTFT consistently. Exact-hash rechecks record 81.97 and 123.15 s; the latter coincides with 36% system-wide memory free during execution. Wired 48 recovers to 21.50 s and 30.1 decode tok/s but remains behind applerum's 16.84/40.8. No thermal warning appears, and memory recovers to 92% free after exit. These are retained outliers, not proof of a hardware ceiling. The 16.23 s versus 16.84 s result remains a historical small TTFT win, while stable parity and 16K improvement remain open.

## 26. Q4 +50% / Q6 +30% feasibility and MoE source audit

The targets are per-workload multipliers, not an aggregate score. From the established core rows, Q4 warm 128/512/1K/2K must reach 756.5/1051.3/1050.6/1143.8 tok/s, while Q6 must reach 553.4/876.2/879.8/957.8 tok/s. Q4 warm decode targets 94.7 tok/s from 63.1; Q6 targets 71.6 from 55.1. Cold targets follow the same multipliers from their respective core rows. Most targets exceed both current engines, while cold 2K could be cleared by matching applerum.

There is no fundamental byte-roofline rejection. Approximate active-linear storage is 1.93/2.78 GB per Q4/Q6 decode token before state/cache traffic. The decode targets imply roughly 67–68% and 71–73% of the M4 Pro's theoretical 273 GB/s, respectively. This is ambitious but below the physical ceiling. Prefill's approximately 6.73 GFLOP/token implies 7.07 TFLOP/s for Q4's 1K target and 5.92 TFLOP/s for Q6's; these are efficiency goals, not proven hardware limits. Fewer packed bytes can still be slower: the retained stock 128-row projection probe takes 1.37 ms at Q4 versus 0.60 ms Q6 and 0.51 ms Q8.

The external audit covered MLX `afac18fc1745e424ed4ed8c5576cbf6d1680a180`, MLX-LM `ba37bdb78c9990b248a22a3b9994eb30722ace08`, oMLX `5872dbca35ec1f74e64229e7c0caa9c8f33b6c2f`, Splash 1.8.0 `9075511356aaa9e16cd5efcc52b75aff50b16e06`, Lithos `6653b7df5f2c4392ec7b038960f2796b1499923f`, llama.cpp `e3473aa5c01f53482aaa1bb5174e26673faf2ccf`, and local MotionBricks `6ce0fe0`. The prioritized mechanisms are:

1. [MLX-LM PR #2044](https://github.com/ml-explore/mlx-lm/pull/2044) at `4ce871854c0b4ccfadbb43b69eec811d253aecfa`: grouped affine-Q4 eight-slot tiles, GEMV for one/two rows, simdgroup matrices for three to eight, paired gate/up, and separate down. Its non-NAX predicate fits GigaChat 128/512 occupancy and reports 8–20% B1 prefill gains on an M4 Pro. Port compute behind an opt-in, but use existing sorted-route descriptors rather than its quadratic tile map. Its FP32-reference correctness and ordinary activation are not sufficient; transcribe clipped SwiGLU and stock BF16 rounding.
2. oMLX's [`qwen35_moe_routed_decode.py`](https://github.com/jundot/omlx/blob/5872dbca35ec1f74e64229e7c0caa9c8f33b6c2f/omlx/patches/qwen35_moe_routed_decode.py): exact packed gate/up plus down/combine launches, with two down rows per simdgroup and stock QMV accumulation/rounding. Its Q4 top-8 M5 Max result improves 156.1 to 204.6 tok/s, but is not an M4 Pro or Q6 forecast. Q6 already has gate/up fusion, so its incremental target is exact down/combine; Q4 needs a fresh arithmetic diagnosis rather than reusing the rejected local kernel.
3. [MLX PR #5100](https://github.com/ml-explore/mlx/pull/5100), merged at `245dac1470d9179e0de202fb14455556cbe539b4`: include aligned final full blocks in unrolled QMV and specialize full output tiles. Q4 down K=768 currently misses the 512-value fast alignment and is affected; Q4 gate/up and both Q6 shapes already use fast QMV. The isolated M1 Max Q4 gain is 7.6%, with a 2.93% end-to-end result, so this is a low-risk component rather than a full target solution.
4. [Splash's packed staged representation](https://github.com/incoai/splash/blob/9075511356aaa9e16cd5efcc52b75aff50b16e06/runtime/metal/kernels/common/gguf_staged_tile.h): 64-row plane tiles, tiled scales/biases, double-buffered dequantization, paired gate/up, and live-row tiles. This is the highest-effort route to larger prefill gains. Its half staging and reduction order are not stock-equivalent, so an isolated affine-Q4/Q6 prototype must precede any repacking or indirect-dispatch work.
5. [MLX PR #4957](https://github.com/ml-explore/mlx/pull/4957): count new output/temporary bytes instead of all input-bank bytes for command-buffer admission. It addresses stacked-expert command limits without changing arithmetic, but external results range from regressions to a 20.3% long-context M5 Ultra gain. Test independently with local command-count evidence.

Lithos's current MoE GEMM is NVFP4/M5-specific; MotionBricks has useful direct-Metal scheduling but no affine MoE implementation; llama.cpp's GGUF Q4_K/Q6_K packing is not MLX affine. Whole-backend upgrades, generic sorted RHS, fixed-grid live-inner tiles, and indirect dispatch alone remain rejected local cells. The execution order is native Q4 down fix, exact oMLX decode, Q4 small-batch tiles, command accounting, then packed staged kernels if incremental paths remain below target.

## 27. Q4 native-loop and Q6 offset/decode results

The pinned Q4 down shape K=768 enters generic QMV and sends its final aligned 256-value block through dynamic safe helpers. The PR #5100 loop-only backport preserves the fixed64 hash and initially reaches 63.4 decode tok/s, but saved-binary ABBA reverses direction under severe host tails. It is not promoted, and no generated native edit is part of the release. This cell needs a quiet isolated microbenchmark before any further native work; end-to-end tails currently dominate the small theoretical gain.

Q6 now has a tested offset dequantizer using the exact `(q0,q1,q2)` extraction and BF16 conversion from MLX. Bitwise real-shape parity is necessary but not sufficient: warm 128 changes from a 4.4% screen gain to opposing ABBA rounds, 1K regresses, and cold ranges overlap heavily. No offset path is promoted. This reinforces the rule that lower-bit scheduling must be qualified per shape and cannot be inferred from Q4's 128/512 wins.

The oMLX-style two-launch Q6 experiment adds exact down/combine to the already promoted gate/up path. It passes bitwise row and routed-output tests plus the real fixed64 hash, but reaches only 42.8 tok/s versus the 55.1 default. On this M4 Pro, reducing launches does not compensate for the custom down schedule. The remaining route toward 30% is therefore a materially better packed/MMA schedule or runtime/accounting change, not further reuse of this two-launch geometry.

## 28. Cold output-norm qualification and small-batch Q4 port

Forcing the existing bitwise Metal GDN output norm on cold lower-bit prefill exposes a useful but narrow regime. Q4 128/512 and Q6 128 improve every pair in two fresh-process campaigns and are now automatic. Q4 1K regresses on second-round mean; Q6 1K has severe tails and opposing paired directions; 2K does not improve. Q6 512 also reverses direction. These exclusions are deliberate and the established README numbers are unchanged because the fresh pooled rates do not exceed them.

The next higher-upside Q4 candidate is MLX-LM's `switch_glu_batch.py` at `4ce871854c0b4ccfadbb43b69eec811d253aecfa`. Its small-tile gate/up kernel uses one/two-slot GEMV and 3–8-slot simdgroup matrices, shares packed-weight decoding, and fuses the activation; down has a separate lanes-per-row heuristic. The reference's O(n²) tile map and ordinary SiLU are not adopted as defaults. The local port uses existing route organization, preserves clipped SwiGLU and route reduction, and passes the real 128 fixed64 hash. Two warm rounds plus final defaults reach 569.4 tok/s, and two cold rounds pool to 503.4 tok/s, so it is now the Q4 128 default. At 512 it regresses and changes fixed64, which independently rejects promotion there. The external 8–20% M4 Pro result transferred approximately 12.9% over the prior 128 core row, but does not establish the requested 50%.

## 29. Final 0.9.0 assessment

The campaign establishes real gains without proving the full multipliers. Q4 warm/cold 128 improves 12.9%/10.4%; warm/cold 512 improves 5.8%/7.1%. Q4 1K/2K and decode remain below +50%, and Q6 has no established core-row gain toward +30%. No fundamental limitation for every workload was found: the byte roofline permits the decode targets and cold 2K has measured external headroom. The blockers are currently implementation-specific.

- Q4 custom QMV fusion changes real outputs; the native final-block fix and PR #4957 accounting have opposing ABBA rounds under host tails.
- Q6 offset paths reverse across rounds, and exact two-launch down/combine regresses to 42.8 tok/s from 55.1.
- Existing stock dense/QMM and grouped tiles leave compute/occupancy inefficiency, but the rejected variants do not prove a hardware ceiling.
- Splash's packed double-buffered representation remains a substantial future implementation, with BF16 rounding and reduction-order requalification required. It is not a guaranteed or quick remedy.
- Repeated host/runtime outliers limit resolution of small native gains. Future native work needs isolated kernel timing plus clean end-to-end ABBA and command-buffer counts.

PR #4957 was restored after Q4 round means of 62.8/54.3 and 62.6/62.7 control/candidate tok/s and a Q6 second-round regression. The final release retains only exact, repeatable promotions and documents the unmet targets rather than relabeling them as physically impossible.

## 30. Applerum gap campaign: cold lower-bit prefill

The largest remaining short-context gaps are cold Q4/Q6 2K. An initial GDN matrix finds Q4 shifted convolution and Q6 fused preparation gains, but only shifted Q4 survives its independent ABBA rounds. Adding sorted-RHS BM16 offset experts improves Q4 again; the same Q6 combination regresses. Metal output norm adds a final paired Q4 gain, whereas residual fusion, final-row pruning, compiled routing, and their combination all regress.

The resulting cold Q4 bundle is enabled at 1024/2048 tokens. Cold 1K reaches 727.9 tok/s and 1.41 s TTFT, narrowly beating applerum's 719.0/1.42. Cold single-chunk 2K reaches 730.5 tok/s and 2.80 s across four unforced defaults, still behind 734.8/2.79. Earlier flagged rounds above 734.8 are retained but are not presented as a stable win. Q6 cold 2K and its preparation/offset candidates remain open.

This campaign also caught a benchmark-policy trap: an explicit 1024 chunk size splits a 2048 prompt into two chunks, so tokens==2048 policy predicates never execute. Logging the dispatch exposed the mismatch before promotion. Future comparisons must record both total prompt and current chunk and test the automatic single-chunk path separately.

## 31. Q6 cold-2K matrix-dispatch correction

Cold single-chunk Q6 2048 still used GatherQMV for gate/up, unlike matrix execution in the sorted-RHS path. Synchronized profiling assigns 4.97 of 6.71 s to feedforward with few faults, making MoE—not first-touch paging—the dominant target. Stock sorted RHS improves the fresh cold pair from 320.9 to 620.2 tok/s with exact output. This is separate from the neutral two-chunk result and confirms that total prompt size and current chunk size must both enter dispatch analysis.

The full shifted/prepare/output-norm/offset bundle is enabled for cold Q6 2048 after screening, but the results are host-sensitive. A correctly configured matched campaign gives 614.8/632.4 candidate versus 610.6/626.9 current applerum tok/s in two rounds. Later candidate runs slow to 573.4/562.1, while the established applerum row is 673.5. No parity claim is made. The final core row improves from 324.0 to 573.4 tok/s, and the remaining Q6 cold-2K gap stays open.

Future work should capture native kernel names and per-phase GPU time for both engines in one quiet campaign. A stock-layout correction of this size does not imply that the remaining gap needs a similarly simple fix; the offset and two-launch failures still constrain the next MoE steps.

## 32. Matched applerum audit and long-decode attribution

Q6 cold fixed64 is the first closed cell in this phase: two matched rounds pool to 52.0 decode / 30.7 round-trip tok/s versus applerum's 49.0/29.0, with TTFT 0.88 versus 0.92 s and exact per-engine hashes. The README uses this fresh matched campaign rather than the older 54.1/35.3 versus 52.6/36.5 rows.

The remaining prefill cells still trail after a measured-only current-host audit. Q4 warm 1K is 694.1 versus 711.0 tok/s; Q4 chunked cold 2K is 685.5 versus 719.7; Q6 warm 128/512/1K are 415.1/645.6/679.6 versus 439.1/662.3/680.7; Q6 chunked cold 2K is 614.1 versus 668.2. Fused Q4 preparation has one negative and one positive ABBA round, and all Q6 warm-1K candidates regress. None is promoted.

Current Q6 16K output matches applerum, but Gigapepyaka reaches 52.60 s TTFT and 26.0 decode tok/s versus 39.90/43.0. Temporary per-MLA synchronization assigns approximately 2–3 ms to DSA selection and 2–3 ms to absorbed attention per layer. Both matter; there is no single dominant MoE-only remedy. The next viable long-context step is a custom exact fused DSA or absorbed-attention schedule with per-operation parity, not another short-prefill policy flag.

## 33. 0.9.4 stop condition

The campaign does not reach universal applerum parity. The largest gaps were attacked first: cold lower-bit 2K dispatch, Q4/Q6 small-batch experts, cold runtime policies, native QMV and command accounting, and long-context selection/attention. Q4 cold 1K and Q6 cold round trip now win, and Q4/Q6 cold 2K improved substantially, but other warm and long-context cells remain behind.

Per the explicit stopping rule, this is 0.9.4 rather than 0.9.5. Remaining Q4 warm-1K/cold-2K/16K, Q6 warm/cold-2K and long-context, and Q8 long-decode/16K cells are listed in `docs/BENCHMARKS.md`. No hardware impossibility is asserted; the present implementations and tested candidates have not closed them. Future work should start with exact fused DSA/absorbed-attention kernels and a packed lower-bit MMA schedule, backed by quiet current-host matched measurements.

## 34. Op-for-op instrumentation and exact long-context plan

The op-level applerum harness and `GIGA_PROFILE_MOE` now provide matched attribution instead of opaque feedforward totals. Q4 warm 1K routing takes 2.20 s versus 2.14 s for grouped experts in the instrumented Rust run; Q6 cold 2K routing takes 1.61 s versus 3.86 s for experts. The resulting Q6-only lazy FP32 weight-cast cache wins two ABBA rounds and reaches 695.4 warm-1K tok/s, closing that comparison. Q4's opposing first-round mean prevents global promotion.

The op-for-op source audit also establishes the remaining structural differences. Applerum uses 256-query blocked DSA scoring/top-K and one full multi-row SDPA, while Rust still selects per token and runs SDPA per block. Applerum's absorbed decode avoids the local combined `kv_b_proj`, expanded K/V construction, and whole-history concatenation. Short-prefill Q4/Q6 already use sorted-RHS layouts, so another generic layout fix is not a credible universal remedy. The audit also caught stale dispatch text and incorrect comparison claims; those are corrected with this release.

Neutral-path inventory found no old Q8 diagnostic worth blindly combining. Exact but regressive compiled/packed decode, async prefill, shared-async, dense tiling, and forcing modes are removal candidates. Numerically rejected live-inner, occupancy, Q4-512 batch, fast SDPA, and DFlash chunk paths must not be combined. The only new short-prefill combination worth a bounded check is Q4 warm-1K prepare plus offset-all. Code cleanup will remove rejected paths first, preserve promoted kernels/fallbacks, and centralize dispatch policy.

Long-context research ranks an exact FP32 radix selector first. Current MLX argpartition routes to a full merge sort even for top-2048. A compatible replacement should select the cutoff with radix partitioning, stable-partition membership with lowest-index-first cutoff ties, and then run the existing 2048-element sort to recover the current ordered prefix. This avoids assuming that selected-set equality is enough. Sources include [MLX PR #4559](https://github.com/ml-explore/mlx/pull/4559), [oMLX DSA scoring](https://github.com/jundot/omlx/blob/5872dbca35ec1f74e64229e7c0caa9c8f33b6c2f/omlx/custom_kernels/sparse_index/csrc/dsa_indexer.cpp), and [MLX-LM indexed attention](https://github.com/ml-explore/mlx-lm/blob/ba37bdb78c9990b248a22a3b9994eb30722ace08/mlx_lm/kernels/sparse_attention.py). Indexed/online-softmax attention is a performance-ceiling diagnostic until its separate BF16 RoPE and stock PV rounding are preserved exactly.

## 35. Rejected-path cleanup and radix outcome

The retained-neutral inventory did not justify more combinations of old Q8 diagnostics. Removed paths now include compiled/packed/occupancy decode, live-inner execution, fused/whole expert variants, ordered-offset input, shared-async, Q4-512 batch forcing, two-launch down/combine, and dense tiling. Exact fallback controls and promoted kernels are unchanged. This removes 2,441 lines and makes the remaining dispatch map substantially smaller. The useful stock quantizer example was restored with stock-only timing after its custom variants were removed.

The exact radix experiment was valuable despite its performance rejection. One 256-thread Metal call selected the threshold and stable-partitioned the row; a sort of only the selected prefix restored current ordered IDs. Bitwise synthetic coverage included ties, signed zeros, NaN payloads, infinities, slices, and 16K histories, and real 4K output matched. However, 4K TTFT regressed and 16K was neutral-to-slower at 38.86 versus 38.41 s. The full-history native sort was not a sufficient target by itself, and the prototype was removed.

The next long-context work must therefore address the combined QK/score/attention path or redundant cache work, not only top-K complexity. Custom DSA scoring and oMLX-style exact gather+QK remain available references, but require per-operation BF16/FP32 parity and real Q6/Q8 hashes.

## 36. Q4 warm-1K composition win

The neutral-path inventory left one plausible new short-prefill cell: fused GDN preparation plus Q4 offset-all at warm 1K. Two ABBA rounds improve every pair, and final unforced defaults reach 759.2 tok/s / 1.35 s TTFT versus applerum's 750.9/1.36. This closes Q4 warm 1K after the separate prepare/offset campaigns were mixed.

The result is promoted only as a combined dispatch policy. No additive gain or independent promotion is inferred from the individual screens. Q4 now leads every measured warm-prefill size; cold 2K and long-context work remain separate.


## 37. Backend isolation and Q6 grouped-kernel boundary

A same-model, same-applerum-code ABBA comparison isolates MLX 0.32.2 from 0.32.5. The newer backend improves warm 512 by 7.6%/10.3% in two rounds but regresses cold single-chunk 2K in both. Shape-aware op profiles assign the warm gain almost entirely to grouped gate/up/down: 0.44 s with 0.32.2 versus 0.38 s with 0.32.5, while attention, routing, and LM head remain unchanged. This is stronger evidence than comparing Rust and Python totals across backends.

The obvious targeted remedy did not qualify. A separate native offset symbol using 0.32.5's stock block loader and expert scheduling preserves the real Q6 512 hash on pinned 0.32.2, but its two ABBA rounds reverse. A custom-JIT version cannot include the Steel headers through the runtime include path, so that route was removed rather than papered over with absolute host paths. Generated native changes were restored, the stock library rebuilt, and the final executable explicitly relinked; merely running Cargo after restoring native sources did not relink an unchanged Rust target.

Future backend work must stay cell-specific. The newer grouped scheduler is a warm-prefill candidate, not a cold or global improvement. Cross-seed no-regression remains mandatory after both the custom BM24 tiles and the native stock-derived kernel reversed across rounds. Raw evidence and exact values are in `docs/BENCHMARKS.md`.


## 38. Long-context decode targets DSA, not backend SDPA

A controlled Q8 4K applerum comparison gives 41.7 decode tok/s on both MLX 0.32.2 and 0.32.5. Unlike warm lower-bit grouped projections, this cell has no measured backend contribution. The corrected shape-separated Python profile puts absorbed SDPA at about 0.45 ms per layer call; the less intrusive Rust absorbed profile averages 0.49 ms. Total Rust DSA instead averages 2.79 ms per sparse layer and is the dominant MLA target. Fine-grained DSA phases are valid only after evaluating the layer input and upstream query dependencies; otherwise the first query evaluation incorrectly includes prior-layer work.

Removing expanded decode K/V is not automatically an optimization. The operation can remain lazy when absorbed attention never consumes it, and the retained state/capacity changes reversed across ABBA rounds. A fused ReLU/head-reduction kernel preserved focused indices and real hashes but collapsed on the second seed. A purported logical-length latent-history correction was unnecessary because the existing concatenation path does not pad latent history; the candidate still had a severe retained outlier. All three were removed; the source of the long-context bimodality remains unresolved and must not be attributed to the tested kernel without recurrence.

The retained profiling controls are `GIGA_PROFILE_DECODE_SKIP` and `GIGA_PROFILE_MLA{,_SKIP}`. Applerum's multiply-plus-axis-sum DSA reduction preserves real hashes and improves seed 0, but its seed-1 rounds reverse; a shapeless compiled version is worse in both rounds and retains severe tails. Both are rejected rather than promoted. Future work should reproduce the slow state with profiling off, then compare DSA and absorbed phases under matched warmup/layer-boundary conditions. A combined exact DSA scoring/attention implementation remains the relevant direction; isolated SDPA, reduction-graph, compilation, or backend replacement is not supported by these measurements.


## 39. Q6 warm-128 requalification

The previously host-sensitive Q6 BM16 offset path reproduces as a clean win on the current tree: two ABBA rounds on each of two seeds all improve, followed by two unforced defaults at 444.1 tok/s and 0.29 s TTFT. BM8 is slower at 432.9 and BM24 at 411.9, so this is a specific BM16/warm-128 result rather than a general offset-tile conclusion. The current evidence supersedes the old reversal only for this exact dispatch cell; warm 512 and cold 2K retain their separate rejections.

The promotion also demonstrates why flagged candidate timings are insufficient. The shape predicate alone left unforced throughput at 425.8 tok/s because gate/up had not entered the offset branch. Adding the corresponding sorted-RHS gate produced the expected 444.1 tok/s. Every future shape promotion should include an unforced dispatch assertion or profile before recording its number.


## 40. Q6 warm-512 tile requalification

Quiet-host requalification changes the disposition of warm Q6 512 BM24: both seeds now improve in both ABBA rounds, and final unforced defaults reach 680.8 tok/s / 0.75 s TTFT. This is a 1.0% improvement over the previous 674.0 core row and a displayed TTFT tie with applerum, but not a prefill lead over 681.5. BM24 remains restricted to this exact warm shape; the mixed cold-2K and earlier host-sensitive results are not erased.

The warm-128 offset winner does not benefit from more graph flags. Residual fusion is neutral at 444.3 versus 444.2 tok/s, compiled routing reaches 443.1, and their combination reaches 442.8. No combination is promoted. These results close those neutral combinations and leave the remaining small Q6 warm gaps to genuinely different expert or attention mechanisms.


## 41. Fused DSA score source and outcome

[oMLX's pinned DSA decode scan](https://github.com/jundot/omlx/blob/5872dbca35ec1f74e64229e7c0caa9c8f33b6c2f/omlx/custom_kernels/sparse_index/csrc/dsa_indexer.metal) is directly relevant: it caches a 32-head query in threadgroup memory, streams keys with vector loads, and fuses ReLU plus head weights. Gigapepyaka tested a 64-head/FP32-weight adaptation with explicit BF16 QK rounding and runtime history shape. It preserves focused selections and real Q8 output, but ABBA is neutral then negative. The implementation is removed rather than retained as another unstable option.

This narrows the long-context problem further: replacing QK/ReLU/reduction with a single straightforward scan is not enough on the M4 Pro. Future work needs a measurably better reduction/MMA schedule or must address runtime tails directly. A K-panel hoist is also explicitly rejected by oMLX because its threadgroup footprint hurts occupancy; it should not be presented as free bandwidth savings.

The same campaign rejects mapped convolution for warm Q6 512. Its initial 683.9 tok/s screen reverses to 663.4 versus 677.3 control in the second ABBA round. Existing direct and promoted cold-only mappings remain unchanged.


## 42. Wired memory resolves the qualified Q8 4K cell

After several DSA candidates reversed under unwired long-context execution, `GIGA_WIRED_LIMIT_GIB=48` produced a much larger and stable effect. Two ABBA rounds on each seed sustain 42.3–42.6 decode tok/s, versus slower and sometimes bimodal controls. Pooled seed-0 performance is 42.5 tok/s and 6.78 s TTFT, beating applerum's 41.6/9.80 with exact hashes. This closes Q8 4K decode and TTFT without changing model arithmetic.

The result supports runtime memory residency as the immediate target for remaining long-context outliers, but it does not prove the mechanism for every old tail or justify a global wired limit. The setting is still explicit and must be calibrated per 64+ GB host. Test 8K/16K separately and retain their existing results until matched wired campaigns qualify.


## 43. Wired Q8 8K stability

The wired-48 benefit transfers to 8K. Two rounds on each seed preserve exact output and keep wired decode within 41.0–41.6 tok/s, while unwired controls reach only 25.8–32.4 tok/s with much slower TTFT. Pooled seed-0 results are 14.91 s TTFT and 41.3 decode tok/s, beating applerum's 16.84/40.8. This replaces the previous 16.23 s historical row and resolves the documented 8K comparison with the explicit graph/KV/wired configuration.

The consistency across 4K and 8K strengthens the runtime-residency hypothesis for those workloads. It is not evidence that 16K or Q4/Q6 will improve by the same ratio. Each remaining cell still needs its own paired hash and throughput campaign.


## 44. Indexed-attention root cause and performance rejection

[MLX-LM's pinned indexed-attention implementation](https://github.com/ml-explore/mlx-lm/blob/ba37bdb78c9990b248a22a3b9994eb30722ace08/mlx_lm/kernels/sparse_attention.py) was initially misbound because the absorbed query arrived as `[32, 512]` while the kernel expected `[32, 1, 512]`. Its `q_shape[1]` query length therefore became 512 instead of 1, causing invalid addressing. Explicit singleton-axis reshapes resolve the real-width stock-SDPA comparison and preserve real Q4/Q8 hashes.

The corrected implementation is nevertheless slower on the M4 Pro: 37.0 versus 39.3 tok/s at Q8 16K and 50.4 versus 54.3–54.4 tok/s at Q4 8K. A WN=4 variant selected by an isolated kernel sweep is worse still at 35.5/48.1 tok/s, showing that isolated attention timing does not predict this model's end-to-end result. Both were removed after measurement, not left as diagnostics. Indexed attention is not the remedy for the two remaining gaps; a future attempt would need a materially different M4-specific online-softmax/PV schedule. Wired Q8 4K/8K results are independent and remain promoted.


## 45. Wired memory closes Q6 cold 2K; Q4 refresh is separate

Wired 48 GiB improves cold single-chunk Q6 2K from 653.2/658.1 to 692.2/693.6 tok/s on seed 0, with equivalent seed-1 wins and exact hashes. The published 692.9 tok/s / 2.96 s row beats applerum's 673.5/3.04. This extends the residency benefit beyond long-context decode to lower-bit cold prefill.

Q4 must not inherit that configuration: its wired means regress slightly in both seed-0 rounds. Instead, two current unforced seed-0 controls pool to 746.9 tok/s / 2.74 s and replace the older conservative 730.5/2.80 core row. This is a fresh-default benchmark refresh, not a code optimization or a wired-memory claim. All current cold-2K comparisons now lead, while Q6 warm 128/512 and long-context cells outside qualified Q8 4K/8K remain open.


## 46. Q6 16K stability resolved by the qualified wired graph

Two fresh Q6 16K processes per seed now produce tight TTFT/decode distributions with exact hashes. Pooled seed-0 performance is 36.71 s and 45.5 tok/s versus applerum's current 39.90 s and 43.0 tok/s. This closes both Q6 16K comparisons and removes the earlier 52.60 s/26.0 recheck as the current result.

No new kernel is involved. The result uses the existing opt-in applerum graph, BF16 split KV, 1024-token chunks, speculation off, and wired 48 GiB. Earlier long-context tails should not be attributed permanently to DSA arithmetic without repeating the workload under this qualified runtime configuration. Q4/Q8 16K still require their own current measurements.


## 47. Q4 16K closes under the wired graph

The stable wired-48 campaign also closes Q4 16K. Two runs per seed preserve exact hashes; pooled seed-0 TTFT/decode is 34.64 s and 51.0 tok/s versus applerum's 37.84 s and 44.3 tok/s. Peak memory is 25.57 GiB. This supersedes the old 42.75 s TTFT gap and 49.9 tok/s decode result.

The qualified runtime configuration, not a new lower-bit kernel, explains the current win. Q4/Q6 16K now both lead, while Q8 16K remains open. Its 40.67 s/18.5 tok/s historical wired row should not be generalized from these lower-bit results.


## 48. Q8 16K TTFT leads; decode is the last long-context gap

Quiet wired-48 Q8 16K runs produce 35.72 s TTFT and 39.3 decode tok/s on pooled seed 0, with stable exact hashes on both seeds. TTFT beats applerum's 37.92 s, but decode remains just behind 39.9. This replaces the historical 40.67 s/18.5 tok/s result.

Retrying weighted-sum DSA under the now-stable wired configuration does not close the gap: 37.23 s and 38.9 tok/s, so the candidate stays rejected. The remaining long-context work is specifically Q8 16K decode; Q8 4K/8K and Q4/Q6 16K already lead under their documented configurations. Indexed attention remains a correctness-blocked future native primitive, not a measured remedy.


## 49. Exact batched causal DSA top-K

The successful blocked-prefill variant is deliberately narrower than the removed DSA prototypes. It keeps each token's BF16 QK, ReLU/cast, FP32 head reduction, scale, causal prefix, and index ordering; only the top-K launch and boolean mask construction are batched per existing 256-query block. Focused tests compare all mask bits and final ordered IDs, and real Q4/Q6/Q8 hashes match. This avoids attributing a speedup to changed score arithmetic.

Under the stable wired graph, Q8 4K TTFT improves to 6.51 s, Q6 8K to 14.86 s with 48.5 decode tok/s, and Q4 4K to 6.16 s with 56.2 tok/s. Q6 4K TTFT is effectively tied but still 0.01 s behind at displayed precision; Q4 8K remains behind on TTFT and decode. Batched top-K is now the applerum-graph default with `GIGA_DSA_BATCH_TOPK=off` as the exact fallback.

The matched Q4 campaign also fills the previous 4K/8K coverage hole. Full-block QK, reduction-only, and combined batching all change real Q8 output despite passing miniature causal tests, so they are numerically rejected and removed. The exact score-arithmetic boundary must remain per token until a bitwise-compatible batched implementation exists. Increasing the qualified top-K block from 256 to 512 preserves hashes but reverses one Q6 and one Q4 pair, so 256 remains the default. Fresh Q6 4K defaults tie applerum's displayed 6.53 s TTFT and lead decode at 49.7 tok/s. Remaining strict wins are Q8 16K decode and Q4 8K TTFT/decode; Q6 warm 128/512 were subsequently closed by paired offset experts in 0.9.17.


## 50. Paired Q6 offset projections close warm 128/512

The final narrow Q6 prefill gaps were closed by changing expert scheduling rather than adding runtime flags. One paired Metal launch computes gate and up on the same expert-offset tile, shares the gathered activation tile and matrix fragments, and preserves independent arithmetic. Bitwise real-shape tests cover both promoted tile geometries. Every ABBA pair on both seeds improves; final defaults are 453.7/691.6 tok/s and 0.28/0.74 s TTFT, exceeding applerum's 447.1/681.5 and 0.29/0.75. `GIGA_MOE_Q6_PAIR=off` is the exact separate fallback.

This is a model-specific Metal improvement that does not bypass mlx-rs. Other Q6 shapes retain their existing paths. The same mechanism can be considered for Q4 only after a separate bitwise/performance campaign; no transfer is assumed.

Two side results remain negative: DFlash's 64.5% acceptance at Q8 16K still yields only 15.0 tok/s, and wired memory does not improve Q6 warm 128/512. Acceptance rate and isolated screening speed are not promotion evidence.


## 51. Workload-specific command buffering closes Q4 8K TTFT

`MLX_MAX_OPS_PER_BUFFER=80` improves every Q4 8K wired-graph TTFT pair on both seeds, pooling seed 0 to 13.90 s versus applerum's 14.05 s with exact hashes. Decode is 54.3 versus 55.4 tok/s and remains open. This is a scoped runtime configuration, not a global setting: Q8 16K decode regresses to 38.9 tok/s, and earlier short-context regressions remain valid.

A current applerum Q8 16K refresh pools to 37.02 s and 40.2 tok/s. Gigapepyaka's 35.72 s TTFT leads, while 39.3 tok/s decode is the last documented long-context gap. Wired 56 lowers decode to 36.8/35.8 tok/s, and DFlash is slower on both Q4 8K and Q8 16K despite about 64% acceptance. A custom paired latent/RoPE gather is bitwise-exact but neutral-to-slower and was removed.

These results narrow the remaining work to decode arithmetic/attention scheduling rather than prefill TTFT. The final opposite-direction command-buffer screens also fail: Q4 8K at 160 operations reaches 54.4 tok/s, and Q8 16K at 20 reaches 38.7 tok/s. A full-vocabulary validation skip is also insufficient at 54.6/38.9 tok/s, so fusing validation and argmax cannot close the gap even if validation were free. Reusing the Q4 small-batch kernels for M=1 decode also changes the real fixed64 hash and is slower, so that path is rejected rather than extended to 8K. NextN preserves both long-context outputs and achieves 96.9% acceptance, but reaches only 25.9/12.6 tok/s on Q4 8K/Q8 16K. Draft and verification cost dominate despite acceptance, so speculation is ruled out as a shortcut for these gaps. New decode-MoE profiling finds no slow stock expert operation to copy: Q4 8K grouped experts average 0.27 ms under synchronization, and applerum's differently bounded MoE attribution is not faster. The remaining work points back to attention/runtime execution rather than MoE or greedy selection. A specialized oMLX one-pass SDPA binding was corrected to launch all 32 head groups and passed real-width and real-model numerical checks, but it reached only 43.3/33.0 tok/s on Q4 8K/Q8 16K. It was removed. Neither that custom schedule nor MLX-LM indexed attention improves on the stock absorbed path. No universal applerum completion is claimed yet.


## 52. Backend revision is excluded for Q4 8K decode

Identical applerum Q4 8K execution on MLX 0.32.2 and 0.32.5 produces the same hash and approximately 54.8/54.7 tok/s, respectively. The current 0.32.5 reference is refreshed to 14.79 s TTFT and 54.7 decode tok/s. Backend selection therefore does not explain Gigapepyaka's narrow 54.3 tok/s decode gap, while its 13.90 s TTFT continues to lead.

The remaining comparisons are Q4 8K decode and Q8 16K decode. Custom indexed and one-pass attention, speculation, command-buffer variants, and validation removal have all failed to close them. Q8 16K's stock gate/up fallback is also slower at 39.1 versus 39.3 tok/s, so the promoted fusion remains enabled. No further backend-only claim is supported.


## 53. New decode audit and Q8 output-norm win

An independent source audit found three previously untested decode cells. The first completed candidate, Metal GDN output norm after recurrent decode, is quantization-specific: Q4 regresses in both ABBA rounds, while Q8 wins both. Final Q8 defaults are 46.7 decode/44.1 round-trip tok/s with the golden hash, and `GIGA_GDN_OUTNORM_DECODE=off` is the exact fallback. Q4/Q6 remain unchanged.

Q8 16K improves from 39.3 to 39.5 tok/s but remains behind applerum's current 40.2. Q4 8K is neutral at 54.3 versus 54.7. The remaining independent candidates are the exact T=1 post-convolution GDN prologue and sharing position-specific BF16 RoPE cosine/sine arrays across MLA layers. Both require separate exact-output and ABBA qualification; no composition is assumed from the output-norm result.


## 54. Shared RoPE closes Q4 8K; T=1 prologue is rejected

Sharing one position's BF16 cosine/sine arrays across eight MLA layers is numerically exact and improves every Q4 8K decode pair on both seeds. Final defaults reach 54.9 tok/s versus applerum's current 54.7, closing Q4 8K decode. Short Q4 fixed64 also reaches 63.5 decode/59.6 round-trip tok/s. Q8 remains 46.7/44.1, and Q8 16K remains open at 39.5 versus 40.2 tok/s. `GIGA_MLA_SHARED_ROPE=off` is the exact fallback; prefill and batched decode do not use the cache.

The other audit candidate, an exact T=1 post-convolution GDN prologue, changed both real Q4/Q8 fixed64 hashes and was reverted without long timing. Shapeless compilation of MLA's sigmoid/multiply/cast output segment also changed both hashes and was rejected without long timing. These are numerical failures, not performance evidence. Remaining work is specifically Q8 16K decode; no universal parity claim is made.


## 55. Q8 16K prefill chunking is metric-specific

A 2048-token prefill chunk preserves Q8 16K hashes and pools seed-0 TTFT to 34.94 s, ahead of applerum's current 37.02 s. Its decode is slower, so the 1024-chunk 39.5 tok/s result remains the decode row. Chunk 512 changes the output hash and is rejected. This is a benchmark configuration choice, not a new code default.

The sole remaining performance gap is Q8 16K decode at 39.5 versus 40.2 tok/s. No universal completion is claimed while that cell remains behind.


## 56. Post-prefill cleanup improves but does not close Q8 16K decode

Clearing MLX's cache after each prefill improves both Q8 16K decode pairs to 40.1/40.0 tok/s from 39.7 controls, with exact hashes and cache memory falling from 14.67 to 3.57 GiB. The current row is 40.0 tok/s versus applerum's 40.2, so the goal remains open. `GIGA_CLEAR_AFTER_PREFILL=on` is explicit rather than a global default.

Once-only cleanup is slower, while adding 2048-token chunks or command-buffer 80 does not exceed 40.0 tok/s. TTFT remains on its separate 34.94 s 2048-chunk configuration. The remaining work is a narrow decode gap after cache cleanup, not an unresolved large allocator effect.


## 57. Generation attribution and fused GDN prework close the last gap

`GIGA_PROFILE_GENERATION=1` separates ordinary decode forward construction/submission from candidate readback without adding another synchronization point. On the measured Q8 16K sample, the last 63 forward phases have 24.66 ms median and 24.97 ms mean, while readback has 0.002 ms median and mean. The first forward is a retained 42.32 ms outlier. Thus candidate readback is not the bottleneck; forward execution/submission accounts for effectively all steady-state decode time. Raw logs are `target/q8-16k-generation-profile.log` and `target/q8-16k-layer-profile.log`.

The synchronized two-step layer profile is attribution rather than an additive production budget. Excluding layer 0, whose timing also absorbs upstream work, per-layer medians are 0.86 ms for the other 23 GDN layers and 1.30 ms for the eight MLA layers. This new attribution justified rechecking the existing exact fused GDN prework under the now-stable wired/cache graph instead of reviving its contested short-context result unchanged.

Two fresh-process ABBA rounds on each seed improve every Q8 16K decode pair. Seed-0 control/candidate rates are 39.9/40.5 and 39.9/40.4 tok/s; seed 1 is 39.9/40.5 and 40.0/40.5. Pooled seed-0 throughput is **40.4 tok/s**, exceeding applerum's current 40.2, with the established seed-specific hashes unchanged. The configuration explicitly adds `GIGA_GDN_PREWORK=on` to wired 48 GiB, the applerum graph, BF16 split KV, post-prefill cleanup, 1024-token chunks, and disabled speculation. At that point the old short-context outliers still prevented a global default; this was a scoped opt-in promotion. Section 90's later 0.9.46 qualification supersedes that scope for affine Q4/Q8 while keeping Q6 opt-in. The separate TTFT row remains 34.94 s with 2048-token chunks.


## 58. Logical latent-history updates fix padding and improve Q8 16K

The op-for-op audit found that absorbed MLA derived the next latent/RoPE append position from physical array length. Once either array had been padded to its 256-row capacity, that length exceeded the logical attention length. Concatenating after the padding made subsequent logical slices include a zero row and omit the newest appended row. The new direct regression checks every latent and RoPE value through the 256/257/258 boundary with nonzero prefixes. It also uses BF16-representable fixture values so arithmetic rounding cannot masquerade as a state bug.

The corrected implementation uses `history_len` for logical positions, grows only when the logical length exceeds physical capacity, and writes the new rows with the same `slice_update` operation already used by expanded MLA histories. `latent_history` continues to expose exactly `0..history_len`. Computing both updates before assigning either field avoids a partially updated latent/RoPE pair on construction failure. No DSA or attention arithmetic changes.

A real Q8 16K run retains the established hash. Two fresh-process ABBA rounds then compare correct slice/concatenate and logical update implementations under the promoted prework/wired/cache configuration. Slice/concatenate reaches 40.4/40.4 tok/s; logical updates reach **42.5/42.5 tok/s**, with 36.72/35.69 s TTFT versus 37.60/35.40 s. The pooled **42.5 tok/s** result exceeds applerum's current 40.2 by 5.8%. Two seed-1 runs also reach 42.4/42.5 tok/s with their established hash. This is both a boundary correctness fix and a scheduling improvement, not evidence that physical padding was harmless. Raw reports are `target/q8-16k-latent-update/` and `target/q8-16k-latent-update-seed1/`.


## 59. Constant-cache candidates are exact but slower

Two launch-reduction hypotheses from the decode audit were tested independently on top of logical latent updates and fused GDN prework. Hoisting FP32 `exp(a_log)` and `dt_bias` conversions removes 72 constant operations per token across 24 GDN layers, and caching MLA's BF16 rank/attention scales removes another group of repeated scalar operations. Focused decay arithmetic is bitwise-equal, and both candidates preserve the real Q8 16K hash.

Neither graph reuse helps on this backend. GDN decay caching reaches 41.7/42.0 tok/s against 42.4/42.5 controls in two ABBA rounds. MLA scale caching reaches 42.4/42.4 against 42.4/42.5. All pairs retain their outputs, but the consistent non-improvement rejects promotion. These results show that removing small operations is not sufficient when reused arrays change command scheduling or memory residency; neither diagnostic remains in the source. Raw reports are `target/q8-16k-decay-cache/` and `target/q8-16k-scale-cache/`.


## 60. Packed MLA projections are exact but do not improve throughput

The projection-packing experiment initially failed its own dispatch audit: `indexer.weights_proj` is BF16, so asking the affine packer to include it returned `None` and the first ABBA campaign measured only unchanged execution. That campaign is discarded rather than treated as a packing result. Excluding the BF16 projection leaves two valid Q8 groups: same-input `q_a`/`kv_a`/`wk`/`gate` at 6,336 output rows, and `q_b`/`indexer.wq_b` at 14,336 rows. The corrected model reports `packed_decode=true` on every constructed MLA layer and 0.34 GiB additional active memory.

Both real outputs and the generic packed-row test are bitwise unchanged. However, two corrected Q8 16K ABBA rounds give 42.6/42.5 tok/s for packing versus 42.5/42.5 for separate projections: one small gain and one small regression. The candidate adds weight copies without a repeatable speedup and is removed. This is also a dispatch-validation case study: environment flags and source predicates alone did not prove execution. Raw diagnostics and reports are `target/q8-pack-dispatch-active.log` and `target/q8-16k-pack-active-abba/`.


## 61. Two-simdgroup recurrent decode is a scoped win

The newer local MLX-LM packed GDN reference uses `(32,2,1)` threadgroups for the same `(32,16,32)` T=1 grid. Gigapepyaka's shader has no threadgroup memory or cross-simdgroup communication; row addressing uses grid position and SIMD-lane index, so this launch-only change preserves arithmetic. A policy test covers T=1, the explicit fallback, and multi-token prefill.

Ordinary fixed64 is mixed: control/candidate means are 46.7/46.7 and 46.5/46.8 decode tok/s. Although the pooled candidate mean is slightly higher, one pair regresses, so no global default is justified. Under the qualified Q8 16K prework configuration, both pairs instead improve: 42.4→42.6 and 42.5→42.7 tok/s, pooling to **42.6 versus 42.4**. The established hash remains unchanged. Two additional seed-1 runs reach 42.5/42.6 tok/s with their established hash. Two-row recurrence is therefore enabled only when fused prework is active; `GIGA_GDN_RECURRENT_TG=1` retains the exact one-row fallback. Raw reports are `target/gdn-recurrent-tg2/`, `target/q8-16k-recurrent-tg2/`, and `target/q8-16k-recurrent-tg2-seed1/`.


## 62. Direct shared-expert fusion is short-decode only

The first ninth-slot implementation appended shared weights to the grouped routed tables. Although the direct nine-row arithmetic passed its focused test, the layout copied every routed gate/up row: approximately 23 GB across the model. A process sample captured prefill evaluation under a 62 GB physical footprint and severe memory-pressure stalls. Deferring copies into joint weight evaluation did not address the storage cost. That implementation was terminated and removed; its timings are not benchmark results.

The replacement adds separate shared Q8 weights/scales/biases to a distinct Metal kernel and writes a separate shared-hidden output. Routed arithmetic, byte strides, clipped SwiGLU, both down projections, FP32 routed reduction, and final addition remain unchanged. A real-shape test compares every routed and shared output bitwise against stock execution. Active memory is unchanged.

Two fixed64 ABBA rounds improve every decode and round-trip pair. Control/candidate decode means are 46.4/46.8 and 46.7/46.9 tok/s, pooling to **46.8 versus 46.6**; round trip pools to **44.2 versus 44.0** output tok/s with the golden hash. At Q8 16K the same candidate instead regresses both pairs: 42.0/42.0 versus 42.4/42.4 tok/s. It remains an explicit `GIGA_MOE_SHARED_SLOT=on` option for the short row and is off for long context. Raw reports are `target/moe-shared-direct-abba/` and `target/q8-16k-shared-direct/`; the rejected memory sample is `target/shared-slot.sample`.


## 63. Final absorbed-graph audit improves every long-context decode row

Two fresh processes per workload recheck the logical-history implementation on every documented absorbed model path. Q8 uses fused prework and two-simdgroup recurrence; Q4/Q6 retain their existing qualified configurations without those Q8-specific options. Direct shared-slot fusion is off for every long-context row.

| Workload | TTFT, two-run mean | Decode, two-run mean | Applerum decode |
|---|---:|---:|---:|
| Q8 4K | 6.63 s | **43.7 tok/s** | 41.6 tok/s |
| Q8 8K | 14.80 s | **43.3 tok/s** | 40.8 tok/s |
| Q4 16K | 36.07 s | **54.5 tok/s** | 44.3 tok/s |
| Q6 16K | 36.93 s | **49.0 tok/s** | 43.0 tok/s |

Every measured hash remains its established seed-0 value. The Q8 4K/8K and Q4/Q6 16K outputs are stable across both fresh processes, and every displayed TTFT/decode comparison leads applerum. These pooled refreshes replace the older current rows rather than selecting a best-of sample. Q8 16K remains separately qualified at 34.94 s TTFT and 42.6 decode tok/s under its metric-specific configurations. Raw reports are `target/final-absorbed-audit/`.


## 64. Theoretical bandwidth and compute utilization

This analysis does not change inference. It compares the released 0.9.28 measurements with theoretical M4 Pro limits. The reference host is confirmed as a 14-CPU/20-GPU M4 Pro with 64 GiB RAM. [Apple specifies 273 GB/s unified-memory bandwidth](https://www.apple.com/newsroom/2024/10/apple-introduces-m4-pro-and-m4-max/). For an illustrative compute roof, [the 20-core GPU has 2560 FP32 lanes at 1578 MHz](https://nanoreview.net/en/gpu-compare/apple-m4-pro-gpu-20-core-vs-apple-m4-max-gpu-40-core), giving approximately **8.08 TFLOP/s** when counting a fused multiply-add as two operations. Apple does not publish this as an official LLM compute rating.

The roofline formulas are:

```text
Active-weight bandwidth = decode tok/s × active linear GB/token
Bandwidth utilization = active-weight bandwidth / 273 GB/s
Active-linear compute = prefill tok/s × active linear GFLOP/token
Compute utilization = active-linear compute / 8.08 TFLOP/s
```

These are model-bandwidth/model-compute proxies, not hardware-counter readings. They omit activations, recurrent-state reads and writes, attention histories, temporary buffers, cache hits, dequantization, and dispatch. The [roofline method](https://paths.grasp.study/public-courses/7ec13302-b922-4da7-a2c1-eb4cc29be197/modules/eb7d6c40-20c0-46d4-b9b9-a9e888b254c3/lessons/8d40884c-1739-4cee-94ce-d122dfd108ce) is useful for distinguishing memory and compute regimes, but theoretical peaks are not expected sustained application throughput. Apple's own [MLX inference discussion](https://machinelearning.apple.com/research/exploring-llms-mlx-m5) likewise separates compute-bound prefill from memory-bandwidth-bound decode.

### Decode: parity with the best same-model MLX implementation

GigaChat Q8 uses the audited **3.64 GB** of active linear storage per token. The existing lower-bit audit gives approximately **1.93 GB Q4** and **2.78 GB Q6**. The reference is applerum MLX-LM on the identical checkpoint and fixed64 workload, except for the separate Qwen row.

| Workload | Active GB/token | Gigapepyaka | Best same-model MLX reference | Interpretation |
|---|---:|---:|---:|---|
| Q8 fixed64 | 3.64 | **186.3 GB/s / 68.2%** | applerum: 163.8 / 60.0% | Parity plus an 8.2-point lead |
| Q4 fixed64 | 1.93 | **141.8 GB/s / 51.9%** | applerum: 118.9 / 43.5% | Parity plus an 8.4-point lead |
| Q6 fixed64 | 2.78 | **155.1 GB/s / 56.8%** | applerum: 146.8 / 53.8% | Parity plus a 3.0-point lead |
| Q8 16K decode | 3.64, weights only | **155.1 GB/s / 56.8%** | applerum: 146.3 / 53.6% | Parity plus a 3.2-point lead; omits growing state traffic |
| Qwen4 MLX-VLM oQ4e fixed64 | GigaChat Q8: 3.64; Qwen: 2.91 | GigaChat Q8: **186.3 / 68.2%** | Qwen: 123.6 / 45.3% | GigaChat has higher weight-equivalent utilization, but different work per token |

There is no remaining same-model MLX bandwidth gap in the documented decode comparisons. Q4's lower percentage is not evidence that Q4 is less efficient per useful byte: dequantization, QMV geometry, and launch overhead consume time that the simple weight-byte proxy does not model. Conversely, long-context percentages would increase if recurrent and DSA/attention traffic were included, so they must not be compared directly with actual DRAM counters.

### Prefill: above applerum, with a remaining high-end reference gap

This table uses **6.73 GFLOP/token** for GigaChat and **6.643417 GFLOP/token** for Qwen4. Applerum is the same-model MLX control. Splash is deliberately shown separately: it is a custom Metal engine on Qwen4 Q8, not an MLX implementation. Percentages use the illustrative 8.08 TFLOP/s roof and exclude nonlinear, normalization, dequantization, and attention-history work.

| Prompt | Gigapepyaka Q8 | Applerum Q8 | Splash Qwen4 Q8, non-MLX | Result |
|---|---:|---:|---:|---|
| 128 | 3.80 TF/s / 47.0% | 2.82 / 34.9% | 2.34 / 29.0% | Gigapepyaka leads both effective-compute proxies |
| 512 | 5.24 TF/s / 64.9% | 4.52 / 55.9% | 4.36 / 54.0% | Gigapepyaka leads both and clears 60% |
| 1K | 5.38 TF/s / 66.6% | 4.56 / 56.5% | 5.11 / 63.3% | Gigapepyaka leads both and clears 60% |
| 2K | 5.08 TF/s / 62.9% | 4.55 / 56.3% | 6.72 / 83.2% | Above MLX parity; 24.4% below Splash effective compute |

The best overall prefill comparison is therefore mixed rather than a universal win. Gigapepyaka leads the best same-model MLX implementation at every size, clears the 60% proxy at warm 512/1K/2K, and leads Splash's effective-compute proxy at 128/512/1K. The remaining gap is 2K against Splash: 25.4% raw (754.9 versus 1011.9 tok/s) and 24.4% under active-linear normalization. At 1K Gigapepyaka now leads raw throughput by 3.8% (799.1 versus 769.6 tok/s) and effective compute by 4.4% (5.38 versus 5.11 TF/s).

### Host CPU utilization is not a bandwidth percentage

The 14-core CPU and GPU share the same theoretical 273 GB/s memory system, so there is no meaningful standalone “CPU bandwidth used” value from tok/s alone. CPU utilization requires process CPU time divided by wall time and core count; memory bandwidth requires hardware counters. Existing profiling does not provide either measurement.

Current Q8 16K generation instrumentation records **0.002 ms median candidate readback** versus **24.66 ms forward construction/submission**. Readback is therefore negligible, but the forward interval includes GPU execution and blocking and cannot be labeled CPU time. Historical instrumented prefill attributed about 0.99% of one 128-token run to host graph construction and about 1.9% of samples in one 1K run to work outside evaluation. Those are old phase-attribution results, not current whole-process CPU utilization.

For a real counter-based audit, use [Xcode's GPU memory-bandwidth counters](https://developer.apple.com/documentation/xcode/measuring-the-gpus-use-of-memory-bandwidth) or an equivalent Metal System Trace, plus external process user/system CPU time around a steady-state decode interval. Add a sustained STREAM-like memory test to calibrate achievable rather than datasheet bandwidth. Do not infer CPU utilization from `async_eval` timing or MLX active-memory bytes.

### Where the remaining gains can come from

- **Q4/Q6 decode:** improve packed-weight tile occupancy, staged dequantization, and exact quant-specific MMA/GEMV schedules. Q4's lower weight-equivalent percentage suggests more implementation headroom, but no specific gain is guaranteed by the roofline.
- **1K/2K prefill:** profile actual per-layer GPU time and expert padding, then improve shape-specific expert tiles, GDN/MLA scheduling, and command-buffer admission. The 2K gap needs better long-chunk execution, not only another small constant-cache or scalar-launch removal.
- **Long-context decode:** measure DSA scoring, top-K, latent gathers, absorbed SDPA, and recurrent-state traffic together. Active-weight-only percentages hide these growing costs. Prior custom attention/scoring failures mean a new implementation needs isolated counters and exact-output tests rather than re-enabling a rejected flag.
- **Host/runtime:** collect actual CPU time, GPU idle gaps, command counts, and memory counters in one trace. This will distinguish launch-bound work from true DRAM saturation and prevent incorrectly treating the remaining theoretical percentage as freely available throughput.

The negative results in sections 59–62 remain constraints: constant reuse, packed MLA projections, and direct shared-slot fusion at 16K did not provide universal gains. The bandwidth proxies identify where to measure next; they do not resurrect those candidates.


## 65. First utilization campaign: exact small wins, larger targets remain open

The lowest-utilization campaign starts with route sharing and a proposed Q8 offset pipeline. One expert-offset array is now shared by gate/up/down within each sorted chunk. Focused tests compare shared and independent offset execution bitwise at BM8/16/24/32 and diverse row/expert boundaries. This is a neutral code-path cleanup, not a claimed throughput promotion: one 128 pair is effectively tied and the other improves.

The proposed double-buffered/register-prefetch Q8 shader initially appeared faster, but the full GigaChat-shape test then exposed missing stage-synchronization barriers. All timings from that variant are discarded. Adding the required barriers makes every projection test bitwise-exact, but the corrected kernel regresses both accepted 128 pairs: 314.8/294.8 tok/s versus 326.9/323.5 controls in a host-slower campaign. The shader and its dispatch were removed. No 470.1 tok/s result is retained. The core Q8 128 row was **454.2 tok/s / 37.8%** in that campaign, refreshed to 458.9 tok/s / 38.2% in 0.9.36, rises to **532.3 tok/s / 44.3%** in 0.9.37 after the warm-128 MPP offset promotion, and **562.0 tok/s / 46.8%** in 0.9.38 after removing volatile shader temporaries.

The target of 720.3 tok/s remains **28.2% above** the current result. This is not a demonstrated hardware impossibility. At that target the whole prompt takes 177.69 ms; the measured 23.34 GB selected expert traffic would take 142.43 ms at 60% of theoretical bandwidth, leaving 35.26 ms for all other work. Low expert-row occupancy and stock dense projections are therefore implementation constraints that must be addressed together. A full Splash-style packed/staged pipeline and route-adaptive small-expert execution remain open; this failed offset-only pipeline does not establish their limits.

Q6 RPS=1 wins both fixed64 ABBA rounds: 56.3/56.2 versus 56.0/56.0 tok/s, with matching round-trip improvements and hashes. RPS=4 regresses in screening. The final unforced Q6 default is **55.8 decode / 52.0 round-trip tok/s**, or 56.8% weight-equivalent utilization; 60% still needs 58.9 tok/s. Q6 Metal output norm has one neutral and one negative pair and remains off. RPS=1 is the default only for Q6; Q4/Q8 retain RPS=2.

The 2K campaign was externally saturated, repeatedly rejected by the monitor, and reached its 30-minute limit without an accepted result; this is missing evidence, not a 2K performance rejection. The 80% target remains 960.4 tok/s. Raw reports are `target/util-q8-128-offsets/`, `target/util-q8-{128,512,1024,2048}-pipeline/`, `target/util-q8-128-pipeline-correct/`, `target/util-q6-rps-screen/`, `target/util-q6-rps1-abba/`, and `target/util-q6-outnorm-abba/`.

The quiet runner now derives process and external CPU from the latest of two `top` samples, with optional descendant-tree tracking and core-count normalization. Earlier cumulative `proc_pidinfo`, first-sample `top`, and percentage-unit conversions were incorrect. Campaign reports retain all samples and retry decisions. Host-specific thresholds were explicit: an initial 10% gate proved below the machine's persistent background level, and later campaigns used 20% or 30% mean limits with corresponding spike thresholds. No unrelated process was stopped. A later lower-bit 16K attempt was stopped after external work left only 146 MB unused with 54 GB wired; this motivated adding system-wide free-memory gating and critical-pressure retries to the runner.


## 66. Current warm-2K profile before staged-MoE work

A fresh accepted profile of the current 2048 single-chunk path records the warm run at 6.15 s under forced per-phase synchronization. Feedforward totals 4.47 s, attention/input/output phases total 1.52 s, and remaining norm/residual fields account for the rest. This is not an additive production budget: the measured TTFT is 6.17 s, the accepted attempt had 29.5% mean external CPU and a retained 41.8% maximum, and free memory reached 46% during execution. The output hash remains `3b5453e44aa0004defc35a2e1c4e544a6ab0d211aa1683dcb4cfc64ed54cac7d`.

The profile nevertheless confirms that feedforward is the dominant target, while recurrence-only work cannot supply the 2K 80% goal. The next experiment is a separate staged packed-weight MoE implementation with fixed-grid dispatch and stock fallbacks, not another offset tile or indirect-dispatch variant. Raw layer logs and contention samples are `target/util-q8-2k-current-profile.attempt4.log` and `target/util-q8-2k-current-profile-load.json`.


## 67. Rejected unified-cache and Q4 down specializations

A unified `[history,576]` latent/RoPE cache with one update and one selected-row gather passed logical-boundary and selected-order tests. Accepted Q8 16K candidates preserve the established hash but reach only 42.6/42.6 tok/s against a 42.6 separate-cache control. The final control was repeatedly contention-rejected and the campaign was stopped; there is no qualifying gain, so the unified implementation was removed rather than left as an unfinished option.

A direct Q4 down-QMV kernel targeted the aligned `[8,768]→[8,2560]` shape with native packed arithmetic and no fused epilogue. The first real-shape test caught missing per-slot activation addressing; after correcting it, every output is bitwise-equal to stock MLX. Real fixed64 hashes also match, but two accepted ABBA pairs regress from 62.5/62.2 to 62.0/61.6 tok/s. The candidate was removed. This is a measured performance rejection, not evidence that every full-output Q4 specialization is impossible.

Q8 16K RPS=1 has one exact accepted result at 42.7 tok/s versus a 42.6 control, but repeated external-load rejection prevented a useful second pair. It was stopped and RPS=2 remains default. None of these results changes a core benchmark row. Raw evidence is under `target/q8-16k-unified-latent/`, `target/util-q4-down-abba/`, and `target/q8-16k-rps1/`.


## 68. Staged-MoE result and architectural interpretation

The isolated staged-Q8 prototype used BM64/BN128 tiles, 16 simdgroups, 30 KiB of double-buffered threadgroup storage, and next-panel register loads without changing the existing row-major packed-weight representation. It matched stock MLX bitwise at both projection shapes, including 16,384 sorted rows and partial/empty experts. End-to-end warm 2K nevertheless regressed decisively: the accepted candidate reached **466.9 tok/s**, versus **660.0 tok/s** for its control, and another candidate showed the same direction before its contention retry. The campaign was stopped and the prototype removed. Register pressure, fixed-grid no-op tiles, and occupancy are plausible implementation causes, but no Metal occupancy counter was collected, so none is asserted as proven.

This closes the tested staged-offset implementation, not Splash's entire design. Splash's tiled weight-plane representation and selective dense scheduling remain untried; copying only the staging loop did not transfer its utilization. A future attempt needs a replacement (not duplicate) tiled weight layout and isolated Metal occupancy/bandwidth traces before another end-to-end campaign.

### Why 60% is not yet reached everywhere

- **128-token warm prefill:** the model activates only eight of 192 experts per token, leaving an average of 5.33 rows per expert. This creates poor tile utilization and prevents large-M amortization. It is an LLM/MoE structural constraint, but the measured selected-bank traffic does not prove a hardware ceiling. Reaching 60% still requires route-adaptive small-expert execution and faster dense Q8 projections.
- **Q4 decode:** fewer weight bytes do not remove packed decoding, activation scaling, QMV dispatch, or reduction work. The exact direct down kernel was slower, and earlier gate/up fusion changed real output. The current implementation—not a physical bandwidth law—keeps Q4 below 60% in this proxy.
- **Long-context decode:** the weight-only proxy excludes recurrent-state reads/writes, DSA scoring/selection, gathers, and absorbed attention. Its percentage therefore cannot be interpreted as total DRAM utilization. Current profiles identify those additional software paths, but no hardware impossibility has been established.
- **2K prefill:** the current path is feedforward-dominated under synchronized profiling, but the tested staged kernel was much slower. The 80% target requires a different packed layout and selective dense/attention implementation; the failed prototype does not prove 80% unattainable.

No universal architectural impossibility is claimed. What the experiments establish is that the remaining gaps require materially different kernels and layouts, while small cache/launch changes and the two tested staging approaches do not close them. Section 69 records the attempted Metal measurements and the current toolchain's unsupported counters; neither a traced busy fraction nor a hardware ceiling is inferred.

## 69. Metal 2K measurements and counter availability

A current-engine Q8 trace at `adc14df` used the deterministic 2048-token seed-zero prompt, one 2048-token chunk, one warmup, one measured token, and no speculation. Both passes retain SHA-256 `3b5453e44aa0004defc35a2e1c4e544a6ab0d211aa1683dcb4cfc64ed54cac7d`. The host is the reference M4 Pro/64 GiB running macOS 27.0 with Instruments 27.2. This was a diagnostic capture, not a new performance row.

The stock **Metal System Trace** template has `Counter Set: null` and `Shader Timeline: Disabled`. Its complete cold command window is bounded at relative timestamps 14,597,656,666–55,572,075,791 ns. The benchmark emits no Metal signposts, so these are command-boundary estimates based on model-load and inter-run gaps, not exact function markers. The later warm pass is incomplete because recording stopped after 60 seconds. Only the complete cold window is summarized:

| Traced cold-window measure | Value |
|---|---:|
| Compute commands | 1,525 |
| First-to-last command span | 40.97 s |
| Union of command intervals | 3.54 s |
| Unioned command busy fraction | 8.6% |
| Command duration median / p95 / max | 1.25 / 7.71 / 15.57 ms |
| CPU-to-GPU latency median / p95 / max | 191.08 ms / 3.92 s / 4.34 s |

The warm fragment contains 576 commands and ends at the recording limit; it has no reported warm busy fraction. A separate 90-second attempt was killed before producing a result and is excluded. Its old load report used zero-valued first-sample process attribution and cannot establish external contention. The first valid capture's measured warm TTFT inflated to 9.10 s versus the normal 2.71 s row. Consequently, the 8.6% cold busy fraction is not production GPU utilization, and no whole-trace idle percentage is quoted. The trace can establish event ordering and diagnostic command durations, but cannot assign normal runtime host stalls or prove a physical ceiling.

The counter-definition table contains only **RT Unit Active**, a ray-tracing percentage. Streaming all 15,347,497 values found every sample equal to zero. There are no GPU read/write-bandwidth, ALU-utilization, compute-occupancy, or register-residency samples. A local template configured for **Performance Limiters** was recognized by Instruments, but a short capture failed with `GPU Service reported error: Selected counter profile is not supported on target device` and exported no counter definitions. Direct inspection through `MTLCreateSystemDefaultDevice().counterSets` independently reports only `timestamp`, containing `GPUTimestamp`; programmatic sampling cannot supply the missing statistics on this host. This follows Apple's required [recording-options configuration](https://developer.apple.com/documentation/xcode/analyzing-the-performance-of-your-metal-app); the setting was enabled, but this device/toolchain rejected it. Apple's [bandwidth documentation](https://developer.apple.com/documentation/xcode/measuring-the-gpus-use-of-memory-bandwidth) therefore remains a procedure for a supported capture, not evidence that this trace contains bandwidth.

The default trace records 212 compiled Giga shaders but no shader-timeline intervals, and encoder labels remain generic `Compute Command 0`. It cannot assign command time to a named kernel. It does contain 103 compiler spill events: 39 report 4,352 bytes and 64 report 16 bytes. These are static per-encoder compiler reports, not measured runtime spill traffic; without a named dispatch mapping they do not prove that a particular MoE kernel caused the staged regression.

### Accepted Shader Timeline capture

A local **Shader Timeline** template passes a short capture without the counter-profile error. The final full-model capture launched PID 77103, exited normally, preserved both output hashes, and ended recording at target exit rather than a time limit. The corrected two-sample monitor accepted it: mean/max external CPU was 22.4%/38.5%, below the 30%/40% thresholds, with no retry reasons. Neither cold nor warm window contains any non-target compute command. Traced warm TTFT is 9.88 s, still far above the normal 2.71 s row.

The complete command windows are estimated at 14,947,540,875–23,136,115,291 ns for cold and 23,236,191,583–33,020,198,583 ns for warm. The warm span agrees with its traced TTFT within command-boundary precision. These remain diagnostic intervals:

| Measure | Cold | Warm |
|---|---:|---:|
| Compute commands | 1,246 | 1,037 |
| First-to-last command span | 8.19 s | 9.78 s |
| Union of command intervals | 3.28 s | 2.72 s |
| Unioned command busy fraction | 40.1% | 27.7% |
| CPU-to-GPU latency median | 177.04 ms | 168.63 ms |
| Sum of named shader durations | 1.78 s | 1.68 s |
| Non-target compute commands | 0 | 0 |

Named shader durations are not a complete wall-time budget: their sum is below unioned command time. After merging arbitrary pipeline-instance suffixes, the largest 2K families are:

| Shader family | Cold named time / intervals | Warm named time / intervals |
|---|---:|---:|
| Stock affine Q8 `affine_qmm_t` | 580.84 ms / 290 | 609.17 ms / 272 |
| Custom sorted BM64, 2560→768 | 501.42 ms / 207 | Not selected |
| Custom sorted BM64, 768→2560 | 254.66 ms / 98 | Not selected |
| Custom offset BM24, 2560→768 | Not selected | 517.36 ms / 182 |
| Custom offset BM24, 768→2560 | Not selected | 252.92 ms / 93 |
| Custom C=8 GDN recurrence | 86.00 ms / 31 | 37.19 ms / 17 |

The two warm BM24 shapes total **770.28 ms**. Together with stock affine QMM, they are the measured named targets for a future replacement-layout probe; a GDN-only change cannot supply the 80% model-compute target. This supports the earlier feedforward attribution with named GPU evidence, but still does not measure DRAM bytes, compute occupancy, or achievable silicon limits.

The complete shader trace has 134 compiler spill events: 48 report 4,352 bytes and 86 report 16 bytes. An encoder/timestamp join finds 15 4,352-byte events whose intervals contain only GDN output norm, but most intervals contain multiple shaders. These remain static compiler reports, not runtime spill traffic or proof that spilling causes a hot kernel's duration.

Two earlier shader captures are not accepted evidence: one's monitor used invalid first-sample process attribution, and the corrected retry observed two external-CPU spikes. The accepted final capture supersedes their absolute timings. Future replacement-layout work should construct exact isolated probes for the named projection families, then requalify normal end-to-end performance through `quiet_run.py`. No inference behavior or benchmark target changed during this measurement campaign.


## 70. GigaChat/DFlash refresh, persistent drafts, and memory ceiling

The 2026-12-17 audit found no newer official GigaChat4-37B inference code, weights, NextN recipe, or GigaChat-specific applerum implementation. Official 37B remains at [`1b4ca59`](https://huggingface.co/ai-sage/GigaChat4-37B-A4B/commit/1b4ca599016ae8171b67e288811146219c93eea7), the GigaChat applerum backport at [`1df9ea5`](https://github.com/motsognirr/applerum/commit/1df9ea5fca6b180fb105f1680c5765d7579ec6e4), and oMLX's GigaChat DFlash PR #5917 at `78570b6`. The later applerum fused kernels are explicitly Qwen3.5/3.6-only. MLX-LM main still has no `gigachat4` module.

The current [official deployment README](https://github.com/salute-developers/gigachat4/blob/main/README.md) points to SGLang `ff142897`, vLLM `c0c9083`, and llama.cpp PR #32767. Those integrations confirm three-step recurrent MTP and four-position target verification; their optimized execution paths are CUDA-oriented and do not supply a new Apple Metal backend.

Transferable generic DFlash work did change:

- oMLX [#6260](https://github.com/jundot/omlx/pull/6260) adds Q4/group-64 draft projections and adaptive draft-vocabulary ranges; [#6317](https://github.com/jundot/omlx/pull/6317), [#6329](https://github.com/jundot/omlx/pull/6329), and [#6394](https://github.com/jundot/omlx/pull/6394) add confidence/cost-based verification depth. SGLang [#55374](https://github.com/sgl-project/sglang/pull/55374) independently supports a restricted draft token map. These are other-model results, not GigaChat/M4 performance evidence.
- Splash's current [`DFlashDraft.cpp`](https://github.com/incoai/splash/blob/main/runtime/model/DFlashDraft.cpp) commits retained feature rows into persistent per-layer KV rings, fuses draft projections, and keeps a bounded context window. Its [`f2fcab8`](https://github.com/incoai/splash/commit/f2fcab8ab4862430767aebe7b8c69a51650894c1) update additionally runs the next draft's layers as a GPU tail while the host consumes the current verification result. That overlap needs device-side accepted-token/state selection; the current Rust host-synchronous verifier cannot reuse it directly.
- GigaChat's native NextN layer is the useful alternative to another generic EAGLE head. The official recipe is three recurrent NextN proposals followed by four-row verification. Recurrent NextN and DFlash/DMTP combinations are useful only after verification has a net benefit; acceptance alone is not the objective.

### Why the current speculative ceiling is architectural

Fixed64 DFlash performs 32 draft calls and 63 sequential target evaluations to emit 64 tokens. Ordinary decoding also performs 63 target steps. Sequential early rejection therefore saves no target pass, adds draft work, and loses ordinary one-step-ahead overlap. NextN has the same issue despite 56.1% acceptance. Long-context results reinforce this: 64.5% DFlash acceptance at Q8 16K still reaches only 15.0 tok/s, and 96.9% NextN acceptance does not create a win.

The next real milestone is exact M=2 transactional verification with per-layer accepted-prefix state tapes, followed by M=4/M=8 only when their expert-union cost is favorable. Generic prefill chunks are not an exact substitute: they change GDN/reduction numerics and the fixed64 hash. The verifier must initially match two sequential M=1 calls bitwise, then share expert-weight reads without changing per-row accumulation or BF16 rounding. MLA/GDN state at the accepted prefix must commit directly rather than replaying a partially accepted block.

A rough active-weight roof remains 273/3.64 = **75.0 tok/s** for one ordinary Q8 token before recurrent/attention/state traffic, not an attainable guarantee. Ideal two-row weight reuse can approach two emitted tokens per comparable target call only with high acceptance and low rejected-row waste; expert union, dense projections, attention, draft work, and synchronization lower that ceiling. Splash's 133.8 tok/s Qwen result uses different content, model, draft quantization, persistent state, and multi-row verification, so it is not a GigaChat ceiling estimate. No new hardware limit is claimed.

### Memory findings and current disposition

The strict loader has no hidden second full Q8 allocation. Conditional NextN loading removes **1.07 GiB** from ordinary and DFlash execution. In NextN mode, byte comparison of the actual checkpoint confirms that its embedding and shared head weight/scales/biases equal the target tensors. Aliasing those handles avoids another **0.94 GiB**, leaving **0.13 GiB** of unique NextN weights. Measured Q8 post-load active memory is **37.40 GiB** ordinary and **37.52 GiB** with NextN, versus the previous **38.46 GiB** baseline. A separate accepted 2K check retains its exact hash and lowers peak from **40.80 to 39.99 GiB**; its host-slow TTFT is not a performance row. The ordinary golden hash and NextN's 41 blocks/23 accepted tokens are unchanged.

DFlash's redundant retained projected-context array is removed; it was invalidated after every committed position and duplicated 5 KiB per context token. The opt-in Q4 draft reduces persistent memory by approximately **0.88 GiB** on the local checkpoint and preserves the fixed64 golden output. It leaves selector codebooks and projections whose 16-column inputs cannot use 64-element groups in BF16. Draft quantization may change proposals and acceptance. The accepted adaptive campaign retains output and acceptance but lowers Q4's mean decode from 34.6 to 34.0 tok/s despite a higher median; all four recurrence attempts were contention-rejected. BF16 therefore remains the default, with Q4 available as a memory-saving opt-in rather than a no-regression default.

The opt-in expanded DFlash KV cache preserves the golden output and identical fixed64 acceptance, but short-context draft cost does not improve. Its storage is 100 KiB per committed token across five layers, excluding concatenation scratch: 200 MiB at 2K and 1.56 GiB at 16K. It therefore remains off by default; long-context qualification needs capacity-based or ring storage rather than accepting unbounded growth. Removing the old projected-context copy saves a separate 10 MiB at 2K or 80 MiB at 16K during generation.

The largest remaining speculative-memory redesign is transactional state storage: seven accepted proposals can retain nine full target states. GDN-only checkpoints plus MLA logical truncation could save an estimated **2.21 GiB** at 2K and **17.72 GiB** at 16K in the full-acceptance case. This requires rejected-suffix, clone-isolation, capacity-boundary, and exact-output tests. Q6 can also retain only FP32 router weights instead of both BF16 and FP32 copies, saving 29.06 MiB without changing routing arithmetic. Neither redesign is included in the current memory promotion yet.


## 71. Exact two-row NextN verification and weight sharing

The first small-M implementation targets NextN rather than generic DFlash chunks. `GIGA_NEXTN_VERIFY=pair` advances anchor and proposal states through each layer. Proposal attention starts from the anchor's updated state at that layer; this detail is required for both recurrent and MLA histories. Immediate rejection commits the anchor state, while acceptance commits the proposal state. No accepted-prefix target rebuild occurs. Final hidden rows, every GDN/MLA state, output IDs, and 41 blocks/23 accepted proposals match sequential execution. Generic tests also cover rejection, acceptance, and injected-failure rollback.

The accepted oracle campaign used two warmups and three samples per process in off/pair/pair/off order. Its accepted third attempt has 28.4% mean external CPU and no retry reasons. Sequential/pair decode means are **30.4/28.7 tok/s**, and round-trip output is **29.1/27.6 tok/s**. Thus the unoptimized oracle is 5.4% slower in decode and remains opt-in. Pair mode evaluates 82 target positions instead of 64 because it computes the proposal row even when rejection makes it unusable. This is deliberate oracle behavior, not a claim of work reduction. Raw reports are `target/nextn-pair-oracle-*.json` and `target/nextn-pair-oracle-abba-load.json`.

`GIGA_MOE_M2=on` adds Q8-only weight sharing for routed gate/up/down projections. An anchor expert block also computes its matching proposal row; proposal-only blocks skip duplicates. Gate/up and down use the same QMV accumulation order as the existing M=1 source, with independent activations, accumulators, BF16 output rounding, route weights, and shared-expert calls. Real-shape tests cover common and proposal-only experts and match separate stock MLX rows bitwise. The complete real NextN fixture also passes with the optimized kernels enabled. Other quantizations and ordinary decode do not use this path.

This mechanism addresses only routed weight traffic. It does not fuse dense GDN/MLA projections, the shared expert, LM heads, draft execution, or attention state updates. Expert union determines its benefit: disjoint routes still require sixteen expert banks, while identical routes require eight. A full NextN win must also recover draft cost and the loss of ordinary one-step-ahead overlap. All four full-kernel campaigns were contention-rejected, so no performance direction is claimed from them. Independent `GIGA_MOE_M2=gate-up` and `down` stages test whether one projection family accounts for the overhead. All four split-stage campaigns were likewise contention-rejected. A resumed third attempt was accepted: off/full/gate-up/down decode means are 27.4/26.6/26.6/27.7 tok/s. Down-only improves the mean by 1.1% but lowers the median from 28.3 to 27.7 tok/s, so no stage qualifies. Recurrent three-step NextN and DFlash M=4/M=8 remain unjustified until an optimized M=2 campaign demonstrates a repeatable benefit.


## 72. Fused DFlash dynamic convolution

The composed DFlash dynamic-convolution path materializes grouped views, a shifted prefix, coefficient tensors, two products, and their sum for every layer and proposal. `GIGA_DFLASH_CONV=metal` replaces that graph with one thread per output element, adapted from oMLX's Apache-2.0 kernel. It computes `T(base + delta)`, `T(k*x)`, and `T(acc + product)` in the same BF16 order as the original MLX operations and uses zero history at the first position. Both tap sides and grouped shapes have bitwise synthetic comparisons against the composed fallback. The local ABI supplies one already-selected dynamic side, unlike oMLX's two-side tensor; the Metal indexing uses that local layout and is also checked by the real fixed64 fixture.

This is a draft-dispatch/temporary-memory candidate, not target verification or an acceptance improvement. It composes with BF16/Q4 draft weights and persistent KV history independently. The original graph remains the default. All three completed timing attempts were contention-rejected, and the fourth remained queued behind sustained external CPU saturation before its monitor was stopped. A later first-round attempt was accepted with a 3.0% mean decode gain and a smaller median gain, but all four reverse-order attempts were rejected. Thus the improvement is not repeatable and the original graph remains default.


## 73. Resumed upstream and qualification audit

The resumed upstream check still finds GigaChat4's SGLang model at `7f00b8e`, applerum's backport at `1df9ea5`, and oMLX's latest DFlash change at `aa5444e` (a draft-window depth-probe fix). No newer GigaChat-specific optimization or draft artifact is available.

Splash has newer prefill and serving work: `3535c57` sizes contended prefill units, `dbdc9fe` adds measured-cost request/prefill scheduling, and `5ec5eb7` changes sliding-window cache reclamation. These changes touch `DFlashDraft.cpp`, but their primary mechanisms are cohort scheduling, shared attention work, and cache policy—not a new single-request GigaChat NTP verifier or memory layout. They remain references for the later cohort milestone and do not replace the exact M=2 qualification.


## 74. Bounded persistent DFlash KV window

The unbounded expanded-KV experiment was not viable at 16K on the 64 GB host: persistent K/V alone requires 1.56 GiB, and the candidate run drove free pages nearly to zero and swapped before its monitor was stopped. No throughput from that run is used.

`GIGA_DFLASH_KV_CACHE=window` instead retains only the latest 2048 committed positions, or 200 MiB across five layers. On the first proposal it projects only that window, not the whole context. Later proposals project newly committed rows and drop the same number of old rows; RoPE positions remain absolute. Concatenation still copies the bounded window, so this is not yet a preallocated ring, but it removes the unbounded allocation and most long-history projection work.

A real 2049-token DFlash generation matches ordinary output exactly and exercises the first dropped position. Full fixed64 behavior is unchanged, while long-context proposals and acceptance may differ because the draft sees a bounded window. Full-target greedy verification must therefore check final output independently, not assume identical acceptance. The first 16K attempt is promising but rejected for contention: off/window draft time is 2.99/0.36 s and decode is 9.7/21.0 tok/s, with the same hash and 49 accepted tokens. A clean paired campaign is required before enabling the window beyond 2048 tokens.


## 75. ZMLX source audit

ZMLX at [`d8cd0d88`](https://github.com/Hmbown/ZMLX/commit/d8cd0d88d4299ca6821d706f9d5b4a3520d688f5) has no NextN/DFlash scheduler or transactional verifier. Its fused GDN and gate/up work does not exceed the existing local implementations, and its lossy SKV/PCA path is not appropriate for exact output.

The strongest transferable mechanism is exact latent/RoPE DFlash storage, illustrated by ZMLX's [`SKVMLALatentCacheRuntime`](https://github.com/Hmbown/ZMLX/blob/d8cd0d88d4299ca6821d706f9d5b4a3520d688f5/src/zmlx/kvtc/skv_mla.py) and absorbed-attention implementation. Store normalized 512-wide latent plus 64-wide RoPE per draft layer instead of expanded per-head K/V. This is 5.625 KiB/token across five layers, 17.8 times smaller than the expanded cache: 11.25 MiB at 2048 and 90 MiB at 16K. An initial latent mode can keep existing `kv_b_proj` expansion and attention arithmetic; a separately gated absorbed mode can split `kv_b_proj`, attend in latent space, and avoid historical expansion. Absorbed association/reduction changes can alter proposals and acceptance even when final target correction is exact, so both modes require independent measurement. ZMLX's lossy payload is not required or proposed.

A second smaller candidate is ZMLX's FP32 no-FMA routed combine. One Metal dispatch can evaluate eight products and sums in route order for each M=1/M=2 row, eliminating the FP32 product temporary while preserving the final BF16 cast. It may reduce dispatch overhead but does not address dominant expert-weight traffic. Existing local M=1 gate/up fusion and M=2 weight sharing already cover ZMLX's other relevant MoE ideas. Its documentation also reinforces the local rule that fused norm/recurrent reductions require real-output checks, not just faster isolated kernels. These layouts are now implemented as opt-ins with exact 2049 coverage; the head-major absorbed projection matches the target MLA's per-head layout, and its extra split weights are constructed only for absorbed mode. Their speed and acceptance remain under qualification. Two rejected 16K screens nevertheless repeat the same ordering: absorbed leads expanded-window and latent, while all three substantially beat cache-off. The follow-up broadcast removal preserves the 2049 output and is intended to lower absorbed temporary memory, not change arithmetic. Four optimized off/absorbed campaigns were all contention-rejected, and four resumed attempts met the same limitation. Representative results remain roughly 11–13 tok/s for cache-off versus 25–27 tok/s for absorbed, with identical output and acceptance. This is repeatable screening evidence, not an accepted no-regression campaign, so no layout becomes default.


## 76. Accepted absorbed promotion

The 8K qualification resolves the earlier measurement blocker. Two accepted fresh-process campaigns improve mean and median decode by 53.3% and 51.8%, from 18.97/18.93 to 29.10/28.75 tok/s, while lowering peak memory from 41.66 to 41.46 GiB. Draft time falls from 1.33 to 0.18 s, with the same output hash. Accepted proposals are 53 versus 49, so acceptance is not assumed identical.

Above 2048 tokens, `auto` now selects absorbed latent attention. Below that boundary the original full-context recompute remains unchanged, as do ordinary inference and all core performance tables. The split 80 MiB weight layout is created only on first absorbed use, and `off` provides the original fallback. This promotion does not certify universal numerical equivalence or make the earlier rejected M=2, fused-convolution, or Q4-draft candidates defaults. An unforced 16K run confirms the automatic path at 27.4 tok/s with 0.20 s draft time, 43.55 GiB peak memory, and the established output hash.

## 77. MPP Q8 MoE qualification and dense opt-in

MetalPerformancePrimitives `matmul2d` now executes the MoE offset gate/up/down projections for warm 512 and 1024-token chunks after a layer has completed an earlier prefill. The kernel stages BF16 dequantized weights in double-buffered per-simdgroup threadgroup storage, overlaps register prefetch, clamps partial expert-row input windows, shares chunk expert offsets across gate/up/down, and adaptively selects 8/16/24/32-row inner tiles. The compiled Metal kernel object is retained thread-locally. Boundary, sparse-expert, row-tail, shared-offset, all tested tile/SGS combinations, and real 65-expert shapes match stock MLX bitwise.

Two independent fresh-process ABBA rounds at 512 improve pooled warm prefill from 705.1/705.3 to **778.2/778.0 tok/s** mean/median (**+10.4%**), with TTFT 0.726 to 0.658 s and the exact `b3e0...` hash. At 1024 the two rounds improve 698.4/698.0 to **745.4/744.3 tok/s** (**+6.7%**), TTFT 1.467 to 1.374 s, and exact `cec7...` hash. Every candidate process mean beats every control process mean at both sizes. The final unforced refresh confirms the new defaults with pooled means **780.6/750.4 tok/s** at 512/1024, plus 458.9 at 128 and 765.3 at 2048 on unchanged paths; all hashes match and warm TTFT is 0.28/0.66/1.36/2.68 s. The warm-128 row was later superseded by the 0.9.37 MPP promotion at 532.3 tok/s and 0.24 s (section 78), then raised by 0.9.38 to 562.0 tok/s and 0.23 s (section 80).

Forced MPP does not justify changing cold defaults: cold 512 is 189.4 control versus 191.1 MPP tok/s, mixed by round; cold 1024 is 323.4 versus 291.7 after retaining a 188.8 tok/s / 5.424 s external-spike sample, otherwise neutral. Default remains cold-off.

Warm 2048 MPP has a real clean-run win of about 5.3%: clean candidate process means are 792.0/794.4/800.0/785.2 tok/s versus 757.3/749.6/752.5/752.8 controls, same `3b545...` hash, TTFT 2.56–2.61 versus 2.70–2.73 s. It is not promoted because recurring severe within-process tails remain even in accepted low-external-load runs: 632.7 tok/s mean with 568.6/367.1 samples, a 584.2 screen sample, and a 662.8 process declining to 469.9 that later reran clean at 800.0. The strict outlier-inclusive paired no-regression contract is therefore unmet. Warm 2048 retains the BM24 offset path; `GIGA_MOE_Q8_MPP=1` remains available for diagnosis.

A separate opt-in dense affine-Q8 MPP projection (`GIGA_MPP_Q8=on`) uses the same staged-dequantization approach with shape gating at rows >= max(tile_rows, 512) and large projections, thread-local kernel caching, and a stock `forward_stock` fallback inside compiled graphs. Focused tests match stock `affine_qmm_t` bitwise for tested grids >=512 tiles and cover tail and batched shapes. Single real opt-in runs preserve the 1024 and 2048 hashes (751.2 tok/s at 1K; 492.8 tok/s at 2K) but are not paired qualification evidence, so default remains stock. The accepted isolated probe shows 1–4% gains on large gdn_in_qkvz/mlp/mla projections, mixed/regressing `mla_q_a` at M=1024, neutral `mla_kv_b` at M=512, and regressing N=768 shared gate (excluded by gating). These are kernel diagnostics, not end-to-end claims; raw logs are `target/mpp-dense-research/`.

A full ABBA end-to-end screen (one round, two fresh processes per arm, seven warmups and five samples, all load reports accepted at 5.0–11.6% mean external CPU) does not qualify dense MPP for promotion. At 512 defaults measure 778.4/779.9 tok/s (pooled 779.2) versus 780.8/784.1 MPP (pooled 782.5), only +0.4% with both candidates slightly above both controls and matching `b3e0...` hash. At 1024 defaults measure 753.6/744.8 (pooled 749.2) versus 750.8/754.2 MPP (pooled 752.5); the +0.4% pooled change is mixed by pair (default-a 753.6 > mpp-b 750.8, but mpp-b2 754.2 > default-a2 744.8) with matching `cec7...` hash. At 2048 MPP regresses: defaults 763.1/739.6 (pooled 751.3) versus 746.4/744.7 MPP (pooled 745.6), matching `3b545...` hash. Dense MPP therefore remains opt-in with stock default. Raw reports are `target/mpp-dense-research/e2e-{512,1024,2048}/r1-*`.

The 60% warm-prefill proxy target of 720.3 tok/s is cleared at 512 and 1024 (65.0% and 62.5% of the illustrative 8.08 TFLOP/s roof), and 2K is 63.7%. Q8 128 improves to 44.3% / 532.3 tok/s with the 0.9.37 MPP offset promotion (section 78) and further to 46.8% / 562.0 tok/s with the 0.9.38 volatile removal (section 80), but remains below 60% because its 5.33 average rows/expert still limits tile amortization; the next useful work is route-adaptive/small-expert execution and, for 2K, understanding the MPP tail mechanism before qualifying a replacement. Dense MPP failed an end-to-end ABBA screen at all three sizes (512 +0.4%, 1024 mixed, 2048 negative), so it stays opt-in; Q4 MPP offsets are promoted for 512/1024 and both cold and warm 2048 in sections 82 and 83, while Q6 offset-all shapes remain candidates for paired campaigns. Full tables, retained outliers, raw report paths, and microbenchmark rows are in `docs/BENCHMARKS.md`.

## 78. MPP Q8 offset promotion at warm 128

Warm 128-token MoE chunks after an earlier prefill now use the MetalPerformancePrimitives affine-Q8 offset gate/up/down kernel with the same exact-tested scheduling and staged BF16 dequantization as 512/1024. The warm-128 path gathers sorted activations once, uses shared expert offsets, 32-row outer tiles, adaptive 8/16/24/32-row inner `matmul2d` operations, and two simdgroups per threadgroup; 512/1024 keep four. Cold 128 chunks retain the previous custom BM16 sorted-RHS path, and `GIGA_MOE_Q8_MPP=off` restores it. Focused tests now include the promoted BM32/SGS2 real-shape comparison in addition to existing tile/SGS bitwise coverage.

Screens at 128 (one accepted seven-warmup/five-sample process each, 5.7–6.7% mean and 12.1–14.4% max external CPU) measured 525.4/528.5/527.9/531.8/527.3/532.2/528.8 tok/s for BM16/SGS4, BM24/SGS4, BM32/SGS4, BM32/SGS2, BM32/SGS1, BM24/SGS2, and BM16/SGS2. BM32/SGS2 was qualified with two independent fresh-process ABBA rounds (seven warmups, five samples, 20 samples per arm, all accepted at 5.6–6.4% mean / 12.8–14.5% max external CPU). Control process means were 457.7/458.3 and 458.0/458.9 tok/s; MPP means were 531.0/531.2 and 531.3/531.6. Pooled warm prefill improves from 458.2/459.0 to **531.3/531.3 tok/s** mean/median (**+15.9%**), with ranges 452.0–460.2 versus 528.7–533.4 and mean TTFT 0.28 to 0.24 s. Every candidate process mean beats every control, and every sample retains hash `5653b365...`. A seed-1 check matches the prior hash `835fffb4...` at 529.1 versus 457.4 tok/s (0.24 versus 0.28 s TTFT) against `GIGA_MOE_Q8_MPP=off`.

The final unforced refresh (two fresh default processes, five samples each) pools to **532.3/532.2 tok/s** mean/median, range 530.9–533.6, **0.24 s** mean TTFT, and the exact hash. The seven golden IDs/text and fixed64 hash `dd322...` are unchanged. Warm-128 utilization rises from 38.2% to 44.3% of the illustrative 8.08 TFLOP/s roof; the 720.3 tok/s 60% proxy still requires +35.3%. Raw reports and load files are under `target/moe-mpp128-research/`.

## 79. Warm-128 C=8 chunked GDN is rejected on output consistency and cold qualification

Extending the non-NAX C=8 chunked GDN recurrence to warm 128-token chunks after an earlier prefill won two accepted fresh-process ABBA rounds: pooled warm prefill improved from 530.8/531.1 to **547.9/547.8 tok/s** mean/median (+3.2%), TTFT fell from 0.24 to 0.23 s, and every one-output-token sample retained hash `5653b365...`. The full release suite then exposed a consistency bug: `real_batch_distinct_128_prompts_match_single_state_and_fixed64` failed because cold requests used serial GDN while warmed requests used C=8, changing multi-token greedy outputs and recurrent state. A 128-token seed-0 64-token run produced `unique hashes=2` (serial warmup `7e5f3f56...`, warm C=8 sample `d86dffbf...`); forced chunked 8-token output `1ac3c651...` was unchanged by disabling fused preparation, while serial produced `88415466...`. One-token hashes therefore did not certify state preservation.

Making C=8 consistent for cold and warm 128 restored the focused batch test, but would alter cold multi-token outputs and needed separate cold qualification. An accepted quiet cold ABBA round (four fresh processes at 14.2–15.4% mean / 20.6–23.7% max external CPU) measured serial 2.5491/2.2240 s versus C=8 2.2552/2.3424 s, with mixed pairs and one regression. No cold promotion was justified, so the experiment was removed without changing defaults: serial remains at 128 tokens and C=8 remains at 512+ tokens. Raw reports are under `target/moe-mpp128-research/{gdn-r*,verify128-*,iso-*,check512-*,cold128-*,cold128-0938-r1-*}`.

## 80. Exact Metal volatile removal raises warm-128 prefill

Five `volatile` qualifiers remained in exact Metal shader temporaries: GDN gated-output-norm squares, prefill-prologue Q/K squares, serial recurrent-prefill product/update/product values, and MoE fused routed-reduction products. Substituting `volatile` for a plain `float` forced each multiply result to be materialized and removed register/scheduling freedom; it was unnecessary for the tested numerical contract because `#pragma METAL fp math_mode(safe)` plus separate multiplication and addition statements already preserve the multiply/add rounding. Removing all five qualifiers keeps all 38 `gdn::tests` and 30 `moe::tests` bitwise-passing (including recurrence/prologue/output-norm and expert projection/reduction parity), plus the seven golden IDs/text, fixed64 SHA-256 `dd322...`, and 128/512/1024/2048 one-token hashes.

Two fresh-process warm-128 ABBA rounds (four fresh processes per round, seven warmups and five samples per process, 20 samples per arm) pool **526.1 mean / 529.2 median → 562.0 / 562.8 tok/s** (+6.8%), with ranges 492.5–531.4 versus 557.2–564.9 tok/s, mean TTFT 0.24 to 0.23 s, and every candidate process mean above every control. Control process means are 529.4/530.1 and 529.3/515.7; candidate means are 562.3/562.0 and 560.1/563.6. Final accepted load reports span 6.5–24.8% mean and 14.7–55.7% maximum external CPU; the 24.8% control process was retried once and retains its 492.5 tok/s sample. Every sample retains hash `5653b365...`.

Other core cells stay neutral. Fresh warm-512 defaults pool to 779.3/779.4 tok/s against the established 780.6. Paired warm-1024 rounds pool 751.0/750.9 tok/s (medians 748.0/752.3), retaining 750.4. Paired warm-2048 rounds have severe host tails in both arms (control process means 543.6/665.4, pooled 604.5, median 712.4, range 314.6–767.4; candidate 623.9/710.6, pooled 667.2, median 711.4, range 427.0–737.7), so the candidate median is neutral and the established 765.3 row is retained with all outliers kept. Fixed64 refresh measures 46.8 decode / 44.2 round-trip tok/s plain and 46.8/44.3 with `GIGA_MOE_SHARED_SLOT=on`, exact hash, 1.45 s round trip. Paired cold-128 runs under a slower host episode measure 51.8 control versus 51.3 candidate tok/s, neutral within noise; the established 63.1 tok/s / 2.03 s row remains. Warm-128 utilization rises from 44.3% to **46.8%** of the illustrative 8.08 TFLOP/s roof; the 720.3 tok/s 60% proxy remains +28.2% above. Raw reports are under `target/exp-novolatile/{qual,refresh,paired}/`.

## 81. Post-0.9.38 negative screens

Four follow-up screens after the 0.9.38 qualification produced no promotion. All raw reports and load files remain under `target/exp-dense128/`, `target/exp-gdn-group/`, `target/exp-conv1024/`, and `target/exp-mpp1024-sgs/`.

- **Dense affine-Q8 MPP at M=128.** A temporary diagnostic build lowered the dense MPP row gate from 512 to 128; the saved diagnostic binary was then compared with `GIGA_MPP_Q8=off` and `on` at warm 128. One paired round (four fresh processes, seven warmups, five samples) pools off 537.6/561.0 tok/s (549.3) versus on 554.4/552.3 tok/s (553.4), only +0.7% with mixed pairs and exact hash `5653b365...`. A tile screen (five warmups/five samples, eight processes) has off1 561.8 tok/s versus BM32/SGS2 558.3, with BM8/BM16/BM24/BM32-SGS4 and BM16/SGS2 lower under retained external load (including a 393.9 tok/s off2 rerun and accepted spikes to 85.8%). No stable gain warrants changing eligibility or adding small-grid stock-parity tests, so dense MPP stays opt-in and the diagnostic source change was reverted.
- **GDN recurrence threadgroup grouping.** A temporary `GIGA_GDN_RECURRENT_GROUP` diagnostic grouped one, four, or eight recurrence simdgroups into a threadgroup without changing arithmetic. One paired warm-128 round is neutral/slightly lower: group 1 pools 564.0/561.6 tok/s (562.8) versus group 4 563.9/559.1 tok/s (561.5), both with exact hash. Grouping is not retained.
- **Mapped convolution at warm 1024.** Paired warm-1024 defaults measure 755.4/743.2 tok/s (749.3) with 1.36/1.38 s TTFT versus `GIGA_GDN_CONV=mapped` 749.7/746.6 tok/s (748.2) with 1.37/1.37 s TTFT, exact `cec7...` hash. Eliminating the mixed concatenate does not offset the mapped kernel cost at this size, so the default convolution remains.
- **MPP Q8 SGS at warm 1024.** Paired SGS4/control versus SGS2 measures 754.5/744.8 tok/s (749.7) versus 747.5/732.4 tok/s (740.0), with exact `cec7...` hash. SGS4 remains the 512/1024 default.

## 82. Q4 MPP affine offset promotion

The Q8 MPP offset pipeline was extended to affine Q4 without changing its scheduler or arithmetic: a Q4 weight word holds eight nibbles, each 32-value step stages one uint4 per output row (four words = 32 BF16 values) using MLX's exact low-nibble `scale * (byte & 0x0f) + bias` and high-nibble `(scale / 16.0f) * (byte & 0xf0) + bias` expressions. `MPP_Q4_OFFSET` keeps the same 32-row outer tiles, adaptive 8/16/24/32-row `matmul2d` dispatch, double-buffered per-simdgroup threadgroup stages, register prefetch, shared offsets, and thread-local cached kernel object; the cache is keyed by quantization width so Q4 and Q8 cannot alias. `expert_mpp_q4_offset_matches_stock_bitwise` compares all 12 tile/SGS combinations on rows 32–130, sparse and shared-offset cases, and a multi-chunk 65-expert shape against stock MLX bitwise; the Q8 test still passes.

The kernel is enabled by default for Q4 512/1024-token chunks (warm and cold) and cold single-chunk 2048, the shapes that already use the sorted-RHS offset path. Q4 128 keeps its promoted small-batch GEMV/MMA path, warm 2048 keeps stock sorted-RHS projections in 0.9.39 (superseded by section 83), and decode/fixed64 do not dispatch it. `GIGA_MOE_Q4_MPP=off` restores the prior BM16 custom offset tiles; `on` forces the diagnostic everywhere, and existing `GIGA_MOE_Q8_MPP_BM`/`_SGS` selectors apply to both MPP bit widths.

Initial paired screens with the experimental flag already showed large exact-hash gains: warm 512 745.8→800.5 tok/s (+7.3%), warm 1024 727.5→810.5 (+11.4% against the slower first control), cold 512 714.1→761.8, cold 1024 740.1→770.7, and clean cold 2048 747.4→783.5. The final rebuilt-default qualification against `GIGA_MOE_Q4_MPP=off` used fresh-process ABBA rounds (two each at warm 512/1024, cold 1024, and cold 2048; three at cold 512 after a tail) with 44 accepted load reports on first attempt at 3.7–11.1% mean and 4.7–12.4% max external CPU. Pooled results are warm 512 **721.5/724.1→781.9/786.8 tok/s** (+8.4%) with TTFT 0.710→0.655 s; warm 1024 **712.9/708.7→771.4/777.4** (+8.2%) with 1.438→1.330 s; cold 512 **718.4/720.6→755.2/768.5** (+5.1%); cold 1024 **736.8/739.7→779.8/780.8** (+5.8%); and cold 2048 **747.0/747.8→780.8/781.1** (+4.5%). Every warm pair, cold 1024/2048 pair, and cold 512 rounds 1/3 pair improves; cold 512 round 2 retains an accepted 703.4 tok/s candidate tail that reverses one pair, while pooled mean/median and the third round still establish the gain. Output hashes are unchanged at every size (`b3e0adaf...`/`cec7aba2...`/`835fffb4...`). Raw reports are under `target/q4-mpp-qual/` and screens under `target/q4-mpp-screen/`. This closes the Q4 warm 512/1024 gap further; Q4 warm 128 still uses the separate small-batch kernel and Q6 offset-all shapes remain unqualified.

## 83. Q4 MPP warm-2048 promotion and schedule screens

Q4 warm 2048 still used stock sorted-RHS projections after 0.9.39 while Q4 MPP covered 512/1024 and cold 2048. Pairing `GIGA_MOE_Q4_OFFSETS=all GIGA_MOE_Q4_MPP=on` against `GIGA_MOE_Q4_MPP=off` produced an exact-hash screen of 686.9 control versus 763.4 MPP tok/s, then a fresh ABBA screen of 722.1/737.5 control versus 772.7/789.6 MPP tok/s (ranges 710.8–745.3 versus 766.0–795.6, TTFT 2.837/2.777 versus 2.651/2.594 s). The policy now includes 2048 tokens regardless of warm/cold state, and `q4_offset_all` enables the 2048 sorted-RHS path when cold or when Q4 MPP is active. This leaves `GIGA_MOE_Q4_MPP=off` restoring the pre-0.9.39 stock warm-2048 path rather than the previously rejected BM16 offset path; Q4 128 and decode/fixed64 are unaffected.

Two fresh-process ABBA qualification rounds use five warmups and five samples per process (20 samples per arm) and pass every load report on first attempt at 4.3–5.3% mean / 5.4–14.4% max external CPU. Control process means are 754.6/722.0 and 738.1/747.9 tok/s; default process means are 761.5/768.0 and 810.4/812.4. Pooled warm prefill improves from **740.6 mean / 740.8 median** to **788.1 / 788.4 tok/s** (+6.4%), ranges 710.8–761.7 versus 753.1–816.7 tok/s, mean TTFT 2.766→2.601 s, and every default process mean beats every control. Every sample retains SHA-256 `835fffb424ecd8ce58b25232dd5a9957ba754c6ed92ad0e48261ba95466cd059`. This raises the Q4 warm-2048 row from 762.5/2.69 to 788.1/2.60 s while Q8 warm 2048 keeps its prior path because Q8 MPP still shows unresolved tails; the Q4 result does not justify changing Q8's checkpoint-specific policy. Raw reports are `target/q4-mpp-2048-qual/warm2048-r{0,1}-*`.

Follow-up MPP schedule screens keep the promoted BM32/SGS4 defaults. At warm 1024, accepted single-process means are 822.3 default, 823.7 SGS2 (+0.2%, neutral), 808.2 BM24, and 760.8 BM16; at warm 512, default measures 800.8 versus 797.8 SGS2 and 770.6 BM24. Every screen retains its established hash, so no schedule change is promoted. Raw reports are under `target/q4-mpp-screen-schedule/`.

## 84. Q4 MPP warm-128 promotion

After 0.9.39/0.9.40, Q4 warm 128 was the remaining Q4 prefill cell on the older small-batch GEMV/MMA path, alongside cold 128. The existing bitwise-tested Q4 MPP offset kernel already supports the sorted-RHS layout used by warm 128 after an earlier prefill and shares the adaptive 8/16/24/32-row inner tile schedule, two-simdgroup 128-token launch geometry, shared expert offsets, double-buffered BF16 weight staging, and width-keyed cached kernel. A forced-path screen (`GIGA_MOE_Q4_MPP=on` versus `off`) measured exact-hash samples and then ran three fresh-process ABBA rounds with five warmups and five samples per process (30 samples per arm). All 12 load reports were accepted on first attempt at 3.9–9.3% mean and 4.7–13.5% max external CPU.

Control process means are 607.7/607.3, 608.0/607.1, and 607.6/607.1 tok/s; MPP process means are 615.1/615.8, 616.4/606.2, and 615.6/615.7 tok/s. The single lagging MPP process retains one 574.8 tok/s sample (its median is 613.7 tok/s), reversing that one pair; rounds 1 and 3 improve every pair and the clean third round confirms recurrence after the tail did not reappear. Pooled means/medians improve from **607.5/607.3** to **614.1/615.5 tok/s** (+1.1%), ranges are 602.1–610.1 versus 574.8–620.4 tok/s, mean TTFT falls from 0.2107 to 0.2085 s, and every sample retains hash `5653b365...`.

The default policy therefore includes warm 128 (cold 128 remains on small-batch `q4_batch`, and `GIGA_MOE_Q4_MPP=off` restores the small-batch path at warm 128). `prefer_stock_rhs` now also checks the Q4 warm-128 condition directly, so disabling Q8 MPP cannot silently divert Q4 warm 128 away from the new default. Q4 warm 128 enters the core row at **614.1 tok/s / 0.21 s**, superseding 569.4/0.22; Q4 warm 512/1024/2048, cold rows, and fixed64 are unchanged. Raw reports and load files are under `target/q4-mpp128-screen/`.

A follow-up single-process schedule screen at warm 128 rejects a schedule change: default BM32/SGS2 reaches 616.9 tok/s, BM24 617.4 (within noise), SGS4 612.0, SGS1 609.6, BM16 611.8, and BM8 577.9 tok/s, all with exact hash `5653b365...` and accepted load reports at 4.8–7.9% mean / 4.9–10.2% max external CPU. Raw reports are under `target/q4-mpp128-schedule/`.

## 85. Q4 MPP cold-128 promotion

After 0.9.41, cold 128 was the last Q4 prefill cell on tolerance-matched q4_batch while warm 128, 512, 1024, and 2048 used the bitwise-tested MPP Q4 offset kernel. The forced diagnostic now routes cold 128 through the sorted-RHS offset path only for affine Q4 (by bit width, so Q8 cold 128 is untouched), and the default policy includes 128 tokens in both regimes. Three fresh-process cold ABBA rounds use four fresh processes per round, zero warmups, and one sample (six processes per arm); all 12 load reports pass on first attempt at 5.8–16.7% mean/max external CPU. Control process rates are 547.2/562.5, 558.3/552.6, and 562.9/550.8 tok/s; MPP rates are 568.8/560.4, 566.2/564.4, and 565.1/566.5 tok/s. One round-1 pair reverses by 0.4%, while rounds 2 and 3 improve every pair; the clean third round confirms recurrence after the tail does not recur. Pooled means/medians improve from **555.7/555.5** to **565.2/565.6 tok/s** (+1.7%), mean prefill/TTFT time falls from 0.2304 to 0.2265 s, and every sample retains hash `5653b365...`. A cold 128-to-8-token run yields the same output IDs and hash `4ea53c89...` as the warm/q4_batch path. Cold 128 enters the core row at **565.2 tok/s / 0.23 s**, superseding 503.4/0.26; `GIGA_MOE_Q4_MPP=off` restores q4_batch at both 128-token regimes, and all other Q4 rows plus fixed64 are unchanged. Raw reports and load files are under `target/q4-mpp128-cold-screen/`.

## 86. Q8 wired memory solves cold first-use compression

The long-standing Q8 cold first-use slowdown was not a cold MoE kernel or route-concentration effect. Fresh Q8 128 processes spent 2.0–2.9 s in first prefill while warm 128 took about 0.23 s. Synchronized `GIGA_PROFILE_PREFILL=1` and `GIGA_PROFILE_MOE=1` runs put the slow feedforward in layers 7–21 at roughly 126–163 ms/layer versus 11–14 ms elsewhere, but CPU page-fault counts were zero in the slow layers and route statistics did not explain the distribution. Sampling `vm_stat` during load showed the macOS compressor growing to 13.5–18.5 GB with free pages near 0.1 GB; first prefill drained the compressor with a matching ~1.7–2.0 s cost while MLX active memory stayed 37.40 GiB and peak stayed 37.62 GiB. The mechanism is compression of the model's mapped resident pages under 64 GB host pressure. Batch-eval/cache-clear probes and a temporary per-layer grouped-weight evaluation loader did not prevent compressor growth and were reverted.

Setting MLX's process-local wired budget with `GIGA_WIRED_LIMIT_GIB=48` before shard loading eliminated compression and dropped fresh cold Q8 128 TTFT from 2.08–2.30 s to **0.285–0.290 s** with exact hash `5653b365...`. A screen of 40/44/48/51 GiB all reached 0.285–0.290 s TTFT at 8.03–8.12 s load, versus unwired controls at 2.08–2.30 s TTFT and 6.15–8.18 s load. This host's Metal `recommendedMaxWorkingSetSize` is 55,662,788,608 bytes (51.84 GiB), so 48 GiB leaves headroom below the ceiling. Setting the same limit after model load was rejected: pages were already compressed and cold TTFT remained 1.29–1.43 s with load 9.04–9.20 s. Raw evidence is under `target/q8-cold-profile/`, `target/joint-layer-eval/`, `target/wired-default-screen/`, and `target/wired-after-load/`.

0.9.43 makes 48 GiB automatic before shard loading for large Q8 checkpoints only (8-bit and at least 24 GiB mapped bytes). Q4 and Q6 keep their prior defaults, since Q4 did not benefit and Q6 already has explicit qualified wired configurations; `GIGA_WIRED_LIMIT_GIB` remains an explicit override for any checkpoint and `off` disables automatic wiring. Automatic setup fails open on hosts that reject the ceiling or lack residency sets, while explicit values still error. A focused policy unit test covers selection, `off`, numeric parsing, invalid values, and Q4/Q6 exclusion.

Two fresh-process ABBA rounds per Q8 row (four processes per round; 20 warm or four cold samples per arm) passed all 80 load reports on first attempt at up to 10.63% mean and 29.44% max external CPU with exact hashes. Cold TTFT mean changes from 2.273/2.502/2.959/5.233 s to **0.290/0.756/1.434/3.219 s** and cold prefill from 56.4/204.7/346.1/391.5 to **441.3/677.3/713.8/636.2 tok/s**. Warm pooled means/medians are **564.1/564.1**, **779.0/778.9**, **799.1/799.0**, and **754.9/754.8 tok/s**; warm 512 is neutral against paired controls and warm 2048 improves in both rounds from a control distribution retaining a 341.3 tok/s / 6.000 s outlier (candidate range 735.5–775.3 tok/s). Warm fixed64 with `GIGA_MOE_SHARED_SLOT=on` measures **47.1/44.5** decode/round-trip output tok/s and cold fixed64 measures **46.7/42.8** versus 46.8/17.3 control. Candidate mean load rises only ~0.15 s (8.11–8.19 s versus 7.96–8.10 s), so cold 128 load+TTFT falls from 10.37 to 8.44 s. The prior 780.6/765.3 warm rows are superseded by this default refresh; every raw report and load report is under `target/wired-default-qual/` with the aggregate in `target/wired-default-qual/final-summary.txt`.

## 87. MLA dense-prefill fast path rejected

A temporary MLA branch (`else if dense_tokens == tokens { dense.expect(...) }`) confirmed that full 2048 dense prefill executes for seed-zero Q4 2048 (`index_topk = 2048`). It preserved the exact output hash `835fffb424ecd8ce58b25232dd5a9957ba754c6ed92ad0e48261ba95466cd059`, but a fresh-process warm-2048 ABBA screen with saved binaries did not improve speed. Four control samples at 802.5/797.0 and 777.6/777.3 mean/median (ranges 790.4–815.3 and 772.6–781.8 tok/s, TTFT 2.552 and 2.634 s) pooled to 790.1 tok/s, while candidate processes at 777.3/775.5 and 776.3/776.5 (ranges 768.8–790.0 and 770.5–780.5 tok/s, TTFT 2.635 and 2.638 s) pooled to 776.8 tok/s. Because the candidate regressed against both the pooled control mean and both control processes, the branch was reverted and not promoted. Raw reports remain under `target/mla-dense-fastpath/`.

## 88. Scoped FP32 router cast cache for fused M=1 decode

Synchronized MoE phase profiling of Q8 fixed64 showed routing accounted for a large share of the per-layer instrumented time even though the routed expert projections use direct Metal kernels. Source inspection found that Q8 and Q4 rebuilt the BF16→FP32 router weight and correction-bias casts on every MoE layer call; Q6 already cached the FP32 weight after its earlier prefill promotion. The first diagnostic cached both arrays for every call and produced exact-hash fixed64 gains of about 0.4–0.9 decode tok/s on Q8 and Q4, but prefill precasting had previously been rejected at warm 2048, so the default was scoped instead of global.

The promoted policy caches the FP32 weight and correction bias lazily only in the fused M=1 decode router path (`route_fused`) for Q8/Q4. Q8/Q4 prefill (`route_chunk`), eager decode fallback, and Q6 behavior remain byte-for-byte on their prior routing paths; Q6 keeps its existing FP32 weight cache while its bias cast is still repeated. The cache adds about 60 MiB of router tensors across the 31 MoE layers. `GIGA_MOE_ROUTER_CAST=repeat` disables the cache for controls, and `cache`/`force`/`on` forces both cached conversions. The existing 192-expert exact/near-tie, saturated, diverse-score, and extreme-input test matches eager bits for IDs, scores, and weights under both epsilon policies; a policy unit test covers Q4/Q6/Q8 defaults and overrides.

Two fresh-process ABBA rounds per model and regime used four processes per round, two warmups and five samples for warm (20 samples per arm) or no warmup and one sample for cold (four samples per arm). All 32 load reports passed on first attempt at up to 9.88% mean and 14.51% maximum external CPU, and every sample retained the golden Q8 `dd322fb8...` or Q4 `65373f7f...` hash. Q8 warm fixed64 with the documented `GIGA_MOE_SHARED_SLOT=on` improved from **47.05/47.06** control to **47.54/47.51 tok/s** mean/median decode (range 47.25–47.86; every candidate process 47.43–47.67), with round trip 44.48→**44.90** tok/s. Q8 cold fixed64 improved from **46.43/46.43** to **47.07/47.21 tok/s**, with round trip 42.77→**43.34** and TTFT 0.1375→0.1359 s. Q4 warm improved from **62.95/62.98** to **63.82/63.87 tok/s**, round trip 59.23→**59.98**. Q4 cold improved from **64.83/64.94** to **65.51/65.48 tok/s**, round trip 57.80→**59.72**; the control's spread explains its lower pooled round-trip mean while every candidate process beats every control process. At that promotion the updated core rows were Q8 warm 47.5/44.9, Q8 cold 47.1/43.3, Q4 warm 63.8/60.0, and Q4 cold 65.5/59.7 decode/round-trip tok/s. Raw reports are under `target/router-cast-qual/`.
## 89. Prewarmed fused post-logits router kernel for Q8/Q4 M=1 decode

The default fused M=1 router still issued separate MLX operations for BF16→FP32 weight/bias conversion, sigmoid scoring, correction-bias addition, stable top-8 selection, and score normalization after the logits projection. The 0.9.45 candidate replaces all post-logits routing with one 32-lane simdgroup Metal kernel (`giga_moe_m1_route_select`) with no threadgroup memory. Each lane handles ceiling(E/32) experts, computes the MLX-form sigmoid score plus the FP32 correction bias, and performs repeated `simd_shuffle_xor` reductions implementing MLX's stable descending `scores_for_choice` ordering over negated scores: higher score first, lower expert index on ties, non-NaN before NaN, and stable index order among NaNs. Lane 0 sums the first four selected scores and lane 1 the last four; their simd sum is broadcast with the same partial-sum order as MLX, then each selected score is divided by it. The kernel writes raw scores, selected expert IDs, and normalized weights. It is templated on expert count and official/legacy epsilon policy, supports any E≥8 (tested at 10 and 192), and is the default only for Q4/Q8 fused M=1 decode (`bits == 4 || bits == 8`). Q6 stays opt-in with `GIGA_MOE_ROUTER_FUSED=on`; `off` or `repeat` disables the kernel for controls and `force` acts like `on`.

Exact bitwise parity required `metal::precise::exp` under `#pragma METAL fp math_mode(safe)`. Plain `metal::exp` differed by one ULP at element 10 (`0.1490353` versus `0.14903529`) and failed the exact-bits comparison. MLX's native kernels compile with `-fno-fast-math`, so the precise intrinsic restores the same sigmoid bits. Focused tests cover 192-expert ties, near-ties, saturated, diverse, sparse-NaN, all-NaN, and ±1000 logits under both epsilon policies, plus a 10-expert case and the default/override policy test.

Without prewarming, the first qualification (reports under `target/router-fused-qual/`) showed Q8 cold decode regressing in both rounds from **47.222 to 47.082 tok/s** mean (round deltas −0.067 and −0.214), while Q8 warm pooled 47.616→47.800 (deltas +0.300/+0.069) and Q4 improved strongly. The roughly 4 ms cold deficit is consistent with first-use Metal JIT specialization. Prewarming the kernel once at model load with a zero [192]-element legacy-policy call compiles and caches the specialization before serving. A screen under `target/router-fused-prewarm/` then measured Q8 cold candidate **47.734/47.630** versus control **47.226/46.820 tok/s** with exact hashes and model load unchanged within noise.

The final 32-process ABBA qualification (two rounds per cell, four fresh processes per round; candidate `GIGA_MOE_ROUTER_FUSED=on`, control unset, `GIGA_MOE_SHARED_SLOT=on` for both Q8 warm arms; warm 20 samples per arm with two warmups/five samples, cold four samples per arm with no warmup/one sample) accepted all 32 load reports on first attempt at up to 15.06% mean and 15.90% maximum external CPU, with golden hashes (`dd322fb8...` Q8, `65373f7f...` Q4) on every sample. Pooled control → candidate decode means/medians are Q8 warm **47.616/47.670 → 47.959/47.939** (range 47.804–48.142), Q8 cold **47.054/47.174 → 47.504/47.504** (47.431–47.578), Q4 warm **63.858/63.880 → 64.734/64.734** (64.310–64.984), and Q4 cold **65.288/65.337 → 66.519/66.553** (66.369–66.601) tok/s. Round trip improves 44.97→45.27, 43.34→43.82, 60.02→60.77, and 58.14→60.36 output tok/s; TTFT is 0.118→0.118, 0.136→0.132, 0.093→0.093, and 0.134→0.111 s. Every candidate process beats every control process on decode in all four cells, and all eight paired round deltas are positive (+0.395/+0.290, +0.264/+0.637, +0.727/+1.026, +1.324/+1.138). The Q4 cold control TTFT spread (0.106–0.165 s versus 0.107–0.121 s candidate) contributes to its pooled round-trip mean, while every process direction favors the candidate. Updated core rows are Q8 warm **48.0 decode / 45.3 round-trip**, Q8 cold **47.5/43.8**, Q4 warm **64.7/60.8**, and Q4 cold **66.5/60.4 tok/s**. Raw reports and load reports are under `target/router-fused-qual2/`.

## 90. Default GDN decode pre-work for Q4/Q8

The exact oMLX-derived one-token GDN pre-work kernel now defaults for affine Q4 and Q8 checkpoints. One Metal launch per GDN layer performs packed-QKVZ BF16 convolution/history update, FP32 Q/K normalization and head repetition, and V/Z extraction, leaving the recurrent and output operations unchanged. Pre-work decode retains the qualified two-simdgroup T=1 recurrent launch, while prefill chunks with more than one token retain one simdgroup. Q6 stays opt-in because no local checkpoint exists; `GIGA_GDN_PREWORK=off` restores the separate graph for control measurements and `on` still forces it for diagnostics. A policy unit test covers Q4/Q8 defaults and explicit overrides, and the focused real-shape pre-work fixture verifies both one- and two-simdgroup recurrent launches bitwise against the separate path.

Earlier short-context pre-work rejection was dominated by recurring process outliers under older defaults; that tail did not recur in the current qualification. Two fresh-process ABBA rounds per cell (32 processes total; 20 warm samples per arm with two warmups/five samples and four cold samples per arm with no warmup/one sample) passed all 32 load reports on first attempt with at most 14.47% mean and 20.78% maximum external CPU. Every sample retained the golden hash (`dd322fb8...` Q8, `65373f7f...` Q4). Pooled mean/median decode improves from 48.0/48.0 to **48.5/48.5** tok/s for Q8 warm with the documented shared slot, 47.6/47.6 to **48.5/48.6** for Q8 cold (retaining one 48.0 tok/s candidate process alongside three 48.6 processes), 64.8/64.8 to **66.9/66.9** for Q4 warm, and 66.5/66.5 to **68.6/68.6** for Q4 cold (whose control retains one 0.165 s TTFT sample that lowers its pooled round-trip mean). Every candidate process beats every control process on decode in all four cells. Round trip improves 45.3→**45.7**, 43.9→**44.6**, 60.9→**62.6**, and 59.7→**62.3** output tok/s. Updated core rows are Q8 warm **48.5 decode / 45.7 round-trip**, Q8 cold **48.5/44.6**, Q4 warm **66.9/62.6**, and Q4 cold **68.6/62.3 tok/s**. Raw reports and load reports are under `target/post0945-prework-qual/`; acceptance outputs are under `target/final-accept-0946/`.

## 91. Fused GDN beta/decay parameters for Q8 decode

The decode pre-work kernel already replaced the per-layer convolution, normalization, and V/Z extraction graph, but each GDN layer still ran `split_decode_ba` plus separate MLX parameter operations before the recurrence. Source inspection showed that the packed BA layout, `a_log`, and `dt_bias` are fixed-size arrays (32 value heads) and that the pre-work launch already visits the head geometry. The candidate appends a small tail to the existing pre-work Metal source, composed at runtime once and initialized at Q8 model load. When `logical_head == 2 * Hk` (the first value-head threadgroup), all 32 lanes compute one value head each: `ba_base = (h / R) * (2 * R) + h % R`, `b = ba[ba_base]`, `a = ba[ba_base + R]`; beta uses the same BF16 stabilized sigmoid as the convolution path, and decay uses `metal::precise::exp` on `a_log` and the stabilized softplus with `metal::precise::log`, matching the prefill prologue's exact formulas. The kernel writes BF16 beta and FP32 decay arrays, and the recurrence uses a new `prefill_recurrent_step_with_beta` wrapper calling the existing fused recurrent kernel with the qualified two-simdgroup T=1 geometry. No additional command buffer or kernel launch is introduced.

The policy is scoped to affine Q8 (`bits == 8`). Q4 paired screens were neutral/non-repeatable and initially showed a cold deficit from the extra policy lookup plus code layout; Q4 therefore keeps the legacy split path by default, and Q6 has no local checkpoint. `GIGA_GDN_DECODE_PARAMS=off` selects the split path for controls and `on` forces the fused path for diagnostics. The decode pre-work, decode-parameter, and decode-output-norm policies are now evaluated once in `GatedDeltaNet::new` instead of lazily on first decode; the fused source string is also prepared at model load for Q8. This removed the initial Q4 cold regression: the final-tree paired Q4 check improves slightly in mean decode in both regimes (with one negligible round-1 cold reversal) while Q8 gains are repeatable.

Exactness was checked per operation rather than only at the text level. The focused real-shape fixture compares the legacy and fused-parameter kernels bitwise for q/k/v/z/history outputs, beta/decay arrays, packed BA indexing, and both one- and two-row recurrence paths; a second test exercises diverse BF16 parameter values. Policy tests cover Q8 defaults and explicit overrides. The final binary retains the seven-token IDs `[9375,10383,2356,3712,783,21900,16]` and text `Столица России — Москва.`, the Q8 fixed64 hash `dd322fb8...`, and the Q4 fixed64 hash `65373f7f...`, including `GIGA_GDN_DECODE_PARAMS=off` on Q8 and `on` on Q4.

The final qualification used two fresh-process ABBA rounds per cell (four processes per round, 32 total; 20 warm samples per arm with two warmups/five samples, four cold samples per arm with no warmup/one sample; `GIGA_MOE_SHARED_SLOT=on` for both Q8 warm arms). All 32 load reports were accepted on first attempt at 11.81% maximum mean and 13.76% maximum spike external CPU, and every output retained its golden hash. Q8 warm with the shared slot improves from **48.4/48.4** control to **49.2/49.3 tok/s** mean/median decode (process means 48.8–49.4; rounds +0.5/+1.0 tok/s; round-trip 45.7→**46.3**; TTFT 0.12→0.12 s). Q8 cold improves from **48.2/48.1** to **49.0/49.0 tok/s** (range 48.8–49.1; rounds +0.7/+0.8; round-trip 44.3→**45.0**; TTFT 0.14→0.13 s). Every Q8 candidate process beats every control process on decode in both regimes. Q4 is behaviorally unchanged and measured neutral/positive (66.8→66.9 warm and 68.0→68.1 cold mean decode, with mixed tiny round deltas). The pooled gain is about 1.6% decode throughput in both Q8 regimes, consistent with removing several small per-layer parameter operations and graph edges from a bandwidth-dominated decode loop while keeping the same weight traffic and recurrent launch. Raw reports and load reports are under `target/pre0947-final-qual/`; final acceptance is under `target/pre0947-final-accept-policy/`.

## 92. Thread-local GDN decode kernel retention

After 0.9.46 reduced the GDN decode graph to fused pre-work plus recurrence and 0.9.47 moved Q8 beta/decay preparation into the pre-work launch, source inspection found a remaining host-side cost: `fused_decode_prework`, `fused_decode_prework_params`, `fused_recurrent_prefill_with_beta` in `src/gdn.rs`, and `metal_gated_output_norm` in `src/gdn/kernels.rs` each called `MetalKernel::new` on every invocation. The model has 32 GDN layers, so decode reconstructed those kernel objects across every layer on every token even though the compiled Metal pipelines and function names never changed between tokens. MoE and router decode had already validated thread-local hot kernel-object retention as a way to remove that repeated construction without altering data layout or shaders.

The 0.9.48 change wraps the constructor in a `thread_local! { static KERNEL: RefCell<Option<MetalKernel>> = const { RefCell::new(None) }; }` cache at each site and applies through the cached object. Every call still supplies its own input tensors, output shapes/dtypes, grid and threadgroup geometry, and template arguments; only the `MetalKernel` object is reused. This matters for `giga_gdn_recurrent_prefill` and `giga_gdn_output_norm_gate`, whose launches vary by token count and shape, and for output shape descriptors that remain per call. Each thread pays one lazy construction, so a cold process with no benchmark warmups still builds the objects during its first decode step and reuses them for the remaining 63 tokens; warm processes build them during warmup. Shader source, arithmetic, cast points, command-buffer ordering, and defaults are untouched, so exact hashes are preserved rather than re-derived.

Validation covers the exact contract: the focused GDN tests pass (42 tests), and final-tree acceptance retains the seven-token IDs `[9375,10383,2356,3712,783,21900,16]` and text `Столица России — Москва.`, Q8 fixed64 SHA-256 `dd322fb8...`, Q4 fixed64 `65373f7f...`, and the `GIGA_GDN_DECODE_PARAMS=off` Q8 control and `GIGA_GDN_DECODE_PARAMS=on` Q4 control. Every warmup and sample in the qualification retained its golden hash. Multi-token prefill arithmetic and hashes are unchanged by the cache, although multi-token prefill performance was not re-timed in this fixed64 campaign.

Two fresh-process ABBA rounds per cell used eight processes per cell (32 total), two warmups and five samples for warm (20 samples per arm), no warmup and one sample for cold (four samples per arm), and `GIGA_MOE_SHARED_SLOT=on` only for Q8 warm arms. All 32 load reports were accepted on first attempt at up to 25.48% mean and 25.48% maximum external CPU. Q8 warm fixed64 improved from **49.2/49.2** control to **49.5/49.5 tok/s** mean/median decode (range 49.3–49.8; round trip 46.4→**46.7**; TTFT 0.12→0.12 s), and Q8 cold improved from **48.8/48.7** to **49.2/49.2 tok/s** (range 48.9–49.3; round trip 44.8→**45.2**; TTFT 0.13→0.13 s). Q4 warm improved from **66.7/66.7** to **70.1/70.1 tok/s** (range 69.6–70.3; round trip 62.5→**65.4**; TTFT 0.09→0.09 s), and Q4 cold improved from **67.9/67.9** to **71.0/71.1 tok/s** (range 70.2–71.5; round trip 61.7→**64.1**; TTFT 0.11→0.11 s). Both paired rounds are positive in all four cells, every Q4 candidate process and every Q8 warm candidate process exceeds every control process, and Q8 cold retains one overlapping process mean (49.1 control versus 48.9 candidate) while both pooled statistics and both rounds improve.

The relative gain is much larger on Q4 (+5.0% warm, +4.5% cold) than Q8 (+0.6% warm, +0.8% cold). The measurement does not include a host-side object-construction timer, so the explanation is source-and-timing inferred rather than directly profiled: Q4's decode step is shorter (candidate TPOT 14.27 ms versus 20.19 ms on Q8 warm), so removing fixed per-layer construction and dispatch overhead occupies a larger share of the token, while Q8's decode loop is more bandwidth-dominated and hides more of that host cost. The retained Q8 cold overlap and the Q4 process separation are reported as measured rather than smoothed away.

Updated core rows are Q8 warm **49.5 decode / 46.7 round-trip**, Q8 cold **49.2/45.2**, Q4 warm **70.1/65.4**, and Q4 cold **71.0/64.1 tok/s**. Raw reports and load reports are under `target/pre0948-full-qual/`; final acceptance is under `target/pre0948-final-accept/`.

## 93. Cached Metal GDN decode output norm and cast-free recurrence input

The 0.9.48 kernel-object retention made the Metal GDN output norm cheap enough to revisit its policy and input path. Two related exact changes were tested. First, `GatedDeltaNet::decode_output` for the Metal path cast the recurrent FP32 output to BF16 and back to FP32 before calling `metal_gated_output_norm`, while the `OUTPUT_NORM` shader already performs `float(bfloat(out_in[...]))` on every value. The prefill path already passed raw FP32 output to the same kernel. Removing both casts from the decode path preserves the exact BF16 rounding point, eliminates two elementwise cast operations per GDN layer per token (64 operations per token across 32 layers), and lets the shader's conversion be the single rounding step. The focused output-norm test now runs raw non-BF16-rounded FP32 arrays through both the kernel and the legacy BF16 round-trip plus FP32 RMSNorm/sigmoid graph across tokens 1/2/19/128, verifying bitwise equality; the earlier test only used already-BF16-representable values and did not exercise the shader's rounding.

Second, the earlier Q4 Metal output norm rejection predated thread-local kernel retention. Re-screening `GIGA_GDN_OUTNORM_DECODE=on` after 0.9.48 with eight warm Q4 processes measured 70.6/70.6 mean/median decode tok/s versus 70.1/70.1 control, with both rounds positive (+0.57/+0.54 tok/s), every candidate process ahead, and exact hash `65373f7f...`. Enabling the cached Metal path replaces Q4's stock cast + RMSNorm + sigmoid-multiply + cast graph with one cached kernel while matching the same arithmetic and BF16 output rounding. The default policy was therefore extended from Q8 to affine Q4 as well (`matches!(bits, 4 | 8)`); Q6 remains unchanged, and `GIGA_GDN_OUTNORM_DECODE=on|off` still forces or disables the path. The shader preserves actual Z strides and exact `metal::precise::exp` sigmoid math.

Exactness holds at every level tested. The focused GDN suite passes (42 tests). Final-tree acceptance retains the seven-token IDs `[9375,10383,2356,3712,783,21900,16]` and text `Столица России — Москва.`, Q8 fixed64 SHA-256 `dd322fb8...`, Q4 fixed64 `65373f7f...`, and both `GIGA_GDN_OUTNORM_DECODE=off` control hashes. Multi-token prefill outputs and Q6 are unchanged; this fixed64 campaign did not re-time prefill.

The qualification used four fresh-process ABBA rounds for Q8 warm and cold (16 processes per cell, 40 warm samples per arm or eight cold samples per arm) and two fresh-process ABBA rounds for Q4 warm and cold (eight processes per cell, 20 warm samples per arm or four cold samples per arm), 48 processes total. `GIGA_MOE_SHARED_SLOT=on` applied only to Q8 warm arms. All 48 load reports passed on first attempt at up to 11.37% mean and 29.61% maximum external CPU, and every warmup and sample retained its golden hash. Q4 warm improved from **70.0/69.9** to **70.7/70.7 tok/s** mean/median (candidate range 70.4–70.9; round trip 65.3→**65.9**; rounds +0.74/+0.65; process means 70.6–70.8 versus 69.9–70.0), and Q4 cold from **71.3/71.3** to **71.9/71.9 tok/s** (range 71.8–72.0; round trip 64.5→**65.1**; rounds +0.53/+0.75; process means 71.8–72.0 versus 71.0–71.5). Every Q4 paired round and every Q4 candidate process is ahead.

Q8 warm with the shared slot improved from **49.6/49.6** to **49.8/49.8 tok/s** mean/median (+0.39% pooled mean; round trip 46.7→**46.9**; candidate sample range 49.4–50.3; process means 49.7–50.1 versus 48.9–49.8 including one 48.9 control outlier process). Rounds were -0.007/+0.38/+0.10/+0.29 tok/s: one near-tie reversal and three positive rounds. Q8 cold improved from **49.2/49.2** to **49.3/49.4 tok/s** (+0.33% mean, +0.20% median; round trip 45.1→**45.3**; candidate range 48.8–49.6; process means 48.8–49.6 versus 48.5–49.4), with round deltas +0.35/-0.15/+0.26/+0.19: three positive rounds and one retained reversal. The tiny Q8 movement and its residual outliers are consistent with removing two small casts from a bandwidth-dominated graph; they do not support a larger speed claim. Q4 gains more because replacing several stock output-path operations with one cached kernel removes a larger share of its shorter decode step. No host-side graph-node timing was collected.

Updated core rows are Q8 warm **49.8 decode / 46.9 round-trip**, Q8 cold **49.3/45.3**, Q4 warm **70.7/65.9**, and Q4 cold **71.9/65.1 tok/s**. Raw reports and load reports are under `target/pre0949-full-qual/`; final acceptance is under `target/pre0949-final-accept/`.

## 94. Fused single-token Metal GatedNorm decode kernels

GatedNorm is a narrow 2560→16→2560 bottleneck used by the four 2560-wide layer norms in every layer (`input_layernorm`, `post_self_attn_layernorm`, `post_attention_layernorm`, and `post_feedforward_layernorm`) plus final/output norms. In decode each call executed the compiled stock graph as separate RMSNorm, up matmul, SiLU multiply, down matmul, FP32/BF16 gate casts and sigmoid, BF16 scale multiply, and optional residual addition operations. Although each call's arithmetic is tiny, ~128 calls per token made this one of the highest-launch-count sites in the decode graph. Earlier DFlash/GDN/MoE work established that exact custom kernels plus thread-local kernel-object retention remove measurable per-token host and dispatch overhead; GatedNorm had not yet received the same treatment.

The first step was a temporary probe outside the committed tree that timed each evaluated operation separately. On the full shape, compiled GatedNorm averaged about 12.1 µs, with RMSNorm about 2.15 µs, up matmul about 3.37 µs, down matmul about 4.63 µs, and the fused elementwise chain/residual dispatch making up the remainder. The MLX 0.32.2 native Metal sources were then inspected to reproduce the exact arithmetic rather than approximate it: `rms_norm.metal` and `normalization.cpp` use 640 threads (20 simdgroups), four contiguous values per thread, `acc += x*x`, simdgroup sum, a 20-entry local-sums reduction padded to 32 lanes, `precise::rsqrt(acc / 2560 + 1e-6)`, and `w * bfloat(x * inv)`; `matmul.cpp`, `gemv.h`, and `gemv.metal` select `gemv_bfloat16_bm1_bn8_sm1_sn32_tm4_tn4` for the up projection and `gemv_bfloat16_bm1_bn1_sm8_sn4_tm4_tn4` for down.

0.9.50 keeps stock `fast::rms_norm` unchanged and adds two Metal shader bodies in `src/ops/metal.rs` with dispatch in `src/ops.rs`. The up kernel runs four threadgroups of 256 threads, each producing four of the 16 rows over K slices at `local*4`, `+1024`, and `+2048` (bounded for the final slice), with shuffle-down strides 16,8,4,2,1 followed by sequential accumulation of eight simdgroup partials, BF16 rounding, and compiled-style BF16 SiLU. The down kernel runs 80 threadgroups of 32 threads, each covering 32 output rows with `thrM = lane / 4`, `thrN = lane % 4`, four K values per lane, shuffle-down strides 2 then 1, BF16 gate rounding, FP32 sigmoid gate with `metal::exp`, `(normalized * bfloat(2.0)) * gate`, and a template `ADD_RESIDUAL` branch that fuses the BF16 residual addition. The arithmetic kernels contain no `volatile` temporaries and run under safe math mode.

One subtle numerical finding shaped the shaders. A bit-probe showed that standalone raw `nn::sigmoid` on BF16 can differ from the compiled graph's BF16 sigmoid (2 of 1024 probe values differed between `metal::exp` and `metal::precise::exp` variants), while the compiled elementwise graph uses the literal `metal::exp` BF16 sigmoid expression; the FP32 gate sigmoid matched standalone reference with either exponential variant. The up kernel therefore uses `metal::exp` in the compiled-graph BF16 SiLU expression, and the down kernel uses `metal::exp` for the FP32 gate sigmoid followed by BF16 rounding. With that choice, the full-shape deterministic-LCG test compares no-residual and fused-residual outputs bitwise equal to the compiled graph and separate residual addition across both `[2560]` and `[1, 2560]` shapes. The eligibility guard is limited to those single-token BF16 shapes with BF16 norm `[2560]` and rank-16 dense projections `[16, 2560]`/`[2560, 16]`; multi-token prefill and smaller MLA norms keep the compiled graph. `GIGA_GATED_NORM=compiled|off|legacy` restores the compiled graph; `metal|on|fused` force the path; `GIGA_RESIDUAL_NORM=separate` still forces the separate residual add. Both kernel objects are cached thread-locally and created lazily on the first eligible call. No local Q6 checkpoint exists, so Q6 shares the shape/dtype eligibility rule without a separate Q6 performance measurement.

Qualification used two fresh-process ABBA rounds per cell against the pre-flip 0.9.49 control binary, with the candidate forced through `GIGA_GATED_NORM=metal` (eight processes per cell, 32 total; two warmups/five samples for warm cells, four samples per arm; no warmup/one sample for cold cells, also four samples per arm; `GIGA_MOE_SHARED_SLOT=on` only for Q8 warm). All 32 load reports were accepted on first attempt with at most 18.90% mean and 23.11% maximum external CPU, and every warmup and sample retained its golden hash. Pooled fixed64 decode results:

| Cell | Control mean / median | Candidate mean / median | Candidate range | Round-trip control → candidate | TTFT control → candidate |
|---|---:|---:|---:|---:|---:|
| Q8 warm, shared slot on | 49.8 / 49.8 | **51.2 / 51.2** | 50.9–51.4 | 46.9 → **48.1** | 0.11 → 0.11 s |
| Q8 cold | 49.4 / 49.4 | **50.7 / 50.7** | 50.5–51.0 | 45.3 → **46.3** | 0.13 → 0.14 s |
| Q4 warm | 70.5 / 70.5 | **73.5 / 73.5** | 73.1–74.0 | 65.8 → **68.3** | 0.09 → 0.09 s |
| Q4 cold | 72.1 / 72.0 | **74.9 / 74.8** | 74.7–75.1 | 65.2 → **67.4** | 0.11 → 0.11 s |

Every candidate process led every control process on decode in all four cells (process means 49.76–49.86 versus 51.14–51.25 Q8 warm, 49.17–49.46 versus 50.51–50.96 Q8 cold, 70.38–70.63 versus 73.36–73.69 Q4 warm, and 71.92–72.44 versus 74.71–75.12 Q4 cold), and both paired rounds were positive in every cell (decode deltas +1.416/+1.335, +1.496/+1.211, +2.918/+2.969, and +2.592/+2.961 tok/s). Pooled mean decode gains are +2.76%, +2.74%, +4.17%, and +3.85%, with candidate TPOT 19.54, 19.72, 13.61, and 13.36 ms (control 20.08, 20.26, 14.18, and 13.87 ms). Round-trip output gains are 46.9→48.1, 45.3→46.3, 65.8→68.3, and 65.2→67.4 tok/s. TTFT is unchanged within noise because multi-token prefill stays on the compiled graph; the Q8 cold +0.004 s mean difference is retained as measured noise. Q4 gains proportionally more than Q8 in both regimes, consistent with its shorter decode step giving fixed per-call tiny-kernel overhead a larger share of per-token time. No host-side per-op timer was collected; the attribution is source- and timing-based. Cold decode pays lazy kernel construction on its first eligible token and still improves in both cold cells, leaving prewarm-before-generation as a possible later micro-experiment. Fusing RMSNorm into the up kernel to reduce each call from three launches to two is also left for a separate experiment requiring bitwise parity and fresh ABBA qualification.

Final-tree acceptance retains the seven-token IDs `[9375,10383,2356,3712,783,21900,16]` and text `Столица России — Москва.`, Q8 fixed64 SHA-256 `dd322fb8...`, and Q4 fixed64 SHA-256 `65373f7f...`, including `GIGA_GATED_NORM=compiled` controls for both models. Updated core rows are Q8 warm **51.2 decode / 48.1 round-trip**, Q8 cold **50.7/46.3**, Q4 warm **73.5/68.3**, and Q4 cold **74.9/67.4 tok/s**. Raw reports and load reports are under `target/pre0950-full-qual/`; final-tree acceptance outputs are under `target/pre0950-final-accept/`.

A separate fresh-process `GIGA_PROFILE_GENERATION=1` check on 0.9.50 measured token 1 forward at 19.57 ms versus 19.56–19.68 ms for tokens 2–7, so lazy first-use construction of the two GatedNorm kernels adds no measurable cold first-token penalty and prewarming them before generation was not pursued. Raw output is in `target/screen-0951/profile-gen.err`.

## 95. Rejected: fused RMSNorm and up projection in GatedNorm

After 0.9.50, the next GatedNorm launch-count experiment fused the stock RMSNorm into the custom up/SiLU kernel, reducing each eligible single-token call from three launches to two. The candidate shader `GATED_NORM_NORM_UP_SILU` kept the 4×256-thread up layout, emulated MLX's `rms_single_row` 20-simdgroup reduction in three passes of eight physical simdgroups, and had block 0 write the normalized `[2560]` row for the separate down epilogue. The full-shape deterministic parity check passed bitwise for no-residual and fused-residual outputs across both `[2560]` and `[1, 2560]` shapes.

A direct screening run of the 0.9.50 control versus the candidate (`target/screen-0951/`, all hashes exact) suggested Q8 +0.70% and Q4 +0.34%, so a full qualification was run with two fresh-process ABBA rounds per cell (`target/run_cell_qual_0951.sh`, `target/analyze_qual_0951.py`, raw reports under `target/pre0951-full-qual/`). All 32 load reports were accepted on first attempt with at most 11.37% mean and 14.80% maximum external CPU, and every warmup and sample retained its golden hash. Pooled fixed64 results:

| Cell | Control mean / median | Candidate mean / median | Pooled decode gain | Round deltas (decode) | Round-trip control → candidate | TTFT control → candidate |
|---|---:|---:|---:|---:|---:|---:|
| Q8 warm, shared slot on | 51.1 / 51.1 | 51.2 / 51.3 | +0.28% | +0.1 / +0.2 | 48.0 → 48.1 | 114 → 114 ms |
| Q8 cold | 51.0 / 50.9 | 51.0 / 51.2 | +0.14% | **-0.1** / +0.2 | 46.7 → 46.7 (-0.10%) | 131 → 134 ms |
| Q4 warm | 73.5 / 73.6 | 73.8 / 73.8 | +0.30% | +0.2 / +0.2 | 68.4 → 68.6 | 90 → 90 ms |
| Q4 cold | 74.8 / 74.8 | 75.2 / 75.3 | +0.58% | +0.4 / +0.5 | 67.3 → 67.8 | 106 → 104 ms |

Not promoted. Although Q4 cold separated cleanly (candidate process means 75.1–75.3 versus control 74.7–74.9) and every Q4 pair improved, Q8 warm gain was tiny and overlapped process means (control 50.8–51.2, candidate 51.1–51.4), and Q8 cold failed paired recurrence: round 1 decode delta was negative, round-trip mean was lower in both rounds, TTFT increased from 131 to 134 ms, and one candidate process outlier measured 50.5 tok/s against 51.2 for the other three. The larger norm+up kernel trades the saved launch for a serialized three-pass 20-simdgroup RMSNorm reduction and extra per-workgroup work; after 0.9.50, GatedNorm's remaining cost is no longer dominated by dispatch count. The candidate was reverted completely and 0.9.50 remains the default; the bitwise parity test was removed with it.

## 96. Cold-decode M=1 gate/up fusion promotion

The exact Q6/Q8 affine M=1 gate/up/SwiGLU Metal kernel had been default only for warm decode. `Moe::forward_chunk` sets `decode_warm` to the previous `prefill_warm` value and only then marks `prefill_warm = true`, so the first single-chunk cold generation prefills with `decode_warm = false` and every one of its 64 decode tokens takes the stock gathered gate/up path. A second generation sees `decode_warm = true` and uses the fused kernel. This is a scheduling-policy artifact rather than an arithmetic limit: the custom path already matches stock bitwise on synthetic and real shapes.

0.9.51 removes the `decode_warm` check from the `Moe::forward_eager` M=1 branch for `[2560]` inputs. Q6/Q8 cold first-generation decode now takes the same fused gate/up/SwiGLU path as warm decode; Q4 falls back inside `gather_m1_hidden` to the unchanged `gather_hidden` graph, `GIGA_MOE_GATE_UP=off` still restores the full stock routed path, and the NextN `forward_pair` M=2 path remains `decode_warm`-gated. A single-sample quiet screen (`target/screen-0952/`) measured Q8 cold 50.8 → 51.8 tok/s, with `GIGA_MOE_GATE_UP=off` on the candidate returning 50.9 while keeping the golden hash; Q4 was neutral (75.1 → 75.2). A single `GIGA_MOE_SHARED_SLOT=on` cold probe measured 51.9 tok/s against 51.8, too small to justify changing the shared-slot opt-in policy, so shared-slot remains explicit.

The full campaign used the clean 0.9.50-inference control binary (`target/giga-coldgate-control`) and the guard-removed candidate (`target/giga-coldgate-candidate`), two fresh-process ABBA rounds per cell (eight processes per cell, 32 total; two warmups/five samples for warm, no warmup/one sample for cold; `GIGA_MOE_SHARED_SLOT=on` only for Q8 warm). Reports and scripts are under `target/pre0952-full-qual/` (`target/run_cell_qual_0952.sh`, `target/run_qual_0952.sh`, `target/analyze_qual_0952.py`). All 32 load reports were accepted on first attempt with at most 10.45% mean and 29.06% maximum external CPU and no retries, and every warmup and sample retained its golden hash. Q8 cold decode improves from **51.0/51.0** mean/median to **51.7/51.8 tok/s** (+1.37%; candidate range 51.1–52.0; process means 51.1–52.0 versus 50.9–51.0), with both paired rounds positive (+1.68%/+1.06%), TPOT 19.62 → 19.35 ms, and round-trip 46.7 → 47.1 tok/s (both rounds positive). TTFT mean rises 132 → 137 ms (process ranges 128–136 versus 132–140 ms); a follow-up prewarm experiment (section 97) found no measurable first-use compile penalty and did not reproduce a TTFT gain, so that 5 ms shift is treated as run-to-run variation rather than a kernel-construction cost. The decode gain outweighs it.

The other cells are controls. Q8 warm already took the fused branch (`decode_warm` true), so the measured -0.08% difference is noise with overlapping process means (51.20–51.26 versus 51.12–51.24) and both displayed mean and median remain 51.2/48.1. Q4 has the same projection graph as before; its measured -0.02% warm and +0.30% cold changes are not claimed as improvements and its rows remain 73.5/68.3 warm and 74.9/67.4 cold; one control cold round-trip outlier at 65.6 tok/s also depresses the Q4 base round-trip mean. Updated core rows are Q8 warm **51.2 decode / 48.1 round-trip**, Q8 cold **51.7/47.1**, Q4 warm **73.5/68.3**, and Q4 cold **74.9/67.4 tok/s**. Final-tree acceptance on `giga 0.9.51` retained the seven-token answer and Q8/Q4 golden hashes, including the cold `GIGA_MOE_GATE_UP=off` control, under `target/pre0951-final-accept/`. No local Q6 checkpoint exists, so Q6 shares the exact path without separate timing.

## 97. Rejected: prewarming fused M=1 gate/up decode kernels at model load

The 0.9.51 qualification's Q8 cold TTFT mean rose from 132 to 137 ms, which was initially attributed to first-use compilation of the newly cold-active fused gate/up Metal kernel. A candidate therefore prewarmed that kernel once per thread during `Moe::new_grouped`: it allocated tiny one-expert zero Q6/Q8 affine weights and scales/biases, empty BF16 `[2560]` activations and zero `[8]` routing IDs, invoked the same `m1_fused_gate_up` path, and evaluated the output so the deferred Metal specialization compiled during model load. When `GIGA_MOE_SHARED_SLOT=on` on a Q8 model it instead prewarmed the shared-slot kernel with zero `[768, 640]` shared weights. Thread-local flags made the prewarm idempotent across all MoE layers and skipped Q4, `GIGA_MOE_GATE_UP=off`, and non-grouped backends. A focused test covered Q6/Q8/shared and Q4 skip; the existing real-shape bitwise M=1 test still passed.

A single-process-per-arm screen (`target/m1prewarm-screen/`, exact golden hashes, all quiet runs accepted) suggested Q8 cold TTFT falling 130 → 126 ms and round-trip rising 47.53 → 47.60 tok/s, but it was order-confounded for Q4: the base Q4 process loaded from disk in about 8.2 s while the immediately following candidate loaded cached pages in about 1.1 s. The full qualification therefore used fresh-process ABBA order with the clean 0.9.51 control binary (`target/giga-m1prewarm-control`) and the prewarm candidate (`target/giga-m1prewarm-candidate`), two rounds per cell and 32 processes total (`target/run_cell_qual_m1prewarm.sh`, `target/run_qual_m1prewarm.sh`, `target/analyze_qual_m1prewarm.py`, raw reports under `target/m1prewarm-qual/`). All 32 load reports were accepted on first attempt with at most 11.74% mean and 28.37% maximum external CPU, and every warmup and sample retained its golden hash.

| Cell | Control decode mean / median (range) | Candidate decode mean / median (range) | Pooled decode gain | Round deltas (decode) | Round-trip control → candidate | TTFT control → candidate | Load control → candidate |
|---|---:|---:|---:|---:|---:|---:|---:|
| Q8 warm, shared slot on | 51.1 / 51.1 (50.6–51.4) | 51.1 / 51.1 (50.4–51.4) | -0.16% | -0.18 / +0.02 | 48.08 → 48.00 | 114 → 115 ms | 8.18 → 8.27 s |
| Q8 cold | 51.8 / 51.8 (51.7–51.8) | 51.6 / 51.7 (51.1–51.9) | -0.39% | +0.02 / -0.42 | 47.40 → 47.18 | 131 → 132 ms | 8.29 → 8.22 s |
| Q4 warm | 73.3 / 73.4 (72.3–73.9) | 73.4 / 73.4 (73.1–73.8) | +0.21% | +0.24 / +0.07 | 68.16 → 68.30 | 90 → 90 ms | 2.87 → 1.09 s |
| Q4 cold | 75.1 / 75.1 (75.0–75.2) | 75.1 / 75.1 (74.8–75.2) | -0.05% | +0.06 / -0.14 | 66.78 → 67.52 | 118 → 106 ms | 2.87 → 1.08 s |

Not promoted. Q8 cold TTFT was 1.3 ms higher in both rounds rather than lower, and pooled decode and round-trip were lower, driven by one 51.1 tok/s candidate process in round 2; Q8 warm also showed a tiny mean/median decline and one 50.4 tok/s candidate outlier. Q4's code path is unchanged: its load-time difference is entirely the disk-page-cache order effect (the first process after the Q8 campaign re-reads Q4 from disk), and its small timing differences are noise, including one 0.158 s TTFT control process that elevates the cold base mean. There is no qualified benefit and the candidate's Q8 mean did not improve, so the change was reverted completely.

To test the underlying hypothesis directly, the clean 0.9.51 binary was run for three cold Q8 processes each with default fusion and with `GIGA_MOE_GATE_UP=off` (`target/check-gateup-cost/`, quiet runs accepted, exact hashes). Default TTFT was 0.141/0.128/0.129 s (mean 0.133 s) versus off 0.132/0.132/0.128 s (mean 0.131 s); decode was 51.5 versus 50.9 tok/s and TPOT 19.42 versus 19.63 ms. The single 141 ms default outlier accounts for the TTFT mean difference, while decode still reflects the fusion gain. Thus first-use gate/up kernel construction is not a measurable cold penalty, the earlier 132 → 137 ms shift was run-to-run variation, and prewarming only adds load-time work and code. Current rows remain Q8 warm **51.2 decode / 48.1 round-trip**, Q8 cold **51.7/47.1**, Q4 warm **73.5/68.3**, and Q4 cold **74.9/67.4 tok/s**; no version bump was made.

## 98. Rejected: fused MLA RoPE decode kernel

After the GDN and MoE custom kernels removed measurable single-launch overhead, the next target was the MLA RoPE path. Each of the eight MLA layers rotated query, key, and sparse-indexer vectors during decode through stock MLX slice/multiply/add chains over the rotary cache. A temporary opt-in candidate (`GIGA_MLA_ROPE=metal|fused|on`) added a shape-gated GigaChat4 decode Metal kernel in a temporary `src/mla/metal.rs` with dispatch in `src/mla.rs`, combining all three BF16 rotations into one dispatch per MLA layer with explicit BF16 rounding under `#pragma METAL fp math_mode(safe)` and `ensure_row_contiguous: true`. Eligibility required exact `MlaConfig::gigachat4()`, the legacy non-applerum path, BF16 inputs and rotary cache, and cache shape `[32]`. Model-load prewarm (`prewarm_fused_rotary_decode`, process-global `Once`) was added after an initial cold screen showed first-use pipeline construction in cold TTFT.

A focused real-shape test (`fused_mla_rope_decode_matches_legacy_bitwise_at_real_shapes`) compared the fused kernel bitwise against the legacy path for query, key, and indexer rotations at positions 0, 1, 7, 2048, 2049, and 32768 with special values (0, -0, ±1, ±0.5, ±16) and LCG BF16 inputs; all passed. A temporary diagnostic confirmed the fused path activated on both Q8 and Q4 (`fused=true config=true x=Bfloat16 cache=Some((Bfloat16,[32]))`); the diagnostic was reverted. Quick acceptance on the candidate retained the seven-token IDs `[9375,10383,2356,3712,783,21900,16]`, text `Столица России — Москва.`, and Q8/Q4 fixed64 SHA-256 hashes `dd322fb8...`/`65373f7f...`.

Early screens measured Q4 warm +0.85% then +0.17%, Q8 warm flat, and a cold screen confounded by Q4 disk-page-cache order (the first Q4 process after Q8 loaded from disk in about 8.1 s with 161 ms TTFT versus about 1.08 s and 107 ms cached). The qualification therefore added an uncounted Q4 cache-warm control process before Q4 cells and used two fresh-process ABBA rounds per cell against the clean 0.9.51 control binary (`target/giga-mla-rope-control`) and candidate (`target/giga-mla-rope-candidate2`): 32 processes total, two warmups/five samples for warm cells (20 samples per arm), no warmup/one sample for cold cells (four per arm), `GIGA_MOE_SHARED_SLOT=on` only for Q8 warm, and the candidate forced through `GIGA_MLA_ROPE=metal` (`target/run_cell_qual_mla_rope.sh`, `target/run_qual_mla_rope.sh`, `target/analyze_qual_mla_rope.py`, raw reports under `target/mla-rope-qual/`). All 32 load reports were accepted on first attempt with at most 10.90% mean and 19.47% maximum external CPU, and every warmup and sample retained its golden hash.

| Cell | Control decode mean / median | Candidate decode mean / median | Control range | Candidate range | Round decode deltas | Round-trip control → candidate | TTFT control → candidate |
|---|---:|---:|---:|---:|---:|---:|---:|
| Q8 warm, shared slot on | 51.1 / 51.2 | 51.2 / 51.1 | 50.1–51.4 | 51.0–51.5 | +0.1 / +0.0 | 48.1 → 48.2 | 0.11 → 0.11 s |
| Q8 cold | 51.5 / 51.5 | 51.7 / 51.8 | 51.1–51.9 | 51.1–51.9 | +0.1 / +0.3 | 47.1 → 47.2 | 0.13 → 0.14 s |
| Q4 warm | 73.5 / 73.4 | 73.7 / 73.7 | 73.1–74.0 | 73.3–74.1 | +0.2 / +0.2 | 68.3 → 68.6 | 0.09 → 0.09 s |
| Q4 cold | 75.1 / 75.1 | 75.1 / 75.1 | 74.9–75.3 | 75.0–75.1 | +0.0 / -0.1 | 67.6 → 67.7 | 0.11 → 0.11 s |

Q8 warm pooled mean rose +0.11% while median fell -0.15%, with round deltas +0.099/+0.015 tok/s; process means overlapped (50.85–51.27 control versus 51.09–51.27 candidate). Q8 cold pooled mean rose +0.36%, but round-trip round 1 was negative and process means again overlapped (51.06–51.89 versus 51.13–51.88), and TTFT mean rose 132 → 135 ms. Q4 warm was the only cell with clean process separation: +0.28% mean and +0.31% median, both paired rounds positive (+0.187/+0.218 tok/s), round trip 68.3 → 68.6, and every candidate process mean (73.57–73.77) ahead of every control process (73.37–73.55). Q4 cold was neutral/negative (-0.03% mean, -0.04% median, round deltas +0.006/-0.057 tok/s) with overlapping processes (74.90–75.26 control versus 75.02–75.11 candidate). A warm `GIGA_PROFILE_GENERATION=1` run showed `forward_ms` dominating with readback around 0.001 ms, and per-layer `GIGA_PROFILE_DECODE=1` measured MLA layers around 0.67 ms on Q4 and 0.84 ms on Q8 with no consistent candidate delta. Inspecting MLX's `compiled.cpp` confirmed that `transforms::compile` already lowers the elementwise rotation chains into fused Metal kernels, so combining the three rotations saves only a tiny dispatch fraction (about 0.03–0.04 ms/token) rather than a large stock-op cost.

Not promoted. The only repeatable positive signal was a 0.2 tok/s Q4 warm gain, offset by a Q8 warm median regression, a Q8 cold round-trip reversal, and neutral/negative Q4 cold, with no consistent MLA layer-time reduction. The candidate, prewarm, and bitwise test were reverted completely and no version bump was made. Current rows remain Q8 warm **51.2 decode / 48.1 round-trip**, Q8 cold **51.7/47.1**, Q4 warm **73.5/68.3**, and Q4 cold **74.9/67.4 tok/s**; raw reports are under `target/mla-rope-qual/`.

## 99. Compiled affine MLP for single-token Q4/Q6 shared experts

The Q8 model has long used `compiled_mlp_q8`, a thread-locally cached `transforms::compile::compile` graph wrapping `q8_mlp_graph` (`quantized_matmul` through `Linear::forward_stock`, clipped SwiGLU, and down projection) so tiny elementwise operations fuse around the stock quantized matmuls. Affine Q4 and Q6 MLPs previously took `forward_uncompiled`, issuing separate gate/up/down quantized matmuls, clipping, SiLU, multiply, and down operations for each of the 31 MoE shared experts per decoded token. 0.9.52 generalizes the compiled graph to uniform affine bits 4 and 6: `Mlp::forward` keeps the original `compiled_mlp_q8` branch and structure unchanged for all-Q8 projections, while non-Q8 affine inputs call an out-of-line `forward_non_q8_affine` helper. That helper checks the single-row shape gate, uniform bits 4/6, and default-on policy, then uses dedicated thread-local `COMPILED_MLP_Q4`/`COMPILED_MLP_Q6` caches whose compiled closures capture the bit width and build `q8_mlp_graph` with `Linear::Affine` bits set accordingly. The shape gate (`compiled_affine_eligible_shape`: nonempty shape and `x.size() == last_dim`, i.e. `[2560]` or `[1, 2560]` single-vector decode) deliberately leaves multi-token prefill chunks `[tokens, 2560]` on the uncompiled graph after an earlier lower-precision compiled-MLP experiment regressed Q4 prefill at 512/1024 while leaving fixed64 neutral. `GIGA_MLP_COMPILE=off|0|false|none|uncompiled|legacy` restores uncompiled Q4/Q6 decode; unset, `on`, `all`, or `affine` enables it. Q6 has no local checkpoint and shares the tested path without separate timing; Q8's compiled path and all multi-token prefill paths are unchanged.

A focused test (`compiled_affine_mlp_matches_uncompiled_across_bits_and_shapes`) builds affine MLP weights with `ops::quantize` at bits 4, 6, and 8 on `[128, 64]`/`[64, 128]` shapes, covers clipping-relevant inputs up to ±9 via deterministic LCG values, and compares compiled versus uncompiled outputs bitwise on `[64]` and `[2, 64]` inputs; all match exactly. A policy test covers default-on and explicit off values, and a shape-gate test covers `[64]`/`[1, 64]` eligibility versus `[2, 64]` rejection. Quick Q4 prefill screens on the pre-gating candidate also showed 512 neutral (804.0 versus 803.8 tok/s) and 1024 non-regressed (805.1 versus 795.9 tok/s), while the final shape gate keeps multi-token prefill on the previously qualified uncompiled path.

Qualification compared the clean 0.9.51 control binary (`target/giga-mla-rope-control`) with the decode-gated candidate (`target/giga-mlpcompile-candidate5`) using two fresh-process ABBA rounds per cell (eight fresh processes per cell, 32 total; two warmups/five samples for warm cells, 20 samples per arm; no warmup/one sample for cold cells, four samples per arm; `GIGA_MOE_SHARED_SLOT=on` only for Q8 warm; speculation off) and `tools/quiet_run.py --external-cpu-limit 30 --external-spike-limit 40`. Scripts and raw reports are `target/run_cell_qual_mlpcompile.sh`, `target/analyze_qual_mlpcompile.py`, and `target/mlpcompile-qual-final/`. All 32 load reports were accepted on first attempt with at most 12.25% mean and 27.98% maximum external CPU, no retries, and every warmup and sample retained its golden hash.

| Cell | Control decode mean / median | Candidate decode mean / median | Candidate range | Pooled decode gain | Round decode deltas | Round-trip control → candidate | TPOT control → candidate | TTFT control → candidate |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Q8 warm, shared slot on | 51.1 / 51.2 | 51.2 / 51.2 | 51.0–51.9 | +0.19% | +0.04 / +0.15 tok/s | 48.1 → 48.2 | 19.56 → 19.52 ms | 114 → 114 ms |
| Q8 cold | 51.6 / 51.8 | 51.7 / 51.9 | 51.1–51.9 | +0.11% | -0.32 / +0.44 tok/s | 47.1 → 47.2 | 19.37 → 19.35 ms | 136 → 133 ms |
| Q4 warm | 73.5 / 73.5 | **73.9 / 73.9** | 73.5–74.5 | +0.54% | +0.38 / +0.42 tok/s | 68.4 → **68.7** | 13.60 → 13.53 ms | 90 → 90 ms |
| Q4 cold | 74.9 / 74.9 | **75.1 / 75.1** | 74.9–75.3 | +0.35% | +0.49 / +0.03 tok/s | 67.5 → **67.6** | 13.36 → 13.31 ms | 104 → 105 ms |

Q4 warm and cold are the selected regimes. Q4 warm improves +0.54% on pooled mean and +0.53% on median, with both paired rounds positive (+0.38/+0.42 tok/s, +0.51%/+0.57%), both round-trip means positive (68.43→68.76 and 68.33→68.69), every candidate process mean (73.70–74.08) ahead of every control process (73.47–73.59), TPOT 13.60→13.53 ms, and unchanged TTFT (90→90 ms). Q4 cold improves +0.35% on pooled mean and +0.36% on median, with both rounds positive (+0.49/+0.03 tok/s, +0.65%/+0.04%), both round-trip means positive (67.52→67.74 and 67.49→67.53), process means 75.27/75.23/74.93/75.02 versus control 74.75/74.78/74.94/74.95 (one near-tie overlap retained), TPOT 13.36→13.31 ms, and TTFT 104→105 ms (noise). The candidate sample ranges are 73.5–74.5 warm and 74.9–75.3 cold versus control 73.2–74.0 and 74.8–75.0.

Q8 is an unchanged-path control: its warm mean measured +0.19% (51.13→51.23, both rounds positive) and cold +0.11% (51.63→51.69 with mixed rounds -0.32/+0.44 tok/s and one outlier process in each arm), so no Q8 change is claimed and documented rows remain **51.2/48.1 warm** and **51.7/47.1 cold**. The earlier screen variants showed small Q8 layout/noise shifts around zero before the out-of-line non-Q8 helper preserved the original Q8 hot branch; final controls are neutral/positive. Promoted as 0.9.52; updated core rows are Q8 warm **51.2 decode / 48.1 round-trip**, Q8 cold **51.7/47.1**, Q4 warm **73.9/68.7**, and Q4 cold **75.1/67.6 tok/s**. The final tree passes `cargo test --release --all-targets` (254 library tests with 2 ignored and 11 binary tests). Released `giga 0.9.52` acceptance retains the seven-token IDs `[9375,10383,2356,3712,783,21900,16]`, text `Столица России — Москва.`, Q8 fixed64 SHA-256 `dd322fb8...` for warm shared-slot default and `GIGA_MLP_COMPILE=off` control plus cold default, and Q4 fixed64 SHA-256 `65373f7f...` for warm/cold defaults and `GIGA_MLP_COMPILE=off` controls; outputs are under `target/pre0952-final-accept/`.

## 100. Rejected: single-threadgroup fused GatedNorm norm+up

After the 0.9.52 compiled MLP qualification, one remaining single-token shared-expert cost was the RMSNorm preceding the up projection in GatedNorm. A temporary candidate fused RMSNorm, up `[16,2560]` GEMV/SiLU, and down epilogue into a single 1024-thread threadgroup (`GATED_NORM_NORM_UP_SILU`) with four 256-thread up sub-blocks, while the down epilogue (`GATED_NORM_DOWN_EPILOGUE_INV_RMS`) recomputed its own normalized row from `x`, norm weight, and `inv_rms`. The new shader reproduced MLX's 20-simdgroup RMSNorm reduction exactly rather than emulating it in three passes, and a focused bitwise test (`gated_norm_metal_fused_norm_up_matches_split_bitwise`) passed for `[2560]` and `[1,2560]` shapes with and without residual input.

A quiet two-process-per-arm screen (`target/gatednorm-screen/`, `target/run_gatednorm_screen.sh`, candidate binary `target/giga-gatednorm-fused-screen`) retained exact hashes but measured Q4 off 73.899 → on 73.938 tok/s (+0.05%) and Q8 warm with the shared slot off 51.178 → on 51.199 tok/s (+0.04%). The gain is below qualification scale and was not repeatable enough to promote; the candidate was reverted completely from `src/ops.rs` and `src/ops/metal.rs` with no commit or version bump. The compiled MoE combine experiment described in section 101 was also tested during this interval: its graph passed bitwise parity but a quiet screen (`target/moecombine-screen/`) regressed Q4 73.816 → 73.363 tok/s (-0.61%) and left Q8 warm neutral at 51.208 → 51.232 (+0.05%), so it was replaced by the custom Metal combine kernel.

## 101. Exact fused Metal routed-reduction and shared-add combine

Ordinary single-token MoE decode previously ended each layer with a small eager graph over the eight routed BF16 `[8,2560]` outputs and BF16 `[2560]` shared expert output: cast routed outputs to FP32, multiply by FP32 routing weights `[8,1]`, sum on axis 0, cast to BF16, and add the shared output. The graph module overhead is small in isolation but repeats in all 31 MoE layers per token. After the compiled combine graph regressed Q4, 0.9.53 instead fuses the whole combine into a custom Metal kernel (`ROUTED_SHARED_COMBINE`, kernel name `giga_moe_routed_shared_combine`) in `src/moe/metal.rs`, dispatched from `src/moe.rs`.

The shader is compiled under `#pragma METAL fp math_mode(safe)`. One thread per output column (grid 2560, threadgroup 128) loops unrolled over rows 0..7 in order, reads a BF16 expert value and FP32 weight, forms `product = float(x) * w`, accumulates `acc += product` sequentially in FP32 (matching MLX `col_reduce_small`, where one lid.y reduces rows and lid.y=0 then sums j=1..7 in order), casts `acc` to BF16 once, and writes `routed + shared[col]` in BF16. The kernel is retained in a thread-local `MetalKernel` slot across calls and uses `ensure_row_contiguous: true`. `combine_routed_shared_eligible` restricts the launch to exact BF16 `[8,2560]` experts, FP32 `[8]` weights, and BF16 `[2560]` shared output; other shapes fall back to `combine_routed_shared_eager`, which preserves the previous cast/multiply/sum/cast/add operations. The default-on policy (`moe_combine_enabled`) accepts unset/on/metal/fused, and `GIGA_MOE_COMBINE=off|0|false|none|eager|legacy` restores the eager path. `GIGA_PROFILE_MOE=1` bypasses the fused branch so synchronized phase attribution keeps its existing `grouped_experts` profiling point. The shared-hidden slot path (`GIGA_MOE_SHARED_SLOT=on`) still computes the shared down projection first and passes that output to the combine. Multi-token prefill and NextN `forward_pair` are unchanged; Q6 shares the single-token path without a local checkpoint for separate timing.

A focused bitwise test (`metal_moe_combine_matches_eager_bitwise`) compares BF16 outputs exactly over deterministic LCG real-shape `[8,2560]` experts, `[8]` FP32 weights, and `[2560]` shared output, and `moe_combine_policy_defaults_on_with_explicit_fallback` covers the default and disabled values. Focused `cargo test --release --lib moe_combine` passed both tests.

Qualification compared clean 0.9.52 control (`target/giga-mlpcompile-candidate5`) with the default-on candidate (`target/giga-moecombine-candidate`) over two fresh-process ABBA rounds per cell (eight fresh processes per cell, 32 total; two warmups/five samples warm, 20 samples per arm; no warmup/one sample cold, four per arm; `GIGA_MOE_SHARED_SLOT=on` only for Q8 warm; speculation off) under `tools/quiet_run.py --external-cpu-limit 30 --external-spike-limit 40`. Scripts and raw reports are `target/run_cell_qual_moecombine.sh`, `target/run_qual_moecombine.sh`, `target/analyze_qual_mlpcompile.py`, and `target/moecombine-qual/`. All 32 load reports were accepted first attempt with at most 15.67% mean and 24.45% maximum external CPU, no retries, and every warmup and sample retained its golden hash.

| Cell | Control decode mean / median | Candidate decode mean / median | Candidate range | Pooled decode gain | Round decode deltas | Round-trip control → candidate | TPOT control → candidate | TTFT control → candidate |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Q8 warm, shared slot on | 51.1 / 51.1 | **51.8 / 51.7** | 51.5–52.0 | +1.27% | +0.74 / +0.55 tok/s | 48.0 → **48.6** | 19.57 → 19.32 ms | 114 → 114 ms |
| Q8 cold | 51.8 / 51.8 | **52.1 / 52.2** | 51.6–52.4 | +0.68% | +0.47 / +0.23 tok/s | 47.3 → **47.6** | 19.32 → 19.19 ms | 133 → 132 ms |
| Q4 warm | 73.7 / 73.7 | **75.3 / 75.3** | 74.9–75.8 | +2.10% | +1.69 / +1.40 tok/s | 68.5 → **69.8** | 13.56 → 13.29 ms | 90 → 90 ms |
| Q4 cold | 75.2 / 75.2 | **76.5 / 76.6** | 76.4–76.6 | +1.81% | +1.36 / +1.36 tok/s | 67.8 → **68.7** | 13.30 → 13.07 ms | 104 → 107 ms |

All four cells are selected regimes: both fresh-process ABBA rounds improve decode and round-trip means in every cell, and every warmup and sample retains its exact golden hash. Q8 warm improves +0.647 tok/s (+1.27%) pooled mean; both rounds improve (+0.743/+0.551 tok/s), round-trip 48.044 → 48.607, every candidate process mean (51.67–51.79) is ahead of every control process (50.83–51.22), TPOT falls 19.57 → 19.32 ms, and TTFT is unchanged at 0.114 s. Q8 cold improves +0.352 (+0.68%); both rounds improve (+0.473/+0.230 tok/s), round-trip 47.277 → 47.627, three candidate processes reach 52.19–52.35 while one retained 51.63 outlier lies below the 51.73–51.78 control range, TPOT falls 19.32 → 19.19 ms, and TTFT is 0.133 → 0.132 s. Q4 warm improves +1.546 (+2.10%); both rounds improve (+1.693/+1.400 tok/s), round-trip 68.542 → 69.849, every candidate process (75.06–75.41) is ahead of every control process (73.58–73.85), TPOT falls 13.56 → 13.29 ms, and TTFT is unchanged at 0.090 s. Q4 cold improves +1.359 (+1.81%); both rounds improve (+1.356/+1.363 tok/s), round-trip 67.760 → 68.662, every candidate process (76.37–76.64) is ahead of every control process (75.04–75.30), TPOT falls 13.30 → 13.07 ms, and TTFT is 0.104 → 0.107 s (noise). Updated core rows are Q8 warm **51.8 decode / 48.6 round-trip**, Q8 cold **52.1/47.6**, Q4 warm **75.3/69.8**, and Q4 cold **76.5/68.7 tok/s**. On the final tree, `cargo test --release --all-targets` passes 256 library tests with 2 ignored and 11 binary tests, and the released `giga 0.9.53` binary retains the seven-token IDs `[9375,10383,2356,3712,783,21900,16]` and text `Столица России — Москва.`, Q8 fixed64 SHA-256 `dd322fb8...` for warm shared-slot default and `GIGA_MOE_COMBINE=off` control plus cold default and `GIGA_MOE_COMBINE=off` control, and Q4 fixed64 SHA-256 `65373f7f...` for warm/cold defaults and `GIGA_MOE_COMBINE=off` controls; acceptance outputs are under `target/pre0953-final-accept/`.

## 102. Direct BF16 router GEMV for M=1 decode

The 0.9.53 decode profile left one avoidable per-token graph in every MoE layer: the router still built `x.as_dtype(Float32).matmul(self.fp32_weight(decode_cache)?.t())`. The cached FP32 router weight is [192, 2560] per layer, so the fused Q8/Q4 decode path launched a BF16→FP32 activation cast plus an FP32 MLX gemv that streamed about 61 MB of router weights per token across 31 MoE layers. The checkpoint already stores router weights as BF16, and BF16→FP32 conversion is exact, so these extra bytes buy no numerical accuracy.

Inspecting the pinned MLX 0.32.2 native Metal sources identified the exact executed kernel. `gemv_wide_config` rejects `float32` output as well as `M <= 1`, so the 1×2560×192 projection falls back to `gemv_axbpy`. With the transposed BF16 weight layout, `transpose_mat` is false; `out_vector_len=192 < 4096` selects `bm=4`, `K=2560 < 16*192=3072` leaves `bn=1`, `sn=32`, `sm=1`, `tm=4`, and `tn=4`, yielding `gemv_float32_bm4_bn1_sm1_sn32_tm4_tn4`. The dispatch uses 12 threadgroups of 128 threads (four simdgroups each). Each threadgroup owns 16 output rows; each simdgroup owns four rows; each lane accumulates four output rows over 20 blocks of 128 columns in the exact `lane*4 + 128*i + tn` order, then reduces across 32 lanes with `simd_shuffle_down` at offsets 16, 8, 4, 2, and 1.

0.9.54 adds `ROUTER_GEMV` in `src/moe/metal.rs` and `router_gemv` / `prewarm_fused_router_gemv` in `src/moe/router.rs`. The shader is guarded by `#pragma METAL fp math_mode(safe)`, reads the BF16 vector and BF16 weight directly, converts each value with `float(...)`, reproduces the exact MLX accumulation and reduction order, and writes FP32 logits `[192]` from the 12×128-thread launch (`giga_moe_router_gemv`). The kernel object is cached thread-locally and prewarmed once during router configuration with the real router weight and a zero BF16 vector so first-use Metal specialization does not affect cold decode. Eligibility requires fused M=1 decode, the fused post-logits selection path, a BF16 `[2560]` input, and a BF16 `[192,2560]` weight; the existing cached FP32 correction bias and `giga_moe_m1_route_select` kernel are reused unchanged. When active, the path bypasses both the activation cast and the cached FP32 router weight. `router_gemv_policy` enables the path by default for affine Q4/Q8 (`bits == 4 || bits == 8`), leaves Q6 opt-in, accepts `GIGA_MOE_ROUTER_GEMV=on|force` for diagnostics, and restores the prior path with `off|repeat`. Multi-token prefill (`route_chunk`), eager fallback, and the Q6 default are unchanged.

The bitwise test `fused_router_gemv_matches_reference_bits_for_192_experts_and_2560_hidden` compares the custom logits bit-for-bit against `x.as_dtype(F32).matmul(fp32_weight.t())` over deterministic LCG [192, 2560] BF16 weights and random, zero, ±1000, and alternating inputs, and verifies that `route_fused` IDs, scores, and weights match `route_eager` bitwise for both epsilon policies. `router_gemv_policy_defaults_to_q8_q4_and_honors_override` covers the policy matrix.

Qualification used the released `target/release/giga` binary with `GIGA_MOE_ROUTER_GEMV=off` as control and `GIGA_MOE_ROUTER_GEMV=on` as candidate, two fresh-process ABBA rounds per cell (eight fresh processes per cell, 32 total; two warmups and five samples for warm cells, 20 samples per arm; no warmup and one sample for cold cells, four samples per arm; `GIGA_MOE_SHARED_SLOT=on` only for Q8 warm; speculation off) under `tools/quiet_run.py --external-cpu-limit 30 --external-spike-limit 40`. Scripts and raw reports are `target/run_cell_qual_routergemv.sh`, `target/run_qual_routergemv.sh`, `target/analyze_qual_mlpcompile.py`, and `target/router-gemv-qual/`. All 32 load reports were accepted: 31 on first attempt, with one `q4-cold-r1-2-cand` attempt retried after 32.17% mean external CPU and accepted on attempt 2 at 14.76%; accepted loads reached at most 14.76% mean and 26.17% maximum external CPU, and every warmup and sample retained its golden hash.

| Cell | Control decode mean / median (range) | Candidate decode mean / median (range) | Pooled gain | Round decode deltas | Round-trip control → candidate | TPOT control → candidate | TTFT control → candidate |
|---|---:|---:|---:|---:|---:|---:|---:|
| Q8 warm, shared slot on | 51.6 / 51.6 (51.4–51.8) | **52.3 / 52.5** (51.5–52.7) | +1.40% | +0.6 / +0.8 tok/s | 48.5 → **49.1** | 19.38 → 19.11 ms | 114 → 114 ms |
| Q8 cold | 52.1 / 52.3 (51.6–52.5) | **52.9 / 52.9** (52.6–53.2) | +1.51% | +0.7 / +0.9 tok/s | 47.8 → **48.5** | 19.18 → 18.89 ms | 129 → 127 ms |
| Q4 warm | 75.4 / 75.4 (74.9–76.0) | **77.0 / 77.0** (76.6–77.3) | +2.11% | +1.5 / +1.7 tok/s | 70.0 → **71.3** | 13.26 → 12.98 ms | 90 → 89 ms |
| Q4 cold | 76.6 / 76.6 (76.5–76.8) | **78.3 / 78.3** (78.1–78.4) | +2.12% | +1.6 / +1.6 tok/s | 68.9 → **70.3** | 13.05 → 12.78 ms | 105 → 103 ms |

All four cells are selected regimes: both fresh-process ABBA rounds improve decode and round-trip means in every cell, every candidate process mean leads every control process mean, and every warmup and sample retains its exact golden hash. Q8 warm improves +1.40%, Q8 cold +1.51%, Q4 warm +2.11%, and Q4 cold +2.12%; the mechanism is identical across cells, with Q4 gaining more because the same BF16-read router kernel removes a larger share of its smaller per-token byte budget. Updated core rows are Q8 warm **52.3 decode / 49.1 round-trip**, Q8 cold **52.9/48.5**, Q4 warm **77.0/71.3**, and Q4 cold **78.3/70.3 tok/s**. On the final tree, `cargo test --release --all-targets` passes 258 library tests with 2 ignored and 11 binary tests, and the released `giga 0.9.54` binary retains the seven-token IDs `[9375,10383,2356,3712,783,21900,16]` and text `Столица России — Москва.`, Q8 fixed64 SHA-256 `dd322fb8...` for warm shared-slot default and `GIGA_MOE_ROUTER_GEMV=off` control plus cold default and `GIGA_MOE_ROUTER_GEMV=off` control, and Q4 fixed64 SHA-256 `65373f7f...` for warm/cold defaults and `GIGA_MOE_ROUTER_GEMV=off` controls; acceptance outputs are under `target/pre0954-final-accept/`.

## 103. Generalized GatedNorm Metal kernels for MLA widths 512 and 1536

After 0.9.54, the remaining compiled GatedNorm calls on the ordinary decode path were in the eight full-attention MLA layers: `q_a_layernorm` at width 1536 and `kv_a_layernorm` at width 512, 16 single-token calls per anchor token. The checkpoint stores their weights as BF16 with rank-16 dense projections ([16,1536]/[1536,16] and [16,512]/[512,16]), so they satisfy the same structural conditions as the width-2560 GatedNorm path except for the hardcoded width.

In pinned MLX 0.32.2, both MLA up projections still select non-transposed `gemv_bfloat16_bm1_bn8_sm1_sn32_tm4_tn4`: out_vector_len is 16 and K=512/1536/2560 is at least 16*16, so bm=1, bn=8, sm=1, sn=32, tm=4, tn=4. That geometry has four threadgroups of 256 threads, blockN=1024, four output rows per thread, K/1024 full unsafe blocks, and a 512-element guarded leftover block. The down projections select `gemv_bfloat16_bm1_bn1_sm8_sn4_tm4_tn4` because K=16 <= 64; each 32-thread threadgroup covers 32 output rows, so the launch needs W/32 threadgroups (16 for 512, 48 for 1536, 80 for 2560).

0.9.55 makes `GATED_NORM_UP_SILU` take template `int K` and uses it for the [16,K] row stride, `K / 1024` full-block loop, and the guarded 512-element tail whose zero fill matches MLX `load_safe`. In the previous shader, the guarded tail was hardcoded to the final 512 columns of the 2560 layout. The down epilogue's arithmetic does not depend on width, so only its launch grid changes from the fixed 80 threadgroups to `width` threads. `gated_norm_metal_eligible` now accepts BF16 `[W]`/`[1,W]` inputs with matching BF16 norm weight and rank-16 dense [16,W]/[W,16] projections for W in 512, 1536, and 2560. Eligibility and dispatch remain single-token only, and `GIGA_GATED_NORM=compiled|off|legacy` restores the compiled stock graph for all widths. The two thread-local kernel objects are still constructed once; MLX gives each template argument its own custom-kernel name and cached pipeline, so all three widths reuse those Rust objects. No arithmetic, scalar type, or guard order changed, and the shaders remain under `#pragma METAL fp math_mode(safe)` without `volatile` temporaries.

The bitwise test `gated_norm_metal_matches_compiled_graph_bitwise` now iterates widths 512, 1536, and 2560 with both `[W]` and `[1,W]` shapes, deterministic LCG weights, and residual and no-residual paths, comparing custom output bitwise with the compiled graph and the compiled residual path. The eligibility test covers all three widths, both shapes, multi-token and FP32 rejection, wrong norm/up/down shapes, rank-8 rejection, and unsupported width 1024. Actual model acceptance later confirms the same golden token output and fixed64 hashes.

Qualification compared the preserved pre-change 0.9.54 binary (`target/pre0955-giga`) with the candidate binary built from the same tree plus this change (control therefore already used the width-2560 Metal path and used the compiled graph only for the new widths). Two fresh-process ABBA rounds per cell (eight fresh processes per cell, 32 total; two warmups and five samples for warm cells, 20 samples per arm; no warmup and one sample for cold cells, four samples per arm; `GIGA_MOE_SHARED_SLOT=on` only for Q8 warm; speculation off) ran under `tools/quiet_run.py --external-cpu-limit 30 --external-spike-limit 40`. Scripts and raw reports are `target/run_cell_qual_gatednorm.sh`, `target/analyze_qual_mlpcompile.py`, and `target/gatednorm-mla-qual/`. All 32 load reports were accepted first attempt with at most 11.89% mean and 29.15% maximum external CPU, and every warmup and sample retained its golden hash.

| Cell | Control decode mean / median | Candidate decode mean / median | Candidate range | Pooled decode gain | Round decode deltas | Round-trip control → candidate | TPOT control → candidate | TTFT control → candidate |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Q8 warm, shared slot on | 52.4 / 52.5 | 52.7 / 52.7 | 52.3–52.9 | +0.57% | +0.4 / +0.2 tok/s | 49.2 → **49.4** | 19.09 → 18.98 ms | 114 → 114 ms |
| Q8 cold | 52.8 / 52.8 | 53.3 / 53.3 | 53.1–53.4 | +0.90% | +0.4 / +0.6 tok/s | 48.0 → **48.6** | 18.95 → 18.78 ms | 135 → 131 ms |
| Q4 warm | 77.0 / 77.0 | 77.3 / 77.3 | 77.0–77.7 | +0.37% | +0.2 / +0.3 tok/s | 71.3 → **71.6** | 12.98 → 12.94 ms | 89 → 89 ms |
| Q4 cold | 78.4 / 78.5 | 78.4 / 78.5 | 78.2–78.6 | +0.00% | -0.1 / +0.1 tok/s | 70.1 → **70.5** | 12.75 → 12.75 ms | 108 → 103 ms |

Q8 warm, Q8 cold, and Q4 warm are selected improved regimes: both paired rounds improve decode and round-trip means, candidate process means lead controls in Q8 warm (52.7–52.8 versus 52.0–52.6) and Q4 warm (77.3–77.4 versus 76.8–77.2), Q8 cold retains one overlapping process mean (53.08 candidate versus 53.13 control) while both rounds improve, and all hashes match. Q4 cold decode is neutral (+0.003 tok/s pooled mean, median 78.460→78.491, one negative and one positive round) with no mean or median regression; its round-trip improves in both rounds (70.1→70.5, +0.55%) and TTFT is 108→103 ms. The width extension is therefore retained default-on across all single-token GatedNorm widths. Updated core rows are Q8 warm **52.7 decode / 49.4 round-trip**, Q8 cold **53.3/48.6**, Q4 warm **77.3/71.6**, and Q4 cold **78.4/70.5 tok/s**. On the final tree, `cargo test --release --all-targets` passes 258 library tests with 2 ignored and 11 binary tests, and the released `giga 0.9.55` binary retains the seven-token IDs `[9375,10383,2356,3712,783,21900,16]` and text `Столица России — Москва.`, Q8 fixed64 SHA-256 `dd322fb8...` for warm shared-slot and cold defaults, and Q4 fixed64 SHA-256 `65373f7f...` for warm/cold defaults; acceptance outputs are under `target/pre0955-final-accept/`.

## 104. Expand GatedNorm up Metal launch to 16 threadgroups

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

## 105. Rejected: fused shared-expert MLP gate/up; BF16 clipped-SwiGLU exp boundary

After 0.9.56, ordinary single-token decode still evaluated the shared-expert affine MLP as separate gate `[768,2560]` and up `[768,2560]` projections followed by clipped SwiGLU (the compiled graph for Q8 and the 0.9.52 compiled Q4/Q6 branch). A candidate single-launch Metal kernel (`M1_MLP_GATE_UP_AFFINE`, `GIGA_MLP_GATE_UP=off` fallback) fused both projections with the clipped-SwiGLU epilogue for the exact GigaChat shapes while preserving the existing MLX `qmv_fast` affine arithmetic. During bitwise parity work the candidate exposed a pre-existing epilogue mismatch: MLX's compiled BF16 `clipped_swiglu` lowers `nn::sigmoid` through `metal::exp` (its `bf16_math.h` overload), whereas the copied epilogue used `metal::precise::exp`. At gate `-6.84375` with up clamped to `-10.0`, `precise::exp` changed one hidden BF16 element by one ULP (`0.072753906` versus `0.07324219`); switching the new shader to `metal::exp` produced zero diffs across bits 4/6/8 and eight seeds, including clip-region scales. Clean full four-cell quiet ABBA qualification (32 fresh processes, all 32 load reports accepted first attempt, maximum accepted mean external CPU 11.01% and maximum 29.96%, all golden hashes exact; `target/mlp-gate-up-qual/`) then measured Q8 warm 53.052 → 52.857 tok/s (−0.37%), Q8 cold 53.471 → 53.447 (−0.04%), Q4 warm 78.107 → 78.104 (−0.00%), and Q4 cold 79.608 → 79.346 (−0.33%). A split gate/up loop with full unrolling stayed neutral in a Q4 warm 20-sample-per-arm screen (base mean/median 78.0616/78.0514 versus candidate 78.0580/78.1117 tok/s). An ephemeral batched microbenchmark confirmed the launch fusion cannot remove meaningful work: bits-4 shared hidden fused versus stock 12.52 versus 12.35 µs and full MLP 19.85 versus 19.86 µs; bits-8 hidden 14.28 versus 14.45 µs and full MLP 20.40 versus 20.51 µs. The two stock `qmv_fast` launches already cover the same weight streaming and threadgroups, and SwiGLU is negligible, so the candidate was reverted completely from `src/ops.rs`/`src/ops/metal.rs` with no commit or version bump.

The investigation did uncover a real exactness bug in four existing BF16 clipped-SwiGLU epilogues in `src/moe/metal.rs`: `M1_GATE_UP_AFFINE`, `M2_GATE_UP_Q8`, `M1_GATE_UP_WITH_SHARED_AFFINE`, and the shared `q4_batch_swiglu` helper all used `metal::precise::exp`; each now uses `metal::exp` to match MLX's BF16 sigmoid lowering. FP32 router scoring (`moe/metal.rs` `ROUTER_FUSED_SELECT`, whose bitwise tests depend on `precise::exp`) and GDN FP32 decay/rate math keep `metal::precise::exp`. A focused regression test (`fused_gate_up_clipped_swiglu_matches_mlx_at_bf16_exp_boundary`) constructs zero-weight Q4/Q6/Q8 affine fixtures with uniform BF16 biases so every projection yields gate `-6.84375` and up `-13.6875` (clamped to `-10.0`), covering M1 bits 4/6/8, shared-slot, M2, and Q4 batch rows 1/2, and asserts bitwise equality with `clipped_swiglu`; it failed with `0.072753906` versus `0.07324219` before the change and passes afterward. The final real-model acceptance on the rebuilt `target/release/giga` retains the seven-token IDs `[9375,10383,2356,3712,783,21900,16]`, text `Столица России — Москва.`, and Q8/Q4 fixed64 golden hashes (`dd322fb8...` and `65373f7f...`); outputs are under `target/post0956-exactness-accept/`. This is a no-version-bump quality/exactness commit.
