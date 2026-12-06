use std::cell::{Cell, RefCell};

use mlx_rs::{
    Array, Device, Dtype, Stream,
    error::{Exception, Result},
    fast::{self, MetalKernel, MetalKernelOptions, MetalKernelOutput, TemplateArg},
    nn,
    ops::{
        self, GatherQmmOptions, QuantizationMode, QuantizedMatmulOptions,
        indexing::{NewAxis, TryIndexOp},
    },
    transforms, with_stream,
};

use crate::ops::{Linear, Mlp, clipped_swiglu, clipped_swiglu_graph, q8_mlp_graph};

pub const EXPERTS_PER_TOKEN: usize = 8;
pub const ROUTED_SCALING_FACTOR: f32 = 2.5;
pub const OFFICIAL_ROUTER_EPSILON: f32 = 1e-20;

/// Selects between the legacy unguarded normalization and the official `1e-20` guard.
///
/// `Legacy` is the default to preserve `old/generate.py` numerics, including NaN weights
/// when every selected sigmoid score underflows to zero. `Official` follows the published
/// GigaChat4 implementation and produces zero weights for that case.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub enum RouterEpsilon {
    #[default]
    Legacy,
    Official,
}

/// GigaChat4's bias-free router projection and selection-only correction bias.
#[derive(Debug, Clone)]
pub struct Router {
    /// Router weights stored as `[experts, hidden]`.
    pub weight: Array,
    pub e_score_correction_bias: Array,
    pub epsilon: RouterEpsilon,
}

impl Router {
    pub fn new(weight: Array, e_score_correction_bias: Array) -> Self {
        Self {
            weight,
            e_score_correction_bias,
            epsilon: RouterEpsilon::Legacy,
        }
    }

    pub fn with_epsilon(mut self, epsilon: RouterEpsilon) -> Self {
        self.epsilon = epsilon;
        self
    }

    /// Routes one token, retaining both device IDs and unmodified sigmoid scores.
    pub fn route(&self, x: &Array) -> Result<Routing> {
        self.route_impl(x, false)
    }

    #[cfg(test)]
    fn route_eager(&self, x: &Array) -> Result<Routing> {
        self.route_impl(x, false)
    }

    fn route_fused(&self, x: &Array) -> Result<Routing> {
        self.route_impl(x, true)
    }

    fn route_impl(&self, x: &Array, fused_normalization: bool) -> Result<Routing> {
        let logits = x
            .as_dtype(Dtype::Float32)?
            .matmul(self.weight.as_dtype(Dtype::Float32)?.t())?;
        let scores = nn::sigmoid(logits)?;
        let scores_for_choice =
            scores.add(self.e_score_correction_bias.as_dtype(Dtype::Float32)?)?;
        let partitioned = ops::argpartition(-scores_for_choice, (EXPERTS_PER_TOKEN - 1) as i32)?;
        let ids = partitioned.try_index(..EXPERTS_PER_TOKEN as i32)?;
        let weights = if fused_normalization {
            fused_route_weights(&scores, &ids, self.epsilon)?
        } else {
            let selected_scores = ops::indexing::take_along_axis(&scores, &ids, 0)?;
            let denominator = selected_scores.sum_axis(-1, true)?;
            match self.epsilon {
                RouterEpsilon::Legacy => (selected_scores * ROUTED_SCALING_FACTOR) / denominator,
                RouterEpsilon::Official => {
                    (selected_scores / (denominator + OFFICIAL_ROUTER_EPSILON))
                        * ROUTED_SCALING_FACTOR
                }
            }
        };

        Ok(Routing {
            scores,
            ids,
            weights,
        })
    }

    /// Routes a `[tokens, hidden]` chunk without mixing expert axes across tokens.
    pub fn route_chunk(&self, x: &Array) -> Result<Routing> {
        if x.ndim() != 2 {
            return Err(Exception::custom(
                "router chunk input must have shape [tokens, hidden]",
            ));
        }
        let logits = x
            .as_dtype(Dtype::Float32)?
            .matmul(self.weight.as_dtype(Dtype::Float32)?.t())?;
        let scores = nn::sigmoid(logits)?;
        let scores_for_choice =
            scores.add(self.e_score_correction_bias.as_dtype(Dtype::Float32)?)?;
        let partitioned =
            ops::argpartition_axis(-scores_for_choice, (EXPERTS_PER_TOKEN - 1) as i32, -1)?;
        let ids = partitioned.try_index((.., ..EXPERTS_PER_TOKEN as i32))?;
        let selected_scores = ops::indexing::take_along_axis(&scores, &ids, 1)?;
        let denominator = selected_scores.sum_axis(-1, true)?;
        let weights = match self.epsilon {
            RouterEpsilon::Legacy => (selected_scores * ROUTED_SCALING_FACTOR) / denominator,
            RouterEpsilon::Official => {
                (selected_scores / (denominator + OFFICIAL_ROUTER_EPSILON)) * ROUTED_SCALING_FACTOR
            }
        };
        record_route_stats(&ids)?;

        Ok(Routing {
            scores,
            ids,
            weights,
        })
    }
}

impl Router {
    fn route_chunk_compiled(&self, x: &Array) -> Result<Routing> {
        compiled_router_forward(
            &[
                x.clone(),
                self.weight.clone(),
                self.e_score_correction_bias.clone(),
            ],
            self.epsilon,
        )
    }
}

type CompiledRouter = dyn FnMut(&[Array]) -> Result<Vec<Array>>;

fn compiled_router_forward(args: &[Array], epsilon: RouterEpsilon) -> Result<Routing> {
    thread_local! {
        static LEGACY: RefCell<Option<Box<CompiledRouter>>> = const { RefCell::new(None) };
        static OFFICIAL: RefCell<Option<Box<CompiledRouter>>> = const { RefCell::new(None) };
    }
    fn call(
        cache: &'static std::thread::LocalKey<RefCell<Option<Box<CompiledRouter>>>>,
        args: &[Array],
        epsilon: RouterEpsilon,
    ) -> Result<Routing> {
        cache.with(|compiled| {
            let mut compiled = compiled.borrow_mut();
            let compiled = compiled.get_or_insert_with(|| {
                Box::new(transforms::compile::compile(
                    move |args: &[Array]| {
                        let router =
                            Router::new(args[1].clone(), args[2].clone()).with_epsilon(epsilon);
                        let routing = router.route_chunk(&args[0])?;
                        Ok(vec![routing.scores, routing.ids, routing.weights])
                    },
                    false,
                ))
            });
            let mut outputs = compiled(args)?.into_iter();
            Ok(Routing {
                scores: outputs.next().expect("compiled router scores"),
                ids: outputs.next().expect("compiled router IDs"),
                weights: outputs.next().expect("compiled router weights"),
            })
        })
    }
    match epsilon {
        RouterEpsilon::Legacy => call(&LEGACY, args, epsilon),
        RouterEpsilon::Official => call(&OFFICIAL, args, epsilon),
    }
}

fn compiled_prefill_router_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var("GIGA_MOE_ROUTER").as_deref() == Ok("compiled"))
}

#[derive(Debug, Default, PartialEq)]
struct RouteStats {
    distinct_experts: usize,
    mean_rows_per_expert: f64,
    min_rows_per_expert: usize,
    max_rows_per_expert: usize,
    bm16_useful_fraction: f64,
}

fn route_stats(ids: &[u32], expert_count: usize) -> RouteStats {
    let mut counts = vec![0_usize; expert_count];
    for &expert in ids {
        counts[expert as usize] += 1;
    }
    let distinct_experts = counts.iter().filter(|&&count| count > 0).count();
    let min_rows_per_expert = counts.iter().copied().min().unwrap_or(0);
    let max_rows_per_expert = counts.iter().copied().max().unwrap_or(0);
    let mean_rows_per_expert = if distinct_experts == 0 {
        0.0
    } else {
        ids.len() as f64 / distinct_experts as f64
    };
    RouteStats {
        distinct_experts,
        mean_rows_per_expert,
        min_rows_per_expert,
        max_rows_per_expert,
        bm16_useful_fraction: mean_rows_per_expert / 16.0,
    }
}

fn record_route_stats(ids: &Array) -> Result<()> {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    static CALL: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    if !*ENABLED.get_or_init(|| std::env::var("GIGA_MOE_ROUTE_STATS").as_deref() == Ok("on")) {
        return Ok(());
    }
    let ids = ids
        .contiguous()?
        .to_vec_exact::<u32>()
        .map_err(|error| Exception::from(error.to_string().as_str()))?;
    let stats = route_stats(&ids, 192);
    let mut counts = vec![0_usize; 192];
    for &expert in &ids {
        counts[expert as usize] += 1;
    }
    let call = CALL.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    eprintln!(
        "{}",
        serde_json::json!({
            "route_stats_call": call,
            "tokens": ids.len() / EXPERTS_PER_TOKEN,
            "distinct_experts": stats.distinct_experts,
            "mean_rows_per_expert": stats.mean_rows_per_expert,
            "min_rows_per_expert": stats.min_rows_per_expert,
            "max_rows_per_expert": stats.max_rows_per_expert,
            "bm16_useful_fraction": stats.bm16_useful_fraction,
            "counts": counts,
        })
    );
    Ok(())
}

#[derive(Debug, Clone)]
pub struct Routing {
    /// Unbiased FP32 sigmoid scores for every routed expert.
    pub scores: Array,
    /// The eight selected device IDs, in legacy `argpartition` order.
    pub ids: Array,
    /// FP32 selected sigmoid scores normalized to a total scale of 2.5.
    pub weights: Array,
}

fn fused_route_weights(scores: &Array, ids: &Array, epsilon: RouterEpsilon) -> Result<Array> {
    if scores.ndim() != 1
        || scores.dtype() != Dtype::Float32
        || ids.shape() != [EXPERTS_PER_TOKEN as i32]
        || ids.dtype() != Dtype::Uint32
    {
        return Err(Exception::custom(
            "fused routing requires FP32 scores and eight u32 IDs",
        ));
    }
    let kernel = MetalKernel::new(
        "giga_moe_m1_route_weights",
        &["scores", "ids"],
        &["weights"],
        r#"
uint lane = thread_index_in_simdgroup;
float selected = lane < 8 ? scores[ids[lane]] : 0.0f;
float subtotal = 0.0f;
if (lane < 2) {
    for (int i = 0; i < 4; ++i) subtotal = scores[ids[lane * 4 + i]] + subtotal;
}
float denominator = simd_broadcast(simd_sum(subtotal), 0);
if (lane < 8) {
    if (OFFICIAL) {
        weights[lane] = (selected / (denominator + 1e-20f)) * 2.5f;
    } else {
        weights[lane] = (selected * 2.5f) / denominator;
    }
}
"#,
        MetalKernelOptions {
            ensure_row_contiguous: true,
            ..Default::default()
        },
    )?;
    let mut outputs = unsafe {
        // SAFETY: the existing argpartition supplies eight in-bounds expert IDs; only lanes 0–7
        // write weights, and lanes 0–1 reproduce MLX's four-value partials before its SIMD sum.
        kernel.apply(
            &[scores, ids],
            &[MetalKernelOutput {
                shape: vec![EXPERTS_PER_TOKEN as i32],
                dtype: Dtype::Float32,
            }],
            (32, 1, 1),
            (32, 1, 1),
            fast::MetalKernelApplyOptions {
                template_args: vec![(
                    "OFFICIAL".into(),
                    TemplateArg::Bool(epsilon == RouterEpsilon::Official),
                )],
                ..Default::default()
            },
        )?
    };
    Ok(outputs.remove(0))
}

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub enum MoeBackend {
    Legacy,
    #[default]
    GatherQmm,
}

pub(crate) fn batch_weight_eval_layers() -> usize {
    static LAYERS: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *LAYERS.get_or_init(
        || match std::env::var("GIGA_BATCH_WEIGHT_EVAL").as_deref() {
            Ok("on") => usize::MAX,
            Ok("off") | Err(_) => 0,
            Ok(value) => value.parse().unwrap_or(0),
        },
    )
}

pub(crate) fn batch_weight_eval_enabled() -> bool {
    batch_weight_eval_layers() != 0
}

#[derive(Debug, Clone)]
struct GroupedLinear {
    weight: Array,
    scales: Array,
    biases: Array,
}

impl GroupedLinear {
    fn pack(experts: &[Mlp], projection: fn(&Mlp) -> &Linear) -> Result<Self> {
        let mut weights = Vec::with_capacity(experts.len());
        let mut scales = Vec::with_capacity(experts.len());
        let mut biases = Vec::with_capacity(experts.len());
        for expert in experts {
            match projection(expert) {
                Linear::AffineQ8 {
                    weight,
                    scales: expert_scales,
                    biases: expert_biases,
                } => {
                    weights.push(weight.clone());
                    scales.push(expert_scales.clone());
                    biases.push(expert_biases.clone());
                }
                Linear::Dense { .. } => {
                    return Err(Exception::custom(
                        "gather-qmm requires affine Q8 routed experts",
                    ));
                }
            }
        }
        Self::from_stacked(&weights, &scales, &biases)
    }

    fn from_stacked(weights: &[Array], scales: &[Array], biases: &[Array]) -> Result<Self> {
        let grouped = Self {
            weight: ops::stack(weights, 0)?,
            scales: ops::stack(scales, 0)?,
            biases: ops::stack(biases, 0)?,
        };
        if !batch_weight_eval_enabled() {
            transforms::eval([&grouped.weight, &grouped.scales, &grouped.biases])?;
        }
        Ok(grouped)
    }

    fn arrays(&self) -> [Array; 3] {
        [
            self.weight.clone(),
            self.scales.clone(),
            self.biases.clone(),
        ]
    }

    fn pack_gate_up(experts: &[Mlp]) -> Result<(Self, Self, Self)> {
        let gate = Self::pack(experts, |expert| &expert.gate_proj)?;
        let up = Self::pack(experts, |expert| &expert.up_proj)?;
        if gate.weight.shape() != up.weight.shape()
            || gate.scales.shape() != up.scales.shape()
            || gate.biases.shape() != up.biases.shape()
        {
            return Err(Exception::custom(
                "decode gate/up packing requires matching affine Q8 shapes",
            ));
        }
        let outputs = gate.weight.shape()[1];
        let packed = Self {
            weight: ops::concatenate(&[&gate.weight, &up.weight], 1)?,
            scales: ops::concatenate(&[&gate.scales, &up.scales], 1)?,
            biases: ops::concatenate(&[&gate.biases, &up.biases], 1)?,
        };
        if !batch_weight_eval_enabled() {
            transforms::eval([&packed.weight, &packed.scales, &packed.biases])?;
        }
        let view = |array: &Array, range: std::ops::Range<i32>| array.try_index((.., range, ..));
        let gate = Self {
            weight: view(&packed.weight, 0..outputs)?,
            scales: view(&packed.scales, 0..outputs)?,
            biases: view(&packed.biases, 0..outputs)?,
        };
        let up = Self {
            weight: view(&packed.weight, outputs..2 * outputs)?,
            scales: view(&packed.scales, outputs..2 * outputs)?,
            biases: view(&packed.biases, outputs..2 * outputs)?,
        };
        Ok((gate, up, packed))
    }

    fn gather(
        &self,
        x: &Array,
        ids: &Array,
        lhs_indices: Option<&Array>,
        sorted: bool,
    ) -> Result<Array> {
        if sorted
            && tiled_q8_enabled()
            && large_tiled_eligible(ids.shape()[0], self.weight.shape()[0])
        {
            self.gather_tiled(x, ids, lhs_indices)
        } else if sorted && tiled_q8_enabled() && live_q8_enabled() {
            self.gather_tiled_live(x, ids, lhs_indices)
        } else if sorted
            && tiled_q8_enabled()
            && lhs_indices.is_none()
            && offset_down_enabled(ids.shape()[0])
            && offset_down_eligible(ids.shape()[0], self.weight.shape()[0])
        {
            self.gather_offset_down(x, ids)
        } else {
            self.gather_mlx(x, ids, lhs_indices, sorted)
        }
    }

    fn gather_offset_down(&self, x: &Array, ids: &Array) -> Result<Array> {
        let rows = ids.shape()[0];
        let experts = self.weight.shape()[0];
        let outputs = self.weight.shape()[1];
        let inputs = x.shape().last().copied().unwrap_or(0);
        if x.ndim() != 3
            || x.shape()[0] != rows
            || x.shape()[1] != 1
            || x.dtype() != Dtype::Bfloat16
            || ids.ndim() != 1
            || ids.dtype() != Dtype::Uint32
            || self.weight.shape() != [experts, outputs, inputs / 4]
            || self.scales.shape() != [experts, outputs, inputs / 64]
            || self.biases.shape() != self.scales.shape()
            || self.scales.dtype() != Dtype::Bfloat16
            || self.biases.dtype() != Dtype::Bfloat16
            || rows == 0
            || inputs % 32 != 0
            || outputs % 32 != 0
        {
            return Err(Exception::custom(
                "expert-offset down requires sorted BF16 rows and aligned affine Q8 shapes",
            ));
        }
        let offsets = expert_offsets(ids, experts)?;
        let kernel = MetalKernel::new(
            "giga_moe_offset_down_bm16",
            &["x", "w", "scales", "biases", "offsets"],
            &["out"],
            r#"
// Scheduling and affine tile structure adapted from MLX PR #4572 (MIT).
// Copyright © 2026 Apple Inc.
constexpr int BM = 16;
constexpr int BN = 32;
constexpr int BK = 32;
constexpr int LDS = 40;
threadgroup bfloat Xs[BM * LDS];
threadgroup bfloat Ws[BN * LDS];
const uint lane = thread_index_in_simdgroup;
const uint tile = threadgroup_position_in_grid.y;
int y_row = 0;
int group = 0;
short rows = 0;
int tiles_before = 0;
for (int e = 0; e < E; e += 32) {
    int g = e + lane;
    int start = M;
    int end = M;
    if (g < E) {
        start = offsets[g];
        end = g + 1 < E ? offsets[g + 1] : M;
    }
    int n = (end - start + BM - 1) / BM;
    int tiles_through = tiles_before + simd_prefix_inclusive_sum(n);
    ushort owner = ushort(simd_sum(int(tiles_through <= int(tile))));
    if (owner < 32) {
        group = e + owner;
        y_row = simd_shuffle(start, owner) +
            (int(tile) - simd_shuffle(tiles_through - n, owner)) * BM;
        rows = short(min(BM, simd_shuffle(end, owner) - y_row));
        break;
    }
    tiles_before = simd_shuffle(tiles_through, 31);
}
if (rows == 0) return;
const uint tid = thread_index_in_threadgroup;
const int n0 = threadgroup_position_in_grid.x * BN;
const int x_row = tid / 4;
const int x_col = (tid % 4) * 8;
const int w_row = tid / 2;
const int w_pack = (tid % 2) * 4;
device const bfloat* x_tile = x + size_t(y_row + x_row) * K + x_col;
device const uint8_t* w_tile = (device const uint8_t*)w +
    (size_t(group) * N + n0 + w_row) * K + w_pack * 4;
device const bfloat* scale_tile = scales + (size_t(group) * N + n0 + w_row) * (K / 64);
device const bfloat* bias_tile = biases + (size_t(group) * N + n0 + w_row) * (K / 64);
threadgroup bfloat* x_dst = Xs + x_row * LDS + x_col;
threadgroup bfloat* w_dst = Ws + w_row * LDS + w_pack * 4;
const uint sg = simdgroup_index_in_threadgroup;
const short qid = short(lane) / 4;
const short fm = (qid & 4) + ((short(lane) / 2) % 4);
const short fn = (qid & 2) * 2 + (short(lane) % 2) * 2;
const short tn = 8 * short(sg);
simdgroup_float8x8 acc[2][2];
#pragma clang loop unroll(full)
for (int i = 0; i < 2; ++i)
#pragma clang loop unroll(full)
    for (int j = 0; j < 2; ++j)
        acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
for (int k0 = 0; k0 < K; k0 += BK) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (x_row < rows) {
        *(threadgroup metal::vec<bfloat, 8>*)x_dst =
            *(device const metal::vec<bfloat, 8>*)(x_tile + k0);
    } else {
        *(threadgroup metal::vec<bfloat, 8>*)x_dst = metal::vec<bfloat, 8>(0);
    }
    float scale = float(scale_tile[(k0 / 64)]);
    float bias = float(bias_tile[(k0 / 64)]);
#pragma clang loop unroll(full)
    for (int i = 0; i < 16; ++i) {
        w_dst[i] = bfloat(scale * w_tile[k0 + i] + bias);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const threadgroup bfloat* a_base = Xs + fm * LDS + fn;
    const threadgroup bfloat* b_base = Ws + fm + (tn + fn) * LDS;
#pragma clang loop unroll(full)
    for (int kk = 0; kk < BK; kk += 8) {
        simdgroup_float8x8 a[2], b[2];
        simdgroup_barrier(mem_flags::mem_none);
#pragma clang loop unroll(full)
        for (int i = 0; i < 2; ++i) {
            const threadgroup bfloat* ap = a_base + i * 8 * LDS + kk;
            reinterpret_cast<thread float2&>(a[i].thread_elements()) =
                float2(float(ap[0]), float(ap[1]));
        }
        simdgroup_barrier(mem_flags::mem_none);
#pragma clang loop unroll(full)
        for (int j = 0; j < 2; ++j) {
            const threadgroup bfloat* bp = b_base + j * 16 * LDS + kk;
            reinterpret_cast<thread float2&>(b[j].thread_elements()) =
                float2(float(bp[0]), float(bp[LDS]));
        }
        simdgroup_barrier(mem_flags::mem_none);
#pragma clang loop unroll(full)
        for (int i = 0; i < 2; ++i) {
#pragma clang loop unroll(full)
            for (int jj = 0; jj < 2; ++jj) {
                const int j = (i % 2) ? 1 - jj : jj;
                simdgroup_multiply_accumulate(acc[i][j], a[i], b[j], acc[i][j]);
            }
        }
    }
}
#pragma clang loop unroll(full)
for (int i = 0; i < 2; ++i) {
#pragma clang loop unroll(full)
    for (int j = 0; j < 2; ++j) {
        auto elements = acc[i][j].thread_elements();
        int row = i * 8 + fm;
        int column = n0 + tn + j * 16 + fn;
        if (row >= rows) continue;
#pragma clang loop unroll(full)
        for (int c = 0; c < 2; ++c) {
            out[size_t(y_row + row) * N + column + c] = bfloat(elements[c]);
        }
    }
}
"#,
            MetalKernelOptions {
                ensure_row_contiguous: true,
                ..Default::default()
            },
        )?;
        let tiles = std::cmp::min(rows, (rows + 15) / 16 + experts - 1);
        let mut outputs = unsafe {
            // SAFETY: scheduled tiles cover every sorted row exactly once; each tile reads only
            // in-bounds expert weights and zero-fills invalid activation rows before MMA.
            kernel.apply(
                &[x, &self.weight, &self.scales, &self.biases, &offsets],
                &[MetalKernelOutput {
                    shape: vec![rows, 1, outputs],
                    dtype: Dtype::Bfloat16,
                }],
                ((outputs / 32) * 64, tiles, 1),
                (64, 1, 1),
                fast::MetalKernelApplyOptions {
                    template_args: vec![
                        ("K".into(), TemplateArg::Int(inputs)),
                        ("N".into(), TemplateArg::Int(outputs)),
                        ("M".into(), TemplateArg::Int(rows)),
                        ("E".into(), TemplateArg::Int(experts)),
                    ],
                    ..Default::default()
                },
            )?
        };
        Ok(outputs.remove(0))
    }

    fn gather_mlx(
        &self,
        x: &Array,
        ids: &Array,
        lhs_indices: Option<&Array>,
        sorted: bool,
    ) -> Result<Array> {
        Ok(ops::gather_qmm(
            x,
            &self.weight,
            &self.scales,
            Some(&self.biases),
            GatherQmmOptions {
                mode: QuantizationMode::Affine,
                group_size: Some(64),
                bits: Some(8),
                transpose: true,
                lhs_indices,
                rhs_indices: Some(ids),
                sorted_indices: sorted,
            },
        )?)
    }

    fn gather_tiled(&self, x: &Array, ids: &Array, lhs_indices: Option<&Array>) -> Result<Array> {
        let tile_rows = tiled_tile_rows(ids.shape()[0], self.weight.shape()[0]);
        self.gather_tiled_with_rows(x, ids, lhs_indices, tile_rows)
    }

    fn gather_tiled_live(
        &self,
        x: &Array,
        ids: &Array,
        lhs_indices: Option<&Array>,
    ) -> Result<Array> {
        let mut outputs =
            self.gather_tiled_impl_mode(x, ids, lhs_indices, 32, None, 64, false, true)?;
        Ok(outputs.remove(0))
    }

    fn gather_tiled_pair(
        &self,
        other: &GroupedLinear,
        x: &Array,
        ids: &Array,
        lhs_indices: Option<&Array>,
    ) -> Result<Option<(Array, Array)>> {
        static PAIR: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let pair =
            *PAIR.get_or_init(|| std::env::var("GIGA_MOE_Q8_PAIR").as_deref() != Ok("separate"));
        let rows = ids.shape()[0];
        let experts = self.weight.shape()[0];
        if !pair || !tiled_q8_enabled() || rows < experts * 8 || rows >= experts * 32 {
            return Ok(None);
        }
        let tile_rows = tiled_tile_rows(ids.shape()[0], self.weight.shape()[0]);
        self.gather_tiled_pair_with_rows(other, x, ids, lhs_indices, tile_rows)
            .map(Some)
    }

    fn gather_tiled_swiglu(
        &self,
        other: &GroupedLinear,
        x: &Array,
        ids: &Array,
        lhs_indices: Option<&Array>,
    ) -> Result<Option<Array>> {
        static FUSED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let fused =
            *FUSED.get_or_init(|| std::env::var("GIGA_MOE_Q8_SWIGLU").as_deref() == Ok("fused"));
        let rows = ids.shape()[0];
        let experts = self.weight.shape()[0];
        if !fused
            || !tiled_q8_enabled()
            || rows < experts * 8
            || self.weight.shape() != other.weight.shape()
            || self.scales.shape() != other.scales.shape()
            || self.biases.shape() != other.biases.shape()
        {
            return Ok(None);
        }
        let tile_rows = tiled_tile_rows(rows, experts);
        self.gather_tiled_swiglu_with_rows(other, x, ids, lhs_indices, tile_rows)
            .map(Some)
    }

    fn gather_tiled_with_rows(
        &self,
        x: &Array,
        ids: &Array,
        lhs_indices: Option<&Array>,
        tile_rows: i32,
    ) -> Result<Array> {
        let mut outputs = self.gather_tiled_impl(x, ids, lhs_indices, tile_rows, None, 64, true)?;
        Ok(outputs.remove(0))
    }

    fn gather_tiled_pair_with_rows(
        &self,
        other: &GroupedLinear,
        x: &Array,
        ids: &Array,
        lhs_indices: Option<&Array>,
        tile_rows: i32,
    ) -> Result<(Array, Array)> {
        let mut outputs =
            self.gather_tiled_impl(x, ids, lhs_indices, tile_rows, Some(other), 64, true)?;
        let second = outputs.pop().expect("paired Q8 kernel returns two outputs");
        let first = outputs.pop().expect("paired Q8 kernel returns two outputs");
        Ok((first, second))
    }

    fn gather_tiled_impl(
        &self,
        x: &Array,
        ids: &Array,
        lhs_indices: Option<&Array>,
        tile_rows: i32,
        other: Option<&GroupedLinear>,
        block_k: i32,
        adaptive: bool,
    ) -> Result<Vec<Array>> {
        self.gather_tiled_impl_mode(
            x,
            ids,
            lhs_indices,
            tile_rows,
            other,
            block_k,
            adaptive,
            false,
        )
    }

    fn gather_tiled_impl_mode(
        &self,
        x: &Array,
        ids: &Array,
        lhs_indices: Option<&Array>,
        tile_rows: i32,
        other: Option<&GroupedLinear>,
        block_k: i32,
        adaptive: bool,
        live: bool,
    ) -> Result<Vec<Array>> {
        let adaptive = adaptive && tile_rows == 64 && block_k == 64;
        const BN: i32 = 64;
        const THREADS: i32 = 256;
        let experts = self.weight.shape()[0];
        let outputs = self.weight.shape()[1];
        let inputs = x.shape().last().copied().unwrap_or(0);
        let rows = ids.shape()[0];
        let gather_rows = lhs_indices.is_some();
        let lhs_indices = lhs_indices.unwrap_or(ids);
        let pair = other.is_some();
        let other = other.unwrap_or(self);
        let kernel = MetalKernel::new(
            if live {
                "giga_moe_sorted_q8_bn64_live"
            } else {
                "giga_moe_sorted_q8_bn64"
            },
            &[
                "x",
                "w0",
                "scales0",
                "biases0",
                "w1",
                "scales1",
                "biases1",
                "ids",
                "lhs_indices",
            ],
            &["out0", "out1"],
            r#"
// Tile structure adapted from motionbricks-mlx/model-rs gemm_mma (Apache-2.0).
// Modifications Copyright 2026 The motionbricks-mlx Authors (see its NOTICE).
// Original model Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES, Apache-2.0.
using bfloat8v = metal::vec<bfloat, 8>;
constexpr int BN = 64;
constexpr int WM = 2;
constexpr int WN = 4;
constexpr int NT = WM * WN * 32;
constexpr int TN = BN / (8 * WN);
constexpr int LDS = BK + 8;
constexpr int LDV = BK == 64 ? 8 : 4;
constexpr int SB = (BN * BK / LDV + NT - 1) / NT;
threadgroup bfloat As[BM * LDS];
threadgroup bfloat Bs[BN * LDS];
threadgroup int bounds[2];
const uint tid = thread_index_in_threadgroup;
const int expert = threadgroup_position_in_grid.y;
const int projection = PAIR ? threadgroup_position_in_grid.z : 0;
device const uint* w = projection == 0 ? w0 : w1;
device bfloat* out = projection == 0 ? out0 : out1;
if (tid == 0) {
    int low = 0;
    int high = M;
    while (low < high) {
        int middle = (low + high) / 2;
        if (int(ids[middle]) < expert) low = middle + 1;
        else high = middle;
    }
    bounds[0] = low;
    high = M;
    while (low < high) {
        int middle = (low + high) / 2;
        if (int(ids[middle]) <= expert) low = middle + 1;
        else high = middle;
    }
    bounds[1] = low;
}
threadgroup_barrier(mem_flags::mem_threadgroup);
const int begin = bounds[0];
const int end = bounds[1];
if (begin == end) return;
const int n0 = threadgroup_position_in_grid.x * BN;
const uint sg = simdgroup_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const short qid = short(lane) / 4;
const short fm = (qid & 4) + ((short(lane) / 2) % 4);
const short fn = (qid & 2) * 2 + (short(lane) % 2) * 2;
const short tm = 8 * (short(sg) / WN);
const short tn = 8 * (short(sg) % WN);
int b_r[SB], b_c[SB];
device const uint* bq_src[SB];
size_t weight_rows[SB];
bool b_valid[SB];
#pragma clang loop unroll(full)
for (int s = 0; s < SB; ++s) {
    int i = min(int(tid) + s * NT, BN * BK / LDV - 1);
    b_r[s] = i / (BK / LDV);
    b_c[s] = (i % (BK / LDV)) * LDV;
    b_valid[s] = n0 + b_r[s] < N;
    int row = min(n0 + b_r[s], N - 1);
    size_t weight_row = size_t(expert) * N + row;
    weight_rows[s] = weight_row;
    bq_src[s] = w + weight_row * (K / 4) + b_c[s] / 4;
}
auto compute_rows = [&](auto tile) {
    constexpr int ROWS = decltype(tile)::value;
    constexpr int TM = ROWS / (8 * WM);
    constexpr int SA = (ROWS * BK / LDV + NT - 1) / NT;
    int a_r[SA], a_c[SA];
#pragma clang loop unroll(full)
    for (int s = 0; s < SA; ++s) {
        int i = min(int(tid) + s * NT, ROWS * BK / LDV - 1);
        a_r[s] = i / (BK / LDV);
        a_c[s] = (i % (BK / LDV)) * LDV;
    }
    for (int begin_row = begin; begin_row < end; begin_row += ROWS) {
        const int live_rows = min(ROWS, end - begin_row);
        device const bfloat* a_src[SA];
        bool a_valid[SA];
#pragma clang loop unroll(full)
        for (int s = 0; s < SA; ++s) {
            int row = begin_row + a_r[s];
            a_valid[s] = row < end;
            row = min(row, end - 1);
            int source = GATHER ? int(lhs_indices[row]) : row;
            a_src[s] = x + size_t(source) * K + a_c[s];
        }
        simdgroup_float8x8 acc[TM][TN];
#pragma clang loop unroll(full)
        for (int i = 0; i < TM; ++i)
#pragma clang loop unroll(full)
            for (int j = 0; j < TN; ++j)
                acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        for (int k0 = 0; k0 < K; k0 += BK) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
#pragma clang loop unroll(full)
            for (int s = 0; s < SA; ++s) {
                threadgroup bfloat* dst = As + a_r[s] * LDS + a_c[s];
                if (BK == 64) {
                    bfloat8v value = bfloat8v(0);
                    if (a_valid[s])
                        value = *(device const bfloat8v*)(a_src[s] + k0);
                    *(threadgroup bfloat8v*)dst = value;
                } else {
                    bfloat4 value = bfloat4(0);
                    if (a_valid[s])
                        value = *(device const bfloat4*)(a_src[s] + k0);
                    *(threadgroup bfloat4*)dst = value;
                }
            }
            const int group = k0 / 64;
#pragma clang loop unroll(full)
            for (int s = 0; s < SB; ++s) {
                threadgroup bfloat* dst = Bs + b_r[s] * LDS + b_c[s];
                size_t scale_index = weight_rows[s] * (K / 64) + group;
                float scale = float(projection == 0 ? scales0[scale_index] : scales1[scale_index]);
                float bias = float(projection == 0 ? biases0[scale_index] : biases1[scale_index]);
                if (BK == 64) {
                    bfloat8v value = bfloat8v(0);
                    if (b_valid[s]) {
                        uint2 q = *(device const uint2*)(bq_src[s] + k0 / 4);
                        float4 low = float4(
                            float(q.x & 0xff),
                            float((q.x >> 8) & 0xff),
                            float((q.x >> 16) & 0xff),
                            float(q.x >> 24)) * scale + bias;
                        float4 high = float4(
                            float(q.y & 0xff),
                            float((q.y >> 8) & 0xff),
                            float((q.y >> 16) & 0xff),
                            float(q.y >> 24)) * scale + bias;
                        value = bfloat8v(bfloat4(low), bfloat4(high));
                    }
                    *(threadgroup bfloat8v*)dst = value;
                } else {
                    bfloat4 value = bfloat4(0);
                    if (b_valid[s]) {
                        uint q = bq_src[s][k0 / 4];
                        float4 dequantized = float4(
                            float(q & 0xff),
                            float((q >> 8) & 0xff),
                            float((q >> 16) & 0xff),
                            float(q >> 24)) * scale + bias;
                        value = bfloat4(dequantized);
                    }
                    *(threadgroup bfloat4*)dst = value;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const threadgroup bfloat* a_base = As + (tm + fm) * LDS + fn;
            const threadgroup bfloat* b_base = Bs + (tn + fn) * LDS + fm;
#pragma clang loop unroll(full)
            for (int kk = 0; kk < BK; kk += 8) {
                simdgroup_float8x8 a[TM], b[TN];
                simdgroup_barrier(mem_flags::mem_none);
#pragma clang loop unroll(full)
                for (int i = 0; i < TM; ++i) {
                    if (LIVE && tm + i * 8 * WM >= live_rows) continue;
                    const threadgroup bfloat* ap = a_base + (i * 8 * WM) * LDS + kk;
                    reinterpret_cast<thread float2&>(a[i].thread_elements()) =
                        float2(float(ap[0]), float(ap[1]));
                }
                simdgroup_barrier(mem_flags::mem_none);
#pragma clang loop unroll(full)
                for (int j = 0; j < TN; ++j) {
                    const threadgroup bfloat* bp = b_base + (j * 8 * WN) * LDS + kk;
                    reinterpret_cast<thread float2&>(b[j].thread_elements()) =
                        float2(float(bp[0]), float(bp[LDS]));
                }
                simdgroup_barrier(mem_flags::mem_none);
#pragma clang loop unroll(full)
                for (int i = 0; i < TM; ++i) {
                    if (LIVE && tm + i * 8 * WM >= live_rows) continue;
#pragma clang loop unroll(full)
                    for (int jj = 0; jj < TN; ++jj) {
                        const int j = (i % 2) ? (TN - 1 - jj) : jj;
                        simdgroup_multiply_accumulate(acc[i][j], a[i], b[j], acc[i][j]);
                    }
                }
            }
        }
#pragma clang loop unroll(full)
        for (int i = 0; i < TM; ++i) {
#pragma clang loop unroll(full)
            for (int j = 0; j < TN; ++j) {
                auto elements = acc[i][j].thread_elements();
                const int row = begin_row + tm + i * 8 * WM + fm;
                const int column = n0 + tn + j * 8 * WN + fn;
                if (row >= end) continue;
#pragma clang loop unroll(full)
                for (int c = 0; c < 2; ++c) {
                    int n = column + c;
                    if (n < N) out[size_t(row) * N + n] = bfloat(elements[c]);
                }
            }
        }
    }
};
if (ADAPTIVE && end - begin <= 32) compute_rows(metal::integral_constant<int, 32>{});
else if (ADAPTIVE && end - begin <= 48) compute_rows(metal::integral_constant<int, 48>{});
else compute_rows(metal::integral_constant<int, BM>{});
"#,
            MetalKernelOptions {
                ensure_row_contiguous: true,
                ..Default::default()
            },
        )?;
        let mut output_specs = vec![MetalKernelOutput {
            shape: vec![rows, outputs],
            dtype: Dtype::Bfloat16,
        }];
        output_specs.push(MetalKernelOutput {
            shape: if pair { vec![rows, outputs] } else { vec![1] },
            dtype: Dtype::Bfloat16,
        });
        let mut kernel_outputs = unsafe {
            // SAFETY: each active expert/projection/column tile writes only its sorted rows and
            // reads clamped, in-bounds Q8 weights and activation rows; invalid lanes are zeroed.
            kernel.apply(
                &[
                    x,
                    &self.weight,
                    &self.scales,
                    &self.biases,
                    &other.weight,
                    &other.scales,
                    &other.biases,
                    ids,
                    lhs_indices,
                ],
                &output_specs,
                (
                    (outputs + BN - 1) / BN * THREADS,
                    experts,
                    if pair { 2 } else { 1 },
                ),
                (THREADS, 1, 1),
                fast::MetalKernelApplyOptions {
                    template_args: vec![
                        ("BM".into(), TemplateArg::Int(tile_rows)),
                        ("BK".into(), TemplateArg::Int(block_k)),
                        ("K".into(), TemplateArg::Int(inputs)),
                        ("N".into(), TemplateArg::Int(outputs)),
                        ("M".into(), TemplateArg::Int(rows)),
                        ("GATHER".into(), TemplateArg::Bool(gather_rows)),
                        ("PAIR".into(), TemplateArg::Bool(pair)),
                        ("ADAPTIVE".into(), TemplateArg::Bool(adaptive)),
                        ("LIVE".into(), TemplateArg::Bool(live)),
                    ],
                    ..Default::default()
                },
            )?
        };
        kernel_outputs.truncate(if pair { 2 } else { 1 });
        Ok(kernel_outputs)
    }

    fn gather_tiled_swiglu_with_rows(
        &self,
        other: &GroupedLinear,
        x: &Array,
        ids: &Array,
        lhs_indices: Option<&Array>,
        tile_rows: i32,
    ) -> Result<Array> {
        const BN: i32 = 64;
        const THREADS: i32 = 256;
        let experts = self.weight.shape()[0];
        let outputs = self.weight.shape()[1];
        let inputs = x.shape().last().copied().unwrap_or(0);
        let rows = ids.shape()[0];
        let gather_rows = lhs_indices.is_some();
        let lhs_indices = lhs_indices.unwrap_or(ids);
        let kernel = MetalKernel::new(
            "giga_moe_sorted_q8_gate_up_swiglu_bn64",
            &[
                "x",
                "gate_w",
                "gate_scales",
                "gate_biases",
                "up_w",
                "up_scales",
                "up_biases",
                "ids",
                "lhs_indices",
            ],
            &["out"],
            r#"
// Tile structure adapted from motionbricks-mlx/model-rs gemm_mma (Apache-2.0).
// Modifications Copyright 2026 The motionbricks-mlx Authors (see its NOTICE).
// Original model Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES, Apache-2.0.
// MLX sigmoid expression from oxiglade/mlx-rs and oMLX (Apache-2.0).
constexpr int BN = 64;
constexpr int BK = 32;
constexpr int WM = 2;
constexpr int WN = 4;
constexpr int NT = WM * WN * 32;
constexpr int TM = BM / (8 * WM);
constexpr int TN = BN / (8 * WN);
constexpr int LDS = BK + 8;
constexpr int SA = BM * BK / 4 / NT;
constexpr int SB = BN * BK / 4 / NT;
threadgroup bfloat As[BM * LDS];
threadgroup bfloat GateBs[BN * LDS];
threadgroup bfloat UpBs[BN * LDS];
threadgroup int bounds[2];
const uint tid = thread_index_in_threadgroup;
const int expert = threadgroup_position_in_grid.y;
if (tid == 0) {
    int low = 0;
    int high = M;
    while (low < high) {
        int middle = (low + high) / 2;
        if (int(ids[middle]) < expert) low = middle + 1;
        else high = middle;
    }
    bounds[0] = low;
    high = M;
    while (low < high) {
        int middle = (low + high) / 2;
        if (int(ids[middle]) <= expert) low = middle + 1;
        else high = middle;
    }
    bounds[1] = low;
}
threadgroup_barrier(mem_flags::mem_threadgroup);
const int begin = bounds[0];
const int end = bounds[1];
if (begin == end) return;
const int n0 = threadgroup_position_in_grid.x * BN;
const uint sg = simdgroup_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const short qid = short(lane) / 4;
const short fm = (qid & 4) + ((short(lane) / 2) % 4);
const short fn = (qid & 2) * 2 + (short(lane) % 2) * 2;
const short tm = 8 * (short(sg) / WN);
const short tn = 8 * (short(sg) % WN);
int a_r[SA], a_c[SA], b_r[SB], b_c[SB];
device const uint* gate_bq_src[SB];
device const uint* up_bq_src[SB];
size_t weight_rows[SB];
bool b_valid[SB];
#pragma clang loop unroll(full)
for (int s = 0; s < SA; ++s) {
    int i = tid + s * NT;
    a_r[s] = i / (BK / 4);
    a_c[s] = (i % (BK / 4)) * 4;
}
#pragma clang loop unroll(full)
for (int s = 0; s < SB; ++s) {
    int i = tid + s * NT;
    b_r[s] = i / (BK / 4);
    b_c[s] = (i % (BK / 4)) * 4;
    b_valid[s] = n0 + b_r[s] < N;
    int row = min(n0 + b_r[s], N - 1);
    size_t weight_row = size_t(expert) * N + row;
    weight_rows[s] = weight_row;
    gate_bq_src[s] = gate_w + weight_row * (K / 4) + b_c[s] / 4;
    up_bq_src[s] = up_w + weight_row * (K / 4) + b_c[s] / 4;
}
const threadgroup bfloat* a_base = As + (tm + fm) * LDS + fn;
const threadgroup bfloat* gate_b_base = GateBs + (tn + fn) * LDS + fm;
const threadgroup bfloat* up_b_base = UpBs + (tn + fn) * LDS + fm;
for (int begin_row = begin; begin_row < end; begin_row += BM) {
    device const bfloat* a_src[SA];
    bool a_valid[SA];
#pragma clang loop unroll(full)
    for (int s = 0; s < SA; ++s) {
        int row = begin_row + a_r[s];
        a_valid[s] = row < end;
        row = min(row, end - 1);
        int source = GATHER ? int(lhs_indices[row]) : row;
        a_src[s] = x + size_t(source) * K + a_c[s];
    }
    simdgroup_float8x8 gate_acc[TM][TN];
    simdgroup_float8x8 up_acc[TM][TN];
#pragma clang loop unroll(full)
    for (int i = 0; i < TM; ++i)
#pragma clang loop unroll(full)
        for (int j = 0; j < TN; ++j) {
            gate_acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            up_acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
    for (int k0 = 0; k0 < K; k0 += BK) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
#pragma clang loop unroll(full)
        for (int s = 0; s < SA; ++s) {
            bfloat4 value = bfloat4(0);
            if (a_valid[s])
                value = *(device const bfloat4*)(a_src[s] + k0);
            *(threadgroup bfloat4*)(As + a_r[s] * LDS + a_c[s]) = value;
        }
        const int group = k0 / 64;
#pragma clang loop unroll(full)
        for (int s = 0; s < SB; ++s) {
            bfloat4 gate_value = bfloat4(0);
            bfloat4 up_value = bfloat4(0);
            if (b_valid[s]) {
                uint gate_q = gate_bq_src[s][k0 / 4];
                uint up_q = up_bq_src[s][k0 / 4];
                size_t scale_index = weight_rows[s] * (K / 64) + group;
                float gate_scale = float(gate_scales[scale_index]);
                float gate_bias = float(gate_biases[scale_index]);
                float up_scale = float(up_scales[scale_index]);
                float up_bias = float(up_biases[scale_index]);
                float4 gate_dequantized = float4(
                    float(gate_q & 0xff),
                    float((gate_q >> 8) & 0xff),
                    float((gate_q >> 16) & 0xff),
                    float(gate_q >> 24)) * gate_scale + gate_bias;
                float4 up_dequantized = float4(
                    float(up_q & 0xff),
                    float((up_q >> 8) & 0xff),
                    float((up_q >> 16) & 0xff),
                    float(up_q >> 24)) * up_scale + up_bias;
                gate_value = bfloat4(gate_dequantized);
                up_value = bfloat4(up_dequantized);
            }
            *(threadgroup bfloat4*)(GateBs + b_r[s] * LDS + b_c[s]) = gate_value;
            *(threadgroup bfloat4*)(UpBs + b_r[s] * LDS + b_c[s]) = up_value;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
#pragma clang loop unroll(full)
        for (int kk = 0; kk < BK; kk += 8) {
            simdgroup_float8x8 a[TM], gate_b[TN], up_b[TN];
            simdgroup_barrier(mem_flags::mem_none);
#pragma clang loop unroll(full)
            for (int i = 0; i < TM; ++i) {
                const threadgroup bfloat* ap = a_base + (i * 8 * WM) * LDS + kk;
                reinterpret_cast<thread float2&>(a[i].thread_elements()) =
                    float2(float(ap[0]), float(ap[1]));
            }
            simdgroup_barrier(mem_flags::mem_none);
#pragma clang loop unroll(full)
            for (int j = 0; j < TN; ++j) {
                const threadgroup bfloat* gate_bp = gate_b_base + (j * 8 * WN) * LDS + kk;
                const threadgroup bfloat* up_bp = up_b_base + (j * 8 * WN) * LDS + kk;
                reinterpret_cast<thread float2&>(gate_b[j].thread_elements()) =
                    float2(float(gate_bp[0]), float(gate_bp[LDS]));
                reinterpret_cast<thread float2&>(up_b[j].thread_elements()) =
                    float2(float(up_bp[0]), float(up_bp[LDS]));
            }
            simdgroup_barrier(mem_flags::mem_none);
#pragma clang loop unroll(full)
            for (int i = 0; i < TM; ++i) {
#pragma clang loop unroll(full)
                for (int jj = 0; jj < TN; ++jj) {
                    const int j = (i % 2) ? (TN - 1 - jj) : jj;
                    simdgroup_multiply_accumulate(
                        gate_acc[i][j], a[i], gate_b[j], gate_acc[i][j]);
                    simdgroup_multiply_accumulate(
                        up_acc[i][j], a[i], up_b[j], up_acc[i][j]);
                }
            }
        }
    }
#pragma clang loop unroll(full)
    for (int i = 0; i < TM; ++i) {
#pragma clang loop unroll(full)
        for (int j = 0; j < TN; ++j) {
            auto gate_elements = gate_acc[i][j].thread_elements();
            auto up_elements = up_acc[i][j].thread_elements();
            const int row = begin_row + tm + i * 8 * WM + fm;
            const int column = n0 + tn + j * 8 * WN + fn;
            if (row >= end) continue;
#pragma clang loop unroll(full)
            for (int c = 0; c < 2; ++c) {
                int n = column + c;
                if (n < N) {
                    bfloat gate = min(bfloat(gate_elements[c]), bfloat(10.0f));
                    bfloat up = min(
                        max(bfloat(up_elements[c]), bfloat(-10.0f)), bfloat(10.0f));
                    bfloat y = 1 / (1 + metal::precise::exp(metal::abs(gate)));
                    bfloat sigmoid = gate < 0 ? y : 1 - y;
                    bfloat silu = gate * sigmoid;
                    out[size_t(row) * N + n] = silu * up;
                }
            }
        }
    }
}
"#,
            MetalKernelOptions {
                ensure_row_contiguous: true,
                ..Default::default()
            },
        )?;
        let mut outputs = unsafe {
            // SAFETY: active expert/column tiles write only sorted rows; activation and Q8 reads
            // use clamped in-bounds addresses, invalid lanes are zeroed, and both projections
            // have identical checked shapes before this kernel is selected.
            kernel.apply(
                &[
                    x,
                    &self.weight,
                    &self.scales,
                    &self.biases,
                    &other.weight,
                    &other.scales,
                    &other.biases,
                    ids,
                    lhs_indices,
                ],
                &[MetalKernelOutput {
                    shape: vec![rows, outputs],
                    dtype: Dtype::Bfloat16,
                }],
                ((outputs + BN - 1) / BN * THREADS, experts, 1),
                (THREADS, 1, 1),
                fast::MetalKernelApplyOptions {
                    template_args: vec![
                        ("BM".into(), TemplateArg::Int(tile_rows)),
                        ("K".into(), TemplateArg::Int(inputs)),
                        ("N".into(), TemplateArg::Int(outputs)),
                        ("M".into(), TemplateArg::Int(rows)),
                        ("GATHER".into(), TemplateArg::Bool(gather_rows)),
                    ],
                    ..Default::default()
                },
            )?
        };
        Ok(outputs.remove(0))
    }

    fn gather_tiled_whole(
        &self,
        up: &GroupedLinear,
        down: &GroupedLinear,
        x: &Array,
        ids: &Array,
        lhs_indices: Option<&Array>,
    ) -> Result<Option<Array>> {
        static WHOLE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let whole =
            *WHOLE.get_or_init(|| std::env::var("GIGA_MOE_Q8_SWIGLU").as_deref() == Ok("whole"));
        let rows = ids.shape()[0];
        let experts = self.weight.shape()[0];
        if !whole
            || !tiled_q8_enabled()
            || rows < experts * 8
            || self.weight.shape() != up.weight.shape()
            || self.scales.shape() != up.scales.shape()
            || self.biases.shape() != up.biases.shape()
            || down.weight.shape()[0] != experts
            || down.weight.shape()[2] * 4 != self.weight.shape()[1]
        {
            return Ok(None);
        }
        let tile_rows = tiled_tile_rows(rows, experts);
        self.gather_tiled_whole_with_rows(up, down, x, ids, lhs_indices, tile_rows)
            .map(Some)
    }

    fn gather_tiled_whole_with_rows(
        &self,
        up: &GroupedLinear,
        down: &GroupedLinear,
        x: &Array,
        ids: &Array,
        lhs_indices: Option<&Array>,
        tile_rows: i32,
    ) -> Result<Array> {
        const THREADS: i32 = 256;
        let experts = self.weight.shape()[0];
        let intermediate = self.weight.shape()[1];
        let inputs = x.shape().last().copied().unwrap_or(0);
        let hidden = down.weight.shape()[1];
        let rows = ids.shape()[0];
        let gather_rows = lhs_indices.is_some();
        let lhs_indices = lhs_indices.unwrap_or(ids);
        let kernel = MetalKernel::new(
            "giga_moe_sorted_q8_whole_expert_bn64",
            &[
                "x",
                "gate_w",
                "gate_scales",
                "gate_biases",
                "up_w",
                "up_scales",
                "up_biases",
                "down_w",
                "down_scales",
                "down_biases",
                "ids",
                "lhs_indices",
            ],
            &["out", "hidden"],
            r#"
// Tile structure adapted from motionbricks-mlx/model-rs gemm_mma (Apache-2.0).
// Modifications Copyright 2026 The motionbricks-mlx Authors (see its NOTICE).
// Original model Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES, Apache-2.0.
// MLX sigmoid expression from oxiglade/mlx-rs and oMLX (Apache-2.0).
constexpr int BN = 64;
constexpr int BK = 32;
constexpr int WM = 2;
constexpr int WN = 4;
constexpr int NT = WM * WN * 32;
constexpr int TM = BM / (8 * WM);
constexpr int TN = BN / (8 * WN);
constexpr int LDS = BK + 8;
constexpr int SA = BM * BK / 4 / NT;
constexpr int SB = BN * BK / 4 / NT;
threadgroup bfloat As[BM * LDS];
threadgroup bfloat GateBs[BN * LDS];
threadgroup bfloat UpBs[BN * LDS];
threadgroup int bounds[2];
const uint tid = thread_index_in_threadgroup;
const int expert = threadgroup_position_in_grid.y;
if (tid == 0) {
    int low = 0;
    int high = M;
    while (low < high) {
        int middle = (low + high) / 2;
        if (int(ids[middle]) < expert) low = middle + 1;
        else high = middle;
    }
    bounds[0] = low;
    high = M;
    while (low < high) {
        int middle = (low + high) / 2;
        if (int(ids[middle]) <= expert) low = middle + 1;
        else high = middle;
    }
    bounds[1] = low;
}
threadgroup_barrier(mem_flags::mem_threadgroup);
const int begin = bounds[0];
const int end = bounds[1];
if (begin == end) return;
const uint sg = simdgroup_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const short qid = short(lane) / 4;
const short fm = (qid & 4) + ((short(lane) / 2) % 4);
const short fn = (qid & 2) * 2 + (short(lane) % 2) * 2;
const short tm = 8 * (short(sg) / WN);
const short tn = 8 * (short(sg) % WN);
int a_r[SA], a_c[SA], b_r[SB], b_c[SB];
#pragma clang loop unroll(full)
for (int s = 0; s < SA; ++s) {
    int i = tid + s * NT;
    a_r[s] = i / (BK / 4);
    a_c[s] = (i % (BK / 4)) * 4;
}
#pragma clang loop unroll(full)
for (int s = 0; s < SB; ++s) {
    int i = tid + s * NT;
    b_r[s] = i / (BK / 4);
    b_c[s] = (i % (BK / 4)) * 4;
}
const threadgroup bfloat* a_base = As + (tm + fm) * LDS + fn;
const threadgroup bfloat* gate_b_base = GateBs + (tn + fn) * LDS + fm;
const threadgroup bfloat* up_b_base = UpBs + (tn + fn) * LDS + fm;
for (int n0 = 0; n0 < NI; n0 += BN) {
    device const uint* gate_bq_src[SB];
    device const uint* up_bq_src[SB];
    size_t weight_rows[SB];
    bool b_valid[SB];
#pragma clang loop unroll(full)
    for (int s = 0; s < SB; ++s) {
        b_valid[s] = n0 + b_r[s] < NI;
        int row = min(n0 + b_r[s], NI - 1);
        size_t weight_row = size_t(expert) * NI + row;
        weight_rows[s] = weight_row;
        gate_bq_src[s] = gate_w + weight_row * (K / 4) + b_c[s] / 4;
        up_bq_src[s] = up_w + weight_row * (K / 4) + b_c[s] / 4;
    }
    for (int begin_row = begin; begin_row < end; begin_row += BM) {
        device const bfloat* a_src[SA];
        bool a_valid[SA];
#pragma clang loop unroll(full)
        for (int s = 0; s < SA; ++s) {
            int row = begin_row + a_r[s];
            a_valid[s] = row < end;
            row = min(row, end - 1);
            int source = GATHER ? int(lhs_indices[row]) : row;
            a_src[s] = x + size_t(source) * K + a_c[s];
        }
        simdgroup_float8x8 gate_acc[TM][TN];
        simdgroup_float8x8 up_acc[TM][TN];
#pragma clang loop unroll(full)
        for (int i = 0; i < TM; ++i)
#pragma clang loop unroll(full)
            for (int j = 0; j < TN; ++j) {
                gate_acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                up_acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            }
        for (int k0 = 0; k0 < K; k0 += BK) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
#pragma clang loop unroll(full)
            for (int s = 0; s < SA; ++s) {
                bfloat4 value = bfloat4(0);
                if (a_valid[s])
                    value = *(device const bfloat4*)(a_src[s] + k0);
                *(threadgroup bfloat4*)(As + a_r[s] * LDS + a_c[s]) = value;
            }
            const int group = k0 / 64;
#pragma clang loop unroll(full)
            for (int s = 0; s < SB; ++s) {
                bfloat4 gate_value = bfloat4(0);
                bfloat4 up_value = bfloat4(0);
                if (b_valid[s]) {
                    uint gate_q = gate_bq_src[s][k0 / 4];
                    uint up_q = up_bq_src[s][k0 / 4];
                    size_t scale_index = weight_rows[s] * (K / 64) + group;
                    float4 gate_dequantized = float4(
                        float(gate_q & 0xff),
                        float((gate_q >> 8) & 0xff),
                        float((gate_q >> 16) & 0xff),
                        float(gate_q >> 24)) * float(gate_scales[scale_index])
                        + float(gate_biases[scale_index]);
                    float4 up_dequantized = float4(
                        float(up_q & 0xff),
                        float((up_q >> 8) & 0xff),
                        float((up_q >> 16) & 0xff),
                        float(up_q >> 24)) * float(up_scales[scale_index])
                        + float(up_biases[scale_index]);
                    gate_value = bfloat4(gate_dequantized);
                    up_value = bfloat4(up_dequantized);
                }
                *(threadgroup bfloat4*)(GateBs + b_r[s] * LDS + b_c[s]) = gate_value;
                *(threadgroup bfloat4*)(UpBs + b_r[s] * LDS + b_c[s]) = up_value;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
#pragma clang loop unroll(full)
            for (int kk = 0; kk < BK; kk += 8) {
                simdgroup_float8x8 a[TM], gate_b[TN], up_b[TN];
                simdgroup_barrier(mem_flags::mem_none);
#pragma clang loop unroll(full)
                for (int i = 0; i < TM; ++i) {
                    const threadgroup bfloat* ap = a_base + (i * 8 * WM) * LDS + kk;
                    reinterpret_cast<thread float2&>(a[i].thread_elements()) =
                        float2(float(ap[0]), float(ap[1]));
                }
                simdgroup_barrier(mem_flags::mem_none);
#pragma clang loop unroll(full)
                for (int j = 0; j < TN; ++j) {
                    const threadgroup bfloat* gate_bp =
                        gate_b_base + (j * 8 * WN) * LDS + kk;
                    const threadgroup bfloat* up_bp = up_b_base + (j * 8 * WN) * LDS + kk;
                    reinterpret_cast<thread float2&>(gate_b[j].thread_elements()) =
                        float2(float(gate_bp[0]), float(gate_bp[LDS]));
                    reinterpret_cast<thread float2&>(up_b[j].thread_elements()) =
                        float2(float(up_bp[0]), float(up_bp[LDS]));
                }
                simdgroup_barrier(mem_flags::mem_none);
#pragma clang loop unroll(full)
                for (int i = 0; i < TM; ++i) {
#pragma clang loop unroll(full)
                    for (int jj = 0; jj < TN; ++jj) {
                        const int j = (i % 2) ? (TN - 1 - jj) : jj;
                        simdgroup_multiply_accumulate(
                            gate_acc[i][j], a[i], gate_b[j], gate_acc[i][j]);
                        simdgroup_multiply_accumulate(
                            up_acc[i][j], a[i], up_b[j], up_acc[i][j]);
                    }
                }
            }
        }
#pragma clang loop unroll(full)
        for (int i = 0; i < TM; ++i) {
#pragma clang loop unroll(full)
            for (int j = 0; j < TN; ++j) {
                auto gate_elements = gate_acc[i][j].thread_elements();
                auto up_elements = up_acc[i][j].thread_elements();
                const int row = begin_row + tm + i * 8 * WM + fm;
                const int column = n0 + tn + j * 8 * WN + fn;
                if (row >= end) continue;
#pragma clang loop unroll(full)
                for (int c = 0; c < 2; ++c) {
                    int n = column + c;
                    if (n < NI) {
                        bfloat gate = min(bfloat(gate_elements[c]), bfloat(10.0f));
                        bfloat up = min(
                            max(bfloat(up_elements[c]), bfloat(-10.0f)), bfloat(10.0f));
                        bfloat y = 1 / (1 + metal::precise::exp(metal::abs(gate)));
                        bfloat sigmoid = gate < 0 ? y : 1 - y;
                        bfloat silu = gate * sigmoid;
                        hidden[size_t(row) * NI + n] = silu * up;
                    }
                }
            }
        }
    }
}
threadgroup_barrier(mem_flags::mem_device);
for (int n0 = 0; n0 < H; n0 += BN) {
    device const uint* down_bq_src[SB];
    size_t weight_rows[SB];
    bool b_valid[SB];
#pragma clang loop unroll(full)
    for (int s = 0; s < SB; ++s) {
        b_valid[s] = n0 + b_r[s] < H;
        int row = min(n0 + b_r[s], H - 1);
        size_t weight_row = size_t(expert) * H + row;
        weight_rows[s] = weight_row;
        down_bq_src[s] = down_w + weight_row * (NI / 4) + b_c[s] / 4;
    }
    for (int begin_row = begin; begin_row < end; begin_row += BM) {
        device const bfloat* a_src[SA];
        bool a_valid[SA];
#pragma clang loop unroll(full)
        for (int s = 0; s < SA; ++s) {
            int row = begin_row + a_r[s];
            a_valid[s] = row < end;
            row = min(row, end - 1);
            a_src[s] = hidden + size_t(row) * NI + a_c[s];
        }
        simdgroup_float8x8 acc[TM][TN];
#pragma clang loop unroll(full)
        for (int i = 0; i < TM; ++i)
#pragma clang loop unroll(full)
            for (int j = 0; j < TN; ++j)
                acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        for (int k0 = 0; k0 < NI; k0 += BK) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
#pragma clang loop unroll(full)
            for (int s = 0; s < SA; ++s) {
                bfloat4 value = bfloat4(0);
                if (a_valid[s])
                    value = *(device const bfloat4*)(a_src[s] + k0);
                *(threadgroup bfloat4*)(As + a_r[s] * LDS + a_c[s]) = value;
            }
            const int group = k0 / 64;
#pragma clang loop unroll(full)
            for (int s = 0; s < SB; ++s) {
                bfloat4 value = bfloat4(0);
                if (b_valid[s]) {
                    uint q = down_bq_src[s][k0 / 4];
                    size_t scale_index = weight_rows[s] * (NI / 64) + group;
                    float4 dequantized = float4(
                        float(q & 0xff),
                        float((q >> 8) & 0xff),
                        float((q >> 16) & 0xff),
                        float(q >> 24)) * float(down_scales[scale_index])
                        + float(down_biases[scale_index]);
                    value = bfloat4(dequantized);
                }
                *(threadgroup bfloat4*)(GateBs + b_r[s] * LDS + b_c[s]) = value;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
#pragma clang loop unroll(full)
            for (int kk = 0; kk < BK; kk += 8) {
                simdgroup_float8x8 a[TM], b[TN];
                simdgroup_barrier(mem_flags::mem_none);
#pragma clang loop unroll(full)
                for (int i = 0; i < TM; ++i) {
                    const threadgroup bfloat* ap = a_base + (i * 8 * WM) * LDS + kk;
                    reinterpret_cast<thread float2&>(a[i].thread_elements()) =
                        float2(float(ap[0]), float(ap[1]));
                }
                simdgroup_barrier(mem_flags::mem_none);
#pragma clang loop unroll(full)
                for (int j = 0; j < TN; ++j) {
                    const threadgroup bfloat* bp = gate_b_base + (j * 8 * WN) * LDS + kk;
                    reinterpret_cast<thread float2&>(b[j].thread_elements()) =
                        float2(float(bp[0]), float(bp[LDS]));
                }
                simdgroup_barrier(mem_flags::mem_none);
#pragma clang loop unroll(full)
                for (int i = 0; i < TM; ++i) {
#pragma clang loop unroll(full)
                    for (int jj = 0; jj < TN; ++jj) {
                        const int j = (i % 2) ? (TN - 1 - jj) : jj;
                        simdgroup_multiply_accumulate(acc[i][j], a[i], b[j], acc[i][j]);
                    }
                }
            }
        }
#pragma clang loop unroll(full)
        for (int i = 0; i < TM; ++i) {
#pragma clang loop unroll(full)
            for (int j = 0; j < TN; ++j) {
                auto elements = acc[i][j].thread_elements();
                const int row = begin_row + tm + i * 8 * WM + fm;
                const int column = n0 + tn + j * 8 * WN + fn;
                if (row >= end) continue;
#pragma clang loop unroll(full)
                for (int c = 0; c < 2; ++c) {
                    int n = column + c;
                    if (n < H) out[size_t(row) * H + n] = bfloat(elements[c]);
                }
            }
        }
    }
}
"#,
            MetalKernelOptions {
                ensure_row_contiguous: true,
                ..Default::default()
            },
        )?;
        let mut outputs = unsafe {
            // SAFETY: one threadgroup owns each expert's sorted rows. All weight and activation
            // addresses are clamped in bounds, invalid lanes are zeroed, the hidden scratch has
            // one row per sorted slot, and a device-memory barrier orders hidden before down.
            kernel.apply(
                &[
                    x,
                    &self.weight,
                    &self.scales,
                    &self.biases,
                    &up.weight,
                    &up.scales,
                    &up.biases,
                    &down.weight,
                    &down.scales,
                    &down.biases,
                    ids,
                    lhs_indices,
                ],
                &[
                    MetalKernelOutput {
                        shape: vec![rows, hidden],
                        dtype: Dtype::Bfloat16,
                    },
                    MetalKernelOutput {
                        shape: vec![rows, intermediate],
                        dtype: Dtype::Bfloat16,
                    },
                ],
                (THREADS, experts, 1),
                (THREADS, 1, 1),
                fast::MetalKernelApplyOptions {
                    template_args: vec![
                        ("BM".into(), TemplateArg::Int(tile_rows)),
                        ("K".into(), TemplateArg::Int(inputs)),
                        ("NI".into(), TemplateArg::Int(intermediate)),
                        ("H".into(), TemplateArg::Int(hidden)),
                        ("M".into(), TemplateArg::Int(rows)),
                        ("GATHER".into(), TemplateArg::Bool(gather_rows)),
                    ],
                    ..Default::default()
                },
            )?
        };
        outputs.truncate(1);
        Ok(outputs.remove(0))
    }

    fn gather_m1_combine_outputs(
        &self,
        hidden: &Array,
        ids: &Array,
        weights: &Array,
        write_rows: bool,
    ) -> Result<Vec<Array>> {
        if hidden.ndim() != 3
            || hidden.shape()[0] != EXPERTS_PER_TOKEN as i32
            || hidden.shape()[1] != 1
            || hidden.dtype() != Dtype::Bfloat16
            || ids.shape() != [EXPERTS_PER_TOKEN as i32]
            || ids.dtype() != Dtype::Uint32
            || weights.shape() != [EXPERTS_PER_TOKEN as i32]
            || weights.dtype() != Dtype::Float32
        {
            return Err(Exception::custom(
                "M=1 down/combine requires eight BF16 rows, u32 IDs, and FP32 weights",
            ));
        }
        let inputs = hidden.shape()[2];
        let experts = self.weight.shape()[0];
        let outputs = self.weight.shape()[1];
        if self.weight.ndim() != 3
            || self.weight.shape()[2] * 4 != inputs
            || inputs % 64 != 0
            || self.scales.shape() != [experts, outputs, inputs / 64]
            || self.biases.shape() != self.scales.shape()
            || self.scales.dtype() != Dtype::Bfloat16
            || self.biases.dtype() != Dtype::Bfloat16
        {
            return Err(Exception::custom(
                "invalid grouped affine Q8 shapes for M=1 down/combine",
            ));
        }
        let kernel = MetalKernel::new(
            "giga_moe_m1_down_combine",
            &["hidden", "w", "scales", "biases", "ids", "route_weights"],
            &["out", "rows"],
            r#"
#pragma METAL fp math_mode(safe)
const uint lane = thread_index_in_simdgroup;
const uint slot = simdgroup_index_in_threadgroup;
const uint column = threadgroup_position_in_grid.x;
const uint expert = ids[slot];
const size_t weight_row = size_t(expert) * H + column;
const device uint* row = w + weight_row * (K / 4);
float total = 0.0f;
for (uint k = lane * 4; k < K; k += 128) {
    uint q = row[k / 4];
    float scale = float(scales[weight_row * (K / 64) + k / 64]);
    float bias = float(biases[weight_row * (K / 64) + k / 64]);
    bfloat4 value = bfloat4(float4(
        float(q & 0xff),
        float((q >> 8) & 0xff),
        float((q >> 16) & 0xff),
        float(q >> 24)) * scale + bias);
    bfloat4 input = *(device const bfloat4*)(hidden + slot * K + k);
    volatile float product = float(input.x) * float(value.x);
    total = product + total;
    product = float(input.y) * float(value.y);
    total = product + total;
    product = float(input.z) * float(value.z);
    total = product + total;
    product = float(input.w) * float(value.w);
    total = product + total;
}
bfloat expert_value = bfloat(simd_sum(total));
if (WRITE_ROWS && lane == 0) rows[slot * H + column] = expert_value;
threadgroup bfloat selected[8];
if (lane == 0) selected[slot] = expert_value;
threadgroup_barrier(mem_flags::mem_threadgroup);
if (thread_index_in_threadgroup == 0) {
    volatile float product = float(selected[0]) * route_weights[0];
    float routed = product;
    for (int i = 1; i < 8; ++i) {
        product = float(selected[i]) * route_weights[i];
        routed = product + routed;
    }
    out[column] = bfloat(routed);
}
"#,
            MetalKernelOptions {
                ensure_row_contiguous: true,
                ..Default::default()
            },
        )?;
        let kernel_outputs = unsafe {
            // SAFETY: each threadgroup owns one output column and eight valid selected experts.
            // SIMD lanes read only k < K at four-element alignment, and one lane writes each row.
            kernel.apply(
                &[
                    hidden,
                    &self.weight,
                    &self.scales,
                    &self.biases,
                    ids,
                    weights,
                ],
                &[
                    MetalKernelOutput {
                        shape: vec![outputs],
                        dtype: Dtype::Bfloat16,
                    },
                    MetalKernelOutput {
                        shape: if write_rows {
                            vec![EXPERTS_PER_TOKEN as i32, outputs]
                        } else {
                            vec![1]
                        },
                        dtype: Dtype::Bfloat16,
                    },
                ],
                (outputs * 256, 1, 1),
                (256, 1, 1),
                fast::MetalKernelApplyOptions {
                    template_args: vec![
                        ("K".into(), TemplateArg::Int(inputs)),
                        ("H".into(), TemplateArg::Int(outputs)),
                        ("WRITE_ROWS".into(), TemplateArg::Bool(write_rows)),
                    ],
                    ..Default::default()
                },
            )?
        };
        Ok(kernel_outputs)
    }

    fn gather_m1_combine(
        &self,
        hidden: &Array,
        ids: &Array,
        weights: &Array,
        write_rows: bool,
    ) -> Result<Array> {
        let mut outputs = self.gather_m1_combine_outputs(hidden, ids, weights, write_rows)?;
        Ok(outputs.remove(usize::from(write_rows)))
    }

    fn forward_one(&self, x: &Array, id: i32) -> Result<Array> {
        Ok(ops::quantized_matmul(
            x,
            self.weight.try_index(id)?,
            self.scales.try_index(id)?,
            Some(&self.biases.try_index(id)?),
            QuantizedMatmulOptions {
                mode: QuantizationMode::Affine,
                group_size: Some(64),
                bits: Some(8),
                transpose: true,
            },
        )?)
    }
}

fn gather_rhs_enabled(tokens: i32, warm_prefill: bool) -> bool {
    static FORCED: std::sync::OnceLock<Option<bool>> = std::sync::OnceLock::new();
    let forced = *FORCED.get_or_init(|| match std::env::var("GIGA_MOE_Q8_GATHER").as_deref() {
        Ok("rhs") => Some(true),
        Ok("stock") => Some(false),
        _ => None,
    });
    forced.unwrap_or(matches!(tokens, 128 | 512 | 1024) || (warm_prefill && tokens == 2048))
}

fn prefer_stock_rhs(tokens: i32, warm_prefill: bool) -> bool {
    matches!(tokens, 512 | 1024) || (warm_prefill && tokens == 2048)
}

fn live_q8_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var("GIGA_MOE_Q8_LIVE").as_deref() == Ok("on"))
}

fn large_tiled_eligible(rows: i32, experts: i32) -> bool {
    rows >= experts * 8
}

fn offset_down_eligible(rows: i32, experts: i32) -> bool {
    rows >= experts * 4 && rows < experts * 8
}

fn offset_down_enabled(rows: i32) -> bool {
    static MODE: std::sync::OnceLock<Option<bool>> = std::sync::OnceLock::new();
    let forced = *MODE.get_or_init(|| match std::env::var("GIGA_MOE_Q8_OFFSETS").as_deref() {
        Ok("down") => Some(true),
        Ok("stock") => Some(false),
        _ => None,
    });
    forced.unwrap_or(rows >= 768 && rows <= 1408)
}

fn stock_offset_down_enabled(rows: i32, warm_prefill: bool) -> bool {
    offset_down_enabled(rows) || (warm_prefill && rows == 4096)
}

fn offset_all_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var("GIGA_MOE_Q8_OFFSETS").as_deref() == Ok("all"))
}

fn stock_offset_all_enabled(tokens: i32, warm_prefill: bool) -> bool {
    offset_all_enabled() || matches!(tokens, 512 | 1024) || (warm_prefill && tokens == 2048)
}

fn expert_offsets(ids: &Array, experts: i32) -> Result<Array> {
    let rows = ids.shape()[0];
    let kernel = MetalKernel::new(
        "giga_moe_expert_offsets",
        &["ids"],
        &["offsets"],
        r#"
uint group = thread_position_in_grid.x;
if (group >= E) return;
int low = 0;
int high = M;
while (low < high) {
    int middle = (low + high) / 2;
    if (ids[middle] < group) low = middle + 1;
    else high = middle;
}
offsets[group] = low;
"#,
        MetalKernelOptions {
            ensure_row_contiguous: true,
            ..Default::default()
        },
    )?;
    let mut outputs = unsafe {
        // SAFETY: ids is sorted and each group writes one lower-bound offset in [0, M].
        kernel.apply(
            &[ids],
            &[MetalKernelOutput {
                shape: vec![experts],
                dtype: Dtype::Int32,
            }],
            (experts, 1, 1),
            (64, 1, 1),
            fast::MetalKernelApplyOptions {
                template_args: vec![
                    ("M".into(), TemplateArg::Int(rows)),
                    ("E".into(), TemplateArg::Int(experts)),
                ],
                ..Default::default()
            },
        )?
    };
    Ok(outputs.remove(0))
}

fn tiled_q8_enabled() -> bool {
    static TILED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *TILED.get_or_init(|| std::env::var("GIGA_MOE_Q8").as_deref() != Ok("mlx"))
}

fn tiled_tile_rows(rows: i32, experts: i32) -> i32 {
    if rows >= experts * 32 { 64 } else { 32 }
}

pub(crate) fn tiled_q8_dense(
    x: &Array,
    weight: &Array,
    scales: &Array,
    biases: &Array,
    tile_rows: i32,
) -> Result<Array> {
    if x.ndim() != 2 || x.dtype() != Dtype::Bfloat16 {
        return Err(Exception::custom(
            "dense tiled Q8 requires a BF16 [tokens, inputs] input",
        ));
    }
    if weight.ndim() != 2
        || scales.ndim() != 2
        || biases.ndim() != 2
        || weight.shape()[1] * 4 != x.shape()[1]
        || weight.shape()[0] != scales.shape()[0]
        || scales.shape() != biases.shape()
        || weight.shape()[1] != scales.shape()[1] * 16
    {
        return Err(Exception::custom(
            "invalid dense affine Q8 projection shapes",
        ));
    }
    let rows = x.shape()[0];
    if rows == 0 || ![32, 64].contains(&tile_rows) {
        return Err(Exception::custom(
            "dense tiled Q8 requires nonempty input and BM=32 or BM=64",
        ));
    }
    let grouped = GroupedLinear {
        weight: weight.reshape(&[1, weight.shape()[0], weight.shape()[1]])?,
        scales: scales.reshape(&[1, scales.shape()[0], scales.shape()[1]])?,
        biases: biases.reshape(&[1, biases.shape()[0], biases.shape()[1]])?,
    };
    let input = x.reshape(&[rows, 1, x.shape()[1]])?;
    let ids = Array::zeros::<u32>(&[rows])?;
    grouped.gather_tiled_with_rows(&input, &ids, None, tile_rows)
}

#[derive(Debug, Clone)]
struct GroupedExperts {
    gate_proj: GroupedLinear,
    up_proj: GroupedLinear,
    gate_up_proj: Option<GroupedLinear>,
    down_proj: GroupedLinear,
    zero_index: Array,
}

impl GroupedExperts {
    fn pack(experts: &[Mlp], pack_decode_gate_up: bool) -> Result<Self> {
        let (gate_proj, up_proj, gate_up_proj) = if pack_decode_gate_up {
            let (gate, up, packed) = GroupedLinear::pack_gate_up(experts)?;
            (gate, up, Some(packed))
        } else {
            (
                GroupedLinear::pack(experts, |expert| &expert.gate_proj)?,
                GroupedLinear::pack(experts, |expert| &expert.up_proj)?,
                None,
            )
        };
        Ok(Self {
            gate_proj,
            up_proj,
            gate_up_proj,
            down_proj: GroupedLinear::pack(experts, |expert| &expert.down_proj)?,
            zero_index: Array::from_slice(&[0_u32], &[1]),
        })
    }

    fn arrays(&self) -> Vec<Array> {
        let mut arrays = Vec::new();
        for projection in [
            Some(&self.gate_proj),
            Some(&self.up_proj),
            self.gate_up_proj.as_ref(),
            Some(&self.down_proj),
        ]
        .into_iter()
        .flatten()
        {
            arrays.extend(projection.arrays());
        }
        arrays
    }

    fn gather_hidden(&self, x: &Array, ids: &Array) -> Result<Array> {
        let input = x.reshape(&[1, 1, x.size() as i32])?;
        let (gate, up) = if let Some(gate_up_proj) = &self.gate_up_proj {
            let gate_up = gate_up_proj
                .gather_mlx(&input, ids, Some(&self.zero_index), false)?
                .reshape(&[EXPERTS_PER_TOKEN as i32, -1])?;
            let outputs = gate_up.shape()[1] / 2;
            (
                gate_up.try_index((.., ..outputs))?,
                gate_up.try_index((.., outputs..))?,
            )
        } else {
            (
                self.gate_proj
                    .gather(&input, ids, Some(&self.zero_index), false)?
                    .reshape(&[EXPERTS_PER_TOKEN as i32, -1])?,
                self.up_proj
                    .gather(&input, ids, Some(&self.zero_index), false)?
                    .reshape(&[EXPERTS_PER_TOKEN as i32, -1])?,
            )
        };
        clipped_swiglu(&gate, &up)?.reshape(&[EXPERTS_PER_TOKEN as i32, 1, -1])
    }

    fn forward_gather(&self, x: &Array, ids: &Array) -> Result<Array> {
        let hidden = self.gather_hidden(x, ids)?;
        self.down_proj
            .gather(&hidden, ids, None, false)?
            .reshape(&[EXPERTS_PER_TOKEN as i32, -1])
    }

    fn forward_gather_occupancy(&self, x: &Array, routing: &Routing) -> Result<Array> {
        let hidden = self.gather_hidden(x, &routing.ids)?;
        self.down_proj
            .gather_m1_combine(&hidden, &routing.ids, &routing.weights, false)
    }

    fn forward_gather_graph(&self, x: &Array, ids: &Array) -> Result<Array> {
        let input = x.reshape(&[1, 1, x.size() as i32])?;
        let gate = self
            .gate_proj
            .gather_mlx(&input, ids, Some(&self.zero_index), false)?
            .reshape(&[EXPERTS_PER_TOKEN as i32, -1])?;
        let up = self
            .up_proj
            .gather_mlx(&input, ids, Some(&self.zero_index), false)?
            .reshape(&[EXPERTS_PER_TOKEN as i32, -1])?;
        let hidden = clipped_swiglu_graph(&gate, &up)?;
        let hidden = hidden.reshape(&[EXPERTS_PER_TOKEN as i32, 1, -1])?;
        self.down_proj
            .gather_mlx(&hidden, ids, None, false)?
            .reshape(&[EXPERTS_PER_TOKEN as i32, -1])
    }

    fn forward_gather_chunk(
        &self,
        x: &Array,
        ids: &Array,
        warm_prefill: bool,
    ) -> Result<(Array, Option<Array>)> {
        static SORTED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let sorted =
            *SORTED.get_or_init(|| std::env::var("GIGA_MOE_PREFILL").as_deref() != Ok("unsorted"));
        self.forward_gather_chunk_ordered(
            x,
            ids,
            sorted,
            gather_rhs_enabled(x.shape()[0], warm_prefill),
            warm_prefill,
        )
    }

    fn forward_gather_chunk_ordered(
        &self,
        x: &Array,
        ids: &Array,
        sorted: bool,
        gather_rhs: bool,
        warm_prefill: bool,
    ) -> Result<(Array, Option<Array>)> {
        let tokens = x.shape()[0];
        let slots = tokens * EXPERTS_PER_TOKEN as i32;
        let stock_rhs = sorted && gather_rhs && prefer_stock_rhs(tokens, warm_prefill);
        let input = x.reshape(&[tokens, 1, -1])?;
        let ids = ids.reshape(&[slots])?;
        let token_indices = Array::arange::<_, u32>(None, tokens, None)?;
        let token_indices = Array::repeat::<u32>(&token_indices, EXPERTS_PER_TOKEN as i32)?;
        let (ids, lhs_indices, restore) = if sorted {
            let order = ops::argsort_axis(&ids, 0)?;
            (
                ids.take_axis(&order, 0)?,
                token_indices.take_axis(&order, 0)?,
                Some(inverse_permutation(&order)?),
            )
        } else {
            (ids, token_indices, None)
        };
        if sorted && !stock_rhs {
            if let Some(output) = self.gate_proj.gather_tiled_whole(
                &self.up_proj,
                &self.down_proj,
                &input,
                &ids,
                Some(&lhs_indices),
            )? {
                return match restore {
                    Some(restore) => Ok((output, Some(restore))),
                    None => Ok((
                        output.reshape(&[tokens, EXPERTS_PER_TOKEN as i32, -1])?,
                        None,
                    )),
                };
            }
        }
        let fused_hidden = if sorted && !stock_rhs {
            self.gate_proj
                .gather_tiled_swiglu(&self.up_proj, &input, &ids, Some(&lhs_indices))?
        } else {
            None
        };
        let hidden = match fused_hidden {
            Some(hidden) => hidden,
            None => {
                let paired = if sorted && !stock_rhs {
                    self.gate_proj.gather_tiled_pair(
                        &self.up_proj,
                        &input,
                        &ids,
                        Some(&lhs_indices),
                    )?
                } else {
                    None
                };
                let (gate, up) = match paired {
                    Some((gate, up)) => (gate.reshape(&[slots, -1])?, up.reshape(&[slots, -1])?),
                    None if gather_rhs && sorted => {
                        let gathered = input.take_axis(&lhs_indices, 0)?;
                        let (gate, up) =
                            if stock_rhs && stock_offset_all_enabled(tokens, warm_prefill) {
                                (
                                    self.gate_proj.gather_offset_down(&gathered, &ids)?,
                                    self.up_proj.gather_offset_down(&gathered, &ids)?,
                                )
                            } else if stock_rhs {
                                (
                                    self.gate_proj.gather_mlx(&gathered, &ids, None, true)?,
                                    self.up_proj.gather_mlx(&gathered, &ids, None, true)?,
                                )
                            } else {
                                (
                                    self.gate_proj.gather(&gathered, &ids, None, true)?,
                                    self.up_proj.gather(&gathered, &ids, None, true)?,
                                )
                            };
                        (gate.reshape(&[slots, -1])?, up.reshape(&[slots, -1])?)
                    }
                    None => (
                        self.gate_proj
                            .gather(&input, &ids, Some(&lhs_indices), sorted)?
                            .reshape(&[slots, -1])?,
                        self.up_proj
                            .gather(&input, &ids, Some(&lhs_indices), sorted)?
                            .reshape(&[slots, -1])?,
                    ),
                };
                clipped_swiglu(&gate, &up)?
            }
        };
        let hidden = hidden.reshape(&[slots, 1, -1])?;
        let output = if stock_rhs
            && (stock_offset_down_enabled(ids.shape()[0], warm_prefill)
                || stock_offset_all_enabled(tokens, warm_prefill))
        {
            self.down_proj.gather_offset_down(&hidden, &ids)?
        } else if stock_rhs {
            self.down_proj.gather_mlx(&hidden, &ids, None, true)?
        } else {
            self.down_proj.gather(&hidden, &ids, None, sorted)?
        };
        match restore {
            Some(restore) => Ok((output.reshape(&[slots, -1])?, Some(restore))),
            None => Ok((
                output.reshape(&[tokens, EXPERTS_PER_TOKEN as i32, -1])?,
                None,
            )),
        }
    }

    #[cfg(test)]
    fn forward_gather_chunk_impl(&self, x: &Array, ids: &Array, sorted: bool) -> Result<Array> {
        let (output, restore) = self.forward_gather_chunk_ordered(x, ids, sorted, false, false)?;
        match restore {
            Some(restore) => output.take_axis(&restore, 0)?.reshape(&[
                x.shape()[0],
                EXPERTS_PER_TOKEN as i32,
                -1,
            ]),
            None => Ok(output),
        }
    }

    fn forward_selected(&self, x: &Array, host_ids: &[i32]) -> Result<Array> {
        let outputs = host_ids
            .iter()
            .map(|&id| {
                let gate = self.gate_proj.forward_one(x, id)?;
                let up = self.up_proj.forward_one(x, id)?;
                self.down_proj.forward_one(&clipped_swiglu(&gate, &up)?, id)
            })
            .collect::<Result<Vec<_>>>()?;
        ops::stack(&outputs, 0)
    }
}

fn inverse_uses_scatter(slots: i32, forced: Option<bool>) -> bool {
    forced.unwrap_or((768..=1408).contains(&slots) || (2048..=3072).contains(&slots))
}

fn inverse_permutation(order: &Array) -> Result<Array> {
    static FORCED: std::sync::OnceLock<Option<bool>> = std::sync::OnceLock::new();
    let forced = *FORCED.get_or_init(|| match std::env::var("GIGA_MOE_INVERSE").as_deref() {
        Ok("scatter") => Some(true),
        Ok("argsort") => Some(false),
        _ => None,
    });
    if inverse_uses_scatter(order.shape()[0], forced) {
        inverse_permutation_scatter(order)
    } else {
        ops::argsort_axis(order, 0)
    }
}

fn inverse_permutation_scatter(order: &Array) -> Result<Array> {
    if order.ndim() != 1 || order.dtype() != Dtype::Uint32 {
        return Err(Exception::custom(
            "route inverse requires a one-dimensional u32 permutation",
        ));
    }
    let slots = order.shape()[0];
    if slots == 0 {
        return Array::zeros::<u32>(&[slots]);
    }
    let kernel = MetalKernel::new(
        "giga_moe_inverse_permutation",
        &["order"],
        &["restore"],
        r#"
uint slot = thread_position_in_grid.x;
if (slot < SLOTS) restore[order[slot]] = slot;
"#,
        MetalKernelOptions {
            ensure_row_contiguous: true,
            ..Default::default()
        },
    )?;
    let mut outputs = unsafe {
        // SAFETY: order is a permutation produced by argsort, so every restore element is written
        // exactly once and every read/write index is in [0, SLOTS).
        kernel.apply(
            &[order],
            &[MetalKernelOutput {
                shape: vec![slots],
                dtype: Dtype::Uint32,
            }],
            (slots, 1, 1),
            (256, 1, 1),
            fast::MetalKernelApplyOptions {
                template_args: vec![("SLOTS".into(), TemplateArg::Int(slots))],
                ..Default::default()
            },
        )?
    };
    Ok(outputs.remove(0))
}

fn reduce_sorted_experts(
    experts: &Array,
    restore: &Array,
    weights: &Array,
    tokens: i32,
) -> Result<Array> {
    let hidden = experts.shape()[1];
    let kernel = MetalKernel::new(
        "giga_moe_sorted_reduce",
        &["experts", "restore", "weights"],
        &["out"],
        r#"
#pragma METAL fp math_mode(safe)
threadgroup uint sources[4 * 8];
threadgroup float route_weights[4 * 8];
int row = thread_position_in_threadgroup.y;
int lane = thread_position_in_threadgroup.x;
int token = thread_position_in_grid.y;
if (lane < 8) {
    int slot = token * 8 + lane;
    sources[row * 8 + lane] = restore[slot];
    route_weights[row * 8 + lane] = weights[slot];
}
threadgroup_barrier(mem_flags::mem_threadgroup);
int column = thread_position_in_grid.x;
int slot = row * 8;
int source = sources[slot];
volatile float product = float(experts[source * H + column]) * route_weights[slot];
float total = product;
for (int i = 1; i < 8; ++i) {
    ++slot;
    source = sources[slot];
    volatile float next = float(experts[source * H + column]) * route_weights[slot];
    total = next + total;
}
out[token * H + column] = bfloat(total);
"#,
        MetalKernelOptions {
            ensure_row_contiguous: true,
            ..Default::default()
        },
    )?;
    let mut outputs = unsafe {
        // SAFETY: each thread writes one output and only reads the selected expert rows.
        kernel.apply(
            &[experts, restore, weights],
            &[MetalKernelOutput {
                shape: vec![tokens, hidden],
                dtype: Dtype::Bfloat16,
            }],
            (hidden, tokens, 1),
            (32, 4, 1),
            fast::MetalKernelApplyOptions {
                template_args: vec![("H".into(), TemplateArg::Int(hidden))],
                ..Default::default()
            },
        )?
    };
    Ok(outputs.remove(0))
}

#[derive(Debug, Clone)]
enum ExpertStorage {
    Separate(Vec<Mlp>),
    Grouped(GroupedExperts),
}

/// Owns either individual experts or one evaluated expert-major Q8 stack per projection.
#[derive(Debug, Clone)]
pub struct RoutedExperts {
    storage: ExpertStorage,
}

impl RoutedExperts {
    pub fn new(experts: Vec<Mlp>) -> Self {
        Self {
            storage: ExpertStorage::Separate(experts),
        }
    }

    pub fn new_grouped(experts: Vec<Mlp>) -> Result<Self> {
        Ok(Self {
            storage: ExpertStorage::Grouped(GroupedExperts::pack(
                &experts,
                packed_moe_decode_enabled(),
            )?),
        })
    }

    pub fn as_slice(&self) -> Option<&[Mlp]> {
        match &self.storage {
            ExpertStorage::Separate(experts) => Some(experts),
            ExpertStorage::Grouped(_) => None,
        }
    }

    fn grouped_arrays(&self) -> Vec<Array> {
        match &self.storage {
            ExpertStorage::Separate(_) => Vec::new(),
            ExpertStorage::Grouped(experts) => experts.arrays(),
        }
    }

    fn forward_selected(&self, x: &Array, host_ids: &[i32]) -> Result<Array> {
        match &self.storage {
            ExpertStorage::Separate(experts) => {
                let outputs = host_ids
                    .iter()
                    .map(|&id| experts[id as usize].forward(x))
                    .collect::<Result<Vec<_>>>()?;
                ops::stack(&outputs, 0)
            }
            ExpertStorage::Grouped(experts) => experts.forward_selected(x, host_ids),
        }
    }

    fn forward_gather(&self, x: &Array, ids: &Array) -> Result<Array> {
        match &self.storage {
            ExpertStorage::Separate(_) => Err(Exception::custom(
                "gather-qmm dispatch requires grouped routed experts",
            )),
            ExpertStorage::Grouped(experts) => experts.forward_gather(x, ids),
        }
    }

    fn forward_gather_occupancy(&self, x: &Array, routing: &Routing) -> Result<Array> {
        match &self.storage {
            ExpertStorage::Separate(_) => Err(Exception::custom(
                "M=1 occupancy dispatch requires grouped routed experts",
            )),
            ExpertStorage::Grouped(experts) => experts.forward_gather_occupancy(x, routing),
        }
    }

    fn forward_gather_chunk(
        &self,
        x: &Array,
        ids: &Array,
        warm_prefill: bool,
    ) -> Result<(Array, Option<Array>)> {
        match &self.storage {
            ExpertStorage::Separate(_) => Err(Exception::custom(
                "gather-qmm dispatch requires grouped routed experts",
            )),
            ExpertStorage::Grouped(experts) => experts.forward_gather_chunk(x, ids, warm_prefill),
        }
    }
}

type CompiledMoe = dyn FnMut(&[Array]) -> Result<Vec<Array>>;

fn compiled_moe_forward(args: &[Array], epsilon: RouterEpsilon) -> Result<(Array, Routing)> {
    thread_local! {
        static LEGACY: RefCell<Option<Box<CompiledMoe>>> = const { RefCell::new(None) };
        static OFFICIAL: RefCell<Option<Box<CompiledMoe>>> = const { RefCell::new(None) };
    }
    fn call(
        cache: &'static std::thread::LocalKey<RefCell<Option<Box<CompiledMoe>>>>,
        args: &[Array],
        epsilon: RouterEpsilon,
    ) -> Result<(Array, Routing)> {
        cache.with(|compiled| {
            let mut compiled = compiled.borrow_mut();
            let compiled = compiled.get_or_insert_with(|| {
                Box::new(transforms::compile::compile(
                    move |args: &[Array]| compiled_moe_graph(args, epsilon),
                    false,
                ))
            });
            let mut outputs = compiled(args)?.into_iter();
            let output = outputs.next().expect("compiled MoE output");
            let routing = Routing {
                scores: outputs.next().expect("compiled MoE scores"),
                ids: outputs.next().expect("compiled MoE IDs"),
                weights: outputs.next().expect("compiled MoE weights"),
            };
            Ok((output, routing))
        })
    }
    match epsilon {
        RouterEpsilon::Legacy => call(&LEGACY, args, epsilon),
        RouterEpsilon::Official => call(&OFFICIAL, args, epsilon),
    }
}

fn compiled_moe_graph(args: &[Array], epsilon: RouterEpsilon) -> Result<Vec<Array>> {
    let router = Router::new(args[1].clone(), args[2].clone()).with_epsilon(epsilon);
    let routing = router.route(&args[0])?;
    let grouped = |offset: usize| GroupedLinear {
        weight: args[offset].clone(),
        scales: args[offset + 1].clone(),
        biases: args[offset + 2].clone(),
    };
    let experts = GroupedExperts {
        gate_proj: grouped(3),
        up_proj: grouped(6),
        gate_up_proj: None,
        down_proj: grouped(9),
        zero_index: args[12].clone(),
    };
    let shared = |offset: usize| Linear::AffineQ8 {
        weight: args[offset].clone(),
        scales: args[offset + 1].clone(),
        biases: args[offset + 2].clone(),
    };
    let experts = experts
        .forward_gather_graph(&args[0], &routing.ids)?
        .as_dtype(Dtype::Float32)?;
    let routed = experts
        .multiply(routing.weights.try_index((.., NewAxis))?)?
        .sum_axis(0, false)?
        .as_dtype(Dtype::Bfloat16)?;
    let output = routed.add(q8_mlp_graph(
        &args[0],
        &shared(13),
        &shared(16),
        &shared(19),
    )?)?;
    Ok(vec![output, routing.scores, routing.ids, routing.weights])
}

fn compiled_moe_decode_enabled() -> bool {
    static COMPILED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *COMPILED.get_or_init(|| std::env::var("GIGA_MOE_DECODE").as_deref() == Ok("compiled"))
}

fn packed_moe_decode_enabled() -> bool {
    static PACKED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *PACKED.get_or_init(|| std::env::var("GIGA_MOE_DECODE").as_deref() == Ok("packed"))
}

fn shared_expert_async_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var("GIGA_MOE_SHARED_ASYNC").as_deref() == Ok("on"))
}

fn router_moe_decode_enabled() -> bool {
    static ROUTER: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ROUTER.get_or_init(|| match std::env::var("GIGA_MOE_DECODE") {
        Ok(value) => value == "router",
        Err(std::env::VarError::NotPresent) => true,
        Err(std::env::VarError::NotUnicode(_)) => false,
    })
}

fn occupancy_moe_decode_enabled() -> bool {
    static OCCUPANCY: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *OCCUPANCY.get_or_init(|| std::env::var("GIGA_MOE_DECODE").as_deref() == Ok("occupancy"))
}

/// Eight selected routed experts plus GigaChat4's always-active shared expert.
#[derive(Debug, Clone)]
pub struct Moe {
    pub router: Router,
    pub experts: RoutedExperts,
    pub shared_expert: Mlp,
    backend: MoeBackend,
    prefill_warm: Cell<bool>,
}

impl Moe {
    pub fn new(router: Router, experts: Vec<Mlp>, shared_expert: Mlp) -> Self {
        Self {
            router,
            experts: RoutedExperts::new(experts),
            shared_expert,
            backend: MoeBackend::Legacy,
            prefill_warm: Cell::new(false),
        }
    }

    pub fn new_grouped(router: Router, experts: Vec<Mlp>, shared_expert: Mlp) -> Result<Self> {
        Ok(Self {
            router,
            experts: RoutedExperts::new_grouped(experts)?,
            shared_expert,
            backend: MoeBackend::GatherQmm,
            prefill_warm: Cell::new(false),
        })
    }

    pub(crate) fn grouped_arrays(&self) -> Vec<Array> {
        self.experts.grouped_arrays()
    }

    /// Executes one `[hidden]` token with the configured expert dispatch path.
    pub fn forward(&self, x: &Array) -> Result<Array> {
        if compiled_moe_decode_enabled() {
            if let Some((output, _)) = self.forward_compiled(x)? {
                return Ok(output);
            }
        }
        self.forward_eager(x)
    }

    fn forward_eager(&self, x: &Array) -> Result<Array> {
        let routing = if self.backend == MoeBackend::GatherQmm && router_moe_decode_enabled() {
            self.router.route_fused(x)?
        } else {
            self.router.route(x)?
        };
        if self.backend == MoeBackend::GatherQmm && occupancy_moe_decode_enabled() {
            let routed = self.experts.forward_gather_occupancy(x, &routing)?;
            return routed.add(self.shared_expert.forward(x)?);
        }
        let experts = match self.backend {
            MoeBackend::Legacy => {
                let host_ids = routing
                    .ids
                    .contiguous()?
                    .to_vec_cast::<i32>()
                    .map_err(|error| Exception::from(error.to_string().as_str()))?;
                self.experts.forward_selected(x, &host_ids)?
            }
            MoeBackend::GatherQmm => self.experts.forward_gather(x, &routing.ids)?,
        }
        .as_dtype(Dtype::Float32)?;
        let routed = experts
            .multiply(routing.weights.try_index((.., NewAxis))?)?
            .sum_axis(0, false)?
            .as_dtype(Dtype::Bfloat16)?;
        routed.add(self.shared_expert.forward(x)?)
    }

    fn forward_compiled(&self, x: &Array) -> Result<Option<(Array, Routing)>> {
        if self.backend != MoeBackend::GatherQmm || x.ndim() != 1 {
            return Ok(None);
        }
        let ExpertStorage::Grouped(experts) = &self.experts.storage else {
            return Ok(None);
        };
        if [
            &self.shared_expert.gate_proj,
            &self.shared_expert.up_proj,
            &self.shared_expert.down_proj,
        ]
        .into_iter()
        .any(|linear| !matches!(linear, Linear::AffineQ8 { .. }))
        {
            return Ok(None);
        }
        let mut args = vec![
            x.clone(),
            self.router.weight.clone(),
            self.router.e_score_correction_bias.clone(),
        ];
        for projection in [&experts.gate_proj, &experts.up_proj, &experts.down_proj] {
            args.extend([
                projection.weight.clone(),
                projection.scales.clone(),
                projection.biases.clone(),
            ]);
        }
        args.push(experts.zero_index.clone());
        for linear in [
            &self.shared_expert.gate_proj,
            &self.shared_expert.up_proj,
            &self.shared_expert.down_proj,
        ] {
            let Linear::AffineQ8 {
                weight,
                scales,
                biases,
            } = linear
            else {
                unreachable!()
            };
            args.extend([weight.clone(), scales.clone(), biases.clone()]);
        }
        compiled_moe_forward(&args, self.router.epsilon).map(Some)
    }

    /// Executes a `[tokens, hidden]` chunk and returns `[tokens, hidden]` in input order.
    pub fn forward_chunk(&self, x: &Array) -> Result<Array> {
        self.forward_chunk_with_shared_async(x, shared_expert_async_enabled())
    }

    fn forward_chunk_with_shared_async(&self, x: &Array, async_shared: bool) -> Result<Array> {
        let (shared, _shared_stream) = if async_shared {
            let stream = Stream::new_with_device(&Device::gpu());
            let shared = with_stream(&stream, || self.shared_expert.forward(x))?;
            transforms::async_eval([&shared])?;
            (Some(shared), Some(stream))
        } else {
            (None, None)
        };
        let warm_prefill = self.prefill_warm.get();
        let routing = if compiled_prefill_router_enabled() {
            self.router.route_chunk_compiled(x)?
        } else {
            self.router.route_chunk(x)?
        };
        let tokens = x.shape()[0];
        let (experts, restore) = match self.backend {
            MoeBackend::Legacy => {
                let host_ids = routing
                    .ids
                    .contiguous()?
                    .to_vec_cast::<i32>()
                    .map_err(|error| Exception::from(error.to_string().as_str()))?;
                let outputs = (0..tokens)
                    .map(|token| {
                        let start = token as usize * EXPERTS_PER_TOKEN;
                        self.experts.forward_selected(
                            &x.try_index(token)?,
                            &host_ids[start..start + EXPERTS_PER_TOKEN],
                        )
                    })
                    .collect::<Result<Vec<_>>>()?;
                (ops::stack(&outputs, 0)?, None)
            }
            MoeBackend::GatherQmm => {
                self.experts
                    .forward_gather_chunk(x, &routing.ids, warm_prefill)?
            }
        };
        let routed = match restore {
            Some(restore) => reduce_sorted_experts(&experts, &restore, &routing.weights, tokens)?,
            None => experts
                .as_dtype(Dtype::Float32)?
                .multiply(routing.weights.try_index((.., .., NewAxis))?)?
                .sum_axis(1, false)?
                .as_dtype(Dtype::Bfloat16)?,
        };
        let shared = match shared {
            Some(shared) => shared,
            None => self.shared_expert.forward(x)?,
        };
        let output = routed.add(shared)?;
        self.prefill_warm.set(true);
        Ok(output)
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;

    use half::bf16;

    use super::*;
    use crate::ops::Linear;

    fn round_bf16(value: f32) -> f32 {
        bf16::from_f32(value).to_f32()
    }

    fn bf16_array(values: &[f32], shape: &[i32]) -> Array {
        let values = values
            .iter()
            .copied()
            .map(bf16::from_f32)
            .collect::<Vec<_>>();
        Array::from_slice(&values, shape)
    }

    fn dense(weights: &[f32], shape: &[i32]) -> Linear {
        Linear::Dense {
            weight: bf16_array(weights, shape),
        }
    }

    fn pack_q8(values: &[u8]) -> Vec<u32> {
        values
            .as_chunks::<4>()
            .0
            .iter()
            .map(|bytes| {
                u32::from(bytes[0])
                    | (u32::from(bytes[1]) << 8)
                    | (u32::from(bytes[2]) << 16)
                    | (u32::from(bytes[3]) << 24)
            })
            .collect()
    }

    fn q8_linear(seed: usize, rows: usize, inputs: usize) -> Linear {
        let quantized = (0..rows * inputs)
            .map(|index| ((index * 37 + seed * 61 + index / inputs * 29) % 256) as u8)
            .collect::<Vec<_>>();
        let groups = inputs / 64;
        let scales = (0..rows * groups)
            .map(|index| 0.03125 * (1 + (index + seed) % 5) as f32)
            .collect::<Vec<_>>();
        let biases = (0..rows * groups)
            .map(|index| ((index + seed) % 7) as f32 * 0.0625 - 0.1875)
            .collect::<Vec<_>>();
        Linear::AffineQ8 {
            weight: Array::from_slice(&pack_q8(&quantized), &[rows as i32, (inputs / 4) as i32]),
            scales: bf16_array(&scales, &[rows as i32, groups as i32]),
            biases: bf16_array(&biases, &[rows as i32, groups as i32]),
        }
    }

    fn q8_mlp(seed: usize) -> Mlp {
        Mlp {
            gate_proj: q8_linear(seed * 3, 64, 64),
            up_proj: q8_linear(seed * 3 + 1, 64, 64),
            down_proj: q8_linear(seed * 3 + 2, 64, 64),
        }
    }

    fn q8_fixture(router_weight: Array, epsilon: RouterEpsilon) -> (Moe, Moe, Array) {
        q8_fixture_with_packing(router_weight, epsilon, false)
    }

    fn q8_fixture_with_packing(
        router_weight: Array,
        epsilon: RouterEpsilon,
        pack_decode_gate_up: bool,
    ) -> (Moe, Moe, Array) {
        let experts = (0..10).map(q8_mlp).collect::<Vec<_>>();
        let shared_expert = q8_mlp(11);
        let bias = Array::from_slice(&[0.0_f32; 10], &[10]);
        let router = Router::new(router_weight, bias).with_epsilon(epsilon);
        let legacy = Moe::new(router.clone(), experts.clone(), shared_expert.clone());
        let grouped = Moe {
            router,
            experts: RoutedExperts {
                storage: ExpertStorage::Grouped(
                    GroupedExperts::pack(&experts, pack_decode_gate_up).unwrap(),
                ),
            },
            shared_expert,
            backend: MoeBackend::GatherQmm,
            prefill_warm: Cell::new(false),
        };
        let x = (0..64)
            .map(|index| (index % 17) as f32 * 0.125 - 1.0)
            .collect::<Vec<_>>();
        (legacy, grouped, bf16_array(&x, &[64]))
    }

    fn grouped_q8_linear(experts: usize, rows: usize, inputs: usize) -> GroupedLinear {
        grouped_q8_linear_with_seed(experts, rows, inputs, 0)
    }

    fn grouped_q8_linear_with_seed(
        experts: usize,
        rows: usize,
        inputs: usize,
        seed: usize,
    ) -> GroupedLinear {
        let elements = experts * rows * inputs;
        let quantized = (0..elements)
            .map(|index| {
                ((index * 37 + index / inputs * 29 + index / (rows * inputs) * 61 + seed * 43)
                    % 256) as u8
            })
            .collect::<Vec<_>>();
        let groups = inputs / 64;
        let scales = (0..experts * rows * groups)
            .map(|index| 0.03125 * (1 + (index + seed) % 5) as f32)
            .collect::<Vec<_>>();
        let biases = (0..experts * rows * groups)
            .map(|index| ((index + seed) % 7) as f32 * 0.0625 - 0.1875)
            .collect::<Vec<_>>();
        GroupedLinear {
            weight: Array::from_slice(
                &pack_q8(&quantized),
                &[experts as i32, rows as i32, (inputs / 4) as i32],
            ),
            scales: bf16_array(&scales, &[experts as i32, rows as i32, groups as i32]),
            biases: bf16_array(&biases, &[experts as i32, rows as i32, groups as i32]),
        }
    }

    fn assert_tiled_matches_mlx(linear: &GroupedLinear, ids: &[u32], gather: bool, max_abs: f32) {
        let rows = ids.len() as i32;
        let inputs = linear.weight.shape()[2] * 4;
        let values = (0..rows as usize * inputs as usize)
            .map(|index| ((index * 11 + index / inputs as usize * 23) % 29) as f32 * 0.0625 - 0.875)
            .collect::<Vec<_>>();
        let x = bf16_array(&values, &[rows, 1, inputs]);
        let ids = Array::from_slice(ids, &[rows]);
        let lhs = (0..rows as u32).rev().collect::<Vec<_>>();
        let lhs = Array::from_slice(&lhs, &[rows]);
        let lhs = gather.then_some(&lhs);
        let expected = linear
            .gather_mlx(&x, &ids, lhs, true)
            .unwrap()
            .reshape(&[rows, linear.weight.shape()[1]])
            .unwrap();
        let expected_values = expected.to_vec_cast::<f32>().unwrap();
        for tile_rows in [32, 48, 64] {
            let baseline = linear
                .gather_tiled_impl(&x, &ids, lhs, tile_rows, None, 32, false)
                .unwrap()
                .remove(0);
            for block_k in [32, 64] {
                for adaptive in [false, true] {
                    let actual = linear
                        .gather_tiled_impl(&x, &ids, lhs, tile_rows, None, block_k, adaptive)
                        .unwrap()
                        .remove(0);
                    assert_eq!(actual.shape(), expected.shape());
                    assert_same_bf16(&actual, &baseline);
                    let actual_values = actual.to_vec_cast::<f32>().unwrap();
                    for (index, (&actual, &expected)) in
                        actual_values.iter().zip(&expected_values).enumerate()
                    {
                        let difference = (actual - expected).abs();
                        assert!(
                            actual.is_finite()
                                && expected.is_finite()
                                && difference <= max_abs + 0.05 * expected.abs(),
                            "BM={tile_rows}, BK={block_k}, adaptive={adaptive}, rows={rows}, gather={gather}, element={index}: got {actual}, expected {expected}, |error|={difference}, absolute limit={max_abs}"
                        );
                    }
                }
            }
        }
    }

    fn assert_same_bf16(actual: &Array, expected: &Array) {
        assert_eq!(actual.shape(), expected.shape());
        assert_eq!(actual.dtype(), Dtype::Bfloat16);
        assert_eq!(expected.dtype(), Dtype::Bfloat16);
        assert_eq!(
            actual.to_vec_cast::<bf16>().unwrap(),
            expected.to_vec_cast::<bf16>().unwrap()
        );
    }

    fn assert_grouped_close(actual: &Array, expected: &Array, max_abs: f32) {
        assert_eq!(actual.shape(), expected.shape());
        let actual = actual.to_vec_cast::<f32>().unwrap();
        let expected = expected.to_vec_cast::<f32>().unwrap();
        for (index, (&actual, &expected)) in actual.iter().zip(&expected).enumerate() {
            let difference = (actual - expected).abs();
            assert!(
                actual.is_finite()
                    && expected.is_finite()
                    && difference <= max_abs + 0.05 * expected.abs(),
                "element={index}: got {actual}, expected {expected}, |error|={difference}, absolute limit={max_abs}"
            );
        }
    }

    fn assert_same_output(actual: &Array, expected: &Array) {
        assert_eq!(actual.shape(), expected.shape());
        assert_eq!(actual.dtype(), Dtype::Bfloat16);
        assert_eq!(expected.dtype(), Dtype::Bfloat16);
        let actual = actual.to_vec_cast::<f32>().unwrap();
        let expected = expected.to_vec_cast::<f32>().unwrap();
        for (index, (&actual, &expected)) in actual.iter().zip(&expected).enumerate() {
            assert!(
                actual == expected || (actual.is_nan() && expected.is_nan()),
                "element {index}: got {actual}, expected {expected}"
            );
        }
    }

    fn assert_bf16_parity(actual: &Array, expected: &Array, max_ulps: i32) {
        assert_eq!(actual.shape(), expected.shape());
        assert_eq!(actual.dtype(), Dtype::Bfloat16);
        assert_eq!(expected.dtype(), Dtype::Bfloat16);
        let actual = actual.to_vec_cast::<f32>().unwrap();
        let expected = expected.to_vec_cast::<f32>().unwrap();
        for (index, (&actual, &expected)) in actual.iter().zip(&expected).enumerate() {
            if actual.is_nan() && expected.is_nan() {
                continue;
            }
            let actual_bits = i32::from(bf16::from_f32(actual).to_bits());
            let expected_bits = i32::from(bf16::from_f32(expected).to_bits());
            assert!(
                (actual_bits - expected_bits).abs() <= max_ulps,
                "element {index}: got {actual}, expected {expected}"
            );
        }
    }

    fn assert_same_f32(actual: &Array, expected: &Array) {
        assert_eq!(actual.shape(), expected.shape());
        assert_eq!(actual.dtype(), Dtype::Float32);
        assert_eq!(expected.dtype(), Dtype::Float32);
        let actual = actual.to_vec_cast::<f32>().unwrap();
        let expected = expected.to_vec_cast::<f32>().unwrap();
        for (index, (&actual, &expected)) in actual.iter().zip(&expected).enumerate() {
            assert!(
                (actual - expected).abs() <= 2e-6 || (actual.is_nan() && expected.is_nan()),
                "element {index}: got {actual}, expected {expected}"
            );
        }
    }

    fn assert_same_f32_bits(actual: &Array, expected: &Array) {
        assert_eq!(actual.shape(), expected.shape());
        assert_eq!(actual.dtype(), Dtype::Float32);
        assert_eq!(expected.dtype(), Dtype::Float32);
        let actual = actual.to_vec_cast::<f32>().unwrap();
        let expected = expected.to_vec_cast::<f32>().unwrap();
        for (index, (&actual, &expected)) in actual.iter().zip(&expected).enumerate() {
            assert_eq!(
                actual.to_bits(),
                expected.to_bits(),
                "element {index}: got {actual}, expected {expected}"
            );
        }
    }

    fn assert_chunk_route_matches_single(router: &Router, x: &Array) {
        let tokens = x.shape()[0];
        let actual = router.route_chunk(x).unwrap();
        assert_eq!(actual.scores.shape(), [tokens, 10]);
        assert_eq!(actual.ids.shape(), [tokens, EXPERTS_PER_TOKEN as i32]);
        assert_eq!(actual.weights.shape(), [tokens, EXPERTS_PER_TOKEN as i32]);
        for token in 0..tokens {
            let expected = router.route(&x.try_index(token).unwrap()).unwrap();
            assert_eq!(
                actual
                    .ids
                    .try_index(token)
                    .unwrap()
                    .to_vec_cast::<i32>()
                    .unwrap(),
                expected.ids.to_vec_cast::<i32>().unwrap()
            );
            assert_same_f32(&actual.scores.try_index(token).unwrap(), &expected.scores);
            assert_same_f32(&actual.weights.try_index(token).unwrap(), &expected.weights);
        }
    }

    fn assert_chunk_forward_matches_single(moe: &Moe, x: &Array) {
        let actual = moe.forward_chunk(x).unwrap();
        assert_eq!(actual.shape(), x.shape());
        let expected = (0..x.shape()[0])
            .map(|token| moe.forward(&x.try_index(token).unwrap()))
            .collect::<Result<Vec<_>>>()
            .unwrap();
        assert_same_output(&actual, &ops::stack(&expected, 0).unwrap());
    }

    fn router_with_bias(bias: f32) -> Router {
        let weight = (-4..=5).map(|logit| logit as f32).collect::<Vec<_>>();
        let mut correction_bias = vec![0.0; 10];
        correction_bias[0] = bias;
        Router::new(
            bf16_array(&weight, &[10, 1]),
            Array::from_slice(&correction_bias, &[10]),
        )
    }

    fn host_ids(routing: &Routing) -> Vec<i32> {
        routing
            .ids
            .contiguous()
            .unwrap()
            .to_vec_cast::<i32>()
            .unwrap()
    }

    fn selected_set(routing: &Routing) -> BTreeSet<i32> {
        host_ids(routing).into_iter().collect()
    }

    fn assert_f32_close(actual: &Array, expected: &[f32], tolerance: f32) {
        assert_eq!(actual.dtype(), Dtype::Float32);
        let actual = actual.to_vec_cast::<f32>().unwrap();
        assert_eq!(actual.len(), expected.len());
        for (index, (&actual, &expected)) in actual.iter().zip(expected).enumerate() {
            assert!(
                (actual - expected).abs() <= tolerance,
                "element {index}: got {actual}, expected {expected}"
            );
        }
    }

    fn assert_bf16_close(actual: &Array, expected: &[f32], max_ulps: i32) {
        assert_eq!(actual.dtype(), Dtype::Bfloat16);
        let actual = actual.to_vec_cast::<f32>().unwrap();
        assert_eq!(actual.len(), expected.len());
        for (index, (&actual, &expected)) in actual.iter().zip(expected).enumerate() {
            let actual_bits = i32::from(bf16::from_f32(actual).to_bits());
            let expected_bits = i32::from(bf16::from_f32(expected).to_bits());
            assert!(
                (actual_bits - expected_bits).abs() <= max_ulps,
                "element {index}: got {actual}, expected {expected}"
            );
        }
    }

    #[test]
    fn correction_bias_changes_top8_without_changing_sigmoid_scores() {
        let x = bf16_array(&[1.0], &[1]);
        let unbiased = router_with_bias(0.0).route(&x).unwrap();
        let corrected = router_with_bias(10.0).route(&x).unwrap();

        let expected_scores = (-4..=5)
            .map(|logit| 1.0 / (1.0 + (-(logit as f32)).exp()))
            .collect::<Vec<_>>();
        assert_f32_close(&unbiased.scores, &expected_scores, 2e-7);
        assert_f32_close(&corrected.scores, &expected_scores, 2e-7);
        assert_eq!(host_ids(&unbiased).len(), EXPERTS_PER_TOKEN);
        assert_eq!(host_ids(&corrected).len(), EXPERTS_PER_TOKEN);
        assert_eq!(selected_set(&unbiased), (2..=9).collect());
        assert_eq!(
            selected_set(&corrected),
            BTreeSet::from([0, 3, 4, 5, 6, 7, 8, 9])
        );
    }

    #[test]
    fn selected_weights_normalize_raw_scores_and_apply_scale_2_5() {
        let routing = router_with_bias(10.0)
            .route(&bf16_array(&[1.0], &[1]))
            .unwrap();
        let ids = host_ids(&routing);
        let raw_scores = (-4..=5)
            .map(|logit| 1.0 / (1.0 + (-(logit as f32)).exp()))
            .collect::<Vec<_>>();
        let selected = ids
            .iter()
            .map(|&id| raw_scores[id as usize])
            .collect::<Vec<_>>();
        let denominator = selected.iter().sum::<f32>();
        let expected = selected
            .iter()
            .map(|score| ROUTED_SCALING_FACTOR * score / denominator)
            .collect::<Vec<_>>();

        assert_f32_close(&routing.weights, &expected, 2e-6);
        let weights = routing.weights.to_vec_cast::<f32>().unwrap();
        assert!((weights.iter().sum::<f32>() - 2.5).abs() < 2e-6);
        let zero_index = ids.iter().position(|&id| id == 0).unwrap();
        assert!(weights[zero_index] < 0.01);
    }

    fn scaled_mlp(scale: f32) -> Mlp {
        Mlp {
            gate_proj: dense(&[1.0, 0.0, 0.0, 1.0], &[2, 2]),
            up_proj: dense(&[1.0, 0.0, 0.0, 1.0], &[2, 2]),
            down_proj: dense(&[scale, 0.0, 0.0, scale], &[2, 2]),
        }
    }

    fn reference_mlp(scale: f32) -> [f32; 2] {
        let hidden = [1.0_f32, 2.0].map(|value| {
            let silu = round_bf16(value / (1.0 + (-value).exp()));
            round_bf16(silu * value)
        });
        hidden.map(|value| round_bf16(round_bf16(scale) * value))
    }

    fn output_fixture() -> Moe {
        let experts = (0..10).map(|id| scaled_mlp(0.25 + id as f32 * 0.125));
        let mut correction_bias = [0.0; 10];
        correction_bias[0] = 10.0;
        let router_weight = (-4..=5)
            .flat_map(|logit| [logit as f32, 0.0])
            .collect::<Vec<_>>();
        let router = Router::new(
            bf16_array(&router_weight, &[10, 2]),
            Array::from_slice(&correction_bias, &[10]),
        );
        Moe::new(router, experts.collect(), scaled_mlp(-0.5))
    }

    #[test]
    fn moe_output_matches_cpu_reference_for_routed_and_shared_combine() {
        let moe = output_fixture();
        let x = bf16_array(&[1.0, 2.0], &[2]);
        let routing = moe.router.route(&x).unwrap();
        let ids = host_ids(&routing);
        let weights = routing.weights.to_vec_cast::<f32>().unwrap();

        let output = moe.forward(&x).unwrap();

        let mut expected_routed = [0.0_f32; 2];
        for (&id, &weight) in ids.iter().zip(&weights) {
            let scale = 0.25 + id as f32 * 0.125;
            let expert = reference_mlp(scale);
            for axis in 0..2 {
                expected_routed[axis] += expert[axis] * weight;
            }
        }
        let shared = reference_mlp(-0.5);
        let expected: [f32; 2] = std::array::from_fn(|axis| {
            round_bf16(round_bf16(expected_routed[axis]) + shared[axis])
        });
        assert_bf16_close(&output, &expected, 3);

        let unselected = reference_mlp(0.25 + 2.0 * 0.125);
        assert!(!ids.contains(&2));
        assert!(unselected[0] > 0.0);
    }

    fn assert_offset_down_matches_mlx(linear: &GroupedLinear, ids: &[u32]) {
        let rows = ids.len() as i32;
        let inputs = linear.weight.shape()[2] * 4;
        let values = (0..rows as usize * inputs as usize)
            .map(|index| ((index * 11 + index / inputs as usize * 23) % 29) as f32 * 0.0625 - 0.875)
            .collect::<Vec<_>>();
        let x = bf16_array(&values, &[rows, 1, inputs]);
        let ids = Array::from_slice(ids, &[rows]);
        let expected = linear.gather_mlx(&x, &ids, None, true).unwrap();
        let actual = linear.gather_offset_down(&x, &ids).unwrap();
        assert_same_bf16(&actual, &expected);
    }

    fn assert_live_matches_custom(linear: &GroupedLinear, ids: &[u32], gather: bool) {
        let rows = ids.len() as i32;
        let inputs = linear.weight.shape()[2] * 4;
        let values = (0..rows as usize * inputs as usize)
            .map(|index| ((index * 11 + index / inputs as usize * 23) % 29) as f32 * 0.0625 - 0.875)
            .collect::<Vec<_>>();
        let x = bf16_array(&values, &[rows, 1, inputs]);
        let ids = Array::from_slice(ids, &[rows]);
        let lhs_values = (0..rows as u32).rev().collect::<Vec<_>>();
        let lhs = Array::from_slice(&lhs_values, &[rows]);
        let lhs = gather.then_some(&lhs);
        let expected = linear
            .gather_tiled_impl(&x, &ids, lhs, 32, None, 64, false)
            .unwrap()
            .remove(0);
        let actual = linear.gather_tiled_live(&x, &ids, lhs).unwrap();
        assert_same_bf16(&actual, &expected);
    }

    #[test]
    fn live_inner_rows_match_custom_bitwise_at_8_16_32_boundaries() {
        let linear = grouped_q8_linear(7, 64, 128);
        for rows in [1, 2, 7, 8, 9, 15, 16, 17, 31, 32, 33, 65, 130] {
            let mut ids = (0..rows)
                .map(|row| ((row * 37 + row / 3) % 7) as u32)
                .collect::<Vec<_>>();
            ids.sort_unstable();
            for gather in [false, true] {
                assert_live_matches_custom(&linear, &ids, gather);
            }
        }
        for rows in [1, 8, 16, 17, 32, 33] {
            for gather in [false, true] {
                assert_live_matches_custom(&linear, &vec![3; rows], gather);
            }
        }
    }

    #[test]
    fn live_inner_rows_match_custom_bitwise_at_gigachat_shapes() {
        let mut ids = (0..1024)
            .map(|row| ((row * 37 + row / 3) % 192) as u32)
            .collect::<Vec<_>>();
        ids[..127].fill(0);
        ids.sort_unstable();
        for (outputs, inputs, gather) in [(768, 2560, true), (2560, 768, false)] {
            let linear = grouped_q8_linear(192, outputs, inputs);
            assert_live_matches_custom(&linear, &ids, gather);
        }
    }

    #[test]
    fn expert_offset_down_matches_stock_bitwise_at_row_and_expert_boundaries() {
        let linear = grouped_q8_linear(7, 64, 128);
        for rows in [28, 29, 31, 32, 33, 47, 48, 63, 64, 65, 127, 128, 130] {
            let mut ids = (0..rows)
                .map(|row| ((row * 37 + row / 3) % 7) as u32)
                .collect::<Vec<_>>();
            ids.sort_unstable();
            assert_offset_down_matches_mlx(&linear, &ids);
        }
        for rows in [32, 33, 128] {
            assert_offset_down_matches_mlx(&linear, &vec![3; rows]);
        }
        let mut sparse = vec![0, 0, 6];
        sparse.resize(28, 3);
        sparse.sort_unstable();
        assert_offset_down_matches_mlx(&linear, &sparse);
    }

    #[test]
    fn expert_offset_down_matches_stock_bitwise_at_gigachat_shape() {
        let counts = [
            2_u32, 6, 6, 2, 5, 2, 2, 6, 7, 1, 5, 4, 9, 5, 2, 7, 2, 2, 2, 6, 16, 15, 10, 11, 7, 3,
            1, 7, 26, 4, 5, 7, 1, 3, 5, 4, 10, 6, 0, 13, 10, 1, 2, 3, 0, 4, 13, 4, 10, 1, 8, 0, 4,
            7, 3, 2, 2, 13, 7, 7, 6, 2, 5, 2, 22, 9, 8, 3, 10, 5, 0, 0, 5, 5, 4, 2, 3, 0, 16, 2, 9,
            7, 3, 1, 14, 7, 4, 12, 4, 8, 1, 3, 11, 3, 2, 5, 2, 7, 3, 10, 4, 7, 4, 3, 4, 10, 6, 5,
            1, 4, 3, 0, 2, 8, 22, 7, 1, 3, 5, 5, 0, 2, 2, 1, 0, 1, 3, 2, 2, 1, 3, 2, 2, 2, 4, 10,
            11, 4, 4, 18, 5, 5, 3, 4, 2, 41, 12, 6, 2, 3, 3, 9, 0, 2, 3, 0, 1, 9, 2, 4, 10, 2, 3,
            2, 11, 1, 7, 3, 7, 3, 2, 4, 6, 1, 5, 4, 4, 5, 7, 4, 1, 5, 7, 6, 5, 3, 4, 5, 7, 18, 8,
            7,
        ];
        let ids = counts
            .iter()
            .enumerate()
            .flat_map(|(expert, &count)| std::iter::repeat_n(expert as u32, count as usize))
            .collect::<Vec<_>>();
        assert_eq!(ids.len(), 1024);
        let linear = grouped_q8_linear(192, 2560, 768);
        assert_offset_down_matches_mlx(&linear, &ids);
        let gate_up = grouped_q8_linear(192, 768, 2560);
        assert_offset_down_matches_mlx(&gate_up, &ids);
    }

    #[test]
    fn tiled_gather_q8_matches_mlx_for_exhaustive_small_rows_and_tile_boundaries() {
        let linear = grouped_q8_linear(7, 65, 128);
        for rows in 1..=130_usize {
            let mut ids = (0..rows)
                .map(|row| ((row * 37 + row / 3) % 7) as u32)
                .collect::<Vec<_>>();
            ids.sort_unstable();
            for gather in [false, true] {
                assert_tiled_matches_mlx(&linear, &ids, gather, 1.0);
            }
        }
        for rows in [
            1, 16, 31, 32, 33, 47, 48, 49, 63, 64, 65, 79, 80, 81, 95, 96, 97, 127, 128, 129, 130,
        ] {
            let ids = vec![0_u32; rows];
            for gather in [false, true] {
                assert_tiled_matches_mlx(&linear, &ids, gather, 1.0);
            }
        }
        for outputs in [1, 7, 31, 32, 33, 63, 64, 65] {
            for inputs in [64, 128, 192] {
                let linear = grouped_q8_linear(3, outputs, inputs);
                let ids = [0, 0, 1, 1, 1, 2, 2, 2, 2];
                for gather in [false, true] {
                    assert_tiled_matches_mlx(&linear, &ids, gather, 1.0);
                }
            }
        }
    }

    #[test]
    fn paired_gate_up_and_fused_swiglu_match_independent_custom_projections() {
        let gate = grouped_q8_linear(7, 65, 128);
        let up = grouped_q8_linear_with_seed(7, 65, 128, 1);
        let mut ids = (0..130)
            .map(|row| ((row * 37 + row / 3) % 7) as u32)
            .collect::<Vec<_>>();
        ids.sort_unstable();
        let ids = Array::from_slice(&ids, &[130]);
        let values = (0..130 * 128)
            .map(|index| ((index * 11 + index / 128 * 23) % 29) as f32 * 0.0625 - 0.875)
            .collect::<Vec<_>>();
        let x = bf16_array(&values, &[130, 1, 128]);
        let lhs = (0..130_u32).rev().collect::<Vec<_>>();
        let lhs = Array::from_slice(&lhs, &[130]);
        for tile_rows in [32, 64] {
            for block_k in [32, 64] {
                let mut paired = gate
                    .gather_tiled_impl(&x, &ids, Some(&lhs), tile_rows, Some(&up), block_k, false)
                    .unwrap();
                let actual_up = paired.pop().unwrap();
                let actual_gate = paired.pop().unwrap();
                let expected_gate = gate
                    .gather_tiled_impl(&x, &ids, Some(&lhs), tile_rows, None, block_k, false)
                    .unwrap()
                    .remove(0);
                let expected_up = up
                    .gather_tiled_impl(&x, &ids, Some(&lhs), tile_rows, None, block_k, false)
                    .unwrap()
                    .remove(0);
                assert_same_bf16(&actual_gate, &expected_gate);
                assert_same_bf16(&actual_up, &expected_up);
                if block_k == 32 {
                    let actual_hidden = gate
                        .gather_tiled_swiglu_with_rows(&up, &x, &ids, Some(&lhs), tile_rows)
                        .unwrap();
                    let expected_hidden = clipped_swiglu(&expected_gate, &expected_up).unwrap();
                    assert_bf16_close(
                        &actual_hidden,
                        &expected_hidden.to_vec_cast::<f32>().unwrap(),
                        2,
                    );
                }
            }
        }
    }

    #[test]
    fn whole_expert_matches_composed_custom_path_for_small_shapes() {
        let gate = grouped_q8_linear(7, 64, 128);
        let up = grouped_q8_linear_with_seed(7, 64, 128, 1);
        let down = grouped_q8_linear_with_seed(7, 65, 64, 2);
        let mut ids = (0..130)
            .map(|row| ((row * 37 + row / 3) % 7) as u32)
            .collect::<Vec<_>>();
        ids.sort_unstable();
        let ids = Array::from_slice(&ids, &[130]);
        let values = (0..130 * 128)
            .map(|index| ((index * 11 + index / 128 * 23) % 29) as f32 * 0.0625 - 0.875)
            .collect::<Vec<_>>();
        let x = bf16_array(&values, &[130, 1, 128]);
        let lhs = (0..130_u32).rev().collect::<Vec<_>>();
        let lhs = Array::from_slice(&lhs, &[130]);
        let expected_gate = gate
            .gather_tiled_with_rows(&x, &ids, Some(&lhs), 32)
            .unwrap();
        let expected_up = up.gather_tiled_with_rows(&x, &ids, Some(&lhs), 32).unwrap();
        let expected_hidden = clipped_swiglu(&expected_gate, &expected_up)
            .unwrap()
            .reshape(&[130, 1, 64])
            .unwrap();
        let expected = down
            .gather_tiled_with_rows(&expected_hidden, &ids, None, 32)
            .unwrap();
        for tile_rows in [32, 64] {
            let actual = gate
                .gather_tiled_whole_with_rows(&up, &down, &x, &ids, Some(&lhs), tile_rows)
                .unwrap();
            assert_grouped_close(&actual, &expected, 1.0);
        }
    }

    #[test]
    fn whole_expert_and_fused_swiglu_match_composed_path_at_gigachat_shapes() {
        let gate = grouped_q8_linear(192, 768, 2560);
        let up = grouped_q8_linear_with_seed(192, 768, 2560, 1);
        let down = grouped_q8_linear_with_seed(192, 2560, 768, 2);
        let mut ids = (0..4096).map(|row| row % 192).collect::<Vec<u32>>();
        ids.sort_unstable();
        let ids = Array::from_slice(&ids, &[4096]);
        let values = (0..4096 * 2560)
            .map(|index| ((index * 11 + index / 2560 * 23) % 29) as f32 * 0.0625 - 0.875)
            .collect::<Vec<_>>();
        let x = bf16_array(&values, &[4096, 1, 2560]);
        let lhs = (0..4096_u32).rev().collect::<Vec<_>>();
        let lhs = Array::from_slice(&lhs, &[4096]);

        let (actual_gate, actual_up) = gate
            .gather_tiled_pair_with_rows(&up, &x, &ids, Some(&lhs), 32)
            .unwrap();
        let expected_gate = gate
            .gather_tiled_with_rows(&x, &ids, Some(&lhs), 32)
            .unwrap();
        let expected_up = up.gather_tiled_with_rows(&x, &ids, Some(&lhs), 32).unwrap();
        assert_same_bf16(&actual_gate, &expected_gate);
        assert_same_bf16(&actual_up, &expected_up);
        let expected_hidden = clipped_swiglu(&expected_gate, &expected_up).unwrap();
        for tile_rows in [32, 64] {
            let actual_hidden = gate
                .gather_tiled_swiglu_with_rows(&up, &x, &ids, Some(&lhs), tile_rows)
                .unwrap();
            assert_bf16_close(
                &actual_hidden,
                &expected_hidden.to_vec_cast::<f32>().unwrap(),
                2,
            );
        }
        let expected = down
            .gather_tiled_with_rows(
                &expected_hidden.reshape(&[4096, 1, 768]).unwrap(),
                &ids,
                None,
                64,
            )
            .unwrap();
        for tile_rows in [32, 64] {
            let actual = gate
                .gather_tiled_whole_with_rows(&up, &down, &x, &ids, Some(&lhs), tile_rows)
                .unwrap();
            assert_grouped_close(&actual, &expected, 4.0);
        }
    }

    #[test]
    fn tiled_gather_q8_matches_mlx_at_gigachat_projection_shapes() {
        let mut ids = (0..8192).map(|row| row % 192).collect::<Vec<u32>>();
        ids.sort_unstable();
        for (outputs, inputs, gather) in [(768, 2560, true), (2560, 768, false)] {
            let linear = grouped_q8_linear(192, outputs, inputs);
            assert_tiled_matches_mlx(&linear, &ids, gather, 4.0);
        }
    }

    #[test]
    fn gather_qmm_q8_output_matches_legacy_selected_experts() {
        let router_weight = (0..10 * 64)
            .map(|index| ((index * 13 + index / 64 * 7) % 19) as f32 * 0.0625 - 0.5625)
            .collect::<Vec<_>>();
        let (legacy, grouped, x) =
            q8_fixture(bf16_array(&router_weight, &[10, 64]), RouterEpsilon::Legacy);

        let expected = legacy.forward(&x).unwrap();
        let actual = grouped.forward(&x).unwrap();

        assert_same_bf16(&actual, &expected);
        assert_eq!(legacy.experts.as_slice().unwrap().len(), 10);
        assert!(grouped.experts.as_slice().is_none());
    }

    #[test]
    fn gather_qmm_preserves_extreme_legacy_and_official_routing() {
        for (input, epsilon, expect_nan) in [
            (-1000.0, RouterEpsilon::Legacy, true),
            (-1000.0, RouterEpsilon::Official, false),
            (1000.0, RouterEpsilon::Legacy, false),
            (1000.0, RouterEpsilon::Official, false),
        ] {
            let (legacy, grouped, _) =
                q8_fixture(bf16_array(&[1000.0; 10 * 64], &[10, 64]), epsilon);
            let x = bf16_array(&[input; 64], &[64]);

            let expected = legacy.forward(&x).unwrap();
            let actual = grouped.forward(&x).unwrap();
            let expected = expected.to_vec_cast::<f32>().unwrap();
            let actual = actual.to_vec_cast::<f32>().unwrap();
            if expect_nan {
                assert!(expected.iter().all(|value| value.is_nan()));
                assert!(actual.iter().all(|value| value.is_nan()));
            } else {
                assert_eq!(actual, expected);
            }
        }
    }

    #[test]
    fn packed_decode_matches_eager_for_ties_near_ties_and_epsilon_policies() {
        let zero_weight = bf16_array(&[0.0; 10 * 64], &[10, 64]);
        let saturated_weight = bf16_array(&[1000.0; 10 * 64], &[10, 64]);
        let zero_bias = Array::from_slice(&[0.0_f32; 10], &[10]);
        let near_tie_bias = Array::from_slice(
            &[
                0.0,
                f32::EPSILON,
                -f32::EPSILON,
                2.0 * f32::EPSILON,
                -2.0 * f32::EPSILON,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
            ],
            &[10],
        );
        for epsilon in [RouterEpsilon::Legacy, RouterEpsilon::Official] {
            for (name, weight, bias) in [
                ("exact ties", zero_weight.clone(), zero_bias.clone()),
                ("near ties", zero_weight.clone(), near_tie_bias.clone()),
                ("saturated", saturated_weight.clone(), zero_bias.clone()),
            ] {
                let (_, eager, x) = q8_fixture_with_packing(weight.clone(), epsilon, false);
                let (_, packed, _) = q8_fixture_with_packing(weight, epsilon, true);
                let mut eager = eager;
                let mut packed = packed;
                eager.router.e_score_correction_bias = bias.clone();
                packed.router.e_score_correction_bias = bias;
                let ExpertStorage::Grouped(eager_experts) = &eager.experts.storage else {
                    unreachable!()
                };
                let ExpertStorage::Grouped(packed_experts) = &packed.experts.storage else {
                    unreachable!()
                };
                assert!(eager_experts.gate_up_proj.is_none());
                let gate_up = packed_experts.gate_up_proj.as_ref().unwrap();
                assert_eq!(gate_up.weight.shape(), [10, 128, 16]);
                assert_eq!(packed_experts.gate_proj.weight.shape(), [10, 64, 16]);
                assert_eq!(packed_experts.up_proj.weight.shape(), [10, 64, 16]);

                for input in [
                    x.clone(),
                    bf16_array(&[-1000.0; 64], &[64]),
                    bf16_array(&[1000.0; 64], &[64]),
                ] {
                    let expected_routing = eager.router.route(&input).unwrap();
                    let routing = packed.router.route(&input).unwrap();
                    assert_eq!(
                        routing.ids.to_vec_cast::<i32>().unwrap(),
                        expected_routing.ids.to_vec_cast::<i32>().unwrap(),
                        "{name}, {epsilon:?}"
                    );
                    assert_same_f32(&routing.scores, &expected_routing.scores);
                    assert_same_f32(&routing.weights, &expected_routing.weights);
                    assert_same_output(
                        &packed.forward_eager(&input).unwrap(),
                        &eager.forward_eager(&input).unwrap(),
                    );
                }
            }
        }
    }

    #[test]
    fn packed_gate_up_views_preserve_chunked_prefill() {
        let router_weight = (0..10 * 64)
            .map(|index| ((index * 13 + index / 64 * 7) % 19) as f32 * 0.0625 - 0.5625)
            .collect::<Vec<_>>();
        let router_weight = bf16_array(&router_weight, &[10, 64]);
        for epsilon in [RouterEpsilon::Legacy, RouterEpsilon::Official] {
            let (_, eager, x) = q8_fixture_with_packing(router_weight.clone(), epsilon, false);
            let (_, packed, _) = q8_fixture_with_packing(router_weight.clone(), epsilon, true);
            let values = (0..3 * 64)
                .map(|index| ((index * 11 + index / 64 * 23) % 29) as f32 * 0.0625 - 0.875)
                .collect::<Vec<_>>();
            let chunk = ops::stack(
                &[
                    x,
                    bf16_array(&values[64..128], &[64]),
                    bf16_array(&values[128..], &[64]),
                ],
                0,
            )
            .unwrap();
            assert_same_output(
                &packed.forward_chunk(&chunk).unwrap(),
                &eager.forward_chunk(&chunk).unwrap(),
            );
        }
    }

    #[test]
    fn fused_router_matches_eager_bits_for_192_experts_and_extreme_scores() {
        let zero_weight = bf16_array(&[0.0; 192 * 64], &[192, 64]);
        let saturated_weight = bf16_array(&[1000.0; 192 * 64], &[192, 64]);
        let zero_bias = Array::from_slice(&[0.0_f32; 192], &[192]);
        let mut near_tie = vec![0.0_f32; 192];
        for (index, value) in near_tie.iter_mut().take(5).enumerate() {
            *value = (index as i32 - 2) as f32 * f32::EPSILON;
        }
        let near_tie_bias = Array::from_slice(&near_tie, &[192]);
        let diverse_weight = bf16_array(
            &(0..192 * 64)
                .map(|index| ((index * 13 + index / 64 * 7) % 19) as f32 * 0.0625 - 0.5625)
                .collect::<Vec<_>>(),
            &[192, 64],
        );
        let diverse_bias = Array::from_slice(
            &(0..192)
                .map(|index| (index % 11) as f32 * 0.03125 - 0.15625)
                .collect::<Vec<_>>(),
            &[192],
        );
        let input = bf16_array(
            &(0..64)
                .map(|index| (index % 17) as f32 * 0.125 - 1.0)
                .collect::<Vec<_>>(),
            &[64],
        );
        for epsilon in [RouterEpsilon::Legacy, RouterEpsilon::Official] {
            for (name, weight, bias) in [
                ("exact ties", zero_weight.clone(), zero_bias.clone()),
                ("near ties", zero_weight.clone(), near_tie_bias.clone()),
                ("saturated", saturated_weight.clone(), zero_bias.clone()),
                ("diverse", diverse_weight.clone(), diverse_bias.clone()),
            ] {
                let router = Router::new(weight, bias).with_epsilon(epsilon);
                for input in [
                    input.clone(),
                    bf16_array(&[-1000.0; 64], &[64]),
                    bf16_array(&[1000.0; 64], &[64]),
                ] {
                    let expected = router.route_eager(&input).unwrap();
                    let actual = router.route_fused(&input).unwrap();
                    assert_eq!(
                        actual.ids.to_vec_cast::<u32>().unwrap(),
                        expected.ids.to_vec_cast::<u32>().unwrap(),
                        "{name}, {epsilon:?}"
                    );
                    assert_same_f32_bits(&actual.scores, &expected.scores);
                    assert_same_f32_bits(&actual.weights, &expected.weights);
                }
            }
        }
    }

    #[test]
    fn m1_down_combine_preserves_rows_routing_and_shared_addition() {
        let zero_weight = bf16_array(&[0.0; 10 * 64], &[10, 64]);
        let saturated_weight = bf16_array(&[1000.0; 10 * 64], &[10, 64]);
        let zero_bias = Array::from_slice(&[0.0_f32; 10], &[10]);
        let near_tie_bias = Array::from_slice(
            &[
                0.0,
                f32::EPSILON,
                -f32::EPSILON,
                2.0 * f32::EPSILON,
                -2.0 * f32::EPSILON,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
            ],
            &[10],
        );
        for epsilon in [RouterEpsilon::Legacy, RouterEpsilon::Official] {
            for (name, weight, bias) in [
                ("exact ties", zero_weight.clone(), zero_bias.clone()),
                ("near ties", zero_weight.clone(), near_tie_bias.clone()),
                ("saturated", saturated_weight.clone(), zero_bias.clone()),
            ] {
                let (_, mut grouped, x) = q8_fixture(weight, epsilon);
                grouped.router.e_score_correction_bias = bias;
                let ExpertStorage::Grouped(experts) = &grouped.experts.storage else {
                    unreachable!()
                };
                for input in [
                    x.clone(),
                    bf16_array(&[-1000.0; 64], &[64]),
                    bf16_array(&[1000.0; 64], &[64]),
                ] {
                    let routing = grouped.router.route_eager(&input).unwrap();
                    let hidden = experts.gather_hidden(&input, &routing.ids).unwrap();
                    let expected_rows = experts
                        .down_proj
                        .gather_mlx(&hidden, &routing.ids, None, false)
                        .unwrap()
                        .reshape(&[EXPERTS_PER_TOKEN as i32, -1])
                        .unwrap();
                    let actual_rows = experts
                        .down_proj
                        .gather_m1_combine(&hidden, &routing.ids, &routing.weights, true)
                        .unwrap();
                    assert_bf16_close(
                        &actual_rows,
                        &expected_rows.to_vec_cast::<f32>().unwrap(),
                        1,
                    );
                    let expected_routed = expected_rows
                        .as_dtype(Dtype::Float32)
                        .unwrap()
                        .multiply(routing.weights.try_index((.., NewAxis)).unwrap())
                        .unwrap()
                        .sum_axis(0, false)
                        .unwrap()
                        .as_dtype(Dtype::Bfloat16)
                        .unwrap();
                    let actual_routed = experts.forward_gather_occupancy(&input, &routing).unwrap();
                    assert_bf16_parity(&actual_routed, &expected_routed, 2);
                    assert_bf16_parity(
                        &actual_routed
                            .add(grouped.shared_expert.forward(&input).unwrap())
                            .unwrap(),
                        &grouped.forward_eager(&input).unwrap(),
                        2,
                    );

                    let fused_routing = grouped.router.route_fused(&input).unwrap();
                    assert_eq!(
                        fused_routing.ids.to_vec_cast::<u32>().unwrap(),
                        routing.ids.to_vec_cast::<u32>().unwrap(),
                        "{name}, {epsilon:?}"
                    );
                    let fused = experts
                        .forward_gather_occupancy(&input, &fused_routing)
                        .unwrap()
                        .add(grouped.shared_expert.forward(&input).unwrap())
                        .unwrap();
                    assert_bf16_parity(&fused, &grouped.forward_eager(&input).unwrap(), 2);
                }
            }
        }
    }

    #[test]
    fn m1_down_combine_matches_stock_at_gigachat_shape() {
        let down = grouped_q8_linear(192, 2560, 768);
        let ids = Array::from_slice(&[0_u32, 1, 17, 63, 64, 127, 128, 191], &[8]);
        let weights = Array::from_slice(&[0.3125_f32; 8], &[8]);
        let values = (0..8 * 768)
            .map(|index| ((index * 11 + index / 768 * 23) % 29) as f32 * 0.0625 - 0.875)
            .collect::<Vec<_>>();
        let hidden = bf16_array(&values, &[8, 1, 768]);
        let expected_rows = down
            .gather_mlx(&hidden, &ids, None, false)
            .unwrap()
            .reshape(&[8, 2560])
            .unwrap();
        let mut actual = down
            .gather_m1_combine_outputs(&hidden, &ids, &weights, true)
            .unwrap();
        let actual_rows = actual.remove(1);
        let actual_routed = actual.remove(0);
        assert_grouped_close(&actual_rows, &expected_rows, 4.0);
        let expected_routed = expected_rows
            .as_dtype(Dtype::Float32)
            .unwrap()
            .multiply(weights.try_index((.., NewAxis)).unwrap())
            .unwrap()
            .sum_axis(0, false)
            .unwrap()
            .as_dtype(Dtype::Bfloat16)
            .unwrap();
        assert_grouped_close(&actual_routed, &expected_routed, 1.0);
    }

    #[test]
    fn compiled_moe_matches_eager_for_ties_near_ties_and_epsilon_policies() {
        let zero_weight = bf16_array(&[0.0; 10 * 64], &[10, 64]);
        let saturated_weight = bf16_array(&[1000.0; 10 * 64], &[10, 64]);
        let zero_bias = Array::from_slice(&[0.0_f32; 10], &[10]);
        let near_tie_bias = Array::from_slice(
            &[
                0.0,
                f32::EPSILON,
                -f32::EPSILON,
                2.0 * f32::EPSILON,
                -2.0 * f32::EPSILON,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
            ],
            &[10],
        );
        for epsilon in [RouterEpsilon::Legacy, RouterEpsilon::Official] {
            for (name, weight, bias) in [
                ("exact ties", zero_weight.clone(), zero_bias.clone()),
                ("near ties", zero_weight.clone(), near_tie_bias.clone()),
                ("saturated", saturated_weight.clone(), zero_bias.clone()),
            ] {
                let (_, mut grouped, x) = q8_fixture(weight, epsilon);
                grouped.router.e_score_correction_bias = bias;
                assert!(
                    grouped
                        .forward_compiled(&x.reshape(&[1, 64]).unwrap())
                        .unwrap()
                        .is_none()
                );
                for input in [
                    x.clone(),
                    bf16_array(&[-1000.0; 64], &[64]),
                    bf16_array(&[1000.0; 64], &[64]),
                ] {
                    let expected = grouped.forward_eager(&input).unwrap();
                    let expected_routing = grouped.router.route(&input).unwrap();
                    let (actual, routing) = grouped.forward_compiled(&input).unwrap().unwrap();
                    assert_same_output(&actual, &expected);
                    assert_eq!(
                        routing.ids.to_vec_cast::<i32>().unwrap(),
                        expected_routing.ids.to_vec_cast::<i32>().unwrap(),
                        "{name}, {epsilon:?}"
                    );
                    assert_same_f32(&routing.scores, &expected_routing.scores);
                    assert_same_f32(&routing.weights, &expected_routing.weights);
                }
            }
        }
    }

    #[test]
    fn compiled_moe_is_not_used_for_legacy_expert_dispatch() {
        let router_weight = bf16_array(&[0.0; 10 * 64], &[10, 64]);
        let (legacy, _, x) = q8_fixture(router_weight, RouterEpsilon::Legacy);
        assert!(legacy.forward_compiled(&x).unwrap().is_none());
    }

    #[test]
    fn inverse_permutation_scatter_preserves_route_order_and_expert_outputs() {
        let routes = [
            (
                "balanced",
                [
                    [0, 1, 2, 3, 4, 5, 6, 7],
                    [2, 3, 4, 5, 6, 7, 8, 9],
                    [0, 2, 4, 6, 8, 1, 3, 5],
                    [1, 3, 5, 7, 9, 0, 2, 4],
                ]
                .concat(),
            ),
            (
                "skewed",
                [
                    [0, 1, 2, 3, 4, 5, 6, 7],
                    [0, 1, 2, 3, 4, 5, 6, 8],
                    [0, 1, 2, 3, 4, 5, 6, 9],
                    [0, 1, 2, 3, 4, 5, 7, 8],
                ]
                .concat(),
            ),
            (
                "repeated-expert",
                (0..32).map(|slot| (slot % 2) as u32).collect(),
            ),
            ("all-one-expert", vec![0; 32]),
        ];
        let (_, grouped, x) = q8_fixture(
            bf16_array(&[0.0; 10 * 64], &[10, 64]),
            RouterEpsilon::Legacy,
        );
        let x = ops::stack(&vec![x; 4], 0).unwrap();
        let ExpertStorage::Grouped(experts) = &grouped.experts.storage else {
            unreachable!()
        };
        for (name, ids) in routes {
            let ids = Array::from_slice(&ids, &[4, EXPERTS_PER_TOKEN as i32]);
            let order = ops::argsort_axis(&ids.reshape(&[32]).unwrap(), 0).unwrap();
            let expected = ops::argsort_axis(&order, 0).unwrap();
            let actual = inverse_permutation_scatter(&order).unwrap();
            assert_eq!(actual.dtype(), Dtype::Uint32, "{name}");
            assert_eq!(actual.shape(), expected.shape(), "{name}");
            assert_eq!(
                actual.to_vec_cast::<u32>().unwrap(),
                expected.to_vec_cast::<u32>().unwrap(),
                "{name}"
            );

            let unsorted = experts.forward_gather_chunk_impl(&x, &ids, false).unwrap();
            let (sorted, _) = experts
                .forward_gather_chunk_ordered(&x, &ids, true, false, false)
                .unwrap();
            let sorted = sorted
                .take_axis(&actual, 0)
                .unwrap()
                .reshape(&[4, EXPERTS_PER_TOKEN as i32, -1])
                .unwrap();
            assert_same_output(&sorted, &unsorted);
        }
    }

    #[test]
    fn chunk_routing_matches_single_token_rows_for_t1_and_t3() {
        let router_weight = (0..10 * 64)
            .map(|index| ((index * 13 + index / 64 * 7) % 19) as f32 * 0.0625 - 0.5625)
            .collect::<Vec<_>>();
        let (_, grouped, x) =
            q8_fixture(bf16_array(&router_weight, &[10, 64]), RouterEpsilon::Legacy);
        assert_chunk_route_matches_single(&grouped.router, &x.reshape(&[1, 64]).unwrap());

        let values = (0..3 * 64)
            .map(|index| {
                let token = index / 64;
                ((index * 11 + token * 23) % 29) as f32 * 0.0625 - 0.875
            })
            .collect::<Vec<_>>();
        let chunk = bf16_array(&values, &[3, 64]);
        assert_chunk_route_matches_single(&grouped.router, &chunk);
    }

    #[test]
    fn small_prompt_dispatch_has_explicit_ranges_and_large_tile_boundaries() {
        for tokens in 1..=512 {
            let rows = tokens * 8;
            assert_eq!(
                offset_down_enabled(rows),
                (96..=176).contains(&tokens),
                "tokens={tokens}"
            );
            assert_eq!(
                gather_rhs_enabled(tokens, false),
                tokens == 128 || tokens == 512,
                "tokens={tokens}"
            );
            assert_eq!(
                prefer_stock_rhs(tokens, false),
                tokens == 512,
                "tokens={tokens}"
            );
            assert_eq!(
                large_tiled_eligible(rows, 192),
                tokens >= 192,
                "tokens={tokens}"
            );
            assert_eq!(
                inverse_uses_scatter(rows, None),
                (96..=176).contains(&tokens) || (256..=384).contains(&tokens),
                "tokens={tokens}"
            );
        }
        for tokens in [128, 511, 512, 513, 1023, 1024, 1025, 2048] {
            assert_eq!(
                gather_rhs_enabled(tokens, false),
                matches!(tokens, 128 | 512 | 1024),
                "tokens={tokens}"
            );
            assert_eq!(
                prefer_stock_rhs(tokens, false),
                matches!(tokens, 512 | 1024),
                "tokens={tokens}"
            );
        }
        for rows in [768, 1024, 1535] {
            assert!(offset_down_eligible(rows, 192), "rows={rows}");
        }
        for rows in [8, 767, 1536, 4096] {
            assert!(!offset_down_eligible(rows, 192), "rows={rows}");
        }
        assert!(!large_tiled_eligible(1535, 192));
        assert!(large_tiled_eligible(1536, 192));
        assert!(large_tiled_eligible(4096, 192));
        for slots in [768, 1024, 1023, 1025, 1408, 2048, 3072] {
            assert!(inverse_uses_scatter(slots, None), "slots={slots}");
        }
        for slots in [8, 512, 760, 1416, 1536, 2040, 3080, 4096] {
            assert!(!inverse_uses_scatter(slots, None), "slots={slots}");
        }
        assert!(inverse_uses_scatter(128, Some(true)));
        assert!(!inverse_uses_scatter(1024, Some(false)));
        assert!(!stock_offset_down_enabled(4096, false));
        assert!(stock_offset_down_enabled(4096, true));
        assert!(!stock_offset_down_enabled(4095, true));
        assert!(!stock_offset_down_enabled(8192, true));
        assert!(stock_offset_all_enabled(512, false));
        assert!(stock_offset_all_enabled(512, true));
        assert!(stock_offset_all_enabled(1024, true));
        assert!(stock_offset_all_enabled(1024, false));
        assert!(!stock_offset_all_enabled(2048, false));
        assert!(stock_offset_all_enabled(2048, true));
        assert!(!gather_rhs_enabled(2048, false));
        assert!(gather_rhs_enabled(2048, true));
        assert!(!prefer_stock_rhs(2048, false));
        assert!(prefer_stock_rhs(2048, true));
    }

    #[test]
    fn compiled_chunk_router_matches_eager_bits_for_both_epsilon_policies() {
        let weight = bf16_array(
            &(0..192 * 64)
                .map(|index| ((index * 13 + index / 64 * 7) % 19) as f32 * 0.0625 - 0.5625)
                .collect::<Vec<_>>(),
            &[192, 64],
        );
        let bias = Array::from_slice(
            &(0..192)
                .map(|index| (index % 11) as f32 * 0.03125 - 0.15625)
                .collect::<Vec<_>>(),
            &[192],
        );
        let input = bf16_array(
            &(0..4 * 64)
                .map(|index| ((index * 11 + index / 64 * 23) % 29) as f32 * 0.0625 - 0.875)
                .collect::<Vec<_>>(),
            &[4, 64],
        );
        for epsilon in [RouterEpsilon::Legacy, RouterEpsilon::Official] {
            let router = Router::new(weight.clone(), bias.clone()).with_epsilon(epsilon);
            let expected = router.route_chunk(&input).unwrap();
            let actual = router.route_chunk_compiled(&input).unwrap();
            assert_eq!(
                actual
                    .ids
                    .contiguous()
                    .unwrap()
                    .to_vec_exact::<u32>()
                    .unwrap(),
                expected
                    .ids
                    .contiguous()
                    .unwrap()
                    .to_vec_exact::<u32>()
                    .unwrap()
            );
            assert_same_f32_bits(&actual.scores, &expected.scores);
            assert_same_f32_bits(&actual.weights, &expected.weights);
        }
    }

    #[test]
    fn route_stats_measure_real_occupancy_and_padding() {
        let stats = route_stats(&[0, 0, 0, 2, 2, 4, 4, 4, 4, 4, 4], 8);
        assert_eq!(stats.distinct_experts, 3);
        assert_eq!(stats.mean_rows_per_expert, 11.0 / 3.0);
        assert_eq!(stats.min_rows_per_expert, 0);
        assert_eq!(stats.max_rows_per_expert, 6);
        assert_eq!(stats.bm16_useful_fraction, 11.0 / 48.0);
        let empty = route_stats(&[], 8);
        assert_eq!(empty, RouteStats::default());
    }

    #[test]
    fn chunk_forward_matches_single_token_rows_for_both_backends() {
        let router_weight = (0..10 * 64)
            .map(|index| ((index * 13 + index / 64 * 7) % 19) as f32 * 0.0625 - 0.5625)
            .collect::<Vec<_>>();
        let (legacy, grouped, x) =
            q8_fixture(bf16_array(&router_weight, &[10, 64]), RouterEpsilon::Legacy);
        let other = (0..64)
            .map(|index| ((index * 11 + 23) % 29) as f32 * 0.0625 - 0.875)
            .collect::<Vec<_>>();
        let third = (0..64)
            .map(|index| ((index * 5 + 7) % 31) as f32 * 0.125 - 1.75)
            .collect::<Vec<_>>();
        let rows = [
            x.clone(),
            bf16_array(&other, &[64]),
            x.clone(),
            bf16_array(&third, &[64]),
        ];
        let chunk = ops::stack(&rows, 0).unwrap();
        let routing = grouped.router.route_chunk(&chunk).unwrap();
        assert_eq!(
            routing
                .ids
                .try_index(0)
                .unwrap()
                .to_vec_cast::<i32>()
                .unwrap(),
            routing
                .ids
                .try_index(2)
                .unwrap()
                .to_vec_cast::<i32>()
                .unwrap()
        );

        for moe in [&legacy, &grouped] {
            assert_chunk_forward_matches_single(moe, &x.reshape(&[1, 64]).unwrap());
            assert_chunk_forward_matches_single(moe, &chunk);
        }
        let ExpertStorage::Grouped(experts) = &grouped.experts.storage else {
            unreachable!()
        };
        let ids = grouped.router.route_chunk(&chunk).unwrap().ids;
        let expected = experts
            .forward_gather_chunk_impl(&chunk, &ids, false)
            .unwrap();
        let sorted = experts
            .forward_gather_chunk_impl(&chunk, &ids, true)
            .unwrap();
        assert_same_output(&sorted, &expected);

        let (rhs, restore) = experts
            .forward_gather_chunk_ordered(&chunk, &ids, true, true, false)
            .unwrap();
        let rhs = rhs
            .take_axis(&restore.unwrap(), 0)
            .unwrap()
            .reshape(&[4, EXPERTS_PER_TOKEN as i32, -1])
            .unwrap();
        assert_grouped_close(&rhs, &expected, 1.0);
    }

    #[test]
    fn chunk_forward_preserves_extreme_policies_for_both_backends() {
        for epsilon in [RouterEpsilon::Legacy, RouterEpsilon::Official] {
            let (legacy, grouped, _) =
                q8_fixture(bf16_array(&[1000.0; 10 * 64], &[10, 64]), epsilon);
            let chunk = bf16_array(
                &[-1000.0, 1000.0, -1000.0]
                    .into_iter()
                    .flat_map(|value| [value; 64])
                    .collect::<Vec<_>>(),
                &[3, 64],
            );
            assert_chunk_route_matches_single(&grouped.router, &chunk);
            for moe in [&legacy, &grouped] {
                assert_chunk_forward_matches_single(moe, &chunk);
            }

            let output = grouped.forward_chunk(&chunk).unwrap();
            let output = output.to_vec_cast::<f32>().unwrap();
            for (row, values) in output.chunks_exact(64).enumerate() {
                if epsilon == RouterEpsilon::Legacy && row != 1 {
                    assert!(values.iter().all(|value| value.is_nan()));
                } else {
                    assert!(values.iter().all(|value| value.is_finite()));
                }
            }
        }
    }

    #[test]
    fn shared_expert_async_matches_sequential_bitwise() {
        let sequential = output_fixture();
        let concurrent = output_fixture();
        let input = bf16_array(&[0.5, -1.0, 2.0, 0.25], &[2, 2]);
        let expected = sequential
            .forward_chunk_with_shared_async(&input, false)
            .unwrap();
        let actual = concurrent
            .forward_chunk_with_shared_async(&input, true)
            .unwrap();
        assert_same_output(&actual, &expected);
    }

    #[test]
    fn chunk_forward_marks_only_the_layer_warm_after_success() {
        let moe = output_fixture();
        assert!(!moe.prefill_warm.get());
        moe.forward_chunk(&bf16_array(&[1.0, 2.0], &[1, 2]))
            .unwrap();
        assert!(moe.prefill_warm.get());
    }

    #[test]
    fn zero_input_produces_zero_moe_output() {
        let output = output_fixture()
            .forward(&bf16_array(&[0.0, 0.0], &[2]))
            .unwrap();

        assert_eq!(output.shape(), [2]);
        assert_eq!(output.to_vec_cast::<f32>().unwrap(), [0.0, 0.0]);
    }

    #[test]
    fn official_epsilon_handles_zero_scores_while_legacy_default_preserves_nan() {
        let weight = bf16_array(&[1000.0; 10], &[10, 1]);
        let bias = Array::from_slice(&[0.0_f32; 10], &[10]);
        let x = bf16_array(&[-1000.0], &[1]);
        let legacy = Router::new(weight.clone(), bias.clone());
        assert_eq!(legacy.epsilon, RouterEpsilon::Legacy);

        let legacy_routing = legacy.route(&x).unwrap();
        let official_routing = legacy
            .with_epsilon(RouterEpsilon::Official)
            .route(&x)
            .unwrap();

        assert!(
            legacy_routing.scores.to_vec_cast::<f32>().unwrap()[..EXPERTS_PER_TOKEN]
                .iter()
                .all(|&score| score == 0.0)
        );
        assert!(
            legacy_routing
                .weights
                .to_vec_cast::<f32>()
                .unwrap()
                .iter()
                .all(|weight| weight.is_nan())
        );
        assert_eq!(
            official_routing.weights.to_vec_cast::<f32>().unwrap(),
            [0.0; EXPERTS_PER_TOKEN]
        );
    }

    #[test]
    fn saturated_one_scores_remain_finite_with_equal_extreme_weights() {
        let router = Router::new(
            bf16_array(&[1000.0; 10], &[10, 1]),
            Array::from_slice(&[0.0_f32; 10], &[10]),
        );
        let routing = router.route(&bf16_array(&[1000.0], &[1])).unwrap();

        assert!(
            routing.scores.to_vec_cast::<f32>().unwrap()[..EXPERTS_PER_TOKEN]
                .iter()
                .all(|&score| score == 1.0)
        );
        assert_f32_close(
            &routing.weights,
            &[2.5 / EXPERTS_PER_TOKEN as f32; EXPERTS_PER_TOKEN],
            0.0,
        );
    }
}
