use std::cell::RefCell;

use mlx_rs::{
    Array, Dtype,
    error::{Exception, Result},
    fast::{self, MetalKernel, MetalKernelOptions, MetalKernelOutput, TemplateArg},
    nn,
    ops::{self, indexing::TryIndexOp},
    transforms,
};

use crate::ops::with_cached_metal_kernel;

use super::{EXPERTS_PER_TOKEN, OFFICIAL_ROUTER_EPSILON, ROUTED_SCALING_FACTOR, metal};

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

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub(super) enum FusedBatchMode {
    #[default]
    Off,
    All,
    Qualified(u8),
}

impl FusedBatchMode {
    fn selects(self, tokens: i32, warm_prefill: bool) -> bool {
        match self {
            Self::Off => false,
            Self::All => true,
            Self::Qualified(bits) => fused_batch_default(bits, tokens, warm_prefill),
        }
    }
}

pub(super) fn fused_batch_default(bits: u8, tokens: i32, warm_prefill: bool) -> bool {
    warm_prefill
        && match bits {
            4 | 6 => tokens > 0 && tokens <= 1024,
            8 => tokens > 0 && tokens <= 128,
            _ => false,
        }
}

pub(super) fn router_logits_policy(value: Option<&str>) -> bool {
    !matches!(
        value,
        Some("off" | "0" | "false" | "none" | "stock" | "legacy" | "mlx")
    )
}

pub(super) fn router_logits_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        router_logits_policy(std::env::var("GIGA_MOE_ROUTER_LOGITS").ok().as_deref())
    })
}

pub(super) fn router_logits_eligible(x: &Array, weight: &Array) -> bool {
    let xs = x.shape();
    let ws = weight.shape();
    xs.len() == 2
        && ws.len() == 2
        && xs[0] >= 64
        && xs[1] > 0
        && xs[1] == ws[1]
        && ws[0] > 0
        && xs[1] % 16 == 0
        && x.dtype() == Dtype::Bfloat16
        && weight.dtype() == Dtype::Bfloat16
}

pub(super) fn router_logits(x: &Array, weight: &Array) -> Result<Array> {
    if !router_logits_eligible(x, weight) {
        return Err(Exception::custom(
            "router logits Metal kernel requires BF16 [tokens, inputs] and [outputs, inputs] with inputs divisible by 16",
        ));
    }
    let tokens = x.shape()[0];
    let inputs = x.shape()[1];
    let outputs = weight.shape()[0];
    debug_assert_eq!(inputs, weight.shape()[1]);
    let n_tiles = (outputs + 63) / 64;
    let m_tiles = (tokens + 63) / 64;
    thread_local! {
        static KERNEL: RefCell<Option<MetalKernel>> = const { RefCell::new(None) };
    }
    with_cached_metal_kernel(
        &KERNEL,
        || {
            MetalKernel::new(
                "giga_moe_router_logits",
                &["x", "weight"],
                &["out"],
                metal::ROUTER_LOGITS,
                MetalKernelOptions {
                    header: metal::ROUTER_LOGITS_HEADER.to_string(),
                    ensure_row_contiguous: true,
                    ..Default::default()
                },
            )
        },
        |kernel| {
            let mut outputs_array = unsafe {
                // SAFETY: each eligible 64x64 tile covers the runtime
                // [tokens, outputs] FP32 logits output with tail guards; every
                // output element is written exactly once.
                kernel.apply(
                    &[x, weight],
                    &[MetalKernelOutput {
                        shape: vec![tokens, outputs],
                        dtype: Dtype::Float32,
                    }],
                    (n_tiles * 128, m_tiles, 1),
                    (128, 1, 1),
                    fast::MetalKernelApplyOptions::default(),
                )?
            };
            Ok(outputs_array.remove(0))
        },
    )
}

pub(super) fn prewarm_router_logits(weight: &Array) {
    if !router_logits_enabled() {
        return;
    }
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        let ws = weight.shape();
        if ws.len() != 2 || ws[1] <= 0 {
            return;
        }
        let Ok(x) = Array::zeros::<half::bf16>(&[64, ws[1]]) else {
            return;
        };
        if let Ok(logits) = router_logits(&x, weight) {
            let _ = transforms::eval([&logits]);
        }
    });
}

/// GigaChat4's bias-free router projection and selection-only correction bias.
#[derive(Debug, Clone)]
pub struct Router {
    /// Router weights stored as `[experts, hidden]`.
    pub weight: Array,
    pub e_score_correction_bias: Array,
    pub epsilon: RouterEpsilon,
    fp32_weight: RefCell<Option<Array>>,
    fp32_bias: RefCell<Option<Array>>,
    cache_fp32_weight: bool,
    cache_decode_fp32: bool,
    fused_select: bool,
    fused_batch: FusedBatchMode,
    fused_gemv: bool,
}

impl Router {
    pub fn new(weight: Array, e_score_correction_bias: Array) -> Self {
        Self {
            weight,
            e_score_correction_bias,
            epsilon: RouterEpsilon::Legacy,
            fp32_weight: RefCell::new(None),
            fp32_bias: RefCell::new(None),
            cache_fp32_weight: true,
            cache_decode_fp32: true,
            fused_select: false,
            fused_batch: FusedBatchMode::Off,
            fused_gemv: false,
        }
    }

    pub(super) fn set_fp32_cast_cache(&mut self, enabled: bool) {
        self.cache_fp32_weight = enabled;
        self.fp32_weight.replace(None);
        self.fp32_bias.replace(None);
    }

    pub(super) fn set_decode_cast_cache(&mut self, enabled: bool) {
        self.cache_decode_fp32 = enabled;
        self.fp32_weight.replace(None);
        self.fp32_bias.replace(None);
    }

    pub(super) fn set_fused_select(&mut self, enabled: bool) {
        self.fused_select = enabled;
    }

    pub(super) fn set_fused_batch_mode(&mut self, mode: FusedBatchMode) {
        self.fused_batch = mode;
    }

    pub(super) fn set_fused_gemv(&mut self, enabled: bool) {
        self.fused_gemv = enabled;
    }

    pub fn with_epsilon(mut self, epsilon: RouterEpsilon) -> Self {
        self.epsilon = epsilon;
        self
    }

    fn repeat_cast() -> bool {
        crate::cached_env!(bool, "GIGA_MOE_ROUTER_CAST", |value| value
            == Some("repeat"))
    }

    fn fp32_weight(&self, decode_cache: bool) -> Result<Array> {
        if Self::repeat_cast() || !(self.cache_fp32_weight || decode_cache) {
            return self.weight.as_dtype(Dtype::Float32);
        }
        let mut cached = self.fp32_weight.borrow_mut();
        if cached.is_none() {
            *cached = Some(self.weight.as_dtype(Dtype::Float32)?);
        }
        Ok(cached
            .as_ref()
            .expect("router weight cache initialized")
            .clone())
    }

    fn fp32_bias(&self, decode_cache: bool) -> Result<Array> {
        if Self::repeat_cast()
            || !(decode_cache || (self.cache_fp32_weight && self.cache_decode_fp32))
        {
            return self.e_score_correction_bias.as_dtype(Dtype::Float32);
        }
        let mut cached = self.fp32_bias.borrow_mut();
        if cached.is_none() {
            *cached = Some(self.e_score_correction_bias.as_dtype(Dtype::Float32)?);
        }
        Ok(cached
            .as_ref()
            .expect("router bias cache initialized")
            .clone())
    }

    /// Routes one token, retaining both device IDs and unmodified sigmoid scores.
    pub fn route(&self, x: &Array) -> Result<Routing> {
        self.route_impl(x, false)
    }

    #[cfg(test)]
    pub(super) fn route_eager(&self, x: &Array) -> Result<Routing> {
        self.route_impl(x, false)
    }

    pub(super) fn route_fused(&self, x: &Array) -> Result<Routing> {
        self.route_impl(x, true)
    }

    fn route_impl(&self, x: &Array, fused_normalization: bool) -> Result<Routing> {
        let decode_cache = fused_normalization && self.cache_decode_fp32;
        let logits = if fused_normalization
            && self.fused_select
            && self.fused_gemv
            && router_gemv_eligible(x, &self.weight)
        {
            router_gemv(x, &self.weight)?
        } else {
            x.as_dtype(Dtype::Float32)?
                .matmul(self.fp32_weight(decode_cache)?.t())?
        };
        let bias = self.fp32_bias(decode_cache)?;
        if fused_normalization && self.fused_select {
            return fused_route_select(&logits, &bias, self.epsilon);
        }
        let scores = nn::sigmoid(logits)?;
        let scores_for_choice = scores.add(bias)?;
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
        let tokens = x.shape().first().copied().unwrap_or(0);
        self.route_chunk_impl(x, self.fused_batch.selects(tokens, true))
    }

    /// Routes a prefill chunk, qualifying the fused batch selector by warm state and size.
    pub(super) fn route_chunk_regime(&self, x: &Array, warm_prefill: bool) -> Result<Routing> {
        let tokens = x.shape().first().copied().unwrap_or(0);
        self.route_chunk_impl(x, self.fused_batch.selects(tokens, warm_prefill))
    }

    fn route_chunk_impl(&self, x: &Array, fused_batch: bool) -> Result<Routing> {
        if x.ndim() != 2 {
            return Err(Exception::custom(
                "router chunk input must have shape [tokens, hidden]",
            ));
        }
        let logits = if router_logits_enabled()
            && !compiled_prefill_router_enabled()
            && router_logits_eligible(x, &self.weight)
        {
            router_logits(x, &self.weight)?
        } else {
            x.as_dtype(Dtype::Float32)?
                .matmul(self.fp32_weight(false)?.t())?
        };
        let bias = self.fp32_bias(false)?;
        if self.fused_select && fused_batch && fused_route_select_batch_eligible(&logits, &bias) {
            let routing = fused_route_select_batch(&logits, &bias, self.epsilon)?;
            record_route_stats(&routing.ids)?;
            return Ok(routing);
        }
        let scores = nn::sigmoid(logits)?;
        let scores_for_choice = scores.add(bias)?;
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
    pub(super) fn route_chunk_compiled(&self, x: &Array) -> Result<Routing> {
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

pub(super) fn compiled_prefill_router_enabled() -> bool {
    crate::cached_env!(bool, "GIGA_MOE_ROUTER", |value| value == Some("compiled"))
}

#[derive(Debug, Default, PartialEq)]
pub(super) struct RouteStats {
    pub(super) distinct_experts: usize,
    pub(super) mean_rows_per_expert: f64,
    pub(super) min_rows_per_expert: usize,
    pub(super) max_rows_per_expert: usize,
    pub(super) bm16_useful_fraction: f64,
}

pub(super) fn route_stats(ids: &[u32], expert_count: usize) -> RouteStats {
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
    static CALL: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    if !crate::cached_env!(bool, "GIGA_MOE_ROUTE_STATS", |value| value == Some("on")) {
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

fn router_gemv_eligible(vector: &Array, weight: &Array) -> bool {
    vector.shape() == [2560]
        && vector.dtype() == Dtype::Bfloat16
        && weight.shape() == [192, 2560]
        && weight.dtype() == Dtype::Bfloat16
}

pub(super) fn router_gemv(vector: &Array, weight: &Array) -> Result<Array> {
    thread_local! {
        static KERNEL: RefCell<Option<MetalKernel>> = const { RefCell::new(None) };
    }
    with_cached_metal_kernel(
        &KERNEL,
        || {
            MetalKernel::new(
                "giga_moe_router_gemv",
                &["vector", "weight"],
                &["logits"],
                metal::ROUTER_GEMV,
                MetalKernelOptions {
                    ensure_row_contiguous: true,
                    ..Default::default()
                },
            )
        },
        |kernel| {
            let mut outputs = unsafe {
                // SAFETY: 192 32-thread threadgroups each write one distinct output row;
                // every read stays inside the 2560-element vector and the
                // [192, 2560] weight matrix.
                kernel.apply(
                    &[vector, weight],
                    &[MetalKernelOutput {
                        shape: vec![192],
                        dtype: Dtype::Float32,
                    }],
                    (192 * 32, 1, 1),
                    (32, 1, 1),
                    Default::default(),
                )?
            };
            Ok(outputs.remove(0))
        },
    )
}

pub(super) fn prewarm_fused_router_gemv(weight: &Array) {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        let Ok(vector) = ops::zeros_dtype(&[2560], Dtype::Bfloat16) else {
            return;
        };
        if !router_gemv_eligible(&vector, weight) {
            return;
        }
        if let Ok(logits) = router_gemv(&vector, weight) {
            let _ = transforms::eval([&logits]);
        }
    });
}

pub(super) fn prewarm_fused_route_select() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        let logits = Array::from_slice(&[0.0_f32; 192], &[192]);
        let bias = Array::from_slice(&[0.0_f32; 192], &[192]);
        if let Ok(routing) = fused_route_select(&logits, &bias, RouterEpsilon::Legacy) {
            let _ = transforms::eval([&routing.scores, &routing.ids, &routing.weights]);
        }
    });
}

pub(super) fn prewarm_fused_route_select_batch() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        let logits = Array::from_slice(&[0.0_f32; 192], &[1, 192]);
        let bias = Array::from_slice(&[0.0_f32; 192], &[192]);
        if let Ok(routing) = fused_route_select_batch(&logits, &bias, RouterEpsilon::Legacy) {
            let _ = transforms::eval([&routing.scores, &routing.ids, &routing.weights]);
        }
    });
}

pub(super) fn fused_route_select(
    logits: &Array,
    bias: &Array,
    epsilon: RouterEpsilon,
) -> Result<Routing> {
    let shape = logits.shape();
    if shape.len() != 1
        || logits.dtype() != Dtype::Float32
        || bias.shape() != shape
        || bias.dtype() != Dtype::Float32
        || shape[0] < EXPERTS_PER_TOKEN as i32
    {
        return Err(Exception::custom(
            "fused routing selection requires matching 1D FP32 logits and bias with at least eight experts",
        ));
    }
    let experts = shape[0];
    let official = epsilon == RouterEpsilon::Official;
    thread_local! {
        static KERNELS: RefCell<Vec<((i32, bool), MetalKernel)>> = const { RefCell::new(Vec::new()) };
    }
    KERNELS.with(|cached| {
        let mut cached = cached.borrow_mut();
        let key = (experts, official);
        let position = match cached.iter().position(|(entry, _)| *entry == key) {
            Some(position) => position,
            None => {
                let source = metal::route_select_source(experts as usize, official);
                let kernel = MetalKernel::new(
                    "giga_moe_m1_route_select",
                    &["logits", "bias"],
                    &["scores", "ids", "weights"],
                    &source,
                    MetalKernelOptions {
                        ensure_row_contiguous: true,
                        ..Default::default()
                    },
                )?;
                cached.push((key, kernel));
                cached.len() - 1
            }
        };
        let mut outputs = unsafe {
            // SAFETY: each lane covers its strided experts within [0, experts), the single
            // simdgroup writes each score once, and lanes 0–7 write only the eight outputs.
            cached[position].1.apply(
                &[logits, bias],
                &[
                    MetalKernelOutput {
                        shape: vec![experts],
                        dtype: Dtype::Float32,
                    },
                    MetalKernelOutput {
                        shape: vec![EXPERTS_PER_TOKEN as i32],
                        dtype: Dtype::Uint32,
                    },
                    MetalKernelOutput {
                        shape: vec![EXPERTS_PER_TOKEN as i32],
                        dtype: Dtype::Float32,
                    },
                ],
                (32, 1, 1),
                (32, 1, 1),
                fast::MetalKernelApplyOptions::default(),
            )?
        };
        Ok(Routing {
            scores: outputs.remove(0),
            ids: outputs.remove(0),
            weights: outputs.remove(0),
        })
    })
}

fn fused_route_select_batch_eligible(logits: &Array, bias: &Array) -> bool {
    let shape = logits.shape();
    shape.len() == 2
        && shape[0] > 0
        && shape[1] >= EXPERTS_PER_TOKEN as i32
        && logits.dtype() == Dtype::Float32
        && bias.shape() == [shape[1]]
        && bias.dtype() == Dtype::Float32
}

pub(super) fn fused_route_select_batch(
    logits: &Array,
    bias: &Array,
    epsilon: RouterEpsilon,
) -> Result<Routing> {
    if !fused_route_select_batch_eligible(logits, bias) {
        return Err(Exception::custom(
            "fused batch routing selection requires [rows, experts] FP32 logits and [experts] FP32 bias with at least eight experts",
        ));
    }
    let shape = logits.shape();
    let rows = shape[0];
    let experts = shape[1];
    let official = epsilon == RouterEpsilon::Official;
    thread_local! {
        static KERNELS: RefCell<Vec<((i32, bool), MetalKernel)>> = const { RefCell::new(Vec::new()) };
    }
    KERNELS.with(|cached| {
        let mut cached = cached.borrow_mut();
        let key = (experts, official);
        let position = match cached.iter().position(|(entry, _)| *entry == key) {
            Some(position) => position,
            None => {
                let source = metal::route_select_batch_source(experts as usize, official);
                let kernel = MetalKernel::new(
                    "giga_moe_route_select_batch",
                    &["logits", "bias"],
                    &["scores", "ids", "weights"],
                    &source,
                    MetalKernelOptions {
                        ensure_row_contiguous: true,
                        ..Default::default()
                    },
                )?;
                cached.push((key, kernel));
                cached.len() - 1
            }
        };
        let mut outputs = unsafe {
            // SAFETY: one 32-thread simdgroup per row covers all experts in [0, experts),
            // writes each score once, and writes only the eight selected IDs and weights.
            cached[position].1.apply(
                &[logits, bias],
                &[
                    MetalKernelOutput {
                        shape: vec![rows, experts],
                        dtype: Dtype::Float32,
                    },
                    MetalKernelOutput {
                        shape: vec![rows, EXPERTS_PER_TOKEN as i32],
                        dtype: Dtype::Uint32,
                    },
                    MetalKernelOutput {
                        shape: vec![rows, EXPERTS_PER_TOKEN as i32],
                        dtype: Dtype::Float32,
                    },
                ],
                (rows * 32, 1, 1),
                (32, 1, 1),
                fast::MetalKernelApplyOptions::default(),
            )?
        };
        Ok(Routing {
            scores: outputs.remove(0),
            ids: outputs.remove(0),
            weights: outputs.remove(0),
        })
    })
}

pub(super) fn fused_route_weights(
    scores: &Array,
    ids: &Array,
    epsilon: RouterEpsilon,
) -> Result<Array> {
    if scores.ndim() != 1
        || scores.dtype() != Dtype::Float32
        || ids.shape() != [EXPERTS_PER_TOKEN as i32]
        || ids.dtype() != Dtype::Uint32
    {
        return Err(Exception::custom(
            "fused routing requires FP32 scores and eight u32 IDs",
        ));
    }
    thread_local! {
        static KERNEL: RefCell<Option<MetalKernel>> = const { RefCell::new(None) };
    }
    with_cached_metal_kernel(
        &KERNEL,
        || {
            MetalKernel::new(
                "giga_moe_m1_route_weights",
                &["scores", "ids"],
                &["weights"],
                metal::ROUTE_WEIGHTS,
                MetalKernelOptions {
                    ensure_row_contiguous: true,
                    ..Default::default()
                },
            )
        },
        |kernel| {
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
        },
    )
}
