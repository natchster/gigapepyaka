mod metal;
mod q4_batch;
mod router;

use router::compiled_prefill_router_enabled;
#[cfg(test)]
use router::{RouteStats, route_stats};
pub use router::{Router, RouterEpsilon, Routing};

use std::{
    cell::{Cell, RefCell},
    sync::atomic::{AtomicU64, Ordering},
    time::Instant,
};

use mlx_rs::{
    Array, Dtype,
    error::{Exception, Result},
    fast::{self, MetalKernel, MetalKernelOptions, MetalKernelOutput, TemplateArg},
    ops::{
        self, GatherQmmOptions, QuantizationMode, QuantizedMatmulOptions,
        indexing::{NewAxis, TryIndexOp},
    },
    transforms,
};

use crate::ops::{Linear, Mlp, clipped_swiglu, with_cached_metal_kernel};

pub const EXPERTS_PER_TOKEN: usize = 8;
pub const ROUTED_SCALING_FACTOR: f32 = 2.5;
pub const OFFICIAL_ROUTER_EPSILON: f32 = 1e-20;
static MOE_PROFILE_CALL: AtomicU64 = AtomicU64::new(0);

fn profile_moe_phase(
    call: Option<u64>,
    phase: &str,
    values: &[&Array],
    start: Instant,
) -> Result<Instant> {
    if let Some(call) = call {
        transforms::eval(values.iter().copied())?;
        eprintln!(
            "GIGA_MOE_DETAIL call={} phase={} seconds={:.6}",
            call,
            phase,
            start.elapsed().as_secs_f64()
        );
    }
    Ok(if call.is_some() {
        Instant::now()
    } else {
        start
    })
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
            Ok("on" | "joint") => usize::MAX,
            Ok("off") => 0,
            Err(std::env::VarError::NotPresent) => usize::MAX,
            Err(std::env::VarError::NotUnicode(_)) => 0,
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
    bits: u8,
}

impl GroupedLinear {
    fn pack(experts: &[Mlp], projection: fn(&Mlp) -> &Linear) -> Result<Self> {
        let mut weights = Vec::with_capacity(experts.len());
        let mut scales = Vec::with_capacity(experts.len());
        let mut biases = Vec::with_capacity(experts.len());
        let mut bits = None;
        for expert in experts {
            match projection(expert) {
                Linear::Affine {
                    weight,
                    scales: expert_scales,
                    biases: expert_biases,
                    bits: expert_bits,
                } => {
                    if bits.is_some_and(|bits| bits != *expert_bits) {
                        return Err(Exception::custom(
                            "grouped experts must use one quantization bit width",
                        ));
                    }
                    bits = Some(*expert_bits);
                    weights.push(weight.clone());
                    scales.push(expert_scales.clone());
                    biases.push(expert_biases.clone());
                }
                Linear::Dense { .. } => {
                    return Err(Exception::custom(
                        "gather-qmm requires affine routed experts",
                    ));
                }
            }
        }
        Self::from_stacked(
            &weights,
            &scales,
            &biases,
            bits.ok_or_else(|| Exception::custom("grouped experts cannot be empty"))?,
        )
    }

    fn from_stacked(
        weights: &[Array],
        scales: &[Array],
        biases: &[Array],
        bits: u8,
    ) -> Result<Self> {
        let grouped = Self {
            weight: ops::stack(weights, 0)?,
            scales: ops::stack(scales, 0)?,
            biases: ops::stack(biases, 0)?,
            bits,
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

    fn gather(
        &self,
        x: &Array,
        ids: &Array,
        lhs_indices: Option<&Array>,
        sorted: bool,
    ) -> Result<Array> {
        if self.bits == 4
            && ids.shape()[0] == 128 * EXPERTS_PER_TOKEN as i32
            && sorted
            && lhs_indices.is_none()
            && offset_down_enabled(ids.shape()[0])
            && offset_down_eligible(ids.shape()[0], self.weight.shape()[0])
        {
            return self.gather_offset_down(x, ids);
        }
        if self.bits == 6
            && q6_offset_all_enabled()
            && sorted
            && lhs_indices.is_none()
            && offset_down_enabled(ids.shape()[0])
            && offset_down_eligible(ids.shape()[0], self.weight.shape()[0])
        {
            return self.gather_offset_down(x, ids);
        }
        if self.bits == 4
            && !sorted
            && lhs_indices.is_none()
            && q4_down_metal_enabled()
            && q4_down_metal_eligible(self, x, ids)
        {
            return self.gather_q4_down_k768(x, ids);
        }
        if self.bits == 6
            && !sorted
            && lhs_indices.is_none()
            && q6_down_metal_enabled()
            && q6_down_metal_eligible(self, x, ids)
        {
            return self.gather_q6_down_k768(x, ids);
        }
        if self.bits != 8 {
            return self.gather_mlx(x, ids, lhs_indices, sorted);
        }
        if !sorted
            && lhs_indices.is_none()
            && q8_down_metal_enabled()
            && q8_down_metal_eligible(self, x, ids)
        {
            return self.gather_q8_down_k768(x, ids);
        }
        if sorted
            && tiled_q8_enabled()
            && large_tiled_eligible(ids.shape()[0], self.weight.shape()[0])
        {
            self.gather_tiled(x, ids, lhs_indices)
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

    fn gather_static_m1_down(
        &self,
        kernel: &MetalKernel,
        bits: u8,
        rps: i32,
        nsg: i32,
        x: &Array,
        ids: &Array,
    ) -> Result<Array> {
        assert_eq!(self.bits, bits);
        assert_eq!(x.shape(), [8, 1, 768]);
        assert_eq!(x.dtype(), Dtype::Bfloat16);
        assert_eq!(ids.shape(), [8]);
        assert_eq!(ids.dtype(), Dtype::Uint32);
        let experts = self.weight.shape()[0];
        assert_eq!(
            self.weight.shape(),
            [experts, 2560, 768 * i32::from(bits) / 32]
        );
        assert_eq!(self.weight.dtype(), Dtype::Uint32);
        assert_eq!(self.scales.shape(), [experts, 2560, 12]);
        assert_eq!(self.biases.shape(), [experts, 2560, 12]);
        assert_eq!(self.scales.dtype(), Dtype::Bfloat16);
        assert_eq!(self.biases.dtype(), Dtype::Bfloat16);
        let outputs = unsafe {
            // SAFETY: each threadgroup writes disjoint output rows of one selected
            // expert using the static lane mapping replicated from stock QMV.
            kernel.apply(
                &[x, &self.weight, &self.scales, &self.biases, ids],
                &[MetalKernelOutput {
                    shape: vec![8, 1, 2560],
                    dtype: Dtype::Bfloat16,
                }],
                ((2560 / (rps * nsg)) * 32 * nsg, 8, 1),
                (32 * nsg, 1, 1),
                fast::MetalKernelApplyOptions {
                    template_args: vec![
                        ("RPS".into(), TemplateArg::Int(rps)),
                        ("NSG".into(), TemplateArg::Int(nsg)),
                    ],
                    ..Default::default()
                },
            )?
        };
        Ok(outputs.into_iter().next().expect("static down output"))
    }

    fn gather_q4_down_k768(&self, x: &Array, ids: &Array) -> Result<Array> {
        thread_local! {
            static KERNEL: RefCell<Option<MetalKernel>> = const { RefCell::new(None) };
        }
        with_cached_metal_kernel(
            &KERNEL,
            || {
                MetalKernel::new(
                    "giga_moe_q4_down_k768",
                    &["x", "w", "scales", "biases", "ids"],
                    &["out"],
                    metal::Q4_DOWN_K768,
                    MetalKernelOptions {
                        ensure_row_contiguous: true,
                        ..Default::default()
                    },
                )
            },
            |kernel| self.gather_static_m1_down(kernel, 4, 4, 2, x, ids),
        )
    }

    fn gather_q6_down_k768(&self, x: &Array, ids: &Array) -> Result<Array> {
        thread_local! {
            static KERNEL: RefCell<Option<MetalKernel>> = const { RefCell::new(None) };
        }
        with_cached_metal_kernel(
            &KERNEL,
            || {
                MetalKernel::new(
                    "giga_moe_q6_down_k768",
                    &["x", "w", "scales", "biases", "ids"],
                    &["out"],
                    metal::Q6_DOWN_K768,
                    MetalKernelOptions {
                        ensure_row_contiguous: true,
                        ..Default::default()
                    },
                )
            },
            |kernel| self.gather_static_m1_down(kernel, 6, 2, 2, x, ids),
        )
    }

    fn gather_q8_down_k768(&self, x: &Array, ids: &Array) -> Result<Array> {
        thread_local! {
            static KERNEL: RefCell<Option<MetalKernel>> = const { RefCell::new(None) };
        }
        with_cached_metal_kernel(
            &KERNEL,
            || {
                MetalKernel::new(
                    "giga_moe_q8_down_k768",
                    &["x", "w", "scales", "biases", "ids"],
                    &["out"],
                    metal::Q8_DOWN_K768,
                    MetalKernelOptions {
                        ensure_row_contiguous: true,
                        ..Default::default()
                    },
                )
            },
            |kernel| self.gather_static_m1_down(kernel, 8, 2, 2, x, ids),
        )
    }

    fn m1_q4_down_shared_combine(
        &self,
        shared: &Linear,
        hidden: &Array,
        shared_hidden: &Array,
        ids: &Array,
        route_weights: &Array,
    ) -> Result<Array> {
        assert_eq!(self.bits, 4);
        let experts = self.weight.shape()[0];
        assert_eq!(self.weight.shape(), [experts, 2560, 96]);
        assert_eq!(self.scales.shape(), [experts, 2560, 12]);
        assert_eq!(self.biases.shape(), [experts, 2560, 12]);
        assert_eq!(self.weight.dtype(), Dtype::Uint32);
        assert_eq!(self.scales.dtype(), Dtype::Bfloat16);
        assert_eq!(self.biases.dtype(), Dtype::Bfloat16);
        let Linear::Affine {
            weight: shared_w,
            scales: shared_s,
            biases: shared_b,
            bits: 4,
        } = shared
        else {
            return Err(Exception::custom(
                "shared down fusion requires affine Q4 shared weights",
            ));
        };
        assert_eq!(shared_w.shape(), [2560, 96]);
        assert_eq!(shared_s.shape(), [2560, 12]);
        assert_eq!(shared_b.shape(), [2560, 12]);
        assert_eq!(shared_w.dtype(), Dtype::Uint32);
        assert_eq!(shared_s.dtype(), Dtype::Bfloat16);
        assert_eq!(shared_b.dtype(), Dtype::Bfloat16);
        assert_eq!(hidden.shape(), [8, 768]);
        assert_eq!(hidden.dtype(), Dtype::Bfloat16);
        assert_eq!(shared_hidden.shape(), [768]);
        assert_eq!(shared_hidden.dtype(), Dtype::Bfloat16);
        assert_eq!(ids.shape(), [8]);
        assert_eq!(ids.dtype(), Dtype::Uint32);
        assert_eq!(route_weights.shape(), [8]);
        assert_eq!(route_weights.dtype(), Dtype::Float32);
        const RPS: i32 = 4;
        thread_local! {
            static KERNEL: RefCell<Option<MetalKernel>> = const { RefCell::new(None) };
        }
        with_cached_metal_kernel(
            &KERNEL,
            || {
                MetalKernel::new(
                    "giga_moe_m1_q4_down_shared_combine",
                    &[
                        "hidden",
                        "shared_hidden",
                        "w",
                        "scales",
                        "biases",
                        "shared_w",
                        "shared_scales",
                        "shared_biases",
                        "ids",
                        "route_weights",
                    ],
                    &["out"],
                    metal::M1_Q4_DOWN_SHARED_COMBINE,
                    MetalKernelOptions {
                        ensure_row_contiguous: true,
                        ..Default::default()
                    },
                )
            },
            |kernel| {
                let mut outputs = unsafe {
                    // SAFETY: each of the nine simdgroups computes one routed slot or the
                    // shared slot for RPS output rows; threadgroup results are published
                    // before lane 0 of simdgroup 0 performs the exact sequential combine.
                    kernel.apply(
                        &[
                            hidden,
                            shared_hidden,
                            &self.weight,
                            &self.scales,
                            &self.biases,
                            shared_w,
                            shared_s,
                            shared_b,
                            ids,
                            route_weights,
                        ],
                        &[MetalKernelOutput {
                            shape: vec![2560],
                            dtype: Dtype::Bfloat16,
                        }],
                        ((2560 / RPS) * 288, 1, 1),
                        (288, 1, 1),
                        fast::MetalKernelApplyOptions {
                            template_args: vec![("RPS".into(), TemplateArg::Int(RPS))],
                            ..Default::default()
                        },
                    )?
                };
                Ok(outputs.remove(0))
            },
        )
    }

    fn m1_q8_down_shared_combine(
        &self,
        shared: &Linear,
        hidden: &Array,
        shared_hidden: &Array,
        ids: &Array,
        route_weights: &Array,
    ) -> Result<Array> {
        assert!(matches!(self.bits, 6 | 8));
        let experts = self.weight.shape()[0];
        let packed = 768 * i32::from(self.bits) / 32;
        assert_eq!(self.weight.shape(), [experts, 2560, packed]);
        assert_eq!(self.scales.shape(), [experts, 2560, 12]);
        assert_eq!(self.biases.shape(), [experts, 2560, 12]);
        assert_eq!(self.weight.dtype(), Dtype::Uint32);
        assert_eq!(self.scales.dtype(), Dtype::Bfloat16);
        assert_eq!(self.biases.dtype(), Dtype::Bfloat16);
        let Linear::Affine {
            weight: shared_w,
            scales: shared_s,
            biases: shared_b,
            bits: shared_bits,
        } = shared
        else {
            return Err(Exception::custom(
                "shared down fusion requires affine shared weights",
            ));
        };
        assert_eq!(*shared_bits, self.bits);
        assert_eq!(shared_w.shape(), [2560, packed]);
        assert_eq!(shared_s.shape(), [2560, 12]);
        assert_eq!(shared_b.shape(), [2560, 12]);
        assert_eq!(shared_w.dtype(), Dtype::Uint32);
        assert_eq!(shared_s.dtype(), Dtype::Bfloat16);
        assert_eq!(shared_b.dtype(), Dtype::Bfloat16);
        assert_eq!(hidden.shape(), [8, 768]);
        assert_eq!(hidden.dtype(), Dtype::Bfloat16);
        assert_eq!(shared_hidden.shape(), [768]);
        assert_eq!(shared_hidden.dtype(), Dtype::Bfloat16);
        assert_eq!(ids.shape(), [8]);
        assert_eq!(ids.dtype(), Dtype::Uint32);
        assert_eq!(route_weights.shape(), [8]);
        assert_eq!(route_weights.dtype(), Dtype::Float32);
        const RPS: i32 = 2;
        thread_local! {
            static KERNEL: RefCell<Option<MetalKernel>> = const { RefCell::new(None) };
        }
        with_cached_metal_kernel(
            &KERNEL,
            || {
                MetalKernel::new(
                    "giga_moe_m1_q8_down_shared_combine",
                    &[
                        "hidden",
                        "shared_hidden",
                        "w",
                        "scales",
                        "biases",
                        "shared_w",
                        "shared_scales",
                        "shared_biases",
                        "ids",
                        "route_weights",
                    ],
                    &["out"],
                    metal::M1_Q8_DOWN_SHARED_COMBINE,
                    MetalKernelOptions {
                        ensure_row_contiguous: true,
                        ..Default::default()
                    },
                )
            },
            |kernel| {
                let mut outputs = unsafe {
                    // SAFETY: each of the nine simdgroups computes one routed slot or the
                    // shared slot for RPS output rows; threadgroup results are published
                    // before lane 0 of simdgroup 0 performs the exact sequential combine.
                    kernel.apply(
                        &[
                            hidden,
                            shared_hidden,
                            &self.weight,
                            &self.scales,
                            &self.biases,
                            shared_w,
                            shared_s,
                            shared_b,
                            ids,
                            route_weights,
                        ],
                        &[MetalKernelOutput {
                            shape: vec![2560],
                            dtype: Dtype::Bfloat16,
                        }],
                        ((2560 / RPS) * 288, 1, 1),
                        (288, 1, 1),
                        fast::MetalKernelApplyOptions {
                            template_args: vec![
                                ("BITS".into(), TemplateArg::Int(i32::from(self.bits))),
                                ("RPS".into(), TemplateArg::Int(RPS)),
                            ],
                            ..Default::default()
                        },
                    )?
                };
                Ok(outputs.remove(0))
            },
        )
    }

    fn gather_offset_down(&self, x: &Array, ids: &Array) -> Result<Array> {
        self.gather_offset_down_with_tile_rows(x, ids, offset_down_tile_rows(), None)
    }

    fn gather_offset_down_with_tile_rows(
        &self,
        x: &Array,
        ids: &Array,
        tile_rows: i32,
        shared_offsets: Option<&Array>,
    ) -> Result<Array> {
        assert!(matches!(tile_rows, 8 | 16 | 24 | 32));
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
            || self.weight.shape() != [experts, outputs, inputs * i32::from(self.bits) / 32]
            || self.scales.shape() != [experts, outputs, inputs / 64]
            || self.biases.shape() != self.scales.shape()
            || self.scales.dtype() != Dtype::Bfloat16
            || self.biases.dtype() != Dtype::Bfloat16
            || rows == 0
            || inputs % 32 != 0
            || outputs % 32 != 0
        {
            return Err(Exception::custom(
                "expert-offset down requires sorted BF16 rows and aligned affine shapes",
            ));
        }
        let offsets = match shared_offsets {
            Some(offsets) => offsets.clone(),
            None => expert_offsets(ids, experts)?,
        };
        let kernel = MetalKernel::new(
            match tile_rows {
                8 => "giga_moe_offset_down_bm8",
                16 => "giga_moe_offset_down_bm16",
                24 => "giga_moe_offset_down_bm24",
                _ => "giga_moe_offset_down_bm32",
            },
            &["x", "w", "scales", "biases", "offsets"],
            &["out"],
            metal::OFFSET_DOWN_BM16,
            MetalKernelOptions {
                ensure_row_contiguous: true,
                ..Default::default()
            },
        )?;
        let tiles = std::cmp::min(rows, (rows + tile_rows - 1) / tile_rows + experts - 1);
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
                        ("BM".into(), TemplateArg::Int(tile_rows)),
                        ("BITS".into(), TemplateArg::Int(i32::from(self.bits))),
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

    fn gather_mpp_offset_with_tile_rows(
        &self,
        x: &Array,
        ids: &Array,
        tile_rows: i32,
        shared_offsets: Option<&Array>,
        warm_prefill: bool,
    ) -> Result<Array> {
        let tokens = ids.shape()[0] / EXPERTS_PER_TOKEN as i32;
        let coalesced = mpp_coalesced_loader(self.bits, tokens, warm_prefill);
        let sgs = mpp_sgs(tokens);
        if mpp_shared_stage_enabled()
            && mpp_shared_stage_eligible(self.bits, tokens, tile_rows, sgs)
        {
            return self.gather_mpp_offset_shared(
                x,
                ids,
                tile_rows,
                sgs,
                shared_offsets,
                coalesced,
            );
        }
        self.gather_mpp_offset(x, ids, tile_rows, sgs, shared_offsets, coalesced)
    }

    fn gather_mpp_offset_with_tile_rows_swiglu(
        &self,
        x: &Array,
        ids: &Array,
        gate: &Array,
        tile_rows: i32,
        shared_offsets: Option<&Array>,
        warm_prefill: bool,
    ) -> Result<Array> {
        let tokens = ids.shape()[0] / EXPERTS_PER_TOKEN as i32;
        let coalesced = mpp_coalesced_loader(self.bits, tokens, warm_prefill);
        let sgs = mpp_sgs(tokens);
        if mpp_shared_stage_enabled()
            && mpp_shared_stage_eligible(self.bits, tokens, tile_rows, sgs)
        {
            return self.gather_mpp_offset_shared_swiglu(
                x,
                ids,
                gate,
                tile_rows,
                sgs,
                shared_offsets,
                coalesced,
            );
        }
        Err(Exception::custom(
            "fused MPP SwiGLU requires shared-stage MPP eligibility",
        ))
    }

    fn gather_mpp_offset(
        &self,
        x: &Array,
        ids: &Array,
        tile_rows: i32,
        sgs: i32,
        shared_offsets: Option<&Array>,
        coalesced: bool,
    ) -> Result<Array> {
        assert!(matches!(tile_rows, 8 | 16 | 24 | 32));
        assert!(matches!(sgs, 1 | 2 | 4));
        let rows = ids.shape()[0];
        let experts = self.weight.shape()[0];
        let outputs = self.weight.shape()[1];
        let inputs = x.shape().last().copied().unwrap_or(0);
        if !matches!(self.bits, 4 | 6 | 8)
            || x.ndim() != 3
            || x.shape()[0] != rows
            || x.shape()[1] != 1
            || x.dtype() != Dtype::Bfloat16
            || ids.ndim() != 1
            || ids.dtype() != Dtype::Uint32
            || self.weight.shape() != [experts, outputs, inputs * i32::from(self.bits) / 32]
            || self.scales.shape() != [experts, outputs, inputs / 64]
            || self.biases.shape() != self.scales.shape()
            || self.scales.dtype() != Dtype::Bfloat16
            || self.biases.dtype() != Dtype::Bfloat16
            || rows < tile_rows
            || inputs % 64 != 0
            || outputs % 32 != 0
        {
            return Err(Exception::custom(
                "expert-offset MPP down requires sorted BF16 rows and aligned affine Q4/Q6/Q8 shapes",
            ));
        }
        let offsets = match shared_offsets {
            Some(offsets) => offsets.clone(),
            None => expert_offsets(ids, experts)?,
        };
        thread_local! {
            static KERNEL: RefCell<Option<(u8, bool, MetalKernel)>> = const { RefCell::new(None) };
        }
        KERNEL.with(|cached| {
            let mut cached = cached.borrow_mut();
            if cached.as_ref().map(|(bits, variant, _)| (*bits, *variant))
                != Some((self.bits, coalesced))
            {
                *cached = Some((
                    self.bits,
                    coalesced,
                    adaptive_mpp_kernel(self.bits, coalesced)?,
                ));
            }
            let tiles = std::cmp::min(rows, (rows + tile_rows - 1) / tile_rows + experts - 1);
            let column_groups = ((outputs / 32) + sgs - 1) / sgs;
            let mut outputs = unsafe {
                // SAFETY: scheduled tiles cover every sorted row exactly once; each simdgroup
                // stages weights for its own 32-column tile and clamps its input window inside
                // the gathered activation rows, discarding partial-tile rows past the expert.
                cached.as_ref().unwrap().2.apply(
                    &[x, &self.weight, &self.scales, &self.biases, &offsets],
                    &[MetalKernelOutput {
                        shape: vec![rows, 1, outputs],
                        dtype: Dtype::Bfloat16,
                    }],
                    (column_groups * 32 * sgs, tiles, 1),
                    (32 * sgs, 1, 1),
                    fast::MetalKernelApplyOptions {
                        template_args: vec![
                            ("ROWS".into(), TemplateArg::Int(tile_rows)),
                            ("SGS".into(), TemplateArg::Int(sgs)),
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
        })
    }

    fn gather_mpp_offset_shared(
        &self,
        x: &Array,
        ids: &Array,
        tile_rows: i32,
        sgs: i32,
        shared_offsets: Option<&Array>,
        coalesced: bool,
    ) -> Result<Array> {
        self.gather_mpp_offset_shared_impl(x, ids, tile_rows, sgs, shared_offsets, coalesced, None)
    }

    #[allow(clippy::too_many_arguments)]
    fn gather_mpp_offset_shared_swiglu(
        &self,
        x: &Array,
        ids: &Array,
        gate: &Array,
        tile_rows: i32,
        sgs: i32,
        shared_offsets: Option<&Array>,
        coalesced: bool,
    ) -> Result<Array> {
        self.gather_mpp_offset_shared_impl(
            x,
            ids,
            tile_rows,
            sgs,
            shared_offsets,
            coalesced,
            Some(gate),
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn gather_mpp_offset_shared_impl(
        &self,
        x: &Array,
        ids: &Array,
        tile_rows: i32,
        sgs: i32,
        shared_offsets: Option<&Array>,
        coalesced: bool,
        gate: Option<&Array>,
    ) -> Result<Array> {
        let rows = ids.shape()[0];
        let experts = self.weight.shape()[0];
        let outputs = self.weight.shape()[1];
        let inputs = x.shape().last().copied().unwrap_or(0);
        if !matches!(self.bits, 4 | 6 | 8)
            || !matches!(tile_rows, 8 | 16 | 24 | 32)
            || !matches!(sgs, 2 | 4)
            || x.ndim() != 3
            || x.shape() != [rows, 1, inputs]
            || x.dtype() != Dtype::Bfloat16
            || ids.ndim() != 1
            || ids.dtype() != Dtype::Uint32
            || self.weight.shape() != [experts, outputs, inputs * i32::from(self.bits) / 32]
            || self.scales.shape() != [experts, outputs, inputs / 64]
            || self.biases.shape() != self.scales.shape()
            || self.scales.dtype() != Dtype::Bfloat16
            || self.biases.dtype() != Dtype::Bfloat16
            || rows < tile_rows
            || inputs % 64 != 0
            || outputs % 32 != 0
        {
            return Err(Exception::custom(
                "expert-offset shared MPP requires aligned shapes",
            ));
        }
        if let Some(gate) = gate
            && (gate.ndim() != 3
                || gate.shape() != [rows, 1, outputs]
                || gate.dtype() != Dtype::Bfloat16)
        {
            return Err(Exception::custom(
                "fused MPP SwiGLU gate must be BF16 [rows, 1, outputs]",
            ));
        }
        let swiglu = gate.is_some();
        let offsets = match shared_offsets {
            Some(offsets) => offsets.clone(),
            None => expert_offsets(ids, experts)?,
        };
        thread_local! {
            static KERNELS: RefCell<Vec<(u8, bool, bool, MetalKernel)>> =
                const { RefCell::new(Vec::new()) };
        }
        KERNELS.with(|cached| {
            let mut cached = cached.borrow_mut();
            if !cached.iter().any(|(bits, loader, fused, _)| {
                *bits == self.bits && *loader == coalesced && *fused == swiglu
            }) {
                cached.push((
                    self.bits,
                    coalesced,
                    swiglu,
                    shared_mpp_kernel(self.bits, coalesced, swiglu)?,
                ));
            }
            let kernel = &cached
                .iter()
                .find(|(bits, loader, fused, _)| {
                    *bits == self.bits && *loader == coalesced && *fused == swiglu
                })
                .ok_or_else(|| Exception::custom("missing shared MPP kernel"))?
                .3;
            let tiles = std::cmp::min(rows, (rows + tile_rows - 1) / tile_rows + experts - 1);
            let column_groups = ((outputs / 32) + sgs - 1) / sgs;
            let tasks = tiles * column_groups;
            let gate_input = gate.unwrap_or(x);
            let mut outputs_array = unsafe {
                kernel.apply(
                    &[
                        x,
                        gate_input,
                        &self.weight,
                        &self.scales,
                        &self.biases,
                        &offsets,
                    ],
                    &[MetalKernelOutput {
                        shape: vec![rows, 1, outputs],
                        dtype: Dtype::Bfloat16,
                    }],
                    (tasks * 32 * sgs, 1, 1),
                    (32 * sgs, 1, 1),
                    fast::MetalKernelApplyOptions {
                        template_args: vec![
                            ("ROWS".into(), TemplateArg::Int(tile_rows)),
                            ("SGS".into(), TemplateArg::Int(sgs)),
                            ("K".into(), TemplateArg::Int(inputs)),
                            ("N".into(), TemplateArg::Int(outputs)),
                            ("M".into(), TemplateArg::Int(rows)),
                            ("E".into(), TemplateArg::Int(experts)),
                            ("SWIGLU".into(), TemplateArg::Bool(swiglu)),
                        ],
                        ..Default::default()
                    },
                )?
            };
            Ok(outputs_array.remove(0))
        })
    }

    fn gather_offset_pair_q6(
        &self,
        other: &Self,
        x: &Array,
        ids: &Array,
        tile_rows: i32,
        shared_offsets: Option<&Array>,
    ) -> Result<(Array, Array)> {
        let rows = ids.shape()[0];
        let experts = self.weight.shape()[0];
        let outputs = self.weight.shape()[1];
        let inputs = x.shape().last().copied().unwrap_or(0);
        if !matches!(tile_rows, 8 | 16 | 24 | 32)
            || self.bits != 6
            || other.bits != 6
            || other.weight.shape() != self.weight.shape()
            || x.ndim() != 3
            || x.shape() != [rows, 1, inputs]
            || x.dtype() != Dtype::Bfloat16
            || ids.ndim() != 1
            || ids.dtype() != Dtype::Uint32
            || self.weight.shape() != [experts, outputs, inputs * 6 / 32]
            || self.scales.shape() != [experts, outputs, inputs / 64]
            || self.biases.shape() != self.scales.shape()
            || other.scales.shape() != self.scales.shape()
            || other.biases.shape() != self.biases.shape()
            || inputs % 32 != 0
            || outputs % 32 != 0
        {
            return Err(Exception::custom(
                "paired Q6 offset tiles require matching aligned sorted projections",
            ));
        }
        let offsets = match shared_offsets {
            Some(offsets) => offsets.clone(),
            None => expert_offsets(ids, experts)?,
        };
        let kernel = MetalKernel::new(
            "giga_moe_offset_pair_q6",
            &[
                "x", "w0", "scales0", "biases0", "w1", "scales1", "biases1", "offsets",
            ],
            &["out0", "out1"],
            metal::OFFSET_PAIR_Q6,
            MetalKernelOptions {
                ensure_row_contiguous: true,
                ..Default::default()
            },
        )?;
        let tiles = std::cmp::min(rows, (rows + tile_rows - 1) / tile_rows + experts - 1);
        let outputs_array = unsafe {
            // SAFETY: both projections use identical sorted offsets and bounded affine shapes;
            // shared activation loads and disjoint output tiles preserve the independent kernels.
            kernel.apply(
                &[
                    x,
                    &self.weight,
                    &self.scales,
                    &self.biases,
                    &other.weight,
                    &other.scales,
                    &other.biases,
                    &offsets,
                ],
                &[
                    MetalKernelOutput {
                        shape: vec![rows, 1, outputs],
                        dtype: Dtype::Bfloat16,
                    },
                    MetalKernelOutput {
                        shape: vec![rows, 1, outputs],
                        dtype: Dtype::Bfloat16,
                    },
                ],
                ((outputs / 32) * 64, tiles, 1),
                (64, 1, 1),
                fast::MetalKernelApplyOptions {
                    template_args: vec![
                        ("BM".into(), TemplateArg::Int(tile_rows)),
                        ("K".into(), TemplateArg::Int(inputs)),
                        ("N".into(), TemplateArg::Int(outputs)),
                        ("M".into(), TemplateArg::Int(rows)),
                        ("E".into(), TemplateArg::Int(experts)),
                    ],
                    ..Default::default()
                },
            )?
        };
        let mut outputs_array = outputs_array.into_iter();
        Ok((
            outputs_array.next().expect("paired gate output"),
            outputs_array.next().expect("paired up output"),
        ))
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
                bits: Some(i32::from(self.bits)),
                transpose: true,
                lhs_indices,
                rhs_indices: Some(ids),
                sorted_indices: sorted,
            },
        )?)
    }

    fn m1_fused_gate_up(gate: &Self, up: &Self, x: &Array, ids: &Array) -> Result<Array> {
        Self::m1_fused_gate_up_with_rps(gate, up, x, ids, m1_gate_up_rps(gate.bits))
    }

    fn apply_m1_gate_up_cached(
        kernel: &MetalKernel,
        gate: &Self,
        up: &Self,
        x: &Array,
        ids: &Array,
        rps: i32,
        template_args: Vec<(String, TemplateArg)>,
    ) -> Result<Array> {
        let mut outputs = unsafe {
            // SAFETY: every block covers gate/up rows for one slot and writes only its selected
            // expert rows.
            kernel.apply(
                &[
                    x,
                    &gate.weight,
                    &gate.scales,
                    &gate.biases,
                    &up.weight,
                    &up.scales,
                    &up.biases,
                    ids,
                ],
                &[MetalKernelOutput {
                    shape: vec![8, 768],
                    dtype: Dtype::Bfloat16,
                }],
                (32, 8 * 768 / rps, 1),
                (32, 2, 1),
                fast::MetalKernelApplyOptions {
                    template_args,
                    ..Default::default()
                },
            )?
        };
        Ok(outputs.remove(0))
    }

    fn m1_fused_gate_up_with_rps(
        gate: &Self,
        up: &Self,
        x: &Array,
        ids: &Array,
        rps: i32,
    ) -> Result<Array> {
        assert!(matches!(rps, 1 | 2 | 4));
        let bits = gate.bits;
        assert_eq!(up.bits, bits);
        let packed_inputs = 2560 * i32::from(bits) / 32;
        for projection in [gate, up] {
            assert_eq!(
                projection.weight.shape(),
                [projection.weight.shape()[0], 768, packed_inputs]
            );
            assert_eq!(
                projection.scales.shape(),
                [projection.weight.shape()[0], 768, 40]
            );
            assert_eq!(projection.biases.shape(), projection.scales.shape());
            assert_eq!(projection.weight.dtype(), Dtype::Uint32);
            assert_eq!(projection.scales.dtype(), Dtype::Bfloat16);
            assert_eq!(projection.biases.dtype(), Dtype::Bfloat16);
        }
        assert_eq!(x.shape(), [2560]);
        assert_eq!(x.dtype(), Dtype::Bfloat16);
        assert_eq!(ids.shape(), [8]);
        assert_eq!(ids.dtype(), Dtype::Uint32);
        let template_args = vec![
            ("BITS".into(), TemplateArg::Int(i32::from(bits))),
            ("RPS".into(), TemplateArg::Int(rps)),
        ];
        thread_local! {
            static KERNEL: RefCell<Option<MetalKernel>> = const { RefCell::new(None) };
        }
        with_cached_metal_kernel(
            &KERNEL,
            || {
                MetalKernel::new(
                    "giga_moe_m1_gate_up_affine",
                    &[
                        "x", "w_gate", "s_gate", "b_gate", "w_up", "s_up", "b_up", "ids",
                    ],
                    &["hidden"],
                    metal::M1_GATE_UP_AFFINE,
                    MetalKernelOptions {
                        ensure_row_contiguous: true,
                        ..Default::default()
                    },
                )
            },
            |kernel| Self::apply_m1_gate_up_cached(kernel, gate, up, x, ids, rps, template_args),
        )
    }

    fn m1_fused_gate_up_q4_fast(gate: &Self, up: &Self, x: &Array, ids: &Array) -> Result<Array> {
        assert_eq!(gate.bits, 4);
        assert_eq!(up.bits, 4);
        let experts = gate.weight.shape()[0];
        for projection in [gate, up] {
            assert_eq!(projection.weight.shape(), [experts, 768, 320]);
            assert_eq!(projection.scales.shape(), [experts, 768, 40]);
            assert_eq!(projection.biases.shape(), projection.scales.shape());
            assert_eq!(projection.weight.dtype(), Dtype::Uint32);
            assert_eq!(projection.scales.dtype(), Dtype::Bfloat16);
            assert_eq!(projection.biases.dtype(), Dtype::Bfloat16);
        }
        assert_eq!(x.shape(), [2560]);
        assert_eq!(x.dtype(), Dtype::Bfloat16);
        assert_eq!(ids.shape(), [8]);
        assert_eq!(ids.dtype(), Dtype::Uint32);
        const RPS: i32 = 1;
        let template_args = vec![("RPS".into(), TemplateArg::Int(RPS))];
        thread_local! {
            static KERNEL: RefCell<Option<MetalKernel>> = const { RefCell::new(None) };
        }
        with_cached_metal_kernel(
            &KERNEL,
            || {
                MetalKernel::new(
                    "giga_moe_m1_gate_up_q4_fast",
                    &[
                        "x", "w_gate", "s_gate", "b_gate", "w_up", "s_up", "b_up", "ids",
                    ],
                    &["hidden"],
                    metal::M1_GATE_UP_Q4_FAST,
                    MetalKernelOptions {
                        ensure_row_contiguous: true,
                        ..Default::default()
                    },
                )
            },
            |kernel| Self::apply_m1_gate_up_cached(kernel, gate, up, x, ids, RPS, template_args),
        )
    }

    fn m2_fused_gate_up_q8(gate: &Self, up: &Self, x: &Array, ids: &Array) -> Result<Array> {
        assert_eq!(gate.bits, 8);
        assert_eq!(up.bits, 8);
        assert_eq!(x.shape(), [2, 2560]);
        assert_eq!(x.dtype(), Dtype::Bfloat16);
        assert_eq!(ids.shape(), [2, 8]);
        assert_eq!(ids.dtype(), Dtype::Uint32);
        let rps = m1_gate_up_rps(8);
        thread_local! {
            static KERNEL: RefCell<Option<MetalKernel>> = const { RefCell::new(None) };
        }
        with_cached_metal_kernel(
            &KERNEL,
            || {
                MetalKernel::new(
                    "giga_moe_m2_gate_up_q8",
                    &[
                        "x", "w_gate", "s_gate", "b_gate", "w_up", "s_up", "b_up", "ids",
                    ],
                    &["hidden"],
                    metal::M2_GATE_UP_Q8,
                    MetalKernelOptions {
                        ensure_row_contiguous: true,
                        ..Default::default()
                    },
                )
            },
            |kernel| {
                let mut outputs = unsafe {
                    // SAFETY: every active slot is written exactly once by its expert block.
                    kernel.apply(
                        &[
                            x,
                            &gate.weight,
                            &gate.scales,
                            &gate.biases,
                            &up.weight,
                            &up.scales,
                            &up.biases,
                            ids,
                        ],
                        &[MetalKernelOutput {
                            shape: vec![2, 8, 768],
                            dtype: Dtype::Bfloat16,
                        }],
                        (32, 16 * 768 / rps, 1),
                        (32, 2, 1),
                        fast::MetalKernelApplyOptions {
                            template_args: vec![("RPS".into(), TemplateArg::Int(rps))],
                            ..Default::default()
                        },
                    )?
                };
                Ok(outputs.remove(0))
            },
        )
    }

    fn m2_down_q8(&self, x: &Array, ids: &Array) -> Result<Array> {
        assert_eq!(self.bits, 8);
        assert_eq!(x.shape(), [2, 8, 768]);
        assert_eq!(x.dtype(), Dtype::Bfloat16);
        assert_eq!(ids.shape(), [2, 8]);
        assert_eq!(ids.dtype(), Dtype::Uint32);
        let rps = m1_gate_up_rps(8);
        thread_local! {
            static KERNEL: RefCell<Option<MetalKernel>> = const { RefCell::new(None) };
        }
        with_cached_metal_kernel(
            &KERNEL,
            || {
                MetalKernel::new(
                    "giga_moe_m2_down_q8",
                    &["x", "w", "scales", "biases", "ids"],
                    &["out"],
                    metal::M2_DOWN_Q8,
                    MetalKernelOptions {
                        ensure_row_contiguous: true,
                        ..Default::default()
                    },
                )
            },
            |kernel| {
                let mut outputs = unsafe {
                    // SAFETY: duplicate experts share one block and every active output row is written once.
                    kernel.apply(
                        &[x, &self.weight, &self.scales, &self.biases, ids],
                        &[MetalKernelOutput {
                            shape: vec![2, 8, 2560],
                            dtype: Dtype::Bfloat16,
                        }],
                        (32, 16 * 2560 / rps, 1),
                        (32, 2, 1),
                        fast::MetalKernelApplyOptions {
                            template_args: vec![("RPS".into(), TemplateArg::Int(rps))],
                            ..Default::default()
                        },
                    )?
                };
                Ok(outputs.remove(0))
            },
        )
    }

    fn m1_fused_gate_up_with_shared(
        gate: &Self,
        up: &Self,
        x: &Array,
        ids: &Array,
        shared_gate: &Linear,
        shared_up: &Linear,
    ) -> Result<(Array, Array)> {
        assert!(matches!(gate.bits, 6 | 8));
        assert_eq!(up.bits, gate.bits);
        assert_eq!(x.shape(), [2560]);
        assert_eq!(ids.shape(), [8]);
        let (
            Linear::Affine {
                weight: shared_w_gate,
                scales: shared_s_gate,
                biases: shared_b_gate,
                ..
            },
            Linear::Affine {
                weight: shared_w_up,
                scales: shared_s_up,
                biases: shared_b_up,
                ..
            },
        ) = (shared_gate, shared_up)
        else {
            return Err(Exception::custom(
                "shared-slot dispatch requires affine Q8 weights",
            ));
        };
        for projection in [shared_gate, shared_up] {
            assert_eq!(projection.bits(), gate.bits);
        }
        let packed = 2560 * i32::from(gate.bits) / 32;
        assert_eq!(shared_w_gate.shape(), [768, packed]);
        assert_eq!(shared_w_up.shape(), [768, packed]);
        assert_eq!(shared_s_gate.shape(), [768, 40]);
        assert_eq!(shared_s_up.shape(), [768, 40]);
        let rps = m1_gate_up_rps(gate.bits);
        thread_local! {
            static KERNEL: RefCell<Option<MetalKernel>> = const { RefCell::new(None) };
        }
        with_cached_metal_kernel(
            &KERNEL,
            || {
                MetalKernel::new(
                    "giga_moe_m1_gate_up_with_shared_q8",
                    &[
                        "x",
                        "w_gate",
                        "s_gate",
                        "b_gate",
                        "w_up",
                        "s_up",
                        "b_up",
                        "ids",
                        "shared_w_gate",
                        "shared_s_gate",
                        "shared_b_gate",
                        "shared_w_up",
                        "shared_s_up",
                        "shared_b_up",
                    ],
                    &["hidden", "shared_hidden"],
                    metal::M1_GATE_UP_WITH_SHARED_AFFINE,
                    MetalKernelOptions {
                        ensure_row_contiguous: true,
                        ..Default::default()
                    },
                )
            },
            |kernel| {
                let mut outputs = unsafe {
                    // SAFETY: routed slots and the separate shared output have disjoint write ranges.
                    kernel.apply(
                        &[
                            x,
                            &gate.weight,
                            &gate.scales,
                            &gate.biases,
                            &up.weight,
                            &up.scales,
                            &up.biases,
                            ids,
                            shared_w_gate,
                            shared_s_gate,
                            shared_b_gate,
                            shared_w_up,
                            shared_s_up,
                            shared_b_up,
                        ],
                        &[
                            MetalKernelOutput {
                                shape: vec![8, 768],
                                dtype: Dtype::Bfloat16,
                            },
                            MetalKernelOutput {
                                shape: vec![768],
                                dtype: Dtype::Bfloat16,
                            },
                        ],
                        (32, 9 * 768 / rps, 1),
                        (32, 2, 1),
                        fast::MetalKernelApplyOptions {
                            template_args: vec![
                                ("BITS".into(), TemplateArg::Int(i32::from(gate.bits))),
                                ("RPS".into(), TemplateArg::Int(rps)),
                            ],
                            ..Default::default()
                        },
                    )?
                };
                let shared = outputs.remove(1);
                let routed = outputs.remove(0);
                Ok((routed, shared))
            },
        )
    }

    fn m1_fused_gate_up_with_shared_q4(
        gate: &Self,
        up: &Self,
        x: &Array,
        ids: &Array,
        shared_gate: &Linear,
        shared_up: &Linear,
    ) -> Result<(Array, Array)> {
        assert_eq!(gate.bits, 4);
        assert_eq!(up.bits, 4);
        let experts = gate.weight.shape()[0];
        for projection in [gate, up] {
            assert_eq!(projection.weight.shape(), [experts, 768, 320]);
            assert_eq!(projection.scales.shape(), [experts, 768, 40]);
            assert_eq!(projection.biases.shape(), projection.scales.shape());
            assert_eq!(projection.weight.dtype(), Dtype::Uint32);
            assert_eq!(projection.scales.dtype(), Dtype::Bfloat16);
            assert_eq!(projection.biases.dtype(), Dtype::Bfloat16);
        }
        assert_eq!(x.shape(), [2560]);
        assert_eq!(x.dtype(), Dtype::Bfloat16);
        assert_eq!(ids.shape(), [8]);
        assert_eq!(ids.dtype(), Dtype::Uint32);
        let (
            Linear::Affine {
                weight: shared_w_gate,
                scales: shared_s_gate,
                biases: shared_b_gate,
                bits: 4,
            },
            Linear::Affine {
                weight: shared_w_up,
                scales: shared_s_up,
                biases: shared_b_up,
                bits: 4,
            },
        ) = (shared_gate, shared_up)
        else {
            return Err(Exception::custom(
                "shared-slot dispatch requires affine Q4 weights",
            ));
        };
        assert_eq!(shared_w_gate.shape(), [768, 320]);
        assert_eq!(shared_w_up.shape(), [768, 320]);
        assert_eq!(shared_s_gate.shape(), [768, 40]);
        assert_eq!(shared_s_up.shape(), [768, 40]);
        assert_eq!(shared_b_gate.shape(), [768, 40]);
        assert_eq!(shared_b_up.shape(), [768, 40]);
        assert_eq!(shared_w_gate.dtype(), Dtype::Uint32);
        assert_eq!(shared_w_up.dtype(), Dtype::Uint32);
        assert_eq!(shared_s_gate.dtype(), Dtype::Bfloat16);
        assert_eq!(shared_s_up.dtype(), Dtype::Bfloat16);
        assert_eq!(shared_b_gate.dtype(), Dtype::Bfloat16);
        assert_eq!(shared_b_up.dtype(), Dtype::Bfloat16);
        const RPS: i32 = 1;
        thread_local! {
            static KERNEL: RefCell<Option<MetalKernel>> = const { RefCell::new(None) };
        }
        with_cached_metal_kernel(
            &KERNEL,
            || {
                MetalKernel::new(
                    "giga_moe_m1_gate_up_q4_with_shared",
                    &[
                        "x",
                        "w_gate",
                        "s_gate",
                        "b_gate",
                        "w_up",
                        "s_up",
                        "b_up",
                        "ids",
                        "shared_w_gate",
                        "shared_s_gate",
                        "shared_b_gate",
                        "shared_w_up",
                        "shared_s_up",
                        "shared_b_up",
                    ],
                    &["hidden", "shared_hidden"],
                    metal::M1_GATE_UP_Q4_FAST_WITH_SHARED,
                    MetalKernelOptions {
                        ensure_row_contiguous: true,
                        ..Default::default()
                    },
                )
            },
            |kernel| {
                let mut outputs = unsafe {
                    // SAFETY: routed slots and the separate shared output have disjoint write ranges.
                    kernel.apply(
                        &[
                            x,
                            &gate.weight,
                            &gate.scales,
                            &gate.biases,
                            &up.weight,
                            &up.scales,
                            &up.biases,
                            ids,
                            shared_w_gate,
                            shared_s_gate,
                            shared_b_gate,
                            shared_w_up,
                            shared_s_up,
                            shared_b_up,
                        ],
                        &[
                            MetalKernelOutput {
                                shape: vec![8, 768],
                                dtype: Dtype::Bfloat16,
                            },
                            MetalKernelOutput {
                                shape: vec![768],
                                dtype: Dtype::Bfloat16,
                            },
                        ],
                        (32, 9 * 768 / RPS, 1),
                        (32, 2, 1),
                        fast::MetalKernelApplyOptions {
                            template_args: vec![("RPS".into(), TemplateArg::Int(RPS))],
                            ..Default::default()
                        },
                    )?
                };
                let shared = outputs.remove(1);
                let routed = outputs.remove(0);
                Ok((routed, shared))
            },
        )
    }

    fn gather_tiled(&self, x: &Array, ids: &Array, lhs_indices: Option<&Array>) -> Result<Array> {
        let tile_rows = tiled_tile_rows(ids.shape()[0], self.weight.shape()[0]);
        self.gather_tiled_with_rows(x, ids, lhs_indices, tile_rows)
    }

    fn gather_tiled_pair(
        &self,
        other: &GroupedLinear,
        x: &Array,
        ids: &Array,
        lhs_indices: Option<&Array>,
    ) -> Result<Option<(Array, Array)>> {
        let pair = crate::cached_env!(bool, "GIGA_MOE_Q8_PAIR", |value| value != Some("separate"));
        let rows = ids.shape()[0];
        let experts = self.weight.shape()[0];
        if !pair || !tiled_q8_enabled() || rows < experts * 8 || rows >= experts * 32 {
            return Ok(None);
        }
        let tile_rows = tiled_tile_rows(ids.shape()[0], self.weight.shape()[0]);
        self.gather_tiled_pair_with_rows(other, x, ids, lhs_indices, tile_rows)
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

    #[allow(clippy::too_many_arguments)]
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
            "giga_moe_sorted_q8_bn64",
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
            metal::SORTED_Q8_BN64,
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
                    ],
                    ..Default::default()
                },
            )?
        };
        kernel_outputs.truncate(if pair { 2 } else { 1 });
        Ok(kernel_outputs)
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
                bits: Some(i32::from(self.bits)),
                transpose: true,
            },
        )?)
    }
}

fn gather_rhs_enabled(tokens: i32) -> bool {
    static FORCED: std::sync::OnceLock<Option<bool>> = std::sync::OnceLock::new();
    let forced = *FORCED.get_or_init(|| match std::env::var("GIGA_MOE_Q8_GATHER").as_deref() {
        Ok("rhs") => Some(true),
        Ok("stock") => Some(false),
        _ => None,
    });
    forced.unwrap_or(matches!(tokens, 128 | 512 | 1024 | 2048))
}

fn prefer_stock_rhs(bits: u8, tokens: i32) -> bool {
    matches!(tokens, 512 | 1024 | 2048)
        || (tokens == 128
            && ((bits == 8 && mpp_q8_enabled(tokens))
                || (bits == 6 && mpp_q6_enabled(tokens))
                || (bits == 4 && mpp_q4_enabled(tokens))))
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
    forced.unwrap_or((768..=1408).contains(&rows))
}

fn offset_down_tile_rows() -> i32 {
    static TILE_ROWS: std::sync::OnceLock<i32> = std::sync::OnceLock::new();
    *TILE_ROWS.get_or_init(|| match std::env::var("GIGA_MOE_Q8_OFFSET_BM").as_deref() {
        Ok("8") => 8,
        Ok("24") => 24,
        Ok("32") => 32,
        _ => 16,
    })
}

fn stock_offset_tile_rows(bits: u8, tokens: i32, warm_prefill: bool) -> i32 {
    static OVERRIDE: std::sync::OnceLock<Option<i32>> = std::sync::OnceLock::new();
    let override_rows =
        *OVERRIDE.get_or_init(|| match std::env::var("GIGA_MOE_Q8_OFFSET_BM").as_deref() {
            Ok("8") => Some(8),
            Ok("16") => Some(16),
            Ok("24") => Some(24),
            Ok("32") => Some(32),
            _ => None,
        });
    let automatic = if (tokens == 2048 && (bits == 8 || warm_prefill))
        || (warm_prefill && bits == 6 && tokens == 512)
    {
        24
    } else {
        16
    };
    override_rows.unwrap_or(automatic)
}

fn forced_env_flag(name: &str) -> Option<bool> {
    match std::env::var(name).as_deref() {
        Ok("1" | "on" | "all" | "true") => Some(true),
        Ok("0" | "off" | "false" | "stock") => Some(false),
        _ => None,
    }
}

fn mpp_policy(forced: Option<bool>, tokens: i32) -> bool {
    forced.unwrap_or(matches!(tokens, 128 | 512 | 1024 | 2048))
}

fn mpp_q4_enabled(tokens: i32) -> bool {
    static FORCED: std::sync::OnceLock<Option<bool>> = std::sync::OnceLock::new();
    mpp_policy(
        *FORCED.get_or_init(|| forced_env_flag("GIGA_MOE_Q4_MPP")),
        tokens,
    )
}

fn mpp_q6_enabled(tokens: i32) -> bool {
    static FORCED: std::sync::OnceLock<Option<bool>> = std::sync::OnceLock::new();
    mpp_policy(
        *FORCED.get_or_init(|| forced_env_flag("GIGA_MOE_Q6_MPP")),
        tokens,
    )
}

fn mpp_q8_enabled(tokens: i32) -> bool {
    static FORCED: std::sync::OnceLock<Option<bool>> = std::sync::OnceLock::new();
    mpp_policy(
        *FORCED.get_or_init(|| forced_env_flag("GIGA_MOE_Q8_MPP")),
        tokens,
    )
}

// Coalesced adjacent-lane loading is qualified for Q8 128/512 warm and cold prefill,
// Q8 warm 1024, and Q4 warm 128; Q8 cold 1024 (not repeatable), 2048, Q4 warm 512
// (neutral/mixed), and other Q4 cells retain the strided loader.
fn mpp_shared_stage_policy(value: Option<&str>) -> bool {
    !matches!(
        value,
        Some("off" | "0" | "false" | "none" | "stock" | "legacy" | "mlx")
    )
}

fn mpp_swiglu_policy(value: Option<&str>) -> bool {
    !matches!(
        value,
        Some("off" | "0" | "false" | "none" | "stock" | "legacy" | "mlx")
    )
}

fn mpp_swiglu_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| mpp_swiglu_policy(std::env::var("GIGA_MOE_MPP_SWIGLU").ok().as_deref()))
}

fn mpp_shared_stage_eligible(bits: u8, tokens: i32, tile_rows: i32, sgs: i32) -> bool {
    matches!(bits, 4 | 6 | 8) && tile_rows == 32 && tokens >= 512 && matches!(sgs, 2 | 4)
}

fn mpp_shared_stage_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        mpp_shared_stage_policy(std::env::var("GIGA_MOE_SHARED_STAGE").ok().as_deref())
    })
}

fn adaptive_mpp_kernel(bits: u8, coalesced: bool) -> Result<MetalKernel> {
    let (name, header, source) = match (bits, coalesced) {
        (4, true) => (
            "giga_moe_mpp_q4_coalesced",
            metal::MPP_Q4_COALESCED_HEADER,
            metal::MPP_Q4_COALESCED_OFFSET,
        ),
        (4, false) => (
            "giga_moe_mpp_q4_strided",
            metal::MPP_Q4_STRIDED_HEADER,
            metal::MPP_Q4_STRIDED_OFFSET,
        ),
        (6, false) => (
            "giga_moe_mpp_q6_strided",
            metal::MPP_Q6_STRIDED_HEADER,
            metal::MPP_Q6_STRIDED_OFFSET,
        ),
        (_, true) => (
            "giga_moe_mpp_q8_coalesced",
            metal::MPP_Q8_COALESCED_HEADER,
            metal::MPP_Q8_COALESCED_OFFSET,
        ),
        _ => (
            "giga_moe_mpp_q8_strided",
            metal::MPP_Q8_STRIDED_HEADER,
            metal::MPP_Q8_STRIDED_OFFSET,
        ),
    };
    MetalKernel::new(
        name,
        &["x", "w", "scales", "biases", "offsets"],
        &["out"],
        source,
        MetalKernelOptions {
            header: header.to_string(),
            ensure_row_contiguous: true,
            ..Default::default()
        },
    )
}

fn shared_mpp_kernel(bits: u8, coalesced: bool, swiglu: bool) -> Result<MetalKernel> {
    let (base_name, header, source, call) = match (bits, coalesced) {
        (4, true) => (
            "giga_moe_mpp_q4_shared_coalesced_offset",
            metal::MPP_Q4_COALESCED_HEADER,
            metal::MPP_Q4_COALESCED_OFFSET_SHARED,
            metal::MPP_Q4_SHARED_CALL_COALESCED,
        ),
        (4, false) => (
            "giga_moe_mpp_q4_shared_strided_offset",
            metal::MPP_Q4_STRIDED_HEADER,
            metal::MPP_Q4_COALESCED_OFFSET_SHARED,
            metal::MPP_Q4_SHARED_CALL_STRIDED,
        ),
        (6, false) => (
            "giga_moe_mpp_q6_shared_strided_offset",
            metal::MPP_Q6_STRIDED_HEADER,
            metal::MPP_Q6_OFFSET_SHARED,
            "",
        ),
        (_, true) => (
            "giga_moe_mpp_q8_shared_coalesced_offset",
            metal::MPP_Q8_COALESCED_HEADER,
            metal::MPP_Q8_COALESCED_OFFSET_SHARED,
            metal::MPP_Q8_SHARED_CALL_COALESCED,
        ),
        _ => (
            "giga_moe_mpp_q8_shared_strided_offset",
            metal::MPP_Q8_STRIDED_HEADER,
            metal::MPP_Q8_COALESCED_OFFSET_SHARED,
            metal::MPP_Q8_SHARED_CALL_STRIDED,
        ),
    };
    let name = if swiglu {
        format!("{base_name}_swiglu")
    } else {
        base_name.to_string()
    };
    let header = if swiglu {
        format!("#pragma METAL fp math_mode(safe)\n{header}")
    } else {
        header.to_string()
    };
    let source = source.replace("__ADAPTIVE_CALL__", call);
    MetalKernel::new(
        &name,
        &["x", "gate", "w", "scales", "biases", "offsets"],
        &["out"],
        &source,
        MetalKernelOptions {
            header,
            ensure_row_contiguous: true,
            ..Default::default()
        },
    )
}

/// Compiles cold-prefill MoE templates before the first prompt.
pub(crate) fn prewarm_shared_stage(bits: u8) {
    if !matches!(bits, 4 | 6 | 8) {
        return;
    }
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        if bits == 4
            && let Err(err) = prewarm_adaptive_128(bits)
        {
            eprintln!("MoE adaptive prewarm failed: {err}");
        }
        if mpp_shared_stage_enabled()
            && mpp_tile_rows() == 32
            && let Err(err) = prewarm_shared_stage_inner(bits)
        {
            eprintln!("MoE shared-stage prewarm failed: {err}");
        }
    });
}

fn prewarm_adaptive_128(bits: u8) -> Result<()> {
    if mpp_tile_rows() != 32
        || !(if bits == 4 {
            mpp_q4_enabled(128)
        } else if bits == 6 {
            mpp_q6_enabled(128)
        } else {
            mpp_q8_enabled(128)
        })
    {
        return Ok(());
    }
    let rows = 128 * EXPERTS_PER_TOKEN as i32;
    let experts = 192;
    let sgs = mpp_sgs(128);
    let coalesced = mpp_coalesced_loader(bits, 128, false);
    let kernel = adaptive_mpp_kernel(bits, coalesced)?;
    let x = Array::zeros::<half::bf16>(&[8])?;
    let scales = Array::zeros::<half::bf16>(&[8])?;
    let biases = Array::zeros::<half::bf16>(&[8])?;
    let weight = Array::from_slice(&[0u32; 8], &[8]);
    let offsets_data = vec![rows as u32; experts as usize];
    let offsets = Array::from_slice(&offsets_data, &[experts]);
    for (inputs, outputs) in [(2560, 768), (768, 2560)] {
        let column_groups = ((outputs / 32) + sgs - 1) / sgs;
        let result = unsafe {
            kernel.apply(
                &[&x, &weight, &scales, &biases, &offsets],
                &[MetalKernelOutput {
                    shape: vec![8],
                    dtype: Dtype::Bfloat16,
                }],
                (column_groups * 32 * sgs, 1, 1),
                (32 * sgs, 1, 1),
                fast::MetalKernelApplyOptions {
                    template_args: vec![
                        ("ROWS".into(), TemplateArg::Int(32)),
                        ("SGS".into(), TemplateArg::Int(sgs)),
                        ("K".into(), TemplateArg::Int(inputs)),
                        ("N".into(), TemplateArg::Int(outputs)),
                        ("M".into(), TemplateArg::Int(rows)),
                        ("E".into(), TemplateArg::Int(experts)),
                    ],
                    ..Default::default()
                },
            )?
        };
        transforms::eval(result.iter())?;
    }
    Ok(())
}

fn prewarm_shared_stage_inner(bits: u8) -> Result<()> {
    let tile_rows = 32;
    let experts = 192;
    for tokens in [512, 1024, 2048] {
        if !(if bits == 4 {
            mpp_q4_enabled(tokens)
        } else if bits == 6 {
            mpp_q6_enabled(tokens)
        } else {
            mpp_q8_enabled(tokens)
        }) {
            continue;
        }
        let sgs = mpp_sgs(tokens);
        if !mpp_shared_stage_eligible(bits, tokens, tile_rows, sgs) {
            continue;
        }
        let rows = tokens * EXPERTS_PER_TOKEN as i32;
        let coalesced = mpp_coalesced_loader(bits, tokens, false);
        // Dummy buffers stay on MLX's device-pointer path (size >= 8); all
        // expert ranges are empty so the launch returns before reading weights.
        let x = Array::zeros::<half::bf16>(&[8])?;
        let gate = Array::zeros::<half::bf16>(&[8])?;
        let scales = Array::zeros::<half::bf16>(&[8])?;
        let biases = Array::zeros::<half::bf16>(&[8])?;
        let weight = Array::from_slice(&[0u32; 8], &[8]);
        let offsets_data = vec![rows as u32; experts as usize];
        let offsets = Array::from_slice(&offsets_data, &[experts]);
        for swiglu in [false, true] {
            if swiglu && !mpp_swiglu_enabled() {
                continue;
            }
            let kernel = shared_mpp_kernel(bits, coalesced, swiglu)?;
            let shapes: &[(i32, i32)] = if swiglu {
                &[(2560, 768)]
            } else {
                &[(2560, 768), (768, 2560)]
            };
            for &(inputs, outputs) in shapes {
                let result = unsafe {
                    kernel.apply(
                        &[&x, &gate, &weight, &scales, &biases, &offsets],
                        &[MetalKernelOutput {
                            shape: vec![8],
                            dtype: Dtype::Bfloat16,
                        }],
                        (32 * sgs, 1, 1),
                        (32 * sgs, 1, 1),
                        fast::MetalKernelApplyOptions {
                            template_args: vec![
                                ("ROWS".into(), TemplateArg::Int(tile_rows)),
                                ("SGS".into(), TemplateArg::Int(sgs)),
                                ("K".into(), TemplateArg::Int(inputs)),
                                ("N".into(), TemplateArg::Int(outputs)),
                                ("M".into(), TemplateArg::Int(rows)),
                                ("E".into(), TemplateArg::Int(experts)),
                                ("SWIGLU".into(), TemplateArg::Bool(swiglu)),
                            ],
                            ..Default::default()
                        },
                    )
                }?;
                transforms::eval(result.iter())?;
            }
        }
    }
    Ok(())
}

fn mpp_coalesced_loader(bits: u8, tokens: i32, warm_prefill: bool) -> bool {
    match bits {
        8 => matches!(tokens, 128 | 512) || (warm_prefill && tokens == 1024),
        4 => warm_prefill && tokens == 128,
        _ => false,
    }
}

// Shared MPP schedule override (kept under the historical Q8 environment name).
fn mpp_sgs(tokens: i32) -> i32 {
    static SGS: std::sync::OnceLock<Option<i32>> = std::sync::OnceLock::new();
    let forced = *SGS.get_or_init(|| match std::env::var("GIGA_MOE_Q8_MPP_SGS").as_deref() {
        Ok("1") => Some(1),
        Ok("2") => Some(2),
        Ok("4") => Some(4),
        _ => None,
    });
    let _ = tokens;
    forced.unwrap_or(2)
}

fn mpp_tile_rows() -> i32 {
    static ROWS: std::sync::OnceLock<i32> = std::sync::OnceLock::new();
    *ROWS.get_or_init(|| match std::env::var("GIGA_MOE_Q8_MPP_BM").as_deref() {
        Ok("8") => 8,
        Ok("16") => 16,
        Ok("24") => 24,
        _ => 32,
    })
}

fn stock_offset_down_enabled(rows: i32, warm_prefill: bool) -> bool {
    offset_down_enabled(rows) || (warm_prefill && rows == 4096)
}

fn q4_offset_all_enabled() -> bool {
    crate::cached_env!(bool, "GIGA_MOE_Q4_OFFSETS", |value| value == Some("all"))
}

fn q6_offset_all_enabled() -> bool {
    crate::cached_env!(bool, "GIGA_MOE_Q6_OFFSETS", |value| value == Some("all"))
}

fn q6_offset_all_for_shape(tokens: i32, warm_prefill: bool) -> bool {
    (warm_prefill && matches!(tokens, 128 | 512)) || (!warm_prefill && tokens == 2048)
}

fn q6_offset_pair_enabled() -> bool {
    crate::cached_env!(bool, "GIGA_MOE_Q6_PAIR", |value| !matches!(
        value,
        Some("off" | "separate")
    ))
}

fn offset_all_enabled() -> bool {
    crate::cached_env!(bool, "GIGA_MOE_Q8_OFFSETS", |value| value == Some("all"))
}

fn stock_offset_all_enabled(tokens: i32) -> bool {
    offset_all_enabled()
        || matches!(tokens, 512 | 1024 | 2048)
        || (tokens == 128 && mpp_q8_enabled(tokens))
}

fn expert_offsets(ids: &Array, experts: i32) -> Result<Array> {
    let rows = ids.shape()[0];
    let kernel = MetalKernel::new(
        "giga_moe_expert_offsets",
        &["ids"],
        &["offsets"],
        metal::EXPERT_OFFSETS,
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

fn shared_expert_offsets(shared: &mut Option<Array>, ids: &Array, experts: i32) -> Result<Array> {
    if shared.is_none() {
        *shared = Some(expert_offsets(ids, experts)?);
    }
    Ok(shared.as_ref().expect("shared offsets initialized").clone())
}

fn tiled_q8_enabled() -> bool {
    crate::cached_env!(bool, "GIGA_MOE_Q8", |value| value != Some("mlx"))
}

fn tiled_tile_rows(rows: i32, experts: i32) -> i32 {
    if rows >= experts * 32 { 64 } else { 32 }
}

#[derive(Debug, Clone)]
struct GroupedExperts {
    gate_proj: GroupedLinear,
    up_proj: GroupedLinear,
    down_proj: GroupedLinear,
    zero_index: Array,
}

impl GroupedExperts {
    fn pack(experts: &[Mlp]) -> Result<Self> {
        Ok(Self {
            gate_proj: GroupedLinear::pack(experts, |expert| &expert.gate_proj)?,
            up_proj: GroupedLinear::pack(experts, |expert| &expert.up_proj)?,
            down_proj: GroupedLinear::pack(experts, |expert| &expert.down_proj)?,
            zero_index: Array::from_slice(&[0_u32], &[1]),
        })
    }

    fn arrays(&self) -> Vec<Array> {
        let mut arrays = Vec::new();
        for projection in [&self.gate_proj, &self.up_proj, &self.down_proj] {
            arrays.extend(projection.arrays());
        }
        arrays
    }

    fn gather_hidden(&self, x: &Array, ids: &Array) -> Result<Array> {
        let input = x.reshape(&[1, 1, x.size() as i32])?;
        let gate = self
            .gate_proj
            .gather(&input, ids, Some(&self.zero_index), false)?
            .reshape(&[EXPERTS_PER_TOKEN as i32, -1])?;
        let up = self
            .up_proj
            .gather(&input, ids, Some(&self.zero_index), false)?
            .reshape(&[EXPERTS_PER_TOKEN as i32, -1])?;
        clipped_swiglu(&gate, &up)?.reshape(&[EXPERTS_PER_TOKEN as i32, 1, -1])
    }

    fn forward_gather(&self, x: &Array, ids: &Array) -> Result<Array> {
        let hidden = self.gather_hidden(x, ids)?;
        self.down_proj
            .gather(&hidden, ids, None, false)?
            .reshape(&[EXPERTS_PER_TOKEN as i32, -1])
    }

    fn gather_m1_hidden(&self, x: &Array, ids: &Array) -> Result<Array> {
        if self.gate_proj.bits == 4
            && q4_gate_up_metal_enabled()
            && q4_gate_up_metal_eligible(&self.gate_proj, &self.up_proj, x, ids)
        {
            return GroupedLinear::m1_fused_gate_up_q4_fast(
                &self.gate_proj,
                &self.up_proj,
                x,
                ids,
            )?
            .reshape(&[EXPERTS_PER_TOKEN as i32, 1, -1]);
        }
        if !matches!(self.gate_proj.bits, 6 | 8) {
            return self.gather_hidden(x, ids);
        }
        GroupedLinear::m1_fused_gate_up(&self.gate_proj, &self.up_proj, x, ids)?.reshape(&[
            EXPERTS_PER_TOKEN as i32,
            1,
            -1,
        ])
    }

    fn forward_gather_m1_fused_gate_up(&self, x: &Array, ids: &Array) -> Result<Array> {
        let hidden = self.gather_m1_hidden(x, ids)?;
        self.forward_down(&hidden, ids)
    }

    fn forward_gather_m1_shared_fused(
        &self,
        x: &Array,
        ids: &Array,
        weights: &Array,
        shared_gate: &Linear,
        shared_up: &Linear,
        shared_down: &Linear,
    ) -> Result<Array> {
        let bits = self.gate_proj.bits;
        let (hidden, shared_hidden) = if bits == 4 {
            GroupedLinear::m1_fused_gate_up_with_shared_q4(
                &self.gate_proj,
                &self.up_proj,
                x,
                ids,
                shared_gate,
                shared_up,
            )?
        } else if matches!(bits, 6 | 8) {
            GroupedLinear::m1_fused_gate_up_with_shared(
                &self.gate_proj,
                &self.up_proj,
                x,
                ids,
                shared_gate,
                shared_up,
            )?
        } else {
            return Err(Exception::custom(
                "M=1 shared fusion requires affine Q4, Q6, or Q8 experts",
            ));
        };
        if bits == 4 {
            self.down_proj.m1_q4_down_shared_combine(
                shared_down,
                &hidden,
                &shared_hidden,
                ids,
                weights,
            )
        } else {
            self.down_proj.m1_q8_down_shared_combine(
                shared_down,
                &hidden,
                &shared_hidden,
                ids,
                weights,
            )
        }
    }

    fn gather_m2_hidden(&self, x: &Array, ids: &Array) -> Result<Array> {
        if self.gate_proj.bits != 8 {
            return Err(Exception::custom("M=2 fused dispatch requires Q8 experts"));
        }
        GroupedLinear::m2_fused_gate_up_q8(&self.gate_proj, &self.up_proj, x, ids)
    }

    fn forward_down(&self, hidden: &Array, ids: &Array) -> Result<Array> {
        self.down_proj
            .gather(hidden, ids, None, false)?
            .reshape(&[EXPERTS_PER_TOKEN as i32, -1])
    }

    fn forward_gather_chunk(
        &self,
        x: &Array,
        ids: &Array,
        warm_prefill: bool,
    ) -> Result<(Array, Option<Array>)> {
        let sorted =
            crate::cached_env!(bool, "GIGA_MOE_PREFILL", |value| value != Some("unsorted"));
        let q6_cold_rhs = self.gate_proj.bits == 6 && x.shape()[0] == 2048 && !warm_prefill;
        self.forward_gather_chunk_ordered(
            x,
            ids,
            sorted,
            gather_rhs_enabled(x.shape()[0])
                || (self.gate_proj.bits == 4
                    && matches!(x.shape()[0], 1024 | 2048)
                    && !warm_prefill)
                || q6_cold_rhs,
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
        let q8 = self.gate_proj.bits == 8;
        let q6_mpp = self.gate_proj.bits == 6 && mpp_q6_enabled(tokens);
        let q4_mpp = self.gate_proj.bits == 4 && mpp_q4_enabled(tokens);
        let q4_offset_all = self.gate_proj.bits == 4
            && (matches!(tokens, 512 | 1024)
                || (tokens == 2048 && (!warm_prefill || q4_mpp))
                || q4_mpp
                || q4_offset_all_enabled());
        let q6_offset_all = self.gate_proj.bits == 6
            && (q6_mpp || q6_offset_all_for_shape(tokens, warm_prefill) || q6_offset_all_enabled());
        let q6_cold_rhs = self.gate_proj.bits == 6 && tokens == 2048 && !warm_prefill;
        let q6_short_rhs = self.gate_proj.bits == 6 && tokens == 128 && (warm_prefill || q6_mpp);
        let stock_rhs = sorted
            && gather_rhs
            && (prefer_stock_rhs(self.gate_proj.bits, tokens)
                || q6_cold_rhs
                || q6_short_rhs
                || (tokens == 2048 && (q4_offset_all || q6_offset_all)));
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
        let mut shared_offsets = None;
        if sorted && self.gate_proj.bits == 4 && tokens == 128 && !q4_mpp {
            let gathered = input.take_axis(&lhs_indices, 0)?;
            let hidden = q4_batch::gate_up(&self.gate_proj, &self.up_proj, &gathered, &ids)?;
            let output = q4_batch::down(&self.down_proj, &hidden, &ids)?.reshape(&[slots, -1])?;
            return Ok((output, restore));
        }
        let paired = if sorted && q8 && !stock_rhs {
            self.gate_proj
                .gather_tiled_pair(&self.up_proj, &input, &ids, Some(&lhs_indices))?
        } else {
            None
        };
        let to_hidden = |gate: Array, up: Array| -> Result<Array> {
            clipped_swiglu(&gate.reshape(&[slots, -1])?, &up.reshape(&[slots, -1])?)?
                .reshape(&[slots, 1, -1])
        };
        let hidden = match paired {
            Some((gate, up)) => to_hidden(gate, up)?,
            None if gather_rhs && sorted => {
                let gathered = input.take_axis(&lhs_indices, 0)?;
                if q6_offset_all
                    && !q6_mpp
                    && q6_offset_pair_enabled()
                    && warm_prefill
                    && matches!(tokens, 128 | 512)
                {
                    let offsets = shared_expert_offsets(
                        &mut shared_offsets,
                        &ids,
                        self.gate_proj.weight.shape()[0],
                    )?;
                    let (gate, up) = self.gate_proj.gather_offset_pair_q6(
                        &self.up_proj,
                        &gathered,
                        &ids,
                        stock_offset_tile_rows(self.gate_proj.bits, tokens, warm_prefill),
                        Some(&offsets),
                    )?;
                    to_hidden(gate, up)?
                } else if stock_rhs
                    && ((q8 && stock_offset_all_enabled(tokens)) || q4_offset_all || q6_offset_all)
                {
                    let tile_rows =
                        stock_offset_tile_rows(self.gate_proj.bits, tokens, warm_prefill);
                    let offsets = shared_expert_offsets(
                        &mut shared_offsets,
                        &ids,
                        self.gate_proj.weight.shape()[0],
                    )?;
                    let mpp_rows = mpp_tile_rows();
                    let use_mpp = (q8 && mpp_q8_enabled(tokens)) || q6_mpp || q4_mpp;
                    if use_mpp && slots >= mpp_rows {
                        let gate = self.gate_proj.gather_mpp_offset_with_tile_rows(
                            &gathered,
                            &ids,
                            mpp_rows,
                            Some(&offsets),
                            warm_prefill,
                        )?;
                        if mpp_swiglu_enabled()
                            && mpp_shared_stage_enabled()
                            && mpp_shared_stage_eligible(
                                self.up_proj.bits,
                                tokens,
                                mpp_rows,
                                mpp_sgs(tokens),
                            )
                        {
                            self.up_proj.gather_mpp_offset_with_tile_rows_swiglu(
                                &gathered,
                                &ids,
                                &gate,
                                mpp_rows,
                                Some(&offsets),
                                warm_prefill,
                            )?
                        } else {
                            let up = self.up_proj.gather_mpp_offset_with_tile_rows(
                                &gathered,
                                &ids,
                                mpp_rows,
                                Some(&offsets),
                                warm_prefill,
                            )?;
                            to_hidden(gate, up)?
                        }
                    } else {
                        let gate = self.gate_proj.gather_offset_down_with_tile_rows(
                            &gathered,
                            &ids,
                            tile_rows,
                            Some(&offsets),
                        )?;
                        let up = self.up_proj.gather_offset_down_with_tile_rows(
                            &gathered,
                            &ids,
                            tile_rows,
                            Some(&offsets),
                        )?;
                        to_hidden(gate, up)?
                    }
                } else if stock_rhs {
                    let gate = self.gate_proj.gather_mlx(&gathered, &ids, None, true)?;
                    let up = self.up_proj.gather_mlx(&gathered, &ids, None, true)?;
                    to_hidden(gate, up)?
                } else {
                    let gate = self.gate_proj.gather(&gathered, &ids, None, true)?;
                    let up = self.up_proj.gather(&gathered, &ids, None, true)?;
                    to_hidden(gate, up)?
                }
            }
            None => {
                let gate = self
                    .gate_proj
                    .gather(&input, &ids, Some(&lhs_indices), sorted)?;
                let up = self
                    .up_proj
                    .gather(&input, &ids, Some(&lhs_indices), sorted)?;
                to_hidden(gate, up)?
            }
        };
        let output = if stock_rhs
            && ((q8
                && (stock_offset_down_enabled(ids.shape()[0], warm_prefill)
                    || stock_offset_all_enabled(tokens)))
                || q4_offset_all
                || q6_offset_all)
        {
            let offsets =
                shared_expert_offsets(&mut shared_offsets, &ids, self.gate_proj.weight.shape()[0])?;
            let tile_rows = stock_offset_tile_rows(self.gate_proj.bits, tokens, warm_prefill);
            let mpp_rows = mpp_tile_rows();
            let use_mpp = (q8 && mpp_q8_enabled(tokens))
                || (q6_mpp && !warm_prefill && matches!(tokens, 1024 | 2048))
                || q4_mpp;
            if use_mpp && slots >= mpp_rows {
                self.down_proj.gather_mpp_offset_with_tile_rows(
                    &hidden,
                    &ids,
                    mpp_rows,
                    Some(&offsets),
                    warm_prefill,
                )?
            } else {
                self.down_proj.gather_offset_down_with_tile_rows(
                    &hidden,
                    &ids,
                    tile_rows,
                    Some(&offsets),
                )?
            }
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
        metal::INVERSE_PERMUTATION,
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
        metal::SORTED_REDUCE,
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
            storage: ExpertStorage::Grouped(GroupedExperts::pack(&experts)?),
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

    fn forward_gather_m1_fused_gate_up(&self, x: &Array, ids: &Array) -> Result<Array> {
        match &self.storage {
            ExpertStorage::Separate(_) => Err(Exception::custom(
                "fused M=1 gate/up dispatch requires grouped routed experts",
            )),
            ExpertStorage::Grouped(experts) => experts.forward_gather_m1_fused_gate_up(x, ids),
        }
    }

    fn gather_m1_hidden(&self, x: &Array, ids: &Array) -> Result<Array> {
        match &self.storage {
            ExpertStorage::Separate(_) => Err(Exception::custom(
                "M=1 fused dispatch requires grouped routed experts",
            )),
            ExpertStorage::Grouped(experts) => experts.gather_m1_hidden(x, ids),
        }
    }

    fn gather_m2_hidden(&self, x: &Array, ids: &Array) -> Result<Array> {
        match &self.storage {
            ExpertStorage::Separate(_) => Err(Exception::custom(
                "M=2 fused dispatch requires grouped routed experts",
            )),
            ExpertStorage::Grouped(experts) => experts.gather_m2_hidden(x, ids),
        }
    }

    fn forward_down(&self, hidden: &Array, ids: &Array) -> Result<Array> {
        match &self.storage {
            ExpertStorage::Separate(_) => Err(Exception::custom(
                "grouped down dispatch requires grouped routed experts",
            )),
            ExpertStorage::Grouped(experts) => experts.forward_down(hidden, ids),
        }
    }

    fn forward_gather_m2_down(&self, hidden: &Array, ids: &Array) -> Result<Array> {
        match &self.storage {
            ExpertStorage::Separate(_) => Err(Exception::custom(
                "M=2 down dispatch requires grouped routed experts",
            )),
            ExpertStorage::Grouped(experts) => experts.down_proj.m2_down_q8(hidden, ids),
        }
    }

    fn forward_gather_m1_shared_fused(
        &self,
        x: &Array,
        ids: &Array,
        weights: &Array,
        shared_gate: &Linear,
        shared_up: &Linear,
        shared_down: &Linear,
    ) -> Result<Array> {
        match &self.storage {
            ExpertStorage::Separate(_) => Err(Exception::custom(
                "M=1 shared fusion requires grouped routed experts",
            )),
            ExpertStorage::Grouped(experts) => experts.forward_gather_m1_shared_fused(
                x,
                ids,
                weights,
                shared_gate,
                shared_up,
                shared_down,
            ),
        }
    }

    fn forward_gather_m1_fused_gate_up_with_shared(
        &self,
        x: &Array,
        ids: &Array,
        shared_gate: &Linear,
        shared_up: &Linear,
    ) -> Result<(Array, Array)> {
        let ExpertStorage::Grouped(experts) = &self.storage else {
            return Err(Exception::custom(
                "shared-slot dispatch requires grouped routed experts",
            ));
        };
        let (hidden, shared) = GroupedLinear::m1_fused_gate_up_with_shared(
            &experts.gate_proj,
            &experts.up_proj,
            x,
            ids,
            shared_gate,
            shared_up,
        )?;
        let routed = experts
            .down_proj
            .gather(&hidden.expand_dims(1)?, ids, None, false)?
            .reshape(&[EXPERTS_PER_TOKEN as i32, -1])?;
        Ok((routed, shared))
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

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum M2Mode {
    Off,
    Full,
    GateUp,
    Down,
}

fn m2_mode() -> M2Mode {
    match std::env::var("GIGA_MOE_M2").as_deref() {
        Ok("on" | "full") => M2Mode::Full,
        Ok("gate-up") => M2Mode::GateUp,
        Ok("down") => M2Mode::Down,
        _ => M2Mode::Off,
    }
}

fn fused_m1_gate_up_enabled() -> bool {
    crate::cached_env!(bool, "GIGA_MOE_GATE_UP", |value| value != Some("off"))
}

fn default_m1_gate_up_rps(bits: u8) -> i32 {
    if bits == 6 { 1 } else { 2 }
}

fn m1_gate_up_rps(bits: u8) -> i32 {
    static RPS: std::sync::OnceLock<i32> = std::sync::OnceLock::new();
    *RPS.get_or_init(|| {
        std::env::var("GIGA_MOE_M1_RPS")
            .ok()
            .and_then(|value| value.parse().ok())
            .filter(|rps| matches!(rps, 1 | 2 | 4))
            .unwrap_or_else(|| default_m1_gate_up_rps(bits))
    })
}

fn default_on_metal_policy(value: Option<&str>) -> bool {
    !matches!(
        value,
        Some("off" | "0" | "false" | "stock" | "legacy" | "mlx")
    )
}

fn affine_operand_eligible(
    weight: &Array,
    scales: &Array,
    biases: &Array,
    rows: i32,
    packed_inputs: i32,
    groups: i32,
) -> bool {
    weight.ndim() == 3
        && weight.shape()[1..] == [rows, packed_inputs]
        && weight.dtype() == Dtype::Uint32
        && scales.shape() == [weight.shape()[0], rows, groups]
        && biases.shape() == scales.shape()
        && scales.dtype() == Dtype::Bfloat16
        && biases.dtype() == Dtype::Bfloat16
}

fn q4_down_metal_enabled() -> bool {
    crate::cached_env!(bool, "GIGA_MOE_Q4_DOWN", default_on_metal_policy)
}

fn q4_down_metal_eligible(linear: &GroupedLinear, x: &Array, ids: &Array) -> bool {
    linear.bits == 4
        && x.shape() == [8, 1, 768]
        && x.dtype() == Dtype::Bfloat16
        && ids.shape() == [8]
        && ids.dtype() == Dtype::Uint32
        && affine_operand_eligible(&linear.weight, &linear.scales, &linear.biases, 2560, 96, 12)
}

fn q6_down_metal_enabled() -> bool {
    crate::cached_env!(bool, "GIGA_MOE_Q6_DOWN", default_on_metal_policy)
}

fn q6_down_metal_eligible(linear: &GroupedLinear, x: &Array, ids: &Array) -> bool {
    linear.bits == 6
        && x.shape() == [8, 1, 768]
        && x.dtype() == Dtype::Bfloat16
        && ids.shape() == [8]
        && ids.dtype() == Dtype::Uint32
        && affine_operand_eligible(
            &linear.weight,
            &linear.scales,
            &linear.biases,
            2560,
            144,
            12,
        )
}

fn q8_down_metal_enabled() -> bool {
    crate::cached_env!(bool, "GIGA_MOE_Q8_DOWN", default_on_metal_policy)
}

fn q8_down_metal_eligible(linear: &GroupedLinear, x: &Array, ids: &Array) -> bool {
    linear.bits == 8
        && x.shape() == [8, 1, 768]
        && x.dtype() == Dtype::Bfloat16
        && ids.shape() == [8]
        && ids.dtype() == Dtype::Uint32
        && affine_operand_eligible(
            &linear.weight,
            &linear.scales,
            &linear.biases,
            2560,
            192,
            12,
        )
}

fn q4_gate_up_metal_enabled() -> bool {
    crate::cached_env!(bool, "GIGA_MOE_Q4_GATE_UP", default_on_metal_policy)
}

fn q4_gate_up_metal_eligible(
    gate: &GroupedLinear,
    up: &GroupedLinear,
    x: &Array,
    ids: &Array,
) -> bool {
    gate.bits == 4
        && up.bits == 4
        && x.shape() == [2560]
        && x.dtype() == Dtype::Bfloat16
        && ids.shape() == [8]
        && ids.dtype() == Dtype::Uint32
        && affine_operand_eligible(&gate.weight, &gate.scales, &gate.biases, 768, 320, 40)
        && affine_operand_eligible(&up.weight, &up.scales, &up.biases, 768, 320, 40)
        && up.weight.shape()[0] == gate.weight.shape()[0]
}

fn q6_shared_metal_enabled() -> bool {
    crate::cached_env!(bool, "GIGA_MOE_SHARED_Q6", default_on_metal_policy)
}

fn q8_shared_metal_enabled() -> bool {
    crate::cached_env!(bool, "GIGA_MOE_SHARED_Q8", default_on_metal_policy)
}

fn shared_affine_linear_eligible(linear: &Linear, bits: u8, rows: i32, inputs: i32) -> bool {
    matches!(
        linear,
        Linear::Affine {
            weight,
            scales,
            biases,
            bits: linear_bits,
        } if *linear_bits == bits
            && weight.ndim() == 2
            && weight.shape()[0] == rows
            && weight.shape()[1] == inputs * i32::from(bits) / 32
            && weight.dtype() == Dtype::Uint32
            && scales.shape() == [rows, inputs / 64]
            && biases.shape() == [rows, inputs / 64]
            && scales.dtype() == Dtype::Bfloat16
            && biases.dtype() == Dtype::Bfloat16
    )
}

fn q8_shared_linear_eligible(linear: &Linear, rows: i32, inputs: i32) -> bool {
    shared_affine_linear_eligible(linear, 8, rows, inputs)
}

fn q4_shared_linear_eligible(linear: &Linear, rows: i32, inputs: i32) -> bool {
    shared_affine_linear_eligible(linear, 4, rows, inputs)
}

fn q8_shared_gate_up_eligible(gate: &Linear, up: &Linear, x: &Array) -> bool {
    x.shape() == [2560]
        && x.dtype() == Dtype::Bfloat16
        && q8_shared_linear_eligible(gate, 768, 2560)
        && q8_shared_linear_eligible(up, 768, 2560)
}

fn q8_shared_down_combine_eligible(
    down: &Linear,
    hidden: &Array,
    experts: &Array,
    weights: &Array,
) -> bool {
    q8_shared_linear_eligible(down, 2560, 768)
        && hidden.shape() == [768]
        && hidden.dtype() == Dtype::Bfloat16
        && combine_routed_weights_eligible(experts, weights)
}

fn shared_q8_gate_up(gate: &Linear, up: &Linear, x: &Array) -> Result<Array> {
    shared_q8_gate_up_with_rps(gate, up, x, 2)
}

fn shared_q8_gate_up_with_rps(gate: &Linear, up: &Linear, x: &Array, rps: i32) -> Result<Array> {
    assert!(matches!(rps, 1 | 2 | 4));
    let (
        Linear::Affine {
            weight: gate_w,
            scales: gate_s,
            biases: gate_b,
            bits: 8,
        },
        Linear::Affine {
            weight: up_w,
            scales: up_s,
            biases: up_b,
            bits: 8,
        },
    ) = (gate, up)
    else {
        return Err(Exception::custom(
            "shared Q8 gate/up requires affine Q8 weights",
        ));
    };
    for projection in [gate, up] {
        let Linear::Affine {
            weight,
            scales,
            biases,
            ..
        } = projection
        else {
            unreachable!()
        };
        assert_eq!(weight.shape(), [768, 640]);
        assert_eq!(scales.shape(), [768, 40]);
        assert_eq!(biases.shape(), [768, 40]);
        assert_eq!(weight.dtype(), Dtype::Uint32);
        assert_eq!(scales.dtype(), Dtype::Bfloat16);
        assert_eq!(biases.dtype(), Dtype::Bfloat16);
    }
    assert_eq!(x.shape(), [2560]);
    assert_eq!(x.dtype(), Dtype::Bfloat16);
    thread_local! {
        static KERNEL: RefCell<Option<MetalKernel>> = const { RefCell::new(None) };
    }
    with_cached_metal_kernel(
        &KERNEL,
        || {
            MetalKernel::new(
                "giga_moe_shared_q8_gate_up",
                &["x", "w_gate", "s_gate", "b_gate", "w_up", "s_up", "b_up"],
                &["hidden"],
                metal::SHARED_Q8_GATE_UP,
                MetalKernelOptions {
                    ensure_row_contiguous: true,
                    ..Default::default()
                },
            )
        },
        |kernel| {
            let mut outputs = unsafe {
                // SAFETY: every threadgroup covers disjoint output rows and gate/up rows,
                // and each lane reads only its 2560-element input window and weight rows.
                kernel.apply(
                    &[x, gate_w, gate_s, gate_b, up_w, up_s, up_b],
                    &[MetalKernelOutput {
                        shape: vec![768],
                        dtype: Dtype::Bfloat16,
                    }],
                    (32, (768 / (2 * rps)) * 2, 1),
                    (32, 2, 1),
                    fast::MetalKernelApplyOptions {
                        template_args: vec![("RPS".into(), TemplateArg::Int(rps))],
                        ..Default::default()
                    },
                )?
            };
            Ok(outputs.remove(0))
        },
    )
}

fn shared_q8_down_combine(
    down: &Linear,
    hidden: &Array,
    experts: &Array,
    weights: &Array,
) -> Result<Array> {
    let Linear::Affine {
        weight,
        scales,
        biases,
        bits: 8,
    } = down
    else {
        return Err(Exception::custom(
            "shared Q8 down/combine requires affine Q8 weights",
        ));
    };
    assert_eq!(weight.shape(), [2560, 192]);
    assert_eq!(scales.shape(), [2560, 12]);
    assert_eq!(biases.shape(), [2560, 12]);
    assert_eq!(weight.dtype(), Dtype::Uint32);
    assert_eq!(scales.dtype(), Dtype::Bfloat16);
    assert_eq!(biases.dtype(), Dtype::Bfloat16);
    assert_eq!(hidden.shape(), [768]);
    assert_eq!(hidden.dtype(), Dtype::Bfloat16);
    assert_eq!(experts.shape(), [8, 2560]);
    assert_eq!(experts.dtype(), Dtype::Bfloat16);
    assert_eq!(weights.shape(), [8]);
    assert_eq!(weights.dtype(), Dtype::Float32);
    const RPS: i32 = 2;
    const NSG: i32 = 2;
    const GROUPS: i32 = 2560 / (RPS * NSG);
    thread_local! {
        static KERNEL: RefCell<Option<MetalKernel>> = const { RefCell::new(None) };
    }
    with_cached_metal_kernel(
        &KERNEL,
        || {
            MetalKernel::new(
                "giga_moe_shared_q8_down_combine",
                &[
                    "hidden",
                    "w",
                    "scales",
                    "biases",
                    "experts",
                    "route_weights",
                ],
                &["out"],
                metal::SHARED_Q8_DOWN_COMBINE,
                MetalKernelOptions {
                    ensure_row_contiguous: true,
                    ..Default::default()
                },
            )
        },
        |kernel| {
            let mut outputs = unsafe {
                // SAFETY: every threadgroup writes disjoint output rows; each lane
                // reads its fixed hidden window and weight row, and lane 0 reads the
                // eight routed values and route weights for those rows.
                kernel.apply(
                    &[hidden, weight, scales, biases, experts, weights],
                    &[MetalKernelOutput {
                        shape: vec![2560],
                        dtype: Dtype::Bfloat16,
                    }],
                    (GROUPS * 64, 1, 1),
                    (64, 1, 1),
                    fast::MetalKernelApplyOptions {
                        template_args: vec![
                            ("RPS".into(), TemplateArg::Int(RPS)),
                            ("NSG".into(), TemplateArg::Int(NSG)),
                        ],
                        ..Default::default()
                    },
                )?
            };
            Ok(outputs.remove(0))
        },
    )
}

fn q4_shared_metal_enabled() -> bool {
    crate::cached_env!(bool, "GIGA_MOE_SHARED_Q4", default_on_metal_policy)
}

fn q4_shared_gate_up_eligible(gate: &Linear, up: &Linear, x: &Array) -> bool {
    x.shape() == [2560]
        && x.dtype() == Dtype::Bfloat16
        && q4_shared_linear_eligible(gate, 768, 2560)
        && q4_shared_linear_eligible(up, 768, 2560)
}

fn q4_shared_down_combine_eligible(
    down: &Linear,
    hidden: &Array,
    experts: &Array,
    weights: &Array,
) -> bool {
    q4_shared_linear_eligible(down, 2560, 768)
        && hidden.shape() == [768]
        && hidden.dtype() == Dtype::Bfloat16
        && combine_routed_weights_eligible(experts, weights)
}

fn shared_q4_gate_up(gate: &Linear, up: &Linear, x: &Array) -> Result<Array> {
    shared_q4_gate_up_with_rps(gate, up, x, 1)
}

fn shared_q4_gate_up_with_rps(gate: &Linear, up: &Linear, x: &Array, rps: i32) -> Result<Array> {
    assert!(matches!(rps, 1 | 2 | 4));
    let (
        Linear::Affine {
            weight: gate_w,
            scales: gate_s,
            biases: gate_b,
            bits: 4,
        },
        Linear::Affine {
            weight: up_w,
            scales: up_s,
            biases: up_b,
            bits: 4,
        },
    ) = (gate, up)
    else {
        return Err(Exception::custom(
            "shared Q4 gate/up requires affine Q4 weights",
        ));
    };
    for projection in [gate, up] {
        let Linear::Affine {
            weight,
            scales,
            biases,
            ..
        } = projection
        else {
            unreachable!()
        };
        assert_eq!(weight.shape(), [768, 320]);
        assert_eq!(scales.shape(), [768, 40]);
        assert_eq!(biases.shape(), [768, 40]);
        assert_eq!(weight.dtype(), Dtype::Uint32);
        assert_eq!(scales.dtype(), Dtype::Bfloat16);
        assert_eq!(biases.dtype(), Dtype::Bfloat16);
    }
    assert_eq!(x.shape(), [2560]);
    assert_eq!(x.dtype(), Dtype::Bfloat16);
    thread_local! {
        static KERNEL: RefCell<Option<MetalKernel>> = const { RefCell::new(None) };
    }
    with_cached_metal_kernel(
        &KERNEL,
        || {
            MetalKernel::new(
                "giga_moe_shared_q4_gate_up",
                &["x", "w_gate", "s_gate", "b_gate", "w_up", "s_up", "b_up"],
                &["hidden"],
                metal::SHARED_Q4_GATE_UP,
                MetalKernelOptions {
                    ensure_row_contiguous: true,
                    ..Default::default()
                },
            )
        },
        |kernel| {
            let mut outputs = unsafe {
                // SAFETY: every threadgroup covers disjoint output rows and gate/up rows,
                // and each lane reads only its 2560-element input window and weight rows.
                kernel.apply(
                    &[x, gate_w, gate_s, gate_b, up_w, up_s, up_b],
                    &[MetalKernelOutput {
                        shape: vec![768],
                        dtype: Dtype::Bfloat16,
                    }],
                    (32, (768 / (2 * rps)) * 2, 1),
                    (32, 2, 1),
                    fast::MetalKernelApplyOptions {
                        template_args: vec![("RPS".into(), TemplateArg::Int(rps))],
                        ..Default::default()
                    },
                )?
            };
            Ok(outputs.remove(0))
        },
    )
}

fn shared_q4_down_combine(
    down: &Linear,
    hidden: &Array,
    experts: &Array,
    weights: &Array,
) -> Result<Array> {
    shared_q4_down_combine_with_geometry(down, hidden, experts, weights, 4, 2)
}

fn shared_q4_down_combine_with_geometry(
    down: &Linear,
    hidden: &Array,
    experts: &Array,
    weights: &Array,
    rps: i32,
    nsg: i32,
) -> Result<Array> {
    assert!(matches!(rps, 1 | 2 | 4 | 8 | 16) && matches!(nsg, 1 | 2 | 4));
    assert_eq!(2560 % (rps * nsg), 0);
    let Linear::Affine {
        weight,
        scales,
        biases,
        bits: 4,
    } = down
    else {
        return Err(Exception::custom(
            "shared Q4 down/combine requires affine Q4 weights",
        ));
    };
    assert_eq!(weight.shape(), [2560, 96]);
    assert_eq!(scales.shape(), [2560, 12]);
    assert_eq!(biases.shape(), [2560, 12]);
    assert_eq!(weight.dtype(), Dtype::Uint32);
    assert_eq!(scales.dtype(), Dtype::Bfloat16);
    assert_eq!(biases.dtype(), Dtype::Bfloat16);
    assert_eq!(hidden.shape(), [768]);
    assert_eq!(hidden.dtype(), Dtype::Bfloat16);
    assert_eq!(experts.shape(), [8, 2560]);
    assert_eq!(experts.dtype(), Dtype::Bfloat16);
    assert_eq!(weights.shape(), [8]);
    assert_eq!(weights.dtype(), Dtype::Float32);
    let groups = 2560 / (rps * nsg);
    thread_local! {
        static KERNEL: RefCell<Option<MetalKernel>> = const { RefCell::new(None) };
    }
    with_cached_metal_kernel(
        &KERNEL,
        || {
            MetalKernel::new(
                "giga_moe_shared_q4_down_combine",
                &[
                    "hidden",
                    "w",
                    "scales",
                    "biases",
                    "experts",
                    "route_weights",
                ],
                &["out"],
                metal::SHARED_Q4_DOWN_COMBINE,
                MetalKernelOptions {
                    ensure_row_contiguous: true,
                    ..Default::default()
                },
            )
        },
        |kernel| {
            let mut outputs = unsafe {
                // SAFETY: every threadgroup writes disjoint output rows; each lane
                // reads its fixed hidden window and weight row, and lane 0 reads the
                // eight routed values and route weights for those rows.
                kernel.apply(
                    &[hidden, weight, scales, biases, experts, weights],
                    &[MetalKernelOutput {
                        shape: vec![2560],
                        dtype: Dtype::Bfloat16,
                    }],
                    (groups * 32 * nsg, 1, 1),
                    (32 * nsg, 1, 1),
                    fast::MetalKernelApplyOptions {
                        template_args: vec![
                            ("RPS".into(), TemplateArg::Int(rps)),
                            ("NSG".into(), TemplateArg::Int(nsg)),
                        ],
                        ..Default::default()
                    },
                )?
            };
            Ok(outputs.remove(0))
        },
    )
}

fn m1_shared_fused_enabled() -> bool {
    crate::cached_env!(bool, "GIGA_MOE_SHARED_FUSED", default_on_metal_policy)
}

fn m1_shared_fused_policy_enabled_for(bits: u8) -> bool {
    fused_m1_gate_up_enabled()
        && moe_combine_enabled()
        && m1_shared_fused_enabled()
        && match bits {
            4 => q4_gate_up_metal_enabled() && q4_down_metal_enabled() && q4_shared_metal_enabled(),
            6 => q6_down_metal_enabled() && q6_shared_metal_enabled(),
            8 => q8_down_metal_enabled() && q8_shared_metal_enabled() && m1_gate_up_rps(8) == 2,
            _ => false,
        }
}

fn m1_shared_fused_eligible(
    experts: &RoutedExperts,
    shared: &Mlp,
    x: &Array,
    ids: &Array,
    weights: &Array,
) -> bool {
    let ExpertStorage::Grouped(experts) = &experts.storage else {
        return false;
    };
    let bits = experts.gate_proj.bits;
    if !matches!(bits, 4 | 6 | 8)
        || experts.up_proj.bits != bits
        || experts.down_proj.bits != bits
        || x.shape() != [2560]
        || x.dtype() != Dtype::Bfloat16
        || ids.shape() != [8]
        || ids.dtype() != Dtype::Uint32
        || weights.shape() != [8]
        || weights.dtype() != Dtype::Float32
    {
        return false;
    }
    let packed_gate_up = 2560 * i32::from(bits) / 32;
    let packed_down = 768 * i32::from(bits) / 32;
    if !affine_operand_eligible(
        &experts.gate_proj.weight,
        &experts.gate_proj.scales,
        &experts.gate_proj.biases,
        768,
        packed_gate_up,
        40,
    ) || !affine_operand_eligible(
        &experts.up_proj.weight,
        &experts.up_proj.scales,
        &experts.up_proj.biases,
        768,
        packed_gate_up,
        40,
    ) || !affine_operand_eligible(
        &experts.down_proj.weight,
        &experts.down_proj.scales,
        &experts.down_proj.biases,
        2560,
        packed_down,
        12,
    ) {
        return false;
    }
    let expert_count = experts.gate_proj.weight.shape()[0];
    experts.up_proj.weight.shape()[0] == expert_count
        && experts.down_proj.weight.shape()[0] == expert_count
        && shared_affine_linear_eligible(&shared.gate_proj, bits, 768, 2560)
        && shared_affine_linear_eligible(&shared.up_proj, bits, 768, 2560)
        && shared_affine_linear_eligible(&shared.down_proj, bits, 2560, 768)
}

fn shared_m1_slot_enabled() -> bool {
    crate::cached_env!(bool, "GIGA_MOE_SHARED_SLOT", |value| value == Some("on"))
}

fn router_moe_decode_enabled() -> bool {
    crate::cached_env!(bool, "GIGA_MOE_DECODE", |value| value != Some("eager"))
}

fn moe_combine_policy(value: Option<&str>) -> bool {
    !matches!(
        value,
        Some("off" | "0" | "false" | "none" | "eager" | "legacy")
    )
}

fn moe_combine_enabled() -> bool {
    crate::cached_env!(bool, "GIGA_MOE_COMBINE", moe_combine_policy)
}

fn combine_routed_weights_eligible(experts: &Array, weights: &Array) -> bool {
    experts.shape() == [EXPERTS_PER_TOKEN as i32, 2560]
        && experts.dtype() == Dtype::Bfloat16
        && weights.shape() == [EXPERTS_PER_TOKEN as i32]
        && weights.dtype() == Dtype::Float32
}

fn combine_routed_shared_eligible(experts: &Array, weights: &Array, shared: &Array) -> bool {
    combine_routed_weights_eligible(experts, weights)
        && shared.shape() == [2560]
        && shared.dtype() == Dtype::Bfloat16
}

fn combine_routed_shared_eager(experts: &Array, weights: &Array, shared: &Array) -> Result<Array> {
    let weights = weights.try_index((.., NewAxis))?;
    let reduced = experts
        .as_dtype(Dtype::Float32)?
        .multiply(weights)?
        .sum_axis(0, false)?
        .as_dtype(Dtype::Bfloat16)?;
    reduced.add(shared)
}

fn combine_routed_shared_metal(experts: &Array, weights: &Array, shared: &Array) -> Result<Array> {
    thread_local! {
        static KERNEL: RefCell<Option<MetalKernel>> = const { RefCell::new(None) };
    }
    with_cached_metal_kernel(
        &KERNEL,
        || {
            MetalKernel::new(
                "giga_moe_routed_shared_combine",
                &["experts", "weights", "shared"],
                &["out"],
                metal::ROUTED_SHARED_COMBINE,
                MetalKernelOptions {
                    ensure_row_contiguous: true,
                    ..Default::default()
                },
            )
        },
        |kernel| {
            let mut outputs = unsafe {
                // SAFETY: 2560 threads read one column across all eight expert rows,
                // one weight per row, and one shared value, then write one BF16 output.
                kernel.apply(
                    &[experts, weights, shared],
                    &[MetalKernelOutput {
                        shape: vec![2560],
                        dtype: Dtype::Bfloat16,
                    }],
                    (2560, 1, 1),
                    (128, 1, 1),
                    Default::default(),
                )?
            };
            Ok::<_, Exception>(outputs.remove(0))
        },
    )
}

/// Eight selected routed experts plus GigaChat4's always-active shared expert.
#[derive(Debug, Clone)]
pub struct Moe {
    pub router: Router,
    pub experts: RoutedExperts,
    pub shared_expert: Mlp,
    backend: MoeBackend,
    prefill_warm: Cell<bool>,
    decode_warm: Cell<bool>,
}

fn router_cast_cache_policy(bits: u8, forced: Option<&str>) -> (bool, bool) {
    match forced {
        Some("cache" | "force" | "on") => (true, true),
        Some("repeat") => (false, false),
        _ => (false, matches!(bits, 4 | 6 | 8)),
    }
}

fn router_fused_select_policy(bits: u8, forced: Option<&str>) -> bool {
    match forced {
        Some("on" | "force") => true,
        Some("off" | "repeat") => false,
        _ => matches!(bits, 4 | 6 | 8),
    }
}

fn router_fused_batch_policy(bits: u8, forced: Option<&str>) -> router::FusedBatchMode {
    match forced {
        Some("on" | "force") => router::FusedBatchMode::All,
        Some("off" | "repeat") => router::FusedBatchMode::Off,
        _ if matches!(bits, 4 | 6 | 8) => router::FusedBatchMode::Qualified(bits),
        _ => router::FusedBatchMode::Off,
    }
}

fn router_gemv_policy(bits: u8, forced: Option<&str>) -> bool {
    match forced {
        Some("on" | "force") => true,
        Some("off" | "repeat") => false,
        _ => matches!(bits, 4 | 6 | 8),
    }
}

fn configure_router_cast_cache(router: &mut Router, bits: u8) {
    let forced = std::env::var("GIGA_MOE_ROUTER_CAST").ok();
    let (weight_cache, decode_cache) = router_cast_cache_policy(bits, forced.as_deref());
    router.set_fp32_cast_cache(weight_cache);
    router.set_decode_cast_cache(decode_cache);
    let fused_forced = std::env::var("GIGA_MOE_ROUTER_FUSED").ok();
    let fused_select = router_fused_select_policy(bits, fused_forced.as_deref());
    router.set_fused_select(fused_select);
    let batch_forced = std::env::var("GIGA_MOE_ROUTER_BATCH").ok();
    let fused_batch = if fused_select {
        router_fused_batch_policy(bits, batch_forced.as_deref())
    } else {
        router::FusedBatchMode::Off
    };
    router.set_fused_batch_mode(fused_batch);
    if fused_select {
        router::prewarm_fused_route_select();
    }
    if fused_batch != router::FusedBatchMode::Off {
        router::prewarm_fused_route_select_batch();
    }
    let gemv_forced = std::env::var("GIGA_MOE_ROUTER_GEMV").ok();
    let fused_gemv = fused_select && router_gemv_policy(bits, gemv_forced.as_deref());
    router.set_fused_gemv(fused_gemv);
    if fused_gemv {
        router::prewarm_fused_router_gemv(&router.weight);
    }
    router::prewarm_router_logits(&router.weight);
}

impl Moe {
    pub fn new(mut router: Router, experts: Vec<Mlp>, shared_expert: Mlp) -> Self {
        configure_router_cast_cache(&mut router, shared_expert.gate_proj.bits());
        Self {
            router,
            experts: RoutedExperts::new(experts),
            shared_expert,
            backend: MoeBackend::Legacy,
            prefill_warm: Cell::new(false),
            decode_warm: Cell::new(false),
        }
    }

    pub fn new_grouped(mut router: Router, experts: Vec<Mlp>, shared_expert: Mlp) -> Result<Self> {
        configure_router_cast_cache(&mut router, shared_expert.gate_proj.bits());
        Ok(Self {
            router,
            experts: RoutedExperts::new_grouped(experts)?,
            shared_expert,
            backend: MoeBackend::GatherQmm,
            prefill_warm: Cell::new(false),
            decode_warm: Cell::new(false),
        })
    }

    pub(crate) fn grouped_arrays(&self) -> Vec<Array> {
        self.experts.grouped_arrays()
    }

    /// Executes one `[hidden]` token with the configured expert dispatch path.
    pub fn forward(&self, x: &Array) -> Result<Array> {
        self.forward_eager(x)
    }

    fn forward_eager(&self, x: &Array) -> Result<Array> {
        let profile_call = std::env::var_os("GIGA_PROFILE_MOE")
            .map(|_| MOE_PROFILE_CALL.fetch_add(1, Ordering::Relaxed));
        let total_start = Instant::now();
        let routing = if self.backend == MoeBackend::GatherQmm && router_moe_decode_enabled() {
            self.router.route_fused(x)?
        } else {
            self.router.route(x)?
        };
        let mut phase_start = profile_moe_phase(
            profile_call,
            "routing",
            &[&routing.ids, &routing.weights],
            total_start,
        )?;
        if profile_call.is_none()
            && self.backend == MoeBackend::GatherQmm
            && m1_shared_fused_enabled()
            && m1_shared_fused_eligible(
                &self.experts,
                &self.shared_expert,
                x,
                &routing.ids,
                &routing.weights,
            )
            && m1_shared_fused_policy_enabled_for(self.shared_expert.gate_proj.bits())
        {
            return self.experts.forward_gather_m1_shared_fused(
                x,
                &routing.ids,
                &routing.weights,
                &self.shared_expert.gate_proj,
                &self.shared_expert.up_proj,
                &self.shared_expert.down_proj,
            );
        }
        let mut shared_hidden = None;
        let experts = match self.backend {
            MoeBackend::Legacy => {
                let host_ids = routing
                    .ids
                    .contiguous()?
                    .to_vec_cast::<i32>()
                    .map_err(|error| Exception::from(error.to_string().as_str()))?;
                self.experts.forward_selected(x, &host_ids)?
            }
            MoeBackend::GatherQmm if fused_m1_gate_up_enabled() && x.shape() == [2560] => {
                if shared_m1_slot_enabled() && self.shared_expert.gate_proj.bits() == 8 {
                    let (routed, shared) =
                        self.experts.forward_gather_m1_fused_gate_up_with_shared(
                            x,
                            &routing.ids,
                            &self.shared_expert.gate_proj,
                            &self.shared_expert.up_proj,
                        )?;
                    shared_hidden = Some(shared);
                    routed
                } else {
                    self.experts
                        .forward_gather_m1_fused_gate_up(x, &routing.ids)?
                }
            }
            MoeBackend::GatherQmm => self.experts.forward_gather(x, &routing.ids)?,
        };
        if profile_call.is_none()
            && self.backend == MoeBackend::GatherQmm
            && moe_combine_enabled()
            && q8_shared_metal_enabled()
            && q8_shared_linear_eligible(&self.shared_expert.down_proj, 2560, 768)
            && combine_routed_weights_eligible(&experts, &routing.weights)
        {
            let fused_hidden = match &shared_hidden {
                Some(hidden) if hidden.shape() == [768] && hidden.dtype() == Dtype::Bfloat16 => {
                    Some(hidden.clone())
                }
                None if q8_shared_gate_up_eligible(
                    &self.shared_expert.gate_proj,
                    &self.shared_expert.up_proj,
                    x,
                ) =>
                {
                    Some(shared_q8_gate_up(
                        &self.shared_expert.gate_proj,
                        &self.shared_expert.up_proj,
                        x,
                    )?)
                }
                _ => None,
            };
            if let Some(hidden) = fused_hidden
                && q8_shared_down_combine_eligible(
                    &self.shared_expert.down_proj,
                    &hidden,
                    &experts,
                    &routing.weights,
                )
            {
                return shared_q8_down_combine(
                    &self.shared_expert.down_proj,
                    &hidden,
                    &experts,
                    &routing.weights,
                );
            }
        }
        if profile_call.is_none()
            && self.backend == MoeBackend::GatherQmm
            && moe_combine_enabled()
            && q4_shared_metal_enabled()
            && q4_shared_linear_eligible(&self.shared_expert.down_proj, 2560, 768)
            && combine_routed_weights_eligible(&experts, &routing.weights)
        {
            let fused_hidden = match &shared_hidden {
                Some(hidden) if hidden.shape() == [768] && hidden.dtype() == Dtype::Bfloat16 => {
                    Some(hidden.clone())
                }
                None if q4_shared_gate_up_eligible(
                    &self.shared_expert.gate_proj,
                    &self.shared_expert.up_proj,
                    x,
                ) =>
                {
                    Some(shared_q4_gate_up(
                        &self.shared_expert.gate_proj,
                        &self.shared_expert.up_proj,
                        x,
                    )?)
                }
                _ => None,
            };
            if let Some(hidden) = fused_hidden
                && q4_shared_down_combine_eligible(
                    &self.shared_expert.down_proj,
                    &hidden,
                    &experts,
                    &routing.weights,
                )
            {
                return shared_q4_down_combine(
                    &self.shared_expert.down_proj,
                    &hidden,
                    &experts,
                    &routing.weights,
                );
            }
        }
        if profile_call.is_none() && self.backend == MoeBackend::GatherQmm && moe_combine_enabled()
        {
            let shared = match &shared_hidden {
                Some(hidden) => self.shared_expert.down_proj.forward(hidden)?,
                None => self.shared_expert.forward(x)?,
            };
            if combine_routed_shared_eligible(&experts, &routing.weights, &shared) {
                return combine_routed_shared_metal(&experts, &routing.weights, &shared);
            }
            return combine_routed_shared_eager(&experts, &routing.weights, &shared);
        }
        let experts = experts.as_dtype(Dtype::Float32)?;
        phase_start = profile_moe_phase(profile_call, "grouped_experts", &[&experts], phase_start)?;
        let routed = experts
            .multiply(routing.weights.try_index((.., NewAxis))?)?
            .sum_axis(0, false)?
            .as_dtype(Dtype::Bfloat16)?;
        phase_start = profile_moe_phase(profile_call, "routed_reduction", &[&routed], phase_start)?;
        let shared = match shared_hidden {
            Some(hidden) => self.shared_expert.down_proj.forward(&hidden)?,
            None => self.shared_expert.forward(x)?,
        };
        profile_moe_phase(profile_call, "shared_expert", &[&shared], phase_start)?;
        let output = routed.add(shared)?;
        profile_moe_phase(profile_call, "total", &[&output], total_start)?;
        Ok(output)
    }

    pub fn forward_pair(&self, anchor: &Array, proposal: &Array) -> Result<(Array, Array)> {
        let mode = m2_mode();
        if mode != M2Mode::Off
            && self.backend == MoeBackend::GatherQmm
            && self.decode_warm.get()
            && self.shared_expert.gate_proj.bits() == 8
        {
            let route = |x: &Array| {
                if router_moe_decode_enabled() {
                    self.router.route_fused(x)
                } else {
                    self.router.route(x)
                }
            };
            let anchor_routing = route(anchor)?;
            let proposal_routing = route(proposal)?;
            let ids = ops::stack(
                &[anchor_routing.ids.clone(), proposal_routing.ids.clone()],
                0,
            )?;
            let inputs = ops::stack(&[anchor.clone(), proposal.clone()], 0)?;
            let hidden = if matches!(mode, M2Mode::Full | M2Mode::GateUp) {
                self.experts.gather_m2_hidden(&inputs, &ids)?
            } else {
                let anchor_hidden = self
                    .experts
                    .gather_m1_hidden(anchor, &anchor_routing.ids)?
                    .reshape(&[8, 768])?;
                let proposal_hidden = self
                    .experts
                    .gather_m1_hidden(proposal, &proposal_routing.ids)?
                    .reshape(&[8, 768])?;
                ops::stack(&[anchor_hidden, proposal_hidden], 0)?
            };
            let experts = if matches!(mode, M2Mode::Full | M2Mode::Down) {
                self.experts.forward_gather_m2_down(&hidden, &ids)?
            } else {
                let anchor_experts = self.experts.forward_down(
                    &hidden.try_index(0)?.reshape(&[8, 1, 768])?,
                    &anchor_routing.ids,
                )?;
                let proposal_experts = self.experts.forward_down(
                    &hidden.try_index(1)?.reshape(&[8, 1, 768])?,
                    &proposal_routing.ids,
                )?;
                ops::stack(&[anchor_experts, proposal_experts], 0)?
            }
            .as_dtype(Dtype::Float32)?;
            let combine = |row: i32, x: &Array, routing: &Routing| {
                let routed = experts
                    .try_index(row)?
                    .multiply(routing.weights.try_index((.., NewAxis))?)?
                    .sum_axis(0, false)?
                    .as_dtype(Dtype::Bfloat16)?;
                let shared = self.shared_expert.forward(x)?;
                routed.add(shared)
            };
            return Ok((
                combine(0, anchor, &anchor_routing)?,
                combine(1, proposal, &proposal_routing)?,
            ));
        }
        Ok((self.forward(anchor)?, self.forward(proposal)?))
    }

    /// Executes a `[tokens, hidden]` chunk and returns `[tokens, hidden]` in input order.
    pub fn forward_chunk(&self, x: &Array) -> Result<Array> {
        let profile_call = std::env::var_os("GIGA_PROFILE_MOE")
            .map(|_| MOE_PROFILE_CALL.fetch_add(1, Ordering::Relaxed));
        let total_start = Instant::now();
        let mut phase_start = total_start;
        let warm_prefill = self.prefill_warm.get();
        self.decode_warm.set(warm_prefill);
        let routing = if compiled_prefill_router_enabled() {
            self.router.route_chunk_compiled(x)?
        } else {
            self.router.route_chunk_regime(x, warm_prefill)?
        };
        phase_start = profile_moe_phase(
            profile_call,
            "routing",
            &[&routing.ids, &routing.weights],
            phase_start,
        )?;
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
        phase_start = profile_moe_phase(profile_call, "grouped_experts", &[&experts], phase_start)?;
        let routed = match restore {
            Some(restore) => reduce_sorted_experts(&experts, &restore, &routing.weights, tokens)?,
            None => experts
                .as_dtype(Dtype::Float32)?
                .multiply(routing.weights.try_index((.., .., NewAxis))?)?
                .sum_axis(1, false)?
                .as_dtype(Dtype::Bfloat16)?,
        };
        phase_start = profile_moe_phase(profile_call, "routed_reduction", &[&routed], phase_start)?;
        let shared = self.shared_expert.forward(x)?;
        profile_moe_phase(profile_call, "shared_expert", &[&shared], phase_start)?;
        let output = routed.add(shared)?;
        profile_moe_phase(profile_call, "total", &[&output], total_start)?;
        self.prefill_warm.set(true);
        Ok(output)
    }
}

#[cfg(test)]
mod tests;
