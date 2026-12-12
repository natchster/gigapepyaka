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
    Array, Device, Dtype, Stream,
    error::{Exception, Result},
    fast::{self, MetalKernel, MetalKernelOptions, MetalKernelOutput, TemplateArg},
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

    fn pack_gate_up(experts: &[Mlp]) -> Result<(Self, Self, Self)> {
        let gate = Self::pack(experts, |expert| &expert.gate_proj)?;
        let up = Self::pack(experts, |expert| &expert.up_proj)?;
        if gate.weight.shape() != up.weight.shape()
            || gate.scales.shape() != up.scales.shape()
            || gate.biases.shape() != up.biases.shape()
        {
            return Err(Exception::custom(
                "decode gate/up packing requires matching affine shapes",
            ));
        }
        let outputs = gate.weight.shape()[1];
        let packed = Self {
            weight: ops::concatenate(&[&gate.weight, &up.weight], 1)?,
            scales: ops::concatenate(&[&gate.scales, &up.scales], 1)?,
            biases: ops::concatenate(&[&gate.biases, &up.biases], 1)?,
            bits: gate.bits,
        };
        if !batch_weight_eval_enabled() {
            transforms::eval([&packed.weight, &packed.scales, &packed.biases])?;
        }
        let view = |array: &Array, range: std::ops::Range<i32>| array.try_index((.., range, ..));
        let gate = Self {
            weight: view(&packed.weight, 0..outputs)?,
            scales: view(&packed.scales, 0..outputs)?,
            biases: view(&packed.biases, 0..outputs)?,
            bits: packed.bits,
        };
        let up = Self {
            weight: view(&packed.weight, outputs..2 * outputs)?,
            scales: view(&packed.scales, outputs..2 * outputs)?,
            biases: view(&packed.biases, outputs..2 * outputs)?,
            bits: packed.bits,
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
        if self.bits != 8 {
            return self.gather_mlx(x, ids, lhs_indices, sorted);
        }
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
        self.gather_offset_down_with_tile_rows(x, ids, offset_down_tile_rows())
    }

    fn gather_offset_down_with_tile_rows(
        &self,
        x: &Array,
        ids: &Array,
        tile_rows: i32,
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
        let offsets = expert_offsets(ids, experts)?;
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

    fn gather_offset_ordered(&self, x: &Array, ids: &Array, order: &Array) -> Result<Array> {
        let rows = ids.shape()[0];
        let tokens = x.shape().first().copied().unwrap_or(0);
        let experts = self.weight.shape()[0];
        let outputs = self.weight.shape()[1];
        let inputs = x.shape().last().copied().unwrap_or(0);
        if x.ndim() != 3
            || x.shape()[1] != 1
            || tokens * EXPERTS_PER_TOKEN as i32 != rows
            || x.dtype() != Dtype::Bfloat16
            || ids.ndim() != 1
            || ids.dtype() != Dtype::Uint32
            || order.shape() != [rows]
            || order.dtype() != Dtype::Uint32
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
                "ordered offset projection requires original BF16 token rows and a u32 route permutation",
            ));
        }
        let offsets = expert_offsets(ids, experts)?;
        let kernel = MetalKernel::new(
            "giga_moe_offset_ordered_bm16",
            &["x", "w", "scales", "biases", "offsets", "order"],
            &["out"],
            metal::OFFSET_DOWN_ORDERED_BM16,
            MetalKernelOptions {
                ensure_row_contiguous: true,
                ..Default::default()
            },
        )?;
        let tiles = std::cmp::min(rows, (rows + 15) / 16 + experts - 1);
        let mut outputs = unsafe {
            // SAFETY: order is the route permutation, source rows are clamped before lookup, and
            // each tile writes disjoint sorted outputs with the unchanged offset-BM16 arithmetic.
            kernel.apply(
                &[x, &self.weight, &self.scales, &self.biases, &offsets, order],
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
                bits: Some(i32::from(self.bits)),
                transpose: true,
                lhs_indices,
                rhs_indices: Some(ids),
                sorted_indices: sorted,
            },
        )?)
    }

    fn m1_fused_gate_up(gate: &Self, up: &Self, x: &Array, ids: &Array) -> Result<Array> {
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
        thread_local! {
            static KERNEL: RefCell<Option<MetalKernel>> = const { RefCell::new(None) };
        }
        KERNEL.with(|cached| {
            let mut cached = cached.borrow_mut();
            if cached.is_none() {
                *cached = Some(MetalKernel::new(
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
                )?);
            }
            let mut outputs = unsafe {
                // SAFETY: every block covers two gate/up rows and writes only its selected expert rows.
                cached.as_ref().unwrap().apply(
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
                    (32, 3072, 1),
                    (32, 2, 1),
                    fast::MetalKernelApplyOptions {
                        template_args: vec![("BITS".into(), TemplateArg::Int(i32::from(bits)))],
                        ..Default::default()
                    },
                )?
            };
            Ok(outputs.remove(0))
        })
    }

    fn m1_fused_down(
        &self,
        hidden: &Array,
        ids: &Array,
        route_weights: &Array,
    ) -> Result<(Array, Array)> {
        let bits = self.bits;
        assert_eq!(self.weight.shape(), [192, 2560, 768 * i32::from(bits) / 32]);
        assert_eq!(self.scales.shape(), [192, 2560, 12]);
        assert_eq!(self.biases.shape(), [192, 2560, 12]);
        assert_eq!(self.weight.dtype(), Dtype::Uint32);
        assert_eq!(self.scales.dtype(), Dtype::Bfloat16);
        assert_eq!(self.biases.dtype(), Dtype::Bfloat16);
        assert_eq!(hidden.shape(), [8, 768]);
        assert_eq!(hidden.dtype(), Dtype::Bfloat16);
        assert_eq!(ids.shape(), [8]);
        assert_eq!(ids.dtype(), Dtype::Uint32);
        assert_eq!(route_weights.shape(), [8]);
        assert_eq!(route_weights.dtype(), Dtype::Float32);
        let kernel = MetalKernel::new(
            "giga_moe_m1_down_affine_combine",
            &["hidden", "w", "scales", "biases", "ids", "route_weights"],
            &["out", "rows"],
            metal::M1_DOWN_Q8_COMBINE,
            MetalKernelOptions {
                ensure_row_contiguous: true,
                ..Default::default()
            },
        )?;
        let mut outputs = unsafe {
            // SAFETY: each group computes two output rows for eight experts and one disjoint combine row.
            kernel.apply(
                &[
                    hidden,
                    &self.weight,
                    &self.scales,
                    &self.biases,
                    ids,
                    route_weights,
                ],
                &[
                    MetalKernelOutput {
                        shape: vec![2560],
                        dtype: Dtype::Bfloat16,
                    },
                    MetalKernelOutput {
                        shape: vec![8, 2560],
                        dtype: Dtype::Bfloat16,
                    },
                ],
                (32, 10240, 1),
                (32, 8, 1),
                fast::MetalKernelApplyOptions {
                    template_args: vec![("BITS".into(), TemplateArg::Int(i32::from(bits)))],
                    ..Default::default()
                },
            )?
        };
        let rows = outputs.remove(1);
        let routed = outputs.remove(0);
        Ok((routed, rows))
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
            metal::SORTED_Q8_GATE_UP_SWIGLU_BN64,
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
            metal::SORTED_Q8_WHOLE_EXPERT_BN64,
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
            metal::M1_DOWN_COMBINE,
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
                bits: Some(i32::from(self.bits)),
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

fn offset_down_tile_rows() -> i32 {
    static TILE_ROWS: std::sync::OnceLock<i32> = std::sync::OnceLock::new();
    *TILE_ROWS.get_or_init(|| match std::env::var("GIGA_MOE_Q8_OFFSET_BM").as_deref() {
        Ok("8") => 8,
        Ok("24") => 24,
        Ok("32") => 32,
        _ => 16,
    })
}

fn ordered_offset_enabled(tokens: i32, warm_prefill: bool) -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var("GIGA_MOE_Q8_ORDERED").as_deref() == Ok("on"))
        && warm_prefill
        && tokens == 2048
}

fn stock_offset_tile_rows(tokens: i32, warm_prefill: bool) -> i32 {
    static OVERRIDE: std::sync::OnceLock<Option<i32>> = std::sync::OnceLock::new();
    let override_rows =
        *OVERRIDE.get_or_init(|| match std::env::var("GIGA_MOE_Q8_OFFSET_BM").as_deref() {
            Ok("8") => Some(8),
            Ok("16") => Some(16),
            Ok("24") => Some(24),
            Ok("32") => Some(32),
            _ => None,
        });
    override_rows.unwrap_or(if warm_prefill && tokens == 2048 {
        24
    } else {
        16
    })
}

fn stock_offset_down_enabled(rows: i32, warm_prefill: bool) -> bool {
    offset_down_enabled(rows) || (warm_prefill && rows == 4096)
}

fn q4_offset_all_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var("GIGA_MOE_Q4_OFFSETS").as_deref() == Ok("all"))
}

fn q6_offset_all_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var("GIGA_MOE_Q6_OFFSETS").as_deref() == Ok("all"))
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
        bits: 8,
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

    fn forward_gather_m1_fused_gate_up(&self, x: &Array, ids: &Array) -> Result<Array> {
        if !matches!(self.gate_proj.bits, 6 | 8) {
            return self.forward_gather(x, ids);
        }
        let hidden = GroupedLinear::m1_fused_gate_up(&self.gate_proj, &self.up_proj, x, ids)?
            .reshape(&[EXPERTS_PER_TOKEN as i32, 1, -1])?;
        self.down_proj
            .gather(&hidden, ids, None, false)?
            .reshape(&[EXPERTS_PER_TOKEN as i32, -1])
    }

    fn forward_m1_two_launch(&self, x: &Array, routing: &Routing) -> Result<Array> {
        if !matches!(self.gate_proj.bits, 6 | 8) {
            return self.forward_gather(x, &routing.ids);
        }
        let hidden =
            GroupedLinear::m1_fused_gate_up(&self.gate_proj, &self.up_proj, x, &routing.ids)?;
        self.down_proj
            .m1_fused_down(&hidden, &routing.ids, &routing.weights)
            .map(|(routed, _)| routed)
    }

    fn forward_gather_occupancy(&self, x: &Array, routing: &Routing) -> Result<Array> {
        if self.gate_proj.bits != 8 {
            return self.forward_gather(x, &routing.ids);
        }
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
        let q6_cold_rhs = self.gate_proj.bits == 6 && x.shape()[0] == 2048 && !warm_prefill;
        self.forward_gather_chunk_ordered(
            x,
            ids,
            sorted,
            gather_rhs_enabled(x.shape()[0], warm_prefill)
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
        let q4_offset_all = self.gate_proj.bits == 4
            && (tokens == 512
                || (matches!(tokens, 1024 | 2048) && !warm_prefill)
                || q4_offset_all_enabled());
        let q6_offset_all = self.gate_proj.bits == 6
            && ((tokens == 2048 && !warm_prefill) || q6_offset_all_enabled());
        let q6_cold_rhs = self.gate_proj.bits == 6 && tokens == 2048 && !warm_prefill;
        let stock_rhs = sorted
            && gather_rhs
            && (prefer_stock_rhs(tokens, warm_prefill)
                || q6_cold_rhs
                || (tokens == 2048 && (q4_offset_all || q6_offset_all)));
        let input = x.reshape(&[tokens, 1, -1])?;
        let ids = ids.reshape(&[slots])?;
        let token_indices = Array::arange::<_, u32>(None, tokens, None)?;
        let token_indices = Array::repeat::<u32>(&token_indices, EXPERTS_PER_TOKEN as i32)?;
        let (ids, lhs_indices, restore, route_order) = if sorted {
            let order = ops::argsort_axis(&ids, 0)?;
            (
                ids.take_axis(&order, 0)?,
                token_indices.take_axis(&order, 0)?,
                Some(inverse_permutation(&order)?),
                Some(order),
            )
        } else {
            (ids, token_indices, None, None)
        };
        if sorted && self.gate_proj.bits == 4 && (tokens == 128 || q4_batch::enabled(tokens)) {
            let gathered = input.take_axis(&lhs_indices, 0)?;
            let hidden = q4_batch::gate_up(&self.gate_proj, &self.up_proj, &gathered, &ids)?;
            let output = q4_batch::down(&self.down_proj, &hidden, &ids)?.reshape(&[slots, -1])?;
            return Ok((output, restore));
        }
        if sorted && q8 && !stock_rhs {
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
        let fused_hidden = if sorted && q8 && !stock_rhs {
            self.gate_proj
                .gather_tiled_swiglu(&self.up_proj, &input, &ids, Some(&lhs_indices))?
        } else {
            None
        };
        let hidden = match fused_hidden {
            Some(hidden) => hidden,
            None => {
                let paired = if sorted && q8 && !stock_rhs {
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
                    None if gather_rhs
                        && sorted
                        && q8
                        && stock_rhs
                        && stock_offset_all_enabled(tokens, warm_prefill)
                        && ordered_offset_enabled(tokens, warm_prefill) =>
                    {
                        let order = route_order.as_ref().expect("sorted route permutation");
                        (
                            self.gate_proj.gather_offset_ordered(&input, &ids, order)?,
                            self.up_proj.gather_offset_ordered(&input, &ids, order)?,
                        )
                    }
                    None if gather_rhs && sorted => {
                        let gathered = input.take_axis(&lhs_indices, 0)?;
                        let (gate, up) = if stock_rhs
                            && ((q8 && stock_offset_all_enabled(tokens, warm_prefill))
                                || q4_offset_all
                                || q6_offset_all)
                        {
                            let tile_rows = stock_offset_tile_rows(tokens, warm_prefill);
                            (
                                self.gate_proj.gather_offset_down_with_tile_rows(
                                    &gathered, &ids, tile_rows,
                                )?,
                                self.up_proj.gather_offset_down_with_tile_rows(
                                    &gathered, &ids, tile_rows,
                                )?,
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
            && ((q8
                && (stock_offset_down_enabled(ids.shape()[0], warm_prefill)
                    || stock_offset_all_enabled(tokens, warm_prefill)))
                || q4_offset_all
                || q6_offset_all)
        {
            self.down_proj.gather_offset_down_with_tile_rows(
                &hidden,
                &ids,
                stock_offset_tile_rows(tokens, warm_prefill),
            )?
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

    fn forward_gather_m1_fused_gate_up(&self, x: &Array, ids: &Array) -> Result<Array> {
        match &self.storage {
            ExpertStorage::Separate(_) => Err(Exception::custom(
                "fused M=1 gate/up dispatch requires grouped routed experts",
            )),
            ExpertStorage::Grouped(experts) => experts.forward_gather_m1_fused_gate_up(x, ids),
        }
    }

    fn forward_m1_two_launch(&self, x: &Array, routing: &Routing) -> Result<Array> {
        match &self.storage {
            ExpertStorage::Separate(_) => Err(Exception::custom(
                "two-launch M=1 dispatch requires grouped routed experts",
            )),
            ExpertStorage::Grouped(experts) => experts.forward_m1_two_launch(x, routing),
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
        bits: 8,
    };
    let experts = GroupedExperts {
        gate_proj: grouped(3),
        up_proj: grouped(6),
        gate_up_proj: None,
        down_proj: grouped(9),
        zero_index: args[12].clone(),
    };
    let shared = |offset: usize| Linear::Affine {
        weight: args[offset].clone(),
        scales: args[offset + 1].clone(),
        biases: args[offset + 2].clone(),
        bits: 8,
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

fn two_launch_m1_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var("GIGA_MOE_GATE_UP").as_deref() == Ok("two-launch"))
}

fn fused_m1_gate_up_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        !matches!(
            std::env::var("GIGA_MOE_GATE_UP").as_deref(),
            Ok("off" | "two-launch")
        )
    })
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
    decode_warm: Cell<bool>,
}

impl Moe {
    pub fn new(mut router: Router, experts: Vec<Mlp>, shared_expert: Mlp) -> Self {
        router.set_fp32_cast_cache(shared_expert.gate_proj.bits() == 6);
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
        router.set_fp32_cast_cache(shared_expert.gate_proj.bits() == 6);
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
        if self.backend == MoeBackend::GatherQmm
            && two_launch_m1_enabled()
            && self.decode_warm.get()
            && x.shape() == [2560]
        {
            let routed = self.experts.forward_m1_two_launch(x, &routing)?;
            return routed.add(self.shared_expert.forward(x)?);
        }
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
            MoeBackend::GatherQmm
                if fused_m1_gate_up_enabled() && self.decode_warm.get() && x.shape() == [2560] =>
            {
                self.experts
                    .forward_gather_m1_fused_gate_up(x, &routing.ids)?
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
        if [&experts.gate_proj, &experts.up_proj, &experts.down_proj]
            .into_iter()
            .any(|projection| projection.bits != 8)
        {
            return Ok(None);
        }
        if [
            &self.shared_expert.gate_proj,
            &self.shared_expert.up_proj,
            &self.shared_expert.down_proj,
        ]
        .into_iter()
        .any(|linear| !matches!(linear, Linear::Affine { .. }))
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
            let Linear::Affine {
                weight,
                scales,
                biases,
                bits: 8,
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
        let profile_call = std::env::var_os("GIGA_PROFILE_MOE")
            .map(|_| MOE_PROFILE_CALL.fetch_add(1, Ordering::Relaxed));
        let total_start = Instant::now();
        let mut phase_start = total_start;
        let (shared, _shared_stream) = if async_shared {
            let stream = Stream::new_with_device(&Device::gpu());
            let shared = with_stream(&stream, || self.shared_expert.forward(x))?;
            transforms::async_eval([&shared])?;
            (Some(shared), Some(stream))
        } else {
            (None, None)
        };
        let warm_prefill = self.prefill_warm.get();
        self.decode_warm.set(warm_prefill);
        let routing = if compiled_prefill_router_enabled() {
            self.router.route_chunk_compiled(x)?
        } else {
            self.router.route_chunk(x)?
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
        let shared = match shared {
            Some(shared) => shared,
            None => self.shared_expert.forward(x)?,
        };
        profile_moe_phase(profile_call, "shared_expert", &[&shared], phase_start)?;
        let output = routed.add(shared)?;
        profile_moe_phase(profile_call, "total", &[&output], total_start)?;
        self.prefill_warm.set(true);
        Ok(output)
    }
}

#[cfg(test)]
mod tests;
