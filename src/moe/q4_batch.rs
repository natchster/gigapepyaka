use std::cell::RefCell;

use mlx_rs::{
    Array, Dtype,
    error::{Exception, Result},
    fast::{self, MetalKernel, MetalKernelOptions, MetalKernelOutput, TemplateArg},
};

use super::{GroupedLinear, expert_offsets, metal};

pub(super) fn enabled(tokens: i32) -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var("GIGA_MOE_Q4_BATCH").as_deref() == Ok("on"))
        && matches!(tokens, 128 | 512)
}

fn offsets_and_validate(
    x: &Array,
    ids: &Array,
    projections: &[&GroupedLinear],
    outputs: i32,
) -> Result<Array> {
    let rows = ids.shape()[0];
    let inputs = x.shape().last().copied().unwrap_or(0);
    let experts = projections[0].weight.shape()[0];
    if x.ndim() != 3
        || x.shape() != [rows, 1, inputs]
        || x.dtype() != Dtype::Bfloat16
        || ids.ndim() != 1
        || ids.dtype() != Dtype::Uint32
        || rows == 0
        || inputs == 0
        || inputs % 64 != 0
        || outputs == 0
        || outputs % 8 != 0
    {
        return Err(Exception::custom(
            "Q4 batch requires sorted BF16 rows and aligned affine shapes",
        ));
    }
    for projection in projections {
        if projection.bits != 4
            || projection.weight.shape() != [experts, outputs, inputs / 8]
            || projection.scales.shape() != [experts, outputs, inputs / 64]
            || projection.biases.shape() != projection.scales.shape()
            || projection.weight.dtype() != Dtype::Uint32
            || projection.scales.dtype() != Dtype::Bfloat16
            || projection.biases.dtype() != Dtype::Bfloat16
        {
            return Err(Exception::custom(
                "Q4 batch requires matching expert-major affine Q4/group64 BF16 projections",
            ));
        }
    }
    expert_offsets(ids, experts)
}

fn tiles(rows: i32, experts: i32) -> i32 {
    std::cmp::min(rows, (rows + 7) / 8 + experts - 1)
}

pub(super) fn gate_up(
    gate: &GroupedLinear,
    up: &GroupedLinear,
    x: &Array,
    ids: &Array,
) -> Result<Array> {
    let rows = ids.shape()[0];
    let inputs = x.shape()[2];
    let outputs = gate.weight.shape()[1];
    let experts = gate.weight.shape()[0];
    let offsets = offsets_and_validate(x, ids, &[gate, up], outputs)?;
    thread_local! {
        static KERNEL: RefCell<Option<MetalKernel>> = const { RefCell::new(None) };
    }
    KERNEL.with(|cached| {
        let mut cached = cached.borrow_mut();
        if cached.is_none() {
            *cached = Some(MetalKernel::new(
                "giga_moe_q4_batch_gate_up",
                &[
                    "x",
                    "gate_w",
                    "gate_scales",
                    "gate_biases",
                    "up_w",
                    "up_scales",
                    "up_biases",
                    "offsets",
                ],
                &["hidden"],
                metal::Q4_BATCH_GATE_UP,
                MetalKernelOptions {
                    header: metal::Q4_BATCH_COMMON.to_string(),
                    ensure_row_contiguous: true,
                    ..Default::default()
                },
            )?);
        }
        let mut output = unsafe {
            // SAFETY: offset-scheduled tiles cover every sorted row exactly once. Invalid rows use
            // the last valid slot only for compute and are masked before writing; all affine reads
            // are bounded by the validated expert-major shapes.
            cached.as_ref().unwrap().apply(
                &[
                    x,
                    &gate.weight,
                    &gate.scales,
                    &gate.biases,
                    &up.weight,
                    &up.scales,
                    &up.biases,
                    &offsets,
                ],
                &[MetalKernelOutput {
                    shape: vec![rows, 1, outputs],
                    dtype: Dtype::Bfloat16,
                }],
                (256 * (outputs / 8), tiles(rows, experts), 1),
                (256, 1, 1),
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
        Ok(output.remove(0))
    })
}

pub(super) fn down(projection: &GroupedLinear, hidden: &Array, ids: &Array) -> Result<Array> {
    let rows = ids.shape()[0];
    let inputs = hidden.shape()[2];
    let outputs = projection.weight.shape()[1];
    let experts = projection.weight.shape()[0];
    let offsets = offsets_and_validate(hidden, ids, &[projection], outputs)?;
    thread_local! {
        static KERNEL: RefCell<Option<MetalKernel>> = const { RefCell::new(None) };
    }
    KERNEL.with(|cached| {
        let mut cached = cached.borrow_mut();
        if cached.is_none() {
            *cached = Some(MetalKernel::new(
                "giga_moe_q4_batch_down",
                &["hidden", "w", "scales", "biases", "offsets"],
                &["out"],
                metal::Q4_BATCH_DOWN,
                MetalKernelOptions {
                    header: metal::Q4_BATCH_COMMON.to_string(),
                    ensure_row_contiguous: true,
                    ..Default::default()
                },
            )?);
        }
        let mut output = unsafe {
            // SAFETY: offset-scheduled tiles cover every sorted row exactly once. Small tiles keep
            // each lane's row range within the eight-row block, and MMA tiles mask invalid slots.
            cached.as_ref().unwrap().apply(
                &[
                    hidden,
                    &projection.weight,
                    &projection.scales,
                    &projection.biases,
                    &offsets,
                ],
                &[MetalKernelOutput {
                    shape: vec![rows, 1, outputs],
                    dtype: Dtype::Bfloat16,
                }],
                (32 * (outputs / 8), tiles(rows, experts), 1),
                (32, 1, 1),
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
        Ok(output.remove(0))
    })
}
