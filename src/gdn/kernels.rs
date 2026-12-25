use mlx_rs::{
    Array, Dtype,
    error::Result,
    fast::{self, MetalKernel, MetalKernelOptions, MetalKernelOutput, TemplateArg},
};

use super::{GDN_CONV_KERNEL_SIZE, GatedDeltaNetShape, metal};

pub(super) fn metal_gated_output_norm(
    out: &Array,
    z: &Array,
    norm_weight: &Array,
    shape: &GatedDeltaNetShape,
) -> Result<Array> {
    let tokens = out.shape()[0];
    assert_eq!(out.shape(), [tokens, shape.num_value_heads, shape.head_dim]);
    assert_eq!(out.dtype(), Dtype::Float32);
    assert_eq!(z.dtype(), Dtype::Bfloat16);
    assert_eq!(norm_weight.dtype(), Dtype::Bfloat16);
    assert_eq!(norm_weight.shape(), [shape.head_dim]);
    let out = out.contiguous()?;
    let rows = tokens * shape.num_value_heads;
    thread_local! {
        static KERNEL: std::cell::RefCell<Option<MetalKernel>> =
            const { std::cell::RefCell::new(None) };
    }
    KERNEL.with(|cached| {
        let mut cached = cached.borrow_mut();
        if cached.is_none() {
            *cached = Some(MetalKernel::new(
                "giga_gdn_output_norm_gate",
                &["out_in", "z", "weight"],
                &["gated"],
                metal::OUTPUT_NORM,
                MetalKernelOptions {
                    ensure_row_contiguous: false,
                    ..Default::default()
                },
            )?);
        }
        let mut outputs = unsafe {
            // SAFETY: each 32-lane group owns one token/head row and writes four disjoint BF16 values
            // per lane. Z uses its actual strides, and all input/output indices stay in their shapes.
            cached.as_ref().unwrap().apply(
                &[&out, z, norm_weight],
                &[MetalKernelOutput {
                    shape: vec![tokens, shape.value_size()],
                    dtype: Dtype::Bfloat16,
                }],
                (rows * 32, 1, 1),
                (32, 1, 1),
                fast::MetalKernelApplyOptions {
                    template_args: vec![
                        ("D".into(), TemplateArg::Int(shape.head_dim)),
                        ("R".into(), TemplateArg::Int(shape.head_repeat())),
                        ("HV".into(), TemplateArg::Int(shape.num_value_heads)),
                    ],
                    ..Default::default()
                },
            )?
        };
        Ok(outputs.remove(0))
    })
}

pub(super) struct FusedDecodeHead {
    pub(super) gated: Array,
    pub(super) convolution_history: Array,
    pub(super) recurrent_state: Array,
}

#[allow(clippy::too_many_arguments)]
pub(super) fn fused_decode_head(
    qkvz: &Array,
    history: &Array,
    conv1d_weight: &Array,
    ba: &Array,
    a_log: &Array,
    dt_bias: &Array,
    norm_weight: &Array,
    recurrent_state: &Array,
) -> Result<FusedDecodeHead> {
    assert_eq!(qkvz.shape(), [12288]);
    assert_eq!(qkvz.dtype(), Dtype::Bfloat16);
    assert_eq!(history.shape(), [3, 8192]);
    assert_eq!(history.dtype(), Dtype::Bfloat16);
    assert_eq!(conv1d_weight.shape(), [8192, 1, 4]);
    assert_eq!(conv1d_weight.dtype(), Dtype::Bfloat16);
    assert_eq!(ba.shape(), [64]);
    assert_eq!(ba.dtype(), Dtype::Bfloat16);
    assert_eq!(a_log.shape(), [32]);
    assert_eq!(a_log.dtype(), Dtype::Bfloat16);
    assert_eq!(dt_bias.shape(), [32]);
    assert_eq!(dt_bias.dtype(), Dtype::Bfloat16);
    assert_eq!(norm_weight.shape(), [128]);
    assert_eq!(norm_weight.dtype(), Dtype::Bfloat16);
    assert_eq!(recurrent_state.shape(), [32, 128, 128]);
    assert_eq!(recurrent_state.dtype(), Dtype::Float32);
    thread_local! {
        static KERNEL: std::cell::RefCell<Option<MetalKernel>> =
            const { std::cell::RefCell::new(None) };
    }
    KERNEL.with(|cached| {
        let mut cached = cached.borrow_mut();
        if cached.is_none() {
            *cached = Some(MetalKernel::new(
                "giga_gdn_decode_head",
                &[
                    "qkvz",
                    "history_in",
                    "weight",
                    "ba",
                    "a_log",
                    "dt_bias",
                    "norm_weight",
                    "state_in",
                ],
                &["history_out", "state_out", "gated"],
                metal::DECODE_HEAD,
                MetalKernelOptions {
                    ensure_row_contiguous: true,
                    ..Default::default()
                },
            )?);
        }
        let mut outputs = unsafe {
            // SAFETY: each value-head threadgroup owns its disjoint history channels,
            // recurrent-state rows, and gated output row; Q/K history channels are written
            // only by the first repeat threadgroup.
            cached.as_ref().unwrap().apply(
                &[
                    qkvz,
                    history,
                    conv1d_weight,
                    ba,
                    a_log,
                    dt_bias,
                    norm_weight,
                    recurrent_state,
                ],
                &[
                    MetalKernelOutput {
                        shape: vec![3, 8192],
                        dtype: Dtype::Bfloat16,
                    },
                    MetalKernelOutput {
                        shape: vec![32, 128, 128],
                        dtype: Dtype::Float32,
                    },
                    MetalKernelOutput {
                        shape: vec![4096],
                        dtype: Dtype::Bfloat16,
                    },
                ],
                (32 * 256, 1, 1),
                (256, 1, 1),
                Default::default(),
            )?
        };
        let gated = outputs.remove(2);
        let recurrent_state = outputs.remove(1);
        let convolution_history = outputs.remove(0);
        Ok(FusedDecodeHead {
            gated,
            convolution_history,
            recurrent_state,
        })
    })
}

pub(super) fn direct_convolution_step(
    history: &Array,
    mixed: &Array,
    conv1d_weight: &Array,
) -> Result<(Array, Array)> {
    let channels = mixed.shape()[0];
    assert_eq!(history.shape(), [GDN_CONV_KERNEL_SIZE - 1, channels]);
    assert_eq!(mixed.dtype(), Dtype::Bfloat16);
    assert_eq!(history.dtype(), Dtype::Bfloat16);
    assert_eq!(conv1d_weight.shape(), [channels, 1, GDN_CONV_KERNEL_SIZE]);
    assert_eq!(conv1d_weight.dtype(), Dtype::Bfloat16);
    let kernel = MetalKernel::new(
        "giga_gdn_direct_convolution_step",
        &["history_in", "mixed", "weight"],
        &["conv", "history_out"],
        metal::DIRECT_CONVOLUTION_STEP,
        MetalKernelOptions {
            ensure_row_contiguous: true,
            ..Default::default()
        },
    )?;
    let mut outputs = unsafe {
        // SAFETY: each channel owns one convolution result and three disjoint history elements.
        kernel.apply(
            &[history, mixed, conv1d_weight],
            &[
                MetalKernelOutput {
                    shape: vec![channels],
                    dtype: Dtype::Bfloat16,
                },
                MetalKernelOutput {
                    shape: vec![GDN_CONV_KERNEL_SIZE - 1, channels],
                    dtype: Dtype::Bfloat16,
                },
            ],
            (channels, 1, 1),
            (channels.min(32), 1, 1),
            Default::default(),
        )?
    };
    let history = outputs.remove(1);
    let conv = outputs.remove(0);
    Ok((conv, history))
}

pub(super) fn direct_convolution_chunk_impl(
    history: &Array,
    mixed: &Array,
    conv1d_weight: &Array,
    vectorized: bool,
) -> Result<(Array, Array)> {
    let tokens = mixed.shape()[0];
    let channels = mixed.shape()[1];
    assert!(tokens > 0);
    assert_eq!(history.shape(), [GDN_CONV_KERNEL_SIZE - 1, channels]);
    assert_eq!(mixed.dtype(), Dtype::Bfloat16);
    assert_eq!(history.dtype(), Dtype::Bfloat16);
    assert_eq!(conv1d_weight.shape(), [channels, 1, GDN_CONV_KERNEL_SIZE]);
    assert_eq!(conv1d_weight.dtype(), Dtype::Bfloat16);
    let vectorized = vectorized && channels % 4 == 0;
    let channel_groups = if vectorized { channels / 4 } else { channels };
    let kernel = MetalKernel::new(
        if vectorized {
            "giga_gdn_direct_convolution_chunk_vec4"
        } else {
            "giga_gdn_direct_convolution_chunk"
        },
        &["history_in", "mixed", "weight"],
        &["conv", "history_out"],
        if vectorized {
            metal::DIRECT_CONVOLUTION_CHUNK_VEC4
        } else {
            metal::DIRECT_CONVOLUTION_CHUNK
        },
        MetalKernelOptions {
            ensure_row_contiguous: true,
            ..Default::default()
        },
    )?;
    let mut outputs = unsafe {
        // SAFETY: output elements are disjoint; only the last token writes each history element.
        kernel.apply(
            &[history, mixed, conv1d_weight],
            &[
                MetalKernelOutput {
                    shape: vec![tokens, channels],
                    dtype: Dtype::Bfloat16,
                },
                MetalKernelOutput {
                    shape: vec![GDN_CONV_KERNEL_SIZE - 1, channels],
                    dtype: Dtype::Bfloat16,
                },
            ],
            (channel_groups, tokens, 1),
            (channel_groups.min(32), 1, 1),
            Default::default(),
        )?
    };
    let history = outputs.remove(1);
    let conv = outputs.remove(0);
    Ok((conv, history))
}

pub(super) fn direct_convolution_chunk_qkvz(
    history: &Array,
    qkvz: &Array,
    conv1d_weight: &Array,
    shape: &GatedDeltaNetShape,
) -> Result<(Array, Array)> {
    let vectorized = shape.mixed_size() % 4 == 0
        && shape.qkvz_size() % 4 == 0
        && shape.head_dim % 4 == 0
        && (shape.head_dim * shape.head_repeat()) % 4 == 0;
    direct_convolution_chunk_qkvz_impl(history, qkvz, conv1d_weight, shape, vectorized)
}

pub(super) fn direct_convolution_chunk_qkvz_impl(
    history: &Array,
    qkvz: &Array,
    conv1d_weight: &Array,
    shape: &GatedDeltaNetShape,
    vectorized: bool,
) -> Result<(Array, Array)> {
    let tokens = qkvz.shape()[0];
    let channels = shape.mixed_size();
    assert!(tokens > 0);
    assert_eq!(qkvz.shape(), [tokens, shape.qkvz_size()]);
    assert_eq!(history.shape(), [GDN_CONV_KERNEL_SIZE - 1, channels]);
    assert_eq!(qkvz.dtype(), Dtype::Bfloat16);
    assert_eq!(history.dtype(), Dtype::Bfloat16);
    assert_eq!(conv1d_weight.shape(), [channels, 1, GDN_CONV_KERNEL_SIZE]);
    assert_eq!(conv1d_weight.dtype(), Dtype::Bfloat16);
    let vectorized = vectorized
        && channels % 4 == 0
        && shape.qkvz_size() % 4 == 0
        && shape.head_dim % 4 == 0
        && (shape.head_dim * shape.head_repeat()) % 4 == 0;
    let channel_groups = if vectorized { channels / 4 } else { channels };
    let kernel = MetalKernel::new(
        if vectorized {
            "giga_gdn_direct_convolution_chunk_qkvz_vec4"
        } else {
            "giga_gdn_direct_convolution_chunk_qkvz"
        },
        &["history_in", "qkvz", "weight"],
        &["conv", "history_out"],
        if vectorized {
            metal::DIRECT_CONVOLUTION_CHUNK_QKVZ_VEC4
        } else {
            metal::DIRECT_CONVOLUTION_CHUNK_QKVZ
        },
        MetalKernelOptions {
            ensure_row_contiguous: true,
            ..Default::default()
        },
    )?;
    let mut outputs = unsafe {
        // SAFETY: output elements are disjoint; only the last token writes each history element.
        kernel.apply(
            &[history, qkvz, conv1d_weight],
            &[
                MetalKernelOutput {
                    shape: vec![tokens, channels],
                    dtype: Dtype::Bfloat16,
                },
                MetalKernelOutput {
                    shape: vec![GDN_CONV_KERNEL_SIZE - 1, channels],
                    dtype: Dtype::Bfloat16,
                },
            ],
            (channel_groups, tokens, 1),
            (channel_groups.min(32), 1, 1),
            fast::MetalKernelApplyOptions {
                template_args: vec![
                    ("D".into(), TemplateArg::Int(shape.head_dim)),
                    ("H".into(), TemplateArg::Int(shape.num_key_heads)),
                    ("R".into(), TemplateArg::Int(shape.head_repeat())),
                ],
                ..Default::default()
            },
        )?
    };
    let history = outputs.remove(1);
    let conv = outputs.remove(0);
    Ok((conv, history))
}
