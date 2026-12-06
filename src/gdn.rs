use std::cell::Cell;

use mlx_rs::{
    Array, Dtype,
    error::Result,
    fast::{self, MetalKernel, MetalKernelOptions, MetalKernelOutput, TemplateArg},
    nn,
    ops::{self, indexing::TryIndexOp},
    transforms,
};

use crate::ops::{Linear, RMS_EPSILON, silu};

pub const GDN_CONV_KERNEL_SIZE: i32 = 4;
const DIRECT_CONVOLUTION_MAX_TOKENS: usize = 1024;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ConvolutionOperation {
    Decode,
    Prefill {
        prompt_tokens: usize,
        chunk_tokens: usize,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GatedDeltaNetShape {
    pub hidden_size: i32,
    pub num_key_heads: i32,
    pub num_value_heads: i32,
    pub head_dim: i32,
}

impl GatedDeltaNetShape {
    pub const GIGACHAT4: Self = Self {
        hidden_size: 2560,
        num_key_heads: 16,
        num_value_heads: 32,
        head_dim: 128,
    };

    pub fn new(hidden_size: i32, num_key_heads: i32, num_value_heads: i32, head_dim: i32) -> Self {
        assert!(hidden_size > 0);
        assert!(num_key_heads > 0);
        assert!(num_value_heads > 0);
        assert!(head_dim > 0);
        assert_eq!(num_value_heads % num_key_heads, 0);
        Self {
            hidden_size,
            num_key_heads,
            num_value_heads,
            head_dim,
        }
    }

    pub fn head_repeat(self) -> i32 {
        self.num_value_heads / self.num_key_heads
    }

    pub fn qkvz_size(self) -> i32 {
        2 * self.head_dim * (self.num_key_heads + self.num_value_heads)
    }

    pub fn ba_size(self) -> i32 {
        2 * self.num_value_heads
    }

    pub fn mixed_size(self) -> i32 {
        self.head_dim * (2 * self.num_key_heads + self.num_value_heads)
    }

    pub fn value_size(self) -> i32 {
        self.num_value_heads * self.head_dim
    }
}

#[derive(Debug, Clone)]
pub struct GatedDeltaNetWeights {
    pub in_proj_qkvz: Linear,
    pub in_proj_ba: Linear,
    pub conv1d_weight: Array,
    pub a_log: Array,
    pub dt_bias: Array,
    pub norm_weight: Array,
    pub out_proj: Linear,
}

#[derive(Debug, Clone)]
pub struct GatedDeltaNetState {
    pub convolution_history: Array,
    pub recurrent_state: Array,
}

impl GatedDeltaNetState {
    pub fn zeros(shape: &GatedDeltaNetShape) -> Result<Self> {
        Ok(Self {
            convolution_history: Array::zeros::<half::bf16>(&[
                GDN_CONV_KERNEL_SIZE - 1,
                shape.mixed_size(),
            ])?,
            recurrent_state: Array::zeros::<f32>(&[
                shape.num_value_heads,
                shape.head_dim,
                shape.head_dim,
            ])?,
        })
    }
}

#[derive(Debug, Clone)]
pub struct GatedDeltaNet {
    pub weights: GatedDeltaNetWeights,
    pub shape: GatedDeltaNetShape,
    packed_in_proj: Option<Linear>,
    prefill_warm: Cell<bool>,
}

impl GatedDeltaNet {
    pub fn new(weights: GatedDeltaNetWeights, shape: GatedDeltaNetShape) -> Self {
        assert_linear_shape(
            "in_proj_qkvz",
            &weights.in_proj_qkvz,
            shape.qkvz_size(),
            shape.hidden_size,
        );
        assert_linear_shape(
            "in_proj_ba",
            &weights.in_proj_ba,
            shape.ba_size(),
            shape.hidden_size,
        );
        assert_array_shape(
            "conv1d_weight",
            &weights.conv1d_weight,
            &[shape.mixed_size(), 1, GDN_CONV_KERNEL_SIZE],
        );
        assert_array_shape("A_log", &weights.a_log, &[shape.num_value_heads]);
        assert_array_shape("dt_bias", &weights.dt_bias, &[shape.num_value_heads]);
        assert_array_shape("norm.weight", &weights.norm_weight, &[shape.head_dim]);
        assert_linear_shape(
            "out_proj",
            &weights.out_proj,
            shape.hidden_size,
            shape.value_size(),
        );
        let packed_in_proj = packed_input_projection(&weights);
        Self {
            weights,
            shape,
            packed_in_proj,
            prefill_warm: Cell::new(false),
        }
    }

    pub fn new_gigachat4(weights: GatedDeltaNetWeights) -> Self {
        Self::new(weights, GatedDeltaNetShape::GIGACHAT4)
    }

    pub fn initial_state(&self) -> Result<GatedDeltaNetState> {
        GatedDeltaNetState::zeros(&self.shape)
    }

    fn project_input_parts(&self, x: &Array) -> Result<(Array, Array)> {
        if let Some(packed) = &self.packed_in_proj {
            let combined = packed
                .forward(x)?
                .reshape(&[-1, self.shape.qkvz_size() + self.shape.ba_size()])?;
            let mut parts = combined.split_at_indices(&[self.shape.qkvz_size()], -1)?;
            let ba = parts.remove(1);
            let qkvz = parts.remove(0);
            return Ok((qkvz, ba));
        }
        Ok((
            self.weights.in_proj_qkvz.forward(x)?,
            self.weights.in_proj_ba.forward(x)?,
        ))
    }

    pub fn decode(&self, x: &Array, state: &mut GatedDeltaNetState) -> Result<Array> {
        assert_eq!(x.shape(), [self.shape.hidden_size]);
        assert_eq!(x.dtype(), Dtype::Bfloat16);
        assert_eq!(
            state.convolution_history.shape(),
            [GDN_CONV_KERNEL_SIZE - 1, self.shape.mixed_size()]
        );
        assert_eq!(state.convolution_history.dtype(), Dtype::Bfloat16);
        assert_eq!(
            state.recurrent_state.shape(),
            [
                self.shape.num_value_heads,
                self.shape.head_dim,
                self.shape.head_dim
            ]
        );
        assert_eq!(state.recurrent_state.dtype(), Dtype::Float32);

        let (qkvz, ba) = self.project_input_parts(x)?;
        let qkvz = qkvz.reshape(&[
            self.shape.num_key_heads,
            2 * self.shape.head_dim * (1 + self.shape.head_repeat()),
        ])?;
        let mut qkvz = qkvz.split_at_indices(
            &[
                self.shape.head_dim,
                2 * self.shape.head_dim,
                self.shape.head_dim * (2 + self.shape.head_repeat()),
            ],
            -1,
        )?;
        let q = qkvz.remove(0).reshape(&[-1])?;
        let k = qkvz.remove(0).reshape(&[-1])?;
        let v = qkvz.remove(0).reshape(&[-1])?;
        let z = qkvz.remove(0);

        let mixed = ops::concatenate(&[&q, &k, &v], 0)?;
        let (conv, convolution_history) =
            if use_direct_convolution(ConvolutionOperation::Decode, legacy_convolution_enabled()) {
                direct_convolution_step(
                    &state.convolution_history,
                    &mixed,
                    &self.weights.conv1d_weight,
                )?
            } else {
                convolution_step(
                    &state.convolution_history,
                    &mixed,
                    &self.weights.conv1d_weight,
                )?
            };
        let mut conv = conv.split_at_indices(
            &[
                self.shape.num_key_heads * self.shape.head_dim,
                2 * self.shape.num_key_heads * self.shape.head_dim,
            ],
            0,
        )?;
        let q = conv.remove(0);
        let k = conv.remove(0);
        let v = conv.remove(0);

        let ba = ba.reshape(&[self.shape.num_key_heads, 2 * self.shape.head_repeat()])?;
        let mut ba = ba.split_equal(2, -1)?;
        let b = ba.remove(0).reshape(&[self.shape.num_value_heads])?;
        let a = ba.remove(0).reshape(&[self.shape.num_value_heads])?;
        let (recurrent_state, out) = recurrent_step_decode(
            &state.recurrent_state,
            &q,
            &k,
            &v,
            &b,
            &a,
            &self.weights.a_log,
            &self.weights.dt_bias,
            &self.shape,
        )?;

        let out = out.as_dtype(Dtype::Bfloat16)?.as_dtype(Dtype::Float32)?;
        let norm_weight = self.weights.norm_weight.as_dtype(Dtype::Float32)?;
        let out = fast::rms_norm(&out, Some(&norm_weight), RMS_EPSILON)?;
        let z = z
            .reshape(&[self.shape.num_value_heads, self.shape.head_dim])?
            .as_dtype(Dtype::Float32)?;
        let gated = (out * 2.0)
            .multiply(nn::sigmoid(z)?)?
            .as_dtype(Dtype::Bfloat16)?
            .reshape(&[-1])?;
        let output = self.weights.out_proj.forward(&gated)?;

        state.convolution_history = convolution_history;
        state.recurrent_state = recurrent_state;
        Ok(output)
    }

    pub fn prefill_chunk(
        &self,
        x: &Array,
        state: &mut GatedDeltaNetState,
        prompt_tokens: usize,
    ) -> Result<Array> {
        assert_eq!(x.ndim(), 2);
        assert_eq!(x.shape()[1], self.shape.hidden_size);
        assert_eq!(x.dtype(), Dtype::Bfloat16);
        assert_eq!(
            state.convolution_history.shape(),
            [GDN_CONV_KERNEL_SIZE - 1, self.shape.mixed_size()]
        );
        assert_eq!(state.convolution_history.dtype(), Dtype::Bfloat16);
        assert_eq!(
            state.recurrent_state.shape(),
            [
                self.shape.num_value_heads,
                self.shape.head_dim,
                self.shape.head_dim
            ]
        );
        assert_eq!(state.recurrent_state.dtype(), Dtype::Float32);

        let tokens = x.shape()[0];
        assert!(tokens > 0, "prefill_chunk requires at least one token");
        assert!(prompt_tokens >= tokens as usize);
        let detail = std::env::var_os("GIGA_PROFILE_GDN_DETAIL").is_some();
        if detail {
            transforms::eval([x])?;
        }
        let mut phase = std::time::Instant::now();
        let (qkvz, ba) = self.project_input_parts(x)?;
        phase = profile_gdn_phase(detail, "input_projection", &[&qkvz, &ba], phase)?;
        let (conv, convolution_history, z) = if mapped_convolution_enabled(
            tokens as usize,
            prompt_tokens,
            self.prefill_warm.get(),
        ) {
            let qkvz = qkvz.reshape(&[-1, self.shape.qkvz_size()])?;
            let (conv, history) = direct_convolution_chunk_qkvz(
                &state.convolution_history,
                &qkvz,
                &self.weights.conv1d_weight,
                &self.shape,
            )?;
            let mut parts = qkvz
                .reshape(&[
                    tokens,
                    self.shape.num_key_heads,
                    2 * self.shape.head_dim * (1 + self.shape.head_repeat()),
                ])?
                .split_at_indices(&[self.shape.head_dim * (2 + self.shape.head_repeat())], -1)?;
            let z = parts.remove(1);
            (conv, history, z)
        } else {
            let qkvz = qkvz.reshape(&[
                tokens,
                self.shape.num_key_heads,
                2 * self.shape.head_dim * (1 + self.shape.head_repeat()),
            ])?;
            let mut qkvz = qkvz.split_at_indices(
                &[
                    self.shape.head_dim,
                    2 * self.shape.head_dim,
                    self.shape.head_dim * (2 + self.shape.head_repeat()),
                ],
                -1,
            )?;
            let q = qkvz
                .remove(0)
                .reshape(&[tokens, self.shape.num_key_heads * self.shape.head_dim])?;
            let k = qkvz
                .remove(0)
                .reshape(&[tokens, self.shape.num_key_heads * self.shape.head_dim])?;
            let v = qkvz.remove(0).reshape(&[tokens, self.shape.value_size()])?;
            let z = qkvz.remove(0);

            let mixed = ops::concatenate(&[&q, &k, &v], 1)?;
            let (conv, history) = if use_direct_convolution(
                ConvolutionOperation::Prefill {
                    prompt_tokens,
                    chunk_tokens: tokens as usize,
                },
                legacy_convolution_enabled(),
            ) {
                direct_convolution_chunk(
                    &state.convolution_history,
                    &mixed,
                    &self.weights.conv1d_weight,
                )?
            } else {
                convolution_chunk(
                    &state.convolution_history,
                    &mixed,
                    &self.weights.conv1d_weight,
                )?
            };
            (conv, history, z)
        };
        phase = profile_gdn_phase(detail, "convolution", &[&conv], phase)?;
        #[derive(Clone, Copy, PartialEq, Eq)]
        enum PrefillMode {
            Auto,
            Fused,
            Legacy,
            Chunked,
        }
        static MODE: std::sync::OnceLock<PrefillMode> = std::sync::OnceLock::new();
        let mode = *MODE.get_or_init(|| match std::env::var("GIGA_GDN_PREFILL").as_deref() {
            Ok("legacy") => PrefillMode::Legacy,
            Ok("chunked") => PrefillMode::Chunked,
            Ok("fused") => PrefillMode::Fused,
            _ => PrefillMode::Auto,
        });
        let chunked = (mode == PrefillMode::Chunked
            || (mode == PrefillMode::Auto && chunked_prefill_default(tokens as usize)))
            && self.shape == GatedDeltaNetShape::GIGACHAT4;
        let split_conv = || -> Result<(Array, Array, Array)> {
            let mut conv = conv.split_at_indices(
                &[
                    self.shape.num_key_heads * self.shape.head_dim,
                    2 * self.shape.num_key_heads * self.shape.head_dim,
                ],
                1,
            )?;
            Ok((conv.remove(0), conv.remove(0), conv.remove(0)))
        };
        let project_ba = || -> Result<(Array, Array)> {
            let ba = ba.clone().reshape(&[
                tokens,
                self.shape.num_key_heads,
                2 * self.shape.head_repeat(),
            ])?;
            let mut ba = ba.split_equal(2, -1)?;
            let b = ba
                .remove(0)
                .reshape(&[tokens, self.shape.num_value_heads])?;
            let a = ba
                .remove(0)
                .reshape(&[tokens, self.shape.num_value_heads])?;
            Ok((b, a))
        };
        let use_fused_prologue = self.shape == GatedDeltaNetShape::GIGACHAT4
            && fused_prefill_prologue_enabled(
                tokens as usize,
                prompt_tokens,
                self.prefill_warm.get(),
            );
        let (prepared, q, k, v, b, a) = if use_fused_prologue {
            let (b, a) = project_ba()?;
            let prepared = fused_prefill_prologue_impl(
                &conv,
                &a,
                &b,
                &self.weights.a_log,
                &self.weights.dt_bias,
                chunked,
            )?;
            let (_, _, v) = split_conv()?;
            let q = prepared.q.clone();
            let k = prepared.k.clone();
            (Some(prepared), q, k, v, b, a)
        } else {
            let (q, k, v) = split_conv()?;
            let q = normalize_and_repeat(&q, &self.shape)?;
            let k = normalize_and_repeat(&k, &self.shape)?;
            let (b, a) = project_ba()?;
            (None, q, k, v, b, a)
        };
        if detail {
            if let Some(prepared) = &prepared {
                profile_gdn_phase(
                    detail,
                    "preparation",
                    &[&q, &k, &v, &b, &a, &prepared.beta, &prepared.decay],
                    phase,
                )?;
            } else {
                phase = profile_gdn_phase(detail, "preparation", &[&q, &k, &v, &b, &a], phase)?;
            }
        }

        let (recurrent_state, out) = if chunked {
            match &prepared {
                Some(prepared) => chunked_recurrent_prefill_with_beta(
                    &state.recurrent_state,
                    &q,
                    &k,
                    &v,
                    &prepared.beta,
                    &prepared.decay,
                    &self.shape,
                )?,
                None => {
                    let log_decay =
                        decay_log_factor(&a, &self.weights.a_log, &self.weights.dt_bias)?;
                    chunked_recurrent_prefill(
                        &state.recurrent_state,
                        &q,
                        &k,
                        &v,
                        &b,
                        &log_decay,
                        &self.shape,
                    )?
                }
            }
        } else {
            let decay = match &prepared {
                Some(prepared) => prepared.decay.clone(),
                None => decay_factor(&a, &self.weights.a_log, &self.weights.dt_bias)?,
            };
            if mode != PrefillMode::Legacy && self.shape == GatedDeltaNetShape::GIGACHAT4 {
                match &prepared {
                    Some(prepared) => fused_recurrent_prefill_with_beta(
                        &state.recurrent_state,
                        &q,
                        &k,
                        &v,
                        &prepared.beta,
                        &decay,
                        &self.shape,
                    )?,
                    None => fused_recurrent_prefill(
                        &state.recurrent_state,
                        &q,
                        &k,
                        &v,
                        &b,
                        &decay,
                        &self.shape,
                    )?,
                }
            } else {
                let mut recurrent_state = state.recurrent_state.clone();
                let mut outputs = Vec::with_capacity(tokens as usize);
                for token in 0..tokens {
                    let (next_state, out) = recurrent_step(
                        &recurrent_state,
                        &q.try_index(token)?,
                        &k.try_index(token)?,
                        &v.try_index(token)?,
                        &b.try_index(token)?,
                        &decay.try_index(token)?,
                        &self.shape,
                    )?;
                    recurrent_state = next_state;
                    outputs.push(out);
                }
                (recurrent_state, ops::stack(&outputs, 0)?)
            }
        };
        phase = profile_gdn_phase(detail, "recurrence", &[&recurrent_state, &out], phase)?;

        let gated =
            if metal_output_norm_enabled(tokens as usize, prompt_tokens, self.prefill_warm.get()) {
                metal_gated_output_norm(&out, &z, &self.weights.norm_weight, &self.shape)?
            } else {
                let out = out.as_dtype(Dtype::Bfloat16)?.as_dtype(Dtype::Float32)?;
                let norm_weight = self.weights.norm_weight.as_dtype(Dtype::Float32)?;
                let out = fast::rms_norm(&out, Some(&norm_weight), RMS_EPSILON)?;
                let z = z
                    .reshape(&[tokens, self.shape.num_value_heads, self.shape.head_dim])?
                    .as_dtype(Dtype::Float32)?;
                (out * 2.0)
                    .multiply(nn::sigmoid(z)?)?
                    .as_dtype(Dtype::Bfloat16)?
                    .reshape(&[tokens, self.shape.value_size()])?
            };
        phase = profile_gdn_phase(detail, "output_norm", &[&gated], phase)?;
        let output = self.weights.out_proj.forward(&gated)?;
        profile_gdn_phase(detail, "output_projection", &[&output], phase)?;

        state.convolution_history = convolution_history;
        state.recurrent_state = recurrent_state;
        self.prefill_warm.set(true);
        Ok(output)
    }
}

fn metal_gated_output_norm(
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
    let kernel = MetalKernel::new(
        "giga_gdn_output_norm_gate",
        &["out_in", "z", "weight"],
        &["gated"],
        r#"
#pragma METAL fp math_mode(safe)
const uint lane = thread_position_in_threadgroup.x;
const uint row = threadgroup_position_in_grid.x;
const int token = row / HV;
const int head = row % HV;
const int base = row * D + lane * 4;
float values[4];
float acc = 0.0f;
for (int i = 0; i < 4; ++i) {
    values[i] = float(bfloat(out_in[base + i]));
    acc += values[i] * values[i];
}
acc = simd_sum(acc);
const float inv_mean = metal::precise::rsqrt(acc / D + 1e-6f);
const int key_head = head / R;
for (int i = 0; i < 4; ++i) {
    const int dim = lane * 4 + i;
    const float normalized = float(weight[dim]) * (values[i] * inv_mean);
    const int z_index = token * z_strides[0] + key_head * z_strides[1] +
        (head % R) * D + dim;
    const float z_value = float(z[z_index]);
    const float y = 1.0f / (1.0f + metal::precise::exp(metal::abs(z_value)));
    const float sigmoid = z_value < 0 ? y : 1.0f - y;
    const float scaled = normalized * 2.0f;
    gated[base + i] = bfloat(scaled * sigmoid);
}
"#,
        MetalKernelOptions {
            ensure_row_contiguous: false,
            ..Default::default()
        },
    )?;
    let mut outputs = unsafe {
        // SAFETY: each 32-lane group owns one token/head row and writes four disjoint BF16 values
        // per lane. Z uses its actual strides, and all input/output indices stay in their shapes.
        kernel.apply(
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
}

fn profile_gdn_phase(
    enabled: bool,
    name: &str,
    values: &[&Array],
    start: std::time::Instant,
) -> Result<std::time::Instant> {
    if enabled {
        transforms::eval(values.iter().copied())?;
        eprintln!(
            "GIGA_GDN_DETAIL phase={name} seconds={:.6}",
            start.elapsed().as_secs_f64()
        );
    }
    Ok(if enabled {
        std::time::Instant::now()
    } else {
        start
    })
}

fn assert_array_shape(name: &str, array: &Array, expected: &[i32]) {
    assert_eq!(array.shape(), expected, "invalid shape for {name}");
}

fn assert_linear_shape(name: &str, linear: &Linear, outputs: i32, inputs: i32) {
    let actual = match linear {
        Linear::Dense { weight } => weight.shape().to_vec(),
        Linear::AffineQ8 { weight, .. } => {
            vec![weight.shape()[0], weight.shape()[1] * 4]
        }
    };
    assert_eq!(actual, [outputs, inputs], "invalid shape for {name}");
}

fn metal_output_norm_enabled(tokens: usize, prompt_tokens: usize, warm_prefill: bool) -> bool {
    static FORCED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    static AUTOMATIC: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let forced =
        *FORCED.get_or_init(|| std::env::var("GIGA_GDN_OUTNORM").as_deref() == Ok("metal"));
    let automatic = *AUTOMATIC.get_or_init(|| std::env::var_os("GIGA_GDN_OUTNORM").is_none());
    forced || (automatic && metal_output_norm_default(tokens, prompt_tokens, warm_prefill))
}

fn metal_output_norm_default(tokens: usize, prompt_tokens: usize, warm_prefill: bool) -> bool {
    !warm_prefill && tokens == 19 && prompt_tokens == 19
}

fn legacy_convolution_enabled() -> bool {
    static LEGACY: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *LEGACY.get_or_init(|| std::env::var("GIGA_GDN_CONV").as_deref() == Ok("legacy"))
}

fn shifted_convolution_enabled() -> bool {
    static SHIFTED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *SHIFTED.get_or_init(|| std::env::var("GIGA_GDN_CONV").as_deref() == Ok("shifted"))
}

fn mapped_convolution_enabled(tokens: usize, prompt_tokens: usize, warm_prefill: bool) -> bool {
    static MAPPED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    static AUTOMATIC: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let forced = *MAPPED.get_or_init(|| std::env::var("GIGA_GDN_CONV").as_deref() == Ok("mapped"));
    let automatic = *AUTOMATIC.get_or_init(|| std::env::var_os("GIGA_GDN_CONV").is_none());
    forced || (automatic && mapped_cold_default(tokens, prompt_tokens, warm_prefill))
}

fn mapped_cold_default(tokens: usize, prompt_tokens: usize, warm_prefill: bool) -> bool {
    !warm_prefill && tokens == prompt_tokens && matches!(tokens, 19 | 512)
}

fn use_direct_convolution(operation: ConvolutionOperation, legacy: bool) -> bool {
    static FORCE_ALL: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let force_all =
        *FORCE_ALL.get_or_init(|| std::env::var("GIGA_GDN_CONV").as_deref() == Ok("direct-all"));
    match operation {
        ConvolutionOperation::Decode => false,
        ConvolutionOperation::Prefill {
            prompt_tokens,
            chunk_tokens,
        } => {
            !legacy
                && (force_all
                    || (prompt_tokens <= DIRECT_CONVOLUTION_MAX_TOKENS
                        && chunk_tokens <= DIRECT_CONVOLUTION_MAX_TOKENS))
        }
    }
}

fn convolution_step(
    history: &Array,
    mixed: &Array,
    conv1d_weight: &Array,
) -> Result<(Array, Array)> {
    let mixed_size = mixed.shape()[0];
    let current = mixed.reshape(&[1, mixed_size])?;
    let buffer = ops::concatenate(&[history, &current], 0)?;
    let taps = conv1d_weight
        .reshape(&[mixed_size, GDN_CONV_KERNEL_SIZE])?
        .t();
    let conv = silu(&buffer.multiply(taps)?.sum_axis(0, false)?)?;
    let history = buffer.try_index(1..)?;
    Ok((conv, history))
}

fn convolution_chunk(
    history: &Array,
    mixed: &Array,
    conv1d_weight: &Array,
) -> Result<(Array, Array)> {
    if shifted_convolution_enabled() {
        return shifted_convolution_chunk(history, mixed, conv1d_weight);
    }
    let tokens = mixed.shape()[0];
    let mixed_size = mixed.shape()[1];
    let buffer = ops::concatenate(&[history, mixed], 0)?;
    let taps = conv1d_weight
        .reshape(&[mixed_size, GDN_CONV_KERNEL_SIZE])?
        .t();
    let windows = (0..tokens)
        .map(|token| buffer.try_index((token..token + GDN_CONV_KERNEL_SIZE, ..)))
        .collect::<Result<Vec<_>>>()?;
    let conv = silu(
        &ops::stack(&windows, 0)?
            .multiply(taps)?
            .sum_axis(1, false)?,
    )?;
    let history = buffer.try_index(tokens..)?;
    Ok((conv, history))
}

fn direct_convolution_step(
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
        r#"
#pragma METAL fp math_mode(safe)
const uint channel = thread_position_in_grid.x;
const int channels = mixed_shape[0];
bfloat x = bfloat(0.0f);
for (int tap = 0; tap < 4; ++tap) {
    bfloat value = tap < 3
        ? history_in[tap * channels + channel]
        : mixed[channel];
    bfloat product = value * weight[channel * 4 + tap];
    x = product + x;
}
bfloat y = bfloat(1.0f) / (bfloat(1.0f) + metal::exp(metal::abs(x)));
bfloat sigmoid = x < 0 ? y : bfloat(1.0f) - y;
conv[channel] = x * sigmoid;
history_out[channel] = history_in[channels + channel];
history_out[channels + channel] = history_in[2 * channels + channel];
history_out[2 * channels + channel] = mixed[channel];
"#,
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

fn shifted_convolution_chunk(
    history: &Array,
    mixed: &Array,
    conv1d_weight: &Array,
) -> Result<(Array, Array)> {
    let tokens = mixed.shape()[0];
    let channels = mixed.shape()[1];
    let buffer = ops::concatenate(&[history, mixed], 0)?;
    let taps = conv1d_weight
        .reshape(&[channels, GDN_CONV_KERNEL_SIZE])?
        .t();
    let windows = (0..GDN_CONV_KERNEL_SIZE)
        .map(|tap| buffer.try_index((tap..tap + tokens, ..)))
        .collect::<Result<Vec<_>>>()?;
    let conv = silu(&compiled_shifted_sum(&windows, &taps)?)?;
    let history = buffer.try_index(tokens..)?;
    Ok((conv, history))
}

fn compiled_shifted_sum(windows: &[Array], taps: &Array) -> Result<Array> {
    thread_local! {
        static COMPILED: std::cell::RefCell<
            Option<Box<dyn FnMut(&[Array]) -> Result<Vec<Array>>>>,
        > = const { std::cell::RefCell::new(None) };
    }
    let tap_values = (0..GDN_CONV_KERNEL_SIZE)
        .map(|tap| taps.try_index(tap))
        .collect::<Result<Vec<_>>>()?;
    let args = windows
        .iter()
        .chain(tap_values.iter())
        .cloned()
        .collect::<Vec<_>>();
    COMPILED.with(|compiled| {
        let mut compiled = compiled.borrow_mut();
        let compiled = compiled.get_or_insert_with(|| {
            Box::new(transforms::compile::compile(
                |args: &[Array]| {
                    let mut acc = args[0].multiply(&args[4])?;
                    for tap in 1..4 {
                        acc = acc.add(args[tap].multiply(&args[tap + 4])?)?;
                    }
                    Ok(vec![acc])
                },
                false,
            ))
        });
        Ok(compiled(&args)?.remove(0))
    })
}

fn direct_convolution_chunk(
    history: &Array,
    mixed: &Array,
    conv1d_weight: &Array,
) -> Result<(Array, Array)> {
    let tokens = mixed.shape()[0];
    let channels = mixed.shape()[1];
    assert!(tokens > 0);
    assert_eq!(history.shape(), [GDN_CONV_KERNEL_SIZE - 1, channels]);
    assert_eq!(mixed.dtype(), Dtype::Bfloat16);
    assert_eq!(history.dtype(), Dtype::Bfloat16);
    assert_eq!(conv1d_weight.shape(), [channels, 1, GDN_CONV_KERNEL_SIZE]);
    assert_eq!(conv1d_weight.dtype(), Dtype::Bfloat16);
    let kernel = MetalKernel::new(
        "giga_gdn_direct_convolution_chunk",
        &["history_in", "mixed", "weight"],
        &["conv", "history_out"],
        r#"
#pragma METAL fp math_mode(safe)
const uint channel = thread_position_in_grid.x;
const int token = thread_position_in_grid.y;
const int tokens = mixed_shape[0];
const int channels = mixed_shape[1];
bfloat x = bfloat(0.0f);
for (int tap = 0; tap < 4; ++tap) {
    int source = token + tap;
    bfloat value = source < 3
        ? history_in[source * channels + channel]
        : mixed[(source - 3) * channels + channel];
    bfloat product = value * weight[channel * 4 + tap];
    x = product + x;
}
bfloat y = bfloat(1.0f) / (bfloat(1.0f) + metal::exp(metal::abs(x)));
bfloat sigmoid = x < 0 ? y : bfloat(1.0f) - y;
conv[token * channels + channel] = x * sigmoid;
if (token == tokens - 1) {
    for (int row = 0; row < 3; ++row) {
        int source = tokens + row;
        history_out[row * channels + channel] = source < 3
            ? history_in[source * channels + channel]
            : mixed[(source - 3) * channels + channel];
    }
}
"#,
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
            (channels, tokens, 1),
            (channels.min(32), 1, 1),
            Default::default(),
        )?
    };
    let history = outputs.remove(1);
    let conv = outputs.remove(0);
    Ok((conv, history))
}

fn direct_convolution_chunk_qkvz(
    history: &Array,
    qkvz: &Array,
    conv1d_weight: &Array,
    shape: &GatedDeltaNetShape,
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
    let kernel = MetalKernel::new(
        "giga_gdn_direct_convolution_chunk_qkvz",
        &["history_in", "qkvz", "weight"],
        &["conv", "history_out"],
        r#"
#pragma METAL fp math_mode(safe)
constexpr int KEY_WIDTH = H * D;
constexpr int QKVZ_HEAD = 2 * D * (1 + R);
const uint channel = thread_position_in_grid.x;
const int token = thread_position_in_grid.y;
const int tokens = qkvz_shape[0];
const int qkvz_width = qkvz_shape[1];
const int channels = history_in_shape[1];
int column;
if (channel < KEY_WIDTH) {
    column = (channel / D) * QKVZ_HEAD + channel % D;
} else if (channel < 2 * KEY_WIDTH) {
    int key = channel - KEY_WIDTH;
    column = (key / D) * QKVZ_HEAD + D + key % D;
} else {
    int value = channel - 2 * KEY_WIDTH;
    column = (value / (D * R)) * QKVZ_HEAD + 2 * D + value % (D * R);
}
bfloat x = bfloat(0.0f);
for (int tap = 0; tap < 4; ++tap) {
    int source = token + tap;
    bfloat value = source < 3
        ? history_in[source * channels + channel]
        : qkvz[(source - 3) * qkvz_width + column];
    bfloat product = value * weight[channel * 4 + tap];
    x = product + x;
}
bfloat y = bfloat(1.0f) / (bfloat(1.0f) + metal::exp(metal::abs(x)));
bfloat sigmoid = x < 0 ? y : bfloat(1.0f) - y;
conv[token * channels + channel] = x * sigmoid;
if (token == tokens - 1) {
    for (int row = 0; row < 3; ++row) {
        int source = tokens + row;
        history_out[row * channels + channel] = source < 3
            ? history_in[source * channels + channel]
            : qkvz[(source - 3) * qkvz_width + column];
    }
}
"#,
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
            (channels, tokens, 1),
            (channels.min(32), 1, 1),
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

fn packed_input_projection(weights: &GatedDeltaNetWeights) -> Option<Linear> {
    if std::env::var("GIGA_GDN_PROJECTION").as_deref() != Ok("packed") {
        return None;
    }
    pack_input_projection_q8(weights)
}

fn pack_input_projection_q8(weights: &GatedDeltaNetWeights) -> Option<Linear> {
    let (
        Linear::AffineQ8 {
            weight: qkvz_weight,
            scales: qkvz_scales,
            biases: qkvz_biases,
        },
        Linear::AffineQ8 {
            weight: ba_weight,
            scales: ba_scales,
            biases: ba_biases,
        },
    ) = (&weights.in_proj_qkvz, &weights.in_proj_ba)
    else {
        return None;
    };
    let weight = ops::concatenate(&[qkvz_weight, ba_weight], 0)
        .expect("packed GDN Q8 weights have incompatible shapes");
    let scales = ops::concatenate(&[qkvz_scales, ba_scales], 0)
        .expect("packed GDN Q8 scales have incompatible shapes");
    let biases = ops::concatenate(&[qkvz_biases, ba_biases], 0)
        .expect("packed GDN Q8 biases have incompatible shapes");
    transforms::eval([&weight, &scales, &biases]).expect("could not evaluate packed GDN inputs");
    Some(Linear::AffineQ8 {
        weight,
        scales,
        biases,
    })
}

fn normalize_and_repeat(x: &Array, shape: &GatedDeltaNetShape) -> Result<Array> {
    assert!(x.ndim() == 1 || x.ndim() == 2);
    let tokens = (x.ndim() == 2).then(|| x.shape()[0]);
    let x = x.reshape(&[-1, shape.head_dim])?.as_dtype(Dtype::Float32)?;
    let scale = (x.square()?.sum_axis(-1, true)? + RMS_EPSILON).rsqrt()?;
    let normalized = x.multiply(scale)?;
    let normalized = ops::repeat_axis::<f32>(normalized, shape.head_repeat(), 0)?;
    match tokens {
        Some(tokens) => normalized.reshape(&[tokens, shape.num_value_heads, shape.head_dim]),
        None => Ok(normalized),
    }
}

fn decay_log_factor(a: &Array, a_log: &Array, dt_bias: &Array) -> Result<Array> {
    let rate = a_log.as_dtype(Dtype::Float32)?.exp()?;
    let a = a.as_dtype(Dtype::Float32)?;
    let dt_bias = dt_bias.as_dtype(Dtype::Float32)?;
    Ok(-rate.multiply(nn::softplus(a.add(dt_bias)?)?)?)
}

fn decay_factor(a: &Array, a_log: &Array, dt_bias: &Array) -> Result<Array> {
    decay_log_factor(a, a_log, dt_bias)?.exp()
}

fn chunked_prefill_default(tokens: usize) -> bool {
    tokens >= 512
}

fn fused_prefill_prologue_enabled(tokens: usize, prompt_tokens: usize, warm_prefill: bool) -> bool {
    static FORCED: std::sync::OnceLock<Option<bool>> = std::sync::OnceLock::new();
    let forced = *FORCED.get_or_init(|| match std::env::var("GIGA_GDN_PREPARE").as_deref() {
        Ok("fused") => Some(true),
        Ok("unfused") => Some(false),
        _ => None,
    });
    forced.unwrap_or(
        (96..=176).contains(&tokens)
            || (256..=384).contains(&tokens)
            || (tokens == 512 && prompt_tokens == 512)
            || (warm_prefill && tokens == 2048 && prompt_tokens == 2048),
    )
}

struct FusedPrefillPrologue {
    q: Array,
    k: Array,
    decay: Array,
    beta: Array,
}

#[cfg(test)]
fn fused_prefill_prologue(
    conv: &Array,
    a: &Array,
    b: &Array,
    a_log: &Array,
    dt_bias: &Array,
) -> Result<FusedPrefillPrologue> {
    fused_prefill_prologue_impl(conv, a, b, a_log, dt_bias, false)
}

fn fused_prefill_prologue_impl(
    conv: &Array,
    a: &Array,
    b: &Array,
    a_log: &Array,
    dt_bias: &Array,
    log_decay: bool,
) -> Result<FusedPrefillPrologue> {
    let tokens = conv.shape()[0];
    assert!(tokens > 0);
    assert_eq!(conv.shape(), [tokens, 8192]);
    assert_eq!(conv.dtype(), Dtype::Bfloat16);
    assert_eq!(a.shape(), [tokens, 32]);
    assert_eq!(a.dtype(), Dtype::Bfloat16);
    assert_eq!(b.shape(), [tokens, 32]);
    assert_eq!(b.dtype(), Dtype::Bfloat16);
    assert_eq!(a_log.shape(), [32]);
    assert_eq!(a_log.dtype(), Dtype::Bfloat16);
    assert_eq!(dt_bias.shape(), [32]);
    assert_eq!(dt_bias.dtype(), Dtype::Bfloat16);
    let kernel = MetalKernel::new(
        "giga_gdn_prefill_prologue",
        &["conv", "a", "b", "a_log", "dt_bias"],
        &["q", "k", "decay", "beta"],
        r#"
#pragma METAL fp math_mode(safe)
constexpr int Hk = 16;
constexpr int Hv = 32;
constexpr int Dk = 128;
constexpr int Mixed = 8192;
const uint lane = thread_index_in_simdgroup;
const int key_head = thread_position_in_grid.y;
const int token = thread_position_in_grid.z;
float q_values[4];
float k_values[4];
float q_sum = 0.0f;
float k_sum = 0.0f;
for (int i = 0; i < 4; ++i) {
    int element = lane * 4 + i;
    int q_index = token * Mixed + key_head * Dk + element;
    q_values[i] = float(conv[q_index]);
    k_values[i] = float(conv[q_index + Hk * Dk]);
    volatile float q_square = q_values[i] * q_values[i];
    volatile float k_square = k_values[i] * k_values[i];
    q_sum = q_square + q_sum;
    k_sum = k_square + k_sum;
}
q_sum = simd_sum(q_sum);
k_sum = simd_sum(k_sum);
float q_scale = metal::precise::rsqrt(q_sum + 1e-6f);
float k_scale = metal::precise::rsqrt(k_sum + 1e-6f);
for (int repeat = 0; repeat < Hv / Hk; ++repeat) {
    int value_head = key_head * (Hv / Hk) + repeat;
    for (int i = 0; i < 4; ++i) {
        int element = lane * 4 + i;
        int output_index = (token * Hv + value_head) * Dk + element;
        q[output_index] = q_values[i] * q_scale;
        k[output_index] = k_values[i] * k_scale;
    }
}
if (lane < Hv / Hk) {
    int value_head = key_head * (Hv / Hk) + lane;
    int index = token * Hv + value_head;
    float rate = metal::precise::exp(float(a_log[value_head]));
    float a_value = float(a[index]) + float(dt_bias[value_head]);
    float max_value = metal::max(a_value, 0.0f);
    float min_value = metal::min(a_value, 0.0f);
    float exp_value = metal::precise::exp(min_value - max_value);
    float exp_plus_one = 1.0f + exp_value;
    float log1p_value = exp_plus_one == 1.0f
        ? exp_value
        : exp_value * (metal::precise::log(exp_plus_one) / (exp_plus_one - 1.0f));
    float softplus = max_value + log1p_value;
    float log_decay = -(rate * softplus);
    decay[index] = LOG_DECAY ? log_decay : metal::precise::exp(log_decay);
    bfloat x = b[index];
    bfloat y = bfloat(1.0f) / (bfloat(1.0f) + metal::exp(metal::abs(x)));
    beta[index] = x < 0 ? y : bfloat(1.0f) - y;
}
"#,
        MetalKernelOptions {
            ensure_row_contiguous: true,
            ..Default::default()
        },
    )?;
    let mut outputs = unsafe {
        // SAFETY: lanes write disjoint Q/K elements; lanes zero and one write disjoint decay/beta elements.
        kernel.apply(
            &[conv, a, b, a_log, dt_bias],
            &[
                MetalKernelOutput {
                    shape: vec![tokens, 32, 128],
                    dtype: Dtype::Float32,
                },
                MetalKernelOutput {
                    shape: vec![tokens, 32, 128],
                    dtype: Dtype::Float32,
                },
                MetalKernelOutput {
                    shape: vec![tokens, 32],
                    dtype: Dtype::Float32,
                },
                MetalKernelOutput {
                    shape: vec![tokens, 32],
                    dtype: Dtype::Bfloat16,
                },
            ],
            (32, 16, tokens),
            (32, 1, 1),
            fast::MetalKernelApplyOptions {
                template_args: vec![("LOG_DECAY".into(), TemplateArg::Bool(log_decay))],
                ..Default::default()
            },
        )?
    };
    let beta = outputs.remove(3);
    let decay = outputs.remove(2);
    let k = outputs.remove(1);
    let q = outputs.remove(0);
    Ok(FusedPrefillPrologue { q, k, decay, beta })
}

#[allow(clippy::too_many_arguments)]
fn recurrent_step_decode(
    state: &Array,
    q: &Array,
    k: &Array,
    v: &Array,
    b: &Array,
    a: &Array,
    a_log: &Array,
    dt_bias: &Array,
    shape: &GatedDeltaNetShape,
) -> Result<(Array, Array)> {
    static MODE: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    let mode = *MODE.get_or_init(|| match std::env::var("GIGA_GDN_RECURRENT").as_deref() {
        Ok("fused") => 1,
        Ok("legacy") => 0,
        _ => 2,
    });
    if mode == 1 {
        fused_recurrent_step(state, q, k, v, b, a, a_log, dt_bias, shape)
    } else if mode == 2 && *shape == GatedDeltaNetShape::GIGACHAT4 {
        prefill_recurrent_step(state, q, k, v, b, a, a_log, dt_bias, shape)
    } else {
        let q = normalize_and_repeat(q, shape)?;
        let k = normalize_and_repeat(k, shape)?;
        let decay = decay_factor(a, a_log, dt_bias)?;
        recurrent_step(state, &q, &k, v, b, &decay, shape)
    }
}

#[allow(clippy::too_many_arguments)]
fn prefill_recurrent_step(
    state: &Array,
    q: &Array,
    k: &Array,
    v: &Array,
    b: &Array,
    a: &Array,
    a_log: &Array,
    dt_bias: &Array,
    shape: &GatedDeltaNetShape,
) -> Result<(Array, Array)> {
    let q = normalize_and_repeat(q, shape)?.reshape(&[1, shape.num_value_heads, shape.head_dim])?;
    let k = normalize_and_repeat(k, shape)?.reshape(&[1, shape.num_value_heads, shape.head_dim])?;
    let v = v.reshape(&[1, shape.num_value_heads * shape.head_dim])?;
    let beta = nn::sigmoid(b)?.reshape(&[1, shape.num_value_heads])?;
    let decay = decay_factor(a, a_log, dt_bias)?.reshape(&[1, shape.num_value_heads])?;
    let (state, out) = fused_recurrent_prefill_with_beta(state, &q, &k, &v, &beta, &decay, shape)?;
    Ok((
        state,
        out.reshape(&[shape.num_value_heads, shape.head_dim])?,
    ))
}

#[allow(clippy::too_many_arguments)]
fn fused_recurrent_step(
    state: &Array,
    q: &Array,
    k: &Array,
    v: &Array,
    b: &Array,
    a: &Array,
    a_log: &Array,
    dt_bias: &Array,
    shape: &GatedDeltaNetShape,
) -> Result<(Array, Array)> {
    let heads = shape.num_value_heads;
    let dim = shape.head_dim;
    assert_eq!(state.shape(), [heads, dim, dim]);
    assert_eq!(state.dtype(), Dtype::Float32);
    assert_eq!(q.shape(), [shape.num_key_heads * dim]);
    assert_eq!(q.dtype(), Dtype::Bfloat16);
    assert_eq!(k.shape(), [shape.num_key_heads * dim]);
    assert_eq!(k.dtype(), Dtype::Bfloat16);
    assert_eq!(v.shape(), [heads * dim]);
    assert_eq!(v.dtype(), Dtype::Bfloat16);
    for input in [b, a, a_log, dt_bias] {
        assert_eq!(input.shape(), [heads]);
        assert_eq!(input.dtype(), Dtype::Bfloat16);
    }
    let q = normalize_and_repeat(q, shape)?;
    let k = normalize_and_repeat(k, shape)?;
    let decay = decay_factor(a, a_log, dt_bias)?;
    fused_recurrent_step_prepared(state, &q, &k, v, b, &decay, shape)
}

fn fused_recurrent_step_prepared(
    state: &Array,
    q: &Array,
    k: &Array,
    v: &Array,
    b: &Array,
    decay: &Array,
    shape: &GatedDeltaNetShape,
) -> Result<(Array, Array)> {
    let heads = shape.num_value_heads;
    let dim = shape.head_dim;
    let kernel = MetalKernel::new(
        "giga_gdn_recurrent_step",
        &["state_in", "q", "k", "v", "b", "decay"],
        &["state_out", "out"],
        r#"
constexpr int values_per_lane = (Dk + 31) / 32;
uint lane = thread_position_in_grid.x;
int value_dim = thread_position_in_grid.y;
int head = thread_position_in_grid.z;
float values[values_per_lane];
float prediction = 0.0f;
for (int i = 0; i < values_per_lane; ++i) {
    int key_dim = values_per_lane * lane + i;
    if (key_dim < Dk) {
        int index = (head * Dk + key_dim) * Dv + value_dim;
        values[i] = state_in[index] * decay[head];
        prediction += values[i] * k[head * Dk + key_dim];
    } else {
        values[i] = 0.0f;
    }
}
prediction = simd_sum(prediction);
bfloat x = b[head];
bfloat y = bfloat(1.0f) / (bfloat(1.0f) + metal::exp(metal::abs(x)));
bfloat beta = x < 0 ? y : bfloat(1.0f) - y;
float delta = (float(v[head * Dv + value_dim]) - prediction) * float(beta);
float result = 0.0f;
for (int i = 0; i < values_per_lane; ++i) {
    int key_dim = values_per_lane * lane + i;
    if (key_dim < Dk) {
        int index = (head * Dk + key_dim) * Dv + value_dim;
        values[i] += k[head * Dk + key_dim] * delta;
        state_out[index] = values[i];
        result += values[i] * q[head * Dk + key_dim];
    }
}
result = simd_sum(result);
if (lane == 0) {
    out[head * Dv + value_dim] = result / metal::sqrt(float(Dk));
}
"#,
        MetalKernelOptions {
            ensure_row_contiguous: true,
            ..Default::default()
        },
    )?;
    let mut outputs = unsafe {
        // SAFETY: SIMD lanes write disjoint state fragments and lane zero writes each output.
        kernel.apply(
            &[state, q, k, v, b, decay],
            &[
                MetalKernelOutput {
                    shape: vec![heads, dim, dim],
                    dtype: Dtype::Float32,
                },
                MetalKernelOutput {
                    shape: vec![heads, dim],
                    dtype: Dtype::Float32,
                },
            ],
            (32, dim, heads),
            (32, dim.min(4), 1),
            fast::MetalKernelApplyOptions {
                template_args: vec![
                    ("Dk".into(), TemplateArg::Int(dim)),
                    ("Dv".into(), TemplateArg::Int(dim)),
                ],
                ..Default::default()
            },
        )?
    };
    let out = outputs.remove(1);
    let state = outputs.remove(0);
    Ok((state, out))
}

fn fused_recurrent_prefill(
    state: &Array,
    q: &Array,
    k: &Array,
    v: &Array,
    b: &Array,
    decay: &Array,
    shape: &GatedDeltaNetShape,
) -> Result<(Array, Array)> {
    let beta = nn::sigmoid(b)?;
    fused_recurrent_prefill_with_beta(state, q, k, v, &beta, decay, shape)
}

fn fused_recurrent_prefill_with_beta(
    state: &Array,
    q: &Array,
    k: &Array,
    v: &Array,
    beta: &Array,
    decay: &Array,
    shape: &GatedDeltaNetShape,
) -> Result<(Array, Array)> {
    assert_eq!(*shape, GatedDeltaNetShape::GIGACHAT4);
    let tokens = q.shape()[0];
    assert!(tokens > 0);
    assert_eq!(state.shape(), [32, 128, 128]);
    assert_eq!(state.dtype(), Dtype::Float32);
    assert_eq!(q.shape(), [tokens, 32, 128]);
    assert_eq!(k.shape(), [tokens, 32, 128]);
    assert_eq!(q.dtype(), Dtype::Float32);
    assert_eq!(k.dtype(), Dtype::Float32);
    assert_eq!(v.shape(), [tokens, 32 * 128]);
    assert_eq!(v.dtype(), Dtype::Bfloat16);
    assert_eq!(beta.shape(), [tokens, 32]);
    assert_eq!(beta.dtype(), Dtype::Bfloat16);
    assert_eq!(decay.shape(), [tokens, 32]);
    assert_eq!(decay.dtype(), Dtype::Float32);
    let kernel = MetalKernel::new(
        "giga_gdn_recurrent_prefill",
        &["state_in", "q", "k", "v", "beta", "decay"],
        &["state_out", "out"],
        r#"
#pragma METAL fp math_mode(safe)
// Copyright © 2025 Apple Inc. MIT license.
// Adapted from oxiglade/mlx-rs Qwen3.5 prefill.metal, revision f64029a0.
constexpr int Dk = 128;
constexpr int Dv = 128;
constexpr int Hv = 32;
constexpr int lanes_per_row = 4;
constexpr int rows_per_simdgroup = 32 / lanes_per_row;
constexpr int values_per_lane = Dk / lanes_per_row;
constexpr int partials_per_lane = values_per_lane / 4;
const int T = q_shape[0];
const int head = thread_position_in_grid.z;
const int lane = thread_index_in_simdgroup;
const int row_in_simdgroup = lane / lanes_per_row;
const int lane_in_row = lane & (lanes_per_row - 1);
const int value_dim = thread_position_in_grid.y * rows_per_simdgroup + row_in_simdgroup;
float values[values_per_lane];
for (int i = 0; i < values_per_lane; ++i) {
    int key_dim = lane_in_row * partials_per_lane + i / 4 + 32 * (i % 4);
    values[i] = state_in[(head * Dk + key_dim) * Dv + value_dim];
}
for (int token = 0; token < T; ++token) {
    float partial[partials_per_lane];
    for (int part = 0; part < partials_per_lane; ++part) {
        float acc = 0.0f;
        for (int i = 0; i < 4; ++i) {
            int element = part * 4 + i;
            int key_dim = lane_in_row * partials_per_lane + part + 32 * i;
            values[element] *= decay[token * Hv + head];
            volatile float product = values[element] * k[(token * Hv + head) * Dk + key_dim];
            acc += product;
        }
        partial[part] = acc;
    }
    float prediction =
        ((partial[0] + partial[1]) + (partial[2] + partial[3])) +
        ((partial[4] + partial[5]) + (partial[6] + partial[7]));
    prediction += simd_shuffle_xor(prediction, 1);
    prediction += simd_shuffle_xor(prediction, 2);
    float delta = (float(v[(token * Hv + head) * Dv + value_dim]) - prediction) *
        float(beta[token * Hv + head]);
    for (int part = 0; part < partials_per_lane; ++part) {
        float acc = 0.0f;
        for (int i = 0; i < 4; ++i) {
            int element = part * 4 + i;
            int key_dim = lane_in_row * partials_per_lane + part + 32 * i;
            volatile float update = k[(token * Hv + head) * Dk + key_dim] * delta;
            values[element] += update;
            volatile float product = values[element] * q[(token * Hv + head) * Dk + key_dim];
            acc += product;
        }
        partial[part] = acc;
    }
    float result =
        ((partial[0] + partial[1]) + (partial[2] + partial[3])) +
        ((partial[4] + partial[5]) + (partial[6] + partial[7]));
    result += simd_shuffle_xor(result, 1);
    result += simd_shuffle_xor(result, 2);
    if (lane_in_row == 0) {
        out[(token * Hv + head) * Dv + value_dim] = result / metal::sqrt(float(Dk));
    }
}
for (int i = 0; i < values_per_lane; ++i) {
    int key_dim = lane_in_row * partials_per_lane + i / 4 + 32 * (i % 4);
    state_out[(head * Dk + key_dim) * Dv + value_dim] = values[i];
}
"#,
        MetalKernelOptions {
            ensure_row_contiguous: true,
            ..Default::default()
        },
    )?;
    let mut outputs = unsafe {
        // SAFETY: each value row owns disjoint state elements; one lane writes each output.
        kernel.apply(
            &[state, q, k, v, beta, decay],
            &[
                MetalKernelOutput {
                    shape: vec![32, 128, 128],
                    dtype: Dtype::Float32,
                },
                MetalKernelOutput {
                    shape: vec![tokens, 32, 128],
                    dtype: Dtype::Float32,
                },
            ],
            (32, 16, 32),
            (32, 1, 1),
            Default::default(),
        )?
    };
    let out = outputs.remove(1);
    let state = outputs.remove(0);
    Ok((state, out))
}

#[allow(clippy::too_many_arguments)]
fn chunked_recurrent_prefill(
    state: &Array,
    q: &Array,
    k: &Array,
    v: &Array,
    b: &Array,
    log_decay: &Array,
    shape: &GatedDeltaNetShape,
) -> Result<(Array, Array)> {
    let beta = nn::sigmoid(b)?;
    chunked_recurrent_prefill_with_beta(state, q, k, v, &beta, log_decay, shape)
}

#[allow(clippy::too_many_arguments)]
fn chunked_recurrent_prefill_with_beta(
    state: &Array,
    q: &Array,
    k: &Array,
    v: &Array,
    beta: &Array,
    log_decay: &Array,
    shape: &GatedDeltaNetShape,
) -> Result<(Array, Array)> {
    assert_eq!(*shape, GatedDeltaNetShape::GIGACHAT4);
    let tokens = q.shape()[0];
    assert!(tokens > 0);
    assert_eq!(state.shape(), [32, 128, 128]);
    assert_eq!(state.dtype(), Dtype::Float32);
    assert_eq!(q.shape(), [tokens, 32, 128]);
    assert_eq!(k.shape(), [tokens, 32, 128]);
    assert_eq!(q.dtype(), Dtype::Float32);
    assert_eq!(k.dtype(), Dtype::Float32);
    assert_eq!(v.shape(), [tokens, 32 * 128]);
    assert_eq!(v.dtype(), Dtype::Bfloat16);
    assert_eq!(beta.shape(), [tokens, 32]);
    assert_eq!(beta.dtype(), Dtype::Bfloat16);
    assert_eq!(log_decay.shape(), [tokens, 32]);
    assert_eq!(log_decay.dtype(), Dtype::Float32);
    let profile = std::env::var_os("GIGA_PROFILE_GDN").is_some();
    if profile {
        transforms::eval([state, q, k, v, &beta, log_decay])?;
    }
    let kernel = MetalKernel::new(
        "giga_gdn_chunked_recurrent_prefill_c8",
        &["state_in", "q", "k", "v", "beta", "log_decay"],
        &["state_out", "out"],
        r#"
#pragma METAL fp math_mode(safe)
// Copyright © 2024 Apple Inc. MIT license.
// Non-NAX C=8 WY algorithm from MLX PR #4020, commit 1b49f198.
#define GIGA_AT(TILE, IDX) TILE.thread_elements()[IDX]
#define GIGA_SUB(TILE0, TILE1, TILE2)                    \
    {                                                    \
        GIGA_AT(TILE0, 0) = GIGA_AT(TILE1, 0) - GIGA_AT(TILE2, 0); \
        GIGA_AT(TILE0, 1) = GIGA_AT(TILE1, 1) - GIGA_AT(TILE2, 1); \
    }
#define GIGA_FMA(TILE0, S, TILE1, TILE2)                          \
    {                                                             \
        GIGA_AT(TILE0, 0) = S * GIGA_AT(TILE1, 0) + GIGA_AT(TILE2, 0); \
        GIGA_AT(TILE0, 1) = S * GIGA_AT(TILE1, 1) + GIGA_AT(TILE2, 1); \
    }
#define GIGA_SCALE(TILE0, S)              \
    {                                     \
        GIGA_AT(TILE0, 0) *= S;           \
        GIGA_AT(TILE0, 1) *= S;           \
    }
#define GIGA_SCALE2(TILE0, S0, S1)        \
    {                                     \
        GIGA_AT(TILE0, 0) *= S0;          \
        GIGA_AT(TILE0, 1) *= S1;          \
    }
#define GIGA_SCALE_TRI(TILE0, S0, S1)                    \
    {                                                    \
        GIGA_AT(TILE0, 0) *= fn > fm ? 0.0f : S0;        \
        GIGA_AT(TILE0, 1) *= fn + 1 > fm ? 0.0f : S1;    \
    }
#define GIGA_SCALE_TRIEQ(TILE0, S0, S1)                  \
    {                                                    \
        GIGA_AT(TILE0, 0) *= fn >= fm ? 0.0f : S0;       \
        GIGA_AT(TILE0, 1) *= fn + 1 >= fm ? 0.0f : S1;   \
    }
#define GIGA_LOAD_M(M, SRC, LD, B)                                      \
    if constexpr (B) {                                                   \
        GIGA_AT(M, 0) = static_cast<float>(                              \
            fm < valid_rows ? (SRC)[fm * (LD) + fn] : 0.0f);             \
        GIGA_AT(M, 1) = static_cast<float>(                              \
            fm < valid_rows ? (SRC)[fm * (LD) + fn + 1] : 0.0f);         \
    } else {                                                             \
        GIGA_AT(M, 0) = static_cast<float>((SRC)[fm * (LD) + fn]);       \
        GIGA_AT(M, 1) = static_cast<float>((SRC)[fm * (LD) + fn + 1]);   \
    }
#define GIGA_LOAD_MT(M, SRC, LD, B)                                     \
    if constexpr (B) {                                                   \
        GIGA_AT(M, 0) = static_cast<float>(                              \
            fn < valid_rows ? (SRC)[fn * (LD) + fm] : 0.0f);             \
        GIGA_AT(M, 1) = static_cast<float>(                              \
            fn + 1 < valid_rows ? (SRC)[(fn + 1) * (LD) + fm] : 0.0f);   \
    } else {                                                             \
        GIGA_AT(M, 0) = static_cast<float>((SRC)[fn * (LD) + fm]);       \
        GIGA_AT(M, 1) = static_cast<float>((SRC)[(fn + 1) * (LD) + fm]); \
    }
#define GIGA_PROCESS_CHUNK(B, VALID)                                               \
    {                                                                              \
        const short valid_rows = VALID;                                             \
        float g_val = thread_index_in_simdgroup < static_cast<uint>(valid_rows)     \
            ? log_decay_[thread_index_in_simdgroup * Hv]                            \
            : 0.0f;                                                                \
        float gamma_val = simd_prefix_inclusive_sum(g_val);                         \
        if (thread_index_in_simdgroup < C) {                                        \
            gamma[thread_index_in_simdgroup] = gamma_val;                           \
        }                                                                          \
        simdgroup_barrier(mem_flags::mem_threadgroup);                              \
        float gamma_fm = metal::fast::exp(gamma[fm]);                               \
        float gamma_fmdfn = metal::fast::exp(                                       \
            metal::min(gamma[fm] - gamma[fn], 0.0f));                               \
        float gamma_fmdfn1 = metal::fast::exp(                                      \
            metal::min(gamma[fm] - gamma[fn + 1], 0.0f));                           \
        float gamma_Cdfn = metal::fast::exp(gamma[C - 1] - gamma[fn]);              \
        float gamma_Cdfn1 = metal::fast::exp(gamma[C - 1] - gamma[fn + 1]);         \
        float gamma_C = metal::fast::exp(gamma[C - 1]);                             \
        float beta_fm = fm < valid_rows                                             \
            ? static_cast<float>(beta_[fm * Hv])                                    \
            : 0.0f;                                                                \
        KKt_tile = make_filled_simdgroup_matrix<float, 8>(0.0f);                    \
        _Pragma("unroll")                                                           \
        for (int kk = 0; kk < Dk; kk += 8) {                                        \
            GIGA_LOAD_M(K_tile, k_ + kk, Dk * Hv, B)                                \
            GIGA_LOAD_MT(KT_tile, k_ + kk, Dk * Hv, B)                              \
            simdgroup_multiply_accumulate(KKt_tile, K_tile, KT_tile, KKt_tile);     \
        }                                                                          \
        KKtK_tile = KKt_tile;                                                       \
        GIGA_SCALE_TRIEQ(KKtK_tile, beta_fm, beta_fm)                               \
        simdgroup_float8x8 Tinv, P;                                                 \
        GIGA_AT(P, 0) = GIGA_AT(KKtK_tile, 0);                                      \
        GIGA_AT(P, 1) = GIGA_AT(KKtK_tile, 1);                                      \
        GIGA_SUB(Tinv, I_tile, KKtK_tile)                                           \
        _Pragma("unroll")                                                           \
        for (int step = 1; (1 << step) < C; ++step) {                               \
            simdgroup_multiply(P, P, P);                                            \
            simdgroup_multiply_accumulate(Tinv, Tinv, P, Tinv);                     \
        }                                                                          \
        WS_tile = make_filled_simdgroup_matrix<float, 8>(0.0f);                     \
        _Pragma("unroll")                                                           \
        for (int kk = 0; kk < Dk; kk += 8) {                                        \
            GIGA_LOAD_M(K_tile, k_ + kk, Dk * Hv, B)                                \
            GIGA_SCALE(K_tile, beta_fm)                                             \
            simdgroup_multiply(W_tile, Tinv, K_tile);                               \
            GIGA_SCALE(W_tile, gamma_fm)                                            \
            simdgroup_multiply_accumulate(                                          \
                WS_tile, W_tile, S_tile[kk / 8], WS_tile);                          \
        }                                                                          \
        GIGA_SCALE_TRI(Tinv, gamma_fmdfn, gamma_fmdfn1)                             \
        GIGA_LOAD_M(V_tile, v_, Dv * Hv, B)                                         \
        GIGA_SCALE(V_tile, beta_fm)                                                 \
        simdgroup_multiply(U_tile, Tinv, V_tile);                                   \
        GIGA_SUB(delta_tile, U_tile, WS_tile)                                       \
        tmp_tile = make_filled_simdgroup_matrix<float, 8>(0.0f);                    \
        QKt_tile = make_filled_simdgroup_matrix<float, 8>(0.0f);                    \
        _Pragma("unroll")                                                           \
        for (int kk = 0; kk < Dk; kk += 8) {                                        \
            GIGA_LOAD_M(Q_tile, q_ + kk, Hv * Dk, B)                                \
            GIGA_LOAD_MT(K_tile, k_ + kk, Hv * Dk, B)                               \
            simdgroup_multiply_accumulate(QKt_tile, Q_tile, K_tile, QKt_tile);      \
            GIGA_SCALE(Q_tile, gamma_fm)                                            \
            simdgroup_multiply_accumulate(                                          \
                tmp_tile, Q_tile, S_tile[kk / 8], tmp_tile);                        \
        }                                                                          \
        GIGA_SCALE_TRI(QKt_tile, gamma_fmdfn, gamma_fmdfn1)                         \
        simdgroup_multiply_accumulate(out_tile, QKt_tile, delta_tile, tmp_tile);    \
        if (fm < valid_rows) {                                                       \
            y_[fm * Hv * Dv + fn] = GIGA_AT(out_tile, 0) / metal::sqrt(float(Dk));  \
            y_[fm * Hv * Dv + fn + 1] =                                             \
                GIGA_AT(out_tile, 1) / metal::sqrt(float(Dk));                      \
        }                                                                          \
        _Pragma("unroll")                                                           \
        for (int kk = 0; kk < Dk; kk += 8) {                                        \
            GIGA_LOAD_MT(K_tile, k_ + kk, Hv * Dk, B)                               \
            GIGA_SCALE2(K_tile, gamma_Cdfn, gamma_Cdfn1)                            \
            simdgroup_multiply(KD_tile, K_tile, delta_tile);                        \
            GIGA_FMA(S_tile[kk / 8], gamma_C, S_tile[kk / 8], KD_tile)              \
        }                                                                          \
    }

    constexpr int Dk = 128;
    constexpr int Dv = 128;
    constexpr int Hv = 32;
    constexpr int C = 8;
    const int T = q_shape[0];
    const int hv_idx = thread_position_in_grid.z;
    const short qid = thread_index_in_simdgroup / 4;
    const short fm = (qid & 4) + ((thread_index_in_simdgroup / 2) % 4);
    const short fn = (qid & 2) * 2 + (thread_index_in_simdgroup % 2) * 2;
    const int dv_idx = thread_position_in_grid.y * C;
    const short sg_id = thread_position_in_threadgroup.y;

    auto q_ = q + hv_idx * Dk;
    auto k_ = k + hv_idx * Dk;
    auto v_ = v + hv_idx * Dv + dv_idx;
    auto y_ = out + hv_idx * Dv + dv_idx;
    auto beta_ = beta + hv_idx;
    auto log_decay_ = log_decay + hv_idx;
    auto i_state = state_in + hv_idx * Dk * Dv + dv_idx;
    auto o_state = state_out + hv_idx * Dk * Dv + dv_idx;

    simdgroup_float8x8 S_tile[Dk / 8];
    simdgroup_float8x8 V_tile, K_tile, KT_tile, Q_tile;
    simdgroup_float8x8 W_tile, U_tile, WS_tile, delta_tile;
    simdgroup_float8x8 tmp_tile, QKt_tile, out_tile, KD_tile;
    simdgroup_float8x8 KKtK_tile, KKt_tile;
    threadgroup float gamma_all[C * 4];
    threadgroup float* gamma = gamma_all + sg_id * C;
    simdgroup_float8x8 I_tile = make_filled_simdgroup_matrix<float, 8>(0.0f);
    GIGA_AT(I_tile, 0) = fm == fn ? 1.0f : 0.0f;
    GIGA_AT(I_tile, 1) = fm == fn + 1 ? 1.0f : 0.0f;

    _Pragma("unroll")
    for (int kk = 0; kk < Dk; kk += 8) {
        simdgroup_load(S_tile[kk / 8], i_state + kk * Dv, Dv);
    }

    int t = 0;
    _Pragma("unroll")
    for (; t + C <= T; t += C) {
        GIGA_PROCESS_CHUNK(false, C)
        q_ += C * Hv * Dk;
        k_ += C * Hv * Dk;
        v_ += C * Hv * Dv;
        beta_ += C * Hv;
        log_decay_ += C * Hv;
        y_ += C * Hv * Dv;
    }
    if (t < T) {
        GIGA_PROCESS_CHUNK(true, short(T - t))
    }

    _Pragma("unroll")
    for (int kk = 0; kk < Dk; kk += 8) {
        simdgroup_store(S_tile[kk / 8], o_state + kk * Dv, Dv);
    }
#undef GIGA_PROCESS_CHUNK
#undef GIGA_LOAD_MT
#undef GIGA_LOAD_M
#undef GIGA_SCALE_TRIEQ
#undef GIGA_SCALE_TRI
#undef GIGA_SCALE2
#undef GIGA_SCALE
#undef GIGA_FMA
#undef GIGA_SUB
#undef GIGA_AT
"#,
        MetalKernelOptions {
            ensure_row_contiguous: true,
            ..Default::default()
        },
    )?;
    let mut outputs = unsafe {
        // SAFETY: each simdgroup owns disjoint value rows; lanes write disjoint output columns.
        kernel.apply(
            &[state, q, k, v, &beta, log_decay],
            &[
                MetalKernelOutput {
                    shape: vec![32, 128, 128],
                    dtype: Dtype::Float32,
                },
                MetalKernelOutput {
                    shape: vec![tokens, 32, 128],
                    dtype: Dtype::Float32,
                },
            ],
            (32, 16, 32),
            (32, 4, 1),
            Default::default(),
        )?
    };
    let out = outputs.remove(1);
    let state = outputs.remove(0);
    if profile {
        let start = std::time::Instant::now();
        transforms::eval([&state, &out])?;
        eprintln!(
            "GIGA_GDN_RECURRENT seconds={:.6}",
            start.elapsed().as_secs_f64()
        );
    }
    Ok((state, out))
}

#[allow(clippy::too_many_arguments)]
fn recurrent_step(
    state: &Array,
    q: &Array,
    k: &Array,
    v: &Array,
    b: &Array,
    decay: &Array,
    shape: &GatedDeltaNetShape,
) -> Result<(Array, Array)> {
    let heads = shape.num_value_heads;
    let dim = shape.head_dim;
    let decay = decay.reshape(&[heads, 1, 1])?;
    let state = state.multiply(decay)?;
    let k = k.reshape(&[heads, dim])?;
    let keys = k.expand_dims(2)?;
    let prediction = state.multiply(&keys)?.sum_axis(1, false)?;
    let values = v.reshape(&[heads, dim])?.as_dtype(Dtype::Float32)?;
    let error = values.subtract(prediction)?;
    let beta = nn::sigmoid(b.reshape(&[heads, 1])?)?;
    let update = keys.multiply(error.multiply(beta)?.expand_dims(1)?)?;
    let state = state.add(update)?;
    let q = q.reshape(&[heads, dim])?.expand_dims(2)?;
    let out = state.multiply(q)?.sum_axis(1, false)? / (dim as f32).sqrt();
    Ok((state, out))
}

#[cfg(test)]
mod tests {
    use half::bf16;

    use super::*;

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

    fn diverse_values(len: usize, mut state: u64) -> Vec<f32> {
        (0..len)
            .map(|_| {
                state = state.wrapping_add(0x9e3779b97f4a7c15);
                let mut value = state;
                value = (value ^ (value >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
                value = (value ^ (value >> 27)).wrapping_mul(0x94d049bb133111eb);
                value ^= value >> 31;
                round_bf16((value >> 40) as f32 * (16.0 / 16_777_216.0) - 8.0)
            })
            .collect()
    }

    fn values(len: usize, stride: usize, offset: usize, scale: f32) -> Vec<f32> {
        (0..len)
            .map(|index| round_bf16(((index * stride + offset) % 17) as f32 * scale - 8.0 * scale))
            .collect()
    }

    struct Fixture {
        shape: GatedDeltaNetShape,
        qkvz: Vec<f32>,
        ba: Vec<f32>,
        conv: Vec<f32>,
        a_log: Vec<f32>,
        dt_bias: Vec<f32>,
        norm: Vec<f32>,
        out: Vec<f32>,
    }

    impl Fixture {
        fn new() -> Self {
            let shape = GatedDeltaNetShape::new(3, 2, 4, 2);
            Self {
                qkvz: values(
                    shape.qkvz_size() as usize * shape.hidden_size as usize,
                    5,
                    2,
                    0.0625,
                ),
                ba: values(
                    shape.ba_size() as usize * shape.hidden_size as usize,
                    3,
                    7,
                    0.0625,
                ),
                conv: values(shape.mixed_size() as usize * 4, 7, 1, 0.125),
                a_log: vec![-1.0, -0.5, 0.0, 0.25],
                dt_bias: vec![0.125, -0.25, 0.5, -0.125],
                norm: vec![1.0, -0.75],
                out: values(
                    shape.hidden_size as usize * shape.value_size() as usize,
                    5,
                    4,
                    0.125,
                ),
                shape,
            }
        }

        fn weights(&self) -> GatedDeltaNetWeights {
            GatedDeltaNetWeights {
                in_proj_qkvz: dense(
                    &self.qkvz,
                    &[self.shape.qkvz_size(), self.shape.hidden_size],
                ),
                in_proj_ba: dense(&self.ba, &[self.shape.ba_size(), self.shape.hidden_size]),
                conv1d_weight: bf16_array(&self.conv, &[self.shape.mixed_size(), 1, 4]),
                a_log: bf16_array(&self.a_log, &[self.shape.num_value_heads]),
                dt_bias: bf16_array(&self.dt_bias, &[self.shape.num_value_heads]),
                norm_weight: bf16_array(&self.norm, &[self.shape.head_dim]),
                out_proj: dense(
                    &self.out,
                    &[self.shape.hidden_size, self.shape.value_size()],
                ),
            }
        }
    }

    fn linear(x: &[f32], weights: &[f32], outputs: usize, inputs: usize) -> Vec<f32> {
        weights
            .chunks_exact(inputs)
            .take(outputs)
            .map(|row| round_bf16(row.iter().zip(x).map(|(weight, x)| weight * x).sum::<f32>()))
            .collect()
    }

    fn sigmoid(value: f32) -> f32 {
        1.0 / (1.0 + (-value).exp())
    }

    fn softplus(value: f32) -> f32 {
        value.exp().ln_1p()
    }

    fn normalize_heads(x: &[f32], heads: usize, repeat: usize, dim: usize) -> Vec<f32> {
        let mut normalized = Vec::with_capacity(heads * repeat * dim);
        for head in 0..heads {
            let head = &x[head * dim..(head + 1) * dim];
            let scale = (head.iter().map(|x| x * x).sum::<f32>() + RMS_EPSILON)
                .sqrt()
                .recip();
            for _ in 0..repeat {
                normalized.extend(head.iter().map(|x| x * scale));
            }
        }
        normalized
    }

    fn reference_decode(
        fixture: &Fixture,
        x: &[f32],
        history: &[f32],
        state: &[f32],
    ) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
        let shape = fixture.shape;
        let hidden = shape.hidden_size as usize;
        let key_heads = shape.num_key_heads as usize;
        let value_heads = shape.num_value_heads as usize;
        let repeat = shape.head_repeat() as usize;
        let dim = shape.head_dim as usize;
        let mixed_size = shape.mixed_size() as usize;
        let value_size = shape.value_size() as usize;

        let qkvz = linear(x, &fixture.qkvz, shape.qkvz_size() as usize, hidden);
        let row_size = 2 * dim * (1 + repeat);
        let mut q = Vec::new();
        let mut k = Vec::new();
        let mut v = Vec::new();
        let mut z = Vec::new();
        for row in qkvz.chunks_exact(row_size) {
            q.extend_from_slice(&row[..dim]);
            k.extend_from_slice(&row[dim..2 * dim]);
            v.extend_from_slice(&row[2 * dim..(2 + repeat) * dim]);
            z.extend_from_slice(&row[(2 + repeat) * dim..]);
        }
        let mut mixed = q.clone();
        mixed.extend_from_slice(&k);
        mixed.extend_from_slice(&v);

        let mut buffer = history.to_vec();
        buffer.extend_from_slice(&mixed);
        let conv = (0..mixed_size)
            .map(|channel| {
                let value = (0..4)
                    .map(|tap| fixture.conv[channel * 4 + tap] * buffer[tap * mixed_size + channel])
                    .sum::<f32>();
                round_bf16(round_bf16(value) * sigmoid(round_bf16(value)))
            })
            .collect::<Vec<_>>();
        let next_history = buffer[mixed_size..].to_vec();
        let q = normalize_heads(&conv[..key_heads * dim], key_heads, repeat, dim);
        let k = normalize_heads(
            &conv[key_heads * dim..2 * key_heads * dim],
            key_heads,
            repeat,
            dim,
        );
        let v = &conv[2 * key_heads * dim..];

        let ba = linear(x, &fixture.ba, shape.ba_size() as usize, hidden);
        let mut b = Vec::new();
        let mut a = Vec::new();
        for row in ba.chunks_exact(2 * repeat) {
            b.extend_from_slice(&row[..repeat]);
            a.extend_from_slice(&row[repeat..]);
        }
        let decay = (0..value_heads)
            .map(|head| {
                (-fixture.a_log[head].exp() * softplus(a[head] + fixture.dt_bias[head])).exp()
            })
            .collect::<Vec<_>>();

        let mut next_state = vec![0.0; value_heads * dim * dim];
        let mut out = vec![0.0; value_size];
        for head in 0..value_heads {
            for value_dim in 0..dim {
                let prediction = (0..dim)
                    .map(|key_dim| {
                        state[head * dim * dim + key_dim * dim + value_dim]
                            * decay[head]
                            * k[head * dim + key_dim]
                    })
                    .sum::<f32>();
                let error = v[head * dim + value_dim] - prediction;
                let beta = round_bf16(sigmoid(b[head]));
                for key_dim in 0..dim {
                    let index = head * dim * dim + key_dim * dim + value_dim;
                    next_state[index] =
                        state[index] * decay[head] + k[head * dim + key_dim] * error * beta;
                }
                out[head * dim + value_dim] = (0..dim)
                    .map(|key_dim| {
                        next_state[head * dim * dim + key_dim * dim + value_dim]
                            * q[head * dim + key_dim]
                    })
                    .sum::<f32>()
                    / (dim as f32).sqrt();
            }
        }

        let mut gated = Vec::with_capacity(value_size);
        for head in 0..value_heads {
            let rounded = out[head * dim..(head + 1) * dim]
                .iter()
                .copied()
                .map(round_bf16)
                .collect::<Vec<_>>();
            let scale = (rounded.iter().map(|x| x * x).sum::<f32>() / dim as f32 + RMS_EPSILON)
                .sqrt()
                .recip();
            for value_dim in 0..dim {
                let normalized = rounded[value_dim] * scale * fixture.norm[value_dim];
                let index = head * dim + value_dim;
                gated.push(round_bf16(2.0 * normalized * sigmoid(z[index])));
            }
        }
        let output = linear(&gated, &fixture.out, hidden, value_size);
        (output, next_history, next_state)
    }

    fn assert_close(actual: &[f32], expected: &[f32], tolerance: f32) {
        assert_eq!(actual.len(), expected.len());
        for (index, (&actual, &expected)) in actual.iter().zip(expected).enumerate() {
            assert!(
                (actual - expected).abs() <= tolerance * expected.abs().max(1.0),
                "element {index}: got {actual}, expected {expected}"
            );
        }
    }

    #[test]
    fn convolution_covers_oldest_newest_and_sliding_boundaries() {
        let history = bf16_array(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[3, 2]);
        let weights = bf16_array(&[1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0], &[2, 1, 4]);

        let (conv, next) =
            convolution_step(&history, &bf16_array(&[7.0, 8.0], &[2]), &weights).unwrap();

        assert_eq!(conv.shape(), [2]);
        assert_eq!(next.shape(), [3, 2]);
        assert_close(
            &conv.to_vec_cast::<f32>().unwrap(),
            &[round_bf16(sigmoid(1.0)), round_bf16(8.0 * sigmoid(8.0))],
            1e-6,
        );
        assert_eq!(
            next.to_vec_cast::<f32>().unwrap(),
            [3.0, 4.0, 5.0, 6.0, 7.0, 8.0]
        );

        let (conv, next) =
            convolution_step(&next, &bf16_array(&[9.0, 10.0], &[2]), &weights).unwrap();
        assert_close(
            &conv.to_vec_cast::<f32>().unwrap(),
            &[
                round_bf16(3.0 * sigmoid(3.0)),
                round_bf16(10.0 * sigmoid(10.0)),
            ],
            1e-6,
        );
        assert_eq!(
            next.to_vec_cast::<f32>().unwrap(),
            [5.0, 6.0, 7.0, 8.0, 9.0, 10.0]
        );
    }

    #[test]
    fn packed_q8_input_projection_matches_separate_rows_exactly() {
        fn q8_projection(outputs: i32, inputs: i32, seed: usize) -> Linear {
            let mut packed = Vec::new();
            for index in 0..outputs as usize * inputs as usize {
                packed.push(((index * 37 + seed * 61) % 256) as u8);
            }
            let words = packed
                .as_chunks::<4>()
                .0
                .iter()
                .map(|bytes| {
                    u32::from(bytes[0])
                        | (u32::from(bytes[1]) << 8)
                        | (u32::from(bytes[2]) << 16)
                        | (u32::from(bytes[3]) << 24)
                })
                .collect::<Vec<_>>();
            let groups = inputs / 64;
            Linear::AffineQ8 {
                weight: Array::from_slice(&words, &[outputs, inputs / 4]),
                scales: bf16_array(
                    &vec![0.03125; (outputs * groups) as usize],
                    &[outputs, groups],
                ),
                biases: bf16_array(&vec![0.0; (outputs * groups) as usize], &[outputs, groups]),
            }
        }

        let shape = GatedDeltaNetShape::new(64, 2, 4, 8);
        let weights = GatedDeltaNetWeights {
            in_proj_qkvz: q8_projection(shape.qkvz_size(), shape.hidden_size, 0),
            in_proj_ba: q8_projection(shape.ba_size(), shape.hidden_size, 1),
            conv1d_weight: bf16_array(
                &vec![0.0; (shape.mixed_size() * 4) as usize],
                &[shape.mixed_size(), 1, 4],
            ),
            a_log: bf16_array(
                &vec![0.0; shape.num_value_heads as usize],
                &[shape.num_value_heads],
            ),
            dt_bias: bf16_array(
                &vec![0.0; shape.num_value_heads as usize],
                &[shape.num_value_heads],
            ),
            norm_weight: bf16_array(&vec![1.0; shape.head_dim as usize], &[shape.head_dim]),
            out_proj: Linear::Dense {
                weight: bf16_array(
                    &vec![0.0; (shape.hidden_size * shape.value_size()) as usize],
                    &[shape.hidden_size, shape.value_size()],
                ),
            },
        };
        let mut layer = GatedDeltaNet::new(weights, shape);
        layer.packed_in_proj = pack_input_projection_q8(&layer.weights);
        let input = bf16_array(&values(3 * 64, 5, 2, 0.0625), &[3, 64]);
        let (actual_qkvz, actual_ba) = layer.project_input_parts(&input).unwrap();
        let expected_qkvz = layer.weights.in_proj_qkvz.forward(&input).unwrap();
        let expected_ba = layer.weights.in_proj_ba.forward(&input).unwrap();
        assert_eq!(
            actual_qkvz
                .contiguous()
                .unwrap()
                .to_vec_exact::<bf16>()
                .unwrap(),
            expected_qkvz.to_vec_exact::<bf16>().unwrap()
        );
        assert_eq!(
            actual_ba
                .contiguous()
                .unwrap()
                .to_vec_exact::<bf16>()
                .unwrap(),
            expected_ba.to_vec_exact::<bf16>().unwrap()
        );
    }

    #[test]
    fn chunked_prefill_default_starts_above_the_text_fixture_range() {
        for tokens in [1, 19, 128, 255, 256, 384, 511] {
            assert!(!chunked_prefill_default(tokens), "tokens={tokens}");
        }
        for tokens in [512, 513, 1024, 2048] {
            assert!(chunked_prefill_default(tokens), "tokens={tokens}");
        }
    }

    #[test]
    fn fused_prepare_default_covers_only_the_validated_small_prompt_range() {
        for tokens in 1..=512 {
            assert_eq!(
                fused_prefill_prologue_enabled(tokens, tokens, false),
                (96..=176).contains(&tokens) || (256..=384).contains(&tokens) || tokens == 512,
                "tokens={tokens}"
            );
        }
        for tokens in [1024, 2048] {
            assert!(
                !fused_prefill_prologue_enabled(tokens, tokens, false),
                "tokens={tokens}"
            );
        }
        assert!(!fused_prefill_prologue_enabled(512, 2048, false));
        assert!(!fused_prefill_prologue_enabled(1024, 2048, false));
        assert!(!fused_prefill_prologue_enabled(2048, 2048, false));
        assert!(fused_prefill_prologue_enabled(2048, 2048, true));
    }

    #[test]
    fn direct_convolution_dispatch_excludes_decode_long_prompts_and_legacy_fallback() {
        for legacy in [false, true] {
            assert!(!use_direct_convolution(
                ConvolutionOperation::Decode,
                legacy
            ));
        }

        for (prompt_tokens, chunk_tokens) in [
            (1, 1),
            (19, 19),
            (128, 128),
            (512, 512),
            (1024, 512),
            (1024, 1024),
        ] {
            assert!(
                use_direct_convolution(
                    ConvolutionOperation::Prefill {
                        prompt_tokens,
                        chunk_tokens,
                    },
                    false,
                ),
                "prompt {prompt_tokens}, chunk {chunk_tokens}"
            );
            assert!(
                !use_direct_convolution(
                    ConvolutionOperation::Prefill {
                        prompt_tokens,
                        chunk_tokens,
                    },
                    true,
                ),
                "legacy fallback at prompt {prompt_tokens}, chunk {chunk_tokens}"
            );
        }

        for (prompt_tokens, chunk_tokens) in [
            (1025, 1),
            (1025, 1024),
            (2048, 512),
            (2048, 1024),
            (2048, 2048),
            (4096, 128),
            (1024, 1025),
        ] {
            assert!(
                !use_direct_convolution(
                    ConvolutionOperation::Prefill {
                        prompt_tokens,
                        chunk_tokens,
                    },
                    false,
                ),
                "prompt {prompt_tokens}, chunk {chunk_tokens}"
            );
        }
    }

    #[test]
    fn mapped_convolution_default_is_cold_single_chunk_19_or_512_only() {
        assert!(mapped_cold_default(19, 19, false));
        assert!(mapped_cold_default(512, 512, false));
        for (tokens, prompt_tokens, warm_prefill) in [
            (19, 19, true),
            (512, 512, true),
            (18, 18, false),
            (20, 20, false),
            (511, 511, false),
            (513, 513, false),
            (19, 38, false),
            (512, 1024, false),
            (128, 128, false),
        ] {
            assert!(!mapped_cold_default(tokens, prompt_tokens, warm_prefill));
        }
    }

    #[test]
    fn metal_output_norm_default_is_cold_single_chunk_19_only() {
        assert!(metal_output_norm_default(19, 19, false));
        for (tokens, prompt_tokens, warm_prefill) in [
            (19, 19, true),
            (18, 18, false),
            (20, 20, false),
            (19, 38, false),
            (512, 512, false),
        ] {
            assert!(!metal_output_norm_default(
                tokens,
                prompt_tokens,
                warm_prefill
            ));
        }
    }

    #[test]
    fn direct_convolution_step_matches_fallback_history_and_output_exactly() {
        let channels = 64_i32;
        let history = bf16_array(&values(3 * channels as usize, 7, 3, 0.5), &[3, channels]);
        let weights = bf16_array(
            &values(channels as usize * 4, 11, 5, 0.25),
            &[channels, 1, 4],
        );
        let mut expected_history = history.clone();
        let mut actual_history = history;

        for step in 0..6 {
            let mixed = bf16_array(
                &values(channels as usize, 3 + step, 2 * step + 1, 0.75),
                &[channels],
            );
            let (expected_conv, next_expected) =
                convolution_step(&expected_history, &mixed, &weights).unwrap();
            let (actual_conv, next_actual) =
                direct_convolution_step(&actual_history, &mixed, &weights).unwrap();

            assert_eq!(actual_conv.dtype(), Dtype::Bfloat16);
            assert_eq!(next_actual.dtype(), Dtype::Bfloat16);
            assert_eq!(
                actual_conv.to_vec_cast::<f32>().unwrap(),
                expected_conv.to_vec_cast::<f32>().unwrap(),
                "convolution output at step {step}"
            );
            assert_eq!(
                next_actual.to_vec_cast::<f32>().unwrap(),
                next_expected.to_vec_cast::<f32>().unwrap(),
                "next history at step {step}"
            );
            assert!(
                actual_conv
                    .to_vec_cast::<f32>()
                    .unwrap()
                    .iter()
                    .all(|value| value.is_finite())
            );
            assert!(
                next_actual
                    .to_vec_cast::<f32>()
                    .unwrap()
                    .iter()
                    .all(|value| value.is_finite())
            );
            expected_history = next_expected;
            actual_history = next_actual;
        }
    }

    #[test]
    fn direct_convolution_chunk_matches_fallback_at_boundaries_and_ragged_lengths() {
        let channels = 64_i32;
        let history = bf16_array(&values(3 * channels as usize, 7, 3, 0.5), &[3, channels]);
        assert!(
            history
                .to_vec_cast::<f32>()
                .unwrap()
                .iter()
                .any(|value| *value != 0.0)
        );
        let weights = bf16_array(
            &values(channels as usize * 4, 11, 5, 0.25),
            &[channels, 1, 4],
        );

        for tokens in [1, 2, 3, 4, 5, 7, 8, 9, 17] {
            let mixed = bf16_array(
                &values(tokens as usize * channels as usize, 5, 1, 0.5),
                &[tokens, channels],
            );
            let (expected_conv, expected_history) =
                convolution_chunk(&history, &mixed, &weights).unwrap();
            let (actual_conv, actual_history) =
                direct_convolution_chunk(&history, &mixed, &weights).unwrap();

            assert_eq!(actual_conv.shape(), [tokens, channels]);
            assert_eq!(actual_history.shape(), [3, channels]);
            assert_eq!(actual_conv.dtype(), Dtype::Bfloat16);
            assert_eq!(actual_history.dtype(), Dtype::Bfloat16);
            assert_eq!(
                actual_conv.to_vec_cast::<f32>().unwrap(),
                expected_conv.to_vec_cast::<f32>().unwrap(),
                "convolution output for {tokens} tokens"
            );
            assert_eq!(
                actual_history.to_vec_cast::<f32>().unwrap(),
                expected_history.to_vec_cast::<f32>().unwrap(),
                "history for {tokens} tokens"
            );
            assert!(
                actual_conv
                    .to_vec_cast::<f32>()
                    .unwrap()
                    .iter()
                    .all(|value| value.is_finite())
            );
            assert!(
                actual_history
                    .to_vec_cast::<f32>()
                    .unwrap()
                    .iter()
                    .all(|value| value.is_finite())
            );
        }
    }

    #[test]
    fn shifted_convolution_matches_legacy_bitwise_at_real_width() {
        let channels = GatedDeltaNetShape::GIGACHAT4.mixed_size();
        let history = bf16_array(&diverse_values(3 * channels as usize, 1), &[3, channels]);
        let weights = bf16_array(&diverse_values(channels as usize * 4, 2), &[channels, 1, 4]);
        for tokens in [1, 2, 3, 4, 7, 8, 9, 17] {
            let mixed = bf16_array(
                &diverse_values(tokens as usize * channels as usize, tokens as u64 + 3),
                &[tokens, channels],
            );
            let (expected_conv, expected_history) =
                convolution_chunk(&history, &mixed, &weights).unwrap();
            let (actual_conv, actual_history) =
                shifted_convolution_chunk(&history, &mixed, &weights).unwrap();
            assert_eq!(
                actual_conv.to_vec_exact::<bf16>().unwrap(),
                expected_conv.to_vec_exact::<bf16>().unwrap(),
                "convolution output for {tokens} tokens"
            );
            assert_eq!(
                actual_history.to_vec_exact::<bf16>().unwrap(),
                expected_history.to_vec_exact::<bf16>().unwrap(),
                "history for {tokens} tokens"
            );
        }
    }

    #[test]
    fn direct_qkvz_convolution_matches_mixed_layout_bitwise() {
        let shape = GatedDeltaNetShape::GIGACHAT4;
        let channels = shape.mixed_size();
        let history = bf16_array(&diverse_values(3 * channels as usize, 1), &[3, channels]);
        let weights = bf16_array(&diverse_values(channels as usize * 4, 2), &[channels, 1, 4]);
        let dim = shape.head_dim as usize;
        let key_width = (shape.num_key_heads * shape.head_dim) as usize;
        let value_head = (shape.value_size() / shape.num_key_heads) as usize;
        let z_head = value_head;
        for tokens in [1, 2, 3, 4, 5, 7, 8, 9, 17] {
            let mixed_values =
                diverse_values(tokens as usize * channels as usize, tokens as u64 + 3);
            let z_values = diverse_values(
                tokens as usize * shape.value_size() as usize,
                tokens as u64 + 100,
            );
            let mixed = bf16_array(&mixed_values, &[tokens, channels]);
            let mut qkvz_values = Vec::new();
            for token in 0..tokens as usize {
                for head in 0..shape.num_key_heads as usize {
                    for (section, width) in [(0, dim), (1, dim), (2, value_head)] {
                        let start = token * channels as usize + section * key_width + head * width;
                        qkvz_values.extend_from_slice(&mixed_values[start..start + width]);
                    }
                    let z_start = token * shape.value_size() as usize + head * z_head;
                    qkvz_values.extend_from_slice(&z_values[z_start..z_start + z_head]);
                }
            }
            for channel in 0..channels as usize {
                let (section, section_channel) = if channel < key_width {
                    (0, channel)
                } else if channel < 2 * key_width {
                    (1, channel - key_width)
                } else {
                    (2, channel - 2 * key_width)
                };
                let width = if section == 2 { value_head } else { dim };
                let column = (section_channel / width)
                    * (shape.qkvz_size() as usize / shape.num_key_heads as usize)
                    + section * dim
                    + section_channel % width;
                assert_eq!(
                    qkvz_values[column], mixed_values[channel],
                    "channel {channel}"
                );
            }
            let qkvz = bf16_array(&qkvz_values, &[tokens, shape.qkvz_size()]);
            let (expected_conv, expected_history) =
                direct_convolution_chunk(&history, &mixed, &weights).unwrap();
            let (actual_conv, actual_history) =
                direct_convolution_chunk_qkvz(&history, &qkvz, &weights, &shape).unwrap();
            assert_eq!(
                actual_conv.to_vec_exact::<bf16>().unwrap(),
                expected_conv.to_vec_exact::<bf16>().unwrap(),
                "convolution output for {tokens} tokens"
            );
            assert_eq!(
                actual_history.to_vec_exact::<bf16>().unwrap(),
                expected_history.to_vec_exact::<bf16>().unwrap(),
                "history for {tokens} tokens"
            );
        }
    }

    #[test]
    fn direct_convolution_matches_fallback_with_diverse_gigachat_width_values() {
        let channels = GatedDeltaNetShape::GIGACHAT4.mixed_size();
        let history = bf16_array(&diverse_values(3 * channels as usize, 1), &[3, channels]);
        let weights = bf16_array(&diverse_values(channels as usize * 4, 2), &[channels, 1, 4]);
        let mixed = bf16_array(&diverse_values(channels as usize, 3), &[channels]);
        let (expected_conv, expected_history) =
            convolution_step(&history, &mixed, &weights).unwrap();
        let (actual_conv, actual_history) =
            direct_convolution_step(&history, &mixed, &weights).unwrap();
        let expected = expected_conv.to_vec_cast::<f32>().unwrap();
        let actual = actual_conv.to_vec_cast::<f32>().unwrap();
        for (index, (&actual, &expected)) in actual.iter().zip(&expected).enumerate() {
            assert_eq!(actual, expected, "decode output element {index}");
        }
        assert_eq!(
            actual_history.to_vec_cast::<f32>().unwrap(),
            expected_history.to_vec_cast::<f32>().unwrap()
        );

        for tokens in [1, 2, 3, 19] {
            let mixed = bf16_array(
                &diverse_values(tokens as usize * channels as usize, tokens as u64 + 4),
                &[tokens, channels],
            );
            let (expected_conv, expected_history) =
                convolution_chunk(&history, &mixed, &weights).unwrap();
            let (actual_conv, actual_history) =
                direct_convolution_chunk(&history, &mixed, &weights).unwrap();
            let expected = expected_conv.to_vec_cast::<f32>().unwrap();
            let actual = actual_conv.to_vec_cast::<f32>().unwrap();
            for (index, (&actual, &expected)) in actual.iter().zip(&expected).enumerate() {
                assert_eq!(actual, expected, "prefill length {tokens}, element {index}");
            }
            assert_eq!(
                actual_history.to_vec_cast::<f32>().unwrap(),
                expected_history.to_vec_cast::<f32>().unwrap()
            );
        }
    }

    #[test]
    fn direct_convolution_matches_fallback_across_outer_chunk_partitions() {
        let channels = 32_i32;
        let tokens = 19_i32;
        let history = bf16_array(&values(3 * channels as usize, 7, 3, 0.5), &[3, channels]);
        let weights = bf16_array(
            &values(channels as usize * 4, 11, 5, 0.25),
            &[channels, 1, 4],
        );
        let mixed = bf16_array(
            &values(tokens as usize * channels as usize, 5, 1, 0.5),
            &[tokens, channels],
        );
        let (expected_conv, expected_history) =
            convolution_chunk(&history, &mixed, &weights).unwrap();

        for partition in [&[19_i32][..], &[8, 8, 3][..], &[1, 7, 9, 2][..]] {
            let mut state = history.clone();
            let mut outputs = Vec::new();
            let mut offset = 0;
            for &length in partition {
                let (output, next) = direct_convolution_chunk(
                    &state,
                    &mixed.try_index((offset..offset + length, ..)).unwrap(),
                    &weights,
                )
                .unwrap();
                outputs.push(output);
                state = next;
                offset += length;
            }
            assert_eq!(offset, tokens);
            let actual = ops::concatenate(&outputs.iter().collect::<Vec<_>>(), 0).unwrap();
            assert_eq!(
                actual.to_vec_cast::<f32>().unwrap(),
                expected_conv.to_vec_cast::<f32>().unwrap()
            );
            assert_eq!(
                state.to_vec_cast::<f32>().unwrap(),
                expected_history.to_vec_cast::<f32>().unwrap()
            );
        }
    }

    #[test]
    fn metal_gated_output_norm_matches_original_bitwise() {
        let shape = GatedDeltaNetShape::GIGACHAT4;
        for tokens in [1, 2, 19, 128] {
            let out = bf16_array(
                &diverse_values(
                    tokens as usize * shape.value_size() as usize,
                    tokens as u64 + 1,
                ),
                &[tokens, shape.num_value_heads, shape.head_dim],
            )
            .as_dtype(Dtype::Float32)
            .unwrap();
            let qkvz = bf16_array(
                &diverse_values(
                    tokens as usize * (shape.num_key_heads * 6 * shape.head_dim) as usize,
                    tokens as u64 + 101,
                ),
                &[tokens, shape.num_key_heads, 6 * shape.head_dim],
            );
            let z = qkvz.try_index((.., .., 4 * shape.head_dim..)).unwrap();
            let norm = bf16_array(
                &diverse_values(shape.head_dim as usize, 99),
                &[shape.head_dim],
            );
            let original = out
                .as_dtype(Dtype::Bfloat16)
                .unwrap()
                .as_dtype(Dtype::Float32)
                .unwrap();
            let norm_fp = norm.as_dtype(Dtype::Float32).unwrap();
            let normalized = fast::rms_norm(&original, Some(&norm_fp), RMS_EPSILON).unwrap();
            let z_fp = z
                .reshape(&[tokens, shape.num_value_heads, shape.head_dim])
                .unwrap()
                .as_dtype(Dtype::Float32)
                .unwrap();
            let expected = (normalized * 2.0)
                .multiply(nn::sigmoid(z_fp).unwrap())
                .unwrap()
                .as_dtype(Dtype::Bfloat16)
                .unwrap()
                .reshape(&[tokens, shape.value_size()])
                .unwrap();
            let actual = metal_gated_output_norm(&out, &z, &norm, &shape).unwrap();
            let actual = actual.to_vec_exact::<bf16>().unwrap();
            let expected = expected.to_vec_exact::<bf16>().unwrap();
            for (index, (&actual, &expected)) in actual.iter().zip(&expected).enumerate() {
                assert_eq!(actual, expected, "tokens={tokens}, element={index}");
            }
        }
    }

    #[test]
    fn qk_normalization_repeats_each_head_and_handles_zero_norm() {
        let shape = GatedDeltaNetShape::new(3, 2, 6, 2);
        let x = bf16_array(&[3.0, 4.0, 0.0, 0.0], &[4]);

        let output = normalize_and_repeat(&x, &shape).unwrap();

        assert_eq!(output.dtype(), Dtype::Float32);
        assert_eq!(output.shape(), [6, 2]);
        let actual = output.to_vec_exact::<f32>().unwrap();
        let scale = (25.0_f32 + RMS_EPSILON).sqrt().recip();
        for head in 0..3 {
            assert_close(
                &actual[head * 2..head * 2 + 2],
                &[3.0 * scale, 4.0 * scale],
                1e-6,
            );
        }
        assert_eq!(actual[6..], [0.0; 6]);
    }

    #[test]
    fn decay_matches_softplus_rate_and_bias_reference() {
        let a = bf16_array(&[0.0, -2.0], &[2]);
        let a_log = bf16_array(&[2.0_f32.ln(), 0.0], &[2]);
        let dt_bias = bf16_array(&[0.5, 1.0], &[2]);

        let log_decay = decay_log_factor(&a, &a_log, &dt_bias).unwrap();
        let decay = decay_factor(&a, &a_log, &dt_bias).unwrap();

        assert_eq!(log_decay.dtype(), Dtype::Float32);
        assert_close(
            &log_decay.to_vec_exact::<f32>().unwrap(),
            &[
                -round_bf16(2.0_f32.ln()).exp() * softplus(0.5),
                -softplus(-1.0),
            ],
            2e-6,
        );
        assert_eq!(
            decay.to_vec_exact::<f32>().unwrap(),
            log_decay.exp().unwrap().to_vec_exact::<f32>().unwrap()
        );
        assert_eq!(decay.dtype(), Dtype::Float32);
        assert_close(
            &decay.to_vec_exact::<f32>().unwrap(),
            &[
                (-round_bf16(2.0_f32.ln()).exp() * softplus(0.5)).exp(),
                (-softplus(-1.0)).exp(),
            ],
            2e-6,
        );
    }

    #[test]
    fn decode_matches_cpu_output_history_and_recurrent_state_evolution() {
        let fixture = Fixture::new();
        let layer = GatedDeltaNet::new(fixture.weights(), fixture.shape);
        let mut state = layer.initial_state().unwrap();
        let mut reference_history = vec![0.0; 3 * fixture.shape.mixed_size() as usize];
        let mut reference_state = vec![
            0.0;
            (fixture.shape.num_value_heads * fixture.shape.head_dim * fixture.shape.head_dim)
                as usize
        ];
        let tokens = [
            values(3, 1, 3, 0.25),
            values(3, 2, 5, 0.125),
            values(3, 3, 1, 0.1875),
        ];

        for (token, x) in tokens.iter().enumerate() {
            let (expected_out, expected_history, expected_state) =
                reference_decode(&fixture, x, &reference_history, &reference_state);
            let output = layer
                .decode(&bf16_array(x, &[fixture.shape.hidden_size]), &mut state)
                .unwrap();

            assert_eq!(output.dtype(), Dtype::Bfloat16);
            assert_eq!(output.shape(), [fixture.shape.hidden_size]);
            assert_close(&output.to_vec_cast::<f32>().unwrap(), &expected_out, 0.03);
            assert_eq!(
                state.convolution_history.dtype(),
                Dtype::Bfloat16,
                "token {token}"
            );
            assert_eq!(
                state.convolution_history.to_vec_cast::<f32>().unwrap(),
                expected_history,
                "token {token}"
            );
            assert_eq!(state.recurrent_state.dtype(), Dtype::Float32);
            assert_close(
                &state.recurrent_state.to_vec_exact::<f32>().unwrap(),
                &expected_state,
                0.005,
            );
            reference_history = expected_history;
            reference_state = expected_state;
        }
    }

    fn assert_recurrent_matches_legacy(shape: GatedDeltaNetShape, steps: usize, use_prefill: bool) {
        let heads = shape.num_value_heads as usize;
        let key_heads = shape.num_key_heads as usize;
        let dim = shape.head_dim as usize;
        let a_log = bf16_array(
            &(0..heads)
                .map(|head| head as f32 / 16.0 - 0.5)
                .collect::<Vec<_>>(),
            &[heads as i32],
        );
        let dt_bias = bf16_array(
            &(0..heads)
                .map(|head| 0.5 - head as f32 / 32.0)
                .collect::<Vec<_>>(),
            &[heads as i32],
        );
        let initial = (0..heads * dim * dim)
            .map(|index| ((index * 13 % 257) as f32 - 128.0) / 512.0)
            .collect::<Vec<_>>();
        let mut expected_state =
            Array::from_slice(&initial, &[heads as i32, dim as i32, dim as i32]);
        let mut actual_state = expected_state.clone();

        for step in 0..steps {
            let mut q = (0..key_heads * dim)
                .map(|index| ((index * (step + 3) + 1) % 31) as f32 / 16.0 - 1.0)
                .collect::<Vec<_>>();
            let mut k = (0..key_heads * dim)
                .map(|index| ((index * (step + 5) + 7) % 37) as f32 / 20.0 - 0.9)
                .collect::<Vec<_>>();
            let zero_head = step % key_heads;
            q[zero_head * dim..(zero_head + 1) * dim].fill(0.0);
            k[zero_head * dim..(zero_head + 1) * dim].fill(0.0);
            let q = bf16_array(&q, &[(key_heads * dim) as i32]);
            let k = bf16_array(&k, &[(key_heads * dim) as i32]);
            let v = bf16_array(
                &(0..heads * dim)
                    .map(|index| ((index * 11 + step * 3) % 43) as f32 / 32.0 - 0.5)
                    .collect::<Vec<_>>(),
                &[(heads * dim) as i32],
            );
            let b = bf16_array(
                &(0..heads)
                    .map(|head| (head + step) as f32 / 4.0 - 1.0)
                    .collect::<Vec<_>>(),
                &[heads as i32],
            );
            let a = bf16_array(
                &(0..heads)
                    .map(|head| (head + 2 * step) as f32 / 8.0 - 1.5)
                    .collect::<Vec<_>>(),
                &[heads as i32],
            );
            let expected_q = normalize_and_repeat(&q, &shape).unwrap();
            let expected_k = normalize_and_repeat(&k, &shape).unwrap();
            let decay = decay_factor(&a, &a_log, &dt_bias).unwrap();

            let (next_expected, expected_out) = recurrent_step(
                &expected_state,
                &expected_q,
                &expected_k,
                &v,
                &b,
                &decay,
                &shape,
            )
            .unwrap();
            let (next_actual, actual_out) = if use_prefill {
                prefill_recurrent_step(&actual_state, &q, &k, &v, &b, &a, &a_log, &dt_bias, &shape)
                    .unwrap()
            } else {
                fused_recurrent_step(&actual_state, &q, &k, &v, &b, &a, &a_log, &dt_bias, &shape)
                    .unwrap()
            };

            assert_eq!(next_actual.shape(), [heads as i32, dim as i32, dim as i32]);
            assert_eq!(next_actual.dtype(), Dtype::Float32);
            assert_eq!(actual_out.shape(), [heads as i32, dim as i32]);
            assert_eq!(actual_out.dtype(), Dtype::Float32);
            let actual_state_values = next_actual.to_vec_exact::<f32>().unwrap();
            let expected_state_values = next_expected.to_vec_exact::<f32>().unwrap();
            let actual_out_values = actual_out.to_vec_exact::<f32>().unwrap();
            let expected_out_values = expected_out.to_vec_exact::<f32>().unwrap();
            if use_prefill {
                assert_eq!(actual_state_values, expected_state_values);
                assert_eq!(actual_out_values, expected_out_values);
            } else {
                assert_close(&actual_state_values, &expected_state_values, 2e-5);
                assert_close(&actual_out_values, &expected_out_values, 2e-5);
            }
            expected_state = next_expected;
            actual_state = next_actual;
        }
    }

    #[test]
    fn fused_recurrent_matches_legacy_from_nonzero_state_with_zero_norms_over_multiple_steps() {
        assert_recurrent_matches_legacy(GatedDeltaNetShape::new(3, 2, 4, 4), 4, false);
    }

    #[test]
    fn fused_recurrent_matches_legacy_with_gigachat4_dimensions() {
        assert_recurrent_matches_legacy(GatedDeltaNetShape::GIGACHAT4, 2, false);
    }

    #[test]
    fn prefill_recurrent_decode_matches_legacy_bitwise() {
        assert_recurrent_matches_legacy(GatedDeltaNetShape::GIGACHAT4, 4, true);
    }

    #[test]
    fn fused_prefill_matches_legacy_outputs_and_nonzero_final_state() {
        let shape = GatedDeltaNetShape::GIGACHAT4;
        let tokens = 3_i32;
        let key_width = (shape.num_key_heads * shape.head_dim) as usize;
        let value_width = shape.value_size() as usize;
        let heads = shape.num_value_heads as usize;
        let q = bf16_array(
            &(0..tokens as usize * key_width)
                .map(|index| ((index * 13 + 1) % 257) as f32 / 128.0 - 1.0)
                .collect::<Vec<_>>(),
            &[tokens, shape.num_key_heads * shape.head_dim],
        );
        let k = bf16_array(
            &(0..tokens as usize * key_width)
                .map(|index| ((index * 17 + 7) % 251) as f32 / 128.0 - 1.0)
                .collect::<Vec<_>>(),
            &[tokens, shape.num_key_heads * shape.head_dim],
        );
        let q = normalize_and_repeat(&q, &shape).unwrap();
        let k = normalize_and_repeat(&k, &shape).unwrap();
        let v = bf16_array(
            &(0..tokens as usize * value_width)
                .map(|index| ((index * 11 + 3) % 127) as f32 / 128.0 - 0.5)
                .collect::<Vec<_>>(),
            &[tokens, shape.num_value_heads * shape.head_dim],
        );
        let b = bf16_array(
            &(0..tokens as usize * heads)
                .map(|index| (index % 31) as f32 / 16.0 - 1.0)
                .collect::<Vec<_>>(),
            &[tokens, shape.num_value_heads],
        );
        let a = bf16_array(
            &(0..tokens as usize * heads)
                .map(|index| (index % 37) as f32 / 32.0 - 0.5)
                .collect::<Vec<_>>(),
            &[tokens, shape.num_value_heads],
        );
        let a_log = bf16_array(
            &(0..heads)
                .map(|head| head as f32 / 64.0 - 0.25)
                .collect::<Vec<_>>(),
            &[shape.num_value_heads],
        );
        let dt_bias = bf16_array(
            &(0..heads)
                .map(|head| 0.5 - head as f32 / 64.0)
                .collect::<Vec<_>>(),
            &[shape.num_value_heads],
        );
        let decay = decay_factor(&a, &a_log, &dt_bias).unwrap();
        let initial = Array::from_slice(
            &(0..heads * 128 * 128)
                .map(|index| ((index * 13 % 257) as f32 - 128.0) / 512.0)
                .collect::<Vec<_>>(),
            &[32, 128, 128],
        );
        let mut expected_state = initial.clone();
        let mut expected_outputs = Vec::new();
        for token in 0..tokens {
            let (next, out) = recurrent_step(
                &expected_state,
                &q.try_index(token).unwrap(),
                &k.try_index(token).unwrap(),
                &v.try_index(token).unwrap(),
                &b.try_index(token).unwrap(),
                &decay.try_index(token).unwrap(),
                &shape,
            )
            .unwrap();
            expected_state = next;
            expected_outputs.push(out);
        }
        let expected_out = ops::stack(&expected_outputs, 0).unwrap();

        let (actual_state, actual_out) =
            fused_recurrent_prefill(&initial, &q, &k, &v, &b, &decay, &shape).unwrap();

        assert_eq!(actual_state.shape(), [32, 128, 128]);
        assert_eq!(actual_state.dtype(), Dtype::Float32);
        assert_eq!(actual_out.shape(), [tokens, 32, 128]);
        assert_eq!(actual_out.dtype(), Dtype::Float32);
        let actual_values = actual_state.to_vec_exact::<f32>().unwrap();
        let expected_values = expected_state.to_vec_exact::<f32>().unwrap();
        for (index, (&actual, &expected)) in actual_values.iter().zip(&expected_values).enumerate()
        {
            assert_eq!(actual, expected, "state element {index}");
        }
        let actual_values = actual_out.to_vec_exact::<f32>().unwrap();
        let expected_values = expected_out.to_vec_exact::<f32>().unwrap();
        for (index, (&actual, &expected)) in actual_values.iter().zip(&expected_values).enumerate()
        {
            assert_eq!(actual, expected, "output element {index}");
        }
        assert!(
            actual_state
                .to_vec_exact::<f32>()
                .unwrap()
                .iter()
                .all(|x| x.is_finite())
        );
        assert!(
            actual_out
                .to_vec_exact::<f32>()
                .unwrap()
                .iter()
                .all(|x| x.is_finite())
        );
    }

    struct PreparedPrefill {
        initial: Array,
        q: Array,
        k: Array,
        v: Array,
        b: Array,
        log_decay: Array,
        decay: Array,
    }

    fn prepared_gigachat_prefill(
        tokens: i32,
        decay_profile: &str,
        zero_norm_heads: bool,
    ) -> PreparedPrefill {
        let shape = GatedDeltaNetShape::GIGACHAT4;
        let key_width = (shape.num_key_heads * shape.head_dim) as usize;
        let value_width = shape.value_size() as usize;
        let heads = shape.num_value_heads as usize;
        let mut q = (0..tokens as usize * key_width)
            .map(|index| ((index * 13 + 1) % 257) as f32 / 128.0 - 1.0)
            .collect::<Vec<_>>();
        let mut k = (0..tokens as usize * key_width)
            .map(|index| ((index * 17 + 7) % 251) as f32 / 128.0 - 1.0)
            .collect::<Vec<_>>();
        if zero_norm_heads {
            q[..shape.head_dim as usize].fill(0.0);
            k[shape.head_dim as usize..2 * shape.head_dim as usize].fill(0.0);
        }
        let q = normalize_and_repeat(
            &bf16_array(&q, &[tokens, shape.num_key_heads * shape.head_dim]),
            &shape,
        )
        .unwrap();
        let k = normalize_and_repeat(
            &bf16_array(&k, &[tokens, shape.num_key_heads * shape.head_dim]),
            &shape,
        )
        .unwrap();
        let v = bf16_array(
            &(0..tokens as usize * value_width)
                .map(|index| ((index * 11 + 3) % 127) as f32 / 128.0 - 0.5)
                .collect::<Vec<_>>(),
            &[tokens, shape.num_value_heads * shape.head_dim],
        );
        let b = bf16_array(
            &(0..tokens as usize * heads)
                .map(|index| (index % 31) as f32 / 4.0 - 4.0)
                .collect::<Vec<_>>(),
            &[tokens, shape.num_value_heads],
        );
        let a = match decay_profile {
            "strong" => vec![20.0; tokens as usize * heads],
            "weak" => vec![-12.0; tokens as usize * heads],
            "normal" => (0..tokens as usize * heads)
                .map(|index| (index % 37) as f32 / 32.0 - 0.5)
                .collect::<Vec<_>>(),
            _ => panic!("unknown decay profile"),
        };
        let a = bf16_array(&a, &[tokens, shape.num_value_heads]);
        let a_log = bf16_array(
            &(0..heads)
                .map(|head| match decay_profile {
                    "normal" => head as f32 / 64.0 - 0.25,
                    _ => 0.0,
                })
                .collect::<Vec<_>>(),
            &[shape.num_value_heads],
        );
        let dt_bias = bf16_array(
            &(0..heads)
                .map(|head| match decay_profile {
                    "normal" => 0.5 - head as f32 / 64.0,
                    _ => 0.0,
                })
                .collect::<Vec<_>>(),
            &[shape.num_value_heads],
        );
        let log_decay = decay_log_factor(&a, &a_log, &dt_bias).unwrap();
        let decay = decay_factor(&a, &a_log, &dt_bias).unwrap();
        let initial = Array::from_slice(
            &(0..heads * 128 * 128)
                .map(|index| ((index * 13 % 257) as f32 - 128.0) / 512.0)
                .collect::<Vec<_>>(),
            &[32, 128, 128],
        );
        PreparedPrefill {
            initial,
            q,
            k,
            v,
            b,
            log_decay,
            decay,
        }
    }

    fn serial_prepared_prefill(input: &PreparedPrefill) -> (Array, Array) {
        let shape = GatedDeltaNetShape::GIGACHAT4;
        let tokens = input.q.shape()[0];
        let mut state = input.initial.clone();
        let mut outputs = Vec::with_capacity(tokens as usize);
        for token in 0..tokens {
            let (next, out) = recurrent_step(
                &state,
                &input.q.try_index(token).unwrap(),
                &input.k.try_index(token).unwrap(),
                &input.v.try_index(token).unwrap(),
                &input.b.try_index(token).unwrap(),
                &input.decay.try_index(token).unwrap(),
                &shape,
            )
            .unwrap();
            state = next;
            outputs.push(out);
        }
        (state, ops::stack(&outputs, 0).unwrap())
    }

    struct ProloguePrefill {
        initial: Array,
        conv: Array,
        a: Array,
        b: Array,
        a_log: Array,
        dt_bias: Array,
    }

    fn prologue_gigachat_prefill(tokens: i32, decay_profile: &str) -> ProloguePrefill {
        let shape = GatedDeltaNetShape::GIGACHAT4;
        let tokens_usize = tokens as usize;
        let key_width = (shape.num_key_heads * shape.head_dim) as usize;
        let mixed_size = shape.mixed_size() as usize;
        let heads = shape.num_value_heads as usize;
        let dim = shape.head_dim as usize;
        let mut conv = vec![0.0; tokens_usize * mixed_size];
        for token in 0..tokens_usize {
            let row = &mut conv[token * mixed_size..(token + 1) * mixed_size];
            for (index, value) in row[..key_width].iter_mut().enumerate() {
                *value = ((index * 13 + token * 7 + 1) % 257) as f32 / 128.0 - 1.0;
            }
            for (index, value) in row[key_width..2 * key_width].iter_mut().enumerate() {
                *value = ((index * 17 + token * 11 + 7) % 251) as f32 / 128.0 - 1.0;
            }
            for (index, value) in row[2 * key_width..].iter_mut().enumerate() {
                *value = ((index * 11 + token * 5 + 3) % 127) as f32 / 128.0 - 0.5;
            }
            let q_zero_head = token % shape.num_key_heads as usize;
            let k_zero_head = (token + 1) % shape.num_key_heads as usize;
            row[q_zero_head * dim..(q_zero_head + 1) * dim].fill(0.0);
            row[key_width + k_zero_head * dim..key_width + (k_zero_head + 1) * dim].fill(0.0);
        }
        let a = match decay_profile {
            "strong" => vec![20.0; tokens_usize * heads],
            "weak" => vec![-12.0; tokens_usize * heads],
            "normal" => (0..tokens_usize * heads)
                .map(|index| (index % 37) as f32 / 32.0 - 0.5)
                .collect::<Vec<_>>(),
            _ => panic!("unknown decay profile"),
        };
        let initial = Array::from_slice(
            &(0..heads * dim * dim)
                .map(|index| ((index * 13 % 257) as f32 - 128.0) / 512.0)
                .collect::<Vec<_>>(),
            &[shape.num_value_heads, shape.head_dim, shape.head_dim],
        );
        ProloguePrefill {
            initial,
            conv: bf16_array(&conv, &[tokens, shape.mixed_size()]),
            a: bf16_array(&a, &[tokens, shape.num_value_heads]),
            b: bf16_array(
                &(0..tokens_usize * heads)
                    .map(|index| (index % 31) as f32 / 4.0 - 4.0)
                    .collect::<Vec<_>>(),
                &[tokens, shape.num_value_heads],
            ),
            a_log: bf16_array(
                &(0..heads)
                    .map(|head| match decay_profile {
                        "normal" => head as f32 / 64.0 - 0.25,
                        _ => 0.0,
                    })
                    .collect::<Vec<_>>(),
                &[shape.num_value_heads],
            ),
            dt_bias: bf16_array(
                &(0..heads)
                    .map(|head| match decay_profile {
                        "normal" => 0.5 - head as f32 / 64.0,
                        _ => 0.0,
                    })
                    .collect::<Vec<_>>(),
                &[shape.num_value_heads],
            ),
        }
    }

    fn existing_prefill_prologue(input: &ProloguePrefill) -> FusedPrefillPrologue {
        let shape = GatedDeltaNetShape::GIGACHAT4;
        let mut conv = input.conv.split_at_indices(&[2_048, 4_096], 1).unwrap();
        let q = normalize_and_repeat(&conv.remove(0), &shape).unwrap();
        let k = normalize_and_repeat(&conv.remove(0), &shape).unwrap();
        FusedPrefillPrologue {
            q,
            k,
            decay: decay_factor(&input.a, &input.a_log, &input.dt_bias).unwrap(),
            beta: nn::sigmoid(&input.b).unwrap(),
        }
    }

    fn prepared_prologue_prefill(
        input: &ProloguePrefill,
        prepared: &FusedPrefillPrologue,
    ) -> PreparedPrefill {
        PreparedPrefill {
            initial: input.initial.clone(),
            q: prepared.q.clone(),
            k: prepared.k.clone(),
            v: input.conv.try_index((.., 4_096..)).unwrap(),
            b: input.b.clone(),
            log_decay: decay_log_factor(&input.a, &input.a_log, &input.dt_bias).unwrap(),
            decay: prepared.decay.clone(),
        }
    }

    fn assert_exact_f32(actual: &Array, expected: &Array, context: &str) {
        let actual = actual.to_vec_exact::<f32>().unwrap();
        let expected = expected.to_vec_exact::<f32>().unwrap();
        assert!(actual.iter().all(|value| value.is_finite()), "{context}");
        if let Some(index) = actual
            .iter()
            .zip(&expected)
            .position(|(actual, expected)| actual != expected)
        {
            panic!(
                "{context}: element {index}: got {:#010x} ({:.9}), expected {:#010x} ({:.9})",
                actual[index].to_bits(),
                actual[index],
                expected[index].to_bits(),
                expected[index],
            );
        }
    }

    fn assert_recurrent_exact(actual: &(Array, Array), expected: &(Array, Array), context: &str) {
        assert_eq!(actual.0.dtype(), Dtype::Float32, "{context}");
        assert_eq!(actual.1.dtype(), Dtype::Float32, "{context}");
        assert_exact_f32(&actual.0, &expected.0, context);
        let actual_out = actual.1.as_dtype(Dtype::Bfloat16).unwrap();
        let expected_out = expected.1.as_dtype(Dtype::Bfloat16).unwrap();
        assert_eq!(actual_out.dtype(), Dtype::Bfloat16, "{context}");
        assert_eq!(
            actual_out.to_vec_cast::<f32>().unwrap(),
            expected_out.to_vec_cast::<f32>().unwrap(),
            "{context}: final BF16 output"
        );
    }

    fn assert_prologue_arrays_exact(
        actual: &FusedPrefillPrologue,
        expected: &FusedPrefillPrologue,
        context: &str,
    ) {
        assert_eq!(actual.q.dtype(), Dtype::Float32, "{context}");
        assert_eq!(actual.k.dtype(), Dtype::Float32, "{context}");
        assert_eq!(actual.decay.dtype(), Dtype::Float32, "{context}");
        assert_eq!(actual.beta.dtype(), Dtype::Bfloat16, "{context}");
        assert_exact_f32(&actual.q, &expected.q, &format!("{context}: Q"));
        assert_exact_f32(&actual.k, &expected.k, &format!("{context}: K"));
        assert_exact_f32(&actual.decay, &expected.decay, &format!("{context}: decay"));
        assert_eq!(
            actual.beta.to_vec_cast::<f32>().unwrap(),
            expected.beta.to_vec_cast::<f32>().unwrap(),
            "{context}: beta"
        );
    }

    fn prologue_slice(input: &ProloguePrefill, range: std::ops::Range<i32>) -> ProloguePrefill {
        ProloguePrefill {
            initial: input.initial.clone(),
            conv: input.conv.try_index((range.clone(), ..)).unwrap(),
            a: input.a.try_index((range.clone(), ..)).unwrap(),
            b: input.b.try_index((range, ..)).unwrap(),
            a_log: input.a_log.clone(),
            dt_bias: input.dt_bias.clone(),
        }
    }

    fn assert_fused_prologue_prefill(input: &ProloguePrefill, context: &str) {
        assert!(
            input
                .initial
                .to_vec_exact::<f32>()
                .unwrap()
                .iter()
                .any(|value| *value != 0.0),
            "{context}: nonzero prefix"
        );
        let expected = existing_prefill_prologue(input);
        let actual = fused_prefill_prologue(
            &input.conv,
            &input.a,
            &input.b,
            &input.a_log,
            &input.dt_bias,
        )
        .unwrap();
        assert_prologue_arrays_exact(&actual, &expected, context);
        let expected_prepared = prepared_prologue_prefill(input, &expected);
        let actual_prepared = prepared_prologue_prefill(input, &actual);

        let expected_fused = fused_recurrent_prefill(
            &expected_prepared.initial,
            &expected_prepared.q,
            &expected_prepared.k,
            &expected_prepared.v,
            &expected_prepared.b,
            &expected_prepared.decay,
            &GatedDeltaNetShape::GIGACHAT4,
        )
        .unwrap();
        let actual_fused = fused_recurrent_prefill_with_beta(
            &actual_prepared.initial,
            &actual_prepared.q,
            &actual_prepared.k,
            &actual_prepared.v,
            &actual.beta,
            &actual_prepared.decay,
            &GatedDeltaNetShape::GIGACHAT4,
        )
        .unwrap();
        assert_recurrent_exact(&actual_fused, &expected_fused, &format!("{context}: fused"));

        let expected_legacy = serial_prepared_prefill(&expected_prepared);
        let actual_legacy = serial_prepared_prefill(&actual_prepared);
        assert_recurrent_exact(
            &actual_legacy,
            &expected_legacy,
            &format!("{context}: legacy"),
        );
        assert_recurrent_exact(
            &actual_fused,
            &expected_legacy,
            &format!("{context}: fused versus legacy"),
        );
    }

    #[test]
    fn fused_prefill_prologue_matches_existing_at_gigachat_lengths_and_recurrent_modes() {
        for tokens in [1, 2, 5, 8, 64, 127, 128, 129] {
            let input = prologue_gigachat_prefill(tokens, "normal");
            assert_fused_prologue_prefill(&input, &format!("length {tokens}"));
        }
    }

    #[test]
    fn fused_prefill_prologue_matches_existing_with_strong_and_weak_decay() {
        for profile in ["strong", "weak"] {
            for tokens in [5, 129] {
                let input = prologue_gigachat_prefill(tokens, profile);
                assert_fused_prologue_prefill(&input, &format!("{profile}, length {tokens}"));
            }
        }
    }

    #[test]
    fn fused_prefill_prologue_decay_matches_wide_bf16_values() {
        let tokens = 512;
        let mut input = prologue_gigachat_prefill(tokens, "normal");
        input.a = bf16_array(&diverse_values(tokens as usize * 32, 101), &[tokens, 32]);
        input.a_log = bf16_array(&diverse_values(32, 102), &[32]);
        input.dt_bias = bf16_array(&diverse_values(32, 103), &[32]);
        let expected = decay_factor(&input.a, &input.a_log, &input.dt_bias).unwrap();
        let actual = fused_prefill_prologue(
            &input.conv,
            &input.a,
            &input.b,
            &input.a_log,
            &input.dt_bias,
        )
        .unwrap();
        let actual_values = actual.decay.to_vec_exact::<f32>().unwrap();
        let expected_values = expected.to_vec_exact::<f32>().unwrap();
        if let Some(index) = actual_values
            .iter()
            .zip(&expected_values)
            .position(|(actual, expected)| actual != expected)
        {
            panic!(
                "element {index}: got {:#010x} ({:.9}), expected {:#010x} ({:.9}); a={:?}, a_log={:?}, dt_bias={:?}",
                actual_values[index].to_bits(),
                actual_values[index],
                expected_values[index].to_bits(),
                expected_values[index],
                input.a.to_vec_cast::<f32>().unwrap()[index],
                input.a_log.to_vec_cast::<f32>().unwrap()[index % 32],
                input.dt_bias.to_vec_cast::<f32>().unwrap()[index % 32],
            );
        }
    }

    #[test]
    fn fused_chunked_prologue_matches_separate_inputs_and_recurrence_bitwise() {
        let input = prologue_gigachat_prefill(129, "normal");
        let expected = existing_prefill_prologue(&input);
        let expected_log = decay_log_factor(&input.a, &input.a_log, &input.dt_bias).unwrap();
        let actual = fused_prefill_prologue_impl(
            &input.conv,
            &input.a,
            &input.b,
            &input.a_log,
            &input.dt_bias,
            true,
        )
        .unwrap();
        assert_exact_f32(&actual.q, &expected.q, "chunked Q");
        assert_exact_f32(&actual.k, &expected.k, "chunked K");
        assert_exact_f32(&actual.decay, &expected_log, "chunked log-decay");
        assert_eq!(
            actual.beta.to_vec_exact::<bf16>().unwrap(),
            expected.beta.to_vec_exact::<bf16>().unwrap()
        );
        let v = input.conv.try_index((.., 4_096..)).unwrap();
        let expected_recurrent = chunked_recurrent_prefill(
            &input.initial,
            &expected.q,
            &expected.k,
            &v,
            &input.b,
            &expected_log,
            &GatedDeltaNetShape::GIGACHAT4,
        )
        .unwrap();
        let actual_recurrent = chunked_recurrent_prefill_with_beta(
            &input.initial,
            &actual.q,
            &actual.k,
            &v,
            &actual.beta,
            &actual.decay,
            &GatedDeltaNetShape::GIGACHAT4,
        )
        .unwrap();
        assert_recurrent_exact(&actual_recurrent, &expected_recurrent, "chunked prologue");
    }

    #[test]
    fn fused_prefill_prologue_matches_existing_across_ragged_partitions() {
        let input = prologue_gigachat_prefill(129, "normal");
        let expected = existing_prefill_prologue(&input);
        let expected = prepared_prologue_prefill(&input, &expected);
        let expected = fused_recurrent_prefill(
            &expected.initial,
            &expected.q,
            &expected.k,
            &expected.v,
            &expected.b,
            &expected.decay,
            &GatedDeltaNetShape::GIGACHAT4,
        )
        .unwrap();
        for partition in [
            &[129_i32][..],
            &[128, 1][..],
            &[127, 2][..],
            &[64, 64, 1][..],
            &[1, 2, 5, 8, 64, 31, 17, 1][..],
        ] {
            let mut state = input.initial.clone();
            let mut outputs = Vec::new();
            let mut offset = 0;
            for &length in partition {
                let chunk = prologue_slice(&input, offset..offset + length);
                let prepared = fused_prefill_prologue(
                    &chunk.conv,
                    &chunk.a,
                    &chunk.b,
                    &chunk.a_log,
                    &chunk.dt_bias,
                )
                .unwrap();
                let chunk = prepared_prologue_prefill(&chunk, &prepared);
                let (next, out) = fused_recurrent_prefill_with_beta(
                    &state,
                    &chunk.q,
                    &chunk.k,
                    &chunk.v,
                    &prepared.beta,
                    &chunk.decay,
                    &GatedDeltaNetShape::GIGACHAT4,
                )
                .unwrap();
                state = next;
                outputs.push(out.as_dtype(Dtype::Bfloat16).unwrap());
                offset += length;
            }
            assert_eq!(offset, 129);
            let output = ops::concatenate(&outputs.iter().collect::<Vec<_>>(), 0).unwrap();
            let expected_out = expected.1.as_dtype(Dtype::Bfloat16).unwrap();
            assert_exact_f32(&state, &expected.0, &format!("partition {partition:?}"));
            assert_eq!(
                output.to_vec_cast::<f32>().unwrap(),
                expected_out.to_vec_cast::<f32>().unwrap(),
                "partition {partition:?}: final BF16 output"
            );
        }

        let input = prologue_gigachat_prefill(8, "normal");
        let expected = existing_prefill_prologue(&input);
        let expected = prepared_prologue_prefill(&input, &expected);
        let expected = serial_prepared_prefill(&expected);
        for partition in [&[1_i32, 2, 5][..], &[5, 2, 1][..], &[3, 1, 4][..]] {
            let mut state = input.initial.clone();
            let mut outputs = Vec::new();
            let mut offset = 0;
            for &length in partition {
                let chunk = prologue_slice(&input, offset..offset + length);
                let prepared = fused_prefill_prologue(
                    &chunk.conv,
                    &chunk.a,
                    &chunk.b,
                    &chunk.a_log,
                    &chunk.dt_bias,
                )
                .unwrap();
                let mut chunk = prepared_prologue_prefill(&chunk, &prepared);
                chunk.initial = state;
                let (next, out) = serial_prepared_prefill(&chunk);
                state = next;
                outputs.push(out.as_dtype(Dtype::Bfloat16).unwrap());
                offset += length;
            }
            let output = ops::concatenate(&outputs.iter().collect::<Vec<_>>(), 0).unwrap();
            let expected_out = expected.1.as_dtype(Dtype::Bfloat16).unwrap();
            assert_exact_f32(
                &state,
                &expected.0,
                &format!("legacy partition {partition:?}"),
            );
            assert_eq!(
                output.to_vec_cast::<f32>().unwrap(),
                expected_out.to_vec_cast::<f32>().unwrap(),
                "legacy partition {partition:?}: final BF16 output"
            );
        }
    }

    fn assert_chunked_matches_serial(input: &PreparedPrefill, context: &str) {
        let (expected_state, expected_out) = serial_prepared_prefill(input);
        let (actual_state, actual_out) = chunked_recurrent_prefill(
            &input.initial,
            &input.q,
            &input.k,
            &input.v,
            &input.b,
            &input.log_decay,
            &GatedDeltaNetShape::GIGACHAT4,
        )
        .unwrap();
        assert_eq!(actual_state.dtype(), Dtype::Float32);
        assert_eq!(actual_out.dtype(), Dtype::Float32);
        assert_eq!(actual_state.shape(), [32, 128, 128]);
        assert_eq!(actual_out.shape(), expected_out.shape());
        let actual_state_values = actual_state.to_vec_exact::<f32>().unwrap();
        let expected_state_values = expected_state.to_vec_exact::<f32>().unwrap();
        let actual_out_values = actual_out.to_vec_exact::<f32>().unwrap();
        let expected_out_values = expected_out.to_vec_exact::<f32>().unwrap();
        assert!(actual_state_values.iter().all(|value| value.is_finite()));
        assert!(actual_out_values.iter().all(|value| value.is_finite()));
        assert_close(&actual_state_values, &expected_state_values, 1e-5);
        assert_close(&actual_out_values, &expected_out_values, 1e-5);
        assert!(
            actual_state_values
                .iter()
                .zip(&expected_state_values)
                .any(|(actual, expected)| actual != expected),
            "{context}: test must not require bitwise identity"
        );
    }

    #[test]
    fn chunked_prefill_without_decay_isolates_the_wy_update() {
        let mut input = prepared_gigachat_prefill(2, "normal", false);
        input.log_decay = Array::zeros::<f32>(&[2, 32]).unwrap();
        input.decay = Array::ones::<f32>(&[2, 32]).unwrap();
        input.initial = Array::zeros::<f32>(&[32, 128, 128]).unwrap();
        assert_chunked_matches_serial(&input, "no decay");
    }

    #[test]
    fn chunked_prefill_matches_serial_at_chunk_boundaries_and_ragged_tails() {
        for tokens in [1, 2, 3, 4, 7, 8, 9, 17] {
            let input = prepared_gigachat_prefill(tokens, "normal", true);
            assert_chunked_matches_serial(&input, &format!("length {tokens}"));
        }
    }

    #[test]
    fn chunked_prefill_handles_strong_and_weak_decay() {
        for profile in ["strong", "weak"] {
            let input = prepared_gigachat_prefill(17, profile, true);
            assert!(
                input
                    .log_decay
                    .to_vec_exact::<f32>()
                    .unwrap()
                    .iter()
                    .all(|x| *x <= 0.0)
            );
            assert_chunked_matches_serial(&input, profile);
        }
    }

    #[test]
    fn chunked_prefill_matches_serial_across_outer_partitions() {
        let input = prepared_gigachat_prefill(19, "normal", true);
        let tokens = input.q.shape()[0];
        for partition in [&[19_i32][..], &[8, 8, 3][..], &[1, 7, 9, 2][..]] {
            assert_eq!(partition.iter().sum::<i32>(), tokens);
            let mut state = input.initial.clone();
            let mut outputs = Vec::new();
            let mut offset = 0;
            for &length in partition {
                let range = offset..offset + length;
                let (next, out) = chunked_recurrent_prefill(
                    &state,
                    &input.q.try_index((range.clone(), .., ..)).unwrap(),
                    &input.k.try_index((range.clone(), .., ..)).unwrap(),
                    &input.v.try_index((range.clone(), ..)).unwrap(),
                    &input.b.try_index((range.clone(), ..)).unwrap(),
                    &input.log_decay.try_index((range, ..)).unwrap(),
                    &GatedDeltaNetShape::GIGACHAT4,
                )
                .unwrap();
                state = next;
                outputs.push(out);
                offset += length;
            }
            let (expected_state, expected_out) = serial_prepared_prefill(&input);
            let actual_out = ops::concatenate(&outputs.iter().collect::<Vec<_>>(), 0).unwrap();
            assert_close(
                &state.to_vec_exact::<f32>().unwrap(),
                &expected_state.to_vec_exact::<f32>().unwrap(),
                1e-5,
            );
            assert_close(
                &actual_out.to_vec_exact::<f32>().unwrap(),
                &expected_out.to_vec_exact::<f32>().unwrap(),
                1e-5,
            );
            assert!(
                state
                    .to_vec_exact::<f32>()
                    .unwrap()
                    .iter()
                    .all(|x| x.is_finite())
            );
            assert!(
                actual_out
                    .to_vec_exact::<f32>()
                    .unwrap()
                    .iter()
                    .all(|x| x.is_finite())
            );
        }
    }

    fn assert_prefill_matches_decode(
        layer: &GatedDeltaNet,
        prefix_state: &GatedDeltaNetState,
        tokens: &[Vec<f32>],
        chunk_len: usize,
    ) {
        let shape = layer.shape;
        let mut expected_state = prefix_state.clone();
        let expected_outputs = tokens[..chunk_len]
            .iter()
            .map(|x| {
                layer
                    .decode(&bf16_array(x, &[shape.hidden_size]), &mut expected_state)
                    .unwrap()
            })
            .collect::<Vec<_>>();
        let expected_output = ops::stack(&expected_outputs, 0).unwrap();

        let mut actual_state = prefix_state.clone();
        let input = bf16_array(
            &tokens[..chunk_len].concat(),
            &[chunk_len as i32, shape.hidden_size],
        );
        let actual_output = layer
            .prefill_chunk(&input, &mut actual_state, chunk_len)
            .unwrap();

        assert_eq!(actual_output.dtype(), Dtype::Bfloat16);
        assert_eq!(actual_output.shape(), [chunk_len as i32, shape.hidden_size]);
        assert_eq!(
            actual_output.to_vec_cast::<f32>().unwrap(),
            expected_output.to_vec_cast::<f32>().unwrap(),
            "output mismatch for chunk length {chunk_len}"
        );
        assert_eq!(actual_state.convolution_history.dtype(), Dtype::Bfloat16);
        assert_eq!(
            actual_state.convolution_history.shape(),
            [GDN_CONV_KERNEL_SIZE - 1, shape.mixed_size()]
        );
        assert_eq!(
            actual_state
                .convolution_history
                .to_vec_cast::<f32>()
                .unwrap(),
            expected_state
                .convolution_history
                .to_vec_cast::<f32>()
                .unwrap(),
            "history mismatch for chunk length {chunk_len}"
        );
        assert_eq!(actual_state.recurrent_state.dtype(), Dtype::Float32);
        assert_eq!(
            actual_state.recurrent_state.shape(),
            [shape.num_value_heads, shape.head_dim, shape.head_dim]
        );
        assert_close(
            &actual_state.recurrent_state.to_vec_exact::<f32>().unwrap(),
            &expected_state
                .recurrent_state
                .to_vec_exact::<f32>()
                .unwrap(),
            2e-6,
        );
        assert!(
            actual_output
                .to_vec_cast::<f32>()
                .unwrap()
                .iter()
                .all(|x| x.is_finite())
        );
        assert!(
            actual_state
                .convolution_history
                .to_vec_cast::<f32>()
                .unwrap()
                .iter()
                .all(|x| x.is_finite())
        );
        assert!(
            actual_state
                .recurrent_state
                .to_vec_exact::<f32>()
                .unwrap()
                .iter()
                .all(|x| x.is_finite())
        );
    }

    #[test]
    fn prefill_chunk_matches_repeated_decode_for_all_lengths_from_nonzero_state() {
        let fixture = Fixture::new();
        let layer = GatedDeltaNet::new(fixture.weights(), fixture.shape);
        let mut prefix_state = layer.initial_state().unwrap();
        for token in 0..3 {
            let x = values(
                fixture.shape.hidden_size as usize,
                token + 1,
                token + 2,
                0.1875,
            );
            layer
                .decode(
                    &bf16_array(&x, &[fixture.shape.hidden_size]),
                    &mut prefix_state,
                )
                .unwrap();
        }
        assert!(
            prefix_state
                .convolution_history
                .to_vec_cast::<f32>()
                .unwrap()
                .iter()
                .any(|&x| x != 0.0)
        );
        assert!(
            prefix_state
                .recurrent_state
                .to_vec_exact::<f32>()
                .unwrap()
                .iter()
                .any(|&x| x != 0.0)
        );

        let tokens = (0..5)
            .map(|token| {
                values(
                    fixture.shape.hidden_size as usize,
                    token + 2,
                    2 * token + 1,
                    0.125,
                )
            })
            .collect::<Vec<_>>();
        for chunk_len in 1..=5 {
            assert_prefill_matches_decode(&layer, &prefix_state, &tokens, chunk_len);
        }
    }

    #[test]
    fn prefill_chunk_matches_decode_with_gigachat4_dimensions() {
        let shape = GatedDeltaNetShape::GIGACHAT4;
        let layer = GatedDeltaNet::new(
            GatedDeltaNetWeights {
                in_proj_qkvz: Linear::Dense {
                    weight: Array::zeros::<bf16>(&[shape.qkvz_size(), shape.hidden_size]).unwrap(),
                },
                in_proj_ba: Linear::Dense {
                    weight: Array::zeros::<bf16>(&[shape.ba_size(), shape.hidden_size]).unwrap(),
                },
                conv1d_weight: Array::zeros::<bf16>(&[shape.mixed_size(), 1, GDN_CONV_KERNEL_SIZE])
                    .unwrap(),
                a_log: Array::zeros::<bf16>(&[shape.num_value_heads]).unwrap(),
                dt_bias: Array::zeros::<bf16>(&[shape.num_value_heads]).unwrap(),
                norm_weight: Array::zeros::<bf16>(&[shape.head_dim]).unwrap(),
                out_proj: Linear::Dense {
                    weight: Array::zeros::<bf16>(&[shape.hidden_size, shape.value_size()]).unwrap(),
                },
            },
            shape,
        );
        let prefix_state = GatedDeltaNetState {
            convolution_history: bf16_array(
                &values(3 * shape.mixed_size() as usize, 7, 1, 0.125),
                &[GDN_CONV_KERNEL_SIZE - 1, shape.mixed_size()],
            ),
            recurrent_state: Array::from_slice(
                &values(
                    (shape.num_value_heads * shape.head_dim * shape.head_dim) as usize,
                    11,
                    3,
                    0.001,
                ),
                &[shape.num_value_heads, shape.head_dim, shape.head_dim],
            ),
        };
        let tokens = (0..5)
            .map(|token| values(shape.hidden_size as usize, token + 2, 2 * token + 1, 0.125))
            .collect::<Vec<_>>();

        for chunk_len in 1..=5 {
            assert_prefill_matches_decode(&layer, &prefix_state, &tokens, chunk_len);
        }
    }

    #[test]
    fn repeated_decode_produces_finite_output_and_state() {
        let fixture = Fixture::new();
        let layer = GatedDeltaNet::new(fixture.weights(), fixture.shape);
        let mut state = layer.initial_state().unwrap();

        for token in 0..8 {
            let x = bf16_array(&[0.25 * token as f32, -0.5, 0.125 * token as f32], &[3]);
            let output = layer.decode(&x, &mut state).unwrap();
            assert!(
                output
                    .to_vec_cast::<f32>()
                    .unwrap()
                    .iter()
                    .all(|x| x.is_finite())
            );
            assert!(
                state
                    .convolution_history
                    .to_vec_cast::<f32>()
                    .unwrap()
                    .iter()
                    .all(|x| x.is_finite())
            );
            assert!(
                state
                    .recurrent_state
                    .to_vec_exact::<f32>()
                    .unwrap()
                    .iter()
                    .all(|x| x.is_finite())
            );
        }
    }

    #[test]
    fn gigachat4_shape_matches_legacy_projection_dimensions() {
        let shape = GatedDeltaNetShape::GIGACHAT4;
        assert_eq!(shape.hidden_size, 2560);
        assert_eq!(shape.qkvz_size(), 12_288);
        assert_eq!(shape.ba_size(), 64);
        assert_eq!(shape.mixed_size(), 8_192);
        assert_eq!(shape.value_size(), 4_096);
        assert_eq!(shape.head_repeat(), 2);
    }
}
