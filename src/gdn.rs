mod kernels;
mod metal;

use kernels::{
    direct_convolution_chunk_impl, direct_convolution_chunk_qkvz, direct_convolution_step,
    fused_decode_head, metal_gated_output_norm,
};

/// Compiles the shared-work C=8 GDN recurrence before the first prompt.
pub(crate) fn prewarm_chunked_recurrence() {
    if !chunked_recurrence_shared_enabled() {
        return;
    }
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        let sgs = chunked_recurrence_sgs();
        let Ok(state) = Array::zeros::<f32>(&[32, 128, 128]) else {
            return;
        };
        let Ok(q) = Array::zeros::<f32>(&[1, 32, 128]) else {
            return;
        };
        let Ok(k) = Array::zeros::<f32>(&[1, 32, 128]) else {
            return;
        };
        let Ok(v) = Array::zeros::<half::bf16>(&[1, 32 * 128]) else {
            return;
        };
        let Ok(beta) = Array::zeros::<half::bf16>(&[1, 32]) else {
            return;
        };
        let Ok(log_decay) = Array::zeros::<f32>(&[1, 32]) else {
            return;
        };
        if let Ok((state, out)) = chunked_recurrent_prefill_with_beta_variant(
            &state,
            &q,
            &k,
            &v,
            &beta,
            &log_decay,
            &GatedDeltaNetShape::GIGACHAT4,
            true,
            sgs,
        ) {
            let _ = transforms::eval([&state, &out]);
        }
    });
}

/// Compiles the mapped vectorized GDN prefill convolution before the first prompt.
pub(crate) fn prewarm_mapped_convolution() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        let shape = GatedDeltaNetShape::GIGACHAT4;
        let Ok(history) =
            Array::zeros::<half::bf16>(&[GDN_CONV_KERNEL_SIZE - 1, shape.mixed_size()])
        else {
            return;
        };
        let Ok(qkvz) = Array::zeros::<half::bf16>(&[1, shape.qkvz_size()]) else {
            return;
        };
        let Ok(weights) =
            Array::zeros::<half::bf16>(&[shape.mixed_size(), 1, GDN_CONV_KERNEL_SIZE])
        else {
            return;
        };
        if let Ok((conv, history)) =
            direct_convolution_chunk_qkvz(&history, &qkvz, &weights, &shape)
        {
            let _ = transforms::eval([&conv, &history]);
        }
    });
}

pub(crate) fn prewarm_prefill_prologue() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        for log_decay in [false, true] {
            let Ok(conv) = Array::zeros::<half::bf16>(&[1, 8192]) else {
                return;
            };
            let Ok(a) = Array::zeros::<half::bf16>(&[1, 32]) else {
                return;
            };
            let Ok(b) = Array::zeros::<half::bf16>(&[1, 32]) else {
                return;
            };
            let Ok(a_log) = Array::zeros::<half::bf16>(&[32]) else {
                return;
            };
            let Ok(dt_bias) = Array::zeros::<half::bf16>(&[32]) else {
                return;
            };
            if let Ok(FusedPrefillPrologue { q, k, decay, beta }) =
                fused_prefill_prologue_impl(&conv, &a, &b, &a_log, &dt_bias, log_decay)
            {
                let _ = transforms::eval([&q, &k, &decay, &beta]);
            }
        }
    });
}

use std::cell::Cell;

use mlx_rs::{
    Array, Dtype,
    error::Result,
    fast::{self, MetalKernel, MetalKernelOptions, MetalKernelOutput, TemplateArg},
    nn,
    ops::{self, indexing::TryIndexOp},
    transforms,
};

use crate::ops::{CompiledArrayGraph, Linear, RMS_EPSILON, silu};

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
    decode_prework: bool,
    decode_prework_params: bool,
    decode_output_metal: bool,
    decode_fused: bool,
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
        let in_proj_bits = weights.in_proj_qkvz.bits();
        let decode_prework = decode_prework_enabled(in_proj_bits);
        let decode_prework_params = decode_prework_params_enabled(in_proj_bits);
        let decode_output_metal = decode_output_metal_enabled(weights.out_proj.bits());
        let decode_fused = decode_fused_active(
            decode_fused_enabled(in_proj_bits),
            decode_prework_params_override(),
            recurrent_prefill_vec2_enabled(),
        );
        if decode_prework && decode_prework_params && shape == GatedDeltaNetShape::GIGACHAT4 {
            let _ = decode_prework_params_source();
        }
        if shape == GatedDeltaNetShape::GIGACHAT4 {
            let _ = recurrent_prefill_vec2_enabled();
        }
        let packed_in_proj = packed_input_projection(&weights);
        Self {
            weights,
            shape,
            packed_in_proj,
            decode_prework,
            decode_prework_params,
            decode_output_metal,
            decode_fused,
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
        if self.shape == GatedDeltaNetShape::GIGACHAT4
            && self.weights.in_proj_qkvz.bits() == 4
            && gdn_qkvz_ba_enabled()
            && let Some((qkvz, ba)) = crate::ops::dense_qmv_affine_ba(
                &self.weights.in_proj_qkvz,
                &self.weights.in_proj_ba,
                x,
            )?
        {
            return Ok((qkvz, ba));
        }
        Ok((
            self.weights.in_proj_qkvz.forward(x)?,
            self.weights.in_proj_ba.forward(x)?,
        ))
    }

    fn decode_output(&self, out: &Array, z: &Array) -> Result<Array> {
        if self.decode_output_metal {
            let out = out.reshape(&[1, self.shape.num_value_heads, self.shape.head_dim])?;
            let z = z.reshape(&[
                1,
                self.shape.num_key_heads,
                self.shape.head_dim * self.shape.head_repeat(),
            ])?;
            let gated = metal_gated_output_norm(&out, &z, &self.weights.norm_weight, &self.shape)?
                .reshape(&[-1])?;
            return self.weights.out_proj.forward(&gated);
        }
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
        self.weights.out_proj.forward(&gated)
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
        if self.decode_fused
            && self.decode_prework
            && self.decode_output_metal
            && self.shape == GatedDeltaNetShape::GIGACHAT4
        {
            let fused = fused_decode_head(
                &qkvz.reshape(&[-1])?,
                &state.convolution_history,
                &self.weights.conv1d_weight,
                &ba.reshape(&[64])?,
                &self.weights.a_log,
                &self.weights.dt_bias,
                &self.weights.norm_weight,
                &state.recurrent_state,
            )?;
            let output = self.weights.out_proj.forward(&fused.gated)?;
            state.convolution_history = fused.convolution_history;
            state.recurrent_state = fused.recurrent_state;
            return Ok(output);
        }
        if self.decode_prework && self.shape == GatedDeltaNetShape::GIGACHAT4 {
            let (recurrent_state, out, z, convolution_history) = if self.decode_prework_params {
                let prework = fused_decode_prework_params(
                    &qkvz.reshape(&[-1])?,
                    &state.convolution_history,
                    &self.weights.conv1d_weight,
                    &ba.reshape(&[64])?,
                    &self.weights.a_log,
                    &self.weights.dt_bias,
                )?;
                let (recurrent_state, out) = prefill_recurrent_step_with_beta(
                    &state.recurrent_state,
                    &prework.q,
                    &prework.k,
                    &prework.v,
                    &prework.beta,
                    &prework.decay,
                    &self.shape,
                    true,
                )?;
                (recurrent_state, out, prework.z, prework.convolution_history)
            } else {
                let (b, a) = split_decode_ba(&ba, &self.shape)?;
                let prework = fused_decode_prework(
                    &qkvz.reshape(&[-1])?,
                    &state.convolution_history,
                    &self.weights.conv1d_weight,
                )?;
                let (recurrent_state, out) = prefill_recurrent_step_prepared(
                    &state.recurrent_state,
                    &prework.q,
                    &prework.k,
                    &prework.v,
                    &b,
                    &a,
                    &self.weights.a_log,
                    &self.weights.dt_bias,
                    &self.shape,
                    true,
                )?;
                (recurrent_state, out, prework.z, prework.convolution_history)
            };
            let output = self.decode_output(&out, &z)?;
            state.convolution_history = convolution_history;
            state.recurrent_state = recurrent_state;
            return Ok(output);
        }
        let (b, a) = split_decode_ba(&ba, &self.shape)?;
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

        let output = self.decode_output(&out, &z)?;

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
        let (conv, convolution_history, z) =
            if mapped_convolution_enabled(tokens as usize, prompt_tokens) {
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
                    .split_at_indices(
                        &[self.shape.head_dim * (2 + self.shape.head_repeat())],
                        -1,
                    )?;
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
                    convolution_chunk_with_regime(
                        &state.convolution_history,
                        &mixed,
                        &self.weights.conv1d_weight,
                        self.prefill_warm.get(),
                        self.weights.in_proj_qkvz.bits(),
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
                self.weights.in_proj_qkvz.bits(),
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
                let two_row_decode = self.decode_prework;
                match &prepared {
                    Some(prepared) => fused_recurrent_prefill_with_beta(
                        &state.recurrent_state,
                        &q,
                        &k,
                        &v,
                        &prepared.beta,
                        &decay,
                        &self.shape,
                        two_row_decode,
                    )?,
                    None => fused_recurrent_prefill(
                        &state.recurrent_state,
                        &q,
                        &k,
                        &v,
                        &b,
                        &decay,
                        &self.shape,
                        two_row_decode,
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

        let gated = if metal_output_norm_enabled(
            tokens as usize,
            prompt_tokens,
            self.prefill_warm.get(),
            self.weights.in_proj_qkvz.bits(),
        ) {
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
        Linear::Affine { weight, bits, .. } => {
            vec![weight.shape()[0], weight.shape()[1] * 32 / i32::from(*bits)]
        }
    };
    assert_eq!(actual, [outputs, inputs], "invalid shape for {name}");
}

fn metal_output_norm_enabled(
    tokens: usize,
    prompt_tokens: usize,
    warm_prefill: bool,
    quantization_bits: u8,
) -> bool {
    static FORCED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    static AUTOMATIC: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let forced =
        *FORCED.get_or_init(|| std::env::var("GIGA_GDN_OUTNORM").as_deref() == Ok("metal"));
    let automatic = *AUTOMATIC.get_or_init(|| std::env::var_os("GIGA_GDN_OUTNORM").is_none());
    forced
        || (automatic
            && metal_output_norm_default(tokens, prompt_tokens, warm_prefill, quantization_bits))
}

fn metal_output_norm_default(
    tokens: usize,
    prompt_tokens: usize,
    warm_prefill: bool,
    quantization_bits: u8,
) -> bool {
    let single_chunk = tokens == prompt_tokens;
    let warm_single = warm_prefill
        && single_chunk
        && (matches!(tokens, 512 | 1024) || (quantization_bits != 8 && tokens == 128));
    let cold_single = !warm_prefill
        && single_chunk
        && match quantization_bits {
            4 => matches!(tokens, 128 | 512 | 1024 | 2048),
            6 => matches!(tokens, 128 | 512 | 1024 | 2048),
            8 => matches!(tokens, 512 | 1024 | 2048),
            _ => false,
        };
    (!warm_prefill && single_chunk && tokens == 19)
        || (warm_prefill && single_chunk && tokens == 2048)
        || warm_single
        || cold_single
}

fn legacy_convolution_enabled() -> bool {
    static LEGACY: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *LEGACY.get_or_init(|| std::env::var("GIGA_GDN_CONV").as_deref() == Ok("legacy"))
}

fn shifted_convolution_enabled(tokens: usize, warm_prefill: bool, quantization_bits: u8) -> bool {
    static FORCED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    static AUTOMATIC: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let forced = *FORCED.get_or_init(|| std::env::var("GIGA_GDN_CONV").as_deref() == Ok("shifted"));
    let automatic = *AUTOMATIC.get_or_init(|| std::env::var_os("GIGA_GDN_CONV").is_none());
    forced
        || (automatic
            && ((warm_prefill && tokens == 2048)
                || (!warm_prefill
                    && ((quantization_bits == 4 && matches!(tokens, 1024 | 2048))
                        || (matches!(quantization_bits, 6 | 8) && tokens == 2048)))))
}

fn mapped_convolution_enabled(tokens: usize, prompt_tokens: usize) -> bool {
    static MAPPED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    static AUTOMATIC: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let forced = *MAPPED.get_or_init(|| std::env::var("GIGA_GDN_CONV").as_deref() == Ok("mapped"));
    let automatic = *AUTOMATIC.get_or_init(|| std::env::var_os("GIGA_GDN_CONV").is_none());
    forced || (automatic && mapped_prefill_default(tokens, prompt_tokens))
}

fn mapped_prefill_default(tokens: usize, prompt_tokens: usize) -> bool {
    (tokens <= DIRECT_CONVOLUTION_MAX_TOKENS && prompt_tokens <= DIRECT_CONVOLUTION_MAX_TOKENS)
        || (tokens == 2048 && prompt_tokens == 2048)
}

fn use_direct_convolution(operation: ConvolutionOperation, legacy: bool) -> bool {
    static FORCE_ALL: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let force_all = *FORCE_ALL.get_or_init(|| {
        matches!(
            std::env::var("GIGA_GDN_CONV").as_deref(),
            Ok("direct-all") | Ok("vec4")
        )
    });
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

#[cfg(test)]
fn convolution_chunk(
    history: &Array,
    mixed: &Array,
    conv1d_weight: &Array,
) -> Result<(Array, Array)> {
    convolution_chunk_with_regime(history, mixed, conv1d_weight, false, 8)
}

fn convolution_chunk_with_regime(
    history: &Array,
    mixed: &Array,
    conv1d_weight: &Array,
    warm_prefill: bool,
    quantization_bits: u8,
) -> Result<(Array, Array)> {
    let tokens = mixed.shape()[0];
    if shifted_convolution_enabled(tokens as usize, warm_prefill, quantization_bits) {
        return shifted_convolution_chunk(history, mixed, conv1d_weight);
    }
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
        static COMPILED: std::cell::RefCell<Option<CompiledArrayGraph>> =
            const { std::cell::RefCell::new(None) };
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

fn direct_convolution_vec4_enabled() -> bool {
    static VECTORIZED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *VECTORIZED.get_or_init(|| std::env::var("GIGA_GDN_CONV").as_deref() == Ok("vec4"))
}

fn direct_convolution_chunk(
    history: &Array,
    mixed: &Array,
    conv1d_weight: &Array,
) -> Result<(Array, Array)> {
    direct_convolution_chunk_impl(
        history,
        mixed,
        conv1d_weight,
        direct_convolution_vec4_enabled(),
    )
}

fn gdn_qkvz_ba_policy(value: Option<&str>) -> bool {
    !matches!(
        value,
        Some("off" | "0" | "false" | "none" | "stock" | "legacy" | "mlx")
    )
}

fn gdn_qkvz_ba_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| gdn_qkvz_ba_policy(std::env::var("GIGA_GDN_QKVZ_BA").ok().as_deref()))
}

fn packed_input_projection(weights: &GatedDeltaNetWeights) -> Option<Linear> {
    if std::env::var("GIGA_GDN_PROJECTION").as_deref() != Ok("packed") {
        return None;
    }
    pack_input_projection_q8(weights)
}

fn pack_input_projection_q8(weights: &GatedDeltaNetWeights) -> Option<Linear> {
    let (
        Linear::Affine {
            weight: qkvz_weight,
            scales: qkvz_scales,
            biases: qkvz_biases,
            bits: qkvz_bits,
        },
        Linear::Affine {
            weight: ba_weight,
            scales: ba_scales,
            biases: ba_biases,
            bits: ba_bits,
        },
    ) = (&weights.in_proj_qkvz, &weights.in_proj_ba)
    else {
        return None;
    };
    if qkvz_bits != ba_bits {
        return None;
    }
    let weight = ops::concatenate(&[qkvz_weight, ba_weight], 0)
        .expect("packed GDN Q8 weights have incompatible shapes");
    let scales = ops::concatenate(&[qkvz_scales, ba_scales], 0)
        .expect("packed GDN Q8 scales have incompatible shapes");
    let biases = ops::concatenate(&[qkvz_biases, ba_biases], 0)
        .expect("packed GDN Q8 biases have incompatible shapes");
    transforms::eval([&weight, &scales, &biases]).expect("could not evaluate packed GDN inputs");
    Some(Linear::Affine {
        weight,
        scales,
        biases,
        bits: *qkvz_bits,
    })
}

fn split_decode_ba(ba: &Array, shape: &GatedDeltaNetShape) -> Result<(Array, Array)> {
    let ba = ba.reshape(&[shape.num_key_heads, 2 * shape.head_repeat()])?;
    let mut ba = ba.split_equal(2, -1)?;
    let b = ba.remove(0).reshape(&[shape.num_value_heads])?;
    let a = ba.remove(0).reshape(&[shape.num_value_heads])?;
    Ok((b, a))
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

fn fused_prefill_prologue_enabled(
    tokens: usize,
    prompt_tokens: usize,
    quantization_bits: u8,
) -> bool {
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
            || (tokens == 1024 && prompt_tokens == 1024)
            || (tokens == 2048 && prompt_tokens == 2048 && matches!(quantization_bits, 4 | 6 | 8)),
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
        metal::PREFILL_PROLOGUE,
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

fn recurrent_prefill_threadgroup_rows(tokens: i32, two_row_decode: bool) -> i32 {
    static TWO_ROW_DECODE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    recurrent_prefill_threadgroup_rows_for(
        tokens,
        two_row_decode
            && *TWO_ROW_DECODE
                .get_or_init(|| std::env::var("GIGA_GDN_RECURRENT_TG").as_deref() != Ok("1")),
    )
}

fn recurrent_prefill_threadgroup_rows_for(tokens: i32, two_row_decode: bool) -> i32 {
    if tokens == 1 && two_row_decode { 2 } else { 1 }
}

fn toggle_override(name: &str) -> Option<bool> {
    match std::env::var(name).as_deref() {
        Ok("on") => Some(true),
        Ok("off") => Some(false),
        _ => None,
    }
}

fn decode_prework_enabled(bits: u8) -> bool {
    static OVERRIDE: std::sync::OnceLock<Option<bool>> = std::sync::OnceLock::new();
    decode_prework_enabled_for(
        bits,
        *OVERRIDE.get_or_init(|| toggle_override("GIGA_GDN_PREWORK")),
    )
}

fn decode_prework_enabled_for(bits: u8, forced: Option<bool>) -> bool {
    forced.unwrap_or(matches!(bits, 4 | 6 | 8))
}

fn decode_output_metal_enabled(bits: u8) -> bool {
    static OVERRIDE: std::sync::OnceLock<Option<bool>> = std::sync::OnceLock::new();
    decode_output_metal_enabled_for(
        bits,
        *OVERRIDE.get_or_init(|| toggle_override("GIGA_GDN_OUTNORM_DECODE")),
    )
}

fn decode_output_metal_enabled_for(bits: u8, forced: Option<bool>) -> bool {
    forced.unwrap_or(matches!(bits, 4 | 6 | 8))
}

fn decode_prework_params_override() -> Option<bool> {
    static OVERRIDE: std::sync::OnceLock<Option<bool>> = std::sync::OnceLock::new();
    *OVERRIDE.get_or_init(|| toggle_override("GIGA_GDN_DECODE_PARAMS"))
}

fn decode_prework_params_enabled(bits: u8) -> bool {
    decode_prework_params_enabled_for(bits, decode_prework_params_override())
}

fn decode_prework_params_enabled_for(bits: u8, forced: Option<bool>) -> bool {
    forced.unwrap_or(bits == 8)
}

fn decode_fused_enabled(bits: u8) -> bool {
    static OVERRIDE: std::sync::OnceLock<Option<bool>> = std::sync::OnceLock::new();
    decode_fused_enabled_for(
        bits,
        *OVERRIDE.get_or_init(|| toggle_override("GIGA_GDN_FUSED_DECODE")),
    )
}

fn decode_fused_enabled_for(bits: u8, forced: Option<bool>) -> bool {
    forced.unwrap_or(matches!(bits, 4 | 8))
}

fn decode_fused_active(
    fused: bool,
    decode_params_override: Option<bool>,
    recurrent_vec: bool,
) -> bool {
    fused && decode_params_override != Some(false) && recurrent_vec
}

fn recurrent_prefill_vec2_policy(value: Option<&str>) -> bool {
    match value {
        None => true,
        Some("vec2" | "2" | "on" | "fused") => true,
        Some(_) => false,
    }
}

fn recurrent_prefill_vec2_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        recurrent_prefill_vec2_policy(std::env::var("GIGA_GDN_RECURRENT_VEC").ok().as_deref())
    })
}

struct FusedDecodePrework {
    q: Array,
    k: Array,
    v: Array,
    z: Array,
    convolution_history: Array,
}

fn fused_decode_prework(
    qkvz: &Array,
    history: &Array,
    conv1d_weight: &Array,
) -> Result<FusedDecodePrework> {
    assert_eq!(qkvz.shape(), [12288]);
    assert_eq!(qkvz.dtype(), Dtype::Bfloat16);
    assert_eq!(history.shape(), [3, 8192]);
    assert_eq!(history.dtype(), Dtype::Bfloat16);
    assert_eq!(conv1d_weight.shape(), [8192, 1, 4]);
    assert_eq!(conv1d_weight.dtype(), Dtype::Bfloat16);
    thread_local! {
        static KERNEL: std::cell::RefCell<Option<MetalKernel>> =
            const { std::cell::RefCell::new(None) };
    }
    KERNEL.with(|cached| {
        let mut cached = cached.borrow_mut();
        if cached.is_none() {
            *cached = Some(MetalKernel::new(
                "giga_gdn_decode_prework",
                &["qkvz", "history_in", "weight"],
                &["q_out", "k_out", "v_out", "z_out", "history_out"],
                metal::DECODE_PREWORK,
                MetalKernelOptions {
                    ensure_row_contiguous: true,
                    ..Default::default()
                },
            )?);
        }
        let mut outputs = unsafe {
            // SAFETY: each logical head writes disjoint mixed channels and Q/K/V/Z output rows.
            cached.as_ref().unwrap().apply(
                &[qkvz, history, conv1d_weight],
                &[
                    MetalKernelOutput {
                        shape: vec![32, 128],
                        dtype: Dtype::Float32,
                    },
                    MetalKernelOutput {
                        shape: vec![32, 128],
                        dtype: Dtype::Float32,
                    },
                    MetalKernelOutput {
                        shape: vec![4096],
                        dtype: Dtype::Bfloat16,
                    },
                    MetalKernelOutput {
                        shape: vec![4096],
                        dtype: Dtype::Bfloat16,
                    },
                    MetalKernelOutput {
                        shape: vec![3, 8192],
                        dtype: Dtype::Bfloat16,
                    },
                ],
                (32, 64, 1),
                (32, 1, 1),
                Default::default(),
            )?
        };
        let convolution_history = outputs.remove(4);
        let z = outputs.remove(3);
        let v = outputs.remove(2);
        let k = outputs.remove(1);
        let q = outputs.remove(0);
        Ok(FusedDecodePrework {
            q,
            k,
            v,
            z,
            convolution_history,
        })
    })
}

struct FusedDecodePreworkParams {
    q: Array,
    k: Array,
    v: Array,
    z: Array,
    beta: Array,
    decay: Array,
    convolution_history: Array,
}

fn decode_prework_params_source() -> &'static str {
    static SOURCE: std::sync::OnceLock<String> = std::sync::OnceLock::new();
    SOURCE.get_or_init(|| {
        format!(
            "{}\n{}",
            metal::DECODE_PREWORK,
            metal::DECODE_PREWORK_PARAMS_TAIL
        )
    })
}

#[allow(clippy::too_many_arguments)]
fn fused_decode_prework_params(
    qkvz: &Array,
    history: &Array,
    conv1d_weight: &Array,
    ba: &Array,
    a_log: &Array,
    dt_bias: &Array,
) -> Result<FusedDecodePreworkParams> {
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
    thread_local! {
        static KERNEL: std::cell::RefCell<Option<MetalKernel>> =
            const { std::cell::RefCell::new(None) };
    }
    KERNEL.with(|cached| {
        let mut cached = cached.borrow_mut();
        if cached.is_none() {
            *cached = Some(MetalKernel::new(
                "giga_gdn_decode_prework_params",
                &["qkvz", "history_in", "weight", "ba", "a_log", "dt_bias"],
                &[
                    "q_out",
                    "k_out",
                    "v_out",
                    "z_out",
                    "history_out",
                    "beta_out",
                    "decay_out",
                ],
                decode_prework_params_source(),
                MetalKernelOptions {
                    ensure_row_contiguous: true,
                    ..Default::default()
                },
            )?);
        }
        let mut outputs = unsafe {
            // SAFETY: each logical head writes disjoint mixed channels and Q/K/V/Z rows; the
            // first value-head threadgroup writes all 32 beta and decay elements.
            cached.as_ref().unwrap().apply(
                &[qkvz, history, conv1d_weight, ba, a_log, dt_bias],
                &[
                    MetalKernelOutput {
                        shape: vec![32, 128],
                        dtype: Dtype::Float32,
                    },
                    MetalKernelOutput {
                        shape: vec![32, 128],
                        dtype: Dtype::Float32,
                    },
                    MetalKernelOutput {
                        shape: vec![4096],
                        dtype: Dtype::Bfloat16,
                    },
                    MetalKernelOutput {
                        shape: vec![4096],
                        dtype: Dtype::Bfloat16,
                    },
                    MetalKernelOutput {
                        shape: vec![3, 8192],
                        dtype: Dtype::Bfloat16,
                    },
                    MetalKernelOutput {
                        shape: vec![32],
                        dtype: Dtype::Bfloat16,
                    },
                    MetalKernelOutput {
                        shape: vec![32],
                        dtype: Dtype::Float32,
                    },
                ],
                (32, 64, 1),
                (32, 1, 1),
                Default::default(),
            )?
        };
        let decay = outputs.remove(6);
        let beta = outputs.remove(5);
        let convolution_history = outputs.remove(4);
        let z = outputs.remove(3);
        let v = outputs.remove(2);
        let k = outputs.remove(1);
        let q = outputs.remove(0);
        Ok(FusedDecodePreworkParams {
            q,
            k,
            v,
            z,
            beta,
            decay,
            convolution_history,
        })
    })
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
    let (state, out) =
        fused_recurrent_prefill_with_beta(state, &q, &k, &v, &beta, &decay, shape, false)?;
    Ok((
        state,
        out.reshape(&[shape.num_value_heads, shape.head_dim])?,
    ))
}

#[allow(clippy::too_many_arguments)]
fn prefill_recurrent_step_prepared(
    state: &Array,
    q: &Array,
    k: &Array,
    v: &Array,
    b: &Array,
    a: &Array,
    a_log: &Array,
    dt_bias: &Array,
    shape: &GatedDeltaNetShape,
    two_row_decode: bool,
) -> Result<(Array, Array)> {
    let q = q.reshape(&[1, shape.num_value_heads, shape.head_dim])?;
    let k = k.reshape(&[1, shape.num_value_heads, shape.head_dim])?;
    let v = v.reshape(&[1, shape.num_value_heads * shape.head_dim])?;
    let beta = nn::sigmoid(b)?.reshape(&[1, shape.num_value_heads])?;
    let decay = decay_factor(a, a_log, dt_bias)?.reshape(&[1, shape.num_value_heads])?;
    let (state, out) =
        fused_recurrent_prefill_with_beta(state, &q, &k, &v, &beta, &decay, shape, two_row_decode)?;
    Ok((
        state,
        out.reshape(&[shape.num_value_heads, shape.head_dim])?,
    ))
}

#[allow(clippy::too_many_arguments)]
fn prefill_recurrent_step_with_beta(
    state: &Array,
    q: &Array,
    k: &Array,
    v: &Array,
    beta: &Array,
    decay: &Array,
    shape: &GatedDeltaNetShape,
    two_row_decode: bool,
) -> Result<(Array, Array)> {
    let q = q.reshape(&[1, shape.num_value_heads, shape.head_dim])?;
    let k = k.reshape(&[1, shape.num_value_heads, shape.head_dim])?;
    let v = v.reshape(&[1, shape.num_value_heads * shape.head_dim])?;
    let beta = beta.reshape(&[1, shape.num_value_heads])?;
    let decay = decay.reshape(&[1, shape.num_value_heads])?;
    let (state, out) =
        fused_recurrent_prefill_with_beta(state, &q, &k, &v, &beta, &decay, shape, two_row_decode)?;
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
        metal::RECURRENT_STEP,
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

#[allow(clippy::too_many_arguments)]
fn fused_recurrent_prefill(
    state: &Array,
    q: &Array,
    k: &Array,
    v: &Array,
    b: &Array,
    decay: &Array,
    shape: &GatedDeltaNetShape,
    two_row_decode: bool,
) -> Result<(Array, Array)> {
    let beta = nn::sigmoid(b)?;
    fused_recurrent_prefill_with_beta(state, q, k, v, &beta, decay, shape, two_row_decode)
}

#[derive(Clone, Copy)]
enum RecurrentPrefillVariant {
    Scalar,
    Vec2,
}

impl RecurrentPrefillVariant {
    fn from_vec2(vec2: bool) -> Self {
        if vec2 { Self::Vec2 } else { Self::Scalar }
    }

    fn name(self) -> &'static str {
        match self {
            Self::Scalar => "giga_gdn_recurrent_prefill",
            Self::Vec2 => "giga_gdn_recurrent_prefill_vec2",
        }
    }

    fn source(self) -> &'static str {
        match self {
            Self::Scalar => metal::RECURRENT_PREFILL,
            Self::Vec2 => metal::RECURRENT_PREFILL_VEC2,
        }
    }

    fn grid(self) -> (i32, i32, i32) {
        match self {
            Self::Scalar => (32, 16, 32),
            Self::Vec2 => (32, 8, 32),
        }
    }

    fn cache_index(self) -> usize {
        match self {
            Self::Scalar => 0,
            Self::Vec2 => 1,
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn apply_recurrent_prefill(
    kernel: &MetalKernel,
    state: &Array,
    q: &Array,
    k: &Array,
    v: &Array,
    beta: &Array,
    decay: &Array,
    variant: RecurrentPrefillVariant,
    tokens: i32,
    two_row_decode: bool,
) -> Result<(Array, Array)> {
    let mut outputs = unsafe {
        // SAFETY: each value row owns disjoint state elements; one lane writes each output.
        // The vec2 kernel writes adjacent even/odd value dimensions as aligned float2 pairs.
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
            variant.grid(),
            (
                32,
                recurrent_prefill_threadgroup_rows(tokens, two_row_decode),
                1,
            ),
            Default::default(),
        )?
    };
    let out = outputs.remove(1);
    let state = outputs.remove(0);
    Ok((state, out))
}

#[allow(clippy::too_many_arguments)]
fn fused_recurrent_prefill_with_beta(
    state: &Array,
    q: &Array,
    k: &Array,
    v: &Array,
    beta: &Array,
    decay: &Array,
    shape: &GatedDeltaNetShape,
    two_row_decode: bool,
) -> Result<(Array, Array)> {
    let vec2 = q.shape()[0] == 1 && recurrent_prefill_vec2_enabled();
    fused_recurrent_prefill_with_beta_for(state, q, k, v, beta, decay, shape, two_row_decode, vec2)
}

#[allow(clippy::too_many_arguments)]
fn fused_recurrent_prefill_with_beta_for(
    state: &Array,
    q: &Array,
    k: &Array,
    v: &Array,
    beta: &Array,
    decay: &Array,
    shape: &GatedDeltaNetShape,
    two_row_decode: bool,
    vec2: bool,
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
    thread_local! {
        static KERNELS: std::cell::RefCell<[Option<MetalKernel>; 2]> =
            const { std::cell::RefCell::new([None, None]) };
    }
    let variant = RecurrentPrefillVariant::from_vec2(vec2);
    KERNELS.with(|cached| {
        let mut cached = cached.borrow_mut();
        let slot = &mut cached[variant.cache_index()];
        if slot.is_none() {
            *slot = Some(MetalKernel::new(
                variant.name(),
                &["state_in", "q", "k", "v", "beta", "decay"],
                &["state_out", "out"],
                variant.source(),
                MetalKernelOptions {
                    ensure_row_contiguous: true,
                    ..Default::default()
                },
            )?);
        }
        apply_recurrent_prefill(
            slot.as_ref().unwrap(),
            state,
            q,
            k,
            v,
            beta,
            decay,
            variant,
            tokens,
            two_row_decode,
        )
    })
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

fn chunked_recurrence_shared_policy(value: Option<&str>) -> bool {
    !matches!(value, Some("legacy" | "original" | "off" | "0" | "false"))
}

fn chunked_recurrence_shared_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        chunked_recurrence_shared_policy(std::env::var("GIGA_GDN_RECURRENCE").ok().as_deref())
    })
}

fn chunked_recurrence_sgs_policy(value: Option<&str>) -> i32 {
    match value {
        Some("2") => 2,
        Some("4") => 4,
        Some("8") => 8,
        Some("16") => 16,
        _ => 4,
    }
}

fn chunked_recurrence_sgs() -> i32 {
    static SGS: std::sync::OnceLock<i32> = std::sync::OnceLock::new();
    *SGS.get_or_init(|| {
        chunked_recurrence_sgs_policy(std::env::var("GIGA_GDN_RECURRENCE_SGS").ok().as_deref())
    })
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
    chunked_recurrent_prefill_with_beta_variant(
        state,
        q,
        k,
        v,
        beta,
        log_decay,
        shape,
        chunked_recurrence_shared_enabled(),
        chunked_recurrence_sgs(),
    )
}

#[allow(clippy::too_many_arguments)]
fn chunked_recurrent_prefill_with_beta_variant(
    state: &Array,
    q: &Array,
    k: &Array,
    v: &Array,
    beta: &Array,
    log_decay: &Array,
    shape: &GatedDeltaNetShape,
    shared: bool,
    sgs: i32,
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
    let sgs = if shared {
        assert!(matches!(sgs, 2 | 4 | 8 | 16));
        sgs
    } else {
        4
    };
    let profile = std::env::var_os("GIGA_PROFILE_GDN").is_some();
    if profile {
        transforms::eval([state, q, k, v, beta, log_decay])?;
    }
    thread_local! {
        static KERNEL: std::cell::RefCell<Option<(bool, i32, MetalKernel)>> =
            const { std::cell::RefCell::new(None) };
    }
    let (state, out) = KERNEL.with(|cached| -> Result<(Array, Array)> {
        let mut cached = cached.borrow_mut();
        if cached.as_ref().map(|(variant, sgs, _)| (*variant, *sgs)) != Some((shared, sgs)) {
            let (name, source) = if shared {
                (
                    "giga_gdn_chunked_recurrent_prefill_c8_shared",
                    metal::CHUNKED_RECURRENT_PREFILL_C8_SHARED,
                )
            } else {
                (
                    "giga_gdn_chunked_recurrent_prefill_c8",
                    metal::CHUNKED_RECURRENT_PREFILL_C8,
                )
            };
            *cached = Some((
                shared,
                sgs,
                MetalKernel::new(
                    name,
                    &["state_in", "q", "k", "v", "beta", "log_decay"],
                    &["state_out", "out"],
                    source,
                    MetalKernelOptions {
                        ensure_row_contiguous: true,
                        ..Default::default()
                    },
                )?,
            ));
        }
        let mut outputs = unsafe {
            // SAFETY: each value slice owns disjoint state/output columns; shared tiles synchronize
            // through threadgroup memory before any simdgroup consumes them.
            cached.as_ref().unwrap().2.apply(
                &[state, q, k, v, beta, log_decay],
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
                if shared { (32, sgs, 1) } else { (32, 4, 1) },
                fast::MetalKernelApplyOptions {
                    template_args: if shared {
                        vec![("SGS".into(), TemplateArg::Int(sgs))]
                    } else {
                        Vec::new()
                    },
                    ..Default::default()
                },
            )?
        };
        let out = outputs.remove(1);
        let state = outputs.remove(0);
        Ok((state, out))
    })?;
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
mod tests;
