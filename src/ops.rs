use mlx_rs::{
    Array, Dtype, array,
    error::Result,
    fast, nn,
    ops::{self, QuantizationMode, QuantizedMatmulOptions},
};

pub const RMS_EPSILON: f32 = 1e-6;
pub const LOGIT_SOFT_CAP: f32 = 30.0;
pub const MLP_CLIP: f32 = 10.0;
pub const YARN_FREQUENCY_COUNT: i32 = 32;

/// A bias-free projection with weights stored as `[output, input]`.
#[derive(Debug, Clone)]
pub enum Linear {
    /// A BF16 matrix multiplied as `x @ weight.T`.
    Dense { weight: Array },
    /// An MLX affine 8-bit matrix with 64 inputs per scale/bias group.
    AffineQ8 {
        weight: Array,
        scales: Array,
        biases: Array,
    },
}

impl Linear {
    pub fn forward(&self, x: &Array) -> Result<Array> {
        match self {
            Self::Dense { weight } => x.matmul(weight.t()),
            Self::AffineQ8 {
                weight,
                scales,
                biases,
            } => Ok(ops::quantized_matmul(
                x,
                weight,
                scales,
                Some(biases),
                QuantizedMatmulOptions {
                    mode: QuantizationMode::Affine,
                    group_size: Some(64),
                    bits: Some(8),
                    transpose: true,
                },
            )?),
        }
    }
}

/// RMS normalization followed by GigaChat's low-rank multiplicative gate.
#[derive(Debug, Clone)]
pub struct GatedNorm {
    pub weight: Array,
    pub gate_up_projection: Linear,
    pub gate_down_projection: Linear,
}

impl GatedNorm {
    pub fn forward(&self, x: &Array) -> Result<Array> {
        let normalized = fast::rms_norm(x, Some(&self.weight), RMS_EPSILON)?;
        let hidden = self.gate_up_projection.forward(&normalized)?;
        let gate = self
            .gate_down_projection
            .forward(&nn::silu(hidden)?)?
            .as_dtype(Dtype::Float32)?;
        let gate = nn::sigmoid(gate)?.as_dtype(Dtype::Bfloat16)?;
        (&normalized * array!(2.0).as_dtype(Dtype::Bfloat16)?).multiply(gate)
    }
}

/// GigaChat's clipped SwiGLU feed-forward network.
#[derive(Debug, Clone)]
pub struct Mlp {
    pub gate_proj: Linear,
    pub up_proj: Linear,
    pub down_proj: Linear,
}

impl Mlp {
    pub fn forward(&self, x: &Array) -> Result<Array> {
        let gate = self.gate_proj.forward(x)?;
        let gate = ops::minimum(gate, array!(MLP_CLIP).as_dtype(Dtype::Bfloat16)?)?;
        let up = ops::clip(
            self.up_proj.forward(x)?,
            (
                array!(-MLP_CLIP).as_dtype(Dtype::Bfloat16)?,
                array!(MLP_CLIP).as_dtype(Dtype::Bfloat16)?,
            ),
        )?;
        self.down_proj.forward(&nn::silu(gate)?.multiply(up)?)
    }
}

/// Applies the final `30 * tanh(logits / 30)` cap with an FP32 tanh and BF16 output.
pub fn soft_cap_logits(logits: &Array) -> Result<Array> {
    let logits = logits.as_dtype(Dtype::Float32)?;
    (ops::tanh(logits / LOGIT_SOFT_CAP)? * LOGIT_SOFT_CAP).as_dtype(Dtype::Bfloat16)
}

/// Generates the 32 FP32 inverse frequencies used by the legacy YaRN RoPE path.
pub fn yarn_frequencies() -> Result<Array> {
    const BASE: f64 = 100_000.0;
    const ORIGINAL_ROTATIONS: f64 = 32.0;
    const EXTENDED_ROTATIONS: f64 = 1.0;
    const ORIGINAL_CONTEXT: f64 = 32_768.0;
    const SCALE: f64 = 32.0;

    fn correction(rotations: f64) -> f64 {
        32.0 * (ORIGINAL_CONTEXT / (rotations * 2.0 * std::f64::consts::PI)).ln() / BASE.ln()
    }

    let low = correction(ORIGINAL_ROTATIONS).floor() as f32;
    let high = correction(EXTENDED_ROTATIONS).ceil() as f32;
    let indices = ops::arange::<_, f32>(None, YARN_FREQUENCY_COUNT, None)?;
    let ramp = ops::clip((&indices - low) / (high - low), (0.0, 1.0))?;
    let inverse = ops::power(
        Array::from_f32(BASE as f32),
        (-indices) / YARN_FREQUENCY_COUNT,
    )?;
    inverse.multiply(array!(1.0) - &ramp + ramp / SCALE as f32)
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

    fn reference_linear(x: &[f32], weights: &[f32], rows: usize, inputs: usize) -> Vec<f32> {
        weights
            .chunks_exact(inputs)
            .map(|weight| {
                let sum = weight
                    .iter()
                    .zip(x)
                    .fold(0.0, |sum, (&weight, &x)| sum + x * weight);
                round_bf16(sum)
            })
            .take(rows)
            .collect()
    }

    fn reference_silu(value: f32) -> f32 {
        round_bf16(value / (1.0 + (-value).exp()))
    }

    fn assert_bf16_close(actual: &Array, expected: &[f32], max_ulps: i32) {
        assert_eq!(actual.dtype(), Dtype::Bfloat16);
        let actual = actual.to_vec_cast::<f32>().unwrap();
        assert_eq!(actual.len(), expected.len());
        for (index, (&actual, &expected)) in actual.iter().zip(expected).enumerate() {
            if actual == 0.0 && expected == 0.0 {
                continue;
            }
            let actual = bf16::from_f32(actual).to_bits();
            let expected = bf16::from_f32(expected).to_bits();
            assert!(
                (i32::from(actual) - i32::from(expected)).abs() <= max_ulps,
                "element {index}: got {actual:#06x}, expected {expected:#06x}"
            );
        }
    }

    #[test]
    fn dense_linear_matches_cpu_reference_for_bf16_batches() {
        let x_values = [
            1.0, -2.0, 0.5, 0.25, 3.0, -1.5, -0.75, 2.0, 4.0, 1.25, -0.5, 0.125,
        ];
        let weights = [
            0.5, -1.0, 2.0, -1.5, 0.25, 0.75, 2.0, 1.0, -0.5, 0.125, -0.25, 1.5,
        ];
        let x = bf16_array(&x_values, &[2, 2, 3]);

        let output = dense(&weights, &[4, 3]).forward(&x).unwrap();

        let expected = x_values
            .chunks_exact(3)
            .flat_map(|row| reference_linear(row, &weights, 4, 3))
            .collect::<Vec<_>>();
        assert_eq!(output.shape(), [2, 2, 4]);
        assert_bf16_close(&output, &expected, 1);
    }

    fn pack_q8(values: &[u8]) -> Vec<u32> {
        values
            .chunks_exact(4)
            .map(|bytes| {
                u32::from(bytes[0])
                    | (u32::from(bytes[1]) << 8)
                    | (u32::from(bytes[2]) << 16)
                    | (u32::from(bytes[3]) << 24)
            })
            .collect()
    }

    fn q8_linear(packed: Vec<u32>, scales: &[f32], biases: &[f32], rows: i32) -> Linear {
        let groups = scales.len() as i32 / rows;
        Linear::AffineQ8 {
            weight: Array::from_slice(&packed, &[rows, packed.len() as i32 / rows]),
            scales: bf16_array(scales, &[rows, groups]),
            biases: bf16_array(biases, &[rows, groups]),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn reference_q8(
        x: &[f32],
        quantized: &[u8],
        scales: &[f32],
        biases: &[f32],
        rows: usize,
        inputs: usize,
    ) -> Vec<f32> {
        let groups = inputs / 64;
        (0..rows)
            .map(|row| {
                let sum = (0..inputs).fold(0.0, |sum, input| {
                    let group = input / 64;
                    let scale = scales[row * groups + group];
                    let bias = biases[row * groups + group];
                    let weight = f32::from(quantized[row * inputs + input]) * scale + bias;
                    sum + x[input] * weight
                });
                round_bf16(sum)
            })
            .collect()
    }

    #[test]
    fn q8_packed_words_use_little_endian_bytes_and_affine_bias() {
        let mut quantized = vec![0_u8; 64];
        quantized[..8].copy_from_slice(&[0, 1, 2, 3, 255, 254, 253, 252]);
        assert_eq!(pack_q8(&quantized)[..2], [0x0302_0100, 0xfcfd_feff]);
        let linear = q8_linear(pack_q8(&quantized), &[0.5], &[-1.0], 1);
        let x = bf16_array(&vec![1.0; 64], &[64]);

        let output = linear.forward(&x).unwrap();

        let expected = reference_q8(&vec![1.0; 64], &quantized, &[0.5], &[-1.0], 1, 64);
        assert_eq!(output.shape(), [1]);
        assert_bf16_close(&output, &expected, 1);
    }

    #[test]
    fn q8_covers_every_byte_multiple_groups_and_decode_batch_sizes() {
        const INPUTS: usize = 256;
        const ROWS: usize = 2;
        let quantized = (0..ROWS * INPUTS)
            .map(|index| ((index + index / INPUTS * 67) % 256) as u8)
            .collect::<Vec<_>>();
        assert_eq!(quantized[..INPUTS], (0_u8..=255).collect::<Vec<_>>());
        let scales = [0.03125, 0.0625, 0.125, 0.25, 0.25, 0.125, 0.0625, 0.03125];
        let biases = [-0.5, 0.25, -0.125, 0.75, 0.5, -0.25, 0.125, -0.75];
        let linear = q8_linear(pack_q8(&quantized), &scales, &biases, ROWS as i32);

        for batch in [1_usize, 2, 4, 8] {
            let x_values = (0..batch * INPUTS)
                .map(|index| 0.125 + (index % 13) as f32 * 0.0625)
                .map(round_bf16)
                .collect::<Vec<_>>();
            let x = bf16_array(&x_values, &[batch as i32, INPUTS as i32]);
            let output = linear.forward(&x).unwrap();

            let expected = x_values
                .chunks_exact(INPUTS)
                .flat_map(|row| reference_q8(row, &quantized, &scales, &biases, ROWS, INPUTS))
                .collect::<Vec<_>>();
            assert_eq!(output.shape(), [batch as i32, ROWS as i32]);
            assert_bf16_close(&output, &expected, 4);
        }
    }

    #[test]
    fn gated_norm_matches_cpu_reference_including_gate_rank_and_casts() {
        const HIDDEN: usize = 4;
        const GATE_RANK: usize = 16;
        let x_values = [0.0001, -0.0002, 0.0003, -0.0004, 1.0, -2.0, 0.5, 0.25].map(round_bf16);
        let norm_weights = [1.0, 0.5, -1.5, 2.0];
        let up_weights = (0..GATE_RANK * HIDDEN)
            .map(|index| ((index % 7) as f32 - 3.0) * 0.25)
            .collect::<Vec<_>>();
        let down_weights = (0..HIDDEN * GATE_RANK)
            .map(|index| ((index % 9) as f32 - 4.0) * 0.125)
            .collect::<Vec<_>>();
        let norm = GatedNorm {
            weight: bf16_array(&norm_weights, &[HIDDEN as i32]),
            gate_up_projection: dense(&up_weights, &[GATE_RANK as i32, HIDDEN as i32]),
            gate_down_projection: dense(&down_weights, &[HIDDEN as i32, GATE_RANK as i32]),
        };

        let output = norm
            .forward(&bf16_array(&x_values, &[2, HIDDEN as i32]))
            .unwrap();

        let mut expected = Vec::new();
        for x in x_values.chunks_exact(HIDDEN) {
            let mean_square = x.iter().map(|value| value * value).sum::<f32>() / HIDDEN as f32;
            let normalized = x
                .iter()
                .zip(norm_weights)
                .map(|(&x, weight)| {
                    round_bf16(x * (mean_square + RMS_EPSILON).sqrt().recip() * weight)
                })
                .collect::<Vec<_>>();
            let gate_hidden = reference_linear(&normalized, &up_weights, GATE_RANK, HIDDEN)
                .into_iter()
                .map(reference_silu)
                .collect::<Vec<_>>();
            let gate = reference_linear(&gate_hidden, &down_weights, HIDDEN, GATE_RANK);
            expected.extend(normalized.into_iter().zip(gate).map(|(normalized, gate)| {
                let gate = round_bf16(1.0 / (1.0 + (-gate).exp()));
                round_bf16(round_bf16(normalized * 2.0) * gate)
            }));
        }
        assert_bf16_close(&output, &expected, 3);
    }

    #[test]
    fn gated_norm_zero_input_uses_epsilon_and_stays_zero() {
        let norm = GatedNorm {
            weight: bf16_array(&[2.0, -3.0], &[2]),
            gate_up_projection: dense(&vec![0.5; 32], &[16, 2]),
            gate_down_projection: dense(&vec![-0.25; 32], &[2, 16]),
        };

        let output = norm.forward(&bf16_array(&[0.0, 0.0], &[2])).unwrap();

        assert_bf16_close(&output, &[0.0, 0.0], 0);
    }

    #[test]
    fn mlp_matches_cpu_reference_at_asymmetric_clipping_edges() {
        let x_values = [20.0, -20.0, -20.0, 20.0];
        let gate_weights = [1.0, 0.0, -1.0, 0.0, 0.05, 0.0, 0.0, 0.0];
        let up_weights = [1.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0];
        let down_weights = [
            1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0,
        ];
        let mlp = Mlp {
            gate_proj: dense(&gate_weights, &[4, 2]),
            up_proj: dense(&up_weights, &[4, 2]),
            down_proj: dense(&down_weights, &[4, 4]),
        };

        let output = mlp.forward(&bf16_array(&x_values, &[2, 2])).unwrap();

        let mut expected = Vec::new();
        for x in x_values.chunks_exact(2) {
            let gate = reference_linear(x, &gate_weights, 4, 2)
                .into_iter()
                .map(|value| value.min(10.0));
            let up = reference_linear(x, &up_weights, 4, 2)
                .into_iter()
                .map(|value| value.clamp(-10.0, 10.0));
            let hidden = gate
                .zip(up)
                .map(|(gate, up)| round_bf16(reference_silu(gate) * up))
                .collect::<Vec<_>>();
            expected.extend(reference_linear(&hidden, &down_weights, 4, 4));
        }
        assert!(expected[0] > 90.0);
        assert!(expected[1].abs() < 1e-5);
        assert!(expected[2] < -7.0);
        assert_bf16_close(&output, &expected, 2);
    }

    #[test]
    fn soft_cap_uses_fp32_tanh_rounds_to_bf16_and_handles_extremes() {
        let logits = bf16_array(&[-1000.0, -30.0, 0.0, 30.0, 1000.0], &[5]);

        let output = soft_cap_logits(&logits).unwrap();

        let expected = [-1000.0_f32, -30.0, 0.0, 30.0, 1000.0]
            .map(|value| round_bf16(30.0 * (value / 30.0).tanh()));
        assert_bf16_close(&output, &expected, 0);
    }

    #[test]
    fn yarn_frequencies_match_legacy_formula_and_ramp_boundaries() {
        let output = yarn_frequencies().unwrap();

        assert_eq!(output.dtype(), Dtype::Float32);
        assert_eq!(output.shape(), [YARN_FREQUENCY_COUNT]);
        let actual = output.to_vec_exact::<f32>().unwrap();
        let correction = |rotations: f64| {
            32.0 * (32_768.0 / (rotations * 2.0 * std::f64::consts::PI)).ln() / 100_000_f64.ln()
        };
        let low = correction(32.0).floor();
        let high = correction(1.0).ceil();
        assert_eq!((low, high), (14.0, 24.0));
        let expected = (0..YARN_FREQUENCY_COUNT)
            .map(|index| {
                let ramp = (((index as f64 - low) / (high - low)).clamp(0.0, 1.0)) as f32;
                100_000_f32.powf(-index as f32 / 32.0) * (1.0 - ramp + ramp / 32.0)
            })
            .collect::<Vec<_>>();
        for (index, (&actual, &expected)) in actual.iter().zip(&expected).enumerate() {
            let tolerance = 2e-6 * expected.abs().max(1e-6);
            assert!(
                (actual - expected).abs() <= tolerance,
                "frequency {index}: got {actual}, expected {expected}"
            );
        }
        assert_eq!(actual[0], 1.0);
        let unscaled_at_ramp_start = 100_000_f32.powf(-14.0 / 32.0);
        assert!((actual[14] - unscaled_at_ramp_start).abs() <= 2e-6 * unscaled_at_ramp_start);
        assert!(actual[15] < 100_000_f32.powf(-15.0 / 32.0));
        let fully_scaled = 100_000_f32.powf(-24.0 / 32.0) / 32.0;
        assert!((actual[24] - fully_scaled).abs() <= 2e-6 * fully_scaled);
    }
}
