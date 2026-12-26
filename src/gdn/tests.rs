use half::bf16;

use super::*;
use crate::test_support::{bf16_array, dense, round_bf16};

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

fn diverse_fp32_values(len: usize, mut state: u64) -> Vec<f32> {
    (0..len)
        .map(|_| {
            state = state.wrapping_add(0x9e3779b97f4a7c15);
            let mut value = state;
            value = (value ^ (value >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
            value = (value ^ (value >> 27)).wrapping_mul(0x94d049bb133111eb);
            value ^= value >> 31;
            (value >> 40) as f32 * (16.0 / 16_777_216.0) - 8.0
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
        .map(|head| (-fixture.a_log[head].exp() * softplus(a[head] + fixture.dt_bias[head])).exp())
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

    let (conv, next) = convolution_step(&next, &bf16_array(&[9.0, 10.0], &[2]), &weights).unwrap();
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
        Linear::Affine {
            weight: Array::from_slice(&words, &[outputs, inputs / 4]),
            scales: bf16_array(
                &vec![0.03125; (outputs * groups) as usize],
                &[outputs, groups],
            ),
            biases: bf16_array(&vec![0.0; (outputs * groups) as usize], &[outputs, groups]),
            bits: 8,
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
fn fused_prepare_default_covers_only_the_validated_prompt_ranges() {
    for tokens in 1..=512 {
        assert_eq!(
            fused_prefill_prologue_enabled(tokens, tokens, false, 8),
            (96..=176).contains(&tokens) || (256..=384).contains(&tokens) || tokens == 512,
            "tokens={tokens}"
        );
    }
    assert!(!fused_prefill_prologue_enabled(512, 2048, false, 8));
    assert!(!fused_prefill_prologue_enabled(1024, 2048, false, 8));
    assert!(!fused_prefill_prologue_enabled(2048, 1024, false, 8));
    for bits in [4, 6, 8] {
        assert!(fused_prefill_prologue_enabled(1024, 1024, false, bits));
    }
    assert!(fused_prefill_prologue_enabled(2048, 2048, false, 8));
    assert!(fused_prefill_prologue_enabled(2048, 2048, false, 6));
    assert!(!fused_prefill_prologue_enabled(2048, 2048, false, 4));
    for bits in [4, 6, 8] {
        assert!(fused_prefill_prologue_enabled(1024, 1024, true, bits));
    }
    assert!(fused_prefill_prologue_enabled(2048, 2048, true, 8));
}

#[test]
fn shifted_convolution_default_is_warm_or_qualified_cold_bits() {
    assert!(shifted_convolution_enabled(2048, true, 8));
    assert!(shifted_convolution_enabled(1024, false, 4));
    assert!(shifted_convolution_enabled(2048, false, 4));
    assert!(shifted_convolution_enabled(2048, false, 6));
    assert!(shifted_convolution_enabled(2048, false, 8));
    for (tokens, warm_prefill, bits) in [(1024, true, 4), (19, false, 4), (1024, false, 8)] {
        assert!(!shifted_convolution_enabled(tokens, warm_prefill, bits));
    }
}

#[test]
fn decode_prework_default_covers_q4_and_q8_with_explicit_override() {
    for bits in [4, 8] {
        assert!(decode_prework_enabled_for(bits, None));
    }
    for bits in [3, 5, 6, 16] {
        assert!(!decode_prework_enabled_for(bits, None));
    }
    for bits in [4, 6, 8, 16] {
        assert!(decode_prework_enabled_for(bits, Some(true)));
        assert!(!decode_prework_enabled_for(bits, Some(false)));
    }
}

#[test]
fn decode_output_metal_default_covers_q4_and_q8_with_explicit_override() {
    for bits in [4, 8] {
        assert!(decode_output_metal_enabled_for(bits, None));
    }
    for bits in [3, 5, 6, 16] {
        assert!(!decode_output_metal_enabled_for(bits, None));
    }
    for bits in [4, 6, 8, 16] {
        assert!(decode_output_metal_enabled_for(bits, Some(true)));
        assert!(!decode_output_metal_enabled_for(bits, Some(false)));
    }
}

#[test]
fn decode_prework_params_default_covers_q8_with_explicit_override() {
    assert!(decode_prework_params_enabled_for(8, None));
    for bits in [3, 4, 5, 6, 16] {
        assert!(!decode_prework_params_enabled_for(bits, None));
    }
    for bits in [4, 6, 8, 16] {
        assert!(decode_prework_params_enabled_for(bits, Some(true)));
        assert!(!decode_prework_params_enabled_for(bits, Some(false)));
    }
}

#[test]
fn recurrent_threadgroup_uses_two_rows_only_for_one_token_decode() {
    assert_eq!(recurrent_prefill_threadgroup_rows_for(1, true), 2);
    assert_eq!(recurrent_prefill_threadgroup_rows_for(1, false), 1);
    for tokens in [2, 4, 8, 128, 2048] {
        assert_eq!(recurrent_prefill_threadgroup_rows_for(tokens, true), 1);
    }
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
fn mapped_convolution_default_covers_all_direct_prefill_regimes() {
    for (tokens, prompt_tokens) in [
        (1, 1),
        (19, 19),
        (128, 128),
        (512, 512),
        (512, 1024),
        (1024, 1024),
    ] {
        assert!(
            mapped_prefill_default(tokens, prompt_tokens),
            "tokens {tokens}, prompt {prompt_tokens}"
        );
    }
    for (tokens, prompt_tokens) in [
        (1024, 1025),
        (1025, 1025),
        (512, 2048),
        (1024, 2048),
        (2048, 2048),
    ] {
        assert!(
            !mapped_prefill_default(tokens, prompt_tokens),
            "tokens {tokens}, prompt {prompt_tokens}"
        );
    }
}

#[test]
fn qkvz_vectorized_eligibility_requires_four_channel_heads() {
    assert!(super::kernels::qkvz_vectorized_eligible(
        &GatedDeltaNetShape::GIGACHAT4
    ));
    assert!(super::kernels::qkvz_vectorized_eligible(
        &GatedDeltaNetShape::new(64, 2, 4, 4)
    ));
    assert!(!super::kernels::qkvz_vectorized_eligible(
        &GatedDeltaNetShape::new(64, 2, 4, 2)
    ));
}

#[test]
fn metal_output_norm_default_covers_cold_19_and_single_chunk_2048() {
    assert!(metal_output_norm_default(19, 19, false, 8));
    assert!(metal_output_norm_default(2048, 2048, true, 8));
    for tokens in [512, 1024, 2048] {
        assert!(metal_output_norm_default(tokens, tokens, false, 8));
    }
    for (tokens, prompt_tokens, warm_prefill) in [
        (19, 19, true),
        (18, 18, false),
        (20, 20, false),
        (19, 38, false),
        (128, 128, false),
        (2048, 1024, false),
        (1024, 2048, true),
    ] {
        assert!(!metal_output_norm_default(
            tokens,
            prompt_tokens,
            warm_prefill,
            8
        ));
    }
}

#[test]
fn metal_output_norm_default_covers_lower_bit_warm_single_chunks() {
    for bits in [4, 6] {
        for tokens in [128, 512, 1024] {
            assert!(metal_output_norm_default(tokens, tokens, true, bits));
        }
        for tokens in [128, 512, 1024, 2048] {
            let expected = if bits == 4 {
                matches!(tokens, 128 | 512 | 1024 | 2048)
            } else {
                matches!(tokens, 128 | 2048)
            };
            assert_eq!(
                metal_output_norm_default(tokens, tokens, false, bits),
                expected
            );
        }
        assert!(!metal_output_norm_default(1024, 2048, true, bits));
        assert!(!metal_output_norm_default(2048, 1024, true, bits));
    }
    for tokens in [512, 1024] {
        assert!(metal_output_norm_default(tokens, tokens, true, 8));
    }
    assert!(!metal_output_norm_default(128, 128, true, 8));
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
        let (vectorized_conv, vectorized_history) =
            direct_convolution_chunk_impl(&history, &mixed, &weights, true).unwrap();
        assert_eq!(
            vectorized_conv.to_vec_cast::<f32>().unwrap(),
            expected_conv.to_vec_cast::<f32>().unwrap(),
            "vectorized convolution output for {tokens} tokens"
        );
        assert_eq!(
            vectorized_history.to_vec_cast::<f32>().unwrap(),
            expected_history.to_vec_cast::<f32>().unwrap(),
            "vectorized history for {tokens} tokens"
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
        let mixed_values = diverse_values(tokens as usize * channels as usize, tokens as u64 + 3);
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
        for (channel, &mixed_value) in mixed_values[..channels as usize].iter().enumerate() {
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
            assert_eq!(qkvz_values[column], mixed_value, "channel {channel}");
        }
        let qkvz = bf16_array(&qkvz_values, &[tokens, shape.qkvz_size()]);
        let (expected_conv, expected_history) =
            direct_convolution_chunk(&history, &mixed, &weights).unwrap();
        let expected_conv = expected_conv.to_vec_exact::<bf16>().unwrap();
        let expected_history = expected_history.to_vec_exact::<bf16>().unwrap();
        for vectorized in [false, true] {
            let (actual_conv, actual_history) = super::kernels::direct_convolution_chunk_qkvz_impl(
                &history, &qkvz, &weights, &shape, vectorized,
            )
            .unwrap();
            assert_eq!(
                actual_conv.to_vec_exact::<bf16>().unwrap(),
                expected_conv,
                "vectorized={vectorized} convolution output for {tokens} tokens"
            );
            assert_eq!(
                actual_history.to_vec_exact::<bf16>().unwrap(),
                expected_history,
                "vectorized={vectorized} history for {tokens} tokens"
            );
        }
    }
}

#[test]
fn direct_convolution_matches_fallback_with_diverse_gigachat_width_values() {
    let channels = GatedDeltaNetShape::GIGACHAT4.mixed_size();
    let history = bf16_array(&diverse_values(3 * channels as usize, 1), &[3, channels]);
    let weights = bf16_array(&diverse_values(channels as usize * 4, 2), &[channels, 1, 4]);
    let mixed = bf16_array(&diverse_values(channels as usize, 3), &[channels]);
    let (expected_conv, expected_history) = convolution_step(&history, &mixed, &weights).unwrap();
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
    let (expected_conv, expected_history) = convolution_chunk(&history, &mixed, &weights).unwrap();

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
        let count = tokens as usize * shape.value_size() as usize;
        let out = Array::from_slice(
            &diverse_fp32_values(count, tokens as u64 + 1),
            &[tokens, shape.num_value_heads, shape.head_dim],
        );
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

fn packed_ba(b_source: &[f32], a_source: &[f32], shape: &GatedDeltaNetShape) -> Array {
    let repeat = shape.head_repeat() as usize;
    let mut ba_values = vec![0.0; shape.ba_size() as usize];
    for value_head in 0..shape.num_value_heads as usize {
        let key_head = value_head / repeat;
        let base = key_head * 2 * repeat + value_head % repeat;
        ba_values[base] = b_source[value_head];
        ba_values[base + repeat] = a_source[value_head];
    }
    bf16_array(&ba_values, &[shape.ba_size()])
}

#[test]
fn fused_decode_prework_matches_separate_gigachat_path_bitwise() {
    let shape = GatedDeltaNetShape::GIGACHAT4;
    let qkvz = bf16_array(&values(12288, 17, 3, 0.25), &[12288]);
    let history = bf16_array(&values(3 * 8192, 23, 5, 0.5), &[3, 8192]);
    let weights = bf16_array(&values(8192 * 4, 29, 7, 0.125), &[8192, 1, 4]);
    let b_source = values(32, 37, 11, 0.25);
    let a_source = values(32, 41, 13, 0.25);
    let b = bf16_array(&b_source, &[32]);
    let a = bf16_array(&a_source, &[32]);
    let a_log = bf16_array(&values(32, 43, 17, 0.125), &[32]);
    let dt_bias = bf16_array(&values(32, 47, 19, 0.125), &[32]);
    let ba = packed_ba(&b_source, &a_source, &shape);
    let (split_b, split_a) = split_decode_ba(&ba, &shape).unwrap();
    assert_eq!(
        split_b.to_vec_exact::<bf16>().unwrap(),
        b.to_vec_exact::<bf16>().unwrap()
    );
    assert_eq!(
        split_a.to_vec_exact::<bf16>().unwrap(),
        a.to_vec_exact::<bf16>().unwrap()
    );

    let mut raw = qkvz
        .reshape(&[16, 768])
        .unwrap()
        .split_at_indices(&[128, 256, 512], -1)
        .unwrap();
    let raw_q = raw.remove(0).reshape(&[-1]).unwrap();
    let raw_k = raw.remove(0).reshape(&[-1]).unwrap();
    let raw_v = raw.remove(0).reshape(&[-1]).unwrap();
    let expected_z = raw.remove(0).reshape(&[-1]).unwrap();
    let mixed = ops::concatenate(&[&raw_q, &raw_k, &raw_v], 0).unwrap();
    let (expected_conv, expected_history) = convolution_step(&history, &mixed, &weights).unwrap();
    let mut expected_conv = expected_conv.split_at_indices(&[2048, 4096], 0).unwrap();
    let conv_q = expected_conv.remove(0);
    let conv_k = expected_conv.remove(0);
    let expected_v = expected_conv.remove(0);
    let expected_q = normalize_and_repeat(&conv_q, &shape).unwrap();
    let expected_k = normalize_and_repeat(&conv_k, &shape).unwrap();
    let expected_beta = nn::sigmoid(&b).unwrap();
    let expected_decay = decay_factor(&a, &a_log, &dt_bias).unwrap();

    let legacy = fused_decode_prework(&qkvz, &history, &weights).unwrap();
    let params =
        fused_decode_prework_params(&qkvz, &history, &weights, &ba, &a_log, &dt_bias).unwrap();
    let expected_q_values = expected_q.to_vec_exact::<f32>().unwrap();
    let expected_k_values = expected_k.to_vec_exact::<f32>().unwrap();
    let expected_v_values = expected_v.to_vec_exact::<bf16>().unwrap();
    let expected_z_values = expected_z.to_vec_exact::<bf16>().unwrap();
    let expected_history_values = expected_history.to_vec_exact::<bf16>().unwrap();
    for (q, k, v, z, history) in [
        (
            &legacy.q,
            &legacy.k,
            &legacy.v,
            &legacy.z,
            &legacy.convolution_history,
        ),
        (
            &params.q,
            &params.k,
            &params.v,
            &params.z,
            &params.convolution_history,
        ),
    ] {
        assert_eq!(q.to_vec_exact::<f32>().unwrap(), expected_q_values);
        assert_eq!(k.to_vec_exact::<f32>().unwrap(), expected_k_values);
        assert_eq!(v.to_vec_exact::<bf16>().unwrap(), expected_v_values);
        assert_eq!(z.to_vec_exact::<bf16>().unwrap(), expected_z_values);
        assert_eq!(
            history.to_vec_exact::<bf16>().unwrap(),
            expected_history_values
        );
    }
    assert_eq!(
        params.beta.to_vec_exact::<bf16>().unwrap(),
        expected_beta.to_vec_exact::<bf16>().unwrap()
    );
    assert_eq!(
        params.decay.to_vec_exact::<f32>().unwrap(),
        expected_decay.to_vec_exact::<f32>().unwrap()
    );

    let recurrent = Array::from_slice(&values(32 * 128 * 128, 31, 9, 0.125), &[32, 128, 128]);
    let (expected_state, expected_out) = prefill_recurrent_step(
        &recurrent,
        &conv_q,
        &conv_k,
        &expected_v,
        &b,
        &a,
        &a_log,
        &dt_bias,
        &shape,
    )
    .unwrap();
    for two_row_decode in [false, true] {
        let prepared = prefill_recurrent_step_prepared(
            &recurrent,
            &legacy.q,
            &legacy.k,
            &legacy.v,
            &b,
            &a,
            &a_log,
            &dt_bias,
            &shape,
            two_row_decode,
        )
        .unwrap();
        let fused = prefill_recurrent_step_with_beta(
            &recurrent,
            &params.q,
            &params.k,
            &params.v,
            &params.beta,
            &params.decay,
            &shape,
            two_row_decode,
        )
        .unwrap();
        for (actual_state, actual_out) in [prepared, fused] {
            assert_eq!(
                actual_state.to_vec_exact::<f32>().unwrap(),
                expected_state.to_vec_exact::<f32>().unwrap()
            );
            assert_eq!(
                actual_out.to_vec_exact::<f32>().unwrap(),
                expected_out.to_vec_exact::<f32>().unwrap()
            );
        }
    }
}

#[test]
fn fused_decode_prework_params_match_wide_bf16_parameters() {
    let shape = GatedDeltaNetShape::GIGACHAT4;
    let qkvz = bf16_array(&values(12288, 17, 3, 0.25), &[12288]);
    let history = bf16_array(&values(3 * 8192, 23, 5, 0.5), &[3, 8192]);
    let weights = bf16_array(&values(8192 * 4, 29, 7, 0.125), &[8192, 1, 4]);
    let b_source = diverse_values(32, 137);
    let a_source = diverse_values(32, 139);
    let b = bf16_array(&b_source, &[32]);
    let a = bf16_array(&a_source, &[32]);
    let a_log = bf16_array(&diverse_values(32, 141), &[32]);
    let dt_bias = bf16_array(&diverse_values(32, 143), &[32]);
    let ba = packed_ba(&b_source, &a_source, &shape);

    let actual =
        fused_decode_prework_params(&qkvz, &history, &weights, &ba, &a_log, &dt_bias).unwrap();
    let expected_beta = nn::sigmoid(&b).unwrap();
    let expected_decay = decay_factor(&a, &a_log, &dt_bias).unwrap();
    assert_eq!(
        actual.beta.to_vec_exact::<bf16>().unwrap(),
        expected_beta.to_vec_exact::<bf16>().unwrap()
    );
    assert_eq!(
        actual.decay.to_vec_exact::<f32>().unwrap(),
        expected_decay.to_vec_exact::<f32>().unwrap()
    );
}

#[test]
fn decode_fused_default_covers_q4_and_q8_with_explicit_override() {
    for bits in [4, 8] {
        assert!(decode_fused_enabled_for(bits, None));
    }
    for bits in [3, 5, 6, 16] {
        assert!(!decode_fused_enabled_for(bits, None));
    }
    for bits in [4, 6, 8, 16] {
        assert!(decode_fused_enabled_for(bits, Some(true)));
        assert!(!decode_fused_enabled_for(bits, Some(false)));
    }
}

#[test]
fn fused_decode_respects_prework_params_and_recurrent_fallback_flags() {
    assert!(decode_fused_active(true, None, true));
    assert!(decode_fused_active(true, Some(true), true));
    assert!(!decode_fused_active(true, Some(false), true));
    assert!(!decode_fused_active(true, None, false));
    assert!(!decode_fused_active(false, None, true));
}

#[test]
fn fused_decode_head_matches_composed_decode_paths_bitwise() {
    let shape = GatedDeltaNetShape::GIGACHAT4;
    let qkvz_step =
        |step: usize| bf16_array(&diverse_values(12288, 401 + step as u64 * 17), &[12288]);
    let initial_history = bf16_array(&diverse_values(3 * 8192, 431), &[3, 8192]);
    let weights = bf16_array(&diverse_values(8192 * 4, 433), &[8192, 1, 4]);
    let b_source = diverse_values(32, 435);
    let a_source = diverse_values(32, 437);
    let a_log = bf16_array(&diverse_values(32, 439), &[32]);
    let dt_bias = bf16_array(&diverse_values(32, 441), &[32]);
    let ba = packed_ba(&b_source, &a_source, &shape);
    let norm = bf16_array(&diverse_values(128, 443), &[128]);
    let initial_state =
        Array::from_slice(&diverse_fp32_values(32 * 128 * 128, 445), &[32, 128, 128]);
    let reference_step = |qkvz: &Array, history: &Array, state: &Array| {
        let (split_b, split_a) = split_decode_ba(&ba, &shape).unwrap();
        let legacy_pre = fused_decode_prework(qkvz, history, &weights).unwrap();
        let params_pre =
            fused_decode_prework_params(qkvz, history, &weights, &ba, &a_log, &dt_bias).unwrap();
        let (legacy_state, legacy_out) = prefill_recurrent_step_prepared(
            state,
            &legacy_pre.q,
            &legacy_pre.k,
            &legacy_pre.v,
            &split_b,
            &split_a,
            &a_log,
            &dt_bias,
            &shape,
            true,
        )
        .unwrap();
        let (params_state, params_out) = prefill_recurrent_step_with_beta(
            state,
            &params_pre.q,
            &params_pre.k,
            &params_pre.v,
            &params_pre.beta,
            &params_pre.decay,
            &shape,
            true,
        )
        .unwrap();
        let legacy_z = legacy_pre.z.reshape(&[1, 16, 256]).unwrap();
        let legacy_gated = metal_gated_output_norm(
            &legacy_out.reshape(&[1, 32, 128]).unwrap(),
            &legacy_z,
            &norm,
            &shape,
        )
        .unwrap()
        .reshape(&[4096])
        .unwrap();
        let params_z = params_pre.z.reshape(&[1, 16, 256]).unwrap();
        let params_gated = metal_gated_output_norm(
            &params_out.reshape(&[1, 32, 128]).unwrap(),
            &params_z,
            &norm,
            &shape,
        )
        .unwrap()
        .reshape(&[4096])
        .unwrap();
        assert_eq!(
            legacy_gated.to_vec_exact::<bf16>().unwrap(),
            params_gated.to_vec_exact::<bf16>().unwrap()
        );
        assert_eq!(
            legacy_state.to_vec_exact::<f32>().unwrap(),
            params_state.to_vec_exact::<f32>().unwrap()
        );
        assert_eq!(
            legacy_pre
                .convolution_history
                .to_vec_exact::<bf16>()
                .unwrap(),
            params_pre
                .convolution_history
                .to_vec_exact::<bf16>()
                .unwrap()
        );
        (legacy_gated, legacy_pre.convolution_history, legacy_state)
    };

    let mut ref_history = initial_history.clone();
    let mut ref_state = initial_state.clone();
    let mut fused_history = initial_history;
    let mut fused_state = initial_state;
    for step in 0..2 {
        let qkvz = qkvz_step(step);
        let (expected_gated, expected_history, expected_state) =
            reference_step(&qkvz, &ref_history, &ref_state);
        let fused = fused_decode_head(
            &qkvz,
            &fused_history,
            &weights,
            &ba,
            &a_log,
            &dt_bias,
            &norm,
            &fused_state,
        )
        .unwrap();
        assert_eq!(fused.gated.shape(), [4096]);
        assert_eq!(fused.gated.dtype(), Dtype::Bfloat16);
        assert_eq!(fused.convolution_history.shape(), [3, 8192]);
        assert_eq!(fused.convolution_history.dtype(), Dtype::Bfloat16);
        assert_eq!(fused.recurrent_state.shape(), [32, 128, 128]);
        assert_eq!(fused.recurrent_state.dtype(), Dtype::Float32);
        assert_eq!(
            fused.gated.to_vec_exact::<bf16>().unwrap(),
            expected_gated.to_vec_exact::<bf16>().unwrap(),
            "step {step}: gated output"
        );
        assert_eq!(
            fused.convolution_history.to_vec_exact::<bf16>().unwrap(),
            expected_history.to_vec_exact::<bf16>().unwrap(),
            "step {step}: convolution history"
        );
        assert_eq!(
            fused.recurrent_state.to_vec_exact::<f32>().unwrap(),
            expected_state.to_vec_exact::<f32>().unwrap(),
            "step {step}: recurrent state"
        );
        ref_history = expected_history;
        ref_state = expected_state;
        fused_history = fused.convolution_history;
        fused_state = fused.recurrent_state;
    }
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
    let mut expected_state = Array::from_slice(&initial, &[heads as i32, dim as i32, dim as i32]);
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
fn recurrent_prefill_vec2_defaults_on_with_fallback() {
    assert!(recurrent_prefill_vec2_policy(None));
    for enabled in ["vec2", "2", "on", "fused"] {
        assert!(recurrent_prefill_vec2_policy(Some(enabled)));
    }
    for disabled in ["scalar", "1", "off", "legacy", ""] {
        assert!(!recurrent_prefill_vec2_policy(Some(disabled)));
    }
}

#[test]
fn recurrent_prefill_vec2_matches_scalar_bitwise() {
    let shape = GatedDeltaNetShape::GIGACHAT4;
    let state_values = diverse_fp32_values(32 * 128 * 128, 0x91a2_b3c4);
    let state = Array::from_slice(&state_values, &[32, 128, 128]);
    for tokens in [1_i32, 2] {
        let q = bf16_array(
            &diverse_values(tokens as usize * 32 * 128, 0x1234_5678),
            &[tokens, 32, 128],
        )
        .as_dtype(Dtype::Float32)
        .unwrap();
        let k = bf16_array(
            &diverse_values(tokens as usize * 32 * 128, 0x9abc_def1),
            &[tokens, 32, 128],
        )
        .as_dtype(Dtype::Float32)
        .unwrap();
        let v = bf16_array(
            &diverse_values(tokens as usize * 32 * 128, 0x2468_ace0),
            &[tokens, 32 * 128],
        );
        let beta = bf16_array(
            &values(tokens as usize * 32, 7, 3, 0.125)
                .into_iter()
                .map(|value| (value + 1.0) * 0.5)
                .collect::<Vec<_>>(),
            &[tokens, 32],
        );
        let decay_values = (0..tokens as usize * 32)
            .map(|index| 0.5 + (index % 29) as f32 / 64.0)
            .collect::<Vec<_>>();
        let decay = Array::from_slice(&decay_values, &[tokens, 32]);
        for two_row_decode in [false, true] {
            let (expected_state, expected_out) = fused_recurrent_prefill_with_beta_for(
                &state,
                &q,
                &k,
                &v,
                &beta,
                &decay,
                &shape,
                two_row_decode,
                false,
            )
            .unwrap();
            let (actual_state, actual_out) = fused_recurrent_prefill_with_beta_for(
                &state,
                &q,
                &k,
                &v,
                &beta,
                &decay,
                &shape,
                two_row_decode,
                true,
            )
            .unwrap();
            let expected_state_values = expected_state.to_vec_exact::<f32>().unwrap();
            let actual_state_values = actual_state.to_vec_exact::<f32>().unwrap();
            let expected_out_values = expected_out.to_vec_exact::<f32>().unwrap();
            let actual_out_values = actual_out.to_vec_exact::<f32>().unwrap();
            assert!(expected_state_values.iter().all(|value| value.is_finite()));
            assert!(expected_out_values.iter().all(|value| value.is_finite()));
            assert_eq!(actual_state_values, expected_state_values);
            assert_eq!(actual_out_values, expected_out_values);
        }
    }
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
        fused_recurrent_prefill(&initial, &q, &k, &v, &b, &decay, &shape, false).unwrap();

    assert_eq!(actual_state.shape(), [32, 128, 128]);
    assert_eq!(actual_state.dtype(), Dtype::Float32);
    assert_eq!(actual_out.shape(), [tokens, 32, 128]);
    assert_eq!(actual_out.dtype(), Dtype::Float32);
    let actual_values = actual_state.to_vec_exact::<f32>().unwrap();
    let expected_values = expected_state.to_vec_exact::<f32>().unwrap();
    for (index, (&actual, &expected)) in actual_values.iter().zip(&expected_values).enumerate() {
        assert_eq!(actual, expected, "state element {index}");
    }
    let actual_values = actual_out.to_vec_exact::<f32>().unwrap();
    let expected_values = expected_out.to_vec_exact::<f32>().unwrap();
    for (index, (&actual, &expected)) in actual_values.iter().zip(&expected_values).enumerate() {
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
        false,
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
        false,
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
        false,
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
                false,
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
fn shared_chunked_recurrence_matches_legacy_bitwise() {
    for tokens in [1, 2, 7, 8, 9, 17, 129] {
        let input = prepared_gigachat_prefill(tokens, "normal", true);
        let beta = nn::sigmoid(&input.b).unwrap();
        let legacy = chunked_recurrent_prefill_with_beta_variant(
            &input.initial,
            &input.q,
            &input.k,
            &input.v,
            &beta,
            &input.log_decay,
            &GatedDeltaNetShape::GIGACHAT4,
            false,
            4,
        )
        .unwrap();
        for sgs in [2, 4, 8, 16] {
            let shared = chunked_recurrent_prefill_with_beta_variant(
                &input.initial,
                &input.q,
                &input.k,
                &input.v,
                &beta,
                &input.log_decay,
                &GatedDeltaNetShape::GIGACHAT4,
                true,
                sgs,
            )
            .unwrap();
            let context = format!("tokens {tokens}, SGS {sgs}");
            assert_exact_f32(&shared.0, &legacy.0, &format!("{context}: state"));
            assert_exact_f32(&shared.1, &legacy.1, &format!("{context}: output"));
        }
    }
}

#[test]
fn chunked_recurrence_shared_policy_defaults_and_overrides() {
    assert!(chunked_recurrence_shared_policy(None));
    assert!(chunked_recurrence_shared_policy(Some("shared")));
    assert!(chunked_recurrence_shared_policy(Some("8")));
    for legacy in ["legacy", "original", "off", "0", "false"] {
        assert!(!chunked_recurrence_shared_policy(Some(legacy)));
    }
    assert_eq!(chunked_recurrence_sgs_policy(None), 16);
    assert_eq!(chunked_recurrence_sgs_policy(Some("4")), 4);
    for invalid in ["1", "3", "32", "legacy", "8 "] {
        assert_eq!(chunked_recurrence_sgs_policy(Some(invalid)), 16);
    }
    for sgs in [2, 4, 8, 16] {
        assert_eq!(chunked_recurrence_sgs_policy(Some(&sgs.to_string())), sgs);
    }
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

#[test]
fn gdn_qkvz_ba_policy_defaults_on_with_explicit_fallbacks() {
    crate::test_support::assert_default_on_metal_policy(gdn_qkvz_ba_policy);
    assert!(!gdn_qkvz_ba_policy(Some("none")));
}

#[test]
fn fused_gigachat_input_projection_matches_separate_stock_outputs() {
    let shape = GatedDeltaNetShape::GIGACHAT4;
    let groups = shape.hidden_size / 64;
    let weights = GatedDeltaNetWeights {
        in_proj_qkvz: Linear::Affine {
            weight: ops::zeros_dtype(
                &[shape.qkvz_size(), shape.hidden_size * 4 / 32],
                Dtype::Uint32,
            )
            .unwrap(),
            scales: ops::zeros_dtype(&[shape.qkvz_size(), groups], Dtype::Bfloat16).unwrap(),
            biases: ops::zeros_dtype(&[shape.qkvz_size(), groups], Dtype::Bfloat16).unwrap(),
            bits: 4,
        },
        in_proj_ba: dense(
            &diverse_values(
                shape.ba_size() as usize * shape.hidden_size as usize,
                0x1234,
            ),
            &[shape.ba_size(), shape.hidden_size],
        ),
        conv1d_weight: Array::zeros::<bf16>(&[shape.mixed_size(), 1, GDN_CONV_KERNEL_SIZE])
            .unwrap(),
        a_log: Array::zeros::<bf16>(&[shape.num_value_heads]).unwrap(),
        dt_bias: Array::zeros::<bf16>(&[shape.num_value_heads]).unwrap(),
        norm_weight: Array::zeros::<bf16>(&[shape.head_dim]).unwrap(),
        out_proj: Linear::Dense {
            weight: Array::zeros::<bf16>(&[shape.hidden_size, shape.value_size()]).unwrap(),
        },
    };
    let layer = GatedDeltaNet::new(weights, shape);
    let x = bf16_array(
        &diverse_values(shape.hidden_size as usize, 0x5678),
        &[shape.hidden_size],
    );
    let (qkvz, ba) = layer.project_input_parts(&x).unwrap();
    let expected_qkvz = layer.weights.in_proj_qkvz.forward_stock(&x).unwrap();
    let expected_ba = layer.weights.in_proj_ba.forward_stock(&x).unwrap();
    assert_eq!(qkvz.shape(), [shape.qkvz_size()]);
    assert_eq!(ba.shape(), [shape.ba_size()]);
    assert_eq!(
        qkvz.to_vec_exact::<bf16>().unwrap(),
        expected_qkvz.to_vec_exact::<bf16>().unwrap()
    );
    let ba_values = ba.to_vec_exact::<bf16>().unwrap();
    assert_eq!(ba_values, expected_ba.to_vec_exact::<bf16>().unwrap());
    assert!(ba_values.iter().any(|value| *value != bf16::ZERO));
}
