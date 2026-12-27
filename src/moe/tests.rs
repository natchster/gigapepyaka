use std::collections::BTreeSet;

use half::bf16;

use super::*;
use crate::ops::Linear;
use crate::test_support::{
    assert_bf16_close, assert_default_on_metal_policy, bf16_array, dense, round_bf16,
};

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
    q8_linear_with_scale(seed, rows, inputs, 0.03125, 0.0625)
}

fn q8_linear_with_scale(
    seed: usize,
    rows: usize,
    inputs: usize,
    scale_factor: f32,
    bias_factor: f32,
) -> Linear {
    let quantized = (0..rows * inputs)
        .map(|index| ((index * 37 + seed * 61 + index / inputs * 29) % 256) as u8)
        .collect::<Vec<_>>();
    let groups = inputs / 64;
    let scales = (0..rows * groups)
        .map(|index| scale_factor * (1 + (index + seed) % 5) as f32)
        .collect::<Vec<_>>();
    let biases = (0..rows * groups)
        .map(|index| bias_factor * ((index + seed) % 7) as f32 - 3.0 * bias_factor)
        .collect::<Vec<_>>();
    Linear::Affine {
        weight: Array::from_slice(&pack_q8(&quantized), &[rows as i32, (inputs / 4) as i32]),
        scales: bf16_array(&scales, &[rows as i32, groups as i32]),
        biases: bf16_array(&biases, &[rows as i32, groups as i32]),
        bits: 8,
    }
}

fn q4_linear(seed: usize, rows: usize, inputs: usize) -> Linear {
    q4_linear_with_scale(seed, rows, inputs, 0.0005, 0.01)
}

fn q4_linear_with_scale(
    seed: usize,
    rows: usize,
    inputs: usize,
    scale_factor: f32,
    bias_factor: f32,
) -> Linear {
    assert_eq!(inputs % 64, 0);
    let groups = inputs / 64;
    let scales = (0..rows * groups)
        .map(|index| scale_factor * (1 + (index + seed) % 5) as f32)
        .collect::<Vec<_>>();
    let biases = (0..rows * groups)
        .map(|index| bias_factor * ((index + seed) % 7) as f32 - 3.0 * bias_factor)
        .collect::<Vec<_>>();
    Linear::Affine {
        weight: Array::from_slice(
            &packed_grouped_affine_weights(1, rows, inputs, 4, seed),
            &[rows as i32, (inputs / 8) as i32],
        ),
        scales: bf16_array(&scales, &[rows as i32, groups as i32]),
        biases: bf16_array(&biases, &[rows as i32, groups as i32]),
        bits: 4,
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
    let experts = (0..10).map(q8_mlp).collect::<Vec<_>>();
    let shared_expert = q8_mlp(11);
    let bias = Array::from_slice(&[0.0_f32; 10], &[10]);
    let router = Router::new(router_weight, bias).with_epsilon(epsilon);
    let legacy = Moe::new(router.clone(), experts.clone(), shared_expert.clone());
    let grouped = Moe {
        router,
        experts: RoutedExperts {
            storage: ExpertStorage::Grouped(GroupedExperts::pack(&experts).unwrap()),
        },
        shared_expert,
        backend: MoeBackend::GatherQmm,
        prefill_warm: Cell::new(false),
        decode_warm: Cell::new(false),
    };
    let x = (0..64)
        .map(|index| (index % 17) as f32 * 0.125 - 1.0)
        .collect::<Vec<_>>();
    (legacy, grouped, bf16_array(&x, &[64]))
}

fn grouped_q8_linear(experts: usize, rows: usize, inputs: usize) -> GroupedLinear {
    grouped_q8_linear_with_seed(experts, rows, inputs, 0)
}

fn packed_grouped_q8_weights(experts: usize, rows: usize, inputs: usize, seed: usize) -> Vec<u32> {
    packed_grouped_affine_weights(experts, rows, inputs, 8, seed)
}

// The affine test weights repeat with period 2^bits because the per-element step is 37
// and inputs are multiples of 64. Precomputing one period per row base keeps large
// GigaChat-shape parity fixtures cheap while producing the exact same words.
fn affine_word_pattern(bits: usize, base: usize) -> Vec<u32> {
    let mask = (1usize << bits) - 1;
    let mut value = base & mask;
    let element_width = 1usize << bits;
    let mut words = Vec::new();
    match bits {
        4 => {
            for _ in 0..element_width / 8 {
                let mut word = 0_u32;
                for shift in (0..32).step_by(4) {
                    word |= (value as u32) << shift;
                    value = (value + 37) & mask;
                }
                words.push(word);
            }
        }
        6 => {
            for _ in 0..element_width / 16 {
                let mut word = 0_u128;
                for shift in (0..96).step_by(6) {
                    word |= (value as u128) << shift;
                    value = (value + 37) & mask;
                }
                words.push(word as u32);
                words.push((word >> 32) as u32);
                words.push((word >> 64) as u32);
            }
        }
        8 => {
            for _ in 0..element_width / 4 {
                let b0 = value as u32;
                value = (value + 37) & mask;
                let b1 = value as u32;
                value = (value + 37) & mask;
                let b2 = value as u32;
                value = (value + 37) & mask;
                let b3 = value as u32;
                value = (value + 37) & mask;
                words.push(b0 | (b1 << 8) | (b2 << 16) | (b3 << 24));
            }
        }
        _ => unreachable!(),
    }
    words
}

fn packed_grouped_affine_weights(
    experts: usize,
    rows: usize,
    inputs: usize,
    bits: usize,
    seed: usize,
) -> Vec<u32> {
    assert!(matches!(bits, 4 | 6 | 8));
    assert_eq!(inputs % 64, 0);
    let mask = (1usize << bits) - 1;
    let patterns = (0..=mask)
        .map(|base| affine_word_pattern(bits, base))
        .collect::<Vec<_>>();
    let row_words = inputs * bits / 32;
    let mut packed = Vec::with_capacity(experts * rows * row_words);
    for expert in 0..experts {
        for row in 0..rows {
            let global_row = expert * rows + row;
            let base =
                (global_row * inputs * 37 + global_row * 29 + expert * 61 + seed * 43) & mask;
            let pattern = &patterns[base];
            let mut remaining = row_words;
            while remaining > 0 {
                let take = remaining.min(pattern.len());
                packed.extend_from_slice(&pattern[..take]);
                remaining -= take;
            }
        }
    }
    assert_eq!(packed.len(), experts * rows * inputs * bits / 32);
    packed
}

fn grouped_q8_linear_with_seed(
    experts: usize,
    rows: usize,
    inputs: usize,
    seed: usize,
) -> GroupedLinear {
    let groups = inputs / 64;
    let scales = (0..experts * rows * groups)
        .map(|index| 0.03125 * (1 + (index + seed) % 5) as f32)
        .collect::<Vec<_>>();
    let biases = (0..experts * rows * groups)
        .map(|index| ((index + seed) % 7) as f32 * 0.0625 - 0.1875)
        .collect::<Vec<_>>();
    GroupedLinear {
        weight: Array::from_slice(
            &packed_grouped_q8_weights(experts, rows, inputs, seed),
            &[experts as i32, rows as i32, (inputs / 4) as i32],
        ),
        scales: bf16_array(&scales, &[experts as i32, rows as i32, groups as i32]),
        biases: bf16_array(&biases, &[experts as i32, rows as i32, groups as i32]),
        bits: 8,
    }
}

fn affine_linear_with_seed(rows: usize, inputs: usize, bits: usize, seed: usize) -> Linear {
    let groups = inputs / 64;
    let scales = (0..rows * groups)
        .map(|index| 0.03125 * (1 + (index + seed) % 5) as f32)
        .collect::<Vec<_>>();
    let biases = (0..rows * groups)
        .map(|index| ((index + seed) % 7) as f32 * 0.0625 - 0.1875)
        .collect::<Vec<_>>();
    Linear::Affine {
        weight: Array::from_slice(
            &packed_grouped_affine_weights(1, rows, inputs, bits, seed),
            &[rows as i32, (inputs * bits / 32) as i32],
        ),
        scales: bf16_array(&scales, &[rows as i32, groups as i32]),
        biases: bf16_array(&biases, &[rows as i32, groups as i32]),
        bits: bits as u8,
    }
}

fn grouped_affine_linear_with_seed(
    experts: usize,
    rows: usize,
    inputs: usize,
    bits: usize,
    seed: usize,
) -> GroupedLinear {
    let groups = inputs / 64;
    let scales = (0..experts * rows * groups)
        .map(|index| 0.03125 * (1 + (index + seed) % 5) as f32)
        .collect::<Vec<_>>();
    let biases = (0..experts * rows * groups)
        .map(|index| ((index + seed) % 7) as f32 * 0.0625 - 0.1875)
        .collect::<Vec<_>>();
    GroupedLinear {
        weight: Array::from_slice(
            &packed_grouped_affine_weights(experts, rows, inputs, bits, seed),
            &[experts as i32, rows as i32, (inputs * bits / 32) as i32],
        ),
        scales: bf16_array(&scales, &[experts as i32, rows as i32, groups as i32]),
        biases: bf16_array(&biases, &[experts as i32, rows as i32, groups as i32]),
        bits: bits as u8,
    }
}

const FULL_TILED_CONFIGS: &[(i32, i32, bool)] = &[
    (32, 32, false),
    (32, 32, true),
    (32, 64, false),
    (32, 64, true),
    (48, 32, false),
    (48, 32, true),
    (48, 64, false),
    (48, 64, true),
    (64, 32, false),
    (64, 32, true),
    (64, 64, false),
    (64, 64, true),
];

fn assert_tiled_matches_mlx(linear: &GroupedLinear, ids: &[u32], gather: bool, max_abs: f32) {
    assert_tiled_matches_mlx_configs(linear, ids, gather, max_abs, FULL_TILED_CONFIGS);
}

fn assert_tiled_matches_mlx_configs(
    linear: &GroupedLinear,
    ids: &[u32],
    gather: bool,
    max_abs: f32,
    configs: &[(i32, i32, bool)],
) {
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
        if !configs.iter().any(|&(tile, _, _)| tile == tile_rows) {
            continue;
        }
        let baseline = linear
            .gather_tiled_impl(&x, &ids, lhs, tile_rows, None, 32, false)
            .unwrap()
            .remove(0);
        assert_eq!(baseline.shape(), expected.shape());
        assert_eq!(baseline.dtype(), Dtype::Bfloat16);
        let baseline_values = baseline.to_vec_cast::<f32>().unwrap();
        for (index, (&actual, &expected)) in
            baseline_values.iter().zip(&expected_values).enumerate()
        {
            let difference = (actual - expected).abs();
            assert!(
                actual.is_finite()
                    && expected.is_finite()
                    && difference <= max_abs + 0.05 * expected.abs(),
                "BM={tile_rows}, BK=32, adaptive=false, rows={rows}, gather={gather}, element={index}: got {actual}, expected {expected}, |error|={difference}, absolute limit={max_abs}"
            );
        }
        for &(tile, block_k, adaptive) in configs {
            if tile != tile_rows || (block_k == 32 && !adaptive) {
                continue;
            }
            let actual = linear
                .gather_tiled_impl(&x, &ids, lhs, tile_rows, None, block_k, adaptive)
                .unwrap()
                .remove(0);
            assert_eq!(actual.shape(), expected.shape());
            assert_eq!(actual.dtype(), Dtype::Bfloat16);
            assert_same_bf16(&actual, &baseline);
        }
    }
}

fn assert_grouped_down_eligibility(
    eligible: fn(&GroupedLinear, &Array, &Array) -> bool,
    bits: usize,
    wrong_bits: u8,
) {
    let down = grouped_affine_linear_with_seed(1, 2560, 768, bits, 2);
    let hidden = bf16_array(&[0.0_f32; 8 * 768], &[8, 1, 768]);
    let ids = Array::from_slice(&[0_u32; 8], &[8]);
    assert!(eligible(&down, &hidden, &ids));
    let hidden_wrong_rank = bf16_array(&[0.0_f32; 8 * 768], &[8, 768]);
    assert!(!eligible(&down, &hidden_wrong_rank, &ids));
    let hidden_float32 = Array::from_slice(&[0.0_f32; 8 * 768], &[8, 1, 768]);
    assert!(!eligible(&down, &hidden_float32, &ids));
    let ids_short = Array::from_slice(&[0_u32; 7], &[7]);
    assert!(!eligible(&down, &hidden, &ids_short));
    let mut mismatched = down.clone();
    mismatched.bits = wrong_bits;
    assert!(!eligible(&mismatched, &hidden, &ids));
}

fn assert_same_bf16(actual: &Array, expected: &Array) {
    assert_eq!(actual.shape(), expected.shape());
    assert_eq!(actual.dtype(), Dtype::Bfloat16);
    assert_eq!(expected.dtype(), Dtype::Bfloat16);
    let actual = actual.to_vec_cast::<bf16>().unwrap();
    let expected = expected.to_vec_cast::<bf16>().unwrap();
    for (index, (&actual, &expected)) in actual.iter().zip(&expected).enumerate() {
        assert_eq!(actual, expected, "element {index}");
    }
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

#[test]
fn packed_test_weight_builders_match_reference_formula() {
    let (experts, rows, inputs) = (3, 4, 64);
    let elements = experts * rows * inputs;
    for bits in [4, 6, 8] {
        for seed in [0, 1] {
            let quantized = (0..elements)
                .map(|index| {
                    ((index * 37 + index / inputs * 29 + index / (rows * inputs) * 61 + seed * 43)
                        % (1 << bits)) as u32
                })
                .collect::<Vec<_>>();
            let mut expected = Vec::with_capacity(elements * bits / 32);
            let mut word = 0_u64;
            let mut used = 0;
            for value in quantized {
                word |= u64::from(value) << used;
                used += bits;
                if used >= 32 {
                    expected.push(word as u32);
                    word >>= 32;
                    used -= 32;
                }
            }
            assert_eq!(used, 0);
            assert_eq!(
                packed_grouped_affine_weights(experts, rows, inputs, bits, seed),
                expected,
                "bits={bits} seed={seed}"
            );
        }
    }
    for seed in [0, 1] {
        let quantized = (0..elements)
            .map(|index| {
                ((index * 37 + index / inputs * 29 + index / (rows * inputs) * 61 + seed * 43)
                    % 256) as u8
            })
            .collect::<Vec<_>>();
        assert_eq!(
            packed_grouped_q8_weights(experts, rows, inputs, seed),
            pack_q8(&quantized),
            "q8 seed={seed}"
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
fn metal_moe_combine_matches_eager_bitwise() {
    let mut seed = 0x51a7_3c29u32;
    let mut next = || {
        seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        ((seed >> 8) as f32 / 16_777_216.0) * 2.0 - 1.0
    };
    let experts = bf16_array(
        &(0..EXPERTS_PER_TOKEN * 2560)
            .map(|_| next() * 12.0)
            .collect::<Vec<_>>(),
        &[EXPERTS_PER_TOKEN as i32, 2560],
    );
    let weights = Array::from_slice(
        &(0..EXPERTS_PER_TOKEN)
            .map(|_| next().abs() * 0.375)
            .collect::<Vec<_>>(),
        &[EXPERTS_PER_TOKEN as i32],
    );
    let shared = bf16_array(
        &(0..2560).map(|_| next() * 8.0).collect::<Vec<_>>(),
        &[2560],
    );
    let eager = combine_routed_shared_eager(&experts, &weights, &shared).unwrap();
    let metal = combine_routed_shared_metal(&experts, &weights, &shared).unwrap();
    assert_eq!(metal.shape(), eager.shape());
    assert_eq!(
        metal.to_vec_exact::<bf16>().unwrap(),
        eager.to_vec_exact::<bf16>().unwrap()
    );
}

#[test]
fn moe_combine_policy_defaults_on_with_explicit_fallback() {
    assert!(moe_combine_policy(None));
    for enabled in ["metal", "on", "fused"] {
        assert!(moe_combine_policy(Some(enabled)));
    }
    for disabled in ["off", "0", "false", "none", "eager", "legacy"] {
        assert!(!moe_combine_policy(Some(disabled)));
    }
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
    let expected: [f32; 2] =
        std::array::from_fn(|axis| round_bf16(round_bf16(expected_routed[axis]) + shared[axis]));
    assert_bf16_close(&output, &expected, 3);

    let unselected = reference_mlp(0.25 + 2.0 * 0.125);
    assert!(!ids.contains(&2));
    assert!(unselected[0] > 0.0);
}

fn assert_offset_down_matches_mlx(linear: &GroupedLinear, ids: &[u32]) {
    let rows = ids.len() as i32;
    let inputs = linear.weight.shape()[2] * 32 / i32::from(linear.bits);
    let values = (0..rows as usize * inputs as usize)
        .map(|index| ((index * 11 + index / inputs as usize * 23) % 29) as f32 * 0.0625 - 0.875)
        .collect::<Vec<_>>();
    let x = bf16_array(&values, &[rows, 1, inputs]);
    let ids = Array::from_slice(ids, &[rows]);
    let expected = linear.gather_mlx(&x, &ids, None, true).unwrap();
    let offsets = expert_offsets(&ids, linear.weight.shape()[0]).unwrap();
    for tile_rows in [8, 16, 24, 32] {
        // Exercise the internal offset derivation once per row layout; the shared-offset
        // path covers every tile-row variant without recompiling the offset kernel each time.
        if tile_rows == 8 {
            let actual = linear
                .gather_offset_down_with_tile_rows(&x, &ids, tile_rows, None)
                .unwrap();
            assert_same_bf16(&actual, &expected);
        }
        let shared = linear
            .gather_offset_down_with_tile_rows(&x, &ids, tile_rows, Some(&offsets))
            .unwrap();
        assert_same_bf16(&shared, &expected);
    }
}

fn assert_offset_pair_q6_matches_mlx(
    gate: &GroupedLinear,
    up: &GroupedLinear,
    ids: &[u32],
    tile_rows: i32,
) {
    let rows = ids.len() as i32;
    let inputs = gate.weight.shape()[2] * 32 / 6;
    let values = (0..rows as usize * inputs as usize)
        .map(|index| ((index * 11 + index / inputs as usize * 23) % 29) as f32 * 0.0625 - 0.875)
        .collect::<Vec<_>>();
    let x = bf16_array(&values, &[rows, 1, inputs]);
    let ids = Array::from_slice(ids, &[rows]);
    let expected_gate = gate.gather_mlx(&x, &ids, None, true).unwrap();
    let expected_up = up.gather_mlx(&x, &ids, None, true).unwrap();
    let (actual_gate, actual_up) = gate
        .gather_offset_pair_q6(up, &x, &ids, tile_rows, None)
        .unwrap();
    assert_same_bf16(&actual_gate, &expected_gate);
    assert_same_bf16(&actual_up, &expected_up);
    let offsets = expert_offsets(&ids, gate.weight.shape()[0]).unwrap();
    let (shared_gate, shared_up) = gate
        .gather_offset_pair_q6(up, &x, &ids, tile_rows, Some(&offsets))
        .unwrap();
    assert_same_bf16(&shared_gate, &expected_gate);
    assert_same_bf16(&shared_up, &expected_up);
}

fn assert_mpp_offset_matches_mlx(
    linear: &GroupedLinear,
    ids: &[u32],
    combos: &[(i32, i32, bool)],
    coalesced: bool,
) {
    let rows = ids.len() as i32;
    let inputs = linear.weight.shape()[2] * 32 / i32::from(linear.bits);
    let values = (0..rows as usize * inputs as usize)
        .map(|index| ((index * 11 + index / inputs as usize * 23) % 29) as f32 * 0.0625 - 0.875)
        .collect::<Vec<_>>();
    let x = bf16_array(&values, &[rows, 1, inputs]);
    let ids = Array::from_slice(ids, &[rows]);
    let expected = linear.gather_mlx(&x, &ids, None, true).unwrap();
    let offsets = expert_offsets(&ids, linear.weight.shape()[0]).unwrap();
    let mut checked_fallback = false;
    for &(tile_rows, sgs, shared) in combos {
        // Verify the internal offset-derivation fallback once per call, then reuse the same
        // offsets across every tile/SGS combination.
        let use_shared = shared || checked_fallback;
        checked_fallback = true;
        let shared_offsets = if use_shared { Some(&offsets) } else { None };
        let actual = linear
            .gather_mpp_offset(&x, &ids, tile_rows, sgs, shared_offsets, coalesced)
            .unwrap();
        assert_same_bf16(&actual, &expected);
    }
}

fn assert_mpp_offset_matrix(bits: u8) {
    let linear = grouped_affine_linear_with_seed(7, 64, 128, bits as usize, 0);
    let all_combos = [8, 16, 24, 32]
        .into_iter()
        .flat_map(|tile_rows| {
            [1, 2, 4]
                .into_iter()
                .map(move |sgs| (tile_rows, sgs, false))
        })
        .collect::<Vec<_>>();
    for rows in [32, 33, 47, 48, 63, 64, 65, 127, 128, 130] {
        let mut ids = (0..rows)
            .map(|row| ((row * 37 + row / 3) % 7) as u32)
            .collect::<Vec<_>>();
        ids.sort_unstable();
        assert_mpp_offset_matches_mlx(&linear, &ids, &all_combos, true);
    }
    let mut ids = (0..65)
        .map(|row| ((row * 37 + row / 3) % 7) as u32)
        .collect::<Vec<_>>();
    ids.sort_unstable();
    assert_mpp_offset_matches_mlx(&linear, &ids, &[(8, 1, true)], true);
    assert_mpp_offset_matches_mlx(
        &linear,
        &ids,
        &[(8, 1, true), (16, 2, true), (24, 4, true), (32, 4, true)],
        false,
    );
    let sparse = vec![3_u32; 33];
    assert_mpp_offset_matches_mlx(&linear, &sparse, &[(8, 4, false), (32, 4, true)], true);
    let mut tiny: Vec<u32> = (0..7_u32)
        .flat_map(|expert| std::iter::repeat_n(expert, expert as usize + 1))
        .collect();
    tiny.extend(std::iter::repeat_n(6_u32, 4));
    tiny.sort_unstable();
    assert_eq!(tiny.len(), 32);
    assert_mpp_offset_matches_mlx(&linear, &tiny, &all_combos, true);
}

#[test]
fn expert_mpp_offset_matches_stock_bitwise() {
    assert_mpp_offset_matrix(8);
    let mut ids = (0..1024)
        .map(|row| ((row * 37 + row / 5 + row / 97 * 13) % 65) as u32)
        .collect::<Vec<_>>();
    ids.sort_unstable();
    for (rows, inputs) in [(2560, 768), (768, 2560)] {
        let linear = grouped_affine_linear_with_seed(65, rows, inputs, 8, 0);
        assert_mpp_offset_matches_mlx(&linear, &ids, &[(32, 2, true), (32, 4, true)], true);
        assert_mpp_offset_matches_mlx(&linear, &ids, &[(32, 4, true)], false);
    }
}

#[test]
fn expert_mpp_q4_offset_matches_stock_bitwise() {
    assert_mpp_offset_matrix(4);
    let linear = grouped_affine_linear_with_seed(65, 96, 192, 4, 0);
    let mut ids = (0..130)
        .map(|row| ((row * 37 + row / 5) % 65) as u32)
        .collect::<Vec<_>>();
    ids.sort_unstable();
    assert_mpp_offset_matches_mlx(&linear, &ids, &[(32, 2, true), (32, 4, true)], true);
    assert_mpp_offset_matches_mlx(&linear, &ids, &[(32, 4, true)], false);
}
#[test]
fn expert_mpp_q6_offset_matches_stock_bitwise() {
    let linear = grouped_affine_linear_with_seed(7, 64, 128, 6, 0);
    let all_combos = [8, 16, 24, 32]
        .into_iter()
        .flat_map(|tile_rows| {
            [1, 2, 4]
                .into_iter()
                .map(move |sgs| (tile_rows, sgs, false))
        })
        .collect::<Vec<_>>();
    for rows in [32, 33, 47, 48, 63, 64, 65, 127, 128, 130] {
        let mut ids = (0..rows)
            .map(|row| ((row * 37 + row / 3) % 7) as u32)
            .collect::<Vec<_>>();
        ids.sort_unstable();
        assert_mpp_offset_matches_mlx(&linear, &ids, &all_combos, false);
    }
    let mut ids = (0..1024)
        .map(|row| ((row * 37 + row / 5 + row / 97 * 13) % 65) as u32)
        .collect::<Vec<_>>();
    ids.sort_unstable();
    for (rows, inputs) in [(2560, 768), (768, 2560)] {
        let linear = grouped_affine_linear_with_seed(65, rows, inputs, 6, 0);
        assert_mpp_offset_matches_mlx(&linear, &ids, &[(32, 2, true), (32, 4, true)], false);
    }
}

#[test]
fn expert_mpp_shared_offset_matches_mpp_bitwise() {
    for bits in [8u8, 6, 4] {
        for (experts, outputs, inputs) in [(7usize, 128usize, 192usize), (65, 96, 192)] {
            let linear =
                grouped_affine_linear_with_seed(experts, outputs, inputs, bits as usize, 0);
            let row_cases: &[usize] = if experts == 65 {
                &[257, 515]
            } else {
                &[63, 257, 515]
            };
            let configs: &[(i32, bool)] = if bits == 6 {
                &[(4, false), (2, false)]
            } else if experts == 65 {
                &[(4, true), (4, false), (2, true), (2, false)]
            } else {
                &[(4, true), (2, true), (4, false), (2, false)]
            };
            for &rows in row_cases {
                let values = (0..rows * inputs)
                    .map(|index| ((index * 11 + index / inputs * 23) % 29) as f32 * 0.0625 - 0.875)
                    .collect::<Vec<_>>();
                let x = bf16_array(&values, &[rows as i32, 1, inputs as i32]);
                let distributed = (0..rows)
                    .map(|row| ((row * 37 + row / 3 + row / 71 * 5) % experts) as u32)
                    .collect::<Vec<_>>();
                let mid = (experts / 2 + 1) as u32;
                let last = (experts - 1) as u32;
                let mut concentrated = vec![1u32; rows * 2 / 3];
                concentrated.extend(std::iter::repeat_n(mid, (rows / 4).max(1)));
                concentrated.resize(rows, last);
                for mut ids in [distributed, concentrated] {
                    ids.sort_unstable();
                    let ids_array = Array::from_slice(&ids, &[rows as i32]);
                    let offsets = expert_offsets(&ids_array, experts as i32).unwrap();
                    for &(sgs, coalesced) in configs {
                        if rows == 63 && !coalesced {
                            continue;
                        }
                        let expected = linear
                            .gather_mpp_offset(&x, &ids_array, 32, sgs, Some(&offsets), coalesced)
                            .unwrap();
                        let actual = linear
                            .gather_mpp_offset_shared(
                                &x,
                                &ids_array,
                                32,
                                sgs,
                                Some(&offsets),
                                coalesced,
                            )
                            .unwrap();
                        assert_same_bf16(&actual, &expected);
                    }
                }
            }
        }
    }
}

#[test]
fn expert_mpp_shared_swiglu_matches_separate_bitwise() {
    let experts = 7usize;
    for bits in [8u8, 6, 4] {
        let linear = grouped_affine_linear_with_seed(experts, 128, 192, bits as usize, 0);
        for &rows in &[63usize, 257] {
            let values = (0..rows * 192)
                .map(|index| ((index * 11 + index / 192 * 23) % 29) as f32 * 0.125 - 1.75)
                .collect::<Vec<_>>();
            let x = bf16_array(&values, &[rows as i32, 1, 192]);
            let mut ids = (0..rows)
                .map(|row| ((row * 37 + row / 3) % experts) as u32)
                .collect::<Vec<_>>();
            if rows == 257 {
                ids[..160].fill(3);
            }
            ids.sort_unstable();
            let ids_array = Array::from_slice(&ids, &[rows as i32]);
            let offsets = expert_offsets(&ids_array, experts as i32).unwrap();
            let special = [-6.84375_f32, 6.84375, -10.0, 10.0, -12.5, 12.5, 0.0];
            let gate_values = (0..rows * 128)
                .map(|index| {
                    if index % 5 == 0 {
                        special[(index / 5) % special.len()]
                    } else {
                        ((index * 13 + index / 128 * 7) % 41) as f32 * 0.5 - 10.0
                    }
                })
                .collect::<Vec<_>>();
            let gate = bf16_array(&gate_values, &[rows as i32, 1, 128]);
            let configs: &[(i32, bool)] = if bits == 6 {
                &[(2, false), (4, false)]
            } else {
                &[(2, true), (2, false), (4, true), (4, false)]
            };
            for &(sgs, coalesced) in configs {
                let up = linear
                    .gather_mpp_offset_shared(&x, &ids_array, 32, sgs, Some(&offsets), coalesced)
                    .unwrap();
                let expected = clipped_swiglu(&gate, &up).unwrap();
                let actual = linear
                    .gather_mpp_offset_shared_swiglu(
                        &x,
                        &ids_array,
                        &gate,
                        32,
                        sgs,
                        Some(&offsets),
                        coalesced,
                    )
                    .unwrap();
                assert_same_bf16(&actual, &expected);
            }
        }
    }
    let linear = grouped_affine_linear_with_seed(experts, 128, 192, 8, 0);
    let x = bf16_array(&vec![0.0_f32; 64 * 192], &[64, 1, 192]);
    let ids = Array::from_slice(&[0_u32; 64], &[64]);
    let offsets = expert_offsets(&ids, experts as i32).unwrap();
    let wrong_gate = bf16_array(&vec![0.0_f32; 64 * 128], &[64, 128]);
    assert!(
        linear
            .gather_mpp_offset_shared_swiglu(&x, &ids, &wrong_gate, 32, 2, Some(&offsets), true,)
            .is_err()
    );
}

#[test]
fn mpp_coalesced_loader_gating_matches_qualified_regimes() {
    for tokens in [128, 512] {
        assert!(mpp_coalesced_loader(8, tokens, false));
        assert!(mpp_coalesced_loader(8, tokens, true));
    }
    assert!(mpp_coalesced_loader(8, 1024, true));
    assert!(!mpp_coalesced_loader(8, 1024, false));
    assert!(!mpp_coalesced_loader(8, 2048, false));
    assert!(!mpp_coalesced_loader(8, 2048, true));
    assert!(mpp_coalesced_loader(4, 128, true));
    assert!(!mpp_coalesced_loader(4, 128, false));
    for tokens in [512, 1024, 2048] {
        assert!(!mpp_coalesced_loader(4, tokens, true));
        assert!(!mpp_coalesced_loader(4, tokens, false));
    }
    for tokens in [128, 512, 1024, 2048] {
        assert!(!mpp_coalesced_loader(6, tokens, false));
        assert!(!mpp_coalesced_loader(6, tokens, true));
    }
    assert!(!mpp_coalesced_loader(8, 64, false));
}

#[test]
fn mpp_shared_stage_policy_and_eligibility() {
    assert!(mpp_shared_stage_policy(None));
    for disabled in ["off", "0", "false", "none", "stock", "legacy", "mlx"] {
        assert!(!mpp_shared_stage_policy(Some(disabled)));
    }
    assert!(mpp_shared_stage_policy(Some("on")));
    assert!(mpp_swiglu_policy(None));
    for disabled in ["off", "0", "false", "none", "stock", "legacy", "mlx"] {
        assert!(!mpp_swiglu_policy(Some(disabled)));
    }
    assert!(mpp_swiglu_policy(Some("on")));
    for bits in [4, 6, 8] {
        for sgs in [2, 4] {
            assert!(mpp_shared_stage_eligible(bits, 512, 32, sgs));
            assert!(mpp_shared_stage_eligible(bits, 2048, 32, sgs));
        }
    }
    assert!(!mpp_shared_stage_eligible(8, 128, 32, 2));
    assert!(!mpp_shared_stage_eligible(6, 128, 32, 4));
    assert!(!mpp_shared_stage_eligible(8, 1024, 24, 4));
    assert!(!mpp_shared_stage_eligible(8, 1024, 32, 1));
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
        2_u32, 6, 6, 2, 5, 2, 2, 6, 7, 1, 5, 4, 9, 5, 2, 7, 2, 2, 2, 6, 16, 15, 10, 11, 7, 3, 1, 7,
        26, 4, 5, 7, 1, 3, 5, 4, 10, 6, 0, 13, 10, 1, 2, 3, 0, 4, 13, 4, 10, 1, 8, 0, 4, 7, 3, 2,
        2, 13, 7, 7, 6, 2, 5, 2, 22, 9, 8, 3, 10, 5, 0, 0, 5, 5, 4, 2, 3, 0, 16, 2, 9, 7, 3, 1, 14,
        7, 4, 12, 4, 8, 1, 3, 11, 3, 2, 5, 2, 7, 3, 10, 4, 7, 4, 3, 4, 10, 6, 5, 1, 4, 3, 0, 2, 8,
        22, 7, 1, 3, 5, 5, 0, 2, 2, 1, 0, 1, 3, 2, 2, 1, 3, 2, 2, 2, 4, 10, 11, 4, 4, 18, 5, 5, 3,
        4, 2, 41, 12, 6, 2, 3, 3, 9, 0, 2, 3, 0, 1, 9, 2, 4, 10, 2, 3, 2, 11, 1, 7, 3, 7, 3, 2, 4,
        6, 1, 5, 4, 4, 5, 7, 4, 1, 5, 7, 6, 5, 3, 4, 5, 7, 18, 8, 7,
    ];
    let ids = counts
        .iter()
        .enumerate()
        .flat_map(|(expert, &count)| std::iter::repeat_n(expert as u32, count as usize))
        .collect::<Vec<_>>();
    assert_eq!(ids.len(), 1024);
    for bits in [4, 6, 8] {
        let linear = grouped_affine_linear_with_seed(192, 2560, 768, bits, 0);
        assert_offset_down_matches_mlx(&linear, &ids);
        let gate_up = grouped_affine_linear_with_seed(192, 768, 2560, bits, 0);
        assert_offset_down_matches_mlx(&gate_up, &ids);
        if bits == 6 {
            let up = grouped_affine_linear_with_seed(192, 768, 2560, bits, 1);
            assert_offset_pair_q6_matches_mlx(&gate_up, &up, &ids, 16);
            let wide_ids = ids
                .iter()
                .flat_map(|&id| std::iter::repeat_n(id, 4))
                .collect::<Vec<_>>();
            assert_offset_pair_q6_matches_mlx(&gate_up, &up, &wide_ids, 24);
        }
    }
}

fn assert_q4_batch_gate_up_close(
    gate: &GroupedLinear,
    up: &GroupedLinear,
    ids: &[u32],
    max_abs: f32,
) {
    let rows = ids.len() as i32;
    let inputs = gate.weight.shape()[2] * 8;
    let values = (0..rows as usize * inputs as usize)
        .map(|index| ((index * 11 + index / inputs as usize * 23) % 29) as f32 * 0.0625 - 0.875)
        .collect::<Vec<_>>();
    let x = bf16_array(&values, &[rows, 1, inputs]);
    let ids = Array::from_slice(ids, &[rows]);
    let expected_gate = gate.gather_mlx(&x, &ids, None, true).unwrap();
    let expected_up = up.gather_mlx(&x, &ids, None, true).unwrap();
    let expected = clipped_swiglu(&expected_gate, &expected_up)
        .unwrap()
        .reshape(&[rows, 1, gate.weight.shape()[1]])
        .unwrap();
    let actual = q4_batch::gate_up(gate, up, &x, &ids).unwrap();
    assert_grouped_close(&actual, &expected, max_abs);
}

fn assert_q4_batch_down_close(linear: &GroupedLinear, ids: &[u32], max_abs: f32) {
    let rows = ids.len() as i32;
    let inputs = linear.weight.shape()[2] * 8;
    let values = (0..rows as usize * inputs as usize)
        .map(|index| ((index * 13 + index / inputs as usize * 17) % 31) as f32 * 0.0625 - 0.9375)
        .collect::<Vec<_>>();
    let hidden = bf16_array(&values, &[rows, 1, inputs]);
    let ids = Array::from_slice(ids, &[rows]);
    let expected = linear.gather_mlx(&hidden, &ids, None, true).unwrap();
    let actual = q4_batch::down(linear, &hidden, &ids).unwrap();
    assert_grouped_close(&actual, &expected, max_abs);
}

#[test]
fn q4_batch_gate_up_and_down_cover_small_and_mixed_expert_tiles() {
    let gate = grouped_affine_linear_with_seed(7, 64, 128, 4, 0);
    let up = grouped_affine_linear_with_seed(7, 64, 128, 4, 1);
    let down = grouped_affine_linear_with_seed(7, 64, 128, 4, 2);
    for rows in [1, 2, 3, 7, 8, 9, 15, 16, 17] {
        let ids = vec![3_u32; rows];
        assert_q4_batch_gate_up_close(&gate, &up, &ids, 0.125);
        assert_q4_batch_down_close(&down, &ids, 0.125);
    }
    let mut ids = (0..65)
        .map(|row| ((row * 37 + row / 3) % 7) as u32)
        .collect::<Vec<_>>();
    ids.sort_unstable();
    assert_q4_batch_gate_up_close(&gate, &up, &ids, 0.125);
    assert_q4_batch_down_close(&down, &ids, 0.125);
}

#[test]
fn q4_batch_gate_up_and_down_cover_gigachat_projection_shapes() {
    let gate = grouped_affine_linear_with_seed(192, 768, 2560, 4, 0);
    let up = grouped_affine_linear_with_seed(192, 768, 2560, 4, 1);
    let down = grouped_affine_linear_with_seed(192, 2560, 768, 4, 2);
    let ids = (0..192)
        .flat_map(|expert| std::iter::repeat_n(expert as u32, expert % 10))
        .collect::<Vec<_>>();
    assert_q4_batch_gate_up_close(&gate, &up, &ids, 0.25);
    assert_q4_batch_down_close(&down, &ids, 0.25);
}

#[test]
fn tiled_gather_q8_matches_mlx_for_exhaustive_small_rows_and_tile_boundaries() {
    let linear = grouped_q8_linear(7, 65, 128);
    let exhaustive_configs = [(32, 32, false), (64, 64, true)];
    let boundary_rows: [usize; 21] = [
        1, 16, 31, 32, 33, 47, 48, 49, 63, 64, 65, 79, 80, 81, 95, 96, 97, 127, 128, 129, 130,
    ];
    for rows in 1..=130_usize {
        let mut ids = (0..rows)
            .map(|row| ((row * 37 + row / 3) % 7) as u32)
            .collect::<Vec<_>>();
        ids.sort_unstable();
        for gather in [false, true] {
            assert_tiled_matches_mlx_configs(&linear, &ids, gather, 1.0, &exhaustive_configs);
        }
    }
    for &rows in &boundary_rows {
        let mut ids = (0..rows)
            .map(|row| ((row * 37 + row / 3) % 7) as u32)
            .collect::<Vec<_>>();
        ids.sort_unstable();
        for gather in [false, true] {
            assert_tiled_matches_mlx(&linear, &ids, gather, 1.0);
        }
        let ids = vec![0_u32; rows];
        for gather in [false, true] {
            assert_tiled_matches_mlx(&linear, &ids, gather, 1.0);
        }
    }
    let shape_configs = [(32, 32, false), (48, 32, true), (64, 64, true)];
    for outputs in [1, 7, 31, 32, 33, 63, 64, 65] {
        for inputs in [64, 128, 192] {
            let linear = grouped_q8_linear(3, outputs, inputs);
            let ids = [0, 0, 1, 1, 1, 2, 2, 2, 2];
            for gather in [false, true] {
                assert_tiled_matches_mlx_configs(&linear, &ids, gather, 1.0, &shape_configs);
            }
        }
    }
}

#[test]
fn paired_gate_up_matches_independent_custom_projections() {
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
        }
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
fn grouped_affine_q4_q6_and_q8_use_valid_stock_gather() {
    let x = bf16_array(
        &(0..3 * 64)
            .map(|index| (index % 17) as f32 * 0.03125 - 0.25)
            .collect::<Vec<_>>(),
        &[3, 1, 64],
    );
    let ids = Array::from_slice(&[1_u32, 0, 1], &[3]);
    for bits in [4, 6, 8] {
        let mut weights = Vec::new();
        let mut scales = Vec::new();
        let mut biases = Vec::new();
        for expert in 0..2 {
            let dense = bf16_array(
                &(0..64 * 64)
                    .map(|index| ((index + expert * 11) % 23) as f32 * 0.03125 - 0.375)
                    .collect::<Vec<_>>(),
                &[64, 64],
            );
            let (weight, scale, bias) = ops::quantize(
                &dense,
                ops::QuantizeOptions {
                    mode: ops::QuantizationMode::Affine,
                    group_size: Some(64),
                    bits: Some(bits),
                },
            )
            .unwrap();
            weights.push(weight);
            scales.push(scale);
            biases.push(bias.expect("affine quantization returns biases"));
        }
        let linear = GroupedLinear {
            weight: ops::stack(&weights, 0).unwrap(),
            scales: ops::stack(&scales, 0).unwrap(),
            biases: ops::stack(&biases, 0).unwrap(),
            bits: bits as u8,
        };
        let actual = linear.gather(&x, &ids, None, false).unwrap();
        let mut expected = Vec::new();
        for (row, expert) in [1, 0, 1].into_iter().enumerate() {
            let dense = ops::dequantize(
                &weights[expert],
                &scales[expert],
                Some(&biases[expert]),
                ops::DequantizeOptions {
                    mode: ops::QuantizationMode::Affine,
                    group_size: Some(64),
                    bits: Some(bits),
                },
            )
            .unwrap();
            expected.push(x.try_index(row as i32).unwrap().matmul(dense.t()).unwrap());
        }
        let expected = ops::stack(&expected, 0).unwrap();
        assert_grouped_close(&actual, &expected.reshape(&[3, 1, 64]).unwrap(), 0.0625);

        let experts = GroupedExperts {
            gate_proj: linear.clone(),
            up_proj: linear.clone(),
            down_proj: linear,
            zero_index: Array::from_slice(&[0_u32], &[1]),
        };
        let chunk_x = x.reshape(&[3, 64]).unwrap();
        let chunk_ids = Array::from_slice(
            &[
                1_u32, 0, 1, 0, 1, 0, 1, 0, 0, 1, 0, 1, 0, 1, 0, 1, 1, 0, 1, 0, 1, 0, 1, 0,
            ],
            &[3, 8],
        );
        let sorted = experts
            .forward_gather_chunk_impl(&chunk_x, &chunk_ids, true)
            .unwrap();
        let unsorted = experts
            .forward_gather_chunk_impl(&chunk_x, &chunk_ids, false)
            .unwrap();
        assert_grouped_close(&sorted, &unsorted, 0.0005);
    }
}

#[test]
fn m1_affine_gate_up_matches_stock_q4_q6_and_q8() {
    let ids = Array::from_slice(&[0_u32, 1, 17, 63, 64, 127, 128, 191], &[8]);
    let zero = Array::from_slice(&[0_u32], &[1]);
    let values = (0..2560)
        .map(|index| ((index * 11) % 37) as f32 * 0.0625 - 1.0)
        .collect::<Vec<_>>();
    let x = bf16_array(&values, &[2560]);
    let input = x.reshape(&[1, 1, 2560]).unwrap();
    for bits in [4, 6, 8] {
        let gate = grouped_affine_linear_with_seed(192, 768, 2560, bits, 0);
        let up = grouped_affine_linear_with_seed(192, 768, 2560, bits, 1);
        let expected_gate = gate
            .gather_mlx(&input, &ids, Some(&zero), false)
            .unwrap()
            .reshape(&[8, 768])
            .unwrap();
        let expected_up = up
            .gather_mlx(&input, &ids, Some(&zero), false)
            .unwrap()
            .reshape(&[8, 768])
            .unwrap();
        let expected = clipped_swiglu(&expected_gate, &expected_up).unwrap();
        let actual = GroupedLinear::m1_fused_gate_up(&gate, &up, &x, &ids).unwrap();
        assert_same_bf16(&actual, &expected);
    }
}

#[test]
fn m1_q4_fast_gate_up_matches_stock_bitwise() {
    let ids_values = [0_u32, 1, 17, 63, 64, 127, 128, 191];
    let ids = Array::from_slice(&ids_values, &[8]);
    let zero = Array::from_slice(&[0_u32], &[1]);
    let values = (0..2560)
        .map(|index| ((index * 11) % 37) as f32 * 0.0625 - 1.0)
        .collect::<Vec<_>>();
    let x = bf16_array(&values, &[2560]);
    let input = x.reshape(&[1, 1, 2560]).unwrap();
    let gate = grouped_affine_linear_with_seed(192, 768, 2560, 4, 0);
    let up = grouped_affine_linear_with_seed(192, 768, 2560, 4, 1);
    let expected_gate = gate
        .gather_mlx(&input, &ids, Some(&zero), false)
        .unwrap()
        .reshape(&[8, 768])
        .unwrap();
    let expected_up = up
        .gather_mlx(&input, &ids, Some(&zero), false)
        .unwrap()
        .reshape(&[8, 768])
        .unwrap();
    let expected = clipped_swiglu(&expected_gate, &expected_up).unwrap();
    let actual = GroupedLinear::m1_fused_gate_up_q4_fast(&gate, &up, &x, &ids).unwrap();
    assert_eq!(actual.shape(), &[8, 768]);
    assert_eq!(
        actual.to_vec_exact::<bf16>().unwrap(),
        expected.to_vec_exact::<bf16>().unwrap()
    );
}

#[test]
fn q4_gate_up_metal_policy_defaults_on_with_explicit_fallbacks() {
    assert_default_on_metal_policy(default_on_metal_policy);
    let gate = grouped_affine_linear_with_seed(1, 768, 2560, 4, 0);
    let up = grouped_affine_linear_with_seed(1, 768, 2560, 4, 1);
    let x = bf16_array(&[0.0_f32; 2560], &[2560]);
    let ids = Array::from_slice(&[0_u32; 8], &[8]);
    assert!(q4_gate_up_metal_eligible(&gate, &up, &x, &ids));
    let up_two_experts = grouped_affine_linear_with_seed(2, 768, 2560, 4, 1);
    assert!(!q4_gate_up_metal_eligible(&gate, &up_two_experts, &x, &ids));
    let x_float32 = Array::from_slice(&[0.0_f32; 2560], &[2560]);
    assert!(!q4_gate_up_metal_eligible(&gate, &up, &x_float32, &ids));
    let ids_int32 = Array::from_slice(&[0_i32; 8], &[8]);
    assert!(!q4_gate_up_metal_eligible(&gate, &up, &x, &ids_int32));
    let mut gate_q8 = gate.clone();
    gate_q8.bits = 8;
    assert!(!q4_gate_up_metal_eligible(&gate_q8, &up, &x, &ids));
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
        let (legacy, grouped, _) = q8_fixture(bf16_array(&[1000.0; 10 * 64], &[10, 64]), epsilon);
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
fn router_logits_metal_matches_stock_fp32_matmul_bitwise() {
    for (tokens, inputs, outputs) in [
        (64, 2560, 192),
        (65, 2560, 192),
        (128, 2560, 192),
        (512, 2560, 192),
        (2048, 2560, 192),
        (65, 64, 70),
    ] {
        let weight = bf16_array(
            &(0..outputs * inputs)
                .map(|index| ((index * 13 + index / inputs * 7) % 19) as f32 * 0.0625 - 0.5625)
                .collect::<Vec<_>>(),
            &[outputs, inputs],
        );
        let weight_f32 = weight.as_dtype(Dtype::Float32).unwrap().t();
        let input = bf16_array(
            &(0..tokens * inputs)
                .map(|index| (((index * 11 + index / inputs * 5) % 23) as f32 - 11.0) * 0.0625)
                .collect::<Vec<_>>(),
            &[tokens, inputs],
        );
        let expected = input
            .as_dtype(Dtype::Float32)
            .unwrap()
            .matmul(&weight_f32)
            .unwrap();
        let actual = super::router::router_logits(&input, &weight).unwrap();
        crate::test_support::assert_array_eq_bits(
            &format!("router logits tokens {tokens} inputs {inputs} outputs {outputs}"),
            &actual,
            &expected,
        );
    }
}

#[test]
fn router_logits_small_batch_policy_preserves_legacy_numerics() {
    let weight = bf16_array(&[0.0; 192 * 2560], &[192, 2560]);
    for tokens in [1, 7, 19, 63] {
        let input = bf16_array(&vec![0.0; tokens * 2560], &[tokens as i32, 2560]);
        assert!(!super::router::router_logits_eligible(&input, &weight));
    }
    for tokens in [64, 65, 128] {
        let input = bf16_array(&vec![0.0; tokens * 2560], &[tokens as i32, 2560]);
        assert!(super::router::router_logits_eligible(&input, &weight));
    }
}

#[test]
fn router_logits_policy_defaults_on_with_explicit_fallbacks() {
    assert!(super::router::router_logits_policy(None));
    for value in ["off", "0", "false", "none", "stock", "legacy", "mlx"] {
        assert!(
            !super::router::router_logits_policy(Some(value)),
            "value={value}"
        );
    }
    for value in ["", "on", "1", "true", "metal", "kernel", "force"] {
        assert!(
            super::router::router_logits_policy(Some(value)),
            "value={value}"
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
    let mut sparse_nan_bias = vec![0.0_f32; 192];
    for index in [0, 3, 7, 50, 191] {
        sparse_nan_bias[index] = f32::NAN;
    }
    let sparse_nan_bias = Array::from_slice(&sparse_nan_bias, &[192]);
    let all_nan_bias = Array::from_slice(&[f32::NAN; 192], &[192]);
    for epsilon in [RouterEpsilon::Legacy, RouterEpsilon::Official] {
        for (name, weight, bias) in [
            ("exact ties", zero_weight.clone(), zero_bias.clone()),
            ("near ties", zero_weight.clone(), near_tie_bias.clone()),
            ("saturated", saturated_weight.clone(), zero_bias.clone()),
            ("diverse", diverse_weight.clone(), diverse_bias.clone()),
            (
                "sparse NaN bias",
                diverse_weight.clone(),
                sparse_nan_bias.clone(),
            ),
            ("all NaN bias", diverse_weight.clone(), all_nan_bias.clone()),
        ] {
            let fp32_bias = bias.as_dtype(Dtype::Float32).unwrap();
            let fp32_weight = weight.as_dtype(Dtype::Float32).unwrap();
            let router = Router::new(weight, bias).with_epsilon(epsilon);
            for input in [
                input.clone(),
                bf16_array(&[-1000.0; 64], &[64]),
                bf16_array(&[1000.0; 64], &[64]),
            ] {
                let expected = router.route_eager(&input).unwrap();
                let actual = router.route_fused(&input).unwrap();
                let logits = input
                    .as_dtype(Dtype::Float32)
                    .unwrap()
                    .matmul(fp32_weight.t())
                    .unwrap();
                let selected =
                    super::router::fused_route_select(&logits, &fp32_bias, epsilon).unwrap();
                assert_eq!(
                    actual.ids.to_vec_cast::<u32>().unwrap(),
                    expected.ids.to_vec_cast::<u32>().unwrap(),
                    "{name}, {epsilon:?}"
                );
                assert_same_f32_bits(&actual.scores, &expected.scores);
                assert_same_f32_bits(&actual.weights, &expected.weights);
                assert_eq!(
                    selected.ids.to_vec_cast::<u32>().unwrap(),
                    expected.ids.to_vec_cast::<u32>().unwrap(),
                    "fused select ids {name}, {epsilon:?}"
                );
                assert_same_f32_bits(&selected.scores, &expected.scores);
                assert_same_f32_bits(&selected.weights, &expected.weights);
            }
        }
    }
}

#[test]
fn fused_router_gemv_matches_reference_bits_for_192_experts_and_2560_hidden() {
    let mut state = 0x1234_5678_9abc_def0_u64;
    let mut next = || {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((state >> 33) as f32 / (u32::MAX as f32)) * 2.0 - 1.0
    };
    let weight = bf16_array(
        &(0..192 * 2560).map(|_| next()).collect::<Vec<_>>(),
        &[192, 2560],
    );
    let bias = Array::from_slice(
        &(0..192)
            .map(|index| (index % 13) as f32 * 0.0625 - 0.375)
            .collect::<Vec<_>>(),
        &[192],
    );
    let fp32_weight = weight.as_dtype(Dtype::Float32).unwrap();
    let inputs = vec![
        (0..2560).map(|_| next()).collect::<Vec<_>>(),
        vec![0.0; 2560],
        vec![1000.0; 2560],
        vec![-1000.0; 2560],
        (0..2560)
            .map(|index| if index % 2 == 0 { 1.0 } else { -1.0 })
            .collect::<Vec<_>>(),
    ];
    for values in inputs {
        let input = bf16_array(&values, &[2560]);
        let actual = super::router::router_gemv(&input, &weight).unwrap();
        transforms::eval([&actual]).unwrap();
        let expected = input
            .as_dtype(Dtype::Float32)
            .unwrap()
            .matmul(fp32_weight.t())
            .unwrap();
        assert_same_f32_bits(&actual, &expected);
        for epsilon in [RouterEpsilon::Legacy, RouterEpsilon::Official] {
            let mut router = Router::new(weight.clone(), bias.clone()).with_epsilon(epsilon);
            router.set_fused_select(true);
            router.set_fused_gemv(true);
            let eager = router.route_eager(&input).unwrap();
            let fused = router.route_fused(&input).unwrap();
            assert_same_f32_bits(&fused.scores, &eager.scores);
            assert_eq!(
                fused.ids.to_vec_cast::<u32>().unwrap(),
                eager.ids.to_vec_cast::<u32>().unwrap()
            );
            assert_same_f32_bits(&fused.weights, &eager.weights);
        }
    }
}

#[test]
fn fused_select_matches_eager_bits_for_ten_experts() {
    let weight = bf16_array(
        &(0..10 * 4)
            .map(|index| ((index * 7 + 3) % 19) as f32 * 0.0625 - 0.5625)
            .collect::<Vec<_>>(),
        &[10, 4],
    );
    let bias = Array::from_slice(
        &(0..10)
            .map(|index| (index % 5) as f32 * 0.125 - 0.25)
            .collect::<Vec<_>>(),
        &[10],
    );
    let input = bf16_array(&[1.0, -0.5, 0.25, 0.75], &[4]);
    let logits = input
        .as_dtype(Dtype::Float32)
        .unwrap()
        .matmul(weight.as_dtype(Dtype::Float32).unwrap().t())
        .unwrap();
    let bias_f32 = bias.as_dtype(Dtype::Float32).unwrap();
    for epsilon in [RouterEpsilon::Legacy, RouterEpsilon::Official] {
        let router = Router::new(weight.clone(), bias.clone()).with_epsilon(epsilon);
        let expected = router.route_eager(&input).unwrap();
        let actual = super::router::fused_route_select(&logits, &bias_f32, epsilon).unwrap();
        assert_eq!(
            actual.ids.to_vec_cast::<u32>().unwrap(),
            expected.ids.to_vec_cast::<u32>().unwrap()
        );
        assert_same_f32_bits(&actual.scores, &expected.scores);
        assert_same_f32_bits(&actual.weights, &expected.weights);
    }
}

fn route_select_reference(
    logits: &Array,
    bias: &Array,
    epsilon: RouterEpsilon,
) -> (Array, Array, Array) {
    let scores = mlx_rs::nn::sigmoid(logits).unwrap();
    let choice = scores.add(bias).unwrap();
    let negated = ops::negative(&choice).unwrap();
    let partitioned = ops::argpartition(&negated, (EXPERTS_PER_TOKEN - 1) as i32).unwrap();
    let ids = partitioned.try_index(..EXPERTS_PER_TOKEN as i32).unwrap();
    let selected = ops::indexing::take_along_axis(&scores, &ids, 0).unwrap();
    let denominator = selected.sum_axis(-1, true).unwrap();
    let weights = match epsilon {
        RouterEpsilon::Legacy => (selected * ROUTED_SCALING_FACTOR) / denominator,
        RouterEpsilon::Official => {
            let guarded = denominator + OFFICIAL_ROUTER_EPSILON;
            (selected / guarded) * ROUTED_SCALING_FACTOR
        }
    };
    (scores, ids, weights)
}

#[test]
fn fused_route_select_matches_reference_for_edge_logits_biases_and_counts() {
    for experts in [8_usize, 33, 192] {
        let logits = Array::from_slice(
            &(0..experts)
                .map(|index| match index % 11 {
                    0 => 0.0_f32,
                    1 => -0.0_f32,
                    2 => 1000.0_f32,
                    3 => -1000.0_f32,
                    4 => f32::INFINITY,
                    5 => f32::NEG_INFINITY,
                    _ => (((index * 37) % 23) as f32 - 11.0) * 0.25,
                })
                .collect::<Vec<_>>(),
            &[experts as i32],
        );
        let bias = Array::from_slice(
            &(0..experts)
                .map(|index| match index % 13 {
                    0 => f32::INFINITY,
                    1 => f32::NEG_INFINITY,
                    2 => f32::NAN,
                    3 => -f32::NAN,
                    4 => -0.0_f32,
                    5 => 0.0_f32,
                    6 => -1.0_f32,
                    7 => 1.0_f32,
                    _ => ((index % 7) as f32 - 3.0) * 0.125,
                })
                .collect::<Vec<_>>(),
            &[experts as i32],
        );
        for epsilon in [RouterEpsilon::Legacy, RouterEpsilon::Official] {
            let actual = super::router::fused_route_select(&logits, &bias, epsilon).unwrap();
            let (scores, ids, weights) = route_select_reference(&logits, &bias, epsilon);
            assert_eq!(
                actual.ids.to_vec_cast::<u32>().unwrap(),
                ids.to_vec_cast::<u32>().unwrap(),
                "experts {experts}, {epsilon:?}"
            );
            assert_same_f32_bits(&actual.scores, &scores);
            assert_same_f32_bits(&actual.weights, &weights);
        }
    }
}

fn batch_route_select_reference(
    logits: &Array,
    bias: &Array,
    epsilon: RouterEpsilon,
) -> (Array, Array, Array) {
    let scores = mlx_rs::nn::sigmoid(logits).unwrap();
    let choice = scores.add(bias).unwrap();
    let negated = ops::negative(&choice).unwrap();
    let partitioned = ops::argpartition_axis(&negated, (EXPERTS_PER_TOKEN - 1) as i32, -1).unwrap();
    let ids = partitioned
        .try_index((.., ..EXPERTS_PER_TOKEN as i32))
        .unwrap();
    let selected = ops::indexing::take_along_axis(&scores, &ids, 1).unwrap();
    let denominator = selected.sum_axis(-1, true).unwrap();
    let weights = match epsilon {
        RouterEpsilon::Legacy => (selected * ROUTED_SCALING_FACTOR) / denominator,
        RouterEpsilon::Official => {
            (selected / (denominator + OFFICIAL_ROUTER_EPSILON)) * ROUTED_SCALING_FACTOR
        }
    };
    (scores, ids, weights)
}

#[test]
fn fused_route_select_batch_matches_reference_for_edge_logits_biases_counts_and_rows() {
    let rows = 7_i32;
    for experts in [8_usize, 33, 192] {
        let mut logits_values = Vec::with_capacity(rows as usize * experts);
        for row in 0..rows {
            for expert in 0..experts as i32 {
                let value = match ((expert + row * 3) % 17) as usize {
                    0 => 0.0_f32,
                    1 => -0.0_f32,
                    2 => 1000.0_f32,
                    3 => -1000.0_f32,
                    4 => f32::INFINITY,
                    5 => f32::NEG_INFINITY,
                    6 => f32::NAN,
                    _ => (((expert * 37 + row * 11) % 23) as f32 - 11.0) * 0.25,
                };
                logits_values.push(value);
            }
        }
        let logits = Array::from_slice(&logits_values, &[rows, experts as i32]);
        let bias_values = (0..experts)
            .map(|index| match index % 13 {
                0 => f32::INFINITY,
                1 => f32::NEG_INFINITY,
                2 => f32::NAN,
                3 => -f32::NAN,
                4 => -0.0_f32,
                5 => 0.0_f32,
                6 => -1.0_f32,
                7 => 1.0_f32,
                _ => ((index % 7) as f32 - 3.0) * 0.125,
            })
            .collect::<Vec<_>>();
        let bias = Array::from_slice(&bias_values, &[experts as i32]);
        for epsilon in [RouterEpsilon::Legacy, RouterEpsilon::Official] {
            let actual = super::router::fused_route_select_batch(&logits, &bias, epsilon).unwrap();
            let (scores, ids, weights) = batch_route_select_reference(&logits, &bias, epsilon);
            assert_eq!(actual.scores.shape(), [rows, experts as i32]);
            assert_eq!(actual.ids.shape(), [rows, EXPERTS_PER_TOKEN as i32]);
            assert_eq!(actual.weights.shape(), [rows, EXPERTS_PER_TOKEN as i32]);
            assert_eq!(
                actual.ids.to_vec_cast::<u32>().unwrap(),
                ids.contiguous().unwrap().to_vec_cast::<u32>().unwrap(),
                "experts {experts}, {epsilon:?}"
            );
            assert_same_f32_bits(&actual.scores, &scores);
            assert_same_f32_bits(&actual.weights, &weights);
            let first_logits = logits.try_index(0).unwrap();
            let single = super::router::fused_route_select(&first_logits, &bias, epsilon).unwrap();
            assert_eq!(
                single.ids.to_vec_cast::<u32>().unwrap(),
                actual
                    .ids
                    .try_index(0)
                    .unwrap()
                    .to_vec_cast::<u32>()
                    .unwrap()
            );
            assert_same_f32_bits(&single.scores, &actual.scores.try_index(0).unwrap());
            assert_same_f32(&single.weights, &actual.weights.try_index(0).unwrap());
        }
    }
}

#[test]
fn fused_route_chunk_matches_eager_route_chunk_bits_for_both_epsilon_policies() {
    let weight = bf16_array(
        &(0..192 * 64)
            .map(|index| ((index * 13 + index / 64 * 7) % 19) as f32 * 0.0625 - 0.5625)
            .collect::<Vec<_>>(),
        &[192, 64],
    );
    let bias = Array::from_slice(
        &(0..192)
            .map(|index| match index % 17 {
                0 => f32::NAN,
                1 => f32::INFINITY,
                2 => f32::NEG_INFINITY,
                _ => (index % 11) as f32 * 0.03125 - 0.15625,
            })
            .collect::<Vec<_>>(),
        &[192],
    );
    let mut input_values = Vec::new();
    for row in 0..11_i32 {
        for column in 0..64_i32 {
            let value = match row {
                1 => 0.0_f32,
                2 => 1000.0_f32,
                3 => -1000.0_f32,
                4 => {
                    if column % 2 == 0 {
                        1.0
                    } else {
                        -1.0
                    }
                }
                _ => (((row * 23 + column * 11) % 29) as f32 - 14.0) * 0.125,
            };
            input_values.push(value);
        }
    }
    let input = bf16_array(&input_values, &[11, 64]);
    for epsilon in [RouterEpsilon::Legacy, RouterEpsilon::Official] {
        let eager = Router::new(weight.clone(), bias.clone()).with_epsilon(epsilon);
        let mut fused = Router::new(weight.clone(), bias.clone()).with_epsilon(epsilon);
        fused.set_fused_select(true);
        fused.set_fused_batch_mode(super::router::FusedBatchMode::All);
        let expected = eager.route_chunk(&input).unwrap();
        let actual = fused.route_chunk(&input).unwrap();
        assert_eq!(
            actual.ids.to_vec_cast::<u32>().unwrap(),
            expected
                .ids
                .contiguous()
                .unwrap()
                .to_vec_cast::<u32>()
                .unwrap(),
            "{epsilon:?}"
        );
        assert_same_f32_bits(&actual.scores, &expected.scores);
        assert_same_f32_bits(&actual.weights, &expected.weights);
    }
    let tied_weight = bf16_array(&[0.0_f32; 10 * 4], &[10, 4]);
    let tied_bias = Array::from_slice(&[0.0_f32; 10], &[10]);
    let tied_input = bf16_array(
        &(0..5 * 4)
            .map(|index| ((index * 7) % 13) as f32 * 0.25 - 1.5)
            .collect::<Vec<_>>(),
        &[5, 4],
    );
    for epsilon in [RouterEpsilon::Legacy, RouterEpsilon::Official] {
        let eager = Router::new(tied_weight.clone(), tied_bias.clone()).with_epsilon(epsilon);
        let mut fused = Router::new(tied_weight.clone(), tied_bias.clone()).with_epsilon(epsilon);
        fused.set_fused_select(true);
        fused.set_fused_batch_mode(super::router::FusedBatchMode::All);
        let expected = eager.route_chunk(&tied_input).unwrap();
        let actual = fused.route_chunk(&tied_input).unwrap();
        assert_eq!(
            actual.ids.to_vec_cast::<u32>().unwrap(),
            expected
                .ids
                .contiguous()
                .unwrap()
                .to_vec_cast::<u32>()
                .unwrap(),
            "ties {epsilon:?}"
        );
        assert_same_f32_bits(&actual.scores, &expected.scores);
        assert_same_f32_bits(&actual.weights, &expected.weights);
    }
}

#[test]
fn router_fused_batch_policy_defaults_to_qualified_q4_q6_q8_and_honors_override() {
    use super::router::FusedBatchMode;

    assert_eq!(
        router_fused_batch_policy(8, None),
        FusedBatchMode::Qualified(8)
    );
    assert_eq!(
        router_fused_batch_policy(4, None),
        FusedBatchMode::Qualified(4)
    );
    assert_eq!(
        router_fused_batch_policy(6, None),
        FusedBatchMode::Qualified(6)
    );
    assert_eq!(
        router_fused_batch_policy(6, Some("on")),
        FusedBatchMode::All
    );
    assert_eq!(
        router_fused_batch_policy(8, Some("force")),
        FusedBatchMode::All
    );
    assert_eq!(
        router_fused_batch_policy(8, Some("off")),
        FusedBatchMode::Off
    );
    assert_eq!(
        router_fused_batch_policy(4, Some("repeat")),
        FusedBatchMode::Off
    );
    assert_eq!(
        router_fused_batch_policy(4, Some("unknown")),
        FusedBatchMode::Qualified(4)
    );
    for tokens in [1, 19, 128, 512, 1024] {
        assert!(super::router::fused_batch_default(4, tokens, true));
        assert!(!super::router::fused_batch_default(4, tokens, false));
    }
    for tokens in [1, 19, 128] {
        assert!(super::router::fused_batch_default(8, tokens, true));
        assert!(!super::router::fused_batch_default(8, tokens, false));
    }
    for tokens in [129, 512, 1024, 1025, 2048] {
        assert!(!super::router::fused_batch_default(8, tokens, true));
    }
    for tokens in [1025, 2048] {
        assert!(!super::router::fused_batch_default(4, tokens, true));
    }
    assert!(!super::router::fused_batch_default(4, 0, true));
    for tokens in [1, 19, 128, 512, 1024] {
        assert!(super::router::fused_batch_default(6, tokens, true));
        assert!(!super::router::fused_batch_default(6, tokens, false));
    }
    for tokens in [1025, 2048] {
        assert!(!super::router::fused_batch_default(6, tokens, true));
    }
    assert!(!super::router::fused_batch_default(6, 0, true));
}

#[test]
fn router_cast_cache_policy_scopes_default_decode_cache_to_q4_q6_q8() {
    assert_eq!(router_cast_cache_policy(6, None), (false, true));
    assert_eq!(router_cast_cache_policy(8, None), (false, true));
    assert_eq!(router_cast_cache_policy(4, None), (false, true));
    assert_eq!(router_cast_cache_policy(8, Some("repeat")), (false, false));
    assert_eq!(router_cast_cache_policy(4, Some("cache")), (true, true));
    assert_eq!(router_cast_cache_policy(6, Some("on")), (true, true));
}

#[test]
fn router_gemv_policy_defaults_to_q4_q6_q8_and_honors_override() {
    assert!(router_gemv_policy(8, None));
    assert!(router_gemv_policy(4, None));
    assert!(router_gemv_policy(6, None));
    assert!(router_gemv_policy(6, Some("on")));
    assert!(!router_gemv_policy(8, Some("off")));
    assert!(!router_gemv_policy(4, Some("repeat")));
    assert!(router_gemv_policy(4, Some("force")));
}

#[test]
fn router_fused_select_policy_defaults_to_q4_q6_q8_and_honors_override() {
    assert!(router_fused_select_policy(8, None));
    assert!(router_fused_select_policy(4, None));
    assert!(router_fused_select_policy(6, None));
    assert!(router_fused_select_policy(6, Some("on")));
    assert!(!router_fused_select_policy(8, Some("off")));
    assert!(!router_fused_select_policy(4, Some("repeat")));
    assert!(router_fused_select_policy(4, Some("unknown")));
}

#[test]
fn m1_rps_defaults_to_one_only_for_q6() {
    assert_eq!(default_m1_gate_up_rps(4), 2);
    assert_eq!(default_m1_gate_up_rps(6), 1);
    assert_eq!(default_m1_gate_up_rps(8), 2);
}

#[test]
fn q4_down_k768_static_matches_stock_bitwise() {
    let down = grouped_affine_linear_with_seed(192, 2560, 768, 4, 2);
    let values = (0..8 * 768)
        .map(|index| ((index * 11 + index / 768 * 23) % 29) as f32 * 0.0625 - 0.875)
        .collect::<Vec<_>>();
    let hidden = bf16_array(&values, &[8, 1, 768]);
    for ids_values in [
        [0_u32, 1, 17, 63, 64, 127, 128, 191],
        [7, 7, 191, 0, 191, 5, 5, 2],
    ] {
        let ids = Array::from_slice(&ids_values, &[8]);
        let expected = down.gather_mlx(&hidden, &ids, None, false).unwrap();
        let actual = down.gather_q4_down_k768(&hidden, &ids).unwrap();
        assert_eq!(actual.shape(), &[8, 1, 2560]);
        assert_eq!(
            actual.to_vec_exact::<bf16>().unwrap(),
            expected.to_vec_exact::<bf16>().unwrap(),
            "ids={ids_values:?}"
        );
    }
}

#[test]
fn q4_down_metal_policy_defaults_on_with_explicit_fallbacks() {
    assert_default_on_metal_policy(default_on_metal_policy);
    assert_grouped_down_eligibility(q4_down_metal_eligible, 4, 8);
}

#[test]
fn q8_down_k768_static_matches_stock_bitwise() {
    let down = grouped_affine_linear_with_seed(192, 2560, 768, 8, 2);
    let values = (0..8 * 768)
        .map(|index| ((index * 11 + index / 768 * 23) % 29) as f32 * 0.0625 - 0.875)
        .collect::<Vec<_>>();
    let hidden = bf16_array(&values, &[8, 1, 768]);
    for ids_values in [
        [0_u32, 1, 17, 63, 64, 127, 128, 191],
        [7, 7, 191, 0, 191, 5, 5, 2],
    ] {
        let ids = Array::from_slice(&ids_values, &[8]);
        let expected = down.gather_mlx(&hidden, &ids, None, false).unwrap();
        let actual = down.gather_q8_down_k768(&hidden, &ids).unwrap();
        assert_eq!(actual.shape(), &[8, 1, 2560]);
        assert_eq!(
            actual.to_vec_exact::<bf16>().unwrap(),
            expected.to_vec_exact::<bf16>().unwrap(),
            "ids={ids_values:?}"
        );
    }
}

#[test]
fn q6_down_k768_static_matches_stock_bitwise() {
    let down = grouped_affine_linear_with_seed(192, 2560, 768, 6, 2);
    let values = (0..8 * 768)
        .map(|index| ((index * 11 + index / 768 * 23) % 29) as f32 * 0.0625 - 0.875)
        .collect::<Vec<_>>();
    let hidden = bf16_array(&values, &[8, 1, 768]);
    for ids_values in [
        [0_u32, 1, 17, 63, 64, 127, 128, 191],
        [7, 7, 191, 0, 191, 5, 5, 2],
    ] {
        let ids = Array::from_slice(&ids_values, &[8]);
        let expected = down.gather_mlx(&hidden, &ids, None, false).unwrap();
        let actual = down.gather_q6_down_k768(&hidden, &ids).unwrap();
        assert_same_bf16(&actual, &expected);
    }
}

#[test]
fn q6_down_metal_policy_defaults_on_with_explicit_fallbacks() {
    assert_default_on_metal_policy(default_on_metal_policy);
    assert_grouped_down_eligibility(q6_down_metal_eligible, 6, 4);
}

#[test]
fn q8_down_metal_policy_defaults_on_with_explicit_fallbacks() {
    assert_default_on_metal_policy(default_on_metal_policy);
    assert_grouped_down_eligibility(q8_down_metal_eligible, 8, 4);
}

#[test]
fn shared_q8_gate_up_matches_stock_bitwise() {
    let values = (0..2560)
        .map(|index| ((index * 11) % 37) as f32 * 0.0625 - 1.0)
        .collect::<Vec<_>>();
    let x = bf16_array(&values, &[2560]);
    for (scale, bias) in [(0.00003_f32, 0.0005_f32), (0.0001, 0.001)] {
        let gate = q8_linear_with_scale(3, 768, 2560, scale, bias);
        let up = q8_linear_with_scale(4, 768, 2560, scale, bias);
        let expected =
            clipped_swiglu(&gate.forward(&x).unwrap(), &up.forward(&x).unwrap()).unwrap();
        assert_eq!(expected.shape(), &[768]);
        let expected = expected.to_vec_exact::<bf16>().unwrap();
        for rps in [1, 2, 4] {
            let actual = shared_q8_gate_up_with_rps(&gate, &up, &x, rps).unwrap();
            assert_eq!(actual.shape(), &[768]);
            assert_eq!(
                actual.to_vec_exact::<bf16>().unwrap(),
                expected,
                "scale={scale} rps={rps}"
            );
        }
    }
}

#[test]
fn shared_q8_down_combine_matches_stock_bitwise() {
    let down = q8_linear_with_scale(5, 2560, 768, 0.0001, 0.001);
    let hidden_values = (0..768)
        .map(|index| ((index * 13 + 5) % 23) as f32 * 0.125 - 1.375)
        .collect::<Vec<_>>();
    let hidden = bf16_array(&hidden_values, &[768]);
    let shared = down.forward(&hidden).unwrap();
    assert_eq!(shared.shape(), &[2560]);
    let expert_values = (0..8 * 2560)
        .map(|index| ((index * 17 + index / 2560 * 31) % 41) as f32 * 0.0625 - 1.25)
        .collect::<Vec<_>>();
    let experts = bf16_array(&expert_values, &[8, 2560]);
    for route_weights in [
        [0.125_f32, 0.25, 0.5, 0.375, 0.75, 0.125, 0.25, 0.125],
        [0.0, 1.5, -0.25, 0.375, 0.625, 0.0, 0.5, 0.25],
    ] {
        let weights = Array::from_slice(&route_weights, &[8]);
        let expected = combine_routed_shared_metal(&experts, &weights, &shared).unwrap();
        let actual = shared_q8_down_combine(&down, &hidden, &experts, &weights).unwrap();
        assert_same_bf16(&actual, &expected);
    }
}

#[test]
fn shared_q8_metal_policy_defaults_on_with_explicit_fallbacks() {
    assert_default_on_metal_policy(default_on_metal_policy);
    let gate = q8_linear(3, 768, 2560);
    let up = q8_linear(4, 768, 2560);
    let down = q8_linear(5, 2560, 768);
    let x = bf16_array(&[0.0_f32; 2560], &[2560]);
    assert!(q8_shared_gate_up_eligible(&gate, &up, &x));
    let x_wrong_rank = bf16_array(&[0.0_f32; 2560], &[1, 2560]);
    assert!(!q8_shared_gate_up_eligible(&gate, &up, &x_wrong_rank));
    let mut gate_q4 = gate.clone();
    if let Linear::Affine { bits, .. } = &mut gate_q4 {
        *bits = 4;
    }
    assert!(!q8_shared_gate_up_eligible(&gate_q4, &up, &x));
    let hidden = bf16_array(&[0.0_f32; 768], &[768]);
    let experts = bf16_array(&[0.0_f32; 8 * 2560], &[8, 2560]);
    let weights = Array::from_slice(&[0.0_f32; 8], &[8]);
    assert!(q8_shared_down_combine_eligible(
        &down, &hidden, &experts, &weights
    ));
    let hidden_float32 = Array::from_slice(&[0.0_f32; 768], &[768]);
    assert!(!q8_shared_down_combine_eligible(
        &down,
        &hidden_float32,
        &experts,
        &weights
    ));
    let short_weights = Array::from_slice(&[0.0_f32; 7], &[7]);
    assert!(!q8_shared_down_combine_eligible(
        &down,
        &hidden,
        &experts,
        &short_weights
    ));
    let experts_wrong_rows = bf16_array(&[0.0_f32; 7 * 2560], &[7, 2560]);
    assert!(!q8_shared_down_combine_eligible(
        &down,
        &hidden,
        &experts_wrong_rows,
        &weights
    ));
}

#[test]
fn shared_q4_gate_up_matches_stock_bitwise() {
    let values = (0..2560)
        .map(|index| ((index * 11) % 37) as f32 * 0.0625 - 1.0)
        .collect::<Vec<_>>();
    let x = bf16_array(&values, &[2560]);
    for (scale, bias) in [(0.00015_f32, 0.004_f32), (0.0005, 0.01)] {
        let gate = q4_linear_with_scale(3, 768, 2560, scale, bias);
        let up = q4_linear_with_scale(4, 768, 2560, scale, bias);
        let expected =
            clipped_swiglu(&gate.forward(&x).unwrap(), &up.forward(&x).unwrap()).unwrap();
        assert_eq!(expected.shape(), &[768]);
        let expected = expected.to_vec_exact::<bf16>().unwrap();
        for rps in [1, 2, 4] {
            let actual = shared_q4_gate_up_with_rps(&gate, &up, &x, rps).unwrap();
            assert_eq!(actual.shape(), &[768]);
            assert_eq!(
                actual.to_vec_exact::<bf16>().unwrap(),
                expected,
                "scale={scale} rps={rps}"
            );
        }
    }
}

#[test]
fn shared_q4_down_combine_matches_stock_bitwise() {
    let down = q4_linear_with_scale(5, 2560, 768, 0.0005, 0.01);
    let hidden_values = (0..768)
        .map(|index| ((index * 13 + 5) % 23) as f32 * 0.125 - 1.375)
        .collect::<Vec<_>>();
    let hidden = bf16_array(&hidden_values, &[768]);
    let shared = down.forward(&hidden).unwrap();
    assert_eq!(shared.shape(), &[2560]);
    let expert_values = (0..8 * 2560)
        .map(|index| ((index * 17 + index / 2560 * 31) % 41) as f32 * 0.0625 - 1.25)
        .collect::<Vec<_>>();
    let experts = bf16_array(&expert_values, &[8, 2560]);
    for route_weights in [
        [0.125_f32, 0.25, 0.5, 0.375, 0.75, 0.125, 0.25, 0.125],
        [0.0, 1.5, -0.25, 0.375, 0.625, 0.0, 0.5, 0.25],
    ] {
        let weights = Array::from_slice(&route_weights, &[8]);
        let expected = combine_routed_shared_metal(&experts, &weights, &shared).unwrap();
        let actual = shared_q4_down_combine(&down, &hidden, &experts, &weights).unwrap();
        assert_same_bf16(&actual, &expected);
    }
}

#[test]
fn shared_q4_metal_policy_defaults_on_with_explicit_fallbacks() {
    assert_default_on_metal_policy(default_on_metal_policy);
    let gate = q4_linear(3, 768, 2560);
    let up = q4_linear(4, 768, 2560);
    let down = q4_linear(5, 2560, 768);
    let x = bf16_array(&[0.0_f32; 2560], &[2560]);
    assert!(q4_shared_gate_up_eligible(&gate, &up, &x));
    let x_wrong_rank = bf16_array(&[0.0_f32; 2560], &[1, 2560]);
    assert!(!q4_shared_gate_up_eligible(&gate, &up, &x_wrong_rank));
    let x_float32 = Array::from_slice(&[0.0_f32; 2560], &[2560]);
    assert!(!q4_shared_gate_up_eligible(&gate, &up, &x_float32));
    let mut gate_q8 = gate.clone();
    if let Linear::Affine { bits, .. } = &mut gate_q8 {
        *bits = 8;
    }
    assert!(!q4_shared_gate_up_eligible(&gate_q8, &up, &x));
    let hidden = bf16_array(&[0.0_f32; 768], &[768]);
    let experts = bf16_array(&[0.0_f32; 8 * 2560], &[8, 2560]);
    let weights = Array::from_slice(&[0.0_f32; 8], &[8]);
    assert!(q4_shared_down_combine_eligible(
        &down, &hidden, &experts, &weights
    ));
    let hidden_float32 = Array::from_slice(&[0.0_f32; 768], &[768]);
    assert!(!q4_shared_down_combine_eligible(
        &down,
        &hidden_float32,
        &experts,
        &weights
    ));
    let short_weights = Array::from_slice(&[0.0_f32; 7], &[7]);
    assert!(!q4_shared_down_combine_eligible(
        &down,
        &hidden,
        &experts,
        &short_weights
    ));
    let mut down_q8 = down.clone();
    if let Linear::Affine { bits, .. } = &mut down_q8 {
        *bits = 8;
    }
    assert!(!q4_shared_down_combine_eligible(
        &down_q8, &hidden, &experts, &weights
    ));
}

#[test]
fn m1_fused_gate_up_and_shared_slot_match_stock_at_gigachat_shape_bitwise() {
    let gate = grouped_q8_linear(192, 768, 2560);
    let up = grouped_q8_linear_with_seed(192, 768, 2560, 1);
    let ids = Array::from_slice(&[0_u32, 1, 17, 63, 64, 127, 128, 191], &[8]);
    let zero = Array::from_slice(&[0_u32], &[1]);
    let values = (0..2560)
        .map(|index| ((index * 11) % 37) as f32 * 0.0625 - 1.0)
        .collect::<Vec<_>>();
    let x = bf16_array(&values, &[2560]);
    let input = x.reshape(&[1, 1, 2560]).unwrap();
    let expected_gate = gate
        .gather_mlx(&input, &ids, Some(&zero), false)
        .unwrap()
        .reshape(&[8, 768])
        .unwrap();
    let expected_up = up
        .gather_mlx(&input, &ids, Some(&zero), false)
        .unwrap()
        .reshape(&[8, 768])
        .unwrap();
    let expected = clipped_swiglu(&expected_gate, &expected_up).unwrap();
    let actual = GroupedLinear::m1_fused_gate_up(&gate, &up, &x, &ids).unwrap();
    assert_eq!(
        actual.to_vec_exact::<bf16>().unwrap(),
        expected.to_vec_exact::<bf16>().unwrap()
    );
    for rps in [1, 4] {
        let scheduled =
            GroupedLinear::m1_fused_gate_up_with_rps(&gate, &up, &x, &ids, rps).unwrap();
        assert_eq!(
            scheduled.to_vec_exact::<bf16>().unwrap(),
            expected.to_vec_exact::<bf16>().unwrap(),
            "rps={rps}"
        );
    }

    let shared_gate = Linear::Affine {
        weight: gate.weight.try_index(0).unwrap(),
        scales: gate.scales.try_index(0).unwrap(),
        biases: gate.biases.try_index(0).unwrap(),
        bits: 8,
    };
    let shared_up = Linear::Affine {
        weight: up.weight.try_index(0).unwrap(),
        scales: up.scales.try_index(0).unwrap(),
        biases: up.biases.try_index(0).unwrap(),
        bits: 8,
    };
    let (actual_routed, actual_shared) =
        GroupedLinear::m1_fused_gate_up_with_shared(&gate, &up, &x, &ids, &shared_gate, &shared_up)
            .unwrap();
    let expected_shared = clipped_swiglu(
        &shared_gate.forward(&x).unwrap(),
        &shared_up.forward(&x).unwrap(),
    )
    .unwrap();
    assert_eq!(
        actual_shared.to_vec_exact::<bf16>().unwrap(),
        expected_shared.to_vec_exact::<bf16>().unwrap()
    );
    assert_eq!(
        actual_routed.to_vec_exact::<bf16>().unwrap(),
        expected.to_vec_exact::<bf16>().unwrap()
    );
}

fn grouped_routed_for_test(
    gate: GroupedLinear,
    up: GroupedLinear,
    down: GroupedLinear,
) -> RoutedExperts {
    RoutedExperts {
        storage: ExpertStorage::Grouped(GroupedExperts {
            gate_proj: gate,
            up_proj: up,
            down_proj: down,
            zero_index: Array::from_slice(&[0_u32], &[1]),
        }),
    }
}

#[test]
fn m1_q4_gate_up_with_shared_matches_separate_bitwise() {
    let gate = grouped_affine_linear_with_seed(9, 768, 2560, 4, 0);
    let up = grouped_affine_linear_with_seed(9, 768, 2560, 4, 1);
    let x_values = [
        (0..2560)
            .map(|index| ((index * 11) % 37) as f32 * 0.0625 - 1.0)
            .collect::<Vec<_>>(),
        (0..2560)
            .map(|index| match index % 5 {
                0 => 2.0,
                1 => -1.5,
                2 => 0.0,
                _ => 0.25,
            })
            .collect::<Vec<_>>(),
    ];
    let ids_values = [[0_u32, 1, 2, 3, 4, 5, 6, 7], [8, 8, 0, 4, 4, 2, 7, 1]];
    for (scale, bias) in [(0.00015_f32, 0.004_f32), (0.0005, 0.01)] {
        let shared_gate = q4_linear_with_scale(3, 768, 2560, scale, bias);
        let shared_up = q4_linear_with_scale(4, 768, 2560, scale, bias);
        for (values, ids_values) in x_values.iter().zip(ids_values) {
            let x = bf16_array(values, &[2560]);
            let ids = Array::from_slice(&ids_values, &[8]);
            let expected_routed =
                GroupedLinear::m1_fused_gate_up_q4_fast(&gate, &up, &x, &ids).unwrap();
            let expected_shared = shared_q4_gate_up(&shared_gate, &shared_up, &x).unwrap();
            let (routed, shared) = GroupedLinear::m1_fused_gate_up_with_shared_q4(
                &gate,
                &up,
                &x,
                &ids,
                &shared_gate,
                &shared_up,
            )
            .unwrap();
            assert_eq!(
                routed.to_vec_exact::<bf16>().unwrap(),
                expected_routed.to_vec_exact::<bf16>().unwrap(),
                "scale={scale} ids={ids_values:?}"
            );
            assert_eq!(
                shared.to_vec_exact::<bf16>().unwrap(),
                expected_shared.to_vec_exact::<bf16>().unwrap(),
                "scale={scale} ids={ids_values:?}"
            );
        }
    }
}

#[test]
fn m1_q4_down_shared_combine_matches_separate_bitwise() {
    let down = grouped_affine_linear_with_seed(9, 2560, 768, 4, 2);
    let shared_down = q4_linear_with_scale(5, 2560, 768, 0.0005, 0.01);
    let hidden_values = (0..8 * 768)
        .map(|index| ((index * 11 + index / 768 * 23) % 29) as f32 * 0.0625 - 0.875)
        .collect::<Vec<_>>();
    let hidden = bf16_array(&hidden_values, &[8, 768]);
    let shared_hidden_values = (0..768)
        .map(|index| ((index * 13 + 5) % 23) as f32 * 0.125 - 1.375)
        .collect::<Vec<_>>();
    let shared_hidden = bf16_array(&shared_hidden_values, &[768]);
    let ids_sets = [[0_u32, 1, 2, 3, 4, 5, 6, 7], [7, 7, 4, 0, 4, 8, 1, 2]];
    let weight_sets = [
        [0.125_f32, 0.25, 0.5, 0.375, 0.75, 0.125, 0.25, 0.125],
        [0.0, 1.5, -0.25, 0.375, 0.625, 0.0, 0.5, 0.25],
    ];
    for ids_values in ids_sets {
        let ids = Array::from_slice(&ids_values, &[8]);
        let routed = down
            .gather_q4_down_k768(&hidden.expand_dims(1).unwrap(), &ids)
            .unwrap()
            .reshape(&[8, 2560])
            .unwrap();
        for route_weights in weight_sets {
            let weights = Array::from_slice(&route_weights, &[8]);
            let expected =
                shared_q4_down_combine(&shared_down, &shared_hidden, &routed, &weights).unwrap();
            let actual = down
                .m1_q4_down_shared_combine(&shared_down, &hidden, &shared_hidden, &ids, &weights)
                .unwrap();
            assert_eq!(actual.shape(), &[2560]);
            assert_eq!(
                actual.to_vec_exact::<bf16>().unwrap(),
                expected.to_vec_exact::<bf16>().unwrap(),
                "ids={ids_values:?} weights={route_weights:?}"
            );
        }
    }
}

#[test]
fn m1_q8_down_shared_combine_matches_separate_bitwise() {
    let down = grouped_affine_linear_with_seed(9, 2560, 768, 8, 2);
    let shared_down = q8_linear_with_scale(5, 2560, 768, 0.0001, 0.001);
    let hidden_values = (0..8 * 768)
        .map(|index| ((index * 11 + index / 768 * 23) % 29) as f32 * 0.0625 - 0.875)
        .collect::<Vec<_>>();
    let hidden = bf16_array(&hidden_values, &[8, 768]);
    let shared_hidden_values = (0..768)
        .map(|index| ((index * 13 + 5) % 23) as f32 * 0.125 - 1.375)
        .collect::<Vec<_>>();
    let shared_hidden = bf16_array(&shared_hidden_values, &[768]);
    let ids_sets = [[0_u32, 1, 2, 3, 4, 5, 6, 7], [7, 7, 4, 0, 4, 8, 1, 2]];
    let weight_sets = [
        [0.125_f32, 0.25, 0.5, 0.375, 0.75, 0.125, 0.25, 0.125],
        [0.0, 1.5, -0.25, 0.375, 0.625, 0.0, 0.5, 0.25],
    ];
    for ids_values in ids_sets {
        let ids = Array::from_slice(&ids_values, &[8]);
        let routed = down
            .gather_q8_down_k768(&hidden.expand_dims(1).unwrap(), &ids)
            .unwrap()
            .reshape(&[8, 2560])
            .unwrap();
        for route_weights in weight_sets {
            let weights = Array::from_slice(&route_weights, &[8]);
            let expected =
                shared_q8_down_combine(&shared_down, &shared_hidden, &routed, &weights).unwrap();
            let actual = down
                .m1_q8_down_shared_combine(&shared_down, &hidden, &shared_hidden, &ids, &weights)
                .unwrap();
            assert_eq!(actual.shape(), &[2560]);
            assert_eq!(
                actual.to_vec_exact::<bf16>().unwrap(),
                expected.to_vec_exact::<bf16>().unwrap(),
                "ids={ids_values:?} weights={route_weights:?}"
            );
        }
    }
}

#[test]
fn m1_shared_fused_forward_matches_separate_paths_bitwise() {
    let values = (0..2560)
        .map(|index| ((index * 11) % 37) as f32 * 0.0625 - 1.0)
        .collect::<Vec<_>>();
    let x = bf16_array(&values, &[2560]);
    let ids_values = [8_u32, 0, 1, 4, 4, 2, 7, 3];
    let ids = Array::from_slice(&ids_values, &[8]);
    let route_weights = [0.125_f32, 0.25, 0.5, 0.375, 0.75, 0.125, 0.25, 0.125];
    let weights = Array::from_slice(&route_weights, &[8]);

    for bits in [4_u8, 8] {
        let gate = grouped_affine_linear_with_seed(9, 768, 2560, bits as usize, 0);
        let up = grouped_affine_linear_with_seed(9, 768, 2560, bits as usize, 1);
        let down = grouped_affine_linear_with_seed(9, 2560, 768, bits as usize, 2);
        let (shared_gate, shared_up, shared_down) = if bits == 4 {
            (
                q4_linear_with_scale(3, 768, 2560, 0.00015, 0.004),
                q4_linear_with_scale(4, 768, 2560, 0.00015, 0.004),
                q4_linear_with_scale(5, 2560, 768, 0.0005, 0.01),
            )
        } else {
            (
                q8_linear_with_scale(3, 768, 2560, 0.00003, 0.0005),
                q8_linear_with_scale(4, 768, 2560, 0.00003, 0.0005),
                q8_linear_with_scale(5, 2560, 768, 0.0001, 0.001),
            )
        };
        let expected = if bits == 4 {
            let routed_hidden =
                GroupedLinear::m1_fused_gate_up_q4_fast(&gate, &up, &x, &ids).unwrap();
            let routed = down
                .gather_q4_down_k768(&routed_hidden.expand_dims(1).unwrap(), &ids)
                .unwrap()
                .reshape(&[8, 2560])
                .unwrap();
            let shared_hidden = shared_q4_gate_up(&shared_gate, &shared_up, &x).unwrap();
            shared_q4_down_combine(&shared_down, &shared_hidden, &routed, &weights).unwrap()
        } else {
            let routed_hidden = GroupedLinear::m1_fused_gate_up(&gate, &up, &x, &ids).unwrap();
            let routed = down
                .gather_q8_down_k768(&routed_hidden.expand_dims(1).unwrap(), &ids)
                .unwrap()
                .reshape(&[8, 2560])
                .unwrap();
            let shared_hidden = shared_q8_gate_up(&shared_gate, &shared_up, &x).unwrap();
            shared_q8_down_combine(&shared_down, &shared_hidden, &routed, &weights).unwrap()
        };
        let experts = grouped_routed_for_test(gate, up, down);
        let actual = experts
            .forward_gather_m1_shared_fused(
                &x,
                &ids,
                &weights,
                &shared_gate,
                &shared_up,
                &shared_down,
            )
            .unwrap();
        assert_eq!(actual.shape(), &[2560]);
        assert_eq!(
            actual.to_vec_exact::<bf16>().unwrap(),
            expected.to_vec_exact::<bf16>().unwrap(),
            "bits={bits}"
        );
    }
}

#[test]
fn m1_q6_shared_fused_matches_stock_paths_bitwise() {
    let values = (0..2560)
        .map(|index| ((index * 11) % 37) as f32 * 0.0625 - 1.0)
        .collect::<Vec<_>>();
    let x = bf16_array(&values, &[2560]);
    let ids = Array::from_slice(&[8_u32, 0, 1, 4, 4, 2, 7, 3], &[8]);
    let weights = Array::from_slice(
        &[0.125_f32, 0.25, 0.5, 0.375, 0.75, 0.125, 0.25, 0.125],
        &[8],
    );
    let gate = grouped_affine_linear_with_seed(9, 768, 2560, 6, 0);
    let up = grouped_affine_linear_with_seed(9, 768, 2560, 6, 1);
    let down = grouped_affine_linear_with_seed(9, 2560, 768, 6, 2);
    let shared = Mlp {
        gate_proj: affine_linear_with_seed(768, 2560, 6, 3),
        up_proj: affine_linear_with_seed(768, 2560, 6, 4),
        down_proj: affine_linear_with_seed(2560, 768, 6, 5),
    };
    let routed_hidden = GroupedLinear::m1_fused_gate_up(&gate, &up, &x, &ids).unwrap();
    let routed = down
        .gather(&routed_hidden.expand_dims(1).unwrap(), &ids, None, false)
        .unwrap()
        .reshape(&[8, 2560])
        .unwrap();
    let shared_gate = shared.gate_proj.forward_stock(&x).unwrap();
    let shared_up = shared.up_proj.forward_stock(&x).unwrap();
    let shared_hidden = clipped_swiglu(&shared_gate, &shared_up).unwrap();
    let shared_output = shared.down_proj.forward_stock(&shared_hidden).unwrap();
    let expected = combine_routed_shared_eager(&routed, &weights, &shared_output).unwrap();
    let experts = grouped_routed_for_test(gate, up, down);
    let actual = experts
        .forward_gather_m1_shared_fused(
            &x,
            &ids,
            &weights,
            &shared.gate_proj,
            &shared.up_proj,
            &shared.down_proj,
        )
        .unwrap();
    assert_same_bf16(&actual, &expected);
}

#[test]
fn m1_shared_fused_policy_defaults_on_and_eligibility_checks_shapes() {
    assert_default_on_metal_policy(default_on_metal_policy);
    let experts = grouped_routed_for_test(
        grouped_affine_linear_with_seed(2, 768, 2560, 4, 0),
        grouped_affine_linear_with_seed(2, 768, 2560, 4, 1),
        grouped_affine_linear_with_seed(2, 2560, 768, 4, 2),
    );
    let shared = Mlp {
        gate_proj: q4_linear(3, 768, 2560),
        up_proj: q4_linear(4, 768, 2560),
        down_proj: q4_linear(5, 2560, 768),
    };
    let x = bf16_array(&[0.0_f32; 2560], &[2560]);
    let ids = Array::from_slice(&[0_u32; 8], &[8]);
    let weights = Array::from_slice(&[0.0_f32; 8], &[8]);
    assert!(m1_shared_fused_eligible(
        &experts, &shared, &x, &ids, &weights
    ));
    let x_f32 = Array::from_slice(&[0.0_f32; 2560], &[2560]);
    assert!(!m1_shared_fused_eligible(
        &experts, &shared, &x_f32, &ids, &weights
    ));
    let x_2d = bf16_array(&[0.0_f32; 2560], &[1, 2560]);
    assert!(!m1_shared_fused_eligible(
        &experts, &shared, &x_2d, &ids, &weights
    ));
    let ids_i32 = Array::from_slice(&[0_i32; 8], &[8]);
    assert!(!m1_shared_fused_eligible(
        &experts, &shared, &x, &ids_i32, &weights
    ));
    let weights_bf16 = bf16_array(&[0.0_f32; 8], &[8]);
    assert!(!m1_shared_fused_eligible(
        &experts,
        &shared,
        &x,
        &ids,
        &weights_bf16
    ));
    let mut wrong_up = experts.clone();
    if let ExpertStorage::Grouped(grouped) = &mut wrong_up.storage {
        grouped.up_proj.bits = 8;
    }
    assert!(!m1_shared_fused_eligible(
        &wrong_up, &shared, &x, &ids, &weights
    ));
    let mut wrong_count = experts.clone();
    if let ExpertStorage::Grouped(grouped) = &mut wrong_count.storage {
        grouped.down_proj = grouped_affine_linear_with_seed(1, 2560, 768, 4, 2);
    }
    assert!(!m1_shared_fused_eligible(
        &wrong_count,
        &shared,
        &x,
        &ids,
        &weights
    ));
    let mut wrong_shared_bits = shared.clone();
    if let Linear::Affine { bits, .. } = &mut wrong_shared_bits.down_proj {
        *bits = 8;
    }
    assert!(!m1_shared_fused_eligible(
        &experts,
        &wrong_shared_bits,
        &x,
        &ids,
        &weights
    ));
    let mut wrong_shared_shape = shared.clone();
    wrong_shared_shape.gate_proj = q4_linear(3, 64, 2560);
    assert!(!m1_shared_fused_eligible(
        &experts,
        &wrong_shared_shape,
        &x,
        &ids,
        &weights
    ));
    let mut dense_shared = shared;
    dense_shared.gate_proj = dense(&[0.0_f32], &[1]);
    assert!(!m1_shared_fused_eligible(
        &experts,
        &dense_shared,
        &x,
        &ids,
        &weights
    ));
    let separate = RoutedExperts::new(Vec::new());
    assert!(!m1_shared_fused_eligible(
        &separate,
        &dense_shared,
        &x,
        &ids,
        &weights
    ));
}

#[test]
fn m2_fused_gate_up_and_down_match_separate_stock_rows_bitwise() {
    let gate = grouped_q8_linear(192, 768, 2560);
    let up = grouped_q8_linear_with_seed(192, 768, 2560, 1);
    let down = grouped_q8_linear_with_seed(192, 2560, 768, 2);
    let ids = Array::from_slice(
        &[
            0_u32, 1, 17, 63, 64, 127, 128, 191, 0, 2, 17, 63, 65, 127, 128, 190,
        ],
        &[2, 8],
    );
    let zero = Array::from_slice(&[0_u32], &[1]);
    let values = (0..2 * 2560)
        .map(|index| ((index * 11 + index / 2560 * 7) % 41) as f32 * 0.0625 - 1.25)
        .collect::<Vec<_>>();
    let inputs = bf16_array(&values, &[2, 2560]);
    let mut expected_hidden = Vec::new();
    for row in 0..2 {
        let row_ids = ids.try_index(row).unwrap();
        let input = inputs
            .try_index(row)
            .unwrap()
            .reshape(&[1, 1, 2560])
            .unwrap();
        let expected_gate = gate
            .gather_mlx(&input, &row_ids, Some(&zero), false)
            .unwrap()
            .reshape(&[8, 768])
            .unwrap();
        let expected_up = up
            .gather_mlx(&input, &row_ids, Some(&zero), false)
            .unwrap()
            .reshape(&[8, 768])
            .unwrap();
        expected_hidden.push(clipped_swiglu(&expected_gate, &expected_up).unwrap());
    }
    let expected_hidden = ops::stack(&expected_hidden, 0).unwrap();
    let hidden = GroupedLinear::m2_fused_gate_up_q8(&gate, &up, &inputs, &ids).unwrap();
    assert_eq!(
        hidden.to_vec_exact::<bf16>().unwrap(),
        expected_hidden.to_vec_exact::<bf16>().unwrap()
    );

    let mut expected = Vec::new();
    for row in 0..2 {
        let input = expected_hidden
            .try_index(row)
            .unwrap()
            .reshape(&[8, 1, 768])
            .unwrap();
        expected.push(
            down.gather_mlx(&input, &ids.try_index(row).unwrap(), None, false)
                .unwrap()
                .reshape(&[8, 2560])
                .unwrap(),
        );
    }
    let expected = ops::stack(&expected, 0).unwrap();
    let actual = down.m2_down_q8(&hidden, &ids).unwrap();
    assert_eq!(
        actual.to_vec_exact::<bf16>().unwrap(),
        expected.to_vec_exact::<bf16>().unwrap()
    );
}

fn zero_grouped_affine(
    experts: usize,
    rows: usize,
    inputs: usize,
    bits: u8,
    bias: f32,
) -> GroupedLinear {
    let groups = inputs / 64;
    let packed_inputs = inputs * usize::from(bits) / 32;
    GroupedLinear {
        weight: Array::from_slice(
            &vec![0_u32; experts * rows * packed_inputs],
            &[experts as i32, rows as i32, packed_inputs as i32],
        ),
        scales: bf16_array(
            &vec![1.0; experts * rows * groups],
            &[experts as i32, rows as i32, groups as i32],
        ),
        biases: bf16_array(
            &vec![bias; experts * rows * groups],
            &[experts as i32, rows as i32, groups as i32],
        ),
        bits,
    }
}

fn zero_q8_linear(rows: usize, inputs: usize, bias: f32) -> Linear {
    let groups = inputs / 64;
    Linear::Affine {
        weight: Array::from_slice(
            &vec![0_u32; rows * inputs / 4],
            &[rows as i32, (inputs / 4) as i32],
        ),
        scales: bf16_array(&vec![1.0; rows * groups], &[rows as i32, groups as i32]),
        biases: bf16_array(&vec![bias; rows * groups], &[rows as i32, groups as i32]),
        bits: 8,
    }
}

#[test]
fn fused_gate_up_clipped_swiglu_matches_mlx_at_bf16_exp_boundary() {
    // At gate = -6.84375, MLX's BF16 sigmoid uses metal::exp, while
    // metal::precise::exp changes the clipped-SwiGLU result by one BF16 ULP.
    // Zero quantized weights and uniform BF16 biases make every projection
    // produce gate = sum(x) = -6.84375 and up = sum(x) * 2 = -13.6875,
    // clamped to -10, independently of the packed-weight arithmetic.
    let gate_bias = 1.0;
    let up_bias = 2.0;
    let mut x_values = vec![0.0; 2560];
    x_values[0] = -6.84375;
    let x = bf16_array(&x_values, &[2560]);
    let input = x.reshape(&[1, 1, 2560]).unwrap();
    let zero = Array::from_slice(&[0_u32], &[1]);
    let ids = Array::from_slice(&[0_u32, 1, 2, 3, 4, 5, 6, 7], &[8]);

    for bits in [4_u8, 6, 8] {
        let gate = zero_grouped_affine(8, 768, 2560, bits, gate_bias);
        let up = zero_grouped_affine(8, 768, 2560, bits, up_bias);
        let expected_gate = gate
            .gather_mlx(&input, &ids, Some(&zero), false)
            .unwrap()
            .reshape(&[8, 768])
            .unwrap();
        let expected_up = up
            .gather_mlx(&input, &ids, Some(&zero), false)
            .unwrap()
            .reshape(&[8, 768])
            .unwrap();
        assert!(
            expected_gate
                .to_vec_cast::<f32>()
                .unwrap()
                .iter()
                .all(|&value| value == -6.84375)
        );
        assert!(
            expected_up
                .to_vec_cast::<f32>()
                .unwrap()
                .iter()
                .all(|&value| value == -13.6875)
        );
        let expected = clipped_swiglu(&expected_gate, &expected_up).unwrap();
        let actual = GroupedLinear::m1_fused_gate_up(&gate, &up, &x, &ids).unwrap();
        assert_same_bf16(&actual, &expected);

        if bits == 8 {
            let shared_gate = zero_q8_linear(768, 2560, gate_bias);
            let shared_up = zero_q8_linear(768, 2560, up_bias);
            let (routed, shared) = GroupedLinear::m1_fused_gate_up_with_shared(
                &gate,
                &up,
                &x,
                &ids,
                &shared_gate,
                &shared_up,
            )
            .unwrap();
            assert_same_bf16(&routed, &expected);
            let expected_shared = clipped_swiglu(
                &shared_gate.forward(&x).unwrap(),
                &shared_up.forward(&x).unwrap(),
            )
            .unwrap();
            assert_same_bf16(&shared, &expected_shared);

            let mut x2_values = vec![0.0; 2 * 2560];
            x2_values[0] = -6.84375;
            x2_values[2560] = -6.84375;
            let x2 = bf16_array(&x2_values, &[2, 2560]);
            let ids2 = Array::from_slice(
                &[0_u32, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15],
                &[2, 8],
            );
            let gate2 = zero_grouped_affine(16, 768, 2560, 8, gate_bias);
            let up2 = zero_grouped_affine(16, 768, 2560, 8, up_bias);
            let mut expected_hidden = Vec::new();
            for row in 0..2 {
                let row_ids = ids2.try_index(row).unwrap();
                let row_input = x2.try_index(row).unwrap().reshape(&[1, 1, 2560]).unwrap();
                let expected_gate = gate2
                    .gather_mlx(&row_input, &row_ids, Some(&zero), false)
                    .unwrap()
                    .reshape(&[8, 768])
                    .unwrap();
                let expected_up = up2
                    .gather_mlx(&row_input, &row_ids, Some(&zero), false)
                    .unwrap()
                    .reshape(&[8, 768])
                    .unwrap();
                expected_hidden.push(clipped_swiglu(&expected_gate, &expected_up).unwrap());
            }
            let expected_hidden = ops::stack(&expected_hidden, 0).unwrap();
            let actual_hidden =
                GroupedLinear::m2_fused_gate_up_q8(&gate2, &up2, &x2, &ids2).unwrap();
            assert_same_bf16(&actual_hidden, &expected_hidden);
        }
    }

    let gate4 = zero_grouped_affine(4, 64, 128, 4, gate_bias);
    let up4 = zero_grouped_affine(4, 64, 128, 4, up_bias);
    for rows in [1_i32, 2] {
        let ids4 = Array::from_slice(&vec![3_u32; rows as usize], &[rows]);
        let mut values = vec![0.0; rows as usize * 128];
        values[0] = -6.84375;
        if rows == 2 {
            values[128] = -6.84375;
        }
        let x4 = bf16_array(&values, &[rows, 1, 128]);
        let expected_gate = gate4.gather_mlx(&x4, &ids4, None, true).unwrap();
        let expected_up = up4.gather_mlx(&x4, &ids4, None, true).unwrap();
        let expected = clipped_swiglu(&expected_gate, &expected_up)
            .unwrap()
            .reshape(&[rows, 1, 64])
            .unwrap();
        let actual = q4_batch::gate_up(&gate4, &up4, &x4, &ids4).unwrap();
        assert_same_bf16(&actual, &expected);
    }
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
        let order = ops::argsort_axis(ids.reshape(&[32]).unwrap(), 0).unwrap();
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
    let (_, grouped, x) = q8_fixture(bf16_array(&router_weight, &[10, 64]), RouterEpsilon::Legacy);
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
            gather_rhs_enabled(tokens),
            tokens == 128 || tokens == 512,
            "tokens={tokens}"
        );
        assert_eq!(
            prefer_stock_rhs(8, tokens),
            matches!(tokens, 128 | 512),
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
            gather_rhs_enabled(tokens),
            matches!(tokens, 128 | 512 | 1024 | 2048),
            "tokens={tokens}"
        );
        assert_eq!(
            prefer_stock_rhs(8, tokens),
            matches!(tokens, 128 | 512 | 1024 | 2048),
            "tokens={tokens}"
        );
    }
    assert!(q6_offset_all_for_shape(128, true));
    assert!(!q6_offset_all_for_shape(128, false));
    assert!(q6_offset_all_for_shape(512, true));
    assert!(!q6_offset_all_for_shape(512, false));
    assert!(q6_offset_all_for_shape(2048, false));
    assert_eq!(stock_offset_tile_rows(8, 2048, true), 24);
    assert_eq!(stock_offset_tile_rows(8, 2048, false), 24);
    assert_eq!(stock_offset_tile_rows(6, 512, true), 24);
    assert_eq!(stock_offset_tile_rows(6, 512, false), 16);
    assert_eq!(stock_offset_tile_rows(6, 2048, false), 16);
    for (tokens, warm_prefill) in [(1024, true), (2047, true), (512, false)] {
        assert_eq!(stock_offset_tile_rows(8, tokens, warm_prefill), 16);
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
    assert!(stock_offset_all_enabled(512));
    assert!(stock_offset_all_enabled(1024));
    assert!(stock_offset_all_enabled(2048));
    assert!(gather_rhs_enabled(2048));
    assert!(prefer_stock_rhs(8, 2048));
    assert!(prefer_stock_rhs(8, 128));
    assert!(prefer_stock_rhs(4, 128));
    assert!(stock_offset_all_enabled(128));
    assert_eq!(mpp_sgs(128), 2);
    assert_eq!(mpp_sgs(512), 2);
    assert_eq!(mpp_sgs(1024), 2);
    assert_eq!(mpp_sgs(2048), 2);
    for tokens in [128, 512, 1024, 2048] {
        assert!(mpp_policy(None, tokens));
        assert!(mpp_policy(Some(true), tokens));
        assert!(!mpp_policy(Some(false), tokens));
    }
    for tokens in [0, 1, 64, 127, 129, 256, 2047, 2049, 4096] {
        assert!(!mpp_policy(None, tokens));
    }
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
        .take_axis(restore.unwrap(), 0)
        .unwrap()
        .reshape(&[4, EXPERTS_PER_TOKEN as i32, -1])
        .unwrap();
    assert_grouped_close(&rhs, &expected, 1.0);
}

#[test]
fn chunk_forward_preserves_extreme_policies_for_both_backends() {
    for epsilon in [RouterEpsilon::Legacy, RouterEpsilon::Official] {
        let (legacy, grouped, _) = q8_fixture(bf16_array(&[1000.0; 10 * 64], &[10, 64]), epsilon);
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
        for (row, values) in output.as_chunks::<64>().0.iter().enumerate() {
            if epsilon == RouterEpsilon::Legacy && row != 1 {
                assert!(values.iter().all(|value| value.is_nan()));
            } else {
                assert!(values.iter().all(|value| value.is_finite()));
            }
        }
    }
}

#[test]
fn chunk_forward_marks_only_the_layer_warm_after_success() {
    let moe = output_fixture();
    assert!(!moe.prefill_warm.get());
    assert!(!moe.decode_warm.get());
    moe.forward_chunk(&bf16_array(&[1.0, 2.0], &[1, 2]))
        .unwrap();
    assert!(moe.prefill_warm.get());
    assert!(!moe.decode_warm.get());
    moe.forward_chunk(&bf16_array(&[1.0, 2.0], &[1, 2]))
        .unwrap();
    assert!(moe.decode_warm.get());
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

#[test]
#[ignore]
fn expert_mpp_kernel_microbench() {
    let mut layers: Vec<Vec<u32>> = Vec::new();
    if let Ok(text) = std::fs::read_to_string("target/research24-route-stats.log") {
        let mut rows = Vec::new();
        for line in text.lines() {
            let line = line.trim();
            if line.starts_with('{')
                && line.contains("route_stats")
                && let Ok(value) = serde_json::from_str::<serde_json::Value>(line)
            {
                rows.push(value);
            }
        }
        for row in rows.iter().rev().take(32).rev() {
            let counts = row["counts"].as_array().unwrap();
            let mut ids = Vec::with_capacity(16384);
            for (expert, count) in counts.iter().enumerate() {
                for _ in 0..count.as_u64().unwrap() {
                    ids.push(expert as u32);
                }
            }
            layers.push(ids);
        }
    }
    if layers.is_empty() {
        layers.push(
            (0..16384)
                .map(|row: usize| ((row * 37 + row / 5 + row / 97 * 13) % 192) as u32)
                .collect(),
        );
    }
    println!("real layers={}", layers.len());
    for (outputs, inputs) in [(768i32, 2560i32), (2560, 768)] {
        let linear = grouped_affine_linear_with_seed(192, outputs as usize, inputs as usize, 8, 0);
        let values = (0..16384usize * inputs as usize)
            .map(|index| ((index * 11 + index / inputs as usize * 23) % 29) as f32 * 0.0625 - 0.875)
            .collect::<Vec<_>>();
        let x = bf16_array(&values, &[16384, 1, inputs]);
        let prepared: Vec<(Array, Array)> = layers
            .iter()
            .map(|ids| {
                let ids_array = Array::from_slice(ids, &[ids.len() as i32]);
                let offsets = expert_offsets(&ids_array, 192).unwrap();
                (ids_array, offsets)
            })
            .collect();
        type KernelVariant<'a> = (&'a str, Box<dyn Fn(&Array, &Array) -> Array + 'a>);
        let variants: Vec<KernelVariant> = vec![
            (
                "offset bm24",
                Box::new(|ids, offsets| {
                    linear
                        .gather_offset_down_with_tile_rows(&x, ids, 24, Some(offsets))
                        .unwrap()
                }),
            ),
            (
                "mpp bm24 sgs4",
                Box::new(|ids, offsets| {
                    linear
                        .gather_mpp_offset(&x, ids, 24, 4, Some(offsets), true)
                        .unwrap()
                }),
            ),
            (
                "mpp bm32 sgs4",
                Box::new(|ids, offsets| {
                    linear
                        .gather_mpp_offset(&x, ids, 32, 4, Some(offsets), true)
                        .unwrap()
                }),
            ),
            (
                "mpp bm32 sgs2",
                Box::new(|ids, offsets| {
                    linear
                        .gather_mpp_offset(&x, ids, 32, 2, Some(offsets), true)
                        .unwrap()
                }),
            ),
            (
                "mpp bm32 sgs1",
                Box::new(|ids, offsets| {
                    linear
                        .gather_mpp_offset(&x, ids, 32, 1, Some(offsets), true)
                        .unwrap()
                }),
            ),
        ];
        println!("=== shape {outputs}x{inputs} ===");
        for (label, run) in variants {
            // warm kernel compile
            let out = run(&prepared[0].0, &prepared[0].1);
            out.eval().unwrap();
            let mut totals = Vec::new();
            for rep in 0..4 {
                let start = std::time::Instant::now();
                for (ids, offsets) in &prepared {
                    let out = run(ids, offsets);
                    out.eval().unwrap();
                }
                let secs = start.elapsed().as_secs_f64() / prepared.len() as f64;
                if rep >= 1 {
                    totals.push(secs);
                }
            }
            println!(
                "{label:16} mean={:.5}s min={:.5}s max={:.5}s (per layer projection)",
                totals.iter().sum::<f64>() / totals.len() as f64,
                totals.iter().cloned().fold(f64::INFINITY, f64::min),
                totals.iter().cloned().fold(0.0, f64::max)
            );
        }
    }
}
