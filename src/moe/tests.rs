use std::collections::BTreeSet;

use half::bf16;

use super::*;
use crate::ops::Linear;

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
    let quantized = (0..rows * inputs)
        .map(|index| ((index * 37 + seed * 61 + index / inputs * 29) % 256) as u8)
        .collect::<Vec<_>>();
    let groups = inputs / 64;
    let scales = (0..rows * groups)
        .map(|index| 0.03125 * (1 + (index + seed) % 5) as f32)
        .collect::<Vec<_>>();
    let biases = (0..rows * groups)
        .map(|index| ((index + seed) % 7) as f32 * 0.0625 - 0.1875)
        .collect::<Vec<_>>();
    Linear::Affine {
        weight: Array::from_slice(&pack_q8(&quantized), &[rows as i32, (inputs / 4) as i32]),
        scales: bf16_array(&scales, &[rows as i32, groups as i32]),
        biases: bf16_array(&biases, &[rows as i32, groups as i32]),
        bits: 8,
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
    q8_fixture_with_packing(router_weight, epsilon, false)
}

fn q8_fixture_with_packing(
    router_weight: Array,
    epsilon: RouterEpsilon,
    pack_decode_gate_up: bool,
) -> (Moe, Moe, Array) {
    let experts = (0..10).map(q8_mlp).collect::<Vec<_>>();
    let shared_expert = q8_mlp(11);
    let bias = Array::from_slice(&[0.0_f32; 10], &[10]);
    let router = Router::new(router_weight, bias).with_epsilon(epsilon);
    let legacy = Moe::new(router.clone(), experts.clone(), shared_expert.clone());
    let grouped = Moe {
        router,
        experts: RoutedExperts {
            storage: ExpertStorage::Grouped(
                GroupedExperts::pack(&experts, pack_decode_gate_up).unwrap(),
            ),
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

fn grouped_q8_linear_with_seed(
    experts: usize,
    rows: usize,
    inputs: usize,
    seed: usize,
) -> GroupedLinear {
    let elements = experts * rows * inputs;
    let quantized = (0..elements)
        .map(|index| {
            ((index * 37 + index / inputs * 29 + index / (rows * inputs) * 61 + seed * 43) % 256)
                as u8
        })
        .collect::<Vec<_>>();
    let groups = inputs / 64;
    let scales = (0..experts * rows * groups)
        .map(|index| 0.03125 * (1 + (index + seed) % 5) as f32)
        .collect::<Vec<_>>();
    let biases = (0..experts * rows * groups)
        .map(|index| ((index + seed) % 7) as f32 * 0.0625 - 0.1875)
        .collect::<Vec<_>>();
    GroupedLinear {
        weight: Array::from_slice(
            &pack_q8(&quantized),
            &[experts as i32, rows as i32, (inputs / 4) as i32],
        ),
        scales: bf16_array(&scales, &[experts as i32, rows as i32, groups as i32]),
        biases: bf16_array(&biases, &[experts as i32, rows as i32, groups as i32]),
        bits: 8,
    }
}

fn grouped_affine_linear_with_seed(
    experts: usize,
    rows: usize,
    inputs: usize,
    bits: usize,
    seed: usize,
) -> GroupedLinear {
    let elements = experts * rows * inputs;
    let quantized = (0..elements)
        .map(|index| {
            ((index * 37 + index / inputs * 29 + index / (rows * inputs) * 61 + seed * 43)
                % (1 << bits)) as u32
        })
        .collect::<Vec<_>>();
    let mut packed = Vec::with_capacity(elements * bits / 32);
    let mut word = 0_u64;
    let mut used = 0;
    for value in quantized {
        word |= u64::from(value) << used;
        used += bits;
        if used >= 32 {
            packed.push(word as u32);
            word >>= 32;
            used -= 32;
        }
    }
    assert_eq!(used, 0);
    let groups = inputs / 64;
    let scales = (0..experts * rows * groups)
        .map(|index| 0.03125 * (1 + (index + seed) % 5) as f32)
        .collect::<Vec<_>>();
    let biases = (0..experts * rows * groups)
        .map(|index| ((index + seed) % 7) as f32 * 0.0625 - 0.1875)
        .collect::<Vec<_>>();
    GroupedLinear {
        weight: Array::from_slice(
            &packed,
            &[experts as i32, rows as i32, (inputs * bits / 32) as i32],
        ),
        scales: bf16_array(&scales, &[experts as i32, rows as i32, groups as i32]),
        biases: bf16_array(&biases, &[experts as i32, rows as i32, groups as i32]),
        bits: bits as u8,
    }
}

fn assert_tiled_matches_mlx(linear: &GroupedLinear, ids: &[u32], gather: bool, max_abs: f32) {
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
        let baseline = linear
            .gather_tiled_impl(&x, &ids, lhs, tile_rows, None, 32, false)
            .unwrap()
            .remove(0);
        for block_k in [32, 64] {
            for adaptive in [false, true] {
                let actual = linear
                    .gather_tiled_impl(&x, &ids, lhs, tile_rows, None, block_k, adaptive)
                    .unwrap()
                    .remove(0);
                assert_eq!(actual.shape(), expected.shape());
                assert_same_bf16(&actual, &baseline);
                let actual_values = actual.to_vec_cast::<f32>().unwrap();
                for (index, (&actual, &expected)) in
                    actual_values.iter().zip(&expected_values).enumerate()
                {
                    let difference = (actual - expected).abs();
                    assert!(
                        actual.is_finite()
                            && expected.is_finite()
                            && difference <= max_abs + 0.05 * expected.abs(),
                        "BM={tile_rows}, BK={block_k}, adaptive={adaptive}, rows={rows}, gather={gather}, element={index}: got {actual}, expected {expected}, |error|={difference}, absolute limit={max_abs}"
                    );
                }
            }
        }
    }
}

fn assert_same_bf16(actual: &Array, expected: &Array) {
    assert_eq!(actual.shape(), expected.shape());
    assert_eq!(actual.dtype(), Dtype::Bfloat16);
    assert_eq!(expected.dtype(), Dtype::Bfloat16);
    assert_eq!(
        actual.to_vec_cast::<bf16>().unwrap(),
        expected.to_vec_cast::<bf16>().unwrap()
    );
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

fn assert_bf16_parity(actual: &Array, expected: &Array, max_ulps: i32) {
    assert_eq!(actual.shape(), expected.shape());
    assert_eq!(actual.dtype(), Dtype::Bfloat16);
    assert_eq!(expected.dtype(), Dtype::Bfloat16);
    let actual = actual.to_vec_cast::<f32>().unwrap();
    let expected = expected.to_vec_cast::<f32>().unwrap();
    for (index, (&actual, &expected)) in actual.iter().zip(&expected).enumerate() {
        if actual.is_nan() && expected.is_nan() {
            continue;
        }
        let actual_bits = i32::from(bf16::from_f32(actual).to_bits());
        let expected_bits = i32::from(bf16::from_f32(expected).to_bits());
        assert!(
            (actual_bits - expected_bits).abs() <= max_ulps,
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

fn assert_bf16_close(actual: &Array, expected: &[f32], max_ulps: i32) {
    assert_eq!(actual.dtype(), Dtype::Bfloat16);
    let actual = actual.to_vec_cast::<f32>().unwrap();
    assert_eq!(actual.len(), expected.len());
    for (index, (&actual, &expected)) in actual.iter().zip(expected).enumerate() {
        let actual_bits = i32::from(bf16::from_f32(actual).to_bits());
        let expected_bits = i32::from(bf16::from_f32(expected).to_bits());
        assert!(
            (actual_bits - expected_bits).abs() <= max_ulps,
            "element {index}: got {actual}, expected {expected}"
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
    for tile_rows in [8, 16, 24, 32] {
        let actual = linear
            .gather_offset_down_with_tile_rows(&x, &ids, tile_rows)
            .unwrap();
        assert_same_bf16(&actual, &expected);
    }
}

fn assert_live_matches_custom(linear: &GroupedLinear, ids: &[u32], gather: bool) {
    let rows = ids.len() as i32;
    let inputs = linear.weight.shape()[2] * 4;
    let values = (0..rows as usize * inputs as usize)
        .map(|index| ((index * 11 + index / inputs as usize * 23) % 29) as f32 * 0.0625 - 0.875)
        .collect::<Vec<_>>();
    let x = bf16_array(&values, &[rows, 1, inputs]);
    let ids = Array::from_slice(ids, &[rows]);
    let lhs_values = (0..rows as u32).rev().collect::<Vec<_>>();
    let lhs = Array::from_slice(&lhs_values, &[rows]);
    let lhs = gather.then_some(&lhs);
    let expected = linear
        .gather_tiled_impl(&x, &ids, lhs, 32, None, 64, false)
        .unwrap()
        .remove(0);
    let actual = linear.gather_tiled_live(&x, &ids, lhs).unwrap();
    assert_same_bf16(&actual, &expected);
}

#[test]
fn live_inner_rows_match_custom_bitwise_at_8_16_32_boundaries() {
    let linear = grouped_q8_linear(7, 64, 128);
    for rows in [1, 2, 7, 8, 9, 15, 16, 17, 31, 32, 33, 65, 130] {
        let mut ids = (0..rows)
            .map(|row| ((row * 37 + row / 3) % 7) as u32)
            .collect::<Vec<_>>();
        ids.sort_unstable();
        for gather in [false, true] {
            assert_live_matches_custom(&linear, &ids, gather);
        }
    }
    for rows in [1, 8, 16, 17, 32, 33] {
        for gather in [false, true] {
            assert_live_matches_custom(&linear, &vec![3; rows], gather);
        }
    }
}

#[test]
fn live_inner_rows_match_custom_bitwise_at_gigachat_shapes() {
    let mut ids = (0..1024)
        .map(|row| ((row * 37 + row / 3) % 192) as u32)
        .collect::<Vec<_>>();
    ids[..127].fill(0);
    ids.sort_unstable();
    for (outputs, inputs, gather) in [(768, 2560, true), (2560, 768, false)] {
        let linear = grouped_q8_linear(192, outputs, inputs);
        assert_live_matches_custom(&linear, &ids, gather);
    }
}

fn assert_offset_ordered_matches_pregathered(linear: &GroupedLinear, tokens: usize) {
    let inputs = linear.weight.shape()[2] * 4;
    let rows = tokens * EXPERTS_PER_TOKEN;
    let values = (0..tokens * inputs as usize)
        .map(|index| ((index * 17 + index / inputs as usize) % 31) as f32 * 0.25 - 3.0)
        .collect::<Vec<_>>();
    let x = bf16_array(&values, &[tokens as i32, 1, inputs]);
    let original_ids = (0..rows)
        .map(|slot| ((slot * 37 + slot / 3) % linear.weight.shape()[0] as usize) as u32)
        .collect::<Vec<_>>();
    let original_ids = Array::from_slice(&original_ids, &[rows as i32]);
    let order = ops::argsort_axis(&original_ids, 0).unwrap();
    let ids = original_ids.take_axis(&order, 0).unwrap();
    let token_order = order
        .to_vec_exact::<u32>()
        .unwrap()
        .into_iter()
        .map(|slot| slot / EXPERTS_PER_TOKEN as u32)
        .collect::<Vec<_>>();
    let token_order = Array::from_slice(&token_order, &[rows as i32]);
    let gathered = x.take_axis(&token_order, 0).unwrap();
    let expected = linear
        .gather_offset_down_with_tile_rows(&gathered, &ids, 16)
        .unwrap();
    let actual = linear.gather_offset_ordered(&x, &ids, &order).unwrap();
    assert_same_bf16(&actual, &expected);
}

#[test]
fn expert_offset_ordered_matches_pregathered_bitwise() {
    for tokens in [1, 2, 3, 4, 8, 17] {
        assert_offset_ordered_matches_pregathered(&grouped_q8_linear(7, 64, 128), tokens);
    }
    assert_offset_ordered_matches_pregathered(&grouped_q8_linear(192, 768, 2560), 16);
    assert_offset_ordered_matches_pregathered(&grouped_q8_linear(192, 2560, 768), 16);
    let linear = grouped_q8_linear(7, 64, 128);
    let tokens = 4;
    let rows = tokens * EXPERTS_PER_TOKEN;
    let inputs = linear.weight.shape()[2] * 4;
    let x = bf16_array(
        &vec![0.25; tokens * inputs as usize],
        &[tokens as i32, 1, inputs],
    );
    let original_ids = Array::from_slice(&vec![3_u32; rows], &[rows as i32]);
    let order = ops::argsort_axis(&original_ids, 0).unwrap();
    let token_order = (0..rows)
        .map(|slot| (slot / EXPERTS_PER_TOKEN) as u32)
        .collect::<Vec<_>>();
    let token_order = Array::from_slice(&token_order, &[rows as i32]);
    let gathered = x.take_axis(&token_order, 0).unwrap();
    let expected = linear.gather_offset_down(&gathered, &original_ids).unwrap();
    let actual = linear
        .gather_offset_ordered(&x, &original_ids, &order)
        .unwrap();
    assert_same_bf16(&actual, &expected);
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
    for rows in 1..=130_usize {
        let mut ids = (0..rows)
            .map(|row| ((row * 37 + row / 3) % 7) as u32)
            .collect::<Vec<_>>();
        ids.sort_unstable();
        for gather in [false, true] {
            assert_tiled_matches_mlx(&linear, &ids, gather, 1.0);
        }
    }
    for rows in [
        1, 16, 31, 32, 33, 47, 48, 49, 63, 64, 65, 79, 80, 81, 95, 96, 97, 127, 128, 129, 130,
    ] {
        let ids = vec![0_u32; rows];
        for gather in [false, true] {
            assert_tiled_matches_mlx(&linear, &ids, gather, 1.0);
        }
    }
    for outputs in [1, 7, 31, 32, 33, 63, 64, 65] {
        for inputs in [64, 128, 192] {
            let linear = grouped_q8_linear(3, outputs, inputs);
            let ids = [0, 0, 1, 1, 1, 2, 2, 2, 2];
            for gather in [false, true] {
                assert_tiled_matches_mlx(&linear, &ids, gather, 1.0);
            }
        }
    }
}

#[test]
fn paired_gate_up_and_fused_swiglu_match_independent_custom_projections() {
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
            if block_k == 32 {
                let actual_hidden = gate
                    .gather_tiled_swiglu_with_rows(&up, &x, &ids, Some(&lhs), tile_rows)
                    .unwrap();
                let expected_hidden = clipped_swiglu(&expected_gate, &expected_up).unwrap();
                assert_bf16_close(
                    &actual_hidden,
                    &expected_hidden.to_vec_cast::<f32>().unwrap(),
                    2,
                );
            }
        }
    }
}

#[test]
fn whole_expert_matches_composed_custom_path_for_small_shapes() {
    let gate = grouped_q8_linear(7, 64, 128);
    let up = grouped_q8_linear_with_seed(7, 64, 128, 1);
    let down = grouped_q8_linear_with_seed(7, 65, 64, 2);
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
    let expected_gate = gate
        .gather_tiled_with_rows(&x, &ids, Some(&lhs), 32)
        .unwrap();
    let expected_up = up.gather_tiled_with_rows(&x, &ids, Some(&lhs), 32).unwrap();
    let expected_hidden = clipped_swiglu(&expected_gate, &expected_up)
        .unwrap()
        .reshape(&[130, 1, 64])
        .unwrap();
    let expected = down
        .gather_tiled_with_rows(&expected_hidden, &ids, None, 32)
        .unwrap();
    for tile_rows in [32, 64] {
        let actual = gate
            .gather_tiled_whole_with_rows(&up, &down, &x, &ids, Some(&lhs), tile_rows)
            .unwrap();
        assert_grouped_close(&actual, &expected, 1.0);
    }
}

#[test]
fn whole_expert_and_fused_swiglu_match_composed_path_at_gigachat_shapes() {
    let gate = grouped_q8_linear(192, 768, 2560);
    let up = grouped_q8_linear_with_seed(192, 768, 2560, 1);
    let down = grouped_q8_linear_with_seed(192, 2560, 768, 2);
    let mut ids = (0..4096).map(|row| row % 192).collect::<Vec<u32>>();
    ids.sort_unstable();
    let ids = Array::from_slice(&ids, &[4096]);
    let values = (0..4096 * 2560)
        .map(|index| ((index * 11 + index / 2560 * 23) % 29) as f32 * 0.0625 - 0.875)
        .collect::<Vec<_>>();
    let x = bf16_array(&values, &[4096, 1, 2560]);
    let lhs = (0..4096_u32).rev().collect::<Vec<_>>();
    let lhs = Array::from_slice(&lhs, &[4096]);

    let (actual_gate, actual_up) = gate
        .gather_tiled_pair_with_rows(&up, &x, &ids, Some(&lhs), 32)
        .unwrap();
    let expected_gate = gate
        .gather_tiled_with_rows(&x, &ids, Some(&lhs), 32)
        .unwrap();
    let expected_up = up.gather_tiled_with_rows(&x, &ids, Some(&lhs), 32).unwrap();
    assert_same_bf16(&actual_gate, &expected_gate);
    assert_same_bf16(&actual_up, &expected_up);
    let expected_hidden = clipped_swiglu(&expected_gate, &expected_up).unwrap();
    for tile_rows in [32, 64] {
        let actual_hidden = gate
            .gather_tiled_swiglu_with_rows(&up, &x, &ids, Some(&lhs), tile_rows)
            .unwrap();
        assert_bf16_close(
            &actual_hidden,
            &expected_hidden.to_vec_cast::<f32>().unwrap(),
            2,
        );
    }
    let expected = down
        .gather_tiled_with_rows(
            &expected_hidden.reshape(&[4096, 1, 768]).unwrap(),
            &ids,
            None,
            64,
        )
        .unwrap();
    for tile_rows in [32, 64] {
        let actual = gate
            .gather_tiled_whole_with_rows(&up, &down, &x, &ids, Some(&lhs), tile_rows)
            .unwrap();
        assert_grouped_close(&actual, &expected, 4.0);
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
            gate_up_proj: None,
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
fn packed_decode_matches_eager_for_ties_near_ties_and_epsilon_policies() {
    let zero_weight = bf16_array(&[0.0; 10 * 64], &[10, 64]);
    let saturated_weight = bf16_array(&[1000.0; 10 * 64], &[10, 64]);
    let zero_bias = Array::from_slice(&[0.0_f32; 10], &[10]);
    let near_tie_bias = Array::from_slice(
        &[
            0.0,
            f32::EPSILON,
            -f32::EPSILON,
            2.0 * f32::EPSILON,
            -2.0 * f32::EPSILON,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
        ],
        &[10],
    );
    for epsilon in [RouterEpsilon::Legacy, RouterEpsilon::Official] {
        for (name, weight, bias) in [
            ("exact ties", zero_weight.clone(), zero_bias.clone()),
            ("near ties", zero_weight.clone(), near_tie_bias.clone()),
            ("saturated", saturated_weight.clone(), zero_bias.clone()),
        ] {
            let (_, eager, x) = q8_fixture_with_packing(weight.clone(), epsilon, false);
            let (_, packed, _) = q8_fixture_with_packing(weight, epsilon, true);
            let mut eager = eager;
            let mut packed = packed;
            eager.router.e_score_correction_bias = bias.clone();
            packed.router.e_score_correction_bias = bias;
            let ExpertStorage::Grouped(eager_experts) = &eager.experts.storage else {
                unreachable!()
            };
            let ExpertStorage::Grouped(packed_experts) = &packed.experts.storage else {
                unreachable!()
            };
            assert!(eager_experts.gate_up_proj.is_none());
            let gate_up = packed_experts.gate_up_proj.as_ref().unwrap();
            assert_eq!(gate_up.weight.shape(), [10, 128, 16]);
            assert_eq!(packed_experts.gate_proj.weight.shape(), [10, 64, 16]);
            assert_eq!(packed_experts.up_proj.weight.shape(), [10, 64, 16]);

            for input in [
                x.clone(),
                bf16_array(&[-1000.0; 64], &[64]),
                bf16_array(&[1000.0; 64], &[64]),
            ] {
                let expected_routing = eager.router.route(&input).unwrap();
                let routing = packed.router.route(&input).unwrap();
                assert_eq!(
                    routing.ids.to_vec_cast::<i32>().unwrap(),
                    expected_routing.ids.to_vec_cast::<i32>().unwrap(),
                    "{name}, {epsilon:?}"
                );
                assert_same_f32(&routing.scores, &expected_routing.scores);
                assert_same_f32(&routing.weights, &expected_routing.weights);
                assert_same_output(
                    &packed.forward_eager(&input).unwrap(),
                    &eager.forward_eager(&input).unwrap(),
                );
            }
        }
    }
}

#[test]
fn packed_gate_up_views_preserve_chunked_prefill() {
    let router_weight = (0..10 * 64)
        .map(|index| ((index * 13 + index / 64 * 7) % 19) as f32 * 0.0625 - 0.5625)
        .collect::<Vec<_>>();
    let router_weight = bf16_array(&router_weight, &[10, 64]);
    for epsilon in [RouterEpsilon::Legacy, RouterEpsilon::Official] {
        let (_, eager, x) = q8_fixture_with_packing(router_weight.clone(), epsilon, false);
        let (_, packed, _) = q8_fixture_with_packing(router_weight.clone(), epsilon, true);
        let values = (0..3 * 64)
            .map(|index| ((index * 11 + index / 64 * 23) % 29) as f32 * 0.0625 - 0.875)
            .collect::<Vec<_>>();
        let chunk = ops::stack(
            &[
                x,
                bf16_array(&values[64..128], &[64]),
                bf16_array(&values[128..], &[64]),
            ],
            0,
        )
        .unwrap();
        assert_same_output(
            &packed.forward_chunk(&chunk).unwrap(),
            &eager.forward_chunk(&chunk).unwrap(),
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
    for epsilon in [RouterEpsilon::Legacy, RouterEpsilon::Official] {
        for (name, weight, bias) in [
            ("exact ties", zero_weight.clone(), zero_bias.clone()),
            ("near ties", zero_weight.clone(), near_tie_bias.clone()),
            ("saturated", saturated_weight.clone(), zero_bias.clone()),
            ("diverse", diverse_weight.clone(), diverse_bias.clone()),
        ] {
            let router = Router::new(weight, bias).with_epsilon(epsilon);
            for input in [
                input.clone(),
                bf16_array(&[-1000.0; 64], &[64]),
                bf16_array(&[1000.0; 64], &[64]),
            ] {
                let expected = router.route_eager(&input).unwrap();
                let actual = router.route_fused(&input).unwrap();
                assert_eq!(
                    actual.ids.to_vec_cast::<u32>().unwrap(),
                    expected.ids.to_vec_cast::<u32>().unwrap(),
                    "{name}, {epsilon:?}"
                );
                assert_same_f32_bits(&actual.scores, &expected.scores);
                assert_same_f32_bits(&actual.weights, &expected.weights);
            }
        }
    }
}

#[test]
fn m1_down_combine_preserves_rows_routing_and_shared_addition() {
    let zero_weight = bf16_array(&[0.0; 10 * 64], &[10, 64]);
    let saturated_weight = bf16_array(&[1000.0; 10 * 64], &[10, 64]);
    let zero_bias = Array::from_slice(&[0.0_f32; 10], &[10]);
    let near_tie_bias = Array::from_slice(
        &[
            0.0,
            f32::EPSILON,
            -f32::EPSILON,
            2.0 * f32::EPSILON,
            -2.0 * f32::EPSILON,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
        ],
        &[10],
    );
    for epsilon in [RouterEpsilon::Legacy, RouterEpsilon::Official] {
        for (name, weight, bias) in [
            ("exact ties", zero_weight.clone(), zero_bias.clone()),
            ("near ties", zero_weight.clone(), near_tie_bias.clone()),
            ("saturated", saturated_weight.clone(), zero_bias.clone()),
        ] {
            let (_, mut grouped, x) = q8_fixture(weight, epsilon);
            grouped.router.e_score_correction_bias = bias;
            let ExpertStorage::Grouped(experts) = &grouped.experts.storage else {
                unreachable!()
            };
            for input in [
                x.clone(),
                bf16_array(&[-1000.0; 64], &[64]),
                bf16_array(&[1000.0; 64], &[64]),
            ] {
                let routing = grouped.router.route_eager(&input).unwrap();
                let hidden = experts.gather_hidden(&input, &routing.ids).unwrap();
                let expected_rows = experts
                    .down_proj
                    .gather_mlx(&hidden, &routing.ids, None, false)
                    .unwrap()
                    .reshape(&[EXPERTS_PER_TOKEN as i32, -1])
                    .unwrap();
                let actual_rows = experts
                    .down_proj
                    .gather_m1_combine(&hidden, &routing.ids, &routing.weights, true)
                    .unwrap();
                assert_bf16_close(
                    &actual_rows,
                    &expected_rows.to_vec_cast::<f32>().unwrap(),
                    1,
                );
                let expected_routed = expected_rows
                    .as_dtype(Dtype::Float32)
                    .unwrap()
                    .multiply(routing.weights.try_index((.., NewAxis)).unwrap())
                    .unwrap()
                    .sum_axis(0, false)
                    .unwrap()
                    .as_dtype(Dtype::Bfloat16)
                    .unwrap();
                let actual_routed = experts.forward_gather_occupancy(&input, &routing).unwrap();
                assert_bf16_parity(&actual_routed, &expected_routed, 2);
                assert_bf16_parity(
                    &actual_routed
                        .add(grouped.shared_expert.forward(&input).unwrap())
                        .unwrap(),
                    &grouped.forward_eager(&input).unwrap(),
                    2,
                );

                let fused_routing = grouped.router.route_fused(&input).unwrap();
                assert_eq!(
                    fused_routing.ids.to_vec_cast::<u32>().unwrap(),
                    routing.ids.to_vec_cast::<u32>().unwrap(),
                    "{name}, {epsilon:?}"
                );
                let fused = experts
                    .forward_gather_occupancy(&input, &fused_routing)
                    .unwrap()
                    .add(grouped.shared_expert.forward(&input).unwrap())
                    .unwrap();
                assert_bf16_parity(&fused, &grouped.forward_eager(&input).unwrap(), 2);
            }
        }
    }
}

#[test]
fn m1_fused_gate_up_matches_stock_at_gigachat_shape_bitwise() {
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
}

#[test]
fn m1_two_launch_down_matches_stock_at_gigachat_shape_bitwise() {
    for bits in [6, 8] {
        let down = grouped_affine_linear_with_seed(192, 2560, 768, bits, 0);
        let ids = Array::from_slice(&[0_u32, 1, 17, 63, 64, 127, 128, 191], &[8]);
        let weights = Array::from_slice(
            &[0.125_f32, 0.25, 0.375, 0.5, 0.625, 0.75, 0.875, 1.0],
            &[8],
        );
        let values = (0..8 * 768)
            .map(|index| ((index * 11 + index / 768 * 23) % 29) as f32 * 0.0625 - 0.875)
            .collect::<Vec<_>>();
        let hidden = bf16_array(&values, &[8, 768]);
        let expected_rows = down
            .gather_mlx(&hidden.reshape(&[8, 1, 768]).unwrap(), &ids, None, false)
            .unwrap()
            .reshape(&[8, 2560])
            .unwrap();
        let expected_routed = expected_rows
            .as_dtype(Dtype::Float32)
            .unwrap()
            .multiply(weights.try_index((.., NewAxis)).unwrap())
            .unwrap()
            .sum_axis(0, false)
            .unwrap()
            .as_dtype(Dtype::Bfloat16)
            .unwrap();
        let (actual_routed, actual_rows) = down.m1_fused_down(&hidden, &ids, &weights).unwrap();
        assert_eq!(
            actual_rows.to_vec_exact::<bf16>().unwrap(),
            expected_rows.to_vec_exact::<bf16>().unwrap()
        );
        assert_eq!(
            actual_routed.to_vec_exact::<bf16>().unwrap(),
            expected_routed.to_vec_exact::<bf16>().unwrap()
        );
    }
}

#[test]
fn m1_down_combine_matches_stock_at_gigachat_shape() {
    let down = grouped_q8_linear(192, 2560, 768);
    let ids = Array::from_slice(&[0_u32, 1, 17, 63, 64, 127, 128, 191], &[8]);
    let weights = Array::from_slice(&[0.3125_f32; 8], &[8]);
    let values = (0..8 * 768)
        .map(|index| ((index * 11 + index / 768 * 23) % 29) as f32 * 0.0625 - 0.875)
        .collect::<Vec<_>>();
    let hidden = bf16_array(&values, &[8, 1, 768]);
    let expected_rows = down
        .gather_mlx(&hidden, &ids, None, false)
        .unwrap()
        .reshape(&[8, 2560])
        .unwrap();
    let mut actual = down
        .gather_m1_combine_outputs(&hidden, &ids, &weights, true)
        .unwrap();
    let actual_rows = actual.remove(1);
    let actual_routed = actual.remove(0);
    assert_grouped_close(&actual_rows, &expected_rows, 4.0);
    let expected_routed = expected_rows
        .as_dtype(Dtype::Float32)
        .unwrap()
        .multiply(weights.try_index((.., NewAxis)).unwrap())
        .unwrap()
        .sum_axis(0, false)
        .unwrap()
        .as_dtype(Dtype::Bfloat16)
        .unwrap();
    assert_grouped_close(&actual_routed, &expected_routed, 1.0);
}

#[test]
fn compiled_moe_matches_eager_for_ties_near_ties_and_epsilon_policies() {
    let zero_weight = bf16_array(&[0.0; 10 * 64], &[10, 64]);
    let saturated_weight = bf16_array(&[1000.0; 10 * 64], &[10, 64]);
    let zero_bias = Array::from_slice(&[0.0_f32; 10], &[10]);
    let near_tie_bias = Array::from_slice(
        &[
            0.0,
            f32::EPSILON,
            -f32::EPSILON,
            2.0 * f32::EPSILON,
            -2.0 * f32::EPSILON,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
        ],
        &[10],
    );
    for epsilon in [RouterEpsilon::Legacy, RouterEpsilon::Official] {
        for (name, weight, bias) in [
            ("exact ties", zero_weight.clone(), zero_bias.clone()),
            ("near ties", zero_weight.clone(), near_tie_bias.clone()),
            ("saturated", saturated_weight.clone(), zero_bias.clone()),
        ] {
            let (_, mut grouped, x) = q8_fixture(weight, epsilon);
            grouped.router.e_score_correction_bias = bias;
            assert!(
                grouped
                    .forward_compiled(&x.reshape(&[1, 64]).unwrap())
                    .unwrap()
                    .is_none()
            );
            for input in [
                x.clone(),
                bf16_array(&[-1000.0; 64], &[64]),
                bf16_array(&[1000.0; 64], &[64]),
            ] {
                let expected = grouped.forward_eager(&input).unwrap();
                let expected_routing = grouped.router.route(&input).unwrap();
                let (actual, routing) = grouped.forward_compiled(&input).unwrap().unwrap();
                assert_same_output(&actual, &expected);
                assert_eq!(
                    routing.ids.to_vec_cast::<i32>().unwrap(),
                    expected_routing.ids.to_vec_cast::<i32>().unwrap(),
                    "{name}, {epsilon:?}"
                );
                assert_same_f32(&routing.scores, &expected_routing.scores);
                assert_same_f32(&routing.weights, &expected_routing.weights);
            }
        }
    }
}

#[test]
fn compiled_moe_is_not_used_for_legacy_expert_dispatch() {
    let router_weight = bf16_array(&[0.0; 10 * 64], &[10, 64]);
    let (legacy, _, x) = q8_fixture(router_weight, RouterEpsilon::Legacy);
    assert!(legacy.forward_compiled(&x).unwrap().is_none());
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
        let order = ops::argsort_axis(&ids.reshape(&[32]).unwrap(), 0).unwrap();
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
            gather_rhs_enabled(tokens, false),
            tokens == 128 || tokens == 512,
            "tokens={tokens}"
        );
        assert_eq!(
            prefer_stock_rhs(tokens, false),
            tokens == 512,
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
            gather_rhs_enabled(tokens, false),
            matches!(tokens, 128 | 512 | 1024),
            "tokens={tokens}"
        );
        assert_eq!(
            prefer_stock_rhs(tokens, false),
            matches!(tokens, 512 | 1024),
            "tokens={tokens}"
        );
    }
    assert_eq!(stock_offset_tile_rows(2048, true), 24);
    for (tokens, warm_prefill) in [(2048, false), (1024, true), (2047, true)] {
        assert_eq!(stock_offset_tile_rows(tokens, warm_prefill), 16);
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
    assert!(stock_offset_all_enabled(512, false));
    assert!(stock_offset_all_enabled(512, true));
    assert!(stock_offset_all_enabled(1024, true));
    assert!(stock_offset_all_enabled(1024, false));
    assert!(!stock_offset_all_enabled(2048, false));
    assert!(stock_offset_all_enabled(2048, true));
    assert!(!gather_rhs_enabled(2048, false));
    assert!(gather_rhs_enabled(2048, true));
    assert!(!prefer_stock_rhs(2048, false));
    assert!(prefer_stock_rhs(2048, true));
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
        .take_axis(&restore.unwrap(), 0)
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
        for (row, values) in output.chunks_exact(64).enumerate() {
            if epsilon == RouterEpsilon::Legacy && row != 1 {
                assert!(values.iter().all(|value| value.is_nan()));
            } else {
                assert!(values.iter().all(|value| value.is_finite()));
            }
        }
    }
}

#[test]
fn shared_expert_async_matches_sequential_bitwise() {
    let sequential = output_fixture();
    let concurrent = output_fixture();
    let input = bf16_array(&[0.5, -1.0, 2.0, 0.25], &[2, 2]);
    let expected = sequential
        .forward_chunk_with_shared_async(&input, false)
        .unwrap();
    let actual = concurrent
        .forward_chunk_with_shared_async(&input, true)
        .unwrap();
    assert_same_output(&actual, &expected);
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
