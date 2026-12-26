use std::collections::BTreeSet;

use half::bf16;

use super::*;
use crate::test_support::{bf16_array, dense as dense_bf16, round_bf16};

fn pattern(length: usize, stride: usize, offset: usize) -> Vec<f32> {
    (0..length)
        .map(|index| ((index * stride + offset) % 19) as f32 * 0.0625 - 0.5)
        .map(round_bf16)
        .collect()
}

fn dense(values: Vec<f32>, rows: i32, columns: i32) -> Linear {
    assert_eq!(values.len(), (rows * columns) as usize);
    dense_bf16(&values, &[rows, columns])
}

fn patterned_dense(rows: i32, columns: i32, offset: usize) -> Linear {
    dense(pattern((rows * columns) as usize, 7, offset), rows, columns)
}

fn zero_dense(rows: i32, columns: i32) -> Linear {
    Linear::Dense {
        weight: ops::zeros_dtype(&[rows, columns], Dtype::Bfloat16).unwrap(),
    }
}

fn gated_norm(width: i32, rank: i32, offset: usize) -> GatedNorm {
    GatedNorm {
        weight: bf16_array(
            &(0..width)
                .map(|index| 0.75 + (index % 3) as f32 * 0.25)
                .collect::<Vec<_>>(),
            &[width],
        ),
        gate_up_projection: patterned_dense(rank, width, offset),
        gate_down_projection: patterned_dense(width, rank, offset + 3),
    }
}

fn zero_gated_norm(width: i32) -> GatedNorm {
    GatedNorm {
        weight: ops::zeros_dtype(&[width], Dtype::Bfloat16).unwrap(),
        gate_up_projection: zero_dense(16, width),
        gate_down_projection: zero_dense(width, 16),
    }
}

fn mini_config() -> MlaConfig {
    MlaConfig {
        hidden_size: 4,
        q_lora_rank: 3,
        kv_lora_rank: 2,
        num_heads: 2,
        qk_nope_head_dim: 2,
        qk_rope_head_dim: 4,
        v_head_dim: 2,
        index_num_heads: 2,
        index_head_dim: 6,
        index_rope_head_dim: 4,
        index_topk: 2,
    }
}

fn mini_weights(config: &MlaConfig, patterned: bool) -> MlaWeights {
    let projection = |rows, columns, offset| {
        if patterned {
            patterned_dense(rows, columns, offset)
        } else {
            zero_dense(rows, columns)
        }
    };
    let norm = |width, offset| {
        if patterned {
            gated_norm(width, 4, offset)
        } else {
            zero_gated_norm(width)
        }
    };
    MlaWeights {
        q_a_proj: projection(config.q_lora_rank, config.hidden_size, 1),
        q_a_layernorm: norm(config.q_lora_rank, 2),
        q_b_proj: projection(
            config.num_heads * config.qk_head_dim(),
            config.q_lora_rank,
            3,
        ),
        kv_a_proj_with_mqa: projection(
            config.kv_lora_rank + config.qk_rope_head_dim,
            config.hidden_size,
            4,
        ),
        kv_a_layernorm: norm(config.kv_lora_rank, 5),
        kv_b_proj: projection(
            config.num_heads * (config.qk_nope_head_dim + config.v_head_dim),
            config.kv_lora_rank,
            6,
        ),
        indexer: IndexerWeights {
            wk: projection(config.index_head_dim, config.hidden_size, 7),
            k_norm: if patterned {
                bf16_array(&[0.75, 1.0, 1.25, 0.5, 1.5, 0.875], &[6])
            } else {
                ops::zeros_dtype(&[config.index_head_dim], Dtype::Bfloat16).unwrap()
            },
            wq_b: projection(
                config.index_num_heads * config.index_head_dim,
                config.q_lora_rank,
                8,
            ),
            weights_proj: projection(config.index_num_heads, config.hidden_size, 9),
        },
        gate_proj: projection(config.attention_size(), config.hidden_size, 10),
        o_proj: projection(config.hidden_size, config.attention_size(), 11),
    }
}

fn mini_mla(patterned: bool) -> Mla {
    let config = mini_config();
    Mla::new(config, mini_weights(&config, patterned)).unwrap()
}

fn values(array: &Array) -> Vec<f32> {
    array.contiguous().unwrap().to_vec_cast::<f32>().unwrap()
}

fn assert_close(actual: &[f32], expected: &[f32], tolerance: f32) {
    assert_eq!(actual.len(), expected.len());
    for (index, (&actual, &expected)) in actual.iter().zip(expected).enumerate() {
        assert!(
            (actual - expected).abs() <= tolerance,
            "element {index}: got {actual}, expected {expected}, tolerance {tolerance}"
        );
    }
}

fn assert_finite(values: &[f32]) {
    assert!(values.iter().all(|value| value.is_finite()));
}

#[test]
fn split_kv_projection_matches_composed_rows_and_shape() {
    let config = mini_config();
    let mla = mini_mla(true);
    let split = SplitKvProjection::new(&mla.weights.kv_b_proj, &config).unwrap();
    let latent = bf16_array(
        &pattern(5 * config.kv_lora_rank as usize, 3, 1),
        &[5, config.kv_lora_rank],
    );
    let (k, v) = split.forward(&latent, 5).unwrap();
    let expected = mla
        .weights
        .kv_b_proj
        .forward(&latent)
        .unwrap()
        .reshape(&[
            5,
            config.num_heads,
            config.qk_nope_head_dim + config.v_head_dim,
        ])
        .unwrap();
    let expected_k = expected
        .try_index((.., .., 0..config.qk_nope_head_dim))
        .unwrap();
    let expected_v = expected
        .try_index((.., .., config.qk_nope_head_dim..))
        .unwrap();
    assert_eq!(k.shape(), [5, config.num_heads, config.qk_nope_head_dim]);
    assert_eq!(v.shape(), [5, config.num_heads, config.v_head_dim]);
    assert_close(&values(&k), &values(&expected_k), 0.03125);
    assert_close(&values(&v), &values(&expected_v), 0.03125);
}

#[test]
fn rotary_matches_cpu_reference_at_zero_and_nonzero_positions() {
    let frequencies = yarn_frequencies().unwrap();
    let input = bf16_array(&[1.0, -2.0, 0.5, 3.0, -1.5, 0.25, 2.0, -0.75], &[2, 4]);
    let input_values = values(&input);
    let frequency_values = values(&frequencies);

    for position in [0, 1, 31, 32_768] {
        for interleaved in [false, true] {
            let actual = rotary(&input, &frequencies, position, interleaved).unwrap();
            let mut expected = Vec::new();
            for row in input_values.as_chunks::<4>().0 {
                let (first, second) = if interleaved {
                    (vec![row[0], row[2]], vec![row[1], row[3]])
                } else {
                    (row[..2].to_vec(), row[2..].to_vec())
                };
                for index in 0..2 {
                    let angle = frequency_values[index] * position as f32;
                    let cosine = round_bf16(angle.cos());
                    let sine = round_bf16(angle.sin());
                    expected.push(round_bf16(
                        round_bf16(first[index] * cosine) - round_bf16(second[index] * sine),
                    ));
                }
                for index in 0..2 {
                    let angle = frequency_values[index] * position as f32;
                    let cosine = round_bf16(angle.cos());
                    let sine = round_bf16(angle.sin());
                    expected.push(round_bf16(
                        round_bf16(second[index] * cosine) + round_bf16(first[index] * sine),
                    ));
                }
            }
            assert_eq!(actual.dtype(), Dtype::Bfloat16);
            assert_eq!(actual.shape(), [2, 4]);
            // Host and Metal trigonometry can round to adjacent BF16 values.
            assert_close(&values(&actual), &expected, 0.03125);
        }
    }

    let at_zero = values(&rotary(&input, &frequencies, 0, true).unwrap());
    assert_eq!(at_zero, [1.0, 0.5, -2.0, 3.0, -1.5, 2.0, 0.25, -0.75]);
}

#[test]
fn shared_rotary_cache_matches_recomputed_decode_bitwise() {
    let frequencies = yarn_frequencies().unwrap();
    let input = bf16_array(&[1.0, -2.0, 0.5, 3.0, -1.5, 0.25, 2.0, -0.75], &[2, 4]);
    let mla = mini_mla(false);
    for position in [0, 1, 2048, 2049, 32_768] {
        let cache = RotaryCache::new(position, &frequencies.try_index(0..2).unwrap()).unwrap();
        for interleaved in [false, true] {
            let actual = rotary_with_cache(&input, &cache, interleaved).unwrap();
            let expected = rotary(&input, &frequencies, position, interleaved).unwrap();
            assert_eq!(values(&actual), values(&expected));
        }
        let index_input = bf16_array(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[6]);
        assert_eq!(
            values(
                &mla.rotary_prefix_cached(&index_input, position, &cache)
                    .unwrap()
            ),
            values(&mla.rotary_prefix(&index_input, position).unwrap())
        );
    }
}

#[test]
fn indexer_rotates_only_non_interleaved_prefix() {
    let mla = mini_mla(false);
    let input = bf16_array(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[6]);

    let actual = mla.rotary_prefix(&input, 1).unwrap();

    let actual = values(&actual);
    assert_eq!(&actual[4..], &[5.0, 6.0]);
    let frequencies = yarn_frequencies().unwrap();
    let expected_prefix = rotary(
        &bf16_array(&[1.0, 2.0, 3.0, 4.0], &[4]),
        &frequencies,
        1,
        false,
    )
    .unwrap();
    assert_eq!(&actual[..4], values(&expected_prefix));
}

#[test]
fn attention_matches_independent_fp32_cpu_reference() {
    let keys = bf16_array(&pattern(3 * 2 * 4, 5, 2), &[3, 2, 4]);
    let values_history = bf16_array(&pattern(3 * 2 * 2, 3, 7), &[3, 2, 2]);
    let query = bf16_array(&pattern(2 * 4, 7, 1), &[2, 4]);
    let key_values = values(&keys);
    let value_values = values(&values_history);
    let query_values = values(&query);
    let scale = 0.375;

    let actual = attention(&keys, &values_history, &query, scale).unwrap();

    let mut expected = vec![0.0; 4];
    for head in 0..2 {
        let scores = (0..3)
            .map(|token| {
                (0..4)
                    .map(|dimension| {
                        key_values[(token * 2 + head) * 4 + dimension]
                            * query_values[head * 4 + dimension]
                    })
                    .sum::<f32>()
                    * scale
            })
            .collect::<Vec<_>>();
        let maximum = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let exponentials = scores
            .iter()
            .map(|score| (score - maximum).exp())
            .collect::<Vec<_>>();
        let denominator = exponentials.iter().sum::<f32>();
        for dimension in 0..2 {
            expected[head * 2 + dimension] = (0..3)
                .map(|token| {
                    exponentials[token] / denominator
                        * value_values[(token * 2 + head) * 2 + dimension]
                })
                .sum();
        }
    }
    assert_eq!(actual.dtype(), Dtype::Float32);
    assert_eq!(actual.shape(), [4]);
    assert_close(&values(&actual), &expected, 2e-6);
}

#[test]
fn applerum_attention_matches_fused_causal_attention() {
    let keys = bf16_array(&pattern(3 * 2 * 6, 5, 2), &[3, 2, 6]);
    let history_values = bf16_array(&pattern(3 * 2 * 2, 3, 7), &[3, 2, 2]);
    let queries = bf16_array(&pattern(2 * 2 * 6, 7, 1), &[2, 2, 6]);
    let mask = ops::tril(ops::ones_dtype(&[2, 3], Dtype::Bool).unwrap(), 0).unwrap();
    let actual = applerum_attention(&keys, &history_values, &queries, &mask, 0.375).unwrap();
    let expected = fast_causal_attention(&keys, &history_values, &queries, 0, 0.375).unwrap();
    assert_close(&values(&actual), &values(&expected), 0.0625);
}

#[test]
fn absorbed_attention_matches_expanded_fast_attention() {
    let latent = bf16_array(&pattern(3 * 4, 5, 2), &[3, 4]);
    let rope = bf16_array(&pattern(3 * 2, 7, 1), &[3, 2]);
    let keys = ops::concatenate(
        &[
            &latent.expand_dims(1).unwrap(),
            &rope.expand_dims(1).unwrap(),
        ],
        -1,
    )
    .unwrap();
    let keys = ops::broadcast_to(&keys, &[3, 2, 6]).unwrap();
    let expanded_values = ops::broadcast_to(latent.expand_dims(1).unwrap(), &[3, 2, 4]).unwrap();
    let query = bf16_array(&pattern(2 * 6, 7, 3), &[2, 6]);
    let query_latent = query.try_index((.., 0..4)).unwrap();
    let query_rope = query.try_index((.., 4..)).unwrap();
    let actual = absorbed_attention(&query_latent, &query_rope, &latent, &rope, 0.375).unwrap();
    let expected = fast_attention(&keys, &expanded_values, &query, 0.375)
        .unwrap()
        .reshape(&[2, 4])
        .unwrap();
    assert_close(&values(&actual), &values(&expected), 0.0625);
}

#[test]
fn compiled_attention_matches_legacy_bitwise_across_history_lengths() {
    let config = MlaConfig::gigachat4();
    let heads = config.num_heads;
    let key_width = config.qk_head_dim();
    let value_width = config.v_head_dim;
    let query = bf16_array(
        &pattern((heads * key_width) as usize, 7, 3),
        &[heads, key_width],
    );
    let scale = attention_scale(heads, key_width);
    for history_len in [1, 7, 129, 2048] {
        let keys = bf16_array(
            &pattern((history_len * heads * key_width) as usize, 5, 2),
            &[history_len, heads, key_width],
        );
        let history_values = bf16_array(
            &pattern((history_len * heads * value_width) as usize, 3, 7),
            &[history_len, heads, value_width],
        );
        let expected = attention(&keys, &history_values, &query, scale).unwrap();
        let actual = compiled_attention(&keys, &history_values, &query, scale).unwrap();
        assert_eq!(actual.dtype(), expected.dtype());
        assert_eq!(actual.shape(), expected.shape());
        assert_eq!(values(&actual), values(&expected), "history={history_len}");
    }
}

#[test]
fn fast_sdpa_matches_dense_decode_at_gigachat_head_widths() {
    let config = MlaConfig::gigachat4();
    let heads = config.num_heads;
    let key_width = config.qk_head_dim();
    let value_width = config.v_head_dim;
    let query = bf16_array(
        &pattern((heads * key_width) as usize, 7, 3),
        &[heads, key_width],
    );
    let scale = attention_scale(heads, key_width);

    for history_len in [1, 2, 7, 33, 129, 2048] {
        let keys = bf16_array(
            &pattern((history_len * heads * key_width) as usize, 5, 2),
            &[history_len, heads, key_width],
        );
        let history_values = bf16_array(
            &pattern((history_len * heads * value_width) as usize, 3, 7),
            &[history_len, heads, value_width],
        );
        let expected = attention(&keys, &history_values, &query, scale).unwrap();
        let actual = fast_attention(&keys, &history_values, &query, scale).unwrap();

        assert_eq!(actual.shape(), [heads * value_width]);
        assert_eq!(actual.dtype(), Dtype::Float32);
        assert_finite(&values(&actual));
        assert_finite(&values(&expected));
        assert_close(&values(&actual), &values(&expected), 2e-6);
    }
}

#[test]
fn fast_sdpa_preserves_selected_sparse_history_at_gigachat_head_widths() {
    let config = MlaConfig::gigachat4();
    let heads = config.num_heads;
    let key_width = config.qk_head_dim();
    let value_width = config.v_head_dim;
    let history_len = 2049;
    let keys = bf16_array(
        &pattern((history_len * heads * key_width) as usize, 5, 2),
        &[history_len, heads, key_width],
    );
    let history_values = bf16_array(
        &pattern((history_len * heads * value_width) as usize, 3, 7),
        &[history_len, heads, value_width],
    );
    let query = bf16_array(
        &pattern((heads * key_width) as usize, 7, 3),
        &[heads, key_width],
    );
    let relevance = Array::from_slice(
        &(0..history_len)
            .map(|index| index as f32)
            .collect::<Vec<_>>(),
        &[history_len],
    );
    let selected = select_dsa_indices(&relevance, config.index_topk).unwrap();
    let expected_indices = selected.to_vec_exact::<u32>().unwrap();
    let selected_keys = keys.take_axis(&selected, 0).unwrap();
    let selected_values = history_values.take_axis(&selected, 0).unwrap();
    let scale = attention_scale(heads, key_width);

    let expected = attention(&selected_keys, &selected_values, &query, scale).unwrap();
    let actual = fast_attention(&selected_keys, &selected_values, &query, scale).unwrap();

    assert_eq!(selected.to_vec_exact::<u32>().unwrap(), expected_indices);
    assert_eq!(expected_indices.len(), config.index_topk as usize);
    assert_eq!(
        expected_indices.iter().copied().collect::<BTreeSet<_>>(),
        (1..history_len as u32).collect()
    );
    assert_finite(&values(&actual));
    assert_close(&values(&actual), &values(&expected), 2e-6);
}

#[test]
fn fast_sdpa_matches_lower_right_causal_prefill_and_chunk_partitions() {
    let config = MlaConfig::gigachat4();
    let heads = config.num_heads;
    let key_width = config.qk_head_dim();
    let value_width = config.v_head_dim;
    let scale = attention_scale(heads, key_width);

    for (prefix, tokens, partitions) in [
        (3, 5, vec![vec![5], vec![1, 2, 2]]),
        (5, 9, vec![vec![9], vec![4, 5], vec![1, 1, 7]]),
    ] {
        let keys = bf16_array(
            &pattern(((prefix + tokens) * heads * key_width) as usize, 5, 2),
            &[prefix + tokens, heads, key_width],
        );
        let history_values = bf16_array(
            &pattern(((prefix + tokens) * heads * value_width) as usize, 3, 7),
            &[prefix + tokens, heads, value_width],
        );
        let queries = bf16_array(
            &pattern((tokens * heads * key_width) as usize, 7, 3),
            &[tokens, heads, key_width],
        );
        let expected = causal_attention(&keys, &history_values, &queries, prefix, scale).unwrap();
        let actual =
            fast_causal_attention(&keys, &history_values, &queries, prefix, scale).unwrap();
        assert_eq!(actual.shape(), [tokens, heads, value_width]);
        assert_eq!(actual.dtype(), Dtype::Float32);
        assert_finite(&values(&actual));
        assert_finite(&values(&expected));
        assert_close(&values(&actual), &values(&expected), 2e-6);

        let dense_tokens = tokens - 2;
        let dense_queries = queries.try_index(0..dense_tokens).unwrap();
        let expected_dense =
            causal_attention(&keys, &history_values, &dense_queries, prefix, scale).unwrap();
        let actual_dense =
            fast_causal_attention(&keys, &history_values, &dense_queries, prefix, scale).unwrap();
        assert_finite(&values(&actual_dense));
        assert_close(&values(&actual_dense), &values(&expected_dense), 2e-6);

        for partition in partitions {
            let mut position = prefix;
            let mut offset = 0;
            let mut legacy_chunks = Vec::new();
            let mut fast_chunks = Vec::new();
            for length in partition {
                let end = offset + length;
                let history_end = position + length;
                let chunk_keys = keys.try_index(0..history_end).unwrap();
                let chunk_values = history_values.try_index(0..history_end).unwrap();
                let chunk_queries = queries.try_index(offset..end).unwrap();
                legacy_chunks.push(
                    causal_attention(&chunk_keys, &chunk_values, &chunk_queries, position, scale)
                        .unwrap(),
                );
                fast_chunks.push(
                    fast_causal_attention(
                        &chunk_keys,
                        &chunk_values,
                        &chunk_queries,
                        position,
                        scale,
                    )
                    .unwrap(),
                );
                position = history_end;
                offset = end;
            }
            let legacy = ops::concatenate(&legacy_chunks, 0).unwrap();
            let fast = ops::concatenate(&fast_chunks, 0).unwrap();
            assert_finite(&values(&fast));
            assert_close(&values(&fast), &values(&expected), 2e-6);
            assert_close(&values(&legacy), &values(&expected), 2e-6);
        }
    }
}

fn reference_linear(x: &[f32], weight: &Array, rows: usize, columns: usize) -> Vec<f32> {
    let weight = values(weight);
    weight
        .chunks_exact(columns)
        .take(rows)
        .map(|row| {
            round_bf16(
                row.iter()
                    .zip(x)
                    .map(|(&weight, &x)| weight * x)
                    .sum::<f32>(),
            )
        })
        .collect()
}

#[test]
fn output_gate_and_projection_match_cpu_reference_and_cast_boundaries() {
    let mla = mini_mla(true);
    let x_values = [0.25, -0.5, 1.0, 2.0].map(round_bf16);
    let x = bf16_array(&x_values, &[4]);
    let attended_values = [0.5, -1.0, 2.0, 0.125];
    let attended = Array::from_slice(&attended_values, &[4]);
    let Linear::Dense {
        weight: gate_weight,
    } = &mla.weights.gate_proj
    else {
        unreachable!()
    };
    let Linear::Dense { weight: o_weight } = &mla.weights.o_proj else {
        unreachable!()
    };

    let actual = mla.gated_output(&x, &attended).unwrap();

    let gate = reference_linear(&x_values, gate_weight, 4, 4)
        .into_iter()
        .map(|value| 1.0 / (1.0 + (-value).exp()))
        .collect::<Vec<_>>();
    let gated = attended_values
        .into_iter()
        .zip(gate)
        .map(|(attended, gate)| round_bf16(attended * gate))
        .collect::<Vec<_>>();
    let expected = reference_linear(&gated, o_weight, 4, 4);
    assert_eq!(actual.dtype(), Dtype::Bfloat16);
    assert_close(&values(&actual), &expected, 0.03125);
}

fn linear_weight(linear: &Linear) -> &Array {
    let Linear::Dense { weight } = linear else {
        panic!("mini reference uses dense weights")
    };
    weight
}

fn reference_rms_norm(x: &[f32], weight: &Array) -> Vec<f32> {
    let weight = values(weight);
    let inverse = (x.iter().map(|value| value * value).sum::<f32>() / x.len() as f32 + RMS_EPSILON)
        .sqrt()
        .recip();
    x.iter()
        .zip(weight)
        .map(|(&x, weight)| round_bf16(x * inverse * weight))
        .collect()
}

fn reference_gated_norm(x: &[f32], norm: &GatedNorm) -> Vec<f32> {
    let normalized = reference_rms_norm(x, &norm.weight);
    let rank = linear_weight(&norm.gate_up_projection).shape()[0] as usize;
    let hidden = reference_linear(
        &normalized,
        linear_weight(&norm.gate_up_projection),
        rank,
        x.len(),
    )
    .into_iter()
    .map(|value| round_bf16(value / (1.0 + (-value).exp())))
    .collect::<Vec<_>>();
    let gate = reference_linear(
        &hidden,
        linear_weight(&norm.gate_down_projection),
        x.len(),
        rank,
    );
    normalized
        .into_iter()
        .zip(gate)
        .map(|(normalized, gate)| {
            let gate = round_bf16(1.0 / (1.0 + (-gate).exp()));
            round_bf16(round_bf16(normalized * 2.0) * gate)
        })
        .collect()
}

fn reference_rotary(
    input: &[f32],
    rows: usize,
    width: usize,
    frequencies: &[f32],
    position: i32,
    interleaved: bool,
) -> Vec<f32> {
    let half = width / 2;
    let mut output = Vec::with_capacity(input.len());
    for row in input.chunks_exact(width).take(rows) {
        let (first, second) = if interleaved {
            (
                row.iter().step_by(2).copied().collect::<Vec<_>>(),
                row.iter().skip(1).step_by(2).copied().collect::<Vec<_>>(),
            )
        } else {
            (row[..half].to_vec(), row[half..].to_vec())
        };
        for index in 0..half {
            let angle = frequencies[index] * position as f32;
            let cosine = round_bf16(angle.cos());
            let sine = round_bf16(angle.sin());
            output.push(round_bf16(
                round_bf16(first[index] * cosine) - round_bf16(second[index] * sine),
            ));
        }
        for index in 0..half {
            let angle = frequencies[index] * position as f32;
            let cosine = round_bf16(angle.cos());
            let sine = round_bf16(angle.sin());
            output.push(round_bf16(
                round_bf16(second[index] * cosine) + round_bf16(first[index] * sine),
            ));
        }
    }
    output
}

fn reference_index_rotary(
    input: &[f32],
    rows: usize,
    config: &MlaConfig,
    frequencies: &[f32],
    position: i32,
) -> Vec<f32> {
    let width = config.index_head_dim as usize;
    let rope = config.index_rope_head_dim as usize;
    let mut output = Vec::with_capacity(input.len());
    for row in input.chunks_exact(width).take(rows) {
        output.extend(reference_rotary(
            &row[..rope],
            1,
            rope,
            frequencies,
            position,
            false,
        ));
        output.extend(&row[rope..]);
    }
    output
}

#[derive(Default)]
struct ReferenceHistory {
    keys: Vec<f32>,
    values: Vec<f32>,
    index_keys: Vec<f32>,
    selected: Option<Vec<usize>>,
}

fn reference_attention(
    history: &ReferenceHistory,
    selected: &[usize],
    query: &[f32],
    config: &MlaConfig,
) -> Vec<f32> {
    let heads = config.num_heads as usize;
    let key_width = config.qk_head_dim() as usize;
    let value_width = config.v_head_dim as usize;
    let scale = attention_scale(config.num_heads, config.qk_head_dim());
    let mut output = vec![0.0; heads * value_width];
    for head in 0..heads {
        let scores = selected
            .iter()
            .map(|&token| {
                (0..key_width)
                    .map(|dimension| {
                        history.keys[(token * heads + head) * key_width + dimension]
                            * query[head * key_width + dimension]
                    })
                    .sum::<f32>()
                    * scale
            })
            .collect::<Vec<_>>();
        let maximum = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let exponentials = scores
            .iter()
            .map(|score| (score - maximum).exp())
            .collect::<Vec<_>>();
        let denominator = exponentials.iter().sum::<f32>();
        for dimension in 0..value_width {
            output[head * value_width + dimension] = selected
                .iter()
                .zip(&exponentials)
                .map(|(&token, exponential)| {
                    exponential / denominator
                        * history.values[(token * heads + head) * value_width + dimension]
                })
                .sum();
        }
    }
    output
}

fn reference_decode(mla: &Mla, x: &[f32], history: &mut ReferenceHistory) -> Vec<f32> {
    let config = &mla.config;
    let h = config.hidden_size as usize;
    let qr = config.q_lora_rank as usize;
    let kvr = config.kv_lora_rank as usize;
    let heads = config.num_heads as usize;
    let nope = config.qk_nope_head_dim as usize;
    let rope = config.qk_rope_head_dim as usize;
    let key_width = nope + rope;
    let value_width = config.v_head_dim as usize;
    let index_heads = config.index_num_heads as usize;
    let index_width = config.index_head_dim as usize;
    let position = (history.index_keys.len() / index_width) as i32;
    let frequencies = values(&mla.frequencies);

    let projected = reference_linear(x, linear_weight(&mla.weights.q_a_proj), qr, h);
    let mut latent = reference_gated_norm(&projected, &mla.weights.q_a_layernorm);
    let scale = round_bf16(rank_scale(config.hidden_size, config.q_lora_rank));
    latent
        .iter_mut()
        .for_each(|value| *value = round_bf16(*value * scale));
    let projected_query = reference_linear(
        &latent,
        linear_weight(&mla.weights.q_b_proj),
        heads * key_width,
        qr,
    );
    let mut query = vec![0.0; heads * key_width];
    for head in 0..heads {
        let row = &projected_query[head * key_width..(head + 1) * key_width];
        query[head * key_width..head * key_width + nope].copy_from_slice(&row[..nope]);
        let rotated = reference_rotary(&row[nope..], 1, rope, &frequencies, position, true);
        query[head * key_width + nope..(head + 1) * key_width].copy_from_slice(&rotated);
    }

    let projected_kv = reference_linear(
        x,
        linear_weight(&mla.weights.kv_a_proj_with_mqa),
        kvr + rope,
        h,
    );
    let mut kv_latent = reference_gated_norm(&projected_kv[..kvr], &mla.weights.kv_a_layernorm);
    let scale = round_bf16(rank_scale(config.hidden_size, config.kv_lora_rank));
    kv_latent
        .iter_mut()
        .for_each(|value| *value = round_bf16(*value * scale));
    let expanded_kv = reference_linear(
        &kv_latent,
        linear_weight(&mla.weights.kv_b_proj),
        heads * (nope + value_width),
        kvr,
    );
    let rotated_key = reference_rotary(&projected_kv[kvr..], 1, rope, &frequencies, position, true);
    for head in 0..heads {
        let row = &expanded_kv[head * (nope + value_width)..(head + 1) * (nope + value_width)];
        history.keys.extend(&row[..nope]);
        history.keys.extend(&rotated_key);
        history.values.extend(&row[nope..]);
    }

    let index_key = reference_linear(x, linear_weight(&mla.weights.indexer.wk), index_width, h);
    let index_key = reference_rms_norm(&index_key, &mla.weights.indexer.k_norm);
    history.index_keys.extend(reference_index_rotary(
        &index_key,
        1,
        config,
        &frequencies,
        position,
    ));

    let history_len = history.index_keys.len() / index_width;
    let selected = if history_len > config.index_topk as usize {
        let index_query = reference_linear(
            &latent,
            linear_weight(&mla.weights.indexer.wq_b),
            index_heads * index_width,
            qr,
        );
        let index_query =
            reference_index_rotary(&index_query, index_heads, config, &frequencies, position);
        let index_weights = reference_linear(
            x,
            linear_weight(&mla.weights.indexer.weights_proj),
            index_heads,
            h,
        );
        let relevance = (0..history_len)
            .map(|token| {
                (0..index_heads)
                    .map(|head| {
                        let dot = (0..index_width)
                            .map(|dimension| {
                                history.index_keys[token * index_width + dimension]
                                    * index_query[head * index_width + dimension]
                            })
                            .sum::<f32>();
                        round_bf16(dot).max(0.0) * index_weights[head]
                    })
                    .sum::<f32>()
            })
            .collect::<Vec<_>>();
        let mut indices = (0..history_len).collect::<Vec<_>>();
        indices.sort_by(|&left, &right| {
            relevance[right]
                .total_cmp(&relevance[left])
                .then_with(|| left.cmp(&right))
        });
        indices.truncate(config.index_topk as usize);
        history.selected = Some(indices.clone());
        indices
    } else {
        history.selected = None;
        (0..history_len).collect()
    };
    let attended = reference_attention(history, &selected, &query, config);
    let gate = reference_linear(
        x,
        linear_weight(&mla.weights.gate_proj),
        heads * value_width,
        h,
    );
    let gated = attended
        .into_iter()
        .zip(gate)
        .map(|(attended, gate)| round_bf16(attended * (1.0 / (1.0 + (-gate).exp()))))
        .collect::<Vec<_>>();
    reference_linear(
        &gated,
        linear_weight(&mla.weights.o_proj),
        h,
        heads * value_width,
    )
}

#[test]
fn nonzero_token_decodes_match_cpu_reference_through_sparse_transition() {
    let mla = mini_mla(true);
    let mut state = MlaState::new(&mla.config).unwrap();
    let mut reference = ReferenceHistory::default();
    let tokens = [
        [0.25, -0.5, 0.75, 1.0],
        [-1.0, 0.5, 0.125, 2.0],
        [0.75, 1.5, -0.25, -0.75],
        [1.25, -0.125, -1.5, 0.5],
    ];

    for token in tokens {
        let token = token.map(round_bf16);
        let expected = reference_decode(&mla, &token, &mut reference);
        let actual = mla
            .decode_token(&bf16_array(&token, &[4]), &mut state)
            .unwrap();

        assert_close(&values(&actual), &expected, 0.0625);
        let (keys, values_array, index_keys) = state.history().unwrap();
        assert_close(&values(&keys), &reference.keys, 0.03125);
        assert_close(&values(&values_array), &reference.values, 0.0);
        assert_close(&values(&index_keys), &reference.index_keys, 0.03125);
        match (&reference.selected, &state.last_selected_indices) {
            (None, None) => {}
            (Some(expected), Some(actual)) => {
                let actual = actual.to_vec_exact::<u32>().unwrap();
                assert_eq!(
                    actual
                        .into_iter()
                        .map(|index| index as usize)
                        .collect::<BTreeSet<_>>(),
                    expected.iter().copied().collect::<BTreeSet<_>>()
                );
            }
            _ => panic!("dense/sparse transition differs from CPU reference"),
        }
    }
}

#[test]
fn batched_sparse_mask_matches_per_token_causal_prefixes_and_order() {
    let history = 7_i32;
    let index_keys = bf16_array(&pattern(history as usize * 4, 3, 1), &[history, 4]);
    let query = bf16_array(&pattern(3 * 2 * 4, 5, 2), &[3, 2, 4]);
    let weights = bf16_array(&pattern(3 * 2, 7, 1), &[3, 2]);
    let (actual_mask, actual_last) =
        batched_sparse_mask(&index_keys, &query, &weights, 2, 0, 3, 1, history, 2, 0.5).unwrap();
    let mut expected_masks = Vec::new();
    let mut expected_last = None;
    for token in 0..3 {
        let inclusive = 1 + 2 + token + 1;
        let selected = sparse_indices_from_index_scaled(
            &index_keys.try_index(0..inclusive).unwrap(),
            &query.try_index(token).unwrap(),
            &weights.try_index(token).unwrap(),
            2,
            0.5,
        )
        .unwrap();
        let mask = ops::zeros_dtype(&[history], Dtype::Bool).unwrap();
        expected_masks.push(mask.put_along_axis(&selected, array!(true), 0).unwrap());
        expected_last = Some(selected);
    }
    let expected_mask = ops::stack(&expected_masks, 0).unwrap();
    assert_eq!(values(&actual_mask), values(&expected_mask));
    assert_eq!(
        actual_last.to_vec_exact::<u32>().unwrap(),
        expected_last.unwrap().to_vec_exact::<u32>().unwrap()
    );
}

#[test]
fn dsa_selection_preserves_argpartition_top_k_semantics() {
    let relevance = Array::from_slice(&[0.1_f32, 4.0, -2.0, 3.0, 5.0, 1.0], &[6]);

    let selected = select_dsa_indices(&relevance, 3).unwrap();

    let selected = selected.to_vec_exact::<u32>().unwrap();
    assert_eq!(selected.len(), 3);
    assert_eq!(
        selected.into_iter().collect::<BTreeSet<_>>(),
        BTreeSet::from([1, 3, 4])
    );
    assert!(select_dsa_indices(&relevance, 6).is_err());
    assert!(select_dsa_indices(&relevance, 0).is_err());
}

#[test]
fn dense_metal_attention_policy_defaults_on_with_stock_fallback() {
    crate::test_support::assert_default_on_metal_policy(kernels::dense_metal_policy);
    assert!(!kernels::dense_metal_policy(Some("none")));
}

#[test]
fn dense_metal_attention_eligibility_matches_chunk_layout() {
    let query = ops::zeros_dtype(&[512, 32, 192], Dtype::Bfloat16).unwrap();
    let keys = ops::zeros_dtype(&[512, 32, 192], Dtype::Bfloat16).unwrap();
    let values = ops::zeros_dtype(&[512, 32, 128], Dtype::Bfloat16).unwrap();
    assert!(kernels::dense_attention_eligible(&keys, &values, &query));
    for small in [64, 128, 256] {
        let small_query = ops::zeros_dtype(&[small, 32, 192], Dtype::Bfloat16).unwrap();
        let small_keys = ops::zeros_dtype(&[small, 32, 192], Dtype::Bfloat16).unwrap();
        let small_values = ops::zeros_dtype(&[small, 32, 128], Dtype::Bfloat16).unwrap();
        assert!(kernels::dense_qk_eligible(
            &small_keys,
            &small_values,
            &small_query
        ));
        assert!(!kernels::dense_attention_eligible(
            &small_keys,
            &small_values,
            &small_query
        ));
    }
    let short_query = ops::zeros_dtype(&[511, 32, 192], Dtype::Bfloat16).unwrap();
    assert!(!kernels::dense_attention_eligible(
        &keys,
        &values,
        &short_query
    ));
    let short_keys = ops::zeros_dtype(&[160, 32, 192], Dtype::Bfloat16).unwrap();
    let short_values = ops::zeros_dtype(&[160, 32, 128], Dtype::Bfloat16).unwrap();
    assert!(!kernels::dense_attention_eligible(
        &short_keys,
        &short_values,
        &query
    ));
    let float_query = ops::zeros_dtype(&[512, 32, 192], Dtype::Float32).unwrap();
    assert!(!kernels::dense_attention_eligible(
        &keys,
        &values,
        &float_query
    ));
    let boundary_keys = ops::zeros_dtype(&[2048, 32, 192], Dtype::Bfloat16).unwrap();
    let boundary_values = ops::zeros_dtype(&[2048, 32, 128], Dtype::Bfloat16).unwrap();
    assert!(kernels::dense_attention_eligible(
        &boundary_keys,
        &boundary_values,
        &query
    ));
    let over_keys = ops::zeros_dtype(&[2112, 32, 192], Dtype::Bfloat16).unwrap();
    let over_values = ops::zeros_dtype(&[2112, 32, 128], Dtype::Bfloat16).unwrap();
    assert!(!kernels::dense_attention_eligible(
        &over_keys,
        &over_values,
        &query
    ));
}

#[test]
fn history_capacity_policy_defaults_early_with_late_fallback() {
    assert!(history_capacity_policy(None));
    for value in ["early", "on", "1", "true"] {
        assert!(history_capacity_policy(Some(value)), "value={value}");
    }
    for value in ["late", "off", "0", "false", "legacy", "2048"] {
        assert!(!history_capacity_policy(Some(value)), "value={value}");
    }
}

#[test]
fn early_capacity_first_append_materializes_noncontiguous_values() {
    let config = mini_config();
    let mut state = MlaState::new(&config).unwrap();
    let rows = HISTORY_CAPACITY_STEP as usize;
    let values_base = bf16_array(
        &(0..rows * 2 * 4)
            .map(|index| (index % 23) as f32 * 0.125 - 1.0)
            .collect::<Vec<_>>(),
        &[rows as i32, 2, 4],
    );
    let values = values_base.try_index((.., .., 1..3)).unwrap();
    assert!(values.try_as_slice::<bf16>().is_err());
    let expected_values = values.contiguous().unwrap();
    let keys = bf16_array(
        &(0..rows * 2 * 6)
            .map(|index| (index % 17) as f32 * 0.25 - 0.5)
            .collect::<Vec<_>>(),
        &[rows as i32, 2, 6],
    );
    let indices = bf16_array(
        &(0..rows * 6)
            .map(|index| (index % 13) as f32 * 0.5 - 0.25)
            .collect::<Vec<_>>(),
        &[rows as i32, 6],
    );
    state
        .append_history(keys.clone(), values, indices.clone())
        .unwrap();
    assert_eq!(state.len(), rows as i32);
    assert_eq!(state.keys.shape(), [rows as i32, 2, 6]);
    assert_eq!(state.values.shape(), [rows as i32, 2, 2]);
    assert_eq!(state.index_keys.shape(), [rows as i32, 6]);
    assert_eq!(
        state.keys.to_vec_exact::<bf16>().unwrap(),
        keys.to_vec_exact::<bf16>().unwrap()
    );
    assert_eq!(
        state.values.to_vec_exact::<bf16>().unwrap(),
        expected_values.to_vec_exact::<bf16>().unwrap()
    );
    assert_eq!(
        state.index_keys.to_vec_exact::<bf16>().unwrap(),
        indices.to_vec_exact::<bf16>().unwrap()
    );

    let next_keys = bf16_array(&[1.0; 12], &[1, 2, 6]);
    let next_values = bf16_array(&[2.0, 3.0, 4.0, 5.0], &[1, 2, 2]);
    let next_indices = bf16_array(&[6.0; 6], &[1, 6]);
    state
        .append_history(next_keys, next_values.clone(), next_indices)
        .unwrap();
    assert_eq!(state.keys.shape(), [512, 2, 6]);
    let (_, history_values, _) = state.history().unwrap();
    assert_eq!(
        history_values
            .try_index((rows as i32 - 1)..)
            .unwrap()
            .to_vec_exact::<bf16>()
            .unwrap(),
        [
            expected_values
                .try_index(rows as i32 - 1)
                .unwrap()
                .to_vec_exact::<bf16>()
                .unwrap(),
            next_values.to_vec_exact::<bf16>().unwrap()
        ]
        .concat()
    );
}

#[test]
fn capacity_history_matches_concatenation_and_isolates_clones() {
    let config = mini_config();
    let mut state = MlaState::new(&config).unwrap();
    let mut expected_keys = state.keys.clone();
    let mut expected_values = state.values.clone();
    let mut expected_indices = state.index_keys.clone();
    for position in 0..2050_i32 {
        let base = position as f32 * 0.03125;
        let keys = bf16_array(
            &(0..12)
                .map(|offset| base + offset as f32)
                .collect::<Vec<_>>(),
            &[1, 2, 6],
        );
        let values = bf16_array(
            &[base - 1.0, base - 2.0, base - 3.0, base - 4.0],
            &[1, 2, 2],
        );
        let indices = bf16_array(
            &[
                base + 6.0,
                base + 7.0,
                base + 8.0,
                base + 9.0,
                base + 10.0,
                base + 11.0,
            ],
            &[1, 6],
        );
        expected_keys = ops::concatenate(&[&expected_keys, &keys], 0).unwrap();
        expected_values = ops::concatenate(&[&expected_values, &values], 0).unwrap();
        expected_indices = ops::concatenate(&[&expected_indices, &indices], 0).unwrap();
        state.append_history(keys, values, indices).unwrap();
        if [1, 2, 255, 256, 257, 2047, 2048, 2049, 2050].contains(&(position + 1)) {
            assert_eq!(state.len(), position + 1);
            let (actual_keys, actual_values, actual_indices) = state.history().unwrap();
            assert_eq!(actual_keys.shape(), [position + 1, 2, 6]);
            assert_eq!(actual_values.shape(), [position + 1, 2, 2]);
            assert_eq!(actual_indices.shape(), [position + 1, 6]);
            assert_eq!(
                actual_keys.to_vec_exact::<bf16>().unwrap(),
                expected_keys.to_vec_exact::<bf16>().unwrap()
            );
            assert_eq!(
                actual_values.to_vec_exact::<bf16>().unwrap(),
                expected_values.to_vec_exact::<bf16>().unwrap()
            );
            assert_eq!(
                actual_indices.to_vec_exact::<bf16>().unwrap(),
                expected_indices.to_vec_exact::<bf16>().unwrap()
            );
            assert_eq!(state.keys.shape()[0] % 256, 0);
            if state.keys.shape()[0] > position + 1 {
                let spare = state.keys.try_index((position + 1)..).unwrap();
                assert!(
                    spare
                        .to_vec_exact::<bf16>()
                        .unwrap()
                        .iter()
                        .all(|&value| value == bf16::ZERO)
                );
            }
        }
    }
    let original = state.clone();
    let mut branch = state.clone();
    let base = 100.0_f32;
    branch
        .append_history(
            bf16_array(
                &(0..12)
                    .map(|offset| base + offset as f32)
                    .collect::<Vec<_>>(),
                &[1, 2, 6],
            ),
            bf16_array(
                &[base - 1.0, base - 2.0, base - 3.0, base - 4.0],
                &[1, 2, 2],
            ),
            bf16_array(
                &[
                    base + 6.0,
                    base + 7.0,
                    base + 8.0,
                    base + 9.0,
                    base + 10.0,
                    base + 11.0,
                ],
                &[1, 6],
            ),
        )
        .unwrap();
    let (original_keys, _, _) = original.history().unwrap();
    let (branch_keys, _, _) = branch.history().unwrap();
    assert_eq!(
        original_keys.to_vec_exact::<bf16>().unwrap(),
        expected_keys.to_vec_exact::<bf16>().unwrap()
    );
    assert_ne!(
        branch_keys.to_vec_exact::<bf16>().unwrap(),
        original_keys.to_vec_exact::<bf16>().unwrap()
    );
}

#[test]
fn latent_history_uses_logical_length_across_padding() {
    let config = mini_config();
    let mut state = MlaState::new(&config).unwrap();
    let mut expected_latent = Vec::new();
    let mut expected_rope = Vec::new();
    for position in 0..258_i32 {
        let base = (position % 16) as f32;
        state
            .append_history(
                bf16_array(&[base; 12], &[1, 2, 6]),
                bf16_array(&[base; 4], &[1, 2, 2]),
                bf16_array(&[base; 6], &[1, 6]),
            )
            .unwrap();
        let latent = bf16_array(&[base, base + 0.25], &[1, 2]);
        let rope = bf16_array(&[base, base + 0.5, base + 1.0, base + 1.5], &[1, 4]);
        expected_latent.extend([base, base + 0.25]);
        expected_rope.extend([base, base + 0.5, base + 1.0, base + 1.5]);
        state.append_latent_history(latent, rope).unwrap();

        let (actual_latent, actual_rope) = state.latent_history().unwrap();
        assert_eq!(actual_latent.shape(), [position + 1, 2]);
        assert_eq!(actual_rope.shape(), [position + 1, 4]);
        assert_eq!(
            values(&actual_latent),
            expected_latent,
            "position={position}"
        );
        assert_eq!(values(&actual_rope), expected_rope, "position={position}");
    }
}

#[test]
fn rotary_chunk_matches_single_position_decode() {
    let mla = mini_mla(true);
    let x = bf16_array(&[0.25, -0.5, 0.75, 1.0], &[1, 4]);
    for position in 0..6 {
        let expected = mla.rotary(&x, position, true).unwrap();
        let actual = mla.rotary_chunk(&x, position, true).unwrap();
        assert_eq!(
            actual.to_vec_exact::<bf16>().unwrap(),
            expected.to_vec_exact::<bf16>().unwrap(),
            "position={position}"
        );
    }
}

#[test]
fn rotary_prefix_chunk_preserves_token_positions_across_heads() {
    let mla = mini_mla(true);
    let config = &mla.config;
    let x = bf16_array(
        &pattern(3 * 2 * 6, 5, 1),
        &[3, config.index_num_heads, config.index_head_dim],
    );
    let actual = mla.rotary_prefix_chunk(&x, 4).unwrap();
    for token in 0..3 {
        for head in 0..config.index_num_heads {
            let expected = mla
                .rotary_prefix(&x.try_index((token, head)).unwrap(), 4 + token)
                .unwrap();
            assert_eq!(
                actual
                    .try_index((token, head))
                    .unwrap()
                    .to_vec_exact::<bf16>()
                    .unwrap(),
                expected.to_vec_exact::<bf16>().unwrap(),
                "token={token} head={head}"
            );
        }
    }
}

#[test]
fn token_decode_grows_all_histories_and_switches_after_dense_limit() {
    let mla = mini_mla(false);
    let mut state = MlaState::new(&mla.config).unwrap();
    assert!(state.is_empty());
    assert_eq!(state.keys.shape(), [0, 2, 6]);
    assert_eq!(state.values.shape(), [0, 2, 2]);
    assert_eq!(state.index_keys.shape(), [0, 6]);

    for step in 1..=4 {
        let x = bf16_array(&[0.25, -0.5, 0.75, 1.0], &[4]);
        let output = mla.decode_token(&x, &mut state).unwrap();
        assert_eq!(output.shape(), [4]);
        assert_eq!(output.dtype(), Dtype::Bfloat16);
        assert_eq!(state.len(), step);
        assert_eq!(state.next_position(), step);
        assert_eq!(state.keys.shape(), [256, 2, 6]);
        assert_eq!(state.values.shape(), [256, 2, 2]);
        assert_eq!(state.index_keys.shape(), [256, 6]);
        let (keys, values, index_keys) = state.history().unwrap();
        assert_eq!(keys.shape(), [step, 2, 6]);
        assert_eq!(values.shape(), [step, 2, 2]);
        assert_eq!(index_keys.shape(), [step, 6]);
        if step <= 2 {
            assert_eq!(state.last_attention_mode, Some(AttentionMode::Dense));
            assert!(state.last_selected_indices.is_none());
        } else {
            assert_eq!(state.last_attention_mode, Some(AttentionMode::Sparse));
            let selected = state
                .last_selected_indices
                .as_ref()
                .unwrap()
                .to_vec_exact::<u32>()
                .unwrap();
            assert_eq!(selected.len(), 2);
            assert_eq!(selected.iter().copied().collect::<BTreeSet<_>>().len(), 2);
            assert!(selected.into_iter().all(|index| index < step as u32));
        }
    }
}

fn test_tokens(count: usize) -> Vec<[f32; 4]> {
    (0..count)
        .map(|token| {
            std::array::from_fn(|dimension| {
                round_bf16(((token * 5 + dimension * 3 + 2) % 17) as f32 * 0.125 - 0.75)
            })
        })
        .collect()
}

fn token_batch(tokens: &[[f32; 4]]) -> Array {
    let values = tokens
        .iter()
        .flat_map(|token| token.iter().copied())
        .collect::<Vec<_>>();
    bf16_array(&values, &[tokens.len() as i32, 4])
}

fn repeated_decode(mla: &Mla, tokens: &[[f32; 4]], state: &mut MlaState) -> Vec<Array> {
    tokens
        .iter()
        .map(|token| mla.decode_token(&bf16_array(token, &[4]), state).unwrap())
        .collect()
}

fn selected_indices(state: &MlaState) -> Option<BTreeSet<u32>> {
    state
        .last_selected_indices
        .as_ref()
        .map(|indices| indices.to_vec_exact::<u32>().unwrap().into_iter().collect())
}

fn assert_history_matches(actual: &MlaState, expected: &MlaState) {
    assert_eq!(actual.len(), expected.len());
    assert_eq!(actual.keys.shape(), expected.keys.shape());
    assert_eq!(actual.values.shape(), expected.values.shape());
    assert_eq!(actual.index_keys.shape(), expected.index_keys.shape());
    assert_close(&values(&actual.keys), &values(&expected.keys), 0.03125);
    assert_close(&values(&actual.values), &values(&expected.values), 0.0);
    assert_close(
        &values(&actual.index_keys),
        &values(&expected.index_keys),
        0.03125,
    );
    assert_eq!(actual.last_attention_mode, expected.last_attention_mode);
    assert_eq!(selected_indices(actual), selected_indices(expected));
}

fn assert_history_identical(actual: &MlaState, expected: &MlaState) {
    assert_eq!(values(&actual.keys), values(&expected.keys));
    assert_eq!(values(&actual.values), values(&expected.values));
    assert_eq!(values(&actual.index_keys), values(&expected.index_keys));
    assert_eq!(actual.last_attention_mode, expected.last_attention_mode);
    match (
        &actual.last_selected_indices,
        &expected.last_selected_indices,
    ) {
        (Some(actual), Some(expected)) => assert_eq!(
            actual.to_vec_exact::<u32>().unwrap(),
            expected.to_vec_exact::<u32>().unwrap()
        ),
        (None, None) => {}
        _ => panic!("attention mode and sparse selection differ"),
    }
}

fn assert_prefill_partitions_match_decode(
    mla: &Mla,
    prefix: &[[f32; 4]],
    tokens: &[[f32; 4]],
    partitions: &[&[usize]],
) {
    let mut initial = MlaState::new(&mla.config).unwrap();
    repeated_decode(mla, prefix, &mut initial);
    let mut expected_state = initial.clone();
    let expected = ops::stack(&repeated_decode(mla, tokens, &mut expected_state), 0).unwrap();

    for &partition in partitions {
        assert_eq!(partition.iter().sum::<usize>(), tokens.len());
        assert!(partition.iter().all(|&length| length > 0));
        let mut actual_state = initial.clone();
        let mut chunks = Vec::new();
        let mut offset = 0;
        for &length in partition {
            let chunk = mla
                .prefill_chunk(
                    &token_batch(&tokens[offset..offset + length]),
                    &mut actual_state,
                )
                .unwrap();
            assert_eq!(chunk.shape(), [length as i32, 4]);
            assert_eq!(chunk.dtype(), Dtype::Bfloat16);
            chunks.push(chunk);
            offset += length;
        }
        let actual = ops::concatenate(&chunks, 0).unwrap();
        assert_close(&values(&actual), &values(&expected), 0.0625);
        assert_history_matches(&actual_state, &expected_state);
    }
}

#[test]
fn dense_prefill_matches_every_decode_row_and_final_history() {
    let mut config = mini_config();
    config.index_topk = 16;
    let mla = Mla::new(config, mini_weights(&config, true)).unwrap();
    let tokens = test_tokens(6);

    assert_prefill_partitions_match_decode(&mla, &[], &tokens, &[&[6]]);

    let mut state = MlaState::new(&mla.config).unwrap();
    mla.prefill_chunk(&token_batch(&tokens), &mut state)
        .unwrap();
    assert_eq!(state.last_attention_mode, Some(AttentionMode::Dense));
    assert!(state.last_selected_indices.is_none());
}

#[test]
fn dense_prefill_from_nonzero_prefix_matches_decode() {
    let mut config = mini_config();
    config.index_topk = 32;
    let mla = Mla::new(config, mini_weights(&config, true)).unwrap();
    let tokens = test_tokens(9);

    assert_prefill_partitions_match_decode(&mla, &tokens[..3], &tokens[3..], &[&[6]]);

    let mut state = MlaState::new(&mla.config).unwrap();
    repeated_decode(&mla, &tokens[..3], &mut state);
    let output = mla
        .prefill_chunk(&token_batch(&tokens[3..]), &mut state)
        .unwrap();
    assert_eq!(output.shape(), [6, 4]);
    assert_eq!(state.last_attention_mode, Some(AttentionMode::Dense));
    assert!(state.last_selected_indices.is_none());
}

#[test]
fn mixed_dense_sparse_prefill_matches_decode_with_miniature_top_k() {
    let mla = mini_mla(true);
    let tokens = test_tokens(7);

    assert_prefill_partitions_match_decode(&mla, &[], &tokens, &[&[7]]);

    let mut state = MlaState::new(&mla.config).unwrap();
    mla.prefill_chunk(&token_batch(&tokens), &mut state)
        .unwrap();
    assert_eq!(state.last_attention_mode, Some(AttentionMode::Sparse));
    assert_eq!(selected_indices(&state).unwrap().len(), 2);
}

#[test]
fn prefill_from_nonzero_prefix_matches_decode_rope_and_histories() {
    let mut config = mini_config();
    config.index_topk = 3;
    let mla = Mla::new(config, mini_weights(&config, true)).unwrap();
    let tokens = test_tokens(8);

    assert_prefill_partitions_match_decode(&mla, &tokens[..3], &tokens[3..], &[&[5]]);
}

#[test]
fn prefill_chunk_partitions_have_identical_outputs_and_final_state() {
    let mut config = mini_config();
    config.index_topk = 3;
    let mla = Mla::new(config, mini_weights(&config, true)).unwrap();
    let tokens = test_tokens(8);

    assert_prefill_partitions_match_decode(
        &mla,
        &tokens[..1],
        &tokens[1..],
        &[&[7], &[1, 1, 1, 1, 1, 1, 1], &[2, 1, 3, 1]],
    );
}

#[test]
fn fast_sdpa_preserves_mla_histories_and_ordered_dsa_indices() {
    let mut config = mini_config();
    config.num_heads = 32;
    config.qk_nope_head_dim = 128;
    config.qk_rope_head_dim = 64;
    config.v_head_dim = 128;
    config.index_topk = 3;
    let legacy = Mla::new(config, mini_weights(&config, true)).unwrap();
    let mut fast = legacy.clone();
    fast.attention_backend = AttentionBackend::FastSdpa;
    let tokens = test_tokens(8);
    let mut legacy_state = MlaState::new(&legacy.config).unwrap();
    let mut fast_state = MlaState::new(&fast.config).unwrap();

    for token in &tokens[..2] {
        let expected = legacy
            .decode_token(&bf16_array(token, &[4]), &mut legacy_state)
            .unwrap();
        let actual = fast
            .decode_token(&bf16_array(token, &[4]), &mut fast_state)
            .unwrap();
        assert_finite(&values(&actual));
        assert_close(&values(&actual), &values(&expected), 0.0625);
        assert_history_identical(&fast_state, &legacy_state);
    }

    for partition in [&[6][..], &[2, 1, 3][..], &[1, 1, 1, 1, 1, 1][..]] {
        let mut expected_state = legacy_state.clone();
        let mut actual_state = fast_state.clone();
        let mut expected_chunks = Vec::new();
        let mut actual_chunks = Vec::new();
        let mut offset = 0;
        for &length in partition {
            let chunk = token_batch(&tokens[2 + offset..2 + offset + length]);
            expected_chunks.push(legacy.prefill_chunk(&chunk, &mut expected_state).unwrap());
            actual_chunks.push(fast.prefill_chunk(&chunk, &mut actual_state).unwrap());
            offset += length;
        }
        let expected = ops::concatenate(&expected_chunks, 0).unwrap();
        let actual = ops::concatenate(&actual_chunks, 0).unwrap();
        assert_finite(&values(&actual));
        assert_close(&values(&actual), &values(&expected), 0.0625);
        assert_history_identical(&actual_state, &expected_state);
        assert_eq!(
            actual_state.last_attention_mode,
            Some(AttentionMode::Sparse)
        );
    }
}

#[test]
fn prefill_outputs_and_histories_are_invariant_to_chunk_suffixes() {
    let mla = mini_mla(true);
    let shared = test_tokens(4);
    let mut first = shared.clone();
    first.extend(test_tokens(2).into_iter().map(|mut token| {
        token[0] += 1.0;
        token
    }));
    let mut second = shared.clone();
    second.extend([[-2.0, 1.5, -1.25, 0.875], [1.75, -1.5, 0.625, -2.0]]);

    let mut first_state = MlaState::new(&mla.config).unwrap();
    let mut second_state = MlaState::new(&mla.config).unwrap();
    let first_output = mla
        .prefill_chunk(&token_batch(&first), &mut first_state)
        .unwrap();
    let second_output = mla
        .prefill_chunk(&token_batch(&second), &mut second_state)
        .unwrap();

    assert_close(
        &values(&first_output.try_index(0..4).unwrap()),
        &values(&second_output.try_index(0..4).unwrap()),
        0.0,
    );
    for (first, second) in [
        (&first_state.keys, &second_state.keys),
        (&first_state.values, &second_state.values),
        (&first_state.index_keys, &second_state.index_keys),
    ] {
        assert_close(
            &values(&first.try_index(0..4).unwrap()),
            &values(&second.try_index(0..4).unwrap()),
            0.0,
        );
    }
}

#[test]
fn sparse_prefill_reselects_for_each_query() {
    let mla = mini_mla(true);
    let tokens = test_tokens(8);
    let mut prefill_state = MlaState::new(&mla.config).unwrap();
    let mut decode_state = MlaState::new(&mla.config).unwrap();
    let mut prefill_selections = BTreeSet::new();
    let mut decode_selections = BTreeSet::new();

    for token in tokens {
        let actual = mla
            .prefill_chunk(&token_batch(&[token]), &mut prefill_state)
            .unwrap();
        let expected = mla
            .decode_token(&bf16_array(&token, &[4]), &mut decode_state)
            .unwrap();
        assert_close(
            &values(&actual),
            &values(&expected.reshape(&[1, 4]).unwrap()),
            0.0625,
        );
        assert_history_matches(&prefill_state, &decode_state);
        if prefill_state.last_attention_mode == Some(AttentionMode::Sparse) {
            prefill_selections.insert(selected_indices(&prefill_state).unwrap());
            decode_selections.insert(selected_indices(&decode_state).unwrap());
        }
    }

    assert!(prefill_selections.len() > 1);
    assert_eq!(prefill_selections, decode_selections);
}

#[test]
fn gigachat4_integration_shapes_match_config_and_decode_contract() {
    let config = MlaConfig::gigachat4();
    assert_eq!(config.hidden_size, 2560);
    assert_eq!(config.q_lora_rank, 1536);
    assert_eq!(config.kv_lora_rank, 512);
    assert_eq!(config.num_heads, 32);
    assert_eq!(config.qk_nope_head_dim, 128);
    assert_eq!(config.qk_rope_head_dim, 64);
    assert_eq!(config.qk_head_dim(), 192);
    assert_eq!(config.v_head_dim, 128);
    assert_eq!(config.index_num_heads, 64);
    assert_eq!(config.index_head_dim, 128);
    assert_eq!(config.index_rope_head_dim, 64);
    assert_eq!(config.index_topk, 2048);
    assert_eq!(config.attention_size(), 4096);

    let mla = Mla::new(config, mini_weights(&config, false)).unwrap();
    let state = MlaState::new(&mla.config).unwrap();
    assert_eq!(state.keys.shape(), [0, 32, 192]);
    assert_eq!(state.values.shape(), [0, 32, 128]);
    assert_eq!(state.index_keys.shape(), [0, 128]);
    assert_eq!(
        rank_scale(config.hidden_size, config.kv_lora_rank),
        5.0_f32.sqrt()
    );
}

#[test]
fn metal_decode_attention_matches_legacy_stock_for_boundary_histories() {
    const HEADS: usize = 32;
    const QK: usize = 192;
    const VDIM: usize = 128;
    const MAX_HISTORY: usize = 2048;
    let mut state = 0x1234_5678_u32;
    let mut next = || {
        state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        // Keep values small and varied; scores remain well inside exp range.
        ((state >> 8) as f32 / 16_777_216.0 - 0.5) * 2.0
    };
    let keys_data = (0..MAX_HISTORY * HEADS * QK)
        .map(|_| next())
        .collect::<Vec<_>>();
    let values_data = (0..MAX_HISTORY * HEADS * VDIM)
        .map(|_| next())
        .collect::<Vec<_>>();
    let query_data = (0..HEADS * QK).map(|_| next()).collect::<Vec<_>>();
    let keys = bf16_array(&keys_data, &[MAX_HISTORY as i32, HEADS as i32, QK as i32]);
    let values_history = bf16_array(
        &values_data,
        &[MAX_HISTORY as i32, HEADS as i32, VDIM as i32],
    );
    let query = bf16_array(&query_data, &[HEADS as i32, QK as i32]);
    let scales = [attention_scale(HEADS as i32, QK as i32), 8.0];
    let histories = [
        1, 2, 3, 7, 8, 9, 15, 31, 32, 33, 63, 64, 65, 127, 128, 129, 255, 256, 257, 511, 512, 513,
        1023, 1024, 1025, 2047, 2048,
    ];
    for scale in scales {
        for history in histories {
            let keys_prefix = keys.try_index(0..history).unwrap();
            let values_prefix = values_history.try_index(0..history).unwrap();
            let actual =
                kernels::decode_attention(&keys_prefix, &values_prefix, &query, scale).unwrap();
            let expected = attention(&keys_prefix, &values_prefix, &query, scale).unwrap();
            let actual = values(&actual);
            let expected = values(&expected);
            let mismatches = actual
                .iter()
                .zip(&expected)
                .filter(|(a, b)| a.to_bits() != b.to_bits())
                .count();
            assert_eq!(
                mismatches,
                0,
                "scale {scale} history {history}: {mismatches} bitwise mismatches; first actual/expected {:?}",
                actual
                    .iter()
                    .zip(&expected)
                    .find(|(a, b)| a.to_bits() != b.to_bits())
            );
        }
    }
}

#[test]
fn mla_input_proj_policy_defaults_on_with_explicit_fallbacks() {
    crate::test_support::assert_default_on_metal_policy(mla_input_proj_policy);
    assert!(!mla_input_proj_policy(Some("none")));
}

#[test]
fn mla_decode_attention_threads_policy_defaults_split_with_overrides() {
    use super::kernels::decode_attention_threads_policy;
    for value in [None, Some(""), Some("default"), Some("on"), Some("unknown")] {
        assert_eq!(decode_attention_threads_policy(value), (256, 512));
    }
    assert_eq!(decode_attention_threads_policy(Some("256")), (256, 256));
    assert_eq!(decode_attention_threads_policy(Some("legacy")), (256, 256));
    assert_eq!(decode_attention_threads_policy(Some("512")), (256, 512));
    assert_eq!(decode_attention_threads_policy(Some("1024")), (256, 1024));
}

#[test]
fn mla_packed_input_projection_matches_stock_bitwise() {
    let config = MlaConfig {
        hidden_size: 2560,
        q_lora_rank: 1536,
        kv_lora_rank: 512,
        num_heads: 2,
        qk_nope_head_dim: 2,
        qk_rope_head_dim: 64,
        v_head_dim: 1,
        index_num_heads: 2,
        index_head_dim: 128,
        index_rope_head_dim: 4,
        index_topk: 4,
    };
    let x_values = (0..config.hidden_size as usize)
        .map(|index| ((index * 7 + 3) % 19) as f32 * 0.0625 - 0.5)
        .collect::<Vec<_>>();
    for bits in [4_u8, 8] {
        let affine_ones = |rows: i32, inputs: i32| Linear::Affine {
            weight: ops::ones_dtype(&[rows, inputs * i32::from(bits) / 32], Dtype::Uint32).unwrap(),
            scales: ops::ones_dtype(&[rows, inputs / 64], Dtype::Bfloat16).unwrap(),
            biases: ops::ones_dtype(&[rows, inputs / 64], Dtype::Bfloat16).unwrap(),
            bits,
        };
        let norm = |width: i32| GatedNorm {
            weight: ops::zeros_dtype(&[width], Dtype::Bfloat16).unwrap(),
            gate_up_projection: zero_dense(1, width),
            gate_down_projection: zero_dense(width, 1),
        };
        let weights = MlaWeights {
            q_a_proj: affine_ones(config.q_lora_rank, config.hidden_size),
            q_a_layernorm: norm(config.q_lora_rank),
            q_b_proj: zero_dense(config.num_heads * config.qk_head_dim(), config.q_lora_rank),
            kv_a_proj_with_mqa: affine_ones(
                config.kv_lora_rank + config.qk_rope_head_dim,
                config.hidden_size,
            ),
            kv_a_layernorm: norm(config.kv_lora_rank),
            kv_b_proj: zero_dense(
                config.num_heads * (config.qk_nope_head_dim + config.v_head_dim),
                config.kv_lora_rank,
            ),
            indexer: IndexerWeights {
                wk: affine_ones(config.index_head_dim, config.hidden_size),
                k_norm: ops::zeros_dtype(&[config.index_head_dim], Dtype::Bfloat16).unwrap(),
                wq_b: zero_dense(
                    config.index_num_heads * config.index_head_dim,
                    config.q_lora_rank,
                ),
                weights_proj: zero_dense(config.index_num_heads, config.hidden_size),
            },
            gate_proj: affine_ones(config.attention_size(), config.hidden_size),
            o_proj: zero_dense(config.hidden_size, config.attention_size()),
        };
        let mla = Mla::new(config, weights).unwrap();
        let packed = mla
            .packed_input_projection
            .as_ref()
            .expect("eligible affine MLA input projections are packed");
        let Linear::Affine {
            weight,
            scales,
            biases,
            bits: packed_bits,
        } = packed
        else {
            panic!("packed projection is affine");
        };
        let total_rows = config.q_lora_rank
            + config.kv_lora_rank
            + config.qk_rope_head_dim
            + config.index_head_dim
            + config.attention_size();
        assert_eq!(packed_bits, &bits);
        assert_eq!(weight.shape()[0], total_rows);
        assert_eq!(scales.shape()[0], total_rows);
        assert_eq!(biases.shape()[0], total_rows);
        for shape in [vec![config.hidden_size], vec![1, config.hidden_size]] {
            let x = bf16_array(&x_values, &shape);
            let (q_a, kv_a, index_key, gate) = mla.project_decode_inputs(&x).unwrap();
            let expected = [
                mla.weights.q_a_proj.forward_stock(&x).unwrap(),
                mla.weights.kv_a_proj_with_mqa.forward_stock(&x).unwrap(),
                mla.weights.indexer.wk.forward_stock(&x).unwrap(),
                mla.weights.gate_proj.forward_stock(&x).unwrap(),
            ];
            let actual = [q_a, kv_a, index_key, gate];
            for (index, (actual, expected)) in actual.iter().zip(&expected).enumerate() {
                assert_eq!(actual.shape(), expected.shape());
                assert_eq!(
                    actual.to_vec_exact::<bf16>().unwrap(),
                    expected.to_vec_exact::<bf16>().unwrap(),
                    "bits={bits} output={index} shape={shape:?}"
                );
            }
        }
    }
    assert!(mini_mla(true).packed_input_projection.is_none());
}

#[test]
fn metal_dense_qk_matches_legacy_masked_scores_bitwise() {
    const HEADS: usize = 32;
    const QK: usize = 192;
    let scale = attention_scale(HEADS as i32, QK as i32);
    for (prefix, tokens, history) in [(0, 64, 64), (3, 64, 64), (64, 128, 192), (0, 128, 128)] {
        let queries_data = (0..tokens * HEADS * QK)
            .map(|index| ((index * 7 + 3) % 23) as f32 * 0.0625 - 0.5)
            .collect::<Vec<_>>();
        let keys_data = (0..history * HEADS * QK)
            .map(|index| ((index * 5 + 2) % 19) as f32 * 0.0625 - 0.5)
            .collect::<Vec<_>>();
        let queries = bf16_array(&queries_data, &[tokens as i32, HEADS as i32, QK as i32]);
        let keys = bf16_array(&keys_data, &[history as i32, HEADS as i32, QK as i32]);
        let queries_f32 = queries
            .as_dtype(Dtype::Float32)
            .unwrap()
            .transpose_axes(&[1, 0, 2])
            .unwrap();
        let keys_f32 = keys
            .as_dtype(Dtype::Float32)
            .unwrap()
            .transpose_axes(&[1, 2, 0])
            .unwrap();
        let scores = queries_f32
            .matmul(keys_f32)
            .unwrap()
            .multiply(array!(scale))
            .unwrap();
        let mask = ops::tril(
            ops::ones_dtype(&[tokens as i32, history as i32], Dtype::Float32).unwrap(),
            prefix,
        )
        .unwrap();
        let expected = ops::select(
            mask.expand_dims(0).unwrap(),
            scores,
            array!(f32::NEG_INFINITY),
        )
        .unwrap();
        let actual = kernels::dense_qk_full(&queries, &keys, scale, prefix).unwrap();
        assert_eq!(actual.shape(), expected.shape());
        let actual = values(&actual);
        let expected = values(&expected);
        let mismatches = actual
            .iter()
            .zip(&expected)
            .filter(|(a, b)| a.to_bits() != b.to_bits())
            .count();
        assert_eq!(
            mismatches,
            0,
            "prefix {prefix} tokens {tokens} history {history}: {mismatches} mismatches; first actual/expected {:?}",
            actual
                .iter()
                .zip(&expected)
                .find(|(a, b)| a.to_bits() != b.to_bits())
        );
    }
}

#[test]
fn metal_dense_qk_with_stock_softmax_pv_matches_legacy_attention_bitwise() {
    const HEADS: usize = 32;
    const QK: usize = 192;
    const VDIM: usize = 128;
    let scale = attention_scale(HEADS as i32, QK as i32);
    for (prefix, tokens, history) in [(0, 64, 64), (3, 64, 64), (64, 128, 192), (0, 128, 128)] {
        let queries = bf16_array(
            &(0..tokens * HEADS * QK)
                .map(|index| ((index * 7 + 3) % 23) as f32 * 0.0625 - 0.5)
                .collect::<Vec<_>>(),
            &[tokens as i32, HEADS as i32, QK as i32],
        );
        let keys = bf16_array(
            &(0..history * HEADS * QK)
                .map(|index| ((index * 5 + 2) % 19) as f32 * 0.0625 - 0.5)
                .collect::<Vec<_>>(),
            &[history as i32, HEADS as i32, QK as i32],
        );
        let history_values = bf16_array(
            &(0..history * HEADS * VDIM)
                .map(|index| ((index * 3 + 1) % 17) as f32 * 0.0625 - 0.5)
                .collect::<Vec<_>>(),
            &[history as i32, HEADS as i32, VDIM as i32],
        );
        let expected =
            causal_attention_legacy(&keys, &history_values, &queries, prefix, scale).unwrap();
        let scores = kernels::dense_qk_full(&queries, &keys, scale, prefix).unwrap();
        let probabilities = ops::softmax_axis(&scores, -1, None).unwrap();
        let values_transposed = history_values
            .as_dtype(Dtype::Float32)
            .unwrap()
            .transpose_axes(&[1, 0, 2])
            .unwrap();
        let actual = probabilities
            .matmul(values_transposed)
            .unwrap()
            .transpose_axes(&[1, 0, 2])
            .unwrap();
        assert_eq!(actual.shape(), expected.shape());
        let actual = values(&actual);
        let expected = values(&expected);
        let mismatches = actual
            .iter()
            .zip(&expected)
            .filter(|(a, b)| a.to_bits() != b.to_bits())
            .count();
        assert_eq!(
            mismatches,
            0,
            "prefix {prefix} tokens {tokens} history {history}: {mismatches} mismatches; first actual/expected {:?}",
            actual
                .iter()
                .zip(&expected)
                .find(|(a, b)| a.to_bits() != b.to_bits())
        );
    }
}

#[test]
fn metal_dense_softmax_matches_stock_bitwise() {
    for (prefix, tokens, history) in [
        (0, 64, 64),
        (3, 64, 64),
        (64, 64, 192),
        (0, 64, 128),
        (7, 64, 512),
        (0, 64, 1024),
        (1920, 64, 2048),
        (0, 64, 2048),
    ] {
        let scores_data = (0..32 * tokens * history)
            .map(|index| ((index * 13 + 5) % 29) as f32 * 0.125 - 1.5)
            .collect::<Vec<_>>();
        let scores = Array::from_slice(&scores_data, &[32, tokens as i32, history as i32]);
        let mask = ops::tril(
            ops::ones_dtype(&[tokens as i32, history as i32], Dtype::Float32).unwrap(),
            prefix,
        )
        .unwrap();
        let masked = ops::select(
            mask.expand_dims(0).unwrap(),
            &scores,
            array!(f32::NEG_INFINITY),
        )
        .unwrap();
        let expected = ops::softmax_axis(&masked, -1, None).unwrap();
        let actual = kernels::dense_softmax(&scores, prefix).unwrap();
        assert_eq!(actual.shape(), expected.shape());
        let actual = values(&actual);
        let expected = values(&expected);
        let mut allowed_count = 0;
        let mut mismatches = 0;
        let mut first = None;
        for (index, (actual, expected)) in actual.iter().zip(&expected).enumerate() {
            let row = (index / history) % tokens;
            let col = index % history;
            if col > prefix.max(0) as usize + row {
                continue;
            }
            allowed_count += 1;
            if actual.to_bits() != expected.to_bits() {
                mismatches += 1;
                if first.is_none() {
                    first = Some((*actual, *expected));
                }
            }
        }
        assert!(allowed_count > 0);
        assert_eq!(
            mismatches, 0,
            "prefix {prefix} tokens {tokens} history {history}: {mismatches} mismatches; first actual/expected {first:?}"
        );
    }
}

#[test]
fn metal_dense_causal_attention_path_matches_legacy_bitwise() {
    const HEADS: usize = 32;
    const QK: usize = 192;
    const VDIM: usize = 128;
    let scale = attention_scale(HEADS as i32, QK as i32);
    for (prefix, tokens, history) in [(0, 512, 512), (512, 512, 1024), (1536, 512, 2048)] {
        let queries = bf16_array(
            &(0..tokens * HEADS * QK)
                .map(|index| ((index * 7 + 3) % 23) as f32 * 0.0625 - 0.5)
                .collect::<Vec<_>>(),
            &[tokens as i32, HEADS as i32, QK as i32],
        );
        let keys = bf16_array(
            &(0..history * HEADS * QK)
                .map(|index| ((index * 5 + 2) % 19) as f32 * 0.0625 - 0.5)
                .collect::<Vec<_>>(),
            &[history as i32, HEADS as i32, QK as i32],
        );
        let history_values = bf16_array(
            &(0..history * HEADS * VDIM)
                .map(|index| ((index * 3 + 1) % 17) as f32 * 0.0625 - 0.5)
                .collect::<Vec<_>>(),
            &[history as i32, HEADS as i32, VDIM as i32],
        );
        let expected =
            causal_attention_legacy(&keys, &history_values, &queries, prefix, scale).unwrap();
        let actual = causal_attention(&keys, &history_values, &queries, prefix, scale).unwrap();
        assert_eq!(actual.shape(), expected.shape());
        let actual = values(&actual);
        let expected = values(&expected);
        let mismatches = actual
            .iter()
            .zip(&expected)
            .filter(|(a, b)| a.to_bits() != b.to_bits())
            .count();
        assert_eq!(
            mismatches,
            0,
            "prefix {prefix} tokens {tokens} history {history}: {mismatches} mismatches; first actual/expected {:?}",
            actual
                .iter()
                .zip(&expected)
                .find(|(a, b)| a.to_bits() != b.to_bits())
        );
    }
}
