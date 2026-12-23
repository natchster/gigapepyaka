use half::bf16;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};

use super::*;

fn bf16_array(values: &[f32], shape: &[i32]) -> Array {
    let values = values
        .iter()
        .copied()
        .map(bf16::from_f32)
        .collect::<Vec<_>>();
    Array::from_slice(&values, shape)
}

fn valid_config() -> Value {
    json!({
        "hidden_size": 2560,
        "intermediate_size": 8192,
        "hidden_act": "silu",
        "vocab_size": 128256,
        "max_position_embeddings": 1048576,
        "rms_norm_eps": 1e-6,
        "attention_bias": false,
        "num_attention_heads": 32,
        "num_key_value_heads": 32,
        "qk_nope_head_dim": 128,
        "qk_rope_head_dim": 64,
        "v_head_dim": 128,
        "kv_lora_rank": 512,
        "q_lora_rank": 1536,
        "architectures": ["GigaChat4DFlash2DraftModel"],
        "model_type": "gigachat4",
        "torch_dtype": "bfloat16",
        "num_hidden_layers": 5,
        "norm_type": "GatedNorm",
        "layernorm_type": "pre_post",
        "gated_attention": true,
        "use_mla_scaling_factor": true,
        "rope_parameters": {
            "beta_fast": 32, "beta_slow": 1, "factor": 32.0,
            "mscale": 1.0, "mscale_all_dim": 1.0,
            "original_max_position_embeddings": 32768,
            "rope_type": "yarn", "rope_theta": 100000.0
        },
        "dflash_config": {
            "num_target_layers": 32,
            "target_layer_ids": [1, 8, 15, 22, 29],
            "block_size": 8, "mask_token_id": 128016,
            "context_input_norm": "none", "shift_label": true,
            "conv_kernel_size": 2, "conv_group_size": 16,
            "selector_rank": 256, "selector_top_k": 16,
            "attention_mode": "mla", "final_logit_softcapping": 30.0
        },
        "layernorm_gating_weight": 2.0,
        "swiglu_limit": 10.0
    })
}

#[test]
fn config_validation_is_strict_and_checks_nested_dflash_settings() {
    let config: DFlashConfig = serde_json::from_value(valid_config()).unwrap();
    config.validate().unwrap();
    let mut wrong = valid_config();
    wrong["dflash_config"]["target_layer_ids"] = json!([1, 8, 15, 22, 30]);
    let config: DFlashConfig = serde_json::from_value(wrong).unwrap();
    assert!(
        config
            .validate()
            .unwrap_err()
            .to_string()
            .contains("nested")
    );
    let mut unknown = valid_config();
    unknown["unexpected"] = json!(true);
    assert!(serde_json::from_value::<DFlashConfig>(unknown).is_err());
}

#[test]
fn digest_validation_accepts_only_the_pinned_bytes() {
    let temp = tempfile::tempdir().unwrap();
    let path = temp.path().join("model.safetensors");
    fs::write(&path, b"draft").unwrap();
    let digest = format!("{:x}", Sha256::digest(b"draft"));
    validate_file_sha256(&path, &digest).unwrap();
    assert!(validate_file_sha256(&path, DFLASH_WEIGHT_SHA256).is_err());
    fs::write(&path, b"changed").unwrap();
    assert!(validate_file_sha256(&path, &digest).is_err());
}

#[test]
fn adaptive_dflash_skips_low_acceptance_bursts_and_probes_again() {
    let mut policy = DFlashAdaptivePolicy::default();
    let mut context = 0;
    for _ in 0..4 {
        assert!(policy.should_draft(context));
        policy.record(context, 7);
        context += 1;
    }
    for _ in 0..4 {
        assert!(!policy.should_draft(context));
        context += 1;
    }
    assert!(policy.should_draft(context));
}

#[test]
fn adaptive_dflash_falls_back_after_a_second_low_acceptance_probe() {
    let mut policy = DFlashAdaptivePolicy::default();
    let mut context = 0;
    for _ in 0..4 {
        assert_eq!(policy.schedule(context), DFlashSchedule::Draft);
        policy.record(context, 7);
        context += 1;
    }
    for _ in 0..4 {
        assert_eq!(policy.schedule(context), DFlashSchedule::Skip);
        context += 1;
    }
    assert_eq!(policy.schedule(context), DFlashSchedule::Draft);
    policy.record(context, 7);
    context += 1;
    assert_eq!(policy.schedule(context), DFlashSchedule::Fallback);
}

#[test]
fn adaptive_dflash_keeps_high_acceptance_blocks_enabled() {
    let mut policy = DFlashAdaptivePolicy::default();
    let mut context = 0;
    for _ in 0..12 {
        assert!(policy.should_draft(context));
        policy.record(context, 7);
        context += 8;
    }
}

#[test]
fn schema_contains_all_165_expected_bf16_tensors() {
    let specs = expected_tensor_specs();
    assert_eq!(specs.len(), DRAFT_TENSOR_COUNT);
    assert_eq!(specs["fc.weight"].1, [2560, 12800]);
    assert_eq!(specs["layers.4.self_attn.kv_b_proj.weight"].1, [8192, 512]);
    assert!(specs.values().all(|(dtype, _)| *dtype == DType::Bf16));
}

#[test]
fn dynamic_convolution_uses_zero_prefix_and_both_taps_per_group() {
    let x = bf16_array(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0], &[2, 4]);
    let delta = bf16_array(&[0.0, 0.0, 0.0, 0.0, 0.5, -0.5, 0.25, -0.25], &[2, 2, 2]);
    let base = bf16_array(
        &[
            1.0, 2.0, 3.0, 4.0, 0.5, 1.0, 1.5, 2.0, -1.0, 1.0, 0.5, -0.5, 2.0, 1.0, 0.0, -1.0,
        ],
        &[2, 2, 4],
    );
    let output = dynamic_convolution(&x, &delta, &base, 0).unwrap();
    assert_eq!(output.shape(), [2, 4]);
    assert_eq!(
        output.to_vec_cast::<f32>().unwrap(),
        [1.0, 4.0, 9.0, 16.0, 8.25, 17.5, 21.25, 35.0]
    );
    let other = dynamic_convolution(&x, &delta, &base, 1).unwrap();
    assert_eq!(
        other.to_vec_cast::<f32>().unwrap(),
        [-1.0, 2.0, 1.5, -2.0, -0.25, 11.5, -0.75, -13.0]
    );
    for side in 0..2 {
        let actual = dynamic_convolution_metal(&x, &delta, &base, side).unwrap();
        let expected = dynamic_convolution_mlx(&x, &delta, &base, side).unwrap();
        assert_eq!(
            actual.to_vec_exact::<bf16>().unwrap(),
            expected.to_vec_exact::<bf16>().unwrap(),
            "Metal convolution differs for side {side}"
        );
    }
}

#[test]
fn attention_softmaxes_over_keys_not_queries_and_preserves_head_values() {
    let length = 16;
    let query = ops::zeros_dtype(&[8, 32, 192], Dtype::Bfloat16).unwrap();
    let keys = ops::zeros_dtype(&[length, 32, 192], Dtype::Bfloat16).unwrap();
    let values = (0..length * 32 * 128)
        .map(|index| bf16::from_f32((index / 128 % 32 + 1) as f32))
        .collect::<Vec<_>>();
    let values = Array::from_slice(&values, &[length, 32, 128]);

    let output = attention_values(&query, &keys, &values).unwrap();

    assert_eq!(output.shape(), [8, 4096]);
    let output = output.to_vec_cast::<f32>().unwrap();
    for token in 0..8 {
        for head in 0..32 {
            let row = &output[(token * 32 + head) * 128..(token * 32 + head + 1) * 128];
            assert!(row.iter().all(|&value| value == (head + 1) as f32));
        }
    }
}

#[test]
fn candidate_selection_matches_sequential_predecessor_successor_reference() {
    let vocab = 20;
    let slots = 7;
    let logits = (0..slots * vocab)
        .map(|index| ((index * 17 + index / vocab * 7) % 41) as f32 * 0.25 - 5.0)
        .collect::<Vec<_>>();
    let hidden = (0..slots * 256)
        .map(|index| ((index * 13) % 19) as f32 * 0.125 - 1.0)
        .collect::<Vec<_>>();
    let predecessor = (0..vocab * 256)
        .map(|index| ((index * 11 + 3) % 17) as f32 * 0.125 - 1.0)
        .collect::<Vec<_>>();
    let successor = (0..vocab * 256)
        .map(|index| ((index * 7 + 5) % 23) as f32 * 0.125 - 1.25)
        .collect::<Vec<_>>();
    let projection = (0..256 * 256)
        .map(|index| if index % 257 == 0 { 0.125 } else { 0.0 })
        .collect::<Vec<_>>();
    let selector = CandidateSelector {
        hidden_projection: Linear::Dense {
            weight: bf16_array(&projection, &[256, 256]),
        },
        predecessor_codebook: bf16_array(&predecessor, &[vocab, 256]),
        successor_codebook: bf16_array(&successor, &[vocab, 256]),
    };

    let actual = select_candidate_path(
        3,
        &bf16_array(&logits, &[slots, vocab]),
        &bf16_array(&hidden, &[slots, 256]),
        &selector,
    )
    .unwrap();

    let round = |value: f32| bf16::from_f32(value).to_f32();
    let mut candidates = Vec::new();
    for slot in 0..slots as usize {
        let mut row = (0..vocab as usize)
            .map(|token| (token as u32, round(logits[slot * vocab as usize + token])))
            .collect::<Vec<_>>();
        row.sort_by(|a, b| b.1.total_cmp(&a.1));
        row.truncate(16);
        candidates.push(row);
    }
    let mut expected = Vec::new();
    let mut chosen = 3_usize;
    for slot in 0..slots as usize {
        let state = (0..256)
            .map(|index| round(hidden[slot * 256 + index]) * 0.125)
            .collect::<Vec<_>>();
        let best = candidates[slot]
            .iter()
            .map(|&(token, logit)| {
                let unary = 30.0 * (logit / 30.0).tanh();
                let edge = (0..256).fold(0.0, |sum, index| {
                    let p = round(predecessor[chosen * 256 + index] * state[index]);
                    let s = round(successor[token as usize * 256 + index]);
                    sum + p * s
                });
                (token, unary + edge)
            })
            .max_by(|a, b| a.1.total_cmp(&b.1))
            .unwrap();
        expected.push(best.0);
        chosen = best.0 as usize;
    }
    assert_eq!(actual, expected);
}

fn compare_prefill_array(label: &str, actual: &Array, expected: &Array) {
    assert_eq!(actual.shape(), expected.shape(), "{label} shape");
    assert_eq!(actual.dtype(), expected.dtype(), "{label} dtype");
    match actual.dtype() {
        Dtype::Bfloat16 => {
            let actual = actual.to_vec_exact::<bf16>().unwrap();
            let expected = expected.to_vec_exact::<bf16>().unwrap();
            assert_eq!(actual.len(), expected.len(), "{label} length");
            if let Some(index) = actual
                .iter()
                .zip(&expected)
                .position(|(actual, expected)| actual.to_bits() != expected.to_bits())
            {
                panic!(
                    "{label} differs at element {index}: {:?} vs {:?}",
                    actual[index], expected[index]
                );
            }
        }
        Dtype::Float32 => {
            let actual = actual.to_vec_exact::<f32>().unwrap();
            let expected = expected.to_vec_exact::<f32>().unwrap();
            assert_eq!(actual.len(), expected.len(), "{label} length");
            if let Some(index) = actual
                .iter()
                .zip(&expected)
                .position(|(actual, expected)| actual.to_bits() != expected.to_bits())
            {
                panic!(
                    "{label} differs at element {index}: {:?} vs {:?}",
                    actual[index], expected[index]
                );
            }
        }
        Dtype::Uint32 => {
            let actual = actual.to_vec_exact::<u32>().unwrap();
            let expected = expected.to_vec_exact::<u32>().unwrap();
            assert_eq!(actual.len(), expected.len(), "{label} length");
            if let Some(index) = actual
                .iter()
                .zip(&expected)
                .position(|(actual, expected)| actual != expected)
            {
                panic!(
                    "{label} differs at element {index}: {} vs {}",
                    actual[index], expected[index]
                );
            }
        }
        dtype => panic!("unsupported prefill state dtype {dtype:?} in {label}"),
    }
}

fn assert_prefill_state_matches(
    label: &str,
    actual_logits: Option<&Array>,
    actual: &crate::engine::GenerationState,
    expected_logits: Option<&Array>,
    expected: &crate::engine::GenerationState,
) {
    assert_eq!(actual.position(), expected.position(), "{label} position");
    match (actual_logits, expected_logits) {
        (Some(actual), Some(expected)) => {
            compare_prefill_array(&format!("{label} logits"), actual, expected)
        }
        (None, None) => {}
        _ => panic!("{label} logits presence mismatch"),
    }
    assert_eq!(
        actual.layers().len(),
        expected.layers().len(),
        "{label} layer count"
    );
    for (index, (actual, expected)) in actual.layers().iter().zip(expected.layers()).enumerate() {
        match (actual, expected) {
            (
                crate::engine::LayerState::GatedDeltaNet(actual),
                crate::engine::LayerState::GatedDeltaNet(expected),
            ) => {
                compare_prefill_array(
                    &format!("{label} GDN layer {index} convolution"),
                    &actual.convolution_history,
                    &expected.convolution_history,
                );
                compare_prefill_array(
                    &format!("{label} GDN layer {index} recurrent"),
                    &actual.recurrent_state,
                    &expected.recurrent_state,
                );
            }
            (crate::engine::LayerState::Mla(actual), crate::engine::LayerState::Mla(expected)) => {
                for (name, actual, expected) in [
                    ("keys", &actual.keys, &expected.keys),
                    ("values", &actual.values, &expected.values),
                    ("index keys", &actual.index_keys, &expected.index_keys),
                ] {
                    compare_prefill_array(
                        &format!("{label} MLA layer {index} {name}"),
                        actual,
                        expected,
                    );
                }
                match (
                    &actual.last_selected_indices,
                    &expected.last_selected_indices,
                ) {
                    (Some(actual), Some(expected)) => compare_prefill_array(
                        &format!("{label} MLA layer {index} selected indices"),
                        actual,
                        expected,
                    ),
                    (None, None) => {}
                    _ => panic!("{label} MLA layer {index} selected-index presence mismatch"),
                }
            }
            _ => panic!("{label} layer {index} state kind mismatch"),
        }
    }
}

#[test]
fn real_greedy_dflash_and_async_prefill_match_established_outputs_and_state() {
    let _guard = crate::test_support::lock_real_model();

    use crate::{
        bench::deterministic_prompt, engine::GigaChat4, speculation::SpeculationMode,
        tokenizer::LocalTokenizer,
    };

    let root = crate::test_support::real_model_root();
    // The real-model lock serializes this environment-controlled fixture.
    unsafe { std::env::set_var("GIGA_DFLASH_KV_CACHE", "absorbed") };
    let model = GigaChat4::load_with_speculation(
        &root,
        crate::moe::MoeBackend::GatherQmm,
        SpeculationMode::DFlash,
    )
    .unwrap_or_else(|error| {
        panic!(
            "local DFlash fixture at {} is required: {error}",
            root.display()
        )
    });
    unsafe { std::env::remove_var("GIGA_DFLASH_KV_CACHE") };
    let prompt = [
        1, 12319, 128000, 128001, 895, 128000, 37612, 342, 262, 80938, 3712, 16, 128001, 558,
        24039, 128000, 128014, 128015, 127825,
    ];
    let ordinary = model
        .generate_with_speculation(&prompt, 64, u32::MAX, 1024, SpeculationMode::Off)
        .unwrap();
    let dflash = model
        .generate_with_speculation(&prompt, 64, u32::MAX, 1024, SpeculationMode::DFlash)
        .unwrap();
    // The real-model lock serializes this environment-controlled fixture.
    unsafe { std::env::set_var("GIGA_DFLASH_KV_CACHE", "on") };
    let cached_dflash = model
        .generate_with_speculation(&prompt, 64, u32::MAX, 1024, SpeculationMode::DFlash)
        .unwrap();
    unsafe {
        std::env::remove_var("GIGA_DFLASH_KV_CACHE");
        std::env::set_var("GIGA_DFLASH_CONV", "metal");
    }
    let metal_dflash = model
        .generate_with_speculation(&prompt, 64, u32::MAX, 1024, SpeculationMode::DFlash)
        .unwrap();
    unsafe { std::env::remove_var("GIGA_DFLASH_CONV") };
    let expected_prefix = [9375, 10383, 2356, 3712, 783, 21900, 16];
    let tokenizer = LocalTokenizer::load(model.package()).unwrap();
    for result in [&ordinary, &dflash, &cached_dflash, &metal_dflash] {
        assert_eq!(result.output_ids[..7], expected_prefix);
        assert_eq!(
            tokenizer.decode(&result.output_ids[..7]).unwrap(),
            "Столица России — Москва."
        );
        let bytes = result
            .output_ids
            .iter()
            .flat_map(|token| token.to_le_bytes())
            .collect::<Vec<_>>();
        assert_eq!(
            format!("{:x}", Sha256::digest(&bytes)),
            "dd322fb8503d986c15c7636d6e4cb7d977f2fd341855401887b4d6d8c7fa091d"
        );
        assert_eq!(result.output_ids.len(), 64);
    }
    assert!(ordinary.speculation.is_none());
    let dflash_telemetry = dflash.speculation.as_ref().unwrap();
    let cached_telemetry = cached_dflash.speculation.as_ref().unwrap();
    assert_eq!(cached_telemetry.blocks, dflash_telemetry.blocks);
    assert_eq!(
        cached_telemetry.proposed_tokens,
        dflash_telemetry.proposed_tokens
    );
    assert_eq!(
        cached_telemetry.accepted_tokens,
        dflash_telemetry.accepted_tokens
    );
    let metal_telemetry = metal_dflash.speculation.as_ref().unwrap();
    assert_eq!(metal_telemetry.blocks, dflash_telemetry.blocks);
    assert_eq!(
        metal_telemetry.proposed_tokens,
        dflash_telemetry.proposed_tokens
    );
    assert_eq!(
        metal_telemetry.accepted_tokens,
        dflash_telemetry.accepted_tokens
    );
    assert!(
        model
            .generate_with_speculation(&prompt, 1, u32::MAX, 1024, SpeculationMode::NextN)
            .unwrap_err()
            .to_string()
            .contains("NextN weights are not loaded")
    );

    let prompt = deterministic_prompt(2048, 0);
    let mut reference_state = model.initial_state().unwrap();
    let reference_logits = model
        .prefill_with_chunk_size_and_async(&prompt, &mut reference_state, 2048, false)
        .unwrap();
    for chunk_size in [512, 1024] {
        let mut synchronous_state = model.initial_state().unwrap();
        let synchronous_logits = model
            .prefill_with_chunk_size_and_async(&prompt, &mut synchronous_state, chunk_size, false)
            .unwrap();
        let mut actual_state = model.initial_state().unwrap();
        let actual_logits = model
            .prefill_with_chunk_size_and_async(&prompt, &mut actual_state, chunk_size, true)
            .unwrap();
        assert_eq!(actual_state.position(), 2048);
        assert_prefill_state_matches(
            &format!("asynchronous 2K state/logits at chunk size {chunk_size}"),
            Some(&actual_logits),
            &actual_state,
            Some(&synchronous_logits),
            &synchronous_state,
        );
        let actual_token = ops::indexing::argmax(&actual_logits, None)
            .unwrap()
            .item_exact::<u32>();
        let reference_token = ops::indexing::argmax(&reference_logits, None)
            .unwrap()
            .item_exact::<u32>();
        assert_eq!(
            actual_token, reference_token,
            "2K greedy output differs from the single-chunk result at chunk size {chunk_size}"
        );
    }

    let sparse_prompt = deterministic_prompt(2049, 0);
    let mut sparse_synchronous_state = model.initial_state().unwrap();
    let sparse_synchronous_logits = model
        .prefill_with_chunk_size_and_async(
            &sparse_prompt,
            &mut sparse_synchronous_state,
            1024,
            false,
        )
        .unwrap();
    let mut sparse_async_state = model.initial_state().unwrap();
    let sparse_async_logits = model
        .prefill_with_chunk_size_and_async(&sparse_prompt, &mut sparse_async_state, 1024, true)
        .unwrap();
    assert_prefill_state_matches(
        "asynchronous 2049-token sparse output/state",
        Some(&sparse_async_logits),
        &sparse_async_state,
        Some(&sparse_synchronous_logits),
        &sparse_synchronous_state,
    );

    let ordinary_sparse = model
        .generate_with_speculation(&sparse_prompt, 8, u32::MAX, 1024, SpeculationMode::Off)
        .unwrap();
    unsafe { std::env::set_var("GIGA_DFLASH_KV_CACHE", "window") };
    let window_sparse = model
        .generate_with_speculation(&sparse_prompt, 8, u32::MAX, 1024, SpeculationMode::DFlash)
        .unwrap();
    unsafe { std::env::remove_var("GIGA_DFLASH_KV_CACHE") };
    assert_eq!(window_sparse.output_ids, ordinary_sparse.output_ids);
    unsafe { std::env::set_var("GIGA_DFLASH_KV_CACHE", "latent") };
    let latent_sparse = model
        .generate_with_speculation(&sparse_prompt, 8, u32::MAX, 1024, SpeculationMode::DFlash)
        .unwrap();
    unsafe { std::env::set_var("GIGA_DFLASH_KV_CACHE", "absorbed") };
    let absorbed_sparse = model
        .generate_with_speculation(&sparse_prompt, 8, u32::MAX, 1024, SpeculationMode::DFlash)
        .unwrap();
    unsafe { std::env::remove_var("GIGA_DFLASH_KV_CACHE") };
    assert_eq!(latent_sparse.output_ids, ordinary_sparse.output_ids);
    assert_eq!(absorbed_sparse.output_ids, ordinary_sparse.output_ids);
    let actual = latent_sparse.speculation.as_ref().unwrap();
    let expected = window_sparse.speculation.as_ref().unwrap();
    assert_eq!(actual.blocks, expected.blocks);
    assert_eq!(actual.proposed_tokens, expected.proposed_tokens);
    assert_eq!(actual.accepted_tokens, expected.accepted_tokens);

    let mut invalid_prompt = prompt[..1025].to_vec();
    invalid_prompt[1024] = crate::engine::VOCAB_SIZE;
    let mut failed_state = model.initial_state().unwrap();
    let error = model
        .prefill_with_chunk_size_and_async(&invalid_prompt, &mut failed_state, 1024, true)
        .unwrap_err();
    assert!(error.to_string().contains("outside vocabulary"), "{error}");
    assert_eq!(failed_state.position(), 1024);
    let mut prefix_state = model.initial_state().unwrap();
    let _prefix_logits = model
        .prefill_with_chunk_size_and_async(&prompt[..1024], &mut prefix_state, 1024, false)
        .unwrap();
    assert_prefill_state_matches(
        "failed async prefill preserved prefix state",
        None,
        &failed_state,
        None,
        &prefix_state,
    );
}

#[test]
fn candidate_selection_rejects_nonfinite_logits() {
    let vocab = 20;
    let selector = CandidateSelector {
        hidden_projection: Linear::Dense {
            weight: bf16_array(&vec![0.0; 256 * 256], &[256, 256]),
        },
        predecessor_codebook: bf16_array(&vec![0.0; vocab as usize * 256], &[vocab, 256]),
        successor_codebook: bf16_array(&vec![0.0; vocab as usize * 256], &[vocab, 256]),
    };
    let mut logits = vec![0.0; 7 * vocab as usize];
    logits[37] = f32::NAN;
    let error = select_candidate_path(
        0,
        &bf16_array(&logits, &[7, vocab]),
        &bf16_array(&vec![0.0; 7 * 256], &[7, 256]),
        &selector,
    )
    .unwrap_err();
    assert!(error.to_string().contains("non-finite"));
}
