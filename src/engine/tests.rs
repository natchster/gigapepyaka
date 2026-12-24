use half::bf16;
use mlx_rs::Dtype;

use super::*;
use crate::test_support::bf16_array;
use crate::{gdn::GatedDeltaNetShape, mla::MlaConfig};

#[test]
fn speculation_validation_reports_missing_draft_weights() {
    use super::generate::validate_speculation_weights;
    for speculation in [
        SpeculationMode::Off,
        SpeculationMode::NextN,
        SpeculationMode::DFlash,
    ] {
        assert!(validate_speculation_weights(speculation, true, true).is_ok());
    }
    assert!(validate_speculation_weights(SpeculationMode::Off, false, false).is_ok());
    assert!(
        validate_speculation_weights(SpeculationMode::NextN, false, true)
            .unwrap_err()
            .to_string()
            .contains("NextN weights are not loaded")
    );
    assert!(
        validate_speculation_weights(SpeculationMode::DFlash, true, false)
            .unwrap_err()
            .to_string()
            .contains("DFlash weights are not loaded")
    );
}

#[test]
fn greedy_joint_evaluation_selects_argmax_and_rejects_nonfinite_logits() {
    let logits = Array::from_slice(&[0.5_f32, 3.0, -1.0, 2.0], &[4]);
    assert_eq!(greedy(&logits).unwrap(), 1);
    for value in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let logits = Array::from_slice(&[0.5_f32, value, -1.0], &[3]);
        assert!(greedy(&logits).is_err(), "accepted {value}");
    }
}

#[test]
fn greedy_candidate_sentinel_and_index_reads() {
    let sentinel = GreedyCandidate {
        valid: None,
        token: Array::from_slice(&[u32::MAX], &[1]),
    };
    assert_eq!(
        sentinel.read().unwrap_err().to_string(),
        "non-finite logits"
    );
    let candidate = GreedyCandidate {
        valid: None,
        token: Array::from_slice(&[7_u32], &[1]),
    };
    assert_eq!(candidate.read().unwrap(), 7);
}

#[test]
fn uncapped_greedy_matches_monotonic_soft_cap_including_infinities_and_ties() {
    for values in [
        vec![-2.0, -2.0, 1.0, 0.0],
        vec![f32::NEG_INFINITY, -1000.0, 30.0, f32::INFINITY],
        vec![1000.0, 30.0, 1000.0, -30.0],
    ] {
        let logits = Array::from_slice(&values, &[values.len() as i32]);
        let expected = greedy(&soft_cap_logits(&logits).unwrap()).unwrap();
        assert_eq!(greedy_uncapped(&logits).unwrap(), expected);
    }
    let logits = Array::from_slice(&[0.0_f32, f32::NAN, 1.0], &[3]);
    assert!(greedy_uncapped(&logits).is_err());
}

#[test]
fn weight_mapping_distinguishes_dense_q8_and_norm_projections() {
    let mut arrays = BTreeMap::new();
    arrays.insert(
        "dense.weight".to_owned(),
        bf16_array(&[1.0, 2.0, 3.0, 4.0], &[2, 2]),
    );
    arrays.insert(
        "q8.weight".to_owned(),
        Array::from_slice(&[0_u32; 4], &[2, 2]),
    );
    arrays.insert("q8.scales".to_owned(), bf16_array(&[1.0; 4], &[2, 2]));
    arrays.insert("q8.biases".to_owned(), bf16_array(&[0.0; 4], &[2, 2]));
    arrays.insert("norm.weight".to_owned(), bf16_array(&[1.0; 2], &[2]));
    for (prefix, suffix) in [
        ("norm.gate_up_projection", "weight"),
        ("norm.gate_down_projection", "weight"),
    ] {
        arrays.insert(format!("{prefix}.{suffix}"), bf16_array(&[0.0; 4], &[2, 2]));
    }
    let mut weights = WeightMap {
        arrays,
        quantization_bits: 8,
    };

    assert!(matches!(
        weights.linear("dense").unwrap(),
        Linear::Dense { .. }
    ));
    assert!(matches!(
        weights.linear("q8").unwrap(),
        Linear::Affine { .. }
    ));
    let norm = weights.gated_norm("norm").unwrap();
    assert_eq!(norm.weight.shape(), [2]);
    assert!(weights.linear("missing").is_err());
}

#[test]
fn layer_schedule_has_three_gdn_layers_per_mla_layer() {
    let kinds = (0..NUM_LAYERS).map(attention_kind).collect::<Vec<_>>();
    assert_eq!(
        kinds
            .iter()
            .filter(|&&kind| kind == AttentionKind::GatedDeltaNet)
            .count(),
        24
    );
    assert_eq!(
        kinds
            .iter()
            .enumerate()
            .filter_map(|(index, &kind)| (kind == AttentionKind::Mla).then_some(index))
            .collect::<Vec<_>>(),
        [3, 7, 11, 15, 19, 23, 27, 31]
    );
    assert!((0..NUM_LAYERS).any(has_dense_feedforward));
    assert_eq!(
        (0..NUM_LAYERS)
            .filter(|&layer| has_dense_feedforward(layer))
            .collect::<Vec<_>>(),
        [0]
    );
}

fn test_generation_state() -> GenerationState {
    let gdn = GatedDeltaNetShape::new(2, 1, 2, 2);
    let mla = MlaConfig {
        hidden_size: 2,
        q_lora_rank: 2,
        kv_lora_rank: 2,
        num_heads: 1,
        qk_nope_head_dim: 2,
        qk_rope_head_dim: 2,
        v_head_dim: 2,
        index_num_heads: 1,
        index_head_dim: 2,
        index_rope_head_dim: 2,
        index_topk: 2,
    };
    let layers = (0..NUM_LAYERS)
        .map(|index| match attention_kind(index) {
            AttentionKind::GatedDeltaNet => {
                LayerState::GatedDeltaNet(GatedDeltaNetState::zeros(&gdn).unwrap())
            }
            AttentionKind::Mla => LayerState::Mla(MlaState::new(&mla).unwrap()),
        })
        .collect::<Vec<_>>();
    GenerationState::new(layers)
}

fn prefix_snapshot(prefix: &[u32]) -> PrefixSnapshot {
    PrefixSnapshot {
        prefix: prefix.to_vec(),
        state: GenerationState {
            layers: Vec::new(),
            position: prefix.len(),
        },
        final_hidden: Array::from_slice(&[0.0_f32], &[1]),
    }
}

#[test]
fn prefix_cache_selects_exact_or_aligned_deepest_prefix_and_bounds_lru() {
    let mut cache = PrefixCache::default();
    for prefix in [&[1_u32][..], &[1, 2][..], &[1, 2, 3][..], &[4][..]] {
        cache.insert(prefix_snapshot(prefix));
    }
    let exact = cache.take(&[1, 2, 3], 2).unwrap();
    assert_eq!(exact.prefix, [1, 2, 3]);
    assert_eq!(exact.state.position, 3);
    let aligned = cache.take(&[1, 2, 3, 4], 2).unwrap();
    assert_eq!(aligned.prefix, [1, 2]);
    assert!(cache.take(&[9], 1).is_none());
    cache.insert(prefix_snapshot(&[5]));
    assert_eq!(cache.entries.len(), 4);
}

#[test]
fn generation_state_preserves_layer_types_and_position() {
    let mut state = test_generation_state();

    assert_eq!(state.position(), 0);
    assert_eq!(state.layers().len(), NUM_LAYERS);
    for (index, layer) in state.layers().iter().enumerate() {
        assert_eq!(layer.kind(), attention_kind(index));
        if let LayerState::Mla(mla) = layer {
            assert_eq!(mla.len(), 0);
        }
    }
    state.position = 7;
    assert_eq!(state.position(), 7);
}

fn compare_array_bits(label: &str, actual: &Array, expected: &Array) {
    assert_eq!(actual.shape(), expected.shape(), "{label} shape");
    assert_eq!(actual.dtype(), expected.dtype(), "{label} dtype");
    match actual.dtype() {
        Dtype::Bfloat16 => assert_eq!(
            actual.to_vec_exact::<bf16>().unwrap(),
            expected.to_vec_exact::<bf16>().unwrap(),
            "{label}"
        ),
        Dtype::Float32 => assert_eq!(
            actual.to_vec_exact::<f32>().unwrap(),
            expected.to_vec_exact::<f32>().unwrap(),
            "{label}"
        ),
        Dtype::Uint32 => assert_eq!(
            actual.to_vec_exact::<u32>().unwrap(),
            expected.to_vec_exact::<u32>().unwrap(),
            "{label}"
        ),
        dtype => panic!("unsupported test dtype {dtype:?} for {label}"),
    }
}

fn compare_generation_states(actual: &GenerationState, expected: &GenerationState) {
    assert_eq!(actual.position, expected.position);
    for (layer, (actual, expected)) in actual.layers.iter().zip(&expected.layers).enumerate() {
        match (actual, expected) {
            (LayerState::GatedDeltaNet(actual), LayerState::GatedDeltaNet(expected)) => {
                compare_array_bits(
                    &format!("GDN convolution layer {layer}"),
                    &actual.convolution_history,
                    &expected.convolution_history,
                );
                compare_array_bits(
                    &format!("GDN recurrence layer {layer}"),
                    &actual.recurrent_state,
                    &expected.recurrent_state,
                );
            }
            (LayerState::Mla(actual), LayerState::Mla(expected)) => {
                for (name, actual, expected) in [
                    ("keys", &actual.keys, &expected.keys),
                    ("values", &actual.values, &expected.values),
                    ("index keys", &actual.index_keys, &expected.index_keys),
                ] {
                    compare_array_bits(&format!("MLA {name} layer {layer}"), actual, expected);
                }
                assert_eq!(actual.last_attention_mode, expected.last_attention_mode);
                match (
                    &actual.last_selected_indices,
                    &expected.last_selected_indices,
                ) {
                    (Some(actual), Some(expected)) => compare_array_bits(
                        &format!("MLA selection layer {layer}"),
                        actual,
                        expected,
                    ),
                    (None, None) => {}
                    _ => panic!("MLA selection presence differs at layer {layer}"),
                }
            }
            _ => panic!("state kind differs at layer {layer}"),
        }
    }
}

fn compare_bf16_within(label: &str, actual: &Array, expected: &Array, max_abs: f32) {
    assert_eq!(actual.shape(), expected.shape(), "{label} shape");
    let actual = actual.to_vec_exact::<bf16>().unwrap();
    let expected = expected.to_vec_exact::<bf16>().unwrap();
    let mut observed_abs = 0.0_f32;
    let mut observed_scaled = 0.0_f32;
    for (actual, expected) in actual.iter().zip(&expected) {
        let difference = (actual.to_f32() - expected.to_f32()).abs();
        observed_abs = observed_abs.max(difference);
        observed_scaled = observed_scaled.max(difference / (1.0 + expected.to_f32().abs()));
    }
    assert!(observed_abs <= max_abs, "{label}: {observed_abs} absolute");
    eprintln!("{label}: max {observed_abs} absolute, {observed_scaled} scaled");
}

pub(crate) fn verify_final_moe_row_pruning(model: &GigaChat4) {
    let tokens = crate::bench::deterministic_prompt(128, 0);
    let mut expected_state = model.initial_state().unwrap();
    let mut actual_state = model.initial_state().unwrap();
    let (expected, expected_features) = model
        .forward_hidden_chunk(&tokens, &mut expected_state, false, tokens.len(), false)
        .unwrap();
    let (actual, actual_features) = model
        .forward_hidden_chunk(&tokens, &mut actual_state, false, tokens.len(), true)
        .unwrap();
    assert!(expected_features.is_empty() && actual_features.is_empty());
    assert_eq!(actual.shape(), [1, HIDDEN_SIZE]);
    compare_bf16_within(
        "final hidden",
        &actual,
        &expected.try_index((127.., ..)).unwrap(),
        0.125,
    );
    let actual_logits = model.output_logits(&actual.try_index(0).unwrap()).unwrap();
    let expected_logits = model
        .output_logits(&expected.try_index(127).unwrap())
        .unwrap();
    assert_eq!(
        greedy(&actual_logits).unwrap(),
        greedy(&expected_logits).unwrap()
    );
    compare_generation_states(&actual_state, &expected_state);
}

#[test]
fn joint_weight_evaluation_is_the_default_with_explicit_fallbacks() {
    for value in [None, Some("joint")] {
        assert!(joint_weight_eval_value(value));
    }
    for value in [Some("on"), Some("off"), Some("4"), Some("invalid")] {
        assert!(!joint_weight_eval_value(value));
    }
}

#[test]
fn wired_limit_defaults_cover_large_high_bit_checkpoints_and_allow_off() {
    const GIB: u64 = 1 << 30;
    assert_eq!(
        auto_wired_limit_bytes(8, 40 * GIB),
        Some(DEFAULT_WIRED_LIMIT_BYTES)
    );
    assert_eq!(auto_wired_limit_bytes(6, 30 * GIB), None);
    assert_eq!(auto_wired_limit_bytes(4, 40 * GIB), None);
    assert_eq!(auto_wired_limit_bytes(8, 23 * GIB), None);
    let off = std::ffi::OsStr::new("OFF");
    let gib48 = std::ffi::OsStr::new("48");
    assert_eq!(
        parse_wired_limit_override(None).unwrap(),
        WiredLimitOverride::Auto
    );
    assert_eq!(
        parse_wired_limit_override(Some(off)).unwrap(),
        WiredLimitOverride::Off
    );
    assert_eq!(
        parse_wired_limit_override(Some(gib48)).unwrap(),
        WiredLimitOverride::Explicit(48 * GIB as usize)
    );
    for bad in ["0", "-1", "NaN", "inf", "abc"] {
        assert!(
            parse_wired_limit_override(Some(std::ffi::OsStr::new(bad))).is_err(),
            "accepted {bad}"
        );
    }
}

#[test]
fn decode_pipeline_defaults_to_cold_only() {
    assert!(pipelined_prefill_decode_enabled(false));
    assert!(!pipelined_prefill_decode_enabled(true));
}

#[test]
fn layer_pipeline_is_limited_to_unprofiled_cold_single_chunk_19() {
    assert!(layer_prefill_pipeline_allowed(
        false, 19, 19, false, false, false
    ));
    for args in [
        (true, 19, 19, false, false, false),
        (false, 18, 19, false, false, false),
        (false, 20, 20, false, false, false),
        (false, 19, 19, true, false, false),
        (false, 19, 19, false, true, false),
        (false, 19, 19, false, false, true),
    ] {
        assert!(!layer_prefill_pipeline_allowed(
            args.0, args.1, args.2, args.3, args.4, args.5
        ));
    }
}

#[test]
fn prefill_chunk_ranges_cover_partitions_without_gaps_or_overlap() {
    let single_range = |range: std::ops::Range<usize>| vec![range];
    for (tokens, size, expected) in [
        (1, 1, single_range(0..1)),
        (7, 3, vec![0..3, 3..6, 6..7]),
        (8, 4, vec![0..4, 4..8]),
        (8, 256, single_range(0..8)),
        (0, 32, vec![]),
    ] {
        let ranges = chunk_ranges(tokens, size).unwrap().collect::<Vec<_>>();
        assert_eq!(ranges, expected, "tokens={tokens}, chunk_size={size}");
    }
    assert_eq!(
        chunk_ranges(128, 1).unwrap().count(),
        128,
        "one-token chunks must cover the entire prompt"
    );
    assert_eq!(
        chunk_ranges(128, 32).unwrap().collect::<Vec<_>>(),
        vec![0..32, 32..64, 64..96, 96..128]
    );
    assert_eq!(
        chunk_ranges(2048, 512).unwrap().collect::<Vec<_>>(),
        vec![0..512, 512..1024, 1024..1536, 1536..2048]
    );
    assert_eq!(
        chunk_ranges(2048, 1024).unwrap().collect::<Vec<_>>(),
        vec![0..1024, 1024..2048]
    );
    assert!(chunk_ranges(1, 0).is_err());
    assert_eq!(automatic_prefill_chunk_size(2048, false), 2048);
    assert_eq!(automatic_prefill_chunk_size(2048, true), 2048);
    for tokens in [1, 19, 128, 512, 1024, 2047, 2049] {
        assert_eq!(
            automatic_prefill_chunk_size(tokens, false),
            DEFAULT_PREFILL_CHUNK_SIZE
        );
        assert_eq!(
            automatic_prefill_chunk_size(tokens, true),
            DEFAULT_PREFILL_CHUNK_SIZE
        );
    }
}

#[test]
fn state_layout_validation_rejects_missing_mismatched_and_misaligned_layers() {
    let state = test_generation_state();
    assert!(
        validate_state_layout((0..NUM_LAYERS).map(attention_kind), &state).is_ok(),
        "the standard layer layout must be accepted"
    );

    let mut missing = test_generation_state();
    missing.layers.pop();
    let error = validate_state_layout((0..NUM_LAYERS).map(attention_kind), &missing)
        .unwrap_err()
        .to_string();
    assert!(error.contains("generation state has 31 layers"), "{error}");

    let mut mismatched = test_generation_state();
    mismatched.layers.swap(0, 3);
    let error = validate_state_layout((0..NUM_LAYERS).map(attention_kind), &mismatched)
        .unwrap_err()
        .to_string();
    assert!(error.contains("state types do not match"), "{error}");

    let mut misaligned = test_generation_state();
    misaligned.position = 1;
    let error = validate_state_layout((0..NUM_LAYERS).map(attention_kind), &misaligned)
        .unwrap_err()
        .to_string();
    assert!(error.contains("MLA history length"), "{error}");
}

pub(crate) fn verify_nextn_pair_verification(model: &GigaChat4) {
    let prompt = crate::test_support::REAL_PROMPT;
    // The real-model lock serializes these environment-controlled checks.
    let sequential = {
        let _verify = crate::test_support::EnvVarGuard::remove("GIGA_NEXTN_VERIFY");
        model
            .generate_with_speculation(&prompt, 64, u32::MAX, 1024, SpeculationMode::NextN)
            .unwrap()
    };
    let paired = {
        let _verify = crate::test_support::EnvVarGuard::set("GIGA_NEXTN_VERIFY", "pair");
        let _m2 = crate::test_support::EnvVarGuard::set("GIGA_MOE_M2", "on");
        let paired = model
            .generate_with_speculation(&prompt, 64, u32::MAX, 1024, SpeculationMode::NextN)
            .unwrap();
        assert_eq!(paired.output_ids, sequential.output_ids);
        assert_eq!(
            crate::test_support::token_ids_sha256(&paired.output_ids),
            crate::test_support::REAL_FIXED64_SHA256
        );
        let anchor = paired.output_ids[0];
        let mut base_state = model.initial_state().unwrap();
        let (_, initial_hidden) = model
            .prefill_internal(&prompt, &mut base_state, 1024, None)
            .unwrap();
        let mut draft_state = NextNState::new().unwrap();
        let draft_logits = model
            .nextn
            .as_ref()
            .unwrap()
            .forward(anchor, &initial_hidden, &mut draft_state)
            .unwrap();
        let proposal = greedy_candidate(&draft_logits, true)
            .unwrap()
            .read()
            .unwrap();
        let mut paired_state = base_state.clone();
        let (anchor_hidden, proposal_hidden, anchor_state) = model
            .forward_hidden_pair(anchor, proposal, &mut paired_state)
            .unwrap();
        let mut sequential_state = base_state;
        let expected_anchor_hidden = model
            .forward_hidden_token(anchor, &mut sequential_state)
            .unwrap();
        let expected_anchor_state = sequential_state.clone();
        let expected_proposal_hidden = model
            .forward_hidden_token(proposal, &mut sequential_state)
            .unwrap();
        compare_array_bits(
            "paired anchor hidden",
            &anchor_hidden,
            &expected_anchor_hidden,
        );
        compare_array_bits(
            "paired proposal hidden",
            &proposal_hidden,
            &expected_proposal_hidden,
        );
        compare_generation_states(&anchor_state, &expected_anchor_state);
        compare_generation_states(&paired_state, &sequential_state);
        paired
    };

    let sequential = sequential.speculation.unwrap();
    let paired = paired.speculation.unwrap();
    assert_eq!(paired.blocks, sequential.blocks);
    assert_eq!(paired.proposed_tokens, sequential.proposed_tokens);
    assert_eq!(paired.accepted_tokens, sequential.accepted_tokens);
    assert_eq!(paired.verified_positions, 82);
}
