use mlx_rs as _;

// Cache a per-call-site boolean or numeric value parsed from an environment variable.
macro_rules! cached_env {
    ($ty:ty, $name:literal, $parse:expr) => {{
        static CACHE: std::sync::OnceLock<$ty> = std::sync::OnceLock::new();
        *CACHE.get_or_init(|| ($parse)(std::env::var($name).ok().as_deref()))
    }};
}
pub(crate) use cached_env;

pub mod batch;
pub mod bench;
pub mod dflash;
pub mod doctor;
pub mod engine;
pub mod gdn;
pub mod mla;
pub mod model;
pub mod moe;
pub mod ops;
pub mod resources;
pub mod serve;
pub mod speculation;
pub mod tokenizer;
pub mod weights;

#[cfg(test)]
pub(crate) mod test_support {
    use std::path::PathBuf;

    use half::bf16;
    use mlx_rs::{Array, Dtype};

    use crate::engine::{GenerationState, GigaChat4, LayerState};
    use crate::ops::Linear;

    pub static REAL_MODEL_TEST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

    pub(crate) fn lock_real_model() -> std::sync::MutexGuard<'static, ()> {
        // Recover from a panicking fixture so remaining serialized tests still run.
        REAL_MODEL_TEST_LOCK
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    pub(crate) fn real_model_root() -> PathBuf {
        std::env::var_os("GIGACHAT_MODEL_DIR")
            .map(PathBuf::from)
            .unwrap_or_else(|| {
                PathBuf::from(env!("HOME")).join(".lmstudio/models/lesa80/GigaChat4-37B-A4B-MLX-Q8")
            })
    }

    pub(crate) fn round_bf16(value: f32) -> f32 {
        bf16::from_f32(value).to_f32()
    }

    pub(crate) fn bf16_array(values: &[f32], shape: &[i32]) -> Array {
        let values = values
            .iter()
            .copied()
            .map(bf16::from_f32)
            .collect::<Vec<_>>();
        Array::from_slice(&values, shape)
    }

    pub(crate) fn dense(weights: &[f32], shape: &[i32]) -> Linear {
        Linear::Dense {
            weight: bf16_array(weights, shape),
        }
    }

    trait ExactBits: Copy {
        const HEX_WIDTH: usize;
        fn bits(self) -> u32;
        fn is_nonfinite(self) -> bool;
        fn distance(self, other: Self) -> f32;
    }

    impl ExactBits for bf16 {
        const HEX_WIDTH: usize = 6;

        fn bits(self) -> u32 {
            u32::from(self.to_bits())
        }

        fn is_nonfinite(self) -> bool {
            (self.to_bits() & 0x7fff) >= 0x7f80
        }

        fn distance(self, other: Self) -> f32 {
            (self.to_f32() - other.to_f32()).abs()
        }
    }

    impl ExactBits for f32 {
        const HEX_WIDTH: usize = 10;

        fn bits(self) -> u32 {
            self.to_bits()
        }

        fn is_nonfinite(self) -> bool {
            (self.to_bits() & 0x7fff_ffff) >= 0x7f80_0000
        }

        fn distance(self, other: Self) -> f32 {
            (self - other).abs()
        }
    }

    fn assert_exact_eq_bits<T: ExactBits + mlx_rs::ArrayElement>(
        label: &str,
        actual: &Array,
        expected: &Array,
    ) {
        let actual = actual.contiguous().unwrap();
        let expected = expected.contiguous().unwrap();
        let actual = actual.try_as_slice::<T>().unwrap();
        let expected = expected.try_as_slice::<T>().unwrap();
        let mut differing_bits = 0_u32;
        let mut nonfinite = false;
        for (&actual, &expected) in actual.iter().zip(expected) {
            differing_bits |= actual.bits() ^ expected.bits();
            nonfinite |= actual.is_nonfinite();
        }
        assert!(!nonfinite, "{label} contains non-finite values");
        if differing_bits != 0 {
            let mut different = 0_usize;
            let mut nonfinite = false;
            let mut first = None;
            let mut max_abs = 0.0_f32;
            for (index, (&actual, &expected)) in actual.iter().zip(expected).enumerate() {
                let actual_bits = actual.bits();
                let expected_bits = expected.bits();
                if actual_bits != expected_bits {
                    different += 1;
                    first.get_or_insert((index, actual_bits, expected_bits));
                }
                nonfinite |= actual.is_nonfinite() | expected.is_nonfinite();
                max_abs = max_abs.max(actual.distance(expected));
            }
            assert!(!nonfinite, "{label} contains non-finite values");
            let (index, actual_bits, expected_bits) = first.unwrap();
            panic!(
                "{label}: different={different}/{} first={index} ({actual_bits:#0width$x} vs {expected_bits:#0width$x}), max_abs={max_abs}",
                actual.len(),
                width = T::HEX_WIDTH
            );
        }
    }

    #[test]
    #[should_panic(expected = "different=1/2 first=1")]
    fn exact_bit_assertion_reports_first_mismatch() {
        let actual = bf16_array(&[1.0, 2.0], &[2]);
        let expected = bf16_array(&[1.0, 3.0], &[2]);
        assert_array_eq_bits("unit bf16", &actual, &expected);
    }

    #[test]
    #[should_panic(expected = "unit f32 contains non-finite values")]
    fn exact_bit_assertion_rejects_nonfinite_values() {
        let actual = Array::from_slice(&[1.0_f32], &[1]);
        let expected = Array::from_slice(&[f32::INFINITY], &[1]);
        assert_array_eq_bits("unit f32", &actual, &expected);
    }

    #[test]
    fn exact_bit_assertion_accepts_noncontiguous_views() {
        let base = bf16_array(&[1.0, 2.0, 3.0, 4.0], &[2, 2]);
        let transposed = base.transpose().unwrap();
        assert!(transposed.try_as_slice::<bf16>().is_err());
        let expected = bf16_array(&[1.0, 3.0, 2.0, 4.0], &[2, 2]);
        assert_array_eq_bits("transposed bf16", &transposed, &expected);
    }

    pub(crate) fn assert_array_eq_bits(label: &str, actual: &Array, expected: &Array) {
        assert_eq!(actual.shape(), expected.shape(), "{label} shape");
        assert_eq!(actual.dtype(), expected.dtype(), "{label} dtype");
        match actual.dtype() {
            Dtype::Bfloat16 => assert_exact_eq_bits::<bf16>(label, actual, expected),
            Dtype::Float32 => assert_exact_eq_bits::<f32>(label, actual, expected),
            Dtype::Uint32 => {
                let actual = actual.contiguous().unwrap();
                let expected = expected.contiguous().unwrap();
                let actual = actual.try_as_slice::<u32>().unwrap();
                let expected = expected.try_as_slice::<u32>().unwrap();
                if actual != expected {
                    let mut different = 0_usize;
                    let mut first = None;
                    for (index, (&actual, &expected)) in actual.iter().zip(expected).enumerate() {
                        if actual != expected {
                            different += 1;
                            first.get_or_insert((index, actual, expected));
                        }
                    }
                    let (index, actual_value, expected_value) = first.unwrap();
                    panic!(
                        "{label}: different={different}/{} first={index} ({actual_value:#x} vs {expected_value:#x})",
                        actual.len()
                    );
                }
            }
            dtype => panic!("{label} unsupported test dtype {dtype:?}"),
        }
    }

    fn state_arrays(state: &GenerationState) -> Vec<&Array> {
        let mut arrays = Vec::new();
        for layer in state.layers() {
            match layer {
                LayerState::GatedDeltaNet(state) => {
                    arrays.push(&state.convolution_history);
                    arrays.push(&state.recurrent_state);
                }
                LayerState::Mla(state) => {
                    arrays.push(&state.keys);
                    arrays.push(&state.values);
                    arrays.push(&state.index_keys);
                    if let Some(indices) = &state.last_selected_indices {
                        arrays.push(indices);
                    }
                }
            }
        }
        arrays
    }

    pub(crate) fn assert_generation_states_eq(
        label: &str,
        actual: &GenerationState,
        expected: &GenerationState,
    ) {
        assert_eq!(actual.position(), expected.position(), "{label} position");
        assert_eq!(
            actual.layers().len(),
            expected.layers().len(),
            "{label} layer count"
        );
        let mut arrays = state_arrays(actual);
        arrays.extend(state_arrays(expected));
        mlx_rs::transforms::eval(arrays).unwrap();
        for (layer, (actual, expected)) in actual.layers().iter().zip(expected.layers()).enumerate()
        {
            match (actual, expected) {
                (LayerState::GatedDeltaNet(actual), LayerState::GatedDeltaNet(expected)) => {
                    assert_array_eq_bits(
                        &format!("{label} layer {layer} GDN convolution"),
                        &actual.convolution_history,
                        &expected.convolution_history,
                    );
                    assert_array_eq_bits(
                        &format!("{label} layer {layer} GDN recurrent"),
                        &actual.recurrent_state,
                        &expected.recurrent_state,
                    );
                }
                (LayerState::Mla(actual), LayerState::Mla(expected)) => {
                    for (field, actual, expected) in [
                        ("keys", &actual.keys, &expected.keys),
                        ("values", &actual.values, &expected.values),
                        ("index keys", &actual.index_keys, &expected.index_keys),
                    ] {
                        assert_array_eq_bits(
                            &format!("{label} layer {layer} MLA {field}"),
                            actual,
                            expected,
                        );
                    }
                    assert_eq!(
                        actual.last_attention_mode, expected.last_attention_mode,
                        "{label} layer {layer} MLA mode"
                    );
                    assert_eq!(
                        actual.last_selected_indices.is_some(),
                        expected.last_selected_indices.is_some(),
                        "{label} layer {layer} MLA selected-index presence"
                    );
                    if let (Some(actual), Some(expected)) = (
                        &actual.last_selected_indices,
                        &expected.last_selected_indices,
                    ) {
                        assert_array_eq_bits(
                            &format!("{label} layer {layer} MLA selected indices"),
                            actual,
                            expected,
                        );
                    }
                }
                _ => panic!("{label} layer {layer} state kind mismatch"),
            }
        }
    }

    pub(crate) fn assert_bf16_close(actual: &Array, expected: &[f32], max_ulps: i32) {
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

    pub(crate) struct EnvVarGuard {
        key: &'static str,
        previous: Option<std::ffi::OsString>,
    }

    impl EnvVarGuard {
        pub(crate) fn set(key: &'static str, value: &str) -> Self {
            let previous = std::env::var_os(key);
            unsafe { std::env::set_var(key, value) };
            Self { key, previous }
        }

        pub(crate) fn remove(key: &'static str) -> Self {
            let previous = std::env::var_os(key);
            unsafe { std::env::remove_var(key) };
            Self { key, previous }
        }
    }

    impl Drop for EnvVarGuard {
        fn drop(&mut self) {
            unsafe {
                match &self.previous {
                    Some(value) => std::env::set_var(self.key, value),
                    None => std::env::remove_var(self.key),
                }
            }
        }
    }

    pub(crate) fn assert_default_on_metal_policy(policy: fn(Option<&str>) -> bool) {
        assert!(policy(None));
        for enabled in ["on", "metal", "fused", "1", "true"] {
            assert!(policy(Some(enabled)), "enabled={enabled}");
        }
        for disabled in ["off", "0", "false", "stock", "legacy", "mlx"] {
            assert!(!policy(Some(disabled)), "disabled={disabled}");
        }
    }

    pub(crate) const REAL_PROMPT: [u32; 19] = [
        1, 12319, 128000, 128001, 895, 128000, 37612, 342, 262, 80938, 3712, 16, 128001, 558,
        24039, 128000, 128014, 128015, 127825,
    ];
    pub(crate) const REAL_OUTPUT_PREFIX: [u32; 7] = [9375, 10383, 2356, 3712, 783, 21900, 16];
    pub(crate) const REAL_FIXED64_SHA256: &str =
        "dd322fb8503d986c15c7636d6e4cb7d977f2fd341855401887b4d6d8c7fa091d";

    pub(crate) fn token_ids_sha256(ids: &[u32]) -> String {
        use sha2::{Digest, Sha256};

        let bytes = ids
            .iter()
            .flat_map(|token| token.to_le_bytes())
            .collect::<Vec<_>>();
        format!("{:x}", Sha256::digest(&bytes))
    }

    pub(crate) fn greedy_decode_from_prefill(
        model: &GigaChat4,
        first_logits: &Array,
        state: &mut crate::engine::GenerationState,
        max_tokens: usize,
    ) -> Vec<u32> {
        if max_tokens == 0 {
            return Vec::new();
        }
        let mut output_ids = Vec::with_capacity(max_tokens);
        let mut token = mlx_rs::ops::indexing::argmax(first_logits, None)
            .unwrap()
            .item_exact::<u32>();
        for step in 0..max_tokens {
            output_ids.push(token);
            if step + 1 < max_tokens {
                let logits = model
                    .forward_token_for_greedy(&Array::from_slice(&[token], &[1]), state)
                    .unwrap();
                token = mlx_rs::ops::indexing::argmax(&logits, None)
                    .unwrap()
                    .item_exact::<u32>();
            }
        }
        output_ids
    }

    // Share one ~37 GiB model load across compatible ordinary, NextN, and DFlash scenarios.
    #[test]
    fn real_model_contract_fixtures() {
        let _guard = lock_real_model();
        let root = real_model_root();
        let mut model = GigaChat4::load_with_speculation(
            &root,
            crate::moe::MoeBackend::GatherQmm,
            crate::speculation::SpeculationMode::NextN,
        )
        .unwrap_or_else(|error| {
            panic!(
                "local model fixture at {} is required: {error}",
                root.display()
            )
        });
        crate::batch::tests::verify_batch_prefill_and_teacher_forced_decode(&model);
        let ordinary = crate::batch::tests::verify_batch_greedy_fixed64(&model);
        crate::batch::tests::verify_batch_distinct_128(&model);
        crate::engine::tests::verify_final_moe_row_pruning(&model);
        crate::engine::tests::verify_nextn_pair_verification(&model);
        model.attach_dflash().unwrap_or_else(|error| {
            panic!(
                "local DFlash fixture at {} is required: {error}",
                root.display()
            )
        });
        crate::dflash::tests::verify_real_greedy_dflash_and_async_prefill(&model, &ordinary);
    }
}
