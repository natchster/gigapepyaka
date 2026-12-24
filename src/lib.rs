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

    use crate::engine::GigaChat4;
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
