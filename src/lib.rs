use mlx_rs as _;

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

    use crate::engine::GigaChat4;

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
        crate::batch::tests::verify_batch_greedy_fixed64(&model);
        crate::batch::tests::verify_batch_distinct_128(&model);
        crate::engine::tests::verify_final_moe_row_pruning(&model);
        crate::engine::tests::verify_nextn_pair_verification(&model);
        model.attach_dflash().unwrap_or_else(|error| {
            panic!(
                "local DFlash fixture at {} is required: {error}",
                root.display()
            )
        });
        crate::dflash::tests::verify_real_greedy_dflash_and_async_prefill(&model);
    }
}
