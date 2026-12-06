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
    pub static REAL_MODEL_TEST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
}
