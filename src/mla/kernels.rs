use std::cell::RefCell;

use mlx_rs::{
    Array, Dtype, array,
    error::Result,
    fast::{self, MetalKernel, MetalKernelOptions, MetalKernelOutput},
};

use super::metal;

pub(super) fn decode_attention(
    keys: &Array,
    values: &Array,
    query: &Array,
    scale: f32,
) -> Result<Array> {
    thread_local! {
        static KERNEL: RefCell<Option<MetalKernel>> = const { RefCell::new(None) };
    }
    KERNEL.with(|cached| {
        let mut cached = cached.borrow_mut();
        if cached.is_none() {
            *cached = Some(MetalKernel::new(
                "giga_mla_decode_attention",
                &["keys", "values", "query", "scale"],
                &["out"],
                metal::DECODE_ATTENTION,
                MetalKernelOptions {
                    header: metal::DECODE_ATTENTION_HEADER.to_string(),
                    ensure_row_contiguous: true,
                    ..Default::default()
                },
            )?);
        }
        let scale_array = array!(scale);
        let mut outputs = unsafe {
            // SAFETY: each of 32 threadgroups owns one head, reproduces the legacy
            // attention row/column reduction orders, and writes 128 distinct FP32
            // outputs for that head. The caller gates history to 1..=2048 and all
            // shapes/dtypes to the exact GigaChat4 decode layout.
            cached.as_ref().unwrap().apply(
                &[keys, values, query, &scale_array],
                &[MetalKernelOutput {
                    shape: vec![32 * 128],
                    dtype: Dtype::Float32,
                }],
                (32 * 256, 1, 1),
                (256, 1, 1),
                fast::MetalKernelApplyOptions::default(),
            )?
        };
        Ok(outputs.remove(0))
    })
}
