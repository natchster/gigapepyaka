use std::cell::RefCell;

use mlx_rs::{
    Array, Dtype, array,
    error::Result,
    fast::{self, MetalKernel, MetalKernelOptions, MetalKernelOutput},
};

use super::metal;

const LONG_HISTORY_THRESHOLD: i32 = 256;

pub(super) fn decode_attention_threads_policy(value: Option<&str>) -> (i32, i32) {
    let long = match value {
        Some("256" | "legacy") => 256,
        Some("1024") => 1024,
        _ => 512,
    };
    (256, long)
}

fn decode_attention_threads() -> (i32, i32) {
    static THREADS: std::sync::OnceLock<(i32, i32)> = std::sync::OnceLock::new();
    *THREADS.get_or_init(|| {
        decode_attention_threads_policy(std::env::var("GIGA_MLA_ATTENTION_THREADS").ok().as_deref())
    })
}

#[allow(clippy::too_many_arguments)]
fn decode_attention_cached(
    cached: &RefCell<Option<MetalKernel>>,
    name: &str,
    source: &str,
    header: &str,
    keys: &Array,
    values: &Array,
    query: &Array,
    scale_array: &Array,
    threads: i32,
    templated: bool,
) -> Result<Array> {
    let mut cached = cached.borrow_mut();
    if cached.is_none() {
        *cached = Some(MetalKernel::new(
            name,
            &["keys", "values", "query", "scale"],
            &["out"],
            source,
            MetalKernelOptions {
                header: header.to_string(),
                ensure_row_contiguous: true,
                ..Default::default()
            },
        )?);
    }
    let apply_options = if templated {
        fast::MetalKernelApplyOptions {
            template_args: vec![("THREADS".into(), fast::TemplateArg::Int(threads))],
            ..Default::default()
        }
    } else {
        fast::MetalKernelApplyOptions::default()
    };
    let mut outputs = unsafe {
        // SAFETY: each of 32 threadgroups owns one head, reproduces the legacy
        // attention row/column reduction orders, and writes 128 distinct FP32
        // outputs for that head. The caller gates history to 1..=2048 and all
        // shapes/dtypes to the exact GigaChat4 decode layout.
        cached.as_ref().unwrap().apply(
            &[keys, values, query, scale_array],
            &[MetalKernelOutput {
                shape: vec![32 * 128],
                dtype: Dtype::Float32,
            }],
            (32 * threads, 1, 1),
            (threads, 1, 1),
            apply_options,
        )?
    };
    Ok(outputs.remove(0))
}

pub(super) fn decode_attention(
    keys: &Array,
    values: &Array,
    query: &Array,
    scale: f32,
) -> Result<Array> {
    thread_local! {
        static SHORT_KERNEL: RefCell<Option<MetalKernel>> = const { RefCell::new(None) };
        static LONG_KERNEL: RefCell<Option<MetalKernel>> = const { RefCell::new(None) };
    }
    let scale_array = array!(scale);
    let (short_threads, long_threads) = decode_attention_threads();
    if keys.shape()[0] > LONG_HISTORY_THRESHOLD {
        LONG_KERNEL.with(|cached| {
            decode_attention_cached(
                cached,
                "giga_mla_decode_attention_long",
                metal::DECODE_ATTENTION_LONG,
                metal::DECODE_ATTENTION_LONG_HEADER,
                keys,
                values,
                query,
                &scale_array,
                long_threads,
                true,
            )
        })
    } else {
        SHORT_KERNEL.with(|cached| {
            decode_attention_cached(
                cached,
                "giga_mla_decode_attention",
                metal::DECODE_ATTENTION_SHORT,
                metal::DECODE_ATTENTION_HEADER,
                keys,
                values,
                query,
                &scale_array,
                short_threads,
                false,
            )
        })
    }
}
