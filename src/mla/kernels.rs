use std::cell::RefCell;

use mlx_rs::{
    Array, Dtype, array,
    error::Result,
    fast::{self, MetalKernel, MetalKernelOptions, MetalKernelOutput, TemplateArg},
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

pub(super) fn dense_metal_policy(value: Option<&str>) -> bool {
    !matches!(
        value,
        Some("off" | "0" | "false" | "none" | "stock" | "legacy" | "mlx")
    )
}

pub(super) fn dense_metal_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED
        .get_or_init(|| dense_metal_policy(std::env::var("GIGA_MLA_DENSE_METAL").ok().as_deref()))
}

/// Compiles the dense prefill QK/softmax/PV kernels before the first prompt.
pub(crate) fn prewarm_dense_attention() {
    if !dense_metal_enabled() {
        return;
    }
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        let Ok(queries) = Array::zeros::<half::bf16>(&[64, 32, 192]) else {
            return;
        };
        let Ok(keys) = Array::zeros::<half::bf16>(&[64, 32, 192]) else {
            return;
        };
        let Ok(values) = Array::zeros::<half::bf16>(&[64, 32, 128]) else {
            return;
        };
        let Ok(scores) = dense_qk(&queries, &keys, 1.0, 0) else {
            return;
        };
        let Ok(probabilities) = dense_softmax(&scores, 0) else {
            return;
        };
        if let Ok(out) = dense_pv(&probabilities, &values, 0) {
            let _ = mlx_rs::transforms::eval([&out]);
        }
        for history in [512, 1024, 1536, 2048] {
            let Ok(scores) = Array::zeros::<f32>(&[32, 1, history]) else {
                return;
            };
            if let Ok(probabilities) = dense_softmax(&scores, 0) {
                let _ = mlx_rs::transforms::eval([&probabilities]);
            }
        }
    });
}

pub(super) fn dense_qk_eligible(keys: &Array, values: &Array, queries: &Array) -> bool {
    if keys.ndim() != 3 || values.ndim() != 3 || queries.ndim() != 3 {
        return false;
    }
    let history = keys.shape()[0];
    let tokens = queries.shape()[0];
    keys.shape() == [history, 32, 192]
        && values.shape() == [history, 32, 128]
        && queries.shape() == [tokens, 32, 192]
        && tokens > 0
        && history > 0
        && tokens % 64 == 0
        && history % 64 == 0
        && keys.dtype() == Dtype::Bfloat16
        && values.dtype() == Dtype::Bfloat16
        && queries.dtype() == Dtype::Bfloat16
}

fn dense_kernel(name: &str, inputs: &[&str], source: &str) -> Result<MetalKernel> {
    MetalKernel::new(
        name,
        inputs,
        &["out"],
        source,
        MetalKernelOptions {
            header: metal::DENSE_HEADER.to_string(),
            ensure_row_contiguous: true,
            ..Default::default()
        },
    )
}

fn dense_qk_mode(
    queries: &Array,
    keys: &Array,
    scale: f32,
    position: i32,
    skip_upper: bool,
) -> Result<Array> {
    thread_local! {
        static KERNEL: RefCell<Option<MetalKernel>> = const { RefCell::new(None) };
    }
    let tokens = queries.shape()[0];
    let history = keys.shape()[0];
    let scale_array = array!(scale);
    let position_array = array!(position);
    KERNEL.with(|cached| {
        let mut cached = cached.borrow_mut();
        if cached.is_none() {
            *cached = Some(dense_kernel(
                "giga_mla_dense_qk",
                &["queries", "keys", "scale", "position"],
                metal::DENSE_QK,
            )?);
        }
        let mut outputs = unsafe {
            // SAFETY: eligible 64x64 tiles cover every unmasked [head,row,col]
            // score of the [32,tokens,history] FP32 output. In skip_upper mode
            // fully masked tiles are untouched and callers never read them; in
            // full mode every output element is initialized, with -inf masked.
            cached.as_ref().unwrap().apply(
                &[queries, keys, &scale_array, &position_array],
                &[MetalKernelOutput {
                    shape: vec![32, tokens, history],
                    dtype: Dtype::Float32,
                }],
                (history / 64 * 128, tokens / 64, 32),
                (128, 1, 1),
                fast::MetalKernelApplyOptions {
                    template_args: vec![("SKIP_UPPER".into(), TemplateArg::Bool(skip_upper))],
                    ..Default::default()
                },
            )?
        };
        Ok(outputs.remove(0))
    })
}

pub(super) fn dense_qk(queries: &Array, keys: &Array, scale: f32, position: i32) -> Result<Array> {
    dense_qk_mode(queries, keys, scale, position, true)
}

#[cfg(test)]
pub(super) fn dense_qk_full(
    queries: &Array,
    keys: &Array,
    scale: f32,
    position: i32,
) -> Result<Array> {
    dense_qk_mode(queries, keys, scale, position, false)
}

pub(super) fn dense_attention_eligible(keys: &Array, values: &Array, queries: &Array) -> bool {
    dense_qk_eligible(keys, values, queries) && keys.shape()[0] <= 2048 && queries.shape()[0] >= 512
}

pub(super) fn dense_softmax_policy(value: Option<&str>) -> bool {
    !matches!(
        value,
        Some("off" | "0" | "false" | "none" | "stock" | "legacy" | "mlx")
    )
}

fn dense_softmax_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| dense_softmax_policy(std::env::var("GIGA_MLA_SOFTMAX").ok().as_deref()))
}

pub(super) fn dense_softmax(scores: &Array, position: i32) -> Result<Array> {
    let shape = scores.shape();
    if dense_softmax_enabled() && shape.len() == 3 && shape[2] > 0 && shape[2] <= 2048 {
        return dense_softmax_multi(scores, position);
    }
    dense_softmax_legacy(scores, position)
}

fn dense_softmax_multi(scores: &Array, position: i32) -> Result<Array> {
    thread_local! {
        static KERNEL: RefCell<Option<MetalKernel>> = const { RefCell::new(None) };
    }
    let tokens = scores.shape()[1];
    let history = scores.shape()[2];
    let groups = (history + 127) / 128;
    let warps = groups.clamp(1, 4);
    let slots = (groups + warps - 1) / warps;
    let threads = warps * 32;
    let position_array = array!(position);
    KERNEL.with(|cached| {
        let mut cached = cached.borrow_mut();
        if cached.is_none() {
            *cached = Some(dense_kernel(
                "giga_mla_dense_softmax_multi",
                &["scores", "position"],
                metal::DENSE_SOFTMAX_MULTI,
            )?);
        }
        let mut outputs = unsafe {
            // SAFETY: one threadgroup of WARPS*32 threads owns one
            // [head,row] softmax row of the [32,tokens,history] FP32 input and
            // writes that same row to the output; masked entries are never read.
            cached.as_ref().unwrap().apply(
                &[scores, &position_array],
                &[MetalKernelOutput {
                    shape: vec![32, tokens, history],
                    dtype: Dtype::Float32,
                }],
                (32 * tokens * threads, 1, 1),
                (threads, 1, 1),
                fast::MetalKernelApplyOptions {
                    template_args: vec![
                        ("WARPS".into(), TemplateArg::Int(warps)),
                        ("SLOTS".into(), TemplateArg::Int(slots)),
                    ],
                    ..Default::default()
                },
            )?
        };
        Ok(outputs.remove(0))
    })
}

fn dense_softmax_legacy(scores: &Array, position: i32) -> Result<Array> {
    thread_local! {
        static KERNEL: RefCell<Option<MetalKernel>> = const { RefCell::new(None) };
    }
    let tokens = scores.shape()[1];
    let history = scores.shape()[2];
    let threads = 32 * ((history + 127) / 128);
    let position_array = array!(position);
    KERNEL.with(|cached| {
        let mut cached = cached.borrow_mut();
        if cached.is_none() {
            *cached = Some(dense_kernel(
                "giga_mla_dense_softmax",
                &["scores", "position"],
                metal::DENSE_SOFTMAX,
            )?);
        }
        let mut outputs = unsafe {
            // SAFETY: one threadgroup of 32*ceil(history/128) threads owns one
            // [head,row] softmax row of the [32,tokens,history] FP32 input and
            // writes that same row to the output; masked entries are never read.
            cached.as_ref().unwrap().apply(
                &[scores, &position_array],
                &[MetalKernelOutput {
                    shape: vec![32, tokens, history],
                    dtype: Dtype::Float32,
                }],
                (32 * tokens * threads, 1, 1),
                (threads, 1, 1),
                fast::MetalKernelApplyOptions::default(),
            )?
        };
        Ok(outputs.remove(0))
    })
}

pub(super) fn dense_pv(probabilities: &Array, values: &Array, position: i32) -> Result<Array> {
    thread_local! {
        static KERNEL: RefCell<Option<MetalKernel>> = const { RefCell::new(None) };
    }
    let tokens = probabilities.shape()[1];
    let position_array = array!(position);
    KERNEL.with(|cached| {
        let mut cached = cached.borrow_mut();
        if cached.is_none() {
            *cached = Some(dense_kernel(
                "giga_mla_dense_pv",
                &["probs", "values", "position"],
                metal::DENSE_PV,
            )?);
        }
        let mut outputs = unsafe {
            // SAFETY: each 64x128 output tile covers the full 128-wide value
            // row and writes all tokens*32*128 elements of the [tokens,32,128]
            // FP32 output from the [32,tokens,history] FP32 probabilities and
            // [history,32,128] BF16 values; masked probability entries are
            // replaced with zero and fully masked K fragments are skipped.
            cached.as_ref().unwrap().apply(
                &[probabilities, values, &position_array],
                &[MetalKernelOutput {
                    shape: vec![tokens, 32, 128],
                    dtype: Dtype::Float32,
                }],
                (256, tokens / 64, 32),
                (256, 1, 1),
                fast::MetalKernelApplyOptions::default(),
            )?
        };
        Ok(outputs.remove(0))
    })
}
