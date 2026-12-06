use std::{
    collections::{BTreeMap, BTreeSet},
    fs,
    path::Path,
};

use anyhow::{Context, Result, bail};
use serde::Serialize;
use sha2::{Digest, Sha256};

use crate::{engine::VOCAB_SIZE, speculation::SpeculationMode};

#[derive(Debug, Serialize)]
pub(super) struct BenchmarkSettings {
    pub(super) prompt: Option<String>,
    pub(super) prompt_tokens: Option<usize>,
    pub(super) prompt_seed: Option<u64>,
    pub(super) samples: usize,
    pub(super) warmups: usize,
    pub(super) reasoning: bool,
    pub(super) max_tokens: usize,
    pub(super) prefill_chunk_size: Option<usize>,
    pub(super) eos_token_id: Option<u32>,
    pub(super) moe_backend: Option<String>,
    pub(super) speculation: Option<SpeculationMode>,
}

#[derive(Debug, Clone, Copy, Serialize, PartialEq)]
pub struct MetricSummary {
    pub min: f64,
    pub median: f64,
    pub mean: f64,
    pub max: f64,
}

#[derive(Debug, Serialize)]
pub(super) struct Repeatability {
    pub(super) all_outputs_match: bool,
    pub(super) unique_output_hashes: usize,
    pub(super) measured_sample_hashes_match: bool,
}

pub(super) fn ratio(numerator: f64, denominator: f64) -> f64 {
    if denominator > 0.0 {
        numerator / denominator
    } else {
        0.0
    }
}

pub(super) fn validate_sample_count(samples: usize) -> Result<()> {
    if samples == 0 {
        bail!("samples must be greater than zero");
    }
    Ok(())
}

pub(super) fn validate_parallel_count(parallel: usize) -> Result<()> {
    if !matches!(parallel, 1 | 2 | 4) {
        bail!("parallel must be one of 1, 2, or 4");
    }
    Ok(())
}

pub(super) fn validate_shared_prefix(
    parallel: usize,
    prompt_tokens: Option<usize>,
    shared_prefix: Option<usize>,
) -> Result<()> {
    let Some(shared_prefix) = shared_prefix else {
        return Ok(());
    };
    if parallel == 1 {
        bail!("--shared-prefix requires --parallel 2 or 4");
    }
    if shared_prefix == 0 {
        bail!("--shared-prefix must be greater than zero");
    }
    let Some(prompt_tokens) = prompt_tokens else {
        bail!("--shared-prefix requires --prompt-tokens");
    };
    if shared_prefix >= prompt_tokens {
        bail!("--shared-prefix must be strictly less than --prompt-tokens");
    }
    Ok(())
}

pub fn deterministic_prompt(tokens: usize, seed: u64) -> Vec<u32> {
    let mut state = seed;
    (0..tokens)
        .map(|_| {
            state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut value = state;
            value = (value ^ (value >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            value = (value ^ (value >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            ((value ^ (value >> 31)) % u64::from(VOCAB_SIZE)) as u32
        })
        .collect()
}

pub(super) fn gib(bytes: usize) -> f64 {
    bytes as f64 / (1024.0 * 1024.0 * 1024.0)
}

pub(super) fn rate(tokens: usize, seconds: f64) -> f64 {
    if seconds > 0.0 {
        tokens as f64 / seconds
    } else {
        0.0
    }
}

pub fn token_ids_sha256(ids: &[u32]) -> String {
    let bytes = ids
        .iter()
        .flat_map(|id| id.to_le_bytes())
        .collect::<Vec<_>>();
    format!("{:x}", Sha256::digest(&bytes))
}

pub(super) fn summarize(values: impl IntoIterator<Item = f64>) -> Option<MetricSummary> {
    let mut values = values.into_iter().collect::<Vec<_>>();
    let count = values.len();
    if count == 0 {
        return None;
    }
    values.sort_by(f64::total_cmp);
    let sum = values.iter().sum::<f64>();
    let median = if count % 2 == 0 {
        (values[count / 2 - 1] + values[count / 2]) / 2.0
    } else {
        values[count / 2]
    };
    Some(MetricSummary {
        min: values[0],
        median,
        mean: sum / count as f64,
        max: values[count - 1],
    })
}

pub(super) fn insert_summary(
    summaries: &mut BTreeMap<String, MetricSummary>,
    name: &str,
    values: impl IntoIterator<Item = f64>,
) {
    if let Some(summary) = summarize(values) {
        summaries.insert(name.to_owned(), summary);
    }
}

pub(super) fn repeatability<T>(
    warmup_hashes: &[String],
    samples: &[T],
    hash: impl Fn(&T) -> &str,
) -> Repeatability {
    let all_hashes = warmup_hashes
        .iter()
        .map(String::as_str)
        .chain(samples.iter().map(&hash))
        .collect::<Vec<_>>();
    let unique_output_hashes = all_hashes.iter().copied().collect::<BTreeSet<_>>().len();
    let measured_sample_hashes_match = samples
        .first()
        .is_some_and(|first| samples.iter().all(|sample| hash(sample) == hash(first)));
    Repeatability {
        all_outputs_match: unique_output_hashes == 1,
        unique_output_hashes,
        measured_sample_hashes_match,
    }
}

pub(super) fn print_summaries(summaries: &BTreeMap<String, MetricSummary>) {
    println!(
        "\nmetric                                      min       median         mean         max"
    );
    for (name, summary) in summaries {
        println!(
            "{name:<40} {:>10.6} {:>12.6} {:>12.6} {:>12.6}",
            summary.min, summary.median, summary.mean, summary.max
        );
    }
}

pub(super) fn print_repeatability(repeatability: &Repeatability) {
    println!(
        "\nrepeatability: measured samples match={}, all warmups+samples match={}, unique hashes={}",
        repeatability.measured_sample_hashes_match,
        repeatability.all_outputs_match,
        repeatability.unique_output_hashes
    );
}

pub(super) fn save_report(report: &impl Serialize, output: Option<&Path>) -> Result<()> {
    let Some(path) = output else {
        return Ok(());
    };
    let json = serde_json::to_vec_pretty(report)?;
    fs::write(path, json).with_context(|| format!("could not write {}", path.display()))?;
    println!("saved JSON: {}", path.display());
    Ok(())
}
