mod common;
mod http;
mod http_benchmark;
mod local_parallel;

use std::{collections::BTreeMap, path::PathBuf, time::Instant};

#[cfg(test)]
use crate::{
    batch::{BatchResult, BatchStepObservation},
    serve::WorkerTimings,
};
#[cfg(test)]
use std::{
    collections::BTreeSet,
    io::{Read, Write},
};

use anyhow::{Context, Result, bail};
use mlx_rs::memory;
use serde::Serialize;
#[cfg(test)]
use serde_json::Value;

use self::common::{
    BenchmarkSettings, Repeatability, gib, insert_summary, print_repeatability, print_summaries,
    rate, repeatability, save_report, validate_parallel_count, validate_sample_count,
    validate_shared_prefix,
};
pub use self::common::{MetricSummary, deterministic_prompt, token_ids_sha256};
#[cfg(test)]
use self::{
    common::summarize,
    http::{HttpEndpoint, parse_http_response, post_json},
    http_benchmark::*,
    local_parallel::*,
};
use crate::{
    engine::{GenerationResult, GigaChat4},
    moe::MoeBackend,
    resources::{self, ResourceSnapshot},
    speculation::{SpeculationMode, SpeculationTelemetry},
    tokenizer::LocalTokenizer,
};

#[derive(Debug, Clone)]
pub struct LocalBenchmarkConfig {
    pub model_dir: PathBuf,
    pub prompt: Option<String>,
    pub prompt_tokens: Option<usize>,
    pub prompt_seed: u64,
    pub samples: usize,
    pub warmups: usize,
    pub parallel: usize,
    pub shared_prefix: Option<usize>,
    pub output: Option<PathBuf>,
    pub reasoning: bool,
    pub max_tokens: usize,
    pub prefill_chunk_size: Option<usize>,
    pub eos_token_id: u32,
    pub moe_backend: MoeBackend,
    pub speculation: SpeculationMode,
}

impl LocalBenchmarkConfig {
    pub fn validate(&self) -> Result<()> {
        validate_sample_count(self.samples)?;
        validate_parallel_count(self.parallel)?;
        validate_shared_prefix(self.parallel, self.prompt_tokens, self.shared_prefix)?;
        if self.parallel > 1 {
            if self.speculation != SpeculationMode::Off {
                bail!(
                    "local parallel mode supports only --speculation off; {:?} is not supported",
                    self.speculation
                );
            }
            if self.prompt.is_some() || self.prompt_tokens.is_none() {
                bail!(
                    "local parallel mode requires --prompt-tokens and does not support text --prompt"
                );
            }
            if self.prompt_tokens == Some(0) {
                bail!("local parallel mode requires prompt_tokens greater than zero");
            }
            if self.max_tokens == 0 {
                bail!("local parallel mode requires max_tokens greater than zero");
            }
            if self.prefill_chunk_size == Some(0) {
                bail!("local parallel mode requires prefill chunk size greater than zero");
            }
        }
        Ok(())
    }
}

#[derive(Debug, Clone)]
pub struct HttpBenchmarkConfig {
    pub url: String,
    pub model: String,
    pub prompt: String,
    pub samples: usize,
    pub warmups: usize,
    pub output: Option<PathBuf>,
    pub reasoning: bool,
    pub max_tokens: usize,
    pub parallel: usize,
}

#[derive(Debug, Serialize)]
struct LocalBenchmarkSample {
    sample: usize,
    prompt_tokens: usize,
    output_tokens: usize,
    stopped_on_eos: bool,
    template_seconds: f64,
    tokenization_seconds: f64,
    prefill_seconds: f64,
    ttft_seconds: f64,
    prefill_tokens_per_second: f64,
    decode_seconds: f64,
    decode_tokens_per_second: f64,
    decode_tpot_seconds: Option<f64>,
    detokenization_seconds: f64,
    round_trip_seconds: f64,
    round_trip_output_tokens_per_second: f64,
    active_memory_bytes: usize,
    cache_memory_bytes: usize,
    peak_memory_bytes: usize,
    output_sha256: String,
    output_ids: Vec<u32>,
    output_text: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    speculation: Option<SpeculationTelemetry>,
}

#[derive(Debug, Serialize)]
struct LocalBenchmarkReport {
    schema_version: u32,
    mode: &'static str,
    model_dir: PathBuf,
    model_load_seconds: f64,
    model_active_memory_bytes: usize,
    model_cache_memory_bytes: usize,
    model_peak_memory_bytes: usize,
    settings: BenchmarkSettings,
    warmup_output_sha256: Vec<String>,
    samples: Vec<LocalBenchmarkSample>,
    summaries: BTreeMap<String, MetricSummary>,
    repeatability: Repeatability,
}

pub fn run_local(config: LocalBenchmarkConfig) -> Result<()> {
    config.validate()?;
    if config.parallel > 1 {
        local_parallel::run_local_parallel(config)
    } else {
        run_local_single(config)
    }
}

fn run_local_single(config: LocalBenchmarkConfig) -> Result<()> {
    let load_start = Instant::now();
    let model =
        GigaChat4::load_with_speculation(&config.model_dir, config.moe_backend, config.speculation)
            .with_context(|| {
                format!(
                    "could not initialize model at {}",
                    config.model_dir.display()
                )
            })?;
    let model_load_seconds = load_start.elapsed().as_secs_f64();
    let tokenizer = LocalTokenizer::load(model.package())
        .context("could not load the local tokenizer and chat template")?;
    let model_memory = MemorySnapshot::read()?;

    let mut warmup_hashes = Vec::with_capacity(config.warmups);
    for warmup in 0..config.warmups {
        let sample = local_sample(&model, &tokenizer, &config, warmup + 1)
            .with_context(|| format!("warmup {} failed", warmup + 1))?;
        warmup_hashes.push(sample.output_sha256);
    }
    let mut samples = Vec::with_capacity(config.samples);
    for sample in 0..config.samples {
        samples.push(
            local_sample(&model, &tokenizer, &config, sample + 1)
                .with_context(|| format!("benchmark sample {} failed", sample + 1))?,
        );
    }

    let summaries = local_summaries(&samples);
    let repeatability = repeatability(&warmup_hashes, &samples, |sample| {
        sample.output_sha256.as_str()
    });
    let report = LocalBenchmarkReport {
        schema_version: 2,
        mode: "local",
        model_dir: config.model_dir.clone(),
        model_load_seconds,
        model_active_memory_bytes: model_memory.active_bytes,
        model_cache_memory_bytes: model_memory.cache_bytes,
        model_peak_memory_bytes: model_memory.peak_bytes,
        settings: BenchmarkSettings {
            prompt: config.prompt.clone(),
            prompt_tokens: config.prompt_tokens,
            prompt_seed: config.prompt_tokens.map(|_| config.prompt_seed),
            samples: config.samples,
            warmups: config.warmups,
            reasoning: config.reasoning,
            max_tokens: config.max_tokens,
            prefill_chunk_size: config.prefill_chunk_size,
            eos_token_id: Some(config.eos_token_id),
            moe_backend: Some(
                match config.moe_backend {
                    MoeBackend::Legacy => "legacy",
                    MoeBackend::GatherQmm => "gather-qmm",
                }
                .to_owned(),
            ),
            speculation: Some(config.speculation),
        },
        warmup_output_sha256: warmup_hashes,
        samples,
        summaries,
        repeatability,
    };
    print_local_report(&report);
    save_report(&report, config.output.as_deref())
}

#[derive(Debug, Clone, Copy)]
struct MemorySnapshot {
    active_bytes: usize,
    cache_bytes: usize,
    peak_bytes: usize,
}

impl MemorySnapshot {
    fn read() -> Result<Self> {
        Ok(Self {
            active_bytes: memory::active_memory().context("could not read MLX active memory")?,
            cache_bytes: memory::cache_memory().context("could not read MLX cache memory")?,
            peak_bytes: memory::peak_memory().context("could not read MLX peak memory")?,
        })
    }
}

fn profile_generation_resources(
    sample: usize,
    before: Option<ResourceSnapshot>,
    after: Option<ResourceSnapshot>,
) {
    if let (Some(before), Some(after)) = (before, after) {
        eprintln!(
            "GIGA_RESOURCES sample={} page_faults={} page_ins={} context_switches={} threads={}",
            sample,
            after.page_faults - before.page_faults,
            after.page_ins - before.page_ins,
            after.context_switches - before.context_switches,
            after.threads,
        );
    }
}

fn local_sample(
    model: &GigaChat4,
    tokenizer: &LocalTokenizer,
    config: &LocalBenchmarkConfig,
    sample: usize,
) -> Result<LocalBenchmarkSample> {
    let round_trip_start = Instant::now();
    let template_start = Instant::now();
    let (prompt_ids, template_seconds, tokenization_seconds) =
        match (&config.prompt, config.prompt_tokens) {
            (Some(prompt), None) => {
                let rendered = tokenizer
                    .render_user(prompt, config.reasoning)
                    .context("could not render the prompt with the local chat template")?;
                let template_seconds = template_start.elapsed().as_secs_f64();
                let tokenization_start = Instant::now();
                let prompt_ids = tokenizer
                    .encode(&rendered)
                    .context("could not tokenize the rendered prompt")?;
                (
                    prompt_ids,
                    template_seconds,
                    tokenization_start.elapsed().as_secs_f64(),
                )
            }
            (None, Some(tokens)) => {
                let prompt_ids = deterministic_prompt(tokens, config.prompt_seed);
                (prompt_ids, 0.0, template_start.elapsed().as_secs_f64())
            }
            _ => bail!("exactly one text prompt or deterministic prompt length is required"),
        };
    memory::reset_peak_memory().context("could not reset MLX peak memory")?;
    let resources_before = resources::snapshot();
    let generated = if let Some(chunk_size) = config.prefill_chunk_size {
        model.generate_with_speculation(
            &prompt_ids,
            config.max_tokens,
            config.eos_token_id,
            chunk_size,
            config.speculation,
        )
    } else {
        model.generate_auto(
            &prompt_ids,
            config.max_tokens,
            config.eos_token_id,
            config.speculation,
        )
    }
    .context("generation failed")?;
    profile_generation_resources(sample, resources_before, resources::snapshot());
    let generation_memory = MemorySnapshot::read()?;
    let detokenization_start = Instant::now();
    let output_text = tokenizer
        .decode(&generated.output_ids)
        .context("could not decode generated token IDs")?;
    let detokenization_seconds = detokenization_start.elapsed().as_secs_f64();
    let round_trip_seconds = round_trip_start.elapsed().as_secs_f64();
    Ok(local_sample_from_generation(
        sample,
        LocalSampleTimings {
            prompt_tokens: prompt_ids.len(),
            template_seconds,
            tokenization_seconds,
            detokenization_seconds,
            round_trip_seconds,
        },
        generated,
        generation_memory,
        output_text,
    ))
}

struct LocalSampleTimings {
    prompt_tokens: usize,
    template_seconds: f64,
    tokenization_seconds: f64,
    detokenization_seconds: f64,
    round_trip_seconds: f64,
}

fn local_sample_from_generation(
    sample: usize,
    timings: LocalSampleTimings,
    generated: GenerationResult,
    memory: MemorySnapshot,
    output_text: String,
) -> LocalBenchmarkSample {
    let LocalSampleTimings {
        prompt_tokens,
        template_seconds,
        tokenization_seconds,
        detokenization_seconds,
        round_trip_seconds,
    } = timings;
    let output_tokens = generated.output_ids.len();
    let decode_steps = output_tokens.saturating_sub(1);
    LocalBenchmarkSample {
        sample,
        prompt_tokens,
        output_tokens,
        stopped_on_eos: generated.stopped_on_eos,
        template_seconds,
        tokenization_seconds,
        prefill_seconds: generated.prefill_seconds,
        ttft_seconds: generated.prefill_seconds,
        prefill_tokens_per_second: generated.prefill_tokens_per_second,
        decode_seconds: generated.decode_seconds,
        decode_tokens_per_second: generated.decode_tokens_per_second,
        decode_tpot_seconds: (decode_steps > 0)
            .then_some(generated.decode_seconds / decode_steps as f64),
        detokenization_seconds,
        round_trip_seconds,
        round_trip_output_tokens_per_second: rate(output_tokens, round_trip_seconds),
        active_memory_bytes: memory.active_bytes,
        cache_memory_bytes: memory.cache_bytes,
        peak_memory_bytes: memory.peak_bytes,
        output_sha256: token_ids_sha256(&generated.output_ids),
        output_ids: generated.output_ids,
        output_text,
        speculation: generated.speculation,
    }
}

fn local_summaries(samples: &[LocalBenchmarkSample]) -> BTreeMap<String, MetricSummary> {
    let mut summaries = BTreeMap::new();
    macro_rules! summarize {
        ($name:literal, $field:ident) => {
            insert_summary(
                &mut summaries,
                $name,
                samples.iter().map(|sample| sample.$field),
            );
        };
    }
    summarize!("template_seconds", template_seconds);
    summarize!("tokenization_seconds", tokenization_seconds);
    summarize!("prefill_seconds", prefill_seconds);
    summarize!("ttft_seconds", ttft_seconds);
    summarize!("prefill_tokens_per_second", prefill_tokens_per_second);
    summarize!("decode_seconds", decode_seconds);
    summarize!("decode_tokens_per_second", decode_tokens_per_second);
    insert_summary(
        &mut summaries,
        "decode_tpot_seconds",
        samples
            .iter()
            .filter_map(|sample| sample.decode_tpot_seconds),
    );
    summarize!("detokenization_seconds", detokenization_seconds);
    summarize!("round_trip_seconds", round_trip_seconds);
    summarize!(
        "round_trip_output_tokens_per_second",
        round_trip_output_tokens_per_second
    );
    insert_summary(
        &mut summaries,
        "active_memory_bytes",
        samples
            .iter()
            .map(|sample| sample.active_memory_bytes as f64),
    );
    insert_summary(
        &mut summaries,
        "cache_memory_bytes",
        samples
            .iter()
            .map(|sample| sample.cache_memory_bytes as f64),
    );
    insert_summary(
        &mut summaries,
        "peak_memory_bytes",
        samples.iter().map(|sample| sample.peak_memory_bytes as f64),
    );
    summaries
}

fn print_local_report(report: &LocalBenchmarkReport) {
    println!("mode: local (model loaded once)");
    println!(
        "speculation: {}",
        match report.settings.speculation {
            Some(SpeculationMode::NextN) => "nextn",
            Some(SpeculationMode::DFlash) => "dflash",
            _ => "off",
        }
    );
    println!("model load: {:.6} s", report.model_load_seconds);
    println!(
        "model memory: active {:.2} GiB, cache {:.2} GiB, peak {:.2} GiB",
        gib(report.model_active_memory_bytes),
        gib(report.model_cache_memory_bytes),
        gib(report.model_peak_memory_bytes)
    );
    println!(
        "samples: {}, warmups: {}, output tokens: {}",
        report.settings.samples, report.settings.warmups, report.settings.max_tokens
    );
    for sample in &report.samples {
        println!(
            "sample {}: TTFT {:.6} s, decode {:.3} tok/s, round-trip {:.6} s ({:.3} output tok/s), peak {:.2} GiB, sha256 {}",
            sample.sample,
            sample.ttft_seconds,
            sample.decode_tokens_per_second,
            sample.round_trip_seconds,
            sample.round_trip_output_tokens_per_second,
            gib(sample.peak_memory_bytes),
            sample.output_sha256
        );
        if let Some(speculation) = &sample.speculation {
            println!(
                "  {}: {}/{} accepted ({:.1}%), {} blocks, {} verified positions, {} corrections, {} bonuses",
                match report.settings.speculation {
                    Some(SpeculationMode::DFlash) => "DFlash",
                    _ => "NextN",
                },
                speculation.accepted_tokens,
                speculation.proposed_tokens,
                100.0 * speculation.acceptance_rate,
                speculation.blocks,
                speculation.verified_positions,
                speculation.correction_tokens,
                speculation.bonus_tokens
            );
        }
    }
    print_summaries(&report.summaries);
    print_repeatability(&report.repeatability);
}

pub fn run_http(config: HttpBenchmarkConfig) -> Result<()> {
    http_benchmark::run(config)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{batch::BatchToken, engine::VOCAB_SIZE};

    fn test_local_config(parallel: usize) -> LocalBenchmarkConfig {
        LocalBenchmarkConfig {
            model_dir: PathBuf::from("model"),
            prompt: None,
            prompt_tokens: Some(32),
            prompt_seed: 7,
            samples: 1,
            warmups: 1,
            parallel,
            shared_prefix: None,
            output: None,
            reasoning: false,
            max_tokens: 4,
            prefill_chunk_size: Some(32),
            eos_token_id: u32::MAX,
            moe_backend: MoeBackend::GatherQmm,
            speculation: SpeculationMode::Off,
        }
    }

    fn test_http_config(parallel: usize) -> HttpBenchmarkConfig {
        HttpBenchmarkConfig {
            url: "http://127.0.0.1:8000/v1/chat/completions".to_owned(),
            model: "local/gigachat".to_owned(),
            prompt: "hello".to_owned(),
            samples: 1,
            warmups: 0,
            output: None,
            reasoning: false,
            max_tokens: 4,
            parallel,
        }
    }

    fn test_local_request(
        prompt: &LocalParallelPrompt,
        output_ids: Vec<u32>,
        end_to_end_seconds: f64,
    ) -> LocalParallelRequestSample {
        let output_tokens = output_ids.len();
        let result = BatchResult {
            request_id: prompt.request - 1,
            output_ids,
            stopped_on_eos: false,
            cancelled: false,
            prefill_seconds: Some(0.1),
            decode_seconds: Some(0.2),
            prefill_tokens_per_second: Some(prompt.prompt_tokens as f64 / 0.1),
            decode_tokens_per_second: Some(output_tokens.saturating_sub(1) as f64 / 0.2),
            time_to_first_token_seconds: Some(0.1),
            time_per_output_token_seconds: (output_tokens > 1)
                .then_some(0.2 / output_tokens.saturating_sub(1) as f64),
        };
        LocalParallelRequestSample::new(
            prompt.request,
            prompt,
            result,
            4,
            0.01,
            end_to_end_seconds,
            "output".to_owned(),
        )
    }

    fn test_local_parallel_sample(
        isolated_outputs: &[Vec<u32>],
        batched_outputs: &[Vec<u32>],
    ) -> (Vec<LocalParallelPrompt>, LocalParallelSample) {
        let prompts = local_parallel_prompts(8, 10, isolated_outputs.len(), None).unwrap();
        let isolated = isolated_outputs
            .iter()
            .zip(&prompts)
            .map(|(output, prompt)| test_local_request(prompt, output.clone(), 0.5))
            .collect();
        let batched = batched_outputs
            .iter()
            .zip(&prompts)
            .map(|(output, prompt)| test_local_request(prompt, output.clone(), 0.4))
            .collect();
        let memory = MemorySnapshot {
            active_bytes: 100,
            cache_bytes: 20,
            peak_bytes: 200,
        };
        let sample = LocalParallelSample::new(
            1,
            "isolated-serial_then_batched-cohort",
            LocalParallelCohort::isolated_serial(isolated, memory),
            LocalParallelCohort::batched(0.3, 0.4, batched, Vec::new(), memory),
        );
        (prompts, sample)
    }

    fn test_parallel_request(
        request: usize,
        prompt_tokens: usize,
        output_tokens: usize,
        output_sha256: &str,
        client_round_trip_seconds: f64,
    ) -> HttpParallelRequestSample {
        HttpParallelRequestSample {
            request,
            http_status: 200,
            client_round_trip_seconds,
            client_output_tokens_per_second: rate(output_tokens, client_round_trip_seconds),
            client_overhead_seconds: 0.0,
            output_tokens,
            output_sha256: output_sha256.to_owned(),
            worker: WorkerTimings {
                prompt_tokens,
                output_tokens,
                template_seconds: 0.0,
                tokenization_seconds: 0.0,
                prefill_seconds: 0.1,
                ttft_seconds: 0.1,
                decode_seconds: 0.2,
                decode_tokens_per_second: 10.0,
                decode_tpot_seconds: Some(0.1),
                detokenization_seconds: 0.0,
                worker_round_trip_seconds: 0.3,
                queue_seconds: None,
            },
        }
    }

    fn test_parallel_sample(
        serial_hashes: &[&str],
        concurrent_hashes: &[&str],
        prompt_tokens: &[usize],
    ) -> HttpParallelSample {
        let serial = serial_hashes
            .iter()
            .zip(prompt_tokens)
            .enumerate()
            .map(|(request, (hash, prompt_tokens))| {
                test_parallel_request(request + 1, *prompt_tokens, 2, hash, 0.5)
            })
            .collect();
        let concurrent = concurrent_hashes
            .iter()
            .zip(prompt_tokens)
            .enumerate()
            .map(|(request, (hash, prompt_tokens))| {
                test_parallel_request(request + 1, *prompt_tokens, 2, hash, 0.5)
            })
            .collect();
        HttpParallelSample::new(
            1,
            HttpParallelCohort::new(1.0, serial),
            HttpParallelCohort::new(0.5, concurrent),
        )
    }

    #[test]
    fn local_parallel_prompts_have_distinct_seeds_prefixes_ids_and_hashes() {
        let prompts = local_parallel_prompts(32, u64::MAX - 1, 2, None).unwrap();
        assert_eq!(prompts.len(), 2);
        assert_eq!(prompts[0].seed, u64::MAX - 1);
        assert_eq!(prompts[1].seed, u64::MAX);
        assert_eq!(prompts[0].request, 1);
        assert_eq!(prompts[1].request, 2);
        assert!(prompts.iter().all(|prompt| {
            prompt.prompt_ids.len() == 32
                && prompt.prompt_prefix_ids.len() == LOCAL_PARALLEL_PREFIX_TOKENS
                && prompt.prompt_sha256 == token_ids_sha256(&prompt.prompt_ids)
                && prompt.prompt_prefix_sha256 == token_ids_sha256(&prompt.prompt_prefix_ids)
        }));
        assert_ne!(prompts[0].prompt_prefix_ids, prompts[1].prompt_prefix_ids);
        assert_ne!(prompts[0].prompt_ids, prompts[1].prompt_ids);
        assert_ne!(prompts[0].prompt_sha256, prompts[1].prompt_sha256);
        assert_eq!(
            prompts[0].prompt_ids,
            deterministic_prompt(32, u64::MAX - 1)
        );
        assert_eq!(prompts[1].prompt_ids, deterministic_prompt(32, u64::MAX));
        assert!(local_parallel_prompts(32, u64::MAX, 2, None).is_err());
    }

    #[test]
    fn local_parallel_shared_prefixes_preserve_distinct_seeded_suffixes() {
        let prompts = local_parallel_prompts(32, 40, 4, Some(20)).unwrap();
        let shared = &prompts[0].prompt_ids[..20];
        for prompt in &prompts {
            let original = deterministic_prompt(32, prompt.seed);
            assert_eq!(&prompt.prompt_ids[..20], shared);
            assert_eq!(&prompt.prompt_ids[20..], &original[20..]);
            assert_eq!(prompt.prompt_prefix_ids, prompts[0].prompt_prefix_ids);
            assert_eq!(
                prompt.prompt_prefix_sha256,
                token_ids_sha256(&prompt.prompt_prefix_ids)
            );
            assert_eq!(prompt.prompt_sha256, token_ids_sha256(&prompt.prompt_ids));
        }
        assert_eq!(prompts[0].prompt_ids, deterministic_prompt(32, 40));
        assert_eq!(
            prompts
                .iter()
                .map(|prompt| &prompt.prompt_ids[20..])
                .collect::<BTreeSet<_>>()
                .len(),
            4
        );
        assert_eq!(
            prompts
                .iter()
                .map(|prompt| &prompt.prompt_ids)
                .collect::<BTreeSet<_>>()
                .len(),
            4
        );
    }

    #[test]
    fn local_parallel_shared_prefix_validation_rejects_invalid_ranges_and_combinations() {
        let mut config = test_local_config(2);
        config.shared_prefix = Some(31);
        assert!(config.validate().is_ok());
        for invalid in [0, 32, 33, usize::MAX] {
            config.shared_prefix = Some(invalid);
            assert!(
                config.validate().is_err(),
                "shared prefix {invalid} must be rejected"
            );
        }
        assert!(local_parallel_prompts(32, 0, 2, Some(32)).is_err());

        let mut single = test_local_config(1);
        single.shared_prefix = Some(1);
        let error = single.validate().unwrap_err().to_string();
        assert!(error.contains("requires --parallel 2 or 4"), "{error}");

        let mut missing_length = test_local_config(2);
        missing_length.prompt_tokens = None;
        missing_length.shared_prefix = Some(1);
        let error = missing_length.validate().unwrap_err().to_string();
        assert!(error.contains("requires --prompt-tokens"), "{error}");
    }

    #[test]
    fn local_parallel_settings_label_shared_and_distinct_no_cache_scenarios() {
        let mut config = test_local_config(2);
        config.shared_prefix = Some(20);
        let prompts = local_parallel_prompts(32, config.prompt_seed, 2, Some(20)).unwrap();
        let shared = serde_json::to_value(local_parallel_settings(&config, prompts)).unwrap();
        assert_eq!(shared["shared_prefix"].as_u64(), Some(20));
        assert_eq!(
            shared["cache_scenario"].as_str(),
            Some("shared-prefix-no-prefix-cache")
        );

        config.shared_prefix = None;
        let prompts = local_parallel_prompts(32, config.prompt_seed, 2, None).unwrap();
        let distinct = serde_json::to_value(local_parallel_settings(&config, prompts)).unwrap();
        assert!(distinct["shared_prefix"].is_null());
        assert_eq!(
            distinct["cache_scenario"].as_str(),
            Some("distinct-prefix-no-prefix-cache")
        );
    }

    #[test]
    fn local_parallel_validation_rejects_unsupported_inputs_before_model_loading() {
        assert!(test_local_config(1).validate().is_ok());
        assert!(test_local_config(2).validate().is_ok());
        assert!(test_local_config(4).validate().is_ok());
        assert!(test_local_config(3).validate().is_err());

        let mut config = test_local_config(2);
        config.speculation = SpeculationMode::NextN;
        let error = config.validate().unwrap_err().to_string();
        assert!(error.contains("only --speculation off"), "{error}");
        config.speculation = SpeculationMode::DFlash;
        assert!(config.validate().is_err());

        let mut config = test_local_config(2);
        config.prompt = Some("hello".to_owned());
        config.prompt_tokens = None;
        let error = config.validate().unwrap_err().to_string();
        assert!(error.contains("requires --prompt-tokens"), "{error}");
        assert!(error.contains("does not support text --prompt"), "{error}");

        let mut config = test_local_config(2);
        config.prompt_tokens = Some(0);
        assert!(config.validate().is_err());
        config.prompt_tokens = Some(32);
        config.max_tokens = 0;
        assert!(config.validate().is_err());
        config.max_tokens = 4;
        config.prefill_chunk_size = Some(0);
        assert!(config.validate().is_err());
        config.prefill_chunk_size = Some(32);
        config.samples = 0;
        assert!(config.validate().is_err());

        let mut single = test_local_config(1);
        single.prompt = Some("hello".to_owned());
        single.prompt_tokens = None;
        single.speculation = SpeculationMode::NextN;
        assert!(single.validate().is_ok());
    }

    #[test]
    fn local_parallel_order_is_abba_across_warmup_and_sample_boundary() {
        let orders = (0..8)
            .map(|sequence| {
                if isolated_serial_first(sequence) {
                    "isolated-serial_then_batched-cohort"
                } else {
                    "batched-cohort_then_isolated-serial"
                }
            })
            .collect::<Vec<_>>();
        assert_eq!(
            orders,
            [
                "isolated-serial_then_batched-cohort",
                "batched-cohort_then_isolated-serial",
                "batched-cohort_then_isolated-serial",
                "isolated-serial_then_batched-cohort",
                "isolated-serial_then_batched-cohort",
                "batched-cohort_then_isolated-serial",
                "batched-cohort_then_isolated-serial",
                "isolated-serial_then_batched-cohort",
            ]
        );
    }

    #[test]
    fn local_parallel_aggregation_uses_serial_sum_and_batched_wall() {
        let prompts = local_parallel_prompts(12, 20, 2, None).unwrap();
        let isolated = vec![
            test_local_request(&prompts[0], vec![1, 2], 0.25),
            test_local_request(&prompts[1], vec![3, 4, 5], 0.75),
        ];
        let mut batched = vec![
            test_local_request(&prompts[0], vec![1, 2], 0.45),
            test_local_request(&prompts[1], vec![3, 4, 5], 0.5),
        ];
        batched[0].stopped_on_eos = true;
        batched[0].early_eos = true;
        let memory = MemorySnapshot {
            active_bytes: 100,
            cache_bytes: 20,
            peak_bytes: 200,
        };
        let sample = LocalParallelSample::new(
            1,
            "isolated-serial_then_batched-cohort",
            LocalParallelCohort::isolated_serial(isolated, memory),
            LocalParallelCohort::batched(0.4, 0.5, batched, Vec::new(), memory),
        );

        assert_eq!(sample.isolated_serial.wall_seconds, 1.0);
        assert_eq!(sample.isolated_serial.request_end_to_end_sum_seconds, 1.0);
        assert_eq!(sample.isolated_serial.prefill_seconds, Some(0.2));
        assert_eq!(sample.isolated_serial.total_prompt_tokens, 24);
        assert_eq!(sample.isolated_serial.total_output_tokens, 5);
        assert_eq!(
            sample.isolated_serial.aggregate_output_tokens_per_second,
            5.0
        );
        assert_eq!(sample.batched_cohort.batch_wall_seconds, Some(0.4));
        assert_eq!(sample.batched_cohort.wall_seconds, 0.5);
        assert_eq!(sample.batched_cohort.request_end_to_end_sum_seconds, 0.95);
        assert_eq!(sample.batched_cohort.prefill_seconds, Some(0.1));
        assert_eq!(sample.batched_cohort.request_prefill_seconds_sum, Some(0.2));
        assert_eq!(sample.batched_cohort.total_prompt_tokens, 24);
        assert_eq!(sample.batched_cohort.total_output_tokens, 5);
        assert_eq!(sample.batched_cohort.early_eos_requests, 1);
        assert_eq!(
            sample.batched_cohort.aggregate_output_tokens_per_second,
            10.0
        );
        assert_eq!(sample.latency_ratio_batched_over_isolated_serial, 0.5);
        assert_eq!(sample.throughput_ratio_batched_over_isolated_serial, 2.0);
        assert_eq!(sample.batched_cohort.active_memory_bytes, 100);
        assert_eq!(sample.batched_cohort.cache_memory_bytes, 20);
        assert_eq!(sample.batched_cohort.peak_memory_bytes, 200);
    }

    #[test]
    fn local_parallel_json_serializes_decode_steps_only_for_batched_cohorts() {
        let (_, mut sample) =
            test_local_parallel_sample(&[vec![1, 2], vec![3, 4]], &[vec![1, 2], vec![3, 4]]);
        sample.batched_cohort.decode_steps = vec![BatchStepObservation {
            sequence: 0,
            elapsed_seconds: 0.125,
            sacrificial_decode_seconds: 0.25,
            consume_seconds: 0.001,
            forward_seconds: 0.09,
            readback_seconds: 0.034,
            candidate_construction_seconds: 0.002,
            evaluate_seconds: 0.02,
            host_copy_seconds: 0.01,
            candidate_drop_seconds: 0.001,
            logits_drop_seconds: 0.001,
            active_requests: 2,
            emitted: vec![
                BatchToken {
                    request_id: 0,
                    token: 41,
                },
                BatchToken {
                    request_id: 1,
                    token: 42,
                },
            ],
            completed: vec![1],
        }];

        let json = serde_json::to_value(&sample).unwrap();
        assert_eq!(
            json["isolated_serial"]["decode_steps"],
            serde_json::json!([])
        );
        assert_eq!(
            json["batched_cohort"]["decode_steps"],
            serde_json::json!([{
                "sequence": 0,
                "elapsed_seconds": 0.125,
                "sacrificial_decode_seconds": 0.25,
                "consume_seconds": 0.001,
                "forward_seconds": 0.09,
                "readback_seconds": 0.034,
                "candidate_construction_seconds": 0.002,
                "evaluate_seconds": 0.02,
                "host_copy_seconds": 0.01,
                "candidate_drop_seconds": 0.001,
                "logits_drop_seconds": 0.001,
                "active_requests": 2,
                "emitted": [
                    {"request_id": 0, "token": 41},
                    {"request_id": 1, "token": 42}
                ],
                "completed": [1]
            }])
        );
    }

    #[test]
    fn local_parallel_oracle_checks_each_prompt_batched_output_and_repeats() {
        let (prompts, first) =
            test_local_parallel_sample(&[vec![1, 2], vec![3, 4]], &[vec![1, 2], vec![3, 4]]);
        let (_, second) =
            test_local_parallel_sample(&[vec![1, 2], vec![3, 4]], &[vec![1, 2], vec![3, 4]]);
        let mut expected = vec![None, None];
        validate_local_parallel_sample(&first, &prompts, "warmup 1", &mut expected).unwrap();
        validate_local_parallel_sample(&second, &prompts, "sample 1", &mut expected).unwrap();
        let repeatability = local_parallel_repeatability(&prompts, &[first], &[second]);
        assert!(repeatability.iter().all(|entry| {
            entry.repeatability.all_outputs_match
                && entry.repeatability.measured_sample_hashes_match
                && entry.repeatability.unique_output_hashes == 1
        }));

        let (_, batched_mismatch) =
            test_local_parallel_sample(&[vec![1, 2], vec![3, 4]], &[vec![1, 2], vec![3, 9]]);
        let error =
            validate_local_parallel_sample(&batched_mismatch, &prompts, "sample 2", &mut expected)
                .unwrap_err()
                .to_string();
        assert!(error.contains("request 2"), "{error}");
        assert!(
            error.contains("batched-cohort output hash mismatch"),
            "{error}"
        );
        assert!(error.contains("exact-prompt isolated-serial"), "{error}");

        let (_, repeat_mismatch) =
            test_local_parallel_sample(&[vec![1, 2], vec![3, 9]], &[vec![1, 2], vec![3, 9]]);
        let error =
            validate_local_parallel_sample(&repeat_mismatch, &prompts, "sample 3", &mut expected)
                .unwrap_err()
                .to_string();
        assert!(error.contains("request 2"), "{error}");
        assert!(error.contains("repeatability mismatch"), "{error}");
    }

    #[test]
    fn deterministic_prompt_is_repeatable_seeded_and_in_vocabulary() {
        let prompt = deterministic_prompt(128, 0);
        assert_eq!(prompt.len(), 128);
        assert_eq!(prompt, deterministic_prompt(128, 0));
        assert_ne!(prompt, deterministic_prompt(128, 1));
        assert!(prompt.iter().all(|&token| token < VOCAB_SIZE));
        assert_eq!(&prompt[..4], &[100783, 9972, 106831, 107500]);
    }

    #[test]
    fn deterministic_prompt_covers_dsa_boundary_lengths() {
        let dense = deterministic_prompt(2048, 0);
        let sparse = deterministic_prompt(2049, 0);
        assert_eq!(dense.len(), 2048);
        assert_eq!(sparse.len(), 2049);
        assert_eq!(&sparse[..2048], dense);
        assert_ne!(sparse[2048], dense[2047]);
        assert_eq!(dense, deterministic_prompt(2048, 0));
        assert_eq!(sparse, deterministic_prompt(2049, 0));
    }

    #[test]
    fn token_hash_uses_little_endian_u32_ids() {
        assert_eq!(
            token_ids_sha256(&[]),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        assert_eq!(
            token_ids_sha256(&[1]),
            "67abdd721024f0ff4e0b3f4c2fc13bc5bad42d0b7851d456d88d203d15aaa450"
        );
    }

    #[test]
    fn summaries_report_min_median_mean_and_max() {
        assert_eq!(
            summarize([3.0, 1.0, 2.0]).unwrap(),
            MetricSummary {
                min: 1.0,
                median: 2.0,
                mean: 2.0,
                max: 3.0,
            }
        );
        assert_eq!(summarize([4.0, 1.0, 3.0, 2.0]).unwrap().median, 2.5);
        assert_eq!(summarize([]), None);
    }

    #[test]
    fn parses_content_length_and_chunked_http_responses() {
        let response =
            parse_http_response(b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\n\r\n{}").unwrap();
        assert_eq!(response.status, 200);
        assert_eq!(response.body, b"{}");

        let response = parse_http_response(
            b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n1\r\n{\r\n1\r\n}\r\n0\r\n\r\n",
        )
        .unwrap();
        assert_eq!(response.body, b"{}");
    }

    #[test]
    fn http_client_performs_a_real_tcp_exchange() {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let address = listener.local_addr().unwrap();
        let server = std::thread::spawn(move || {
            let (mut stream, _) = listener.accept().unwrap();
            let mut request = Vec::new();
            let mut buffer = [0_u8; 1024];
            while !request.ends_with(b"{\"prompt\":\"hello\"}") {
                let count = stream.read(&mut buffer).unwrap();
                assert!(count > 0, "client closed before sending its JSON body");
                request.extend_from_slice(&buffer[..count]);
            }
            let request = String::from_utf8_lossy(&request);
            assert!(request.starts_with("POST /v1/chat/completions HTTP/1.1\r\n"));
            assert!(request.ends_with("{\"prompt\":\"hello\"}"));
            stream
                .write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\nConnection: close\r\n\r\n{}")
                .unwrap();
        });
        let endpoint =
            HttpEndpoint::parse(&format!("http://{address}/v1/chat/completions")).unwrap();

        let response = post_json(&endpoint, b"{\"prompt\":\"hello\"}").unwrap();

        server.join().unwrap();
        assert_eq!(response.status, 200);
        assert_eq!(response.body, b"{}");
    }

    #[test]
    fn http_url_parser_does_not_treat_direct_generation_as_networking() {
        assert!(HttpEndpoint::parse("https://localhost:8000/v1/chat/completions").is_err());
        let endpoint = HttpEndpoint::parse("http://127.0.0.1:8000/v1/chat/completions").unwrap();
        assert_eq!(endpoint.host, "127.0.0.1");
        assert_eq!(endpoint.port, 8000);
        assert_eq!(endpoint.path, "/v1/chat/completions");
    }

    #[test]
    fn parallel_http_bodies_have_distinct_fixed_width_prefixes() {
        let (prefixes, prompts, bodies) = parallel_request_bodies(&test_http_config(4)).unwrap();
        assert_eq!(
            prefixes,
            [
                "[giga-request-00] ",
                "[giga-request-01] ",
                "[giga-request-02] ",
                "[giga-request-03] ",
            ]
        );
        assert!(
            prefixes
                .iter()
                .all(|prefix| prefix.len() == prefixes[0].len())
        );
        assert_eq!(prompts[0], "[giga-request-00] hello");
        assert_eq!(prompts[3], "[giga-request-03] hello");
        assert_eq!(bodies.iter().collect::<BTreeSet<_>>().len(), 4);
        for (body, prompt) in bodies.iter().zip(&prompts) {
            let body: Value = serde_json::from_slice(body).unwrap();
            assert_eq!(body.pointer("/messages/0/content").unwrap(), prompt);
        }
    }

    #[test]
    fn parallel_http_aggregation_distinguishes_cohorts_and_requests() {
        let serial = HttpParallelCohort::new(
            1.0,
            vec![
                test_parallel_request(1, 12, 4, "a", 0.25),
                test_parallel_request(2, 12, 6, "b", 0.75),
            ],
        );
        let concurrent = HttpParallelCohort::new(
            0.5,
            vec![
                test_parallel_request(1, 12, 4, "a", 0.4),
                test_parallel_request(2, 12, 6, "b", 0.5),
            ],
        );
        let sample = HttpParallelSample::new(1, serial, concurrent);

        assert_eq!(sample.serial.total_output_tokens, 10);
        assert_eq!(sample.serial.request_round_trip_sum_seconds, 1.0);
        assert_eq!(sample.serial.aggregate_output_tokens_per_second, 10.0);
        assert_eq!(sample.concurrent.total_output_tokens, 10);
        assert_eq!(sample.concurrent.request_round_trip_sum_seconds, 0.9);
        assert_eq!(sample.concurrent.aggregate_output_tokens_per_second, 20.0);
        assert_eq!(sample.concurrent.requests[0].client_round_trip_seconds, 0.4);
        assert_eq!(sample.concurrent.requests[1].worker.ttft_seconds, 0.1);
        assert_eq!(sample.latency_ratio_concurrent_over_serial, 0.5);
        assert_eq!(sample.throughput_ratio_concurrent_over_serial, 2.0);
    }

    #[test]
    fn parallel_http_rejects_unequal_primary_cohort_prompt_tokens() {
        let equal = test_parallel_sample(&["a", "b"], &["a", "b"], &[12, 12]);
        assert!(validate_parallel_prompt_tokens(&equal.serial, &equal.concurrent).is_ok());

        let unequal = test_parallel_sample(&["a", "b"], &["a", "b"], &[12, 13]);
        let error = validate_parallel_prompt_tokens(&unequal.serial, &unequal.concurrent)
            .unwrap_err()
            .to_string();
        assert!(error.contains("equal WorkerTimings.prompt_tokens"));
        assert!(error.contains("controlled equal-length inputs"));
        assert!(error.contains("12") && error.contains("13"));
    }

    #[test]
    fn parallel_http_hashes_match_per_prompt_and_isolated_serial_baseline() {
        let first = test_parallel_sample(&["hash-a", "hash-b"], &["hash-a", "hash-b"], &[12, 12]);
        let second = test_parallel_sample(&["hash-a", "hash-b"], &["hash-a", "hash-b"], &[12, 12]);
        let prefixes = vec!["prefix-a".to_owned(), "prefix-b".to_owned()];
        let prompts = vec!["prompt-a".to_owned(), "prompt-b".to_owned()];
        let mut expected = vec![None, None];
        validate_parallel_sample(&first, &prefixes, &prompts, "warmup 1", &mut expected).unwrap();
        validate_parallel_sample(&second, &prefixes, &prompts, "sample 1", &mut expected).unwrap();

        let repeatability = http_parallel_repeatability(&prefixes, &prompts, &[first], &[second]);
        assert_eq!(repeatability.len(), 2);
        assert!(repeatability.iter().all(|entry| {
            entry.repeatability.all_outputs_match
                && entry.repeatability.measured_sample_hashes_match
                && entry.repeatability.unique_output_hashes == 1
        }));

        let concurrent_mismatch =
            test_parallel_sample(&["hash-a", "hash-b"], &["hash-a", "hash-x"], &[12, 12]);
        let error = validate_parallel_sample(
            &concurrent_mismatch,
            &prefixes,
            &prompts,
            "sample 2",
            &mut expected,
        )
        .unwrap_err()
        .to_string();
        assert!(error.contains("request 2"));
        assert!(error.contains("isolated serial hash hash-b"));

        let repeat_mismatch =
            test_parallel_sample(&["hash-a", "hash-x"], &["hash-a", "hash-x"], &[12, 12]);
        let error = validate_parallel_sample(
            &repeat_mismatch,
            &prefixes,
            &prompts,
            "sample 3",
            &mut expected,
        )
        .unwrap_err()
        .to_string();
        assert!(error.contains("request 2"));
        assert!(error.contains("repeatability mismatch"));
    }
}
