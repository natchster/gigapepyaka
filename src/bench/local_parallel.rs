use std::{
    collections::{BTreeMap, BTreeSet},
    path::PathBuf,
    time::Instant,
};

use anyhow::{Context, Result, bail};
use mlx_rs::memory;
use serde::Serialize;

use super::{
    LocalBenchmarkConfig, MemorySnapshot,
    common::{
        BenchmarkSettings, MetricSummary, Repeatability, gib, insert_summary, print_repeatability,
        print_summaries, rate, ratio, repeatability, save_report, validate_parallel_count,
        validate_shared_prefix,
    },
    deterministic_prompt, token_ids_sha256,
};
use crate::{
    batch::{BatchRequest, BatchResult, BatchStepObservation},
    engine::{DEFAULT_PREFILL_CHUNK_SIZE, GigaChat4},
    moe::MoeBackend,
    speculation::SpeculationMode,
    tokenizer::LocalTokenizer,
};

pub(super) const LOCAL_PARALLEL_PREFIX_TOKENS: usize = 16;

#[derive(Debug, Clone, Serialize)]
pub(super) struct LocalParallelPrompt {
    pub(super) request: usize,
    pub(super) seed: u64,
    pub(super) prompt_tokens: usize,
    pub(super) prompt_prefix_ids: Vec<u32>,
    pub(super) prompt_prefix_sha256: String,
    pub(super) prompt_sha256: String,
    pub(super) prompt_ids: Vec<u32>,
}

#[derive(Debug, Serialize)]
pub(super) struct LocalParallelSettings {
    #[serde(flatten)]
    pub(super) common: BenchmarkSettings,
    pub(super) parallel: usize,
    pub(super) shared_prefix: Option<usize>,
    pub(super) cache_scenario: &'static str,
    pub(super) execution_order: &'static str,
    pub(super) serial_wall_definition: &'static str,
    pub(super) input_timing: &'static str,
    pub(super) end_to_end_definition: &'static str,
    pub(super) memory_scope: &'static str,
    pub(super) requests: Vec<LocalParallelPrompt>,
}

#[derive(Debug, Serialize)]
pub(super) struct LocalParallelRequestSample {
    pub(super) request: usize,
    pub(super) prompt_tokens: usize,
    pub(super) prompt_sha256: String,
    pub(super) output_tokens: usize,
    pub(super) stopped_on_eos: bool,
    pub(super) early_eos: bool,
    pub(super) cancelled: bool,
    pub(super) template_seconds: f64,
    pub(super) tokenization_seconds: f64,
    pub(super) prefill_seconds: Option<f64>,
    pub(super) ttft_seconds: Option<f64>,
    pub(super) prefill_tokens_per_second: Option<f64>,
    pub(super) decode_seconds: Option<f64>,
    pub(super) decode_tokens_per_second: Option<f64>,
    pub(super) decode_tpot_seconds: Option<f64>,
    pub(super) worker_output_tokens_per_second: Option<f64>,
    pub(super) detokenization_seconds: f64,
    pub(super) end_to_end_seconds: f64,
    pub(super) end_to_end_output_tokens_per_second: f64,
    pub(super) output_sha256: String,
    pub(super) output_ids: Vec<u32>,
    pub(super) output_text: String,
}

impl LocalParallelRequestSample {
    pub(super) fn new(
        request: usize,
        prompt: &LocalParallelPrompt,
        result: BatchResult,
        max_tokens: usize,
        detokenization_seconds: f64,
        end_to_end_seconds: f64,
        output_text: String,
    ) -> Self {
        let output_tokens = result.output_ids.len();
        let worker_seconds = result
            .prefill_seconds
            .zip(result.decode_seconds)
            .map(|(prefill, decode)| prefill + decode);
        Self {
            request,
            prompt_tokens: prompt.prompt_tokens,
            prompt_sha256: prompt.prompt_sha256.clone(),
            output_tokens,
            stopped_on_eos: result.stopped_on_eos,
            early_eos: result.stopped_on_eos && output_tokens < max_tokens,
            cancelled: result.cancelled,
            template_seconds: 0.0,
            tokenization_seconds: 0.0,
            prefill_seconds: result.prefill_seconds,
            ttft_seconds: result.time_to_first_token_seconds,
            prefill_tokens_per_second: result.prefill_tokens_per_second,
            decode_seconds: result.decode_seconds,
            decode_tokens_per_second: result.decode_tokens_per_second,
            decode_tpot_seconds: result.time_per_output_token_seconds,
            worker_output_tokens_per_second: worker_seconds
                .map(|seconds| rate(output_tokens, seconds)),
            detokenization_seconds,
            end_to_end_seconds,
            end_to_end_output_tokens_per_second: rate(output_tokens, end_to_end_seconds),
            output_sha256: token_ids_sha256(&result.output_ids),
            output_ids: result.output_ids,
            output_text,
        }
    }
}

#[derive(Debug, Serialize)]
pub(super) struct LocalParallelCohort {
    pub(super) wall_seconds: f64,
    pub(super) batch_wall_seconds: Option<f64>,
    pub(super) request_end_to_end_sum_seconds: f64,
    pub(super) total_prompt_tokens: usize,
    pub(super) prefill_seconds: Option<f64>,
    pub(super) request_prefill_seconds_sum: Option<f64>,
    pub(super) aggregate_prefill_tokens_per_second: Option<f64>,
    pub(super) total_output_tokens: usize,
    pub(super) aggregate_output_tokens_per_second: f64,
    pub(super) early_eos_requests: usize,
    pub(super) active_memory_bytes: usize,
    pub(super) cache_memory_bytes: usize,
    pub(super) peak_memory_bytes: usize,
    pub(super) decode_steps: Vec<BatchStepObservation>,
    pub(super) requests: Vec<LocalParallelRequestSample>,
}

impl LocalParallelCohort {
    pub(super) fn isolated_serial(
        requests: Vec<LocalParallelRequestSample>,
        memory: MemorySnapshot,
    ) -> Self {
        let wall_seconds = requests
            .iter()
            .map(|request| request.end_to_end_seconds)
            .sum();
        let prefill_seconds = optional_sum(requests.iter().map(|request| request.prefill_seconds));
        Self::new(
            wall_seconds,
            None,
            prefill_seconds,
            requests,
            Vec::new(),
            memory,
        )
    }

    pub(super) fn batched(
        batch_wall_seconds: f64,
        wall_seconds: f64,
        requests: Vec<LocalParallelRequestSample>,
        decode_steps: Vec<BatchStepObservation>,
        memory: MemorySnapshot,
    ) -> Self {
        let prefill_seconds = requests.first().and_then(|request| request.prefill_seconds);
        Self::new(
            wall_seconds,
            Some(batch_wall_seconds),
            prefill_seconds,
            requests,
            decode_steps,
            memory,
        )
    }

    pub(super) fn new(
        wall_seconds: f64,
        batch_wall_seconds: Option<f64>,
        prefill_seconds: Option<f64>,
        requests: Vec<LocalParallelRequestSample>,
        decode_steps: Vec<BatchStepObservation>,
        memory: MemorySnapshot,
    ) -> Self {
        let request_end_to_end_sum_seconds = requests
            .iter()
            .map(|request| request.end_to_end_seconds)
            .sum();
        let total_prompt_tokens = requests.iter().map(|request| request.prompt_tokens).sum();
        let request_prefill_seconds_sum =
            optional_sum(requests.iter().map(|request| request.prefill_seconds));
        let total_output_tokens = requests.iter().map(|request| request.output_tokens).sum();
        let early_eos_requests = requests.iter().filter(|request| request.early_eos).count();
        Self {
            wall_seconds,
            batch_wall_seconds,
            request_end_to_end_sum_seconds,
            total_prompt_tokens,
            prefill_seconds,
            request_prefill_seconds_sum,
            aggregate_prefill_tokens_per_second: prefill_seconds
                .map(|seconds| rate(total_prompt_tokens, seconds)),
            total_output_tokens,
            aggregate_output_tokens_per_second: rate(total_output_tokens, wall_seconds),
            early_eos_requests,
            active_memory_bytes: memory.active_bytes,
            cache_memory_bytes: memory.cache_bytes,
            peak_memory_bytes: memory.peak_bytes,
            decode_steps,
            requests,
        }
    }
}

#[derive(Debug, Serialize)]
pub(super) struct LocalParallelSample {
    pub(super) sample: usize,
    pub(super) execution_order: &'static str,
    pub(super) isolated_serial: LocalParallelCohort,
    pub(super) batched_cohort: LocalParallelCohort,
    pub(super) latency_ratio_batched_over_isolated_serial: f64,
    pub(super) throughput_ratio_batched_over_isolated_serial: f64,
}

impl LocalParallelSample {
    pub(super) fn new(
        sample: usize,
        execution_order: &'static str,
        isolated_serial: LocalParallelCohort,
        batched_cohort: LocalParallelCohort,
    ) -> Self {
        let latency_ratio_batched_over_isolated_serial =
            ratio(batched_cohort.wall_seconds, isolated_serial.wall_seconds);
        let throughput_ratio_batched_over_isolated_serial = ratio(
            batched_cohort.aggregate_output_tokens_per_second,
            isolated_serial.aggregate_output_tokens_per_second,
        );
        Self {
            sample,
            execution_order,
            isolated_serial,
            batched_cohort,
            latency_ratio_batched_over_isolated_serial,
            throughput_ratio_batched_over_isolated_serial,
        }
    }
}

#[derive(Debug, Serialize)]
pub(super) struct LocalParallelPromptRepeatability {
    pub(super) request: usize,
    pub(super) seed: u64,
    pub(super) prompt_sha256: String,
    pub(super) repeatability: Repeatability,
}

#[derive(Debug, Serialize)]
pub(super) struct LocalParallelBenchmarkReport {
    pub(super) schema_version: u32,
    pub(super) mode: &'static str,
    pub(super) model_dir: PathBuf,
    pub(super) model_load_seconds: f64,
    pub(super) model_active_memory_bytes: usize,
    pub(super) model_cache_memory_bytes: usize,
    pub(super) model_peak_memory_bytes: usize,
    pub(super) settings: LocalParallelSettings,
    pub(super) warmups: Vec<LocalParallelSample>,
    pub(super) samples: Vec<LocalParallelSample>,
    pub(super) summaries: BTreeMap<String, MetricSummary>,
    pub(super) repeatability: Vec<LocalParallelPromptRepeatability>,
}

#[derive(Debug, Clone)]
pub(super) struct LocalOutputOracle {
    pub(super) output_sha256: String,
    pub(super) output_ids: Vec<u32>,
}

pub(super) fn run_local_parallel(config: LocalBenchmarkConfig) -> Result<()> {
    let prompts = local_parallel_prompts(
        config
            .prompt_tokens
            .expect("validated parallel prompt length"),
        config.prompt_seed,
        config.parallel,
        config.shared_prefix,
    )?;
    let load_start = Instant::now();
    let model = GigaChat4::load_with_speculation(
        &config.model_dir,
        config.moe_backend,
        SpeculationMode::Off,
    )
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

    let mut expected_outputs = vec![None; prompts.len()];
    let mut warmups = Vec::with_capacity(config.warmups);
    for warmup in 0..config.warmups {
        let label = format!("local parallel warmup {}", warmup + 1);
        let sample =
            local_parallel_sample(&model, &tokenizer, &config, &prompts, warmup + 1, warmup)
                .with_context(|| format!("{label} failed"))?;
        validate_local_parallel_sample(&sample, &prompts, &label, &mut expected_outputs)?;
        warmups.push(sample);
    }
    let mut samples = Vec::with_capacity(config.samples);
    for sample in 0..config.samples {
        let label = format!("local parallel sample {}", sample + 1);
        let measured = local_parallel_sample(
            &model,
            &tokenizer,
            &config,
            &prompts,
            sample + 1,
            config.warmups + sample,
        )
        .with_context(|| format!("{label} failed"))?;
        validate_local_parallel_sample(&measured, &prompts, &label, &mut expected_outputs)?;
        samples.push(measured);
    }

    let summaries = local_parallel_summaries(&samples);
    let repeatability = local_parallel_repeatability(&prompts, &warmups, &samples);
    let report = LocalParallelBenchmarkReport {
        schema_version: 5,
        mode: "local-parallel-isolated-serial-vs-batched-cohort",
        model_dir: config.model_dir.clone(),
        model_load_seconds,
        model_active_memory_bytes: model_memory.active_bytes,
        model_cache_memory_bytes: model_memory.cache_bytes,
        model_peak_memory_bytes: model_memory.peak_bytes,
        settings: local_parallel_settings(&config, prompts),
        warmups,
        samples,
        summaries,
        repeatability,
    };
    print_local_parallel_report(&report);
    save_report(&report, config.output.as_deref())
}

pub(super) fn local_parallel_settings(
    config: &LocalBenchmarkConfig,
    requests: Vec<LocalParallelPrompt>,
) -> LocalParallelSettings {
    LocalParallelSettings {
        common: BenchmarkSettings {
            prompt: None,
            prompt_tokens: config.prompt_tokens,
            prompt_seed: Some(config.prompt_seed),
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
            speculation: Some(SpeculationMode::Off),
        },
        parallel: config.parallel,
        shared_prefix: config.shared_prefix,
        cache_scenario: if config.shared_prefix.is_some() {
            "shared-prefix-no-prefix-cache"
        } else {
            "distinct-prefix-no-prefix-cache"
        },
        execution_order: "ABBA over combined warmups and measured samples",
        serial_wall_definition: "sum of independently observed one-request-alone end-to-end latencies, including detokenization",
        input_timing: "raw deterministic prompts are built once before timing; template and tokenization seconds are zero; walls include BatchRequest preparation and detokenization",
        end_to_end_definition: "isolated latency covers one request from preparation through its detokenization; batched latency covers the shared cohort start through each request's detokenization in stable request order after the batch returns",
        memory_scope: "process-global MLX active/cache/peak after each cohort; peak is reset at cohort start; no per-request memory is reported",
        requests,
    }
}

pub(super) fn local_parallel_prompts(
    prompt_tokens: usize,
    prompt_seed: u64,
    parallel: usize,
    shared_prefix: Option<usize>,
) -> Result<Vec<LocalParallelPrompt>> {
    validate_parallel_count(parallel)?;
    validate_shared_prefix(parallel, Some(prompt_tokens), shared_prefix)?;
    let mut prefixes = BTreeSet::new();
    let mut complete_prompts = BTreeSet::new();
    let mut prompts = Vec::with_capacity(parallel);
    for request in 0..parallel {
        let seed = prompt_seed
            .checked_add(u64::try_from(request).context("request index does not fit in u64")?)
            .context("parallel prompt seed derivation overflows u64")?;
        let prompt_ids = deterministic_prompt(prompt_tokens, seed);
        let prompt_prefix_ids =
            prompt_ids[..prompt_ids.len().min(LOCAL_PARALLEL_PREFIX_TOKENS)].to_vec();
        if !prefixes.insert(prompt_prefix_ids.clone()) {
            bail!(
                "parallel request {} has a duplicate deterministic prompt prefix; choose another --prompt-seed",
                request + 1
            );
        }
        if !complete_prompts.insert(prompt_ids.clone()) {
            bail!(
                "parallel request {} has duplicate deterministic prompt IDs; choose another --prompt-seed",
                request + 1
            );
        }
        prompts.push(LocalParallelPrompt {
            request: request + 1,
            seed,
            prompt_tokens,
            prompt_prefix_sha256: token_ids_sha256(&prompt_prefix_ids),
            prompt_prefix_ids,
            prompt_sha256: token_ids_sha256(&prompt_ids),
            prompt_ids,
        });
    }
    if let Some(shared_prefix) = shared_prefix {
        let shared_ids = prompts[0].prompt_ids[..shared_prefix].to_vec();
        let mut suffixes = BTreeSet::new();
        let mut complete_prompts = BTreeSet::new();
        for prompt in &mut prompts {
            prompt.prompt_ids[..shared_prefix].copy_from_slice(&shared_ids);
            if !suffixes.insert(prompt.prompt_ids[shared_prefix..].to_vec()) {
                bail!(
                    "parallel request {} has a duplicate deterministic prompt suffix; choose another --prompt-seed",
                    prompt.request
                );
            }
            if !complete_prompts.insert(prompt.prompt_ids.clone()) {
                bail!(
                    "parallel request {} has duplicate shared-prefix prompt IDs; choose another --prompt-seed",
                    prompt.request
                );
            }
            prompt.prompt_prefix_ids = prompt.prompt_ids
                [..prompt.prompt_ids.len().min(LOCAL_PARALLEL_PREFIX_TOKENS)]
                .to_vec();
            prompt.prompt_prefix_sha256 = token_ids_sha256(&prompt.prompt_prefix_ids);
            prompt.prompt_sha256 = token_ids_sha256(&prompt.prompt_ids);
        }
    }
    Ok(prompts)
}

pub(super) fn isolated_serial_first(sequence: usize) -> bool {
    matches!(sequence % 4, 0 | 3)
}

pub(super) fn local_parallel_sample(
    model: &GigaChat4,
    tokenizer: &LocalTokenizer,
    config: &LocalBenchmarkConfig,
    prompts: &[LocalParallelPrompt],
    sample: usize,
    sequence: usize,
) -> Result<LocalParallelSample> {
    let run_isolated = || local_parallel_isolated_serial(model, tokenizer, config, prompts);
    let run_batched = || local_parallel_batched(model, tokenizer, config, prompts);
    let isolated_first = isolated_serial_first(sequence);
    let (isolated_serial, batched_cohort) = if isolated_first {
        let isolated = run_isolated()?;
        let batched = run_batched()?;
        (isolated, batched)
    } else {
        let batched = run_batched()?;
        let isolated = run_isolated()?;
        (isolated, batched)
    };
    let execution_order = if isolated_first {
        "isolated-serial_then_batched-cohort"
    } else {
        "batched-cohort_then_isolated-serial"
    };
    Ok(LocalParallelSample::new(
        sample,
        execution_order,
        isolated_serial,
        batched_cohort,
    ))
}

pub(super) fn local_parallel_isolated_serial(
    model: &GigaChat4,
    tokenizer: &LocalTokenizer,
    config: &LocalBenchmarkConfig,
    prompts: &[LocalParallelPrompt],
) -> Result<LocalParallelCohort> {
    memory::reset_peak_memory().context("could not reset MLX peak memory")?;
    let mut requests = Vec::with_capacity(prompts.len());
    for (index, prompt) in prompts.iter().enumerate() {
        let end_to_end_start = Instant::now();
        let batch_request = [BatchRequest::new(
            prompt.prompt_ids.clone(),
            config.max_tokens,
            config.eos_token_id,
        )];
        let mut results = model
            .generate_batch_with_prefill_chunk_size(
                &batch_request,
                config
                    .prefill_chunk_size
                    .unwrap_or(DEFAULT_PREFILL_CHUNK_SIZE),
            )
            .with_context(|| format!("isolated request {} failed", index + 1))?;
        if results.len() != 1 || results[0].request_id != 0 {
            bail!(
                "isolated request {} returned an invalid batch result",
                index + 1
            );
        }
        let result = results.remove(0);
        let detokenization_start = Instant::now();
        let output_text = tokenizer
            .decode(&result.output_ids)
            .context("could not decode generated token IDs")?;
        let detokenization_seconds = detokenization_start.elapsed().as_secs_f64();
        let end_to_end_seconds = end_to_end_start.elapsed().as_secs_f64();
        requests.push(LocalParallelRequestSample::new(
            index + 1,
            prompt,
            result,
            config.max_tokens,
            detokenization_seconds,
            end_to_end_seconds,
            output_text,
        ));
    }
    let memory = MemorySnapshot::read()?;
    Ok(LocalParallelCohort::isolated_serial(requests, memory))
}

pub(super) fn local_parallel_batched(
    model: &GigaChat4,
    tokenizer: &LocalTokenizer,
    config: &LocalBenchmarkConfig,
    prompts: &[LocalParallelPrompt],
) -> Result<LocalParallelCohort> {
    memory::reset_peak_memory().context("could not reset MLX peak memory")?;
    let cohort_start = Instant::now();
    let batch_requests = prompts
        .iter()
        .map(|prompt| {
            BatchRequest::new(
                prompt.prompt_ids.clone(),
                config.max_tokens,
                config.eos_token_id,
            )
        })
        .collect::<Vec<_>>();
    let batch_start = Instant::now();
    let mut decode_steps = Vec::with_capacity(config.max_tokens);
    let mut results = model
        .generate_batch_with_step_callback(
            &batch_requests,
            config
                .prefill_chunk_size
                .unwrap_or(DEFAULT_PREFILL_CHUNK_SIZE),
            |observation| decode_steps.push(observation),
        )
        .context("batched batch generation failed")?;
    let batch_wall_seconds = batch_start.elapsed().as_secs_f64();
    if results.len() != prompts.len() {
        bail!(
            "batched batch returned {} results for {} requests",
            results.len(),
            prompts.len()
        );
    }
    results.sort_by_key(|result| result.request_id);
    let mut requests = Vec::with_capacity(prompts.len());
    for (index, (prompt, result)) in prompts.iter().zip(results).enumerate() {
        if result.request_id != index {
            bail!(
                "batched batch result request ID {} does not match stable request {}",
                result.request_id,
                index + 1
            );
        }
        let detokenization_start = Instant::now();
        let output_text = tokenizer
            .decode(&result.output_ids)
            .context("could not decode generated token IDs")?;
        let detokenization_seconds = detokenization_start.elapsed().as_secs_f64();
        let end_to_end_seconds = cohort_start.elapsed().as_secs_f64();
        requests.push(LocalParallelRequestSample::new(
            index + 1,
            prompt,
            result,
            config.max_tokens,
            detokenization_seconds,
            end_to_end_seconds,
            output_text,
        ));
    }
    let wall_seconds = cohort_start.elapsed().as_secs_f64();
    let memory = MemorySnapshot::read()?;
    Ok(LocalParallelCohort::batched(
        batch_wall_seconds,
        wall_seconds,
        requests,
        decode_steps,
        memory,
    ))
}

pub(super) fn optional_sum(values: impl IntoIterator<Item = Option<f64>>) -> Option<f64> {
    values
        .into_iter()
        .try_fold(0.0, |sum, value| value.map(|value| sum + value))
}

pub(super) fn validate_local_parallel_sample(
    sample: &LocalParallelSample,
    prompts: &[LocalParallelPrompt],
    label: &str,
    expected_outputs: &mut [Option<LocalOutputOracle>],
) -> Result<()> {
    if expected_outputs.len() != prompts.len()
        || sample.isolated_serial.requests.len() != prompts.len()
        || sample.batched_cohort.requests.len() != prompts.len()
    {
        bail!("{label}: parallel result count does not match the prompt count");
    }
    for (index, prompt) in prompts.iter().enumerate() {
        let isolated = &sample.isolated_serial.requests[index];
        let batched = &sample.batched_cohort.requests[index];
        if isolated.request != prompt.request || batched.request != prompt.request {
            bail!(
                "{label}: request {} is not in stable prompt order",
                prompt.request
            );
        }
        if isolated.prompt_sha256 != prompt.prompt_sha256
            || batched.prompt_sha256 != prompt.prompt_sha256
        {
            bail!(
                "{label}: request {} does not match its exact seeded prompt hash {}",
                prompt.request,
                prompt.prompt_sha256
            );
        }
        if isolated.cancelled || batched.cancelled {
            bail!(
                "{label}: request {} was unexpectedly cancelled",
                prompt.request
            );
        }
        for (cohort, request) in [("isolated-serial", isolated), ("batched-cohort", batched)] {
            let actual_hash = token_ids_sha256(&request.output_ids);
            if request.output_sha256 != actual_hash {
                bail!(
                    "{label}: {cohort} request {} has inconsistent output IDs and hash",
                    prompt.request
                );
            }
        }
        if batched.output_sha256 != isolated.output_sha256 {
            bail!(
                "{label}: batched-cohort output hash mismatch for request {} (seed {}, prompt hash {}): batched hash {} does not match exact-prompt isolated-serial hash {}",
                prompt.request,
                prompt.seed,
                prompt.prompt_sha256,
                batched.output_sha256,
                isolated.output_sha256
            );
        }
        if batched.output_ids != isolated.output_ids {
            bail!(
                "{label}: batched-cohort output IDs differ from exact-prompt isolated-serial IDs for request {} (seed {}, prompt hash {})",
                prompt.request,
                prompt.seed,
                prompt.prompt_sha256
            );
        }
        if let Some(expected) = &expected_outputs[index] {
            if expected.output_sha256 != isolated.output_sha256
                || expected.output_ids != isolated.output_ids
            {
                bail!(
                    "{label}: local output repeatability mismatch for request {} (seed {}, prompt hash {}): expected isolated-serial hash {}, got {}",
                    prompt.request,
                    prompt.seed,
                    prompt.prompt_sha256,
                    expected.output_sha256,
                    isolated.output_sha256
                );
            }
        } else {
            expected_outputs[index] = Some(LocalOutputOracle {
                output_sha256: isolated.output_sha256.clone(),
                output_ids: isolated.output_ids.clone(),
            });
        }
    }
    Ok(())
}

pub(super) fn local_parallel_summaries(
    samples: &[LocalParallelSample],
) -> BTreeMap<String, MetricSummary> {
    let mut summaries = BTreeMap::new();
    insert_summary(
        &mut summaries,
        "isolated_serial_wall_seconds",
        samples
            .iter()
            .map(|sample| sample.isolated_serial.wall_seconds),
    );
    insert_summary(
        &mut summaries,
        "isolated_serial_prefill_seconds",
        samples
            .iter()
            .filter_map(|sample| sample.isolated_serial.prefill_seconds),
    );
    insert_summary(
        &mut summaries,
        "isolated_serial_aggregate_prefill_tokens_per_second",
        samples
            .iter()
            .filter_map(|sample| sample.isolated_serial.aggregate_prefill_tokens_per_second),
    );
    insert_summary(
        &mut summaries,
        "isolated_serial_aggregate_output_tokens_per_second",
        samples
            .iter()
            .map(|sample| sample.isolated_serial.aggregate_output_tokens_per_second),
    );
    insert_summary(
        &mut summaries,
        "batched_cohort_batch_wall_seconds",
        samples
            .iter()
            .filter_map(|sample| sample.batched_cohort.batch_wall_seconds),
    );
    insert_summary(
        &mut summaries,
        "batched_cohort_wall_seconds",
        samples
            .iter()
            .map(|sample| sample.batched_cohort.wall_seconds),
    );
    insert_summary(
        &mut summaries,
        "batched_cohort_prefill_seconds",
        samples
            .iter()
            .filter_map(|sample| sample.batched_cohort.prefill_seconds),
    );
    insert_summary(
        &mut summaries,
        "batched_cohort_aggregate_prefill_tokens_per_second",
        samples
            .iter()
            .filter_map(|sample| sample.batched_cohort.aggregate_prefill_tokens_per_second),
    );
    insert_summary(
        &mut summaries,
        "batched_cohort_aggregate_output_tokens_per_second",
        samples
            .iter()
            .map(|sample| sample.batched_cohort.aggregate_output_tokens_per_second),
    );
    insert_summary(
        &mut summaries,
        "latency_ratio_batched_over_isolated_serial",
        samples
            .iter()
            .map(|sample| sample.latency_ratio_batched_over_isolated_serial),
    );
    insert_summary(
        &mut summaries,
        "throughput_ratio_batched_over_isolated_serial",
        samples
            .iter()
            .map(|sample| sample.throughput_ratio_batched_over_isolated_serial),
    );
    summaries
}

pub(super) fn local_parallel_repeatability(
    prompts: &[LocalParallelPrompt],
    warmups: &[LocalParallelSample],
    samples: &[LocalParallelSample],
) -> Vec<LocalParallelPromptRepeatability> {
    prompts
        .iter()
        .enumerate()
        .map(|(request, prompt)| {
            let mut warmup_hashes = Vec::new();
            let mut measured_hashes = Vec::new();
            for sample in warmups {
                warmup_hashes.push(
                    sample.isolated_serial.requests[request]
                        .output_sha256
                        .clone(),
                );
                warmup_hashes.push(
                    sample.batched_cohort.requests[request]
                        .output_sha256
                        .clone(),
                );
            }
            for sample in samples {
                measured_hashes.push(
                    sample.isolated_serial.requests[request]
                        .output_sha256
                        .clone(),
                );
                measured_hashes.push(
                    sample.batched_cohort.requests[request]
                        .output_sha256
                        .clone(),
                );
            }
            let repeatability =
                repeatability(&warmup_hashes, &measured_hashes, |hash| hash.as_str());
            LocalParallelPromptRepeatability {
                request: prompt.request,
                seed: prompt.seed,
                prompt_sha256: prompt.prompt_sha256.clone(),
                repeatability,
            }
        })
        .collect()
}

pub(super) fn print_local_parallel_report(report: &LocalParallelBenchmarkReport) {
    println!("mode: {}", report.mode);
    println!("parallel requests: {}", report.settings.parallel);
    println!("cache scenario: {}", report.settings.cache_scenario);
    if let Some(shared_prefix) = report.settings.shared_prefix {
        println!("shared prefix: {shared_prefix} raw token IDs");
    }
    println!("execution order: {}", report.settings.execution_order);
    println!("serial wall: {}", report.settings.serial_wall_definition);
    println!("speculation: off");
    println!("model load: {:.6} s", report.model_load_seconds);
    println!(
        "model memory: active {:.2} GiB, cache {:.2} GiB, peak {:.2} GiB",
        gib(report.model_active_memory_bytes),
        gib(report.model_cache_memory_bytes),
        gib(report.model_peak_memory_bytes)
    );
    for prompt in &report.settings.requests {
        println!(
            "request {}: seed {}, prompt tokens {}, prefix sha256 {}, prompt sha256 {}",
            prompt.request,
            prompt.seed,
            prompt.prompt_tokens,
            prompt.prompt_prefix_sha256,
            prompt.prompt_sha256
        );
    }
    for sample in &report.samples {
        println!(
            "sample {} execution order: {}",
            sample.sample, sample.execution_order
        );
        print_local_parallel_cohort("isolated-serial", &sample.isolated_serial);
        print_local_parallel_cohort("batched-cohort", &sample.batched_cohort);
        println!(
            "sample {}: batched-cohort/isolated-serial wall ratio {:.6}, aggregate throughput ratio {:.6}",
            sample.sample,
            sample.latency_ratio_batched_over_isolated_serial,
            sample.throughput_ratio_batched_over_isolated_serial
        );
    }
    print_summaries(&report.summaries);
    for repeatability in &report.repeatability {
        println!(
            "\nrequest {} seed {} prompt sha256 {} repeatability:",
            repeatability.request, repeatability.seed, repeatability.prompt_sha256
        );
        print_repeatability(&repeatability.repeatability);
    }
}

pub(super) fn print_local_parallel_cohort(label: &str, cohort: &LocalParallelCohort) {
    println!(
        "  {label}: wall {:.6} s, batch wall {:?} s, {} output tokens, {:.3} aggregate output tok/s, prefill {:?} s, {:?} aggregate prefill tok/s, early EOS {}, memory active/cache/peak {:.2}/{:.2}/{:.2} GiB",
        cohort.wall_seconds,
        cohort.batch_wall_seconds,
        cohort.total_output_tokens,
        cohort.aggregate_output_tokens_per_second,
        cohort.prefill_seconds,
        cohort.aggregate_prefill_tokens_per_second,
        cohort.early_eos_requests,
        gib(cohort.active_memory_bytes),
        gib(cohort.cache_memory_bytes),
        gib(cohort.peak_memory_bytes)
    );
    for request in &cohort.requests {
        println!(
            "  {label} request {}: end-to-end {:.6} s ({:.3} output tok/s), worker TTFT {:?} s, TPOT {:?} s, decode {:?} s, decode {:?} tok/s, worker output {:?} tok/s, detokenization {:.6} s, tokens {}, early EOS {}, sha256 {}",
            request.request,
            request.end_to_end_seconds,
            request.end_to_end_output_tokens_per_second,
            request.ttft_seconds,
            request.decode_tpot_seconds,
            request.decode_seconds,
            request.decode_tokens_per_second,
            request.worker_output_tokens_per_second,
            request.detokenization_seconds,
            request.output_tokens,
            request.early_eos,
            request.output_sha256
        );
    }
}
