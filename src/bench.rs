use std::{
    collections::{BTreeMap, BTreeSet},
    fs,
    io::{Read, Write},
    net::{TcpStream, ToSocketAddrs},
    path::{Path, PathBuf},
    sync::Barrier,
    thread,
    time::{Duration, Instant},
};

use anyhow::{Context, Result, anyhow, bail};
use mlx_rs::memory;
use serde::Serialize;
use serde_json::Value;
use sha2::{Digest, Sha256};

use crate::{
    batch::{BatchRequest, BatchResult, BatchStepObservation},
    engine::{DEFAULT_PREFILL_CHUNK_SIZE, GenerationResult, GigaChat4, VOCAB_SIZE},
    moe::MoeBackend,
    serve::WorkerTimings,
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
struct BenchmarkSettings {
    prompt: Option<String>,
    prompt_tokens: Option<usize>,
    prompt_seed: Option<u64>,
    samples: usize,
    warmups: usize,
    reasoning: bool,
    max_tokens: usize,
    prefill_chunk_size: Option<usize>,
    eos_token_id: Option<u32>,
    moe_backend: Option<String>,
    speculation: Option<SpeculationMode>,
}

#[derive(Debug, Clone, Copy, Serialize, PartialEq)]
pub struct MetricSummary {
    pub min: f64,
    pub median: f64,
    pub mean: f64,
    pub max: f64,
}

#[derive(Debug, Serialize)]
struct Repeatability {
    all_outputs_match: bool,
    unique_output_hashes: usize,
    measured_sample_hashes_match: bool,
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
        run_local_parallel(config)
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

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
struct ResourceSnapshot {
    page_faults: i64,
    page_ins: i64,
    context_switches: i64,
    threads: i64,
}

#[cfg(target_os = "macos")]
#[repr(C)]
#[derive(Default)]
struct ProcTaskInfo {
    virtual_size: u64,
    resident_size: u64,
    total_user: u64,
    total_system: u64,
    threads_user: u64,
    threads_system: u64,
    policy: i32,
    faults: i32,
    page_ins: i32,
    cow_faults: i32,
    messages_sent: i32,
    messages_received: i32,
    syscalls_mach: i32,
    syscalls_unix: i32,
    context_switches: i32,
    thread_count: i32,
    running_threads: i32,
    priority: i32,
}

#[cfg(target_os = "macos")]
#[link(name = "proc")]
unsafe extern "C" {
    fn proc_pidinfo(
        pid: std::os::raw::c_int,
        flavor: std::os::raw::c_int,
        arg: u64,
        buffer: *mut std::ffi::c_void,
        buffer_size: std::os::raw::c_int,
    ) -> std::os::raw::c_int;
}

fn generation_resource_snapshot() -> Option<ResourceSnapshot> {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if !*ENABLED.get_or_init(|| std::env::var_os("GIGA_PROFILE_RESOURCES").is_some()) {
        return None;
    }
    #[cfg(target_os = "macos")]
    {
        let mut info = ProcTaskInfo::default();
        // SAFETY: ProcTaskInfo has the macOS SDK layout, the buffer is valid for its full size,
        // and PROC_PIDTASKINFO (4) is the matching documented flavor.
        let size = unsafe {
            proc_pidinfo(
                std::process::id() as std::os::raw::c_int,
                4,
                0,
                &mut info as *mut ProcTaskInfo as *mut std::ffi::c_void,
                std::mem::size_of::<ProcTaskInfo>() as std::os::raw::c_int,
            )
        };
        if size != std::mem::size_of::<ProcTaskInfo>() as std::os::raw::c_int {
            return None;
        }
        return Some(ResourceSnapshot {
            page_faults: info.faults.into(),
            page_ins: info.page_ins.into(),
            context_switches: info.context_switches.into(),
            threads: info.thread_count.into(),
        });
    }
    #[cfg(not(target_os = "macos"))]
    {
        None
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
    let resources_before = generation_resource_snapshot();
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
    profile_generation_resources(sample, resources_before, generation_resource_snapshot());
    let generation_memory = MemorySnapshot::read()?;
    let detokenization_start = Instant::now();
    let output_text = tokenizer
        .decode(&generated.output_ids)
        .context("could not decode generated token IDs")?;
    let detokenization_seconds = detokenization_start.elapsed().as_secs_f64();
    let round_trip_seconds = round_trip_start.elapsed().as_secs_f64();
    Ok(local_sample_from_generation(
        sample,
        prompt_ids.len(),
        template_seconds,
        tokenization_seconds,
        generated,
        detokenization_seconds,
        round_trip_seconds,
        generation_memory,
        output_text,
    ))
}

fn local_sample_from_generation(
    sample: usize,
    prompt_tokens: usize,
    template_seconds: f64,
    tokenization_seconds: f64,
    generated: GenerationResult,
    detokenization_seconds: f64,
    round_trip_seconds: f64,
    memory: MemorySnapshot,
    output_text: String,
) -> LocalBenchmarkSample {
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

const LOCAL_PARALLEL_PREFIX_TOKENS: usize = 16;

#[derive(Debug, Clone, Serialize)]
struct LocalParallelPrompt {
    request: usize,
    seed: u64,
    prompt_tokens: usize,
    prompt_prefix_ids: Vec<u32>,
    prompt_prefix_sha256: String,
    prompt_sha256: String,
    prompt_ids: Vec<u32>,
}

#[derive(Debug, Serialize)]
struct LocalParallelSettings {
    #[serde(flatten)]
    common: BenchmarkSettings,
    parallel: usize,
    shared_prefix: Option<usize>,
    cache_scenario: &'static str,
    execution_order: &'static str,
    serial_wall_definition: &'static str,
    input_timing: &'static str,
    end_to_end_definition: &'static str,
    memory_scope: &'static str,
    requests: Vec<LocalParallelPrompt>,
}

#[derive(Debug, Serialize)]
struct LocalParallelRequestSample {
    request: usize,
    prompt_tokens: usize,
    prompt_sha256: String,
    output_tokens: usize,
    stopped_on_eos: bool,
    early_eos: bool,
    cancelled: bool,
    template_seconds: f64,
    tokenization_seconds: f64,
    prefill_seconds: Option<f64>,
    ttft_seconds: Option<f64>,
    prefill_tokens_per_second: Option<f64>,
    decode_seconds: Option<f64>,
    decode_tokens_per_second: Option<f64>,
    decode_tpot_seconds: Option<f64>,
    worker_output_tokens_per_second: Option<f64>,
    detokenization_seconds: f64,
    end_to_end_seconds: f64,
    end_to_end_output_tokens_per_second: f64,
    output_sha256: String,
    output_ids: Vec<u32>,
    output_text: String,
}

impl LocalParallelRequestSample {
    fn new(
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
struct LocalParallelCohort {
    wall_seconds: f64,
    batch_wall_seconds: Option<f64>,
    request_end_to_end_sum_seconds: f64,
    total_prompt_tokens: usize,
    prefill_seconds: Option<f64>,
    request_prefill_seconds_sum: Option<f64>,
    aggregate_prefill_tokens_per_second: Option<f64>,
    total_output_tokens: usize,
    aggregate_output_tokens_per_second: f64,
    early_eos_requests: usize,
    active_memory_bytes: usize,
    cache_memory_bytes: usize,
    peak_memory_bytes: usize,
    decode_steps: Vec<BatchStepObservation>,
    requests: Vec<LocalParallelRequestSample>,
}

impl LocalParallelCohort {
    fn isolated_serial(requests: Vec<LocalParallelRequestSample>, memory: MemorySnapshot) -> Self {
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

    fn batched(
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

    fn new(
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
struct LocalParallelSample {
    sample: usize,
    execution_order: &'static str,
    isolated_serial: LocalParallelCohort,
    batched_cohort: LocalParallelCohort,
    latency_ratio_batched_over_isolated_serial: f64,
    throughput_ratio_batched_over_isolated_serial: f64,
}

impl LocalParallelSample {
    fn new(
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
struct LocalParallelPromptRepeatability {
    request: usize,
    seed: u64,
    prompt_sha256: String,
    repeatability: Repeatability,
}

#[derive(Debug, Serialize)]
struct LocalParallelBenchmarkReport {
    schema_version: u32,
    mode: &'static str,
    model_dir: PathBuf,
    model_load_seconds: f64,
    model_active_memory_bytes: usize,
    model_cache_memory_bytes: usize,
    model_peak_memory_bytes: usize,
    settings: LocalParallelSettings,
    warmups: Vec<LocalParallelSample>,
    samples: Vec<LocalParallelSample>,
    summaries: BTreeMap<String, MetricSummary>,
    repeatability: Vec<LocalParallelPromptRepeatability>,
}

#[derive(Debug, Clone)]
struct LocalOutputOracle {
    output_sha256: String,
    output_ids: Vec<u32>,
}

fn run_local_parallel(config: LocalBenchmarkConfig) -> Result<()> {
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

fn local_parallel_settings(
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

fn local_parallel_prompts(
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

fn isolated_serial_first(sequence: usize) -> bool {
    matches!(sequence % 4, 0 | 3)
}

fn local_parallel_sample(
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

fn local_parallel_isolated_serial(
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

fn local_parallel_batched(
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

fn optional_sum(values: impl IntoIterator<Item = Option<f64>>) -> Option<f64> {
    values
        .into_iter()
        .try_fold(0.0, |sum, value| value.map(|value| sum + value))
}

fn validate_local_parallel_sample(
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

fn local_parallel_summaries(samples: &[LocalParallelSample]) -> BTreeMap<String, MetricSummary> {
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

fn local_parallel_repeatability(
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

fn print_local_parallel_report(report: &LocalParallelBenchmarkReport) {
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

fn print_local_parallel_cohort(label: &str, cohort: &LocalParallelCohort) {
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

#[derive(Debug, Serialize)]
struct HttpBenchmarkSample {
    sample: usize,
    http_status: u16,
    client_round_trip_seconds: f64,
    client_output_tokens_per_second: f64,
    client_overhead_seconds: f64,
    output_sha256: String,
    worker: WorkerTimings,
}

#[derive(Debug, Serialize)]
struct HttpBenchmarkReport {
    schema_version: u32,
    mode: &'static str,
    url: String,
    model: String,
    settings: BenchmarkSettings,
    warmup_output_sha256: Vec<String>,
    samples: Vec<HttpBenchmarkSample>,
    summaries: BTreeMap<String, MetricSummary>,
    repeatability: Repeatability,
}

pub fn run_http(config: HttpBenchmarkConfig) -> Result<()> {
    validate_sample_count(config.samples)?;
    validate_parallel_count(config.parallel)?;
    if config.model.trim().is_empty() {
        bail!("HTTP benchmark model ID must not be empty");
    }
    if config.parallel == 1 {
        run_http_serial(config)
    } else {
        run_http_parallel(config)
    }
}

fn run_http_serial(config: HttpBenchmarkConfig) -> Result<()> {
    let endpoint = HttpEndpoint::parse(&config.url)?;
    let body = serde_json::to_vec(&serde_json::json!({
        "model": config.model,
        "messages": [{"role": "user", "content": config.prompt}],
        "chat_template_kwargs": {"reasoning": config.reasoning},
        "max_tokens": config.max_tokens,
        "stream": false,
    }))?;

    let mut warmup_hashes = Vec::with_capacity(config.warmups);
    for warmup in 0..config.warmups {
        let sample = http_sample(&endpoint, &body, warmup + 1)
            .with_context(|| format!("HTTP warmup {} failed", warmup + 1))?;
        warmup_hashes.push(sample.output_sha256);
    }
    let mut samples = Vec::with_capacity(config.samples);
    for sample in 0..config.samples {
        samples.push(
            http_sample(&endpoint, &body, sample + 1)
                .with_context(|| format!("HTTP benchmark sample {} failed", sample + 1))?,
        );
    }
    let summaries = http_summaries(&samples);
    let repeatability = repeatability(&warmup_hashes, &samples, |sample| {
        sample.output_sha256.as_str()
    });
    let report = HttpBenchmarkReport {
        schema_version: 2,
        mode: "http",
        url: config.url,
        model: config.model,
        settings: BenchmarkSettings {
            prompt: Some(config.prompt),
            prompt_tokens: None,
            prompt_seed: None,
            samples: config.samples,
            warmups: config.warmups,
            reasoning: config.reasoning,
            max_tokens: config.max_tokens,
            prefill_chunk_size: None,
            eos_token_id: None,
            moe_backend: None,
            speculation: None,
        },
        warmup_output_sha256: warmup_hashes,
        samples,
        summaries,
        repeatability,
    };
    print_http_report(&report);
    save_report(&report, config.output.as_deref())
}

fn http_sample(endpoint: &HttpEndpoint, body: &[u8], sample: usize) -> Result<HttpBenchmarkSample> {
    let start = Instant::now();
    let response = post_json(endpoint, body)?;
    let client_round_trip_seconds = start.elapsed().as_secs_f64();
    if !(200..300).contains(&response.status) {
        bail!(
            "HTTP request returned status {}: {}",
            response.status,
            String::from_utf8_lossy(&response.body)
        );
    }
    let value: Value =
        serde_json::from_slice(&response.body).context("invalid HTTP JSON response")?;
    let completion_tokens = value
        .pointer("/usage/completion_tokens")
        .and_then(Value::as_u64)
        .ok_or_else(|| anyhow!("HTTP response is missing usage.completion_tokens"))?
        as usize;
    let output_sha256 = value
        .get("giga_output_sha256")
        .and_then(Value::as_str)
        .ok_or_else(|| {
            anyhow!("HTTP response is missing giga_output_sha256; use a compatible giga server")
        })?
        .to_owned();
    let worker: WorkerTimings = serde_json::from_value(
        value
            .get("giga_timing")
            .cloned()
            .ok_or_else(|| anyhow!("HTTP response is missing giga_timing worker metrics"))?,
    )
    .context("invalid giga_timing worker metrics")?;
    Ok(HttpBenchmarkSample {
        sample,
        http_status: response.status,
        client_round_trip_seconds,
        client_output_tokens_per_second: rate(completion_tokens, client_round_trip_seconds),
        client_overhead_seconds: (client_round_trip_seconds - worker.worker_round_trip_seconds)
            .max(0.0),
        output_sha256,
        worker,
    })
}

fn http_summaries(samples: &[HttpBenchmarkSample]) -> BTreeMap<String, MetricSummary> {
    let mut summaries = BTreeMap::new();
    insert_summary(
        &mut summaries,
        "client_round_trip_seconds",
        samples
            .iter()
            .map(|sample| sample.client_round_trip_seconds),
    );
    insert_summary(
        &mut summaries,
        "client_output_tokens_per_second",
        samples
            .iter()
            .map(|sample| sample.client_output_tokens_per_second),
    );
    insert_summary(
        &mut summaries,
        "client_overhead_seconds",
        samples.iter().map(|sample| sample.client_overhead_seconds),
    );
    insert_summary(
        &mut summaries,
        "worker_round_trip_seconds",
        samples
            .iter()
            .map(|sample| sample.worker.worker_round_trip_seconds),
    );
    insert_summary(
        &mut summaries,
        "worker_prefill_seconds",
        samples.iter().map(|sample| sample.worker.prefill_seconds),
    );
    insert_summary(
        &mut summaries,
        "worker_decode_seconds",
        samples.iter().map(|sample| sample.worker.decode_seconds),
    );
    insert_summary(
        &mut summaries,
        "worker_decode_tokens_per_second",
        samples
            .iter()
            .map(|sample| sample.worker.decode_tokens_per_second),
    );
    insert_summary(
        &mut summaries,
        "worker_decode_tpot_seconds",
        samples
            .iter()
            .filter_map(|sample| sample.worker.decode_tpot_seconds),
    );
    summaries
}

fn print_http_report(report: &HttpBenchmarkReport) {
    println!("mode: HTTP (client-observed request timing)");
    println!("url: {}", report.url);
    for sample in &report.samples {
        println!(
            "sample {}: client round-trip {:.6} s ({:.3} output tok/s), worker {:.6} s, client overhead {:.6} s, sha256 {}",
            sample.sample,
            sample.client_round_trip_seconds,
            sample.client_output_tokens_per_second,
            sample.worker.worker_round_trip_seconds,
            sample.client_overhead_seconds,
            sample.output_sha256
        );
    }
    print_summaries(&report.summaries);
    print_repeatability(&report.repeatability);
}

#[derive(Debug, Serialize)]
struct HttpParallelRequestSample {
    request: usize,
    http_status: u16,
    client_round_trip_seconds: f64,
    client_output_tokens_per_second: f64,
    client_overhead_seconds: f64,
    output_tokens: usize,
    output_sha256: String,
    worker: WorkerTimings,
}

#[derive(Debug, Serialize)]
struct HttpParallelCohort {
    wall_seconds: f64,
    request_round_trip_sum_seconds: f64,
    total_output_tokens: usize,
    aggregate_output_tokens_per_second: f64,
    requests: Vec<HttpParallelRequestSample>,
}

impl HttpParallelCohort {
    fn new(wall_seconds: f64, requests: Vec<HttpParallelRequestSample>) -> Self {
        let request_round_trip_sum_seconds = requests
            .iter()
            .map(|request| request.client_round_trip_seconds)
            .sum();
        let total_output_tokens = requests.iter().map(|request| request.output_tokens).sum();
        Self {
            wall_seconds,
            request_round_trip_sum_seconds,
            total_output_tokens,
            aggregate_output_tokens_per_second: rate(total_output_tokens, wall_seconds),
            requests,
        }
    }
}

#[derive(Debug, Serialize)]
struct HttpParallelSample {
    sample: usize,
    serial: HttpParallelCohort,
    concurrent: HttpParallelCohort,
    latency_ratio_concurrent_over_serial: f64,
    throughput_ratio_concurrent_over_serial: f64,
}

impl HttpParallelSample {
    fn new(sample: usize, serial: HttpParallelCohort, concurrent: HttpParallelCohort) -> Self {
        let latency_ratio_concurrent_over_serial =
            ratio(concurrent.wall_seconds, serial.wall_seconds);
        let throughput_ratio_concurrent_over_serial = ratio(
            concurrent.aggregate_output_tokens_per_second,
            serial.aggregate_output_tokens_per_second,
        );
        Self {
            sample,
            serial,
            concurrent,
            latency_ratio_concurrent_over_serial,
            throughput_ratio_concurrent_over_serial,
        }
    }
}

#[derive(Debug, Serialize)]
struct HttpParallelSettings {
    #[serde(flatten)]
    common: BenchmarkSettings,
    parallel: usize,
    request_prefixes: Vec<String>,
    request_prompts: Vec<String>,
}

#[derive(Debug, Serialize)]
struct HttpPromptRepeatability {
    request: usize,
    prefix: String,
    prompt: String,
    repeatability: Repeatability,
}

#[derive(Debug, Serialize)]
struct HttpParallelBenchmarkReport {
    schema_version: u32,
    mode: &'static str,
    url: String,
    model: String,
    settings: HttpParallelSettings,
    warmups: Vec<HttpParallelSample>,
    samples: Vec<HttpParallelSample>,
    summaries: BTreeMap<String, MetricSummary>,
    repeatability: Vec<HttpPromptRepeatability>,
}

fn run_http_parallel(config: HttpBenchmarkConfig) -> Result<()> {
    let endpoint = HttpEndpoint::parse(&config.url)?;
    let (prefixes, prompts, bodies) = parallel_request_bodies(&config)?;
    let mut expected_hashes = vec![None; config.parallel];
    let mut warmups = Vec::with_capacity(config.warmups);
    for warmup in 0..config.warmups {
        let label = format!("HTTP parallel warmup {}", warmup + 1);
        let sample = http_parallel_sample(&endpoint, &bodies, warmup + 1, warmup % 2 == 1)
            .with_context(|| format!("{label} failed"))?;
        validate_parallel_sample(&sample, &prefixes, &prompts, &label, &mut expected_hashes)?;
        warmups.push(sample);
    }
    let mut samples = Vec::with_capacity(config.samples);
    for sample in 0..config.samples {
        let label = format!("HTTP parallel sample {}", sample + 1);
        let sample = http_parallel_sample(
            &endpoint,
            &bodies,
            sample + 1,
            (config.warmups + sample) % 2 == 1,
        )
        .with_context(|| format!("{label} failed"))?;
        validate_parallel_sample(&sample, &prefixes, &prompts, &label, &mut expected_hashes)?;
        samples.push(sample);
    }
    let summaries = http_parallel_summaries(&samples);
    let repeatability = http_parallel_repeatability(&prefixes, &prompts, &warmups, &samples);
    let report = HttpParallelBenchmarkReport {
        schema_version: 1,
        mode: "parallel-http-serialized-or-batched-worker",
        url: config.url.clone(),
        model: config.model.clone(),
        settings: HttpParallelSettings {
            common: BenchmarkSettings {
                prompt: Some(config.prompt.clone()),
                prompt_tokens: None,
                prompt_seed: None,
                samples: config.samples,
                warmups: config.warmups,
                reasoning: config.reasoning,
                max_tokens: config.max_tokens,
                prefill_chunk_size: None,
                eos_token_id: None,
                moe_backend: None,
                speculation: None,
            },
            parallel: config.parallel,
            request_prefixes: prefixes,
            request_prompts: prompts,
        },
        warmups,
        samples,
        summaries,
        repeatability,
    };
    print_http_parallel_report(&report);
    save_report(&report, config.output.as_deref())
}

fn parallel_request_bodies(
    config: &HttpBenchmarkConfig,
) -> Result<(Vec<String>, Vec<String>, Vec<Vec<u8>>)> {
    let mut prefixes = Vec::with_capacity(config.parallel);
    let mut prompts = Vec::with_capacity(config.parallel);
    let mut bodies = Vec::with_capacity(config.parallel);
    for request in 0..config.parallel {
        let prefix = format!("[giga-request-{request:02}] ");
        let prompt = format!("{prefix}{}", config.prompt);
        let body = serde_json::to_vec(&serde_json::json!({
            "model": config.model,
            "messages": [{"role": "user", "content": prompt}],
            "chat_template_kwargs": {"reasoning": config.reasoning},
            "max_tokens": config.max_tokens,
            "stream": false,
        }))?;
        prefixes.push(prefix);
        prompts.push(prompt);
        bodies.push(body);
    }
    Ok((prefixes, prompts, bodies))
}

fn http_parallel_sample(
    endpoint: &HttpEndpoint,
    bodies: &[Vec<u8>],
    sample: usize,
    reverse: bool,
) -> Result<HttpParallelSample> {
    let run_serial = || -> Result<HttpParallelCohort> {
        let serial_start = Instant::now();
        let mut serial_requests = Vec::with_capacity(bodies.len());
        for (request, body) in bodies.iter().enumerate() {
            serial_requests.push(
                http_parallel_request(endpoint, body, request)
                    .with_context(|| format!("isolated serial request {} failed", request + 1))?,
            );
        }
        Ok(HttpParallelCohort::new(
            serial_start.elapsed().as_secs_f64(),
            serial_requests,
        ))
    };
    let run_concurrent = || -> Result<HttpParallelCohort> {
        let (requests, wall_seconds) = concurrent_http_requests(endpoint, bodies)?;
        Ok(HttpParallelCohort::new(wall_seconds, requests))
    };
    let (serial, concurrent) = if reverse {
        let concurrent = run_concurrent()?;
        let serial = run_serial()?;
        (serial, concurrent)
    } else {
        let serial = run_serial()?;
        let concurrent = run_concurrent()?;
        (serial, concurrent)
    };
    validate_parallel_prompt_tokens(&serial, &concurrent)?;
    Ok(HttpParallelSample::new(sample, serial, concurrent))
}

fn http_parallel_request(
    endpoint: &HttpEndpoint,
    body: &[u8],
    request: usize,
) -> Result<HttpParallelRequestSample> {
    let sample = http_sample(endpoint, body, request + 1)?;
    Ok(HttpParallelRequestSample {
        request: sample.sample,
        http_status: sample.http_status,
        client_round_trip_seconds: sample.client_round_trip_seconds,
        client_output_tokens_per_second: sample.client_output_tokens_per_second,
        client_overhead_seconds: sample.client_overhead_seconds,
        output_tokens: sample.worker.output_tokens,
        output_sha256: sample.output_sha256,
        worker: sample.worker,
    })
}

fn concurrent_http_requests(
    endpoint: &HttpEndpoint,
    bodies: &[Vec<u8>],
) -> Result<(Vec<HttpParallelRequestSample>, f64)> {
    let barrier = Barrier::new(bodies.len() + 1);
    thread::scope(|scope| {
        let mut handles = Vec::with_capacity(bodies.len());
        for (request, body) in bodies.iter().enumerate() {
            let barrier = &barrier;
            handles.push(scope.spawn(move || {
                barrier.wait();
                http_parallel_request(endpoint, body, request)
                    .with_context(|| format!("concurrent request {} failed", request + 1))
            }));
        }
        let start = Instant::now();
        barrier.wait();
        let mut requests = Vec::with_capacity(handles.len());
        for (request, handle) in handles.into_iter().enumerate() {
            let result = handle
                .join()
                .map_err(|_| anyhow!("concurrent request {} panicked", request + 1))?;
            requests.push(result?);
        }
        Ok((requests, start.elapsed().as_secs_f64()))
    })
}

fn validate_parallel_prompt_tokens(
    serial: &HttpParallelCohort,
    concurrent: &HttpParallelCohort,
) -> Result<()> {
    let prompt_tokens = serial
        .requests
        .iter()
        .chain(&concurrent.requests)
        .map(|request| request.worker.prompt_tokens)
        .collect::<BTreeSet<_>>();
    if prompt_tokens.len() <= 1 {
        return Ok(());
    }
    let observed = serial
        .requests
        .iter()
        .map(|request| {
            format!(
                "serial request {}={}",
                request.request, request.worker.prompt_tokens
            )
        })
        .chain(concurrent.requests.iter().map(|request| {
            format!(
                "concurrent request {}={}",
                request.request, request.worker.prompt_tokens
            )
        }))
        .collect::<Vec<_>>()
        .join(", ");
    bail!(
        "parallel HTTP benchmark requires equal WorkerTimings.prompt_tokens across the primary cohort; observed {observed}; choose a base prompt with equal rendered lengths, or use local `bench --parallel` with `--prompt-tokens` for controlled equal-length inputs"
    )
}

fn validate_parallel_sample(
    sample: &HttpParallelSample,
    prefixes: &[String],
    prompts: &[String],
    label: &str,
    expected_hashes: &mut [Option<String>],
) -> Result<()> {
    for request in 0..sample.serial.requests.len() {
        let serial = &sample.serial.requests[request];
        let concurrent = &sample.concurrent.requests[request];
        if serial.output_sha256 != concurrent.output_sha256 {
            bail!(
                "HTTP output hash mismatch for request {} (prefix {:?}, prompt {:?}) during {label}: concurrent hash {} does not match corresponding exact-prompt isolated serial hash {}",
                request + 1,
                prefixes[request],
                prompts[request],
                concurrent.output_sha256,
                serial.output_sha256
            );
        }
        if let Some(expected) = &expected_hashes[request] {
            if expected != &serial.output_sha256 {
                bail!(
                    "HTTP output hash repeatability mismatch for request {} (prefix {:?}, prompt {:?}) during {label}: expected isolated serial hash {}, got {}",
                    request + 1,
                    prefixes[request],
                    prompts[request],
                    expected,
                    serial.output_sha256
                );
            }
        } else {
            expected_hashes[request] = Some(serial.output_sha256.clone());
        }
    }
    Ok(())
}

fn http_parallel_summaries(samples: &[HttpParallelSample]) -> BTreeMap<String, MetricSummary> {
    let mut summaries = BTreeMap::new();
    insert_summary(
        &mut summaries,
        "serial_wall_seconds",
        samples.iter().map(|sample| sample.serial.wall_seconds),
    );
    insert_summary(
        &mut summaries,
        "serial_request_round_trip_sum_seconds",
        samples
            .iter()
            .map(|sample| sample.serial.request_round_trip_sum_seconds),
    );
    insert_summary(
        &mut summaries,
        "serial_aggregate_output_tokens_per_second",
        samples
            .iter()
            .map(|sample| sample.serial.aggregate_output_tokens_per_second),
    );
    insert_summary(
        &mut summaries,
        "concurrent_wall_seconds",
        samples.iter().map(|sample| sample.concurrent.wall_seconds),
    );
    insert_summary(
        &mut summaries,
        "concurrent_request_round_trip_sum_seconds",
        samples
            .iter()
            .map(|sample| sample.concurrent.request_round_trip_sum_seconds),
    );
    insert_summary(
        &mut summaries,
        "concurrent_aggregate_output_tokens_per_second",
        samples
            .iter()
            .map(|sample| sample.concurrent.aggregate_output_tokens_per_second),
    );
    insert_summary(
        &mut summaries,
        "latency_ratio_concurrent_over_serial",
        samples
            .iter()
            .map(|sample| sample.latency_ratio_concurrent_over_serial),
    );
    insert_summary(
        &mut summaries,
        "throughput_ratio_concurrent_over_serial",
        samples
            .iter()
            .map(|sample| sample.throughput_ratio_concurrent_over_serial),
    );
    summaries
}

fn http_parallel_repeatability(
    prefixes: &[String],
    prompts: &[String],
    warmups: &[HttpParallelSample],
    samples: &[HttpParallelSample],
) -> Vec<HttpPromptRepeatability> {
    prefixes
        .iter()
        .zip(prompts)
        .enumerate()
        .map(|(request, (prefix, prompt))| {
            let mut warmup_hashes = Vec::new();
            let mut measured_hashes = Vec::new();
            for sample in warmups {
                warmup_hashes.push(sample.serial.requests[request].output_sha256.clone());
                warmup_hashes.push(sample.concurrent.requests[request].output_sha256.clone());
            }
            for sample in samples {
                measured_hashes.push(sample.serial.requests[request].output_sha256.clone());
                measured_hashes.push(sample.concurrent.requests[request].output_sha256.clone());
            }
            let repeatability =
                repeatability(&warmup_hashes, &measured_hashes, |hash| hash.as_str());
            HttpPromptRepeatability {
                request: request + 1,
                prefix: prefix.clone(),
                prompt: prompt.clone(),
                repeatability,
            }
        })
        .collect()
}

fn print_http_parallel_report(report: &HttpParallelBenchmarkReport) {
    println!("mode: {}", report.mode);
    println!("url: {}", report.url);
    println!("parallel requests: {}", report.settings.parallel);
    for (request, prefix) in report.settings.request_prefixes.iter().enumerate() {
        println!("request {} prefix: {:?}", request + 1, prefix);
    }
    for sample in &report.samples {
        println!(
            "sample {}: serial wall {:.6} s ({} tokens, {:.3} aggregate tok/s), request sum {:.6} s",
            sample.sample,
            sample.serial.wall_seconds,
            sample.serial.total_output_tokens,
            sample.serial.aggregate_output_tokens_per_second,
            sample.serial.request_round_trip_sum_seconds
        );
        print_http_parallel_cohort("serial", &sample.serial);
        println!(
            "sample {}: concurrent wall {:.6} s ({} tokens, {:.3} aggregate tok/s), request sum {:.6} s",
            sample.sample,
            sample.concurrent.wall_seconds,
            sample.concurrent.total_output_tokens,
            sample.concurrent.aggregate_output_tokens_per_second,
            sample.concurrent.request_round_trip_sum_seconds
        );
        print_http_parallel_cohort("concurrent", &sample.concurrent);
        println!(
            "sample {}: concurrent/serial latency ratio {:.6}, throughput ratio {:.6}",
            sample.sample,
            sample.latency_ratio_concurrent_over_serial,
            sample.throughput_ratio_concurrent_over_serial
        );
    }
    print_summaries(&report.summaries);
    for repeatability in &report.repeatability {
        println!(
            "\nrequest {} prefix {:?} repeatability:",
            repeatability.request, repeatability.prefix
        );
        print_repeatability(&repeatability.repeatability);
    }
}

fn print_http_parallel_cohort(label: &str, cohort: &HttpParallelCohort) {
    for request in &cohort.requests {
        println!(
            "  {label} request {}: client round-trip {:.6} s ({:.3} output tok/s), worker TTFT {:.6} s, prefill {:.6} s, decode {:.6} s, decode TPOT {:?} s, sha256 {}",
            request.request,
            request.client_round_trip_seconds,
            request.client_output_tokens_per_second,
            request.worker.ttft_seconds,
            request.worker.prefill_seconds,
            request.worker.decode_seconds,
            request.worker.decode_tpot_seconds,
            request.output_sha256
        );
    }
}

fn ratio(numerator: f64, denominator: f64) -> f64 {
    if denominator > 0.0 {
        numerator / denominator
    } else {
        0.0
    }
}

#[derive(Debug)]
struct HttpEndpoint {
    host: String,
    port: u16,
    path: String,
}

impl HttpEndpoint {
    fn parse(url: &str) -> Result<Self> {
        let remainder = url
            .strip_prefix("http://")
            .ok_or_else(|| anyhow!("only plain http:// benchmark URLs are supported"))?;
        let (authority, path) = remainder
            .split_once('/')
            .map_or((remainder, "/"), |(authority, _path)| {
                (authority, &remainder[authority.len()..])
            });
        if authority.is_empty() || authority.contains('@') {
            bail!("HTTP URL must contain a host and no user information");
        }
        let (host, port) = match authority.rsplit_once(':') {
            Some((host, port)) if !host.contains(':') => {
                let port = port.parse::<u16>().context("invalid HTTP URL port")?;
                (host.to_owned(), port)
            }
            _ => (authority.to_owned(), 80),
        };
        if host.is_empty() || port == 0 {
            bail!("HTTP URL host and nonzero port are required");
        }
        Ok(Self {
            host,
            port,
            path: path.to_owned(),
        })
    }
}

struct HttpResponse {
    status: u16,
    body: Vec<u8>,
}

fn post_json(endpoint: &HttpEndpoint, body: &[u8]) -> Result<HttpResponse> {
    let address = (endpoint.host.as_str(), endpoint.port)
        .to_socket_addrs()
        .context("could not resolve HTTP benchmark host")?
        .next()
        .ok_or_else(|| anyhow!("HTTP benchmark host resolved to no addresses"))?;
    let mut stream = TcpStream::connect(address).context("could not connect to HTTP server")?;
    stream
        .set_read_timeout(Some(Duration::from_secs(3600)))
        .context("could not set HTTP read timeout")?;
    stream
        .set_write_timeout(Some(Duration::from_secs(30)))
        .context("could not set HTTP write timeout")?;
    write!(
        stream,
        "POST {} HTTP/1.1\r\nHost: {}:{}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        endpoint.path,
        endpoint.host,
        endpoint.port,
        body.len()
    )?;
    stream.write_all(body)?;
    stream.flush()?;
    let mut response = Vec::new();
    stream.read_to_end(&mut response)?;
    parse_http_response(&response)
}

fn parse_http_response(response: &[u8]) -> Result<HttpResponse> {
    let header_end = response
        .windows(4)
        .position(|window| window == b"\r\n\r\n")
        .map(|position| position + 4)
        .ok_or_else(|| anyhow!("incomplete HTTP response headers"))?;
    let headers = std::str::from_utf8(&response[..header_end])?;
    let mut lines = headers.split("\r\n");
    let status_line = lines.next().ok_or_else(|| anyhow!("missing HTTP status"))?;
    let status = status_line
        .split_whitespace()
        .nth(1)
        .ok_or_else(|| anyhow!("missing HTTP status code"))?
        .parse::<u16>()
        .context("invalid HTTP status code")?;
    let mut content_length = None;
    let mut chunked = false;
    for line in lines {
        let Some((name, value)) = line.split_once(':') else {
            continue;
        };
        if name.eq_ignore_ascii_case("content-length") {
            content_length = Some(value.trim().parse::<usize>()?);
        } else if name.eq_ignore_ascii_case("transfer-encoding")
            && value.trim().eq_ignore_ascii_case("chunked")
        {
            chunked = true;
        }
    }
    let raw_body = &response[header_end..];
    let body = if chunked {
        decode_chunked_body(raw_body)?
    } else if let Some(length) = content_length {
        if raw_body.len() != length {
            bail!(
                "HTTP body length {} does not match Content-Length {length}",
                raw_body.len()
            );
        }
        raw_body.to_vec()
    } else {
        raw_body.to_vec()
    };
    Ok(HttpResponse { status, body })
}

fn decode_chunked_body(mut input: &[u8]) -> Result<Vec<u8>> {
    let mut output = Vec::new();
    loop {
        let line_end = input
            .windows(2)
            .position(|window| window == b"\r\n")
            .ok_or_else(|| anyhow!("incomplete HTTP chunk size"))?;
        let size_text = std::str::from_utf8(&input[..line_end])?;
        let size =
            usize::from_str_radix(size_text.split(';').next().unwrap_or_default().trim(), 16)
                .context("invalid HTTP chunk size")?;
        input = &input[line_end + 2..];
        if size == 0 {
            return Ok(output);
        }
        if input.len() < size + 2 || &input[size..size + 2] != b"\r\n" {
            bail!("incomplete HTTP chunk data");
        }
        output.extend_from_slice(&input[..size]);
        input = &input[size + 2..];
    }
}

fn validate_sample_count(samples: usize) -> Result<()> {
    if samples == 0 {
        bail!("samples must be greater than zero");
    }
    Ok(())
}

fn validate_parallel_count(parallel: usize) -> Result<()> {
    if !matches!(parallel, 1 | 2 | 4) {
        bail!("parallel must be one of 1, 2, or 4");
    }
    Ok(())
}

fn validate_shared_prefix(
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

fn gib(bytes: usize) -> f64 {
    bytes as f64 / (1024.0 * 1024.0 * 1024.0)
}

fn rate(tokens: usize, seconds: f64) -> f64 {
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

fn summarize(values: impl IntoIterator<Item = f64>) -> Option<MetricSummary> {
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

fn insert_summary(
    summaries: &mut BTreeMap<String, MetricSummary>,
    name: &str,
    values: impl IntoIterator<Item = f64>,
) {
    if let Some(summary) = summarize(values) {
        summaries.insert(name.to_owned(), summary);
    }
}

fn repeatability<T>(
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

fn print_summaries(summaries: &BTreeMap<String, MetricSummary>) {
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

fn print_repeatability(repeatability: &Repeatability) {
    println!(
        "\nrepeatability: measured samples match={}, all warmups+samples match={}, unique hashes={}",
        repeatability.measured_sample_hashes_match,
        repeatability.all_outputs_match,
        repeatability.unique_output_hashes
    );
}

fn save_report(report: &impl Serialize, output: Option<&Path>) -> Result<()> {
    let Some(path) = output else {
        return Ok(());
    };
    let json = serde_json::to_vec_pretty(report)?;
    fs::write(path, json).with_context(|| format!("could not write {}", path.display()))?;
    println!("saved JSON: {}", path.display());
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::batch::BatchToken;

    #[cfg(target_os = "macos")]
    #[test]
    fn proc_task_info_matches_the_macos_sdk_layout() {
        assert_eq!(std::mem::size_of::<ProcTaskInfo>(), 96);
        assert_eq!(std::mem::offset_of!(ProcTaskInfo, faults), 52);
        assert_eq!(std::mem::offset_of!(ProcTaskInfo, page_ins), 56);
        assert_eq!(std::mem::offset_of!(ProcTaskInfo, context_switches), 80);
        assert_eq!(std::mem::offset_of!(ProcTaskInfo, thread_count), 84);
    }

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
