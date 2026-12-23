use std::{
    collections::{BTreeMap, BTreeSet},
    sync::Barrier,
    thread,
    time::Instant,
};

use anyhow::{Context, Result, anyhow, bail};
use serde::Serialize;
use serde_json::Value;

use super::{
    HttpBenchmarkConfig,
    common::{
        BenchmarkSettings, MetricSummary, Repeatability, insert_summary, print_repeatability,
        print_summaries, rate, ratio, repeatability, save_report, validate_parallel_count,
        validate_sample_count,
    },
    http::{HttpEndpoint, post_json},
};
use crate::serve::WorkerTimings;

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

pub(super) fn run(config: HttpBenchmarkConfig) -> Result<()> {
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
pub(super) struct HttpParallelRequestSample {
    pub(super) request: usize,
    pub(super) http_status: u16,
    pub(super) client_round_trip_seconds: f64,
    pub(super) client_output_tokens_per_second: f64,
    pub(super) client_overhead_seconds: f64,
    pub(super) output_tokens: usize,
    pub(super) output_sha256: String,
    pub(super) worker: WorkerTimings,
}

#[derive(Debug, Serialize)]
pub(super) struct HttpParallelCohort {
    pub(super) wall_seconds: f64,
    pub(super) request_round_trip_sum_seconds: f64,
    pub(super) total_output_tokens: usize,
    pub(super) aggregate_output_tokens_per_second: f64,
    pub(super) requests: Vec<HttpParallelRequestSample>,
}

impl HttpParallelCohort {
    pub(super) fn new(wall_seconds: f64, requests: Vec<HttpParallelRequestSample>) -> Self {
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
pub(super) struct HttpParallelSample {
    pub(super) sample: usize,
    pub(super) serial: HttpParallelCohort,
    pub(super) concurrent: HttpParallelCohort,
    pub(super) latency_ratio_concurrent_over_serial: f64,
    pub(super) throughput_ratio_concurrent_over_serial: f64,
}

impl HttpParallelSample {
    pub(super) fn new(
        sample: usize,
        serial: HttpParallelCohort,
        concurrent: HttpParallelCohort,
    ) -> Self {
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
pub(super) struct HttpPromptRepeatability {
    pub(super) request: usize,
    pub(super) prefix: String,
    pub(super) prompt: String,
    pub(super) repeatability: Repeatability,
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

pub(super) type ParallelRequestBodies = (Vec<String>, Vec<String>, Vec<Vec<u8>>);

pub(super) fn parallel_request_bodies(
    config: &HttpBenchmarkConfig,
) -> Result<ParallelRequestBodies> {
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

pub(super) fn validate_parallel_prompt_tokens(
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

pub(super) fn validate_parallel_sample(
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

pub(super) fn http_parallel_repeatability(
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
