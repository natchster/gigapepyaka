use std::{
    collections::{BTreeMap, BTreeSet},
    fs,
    io::{Read, Write},
    net::{TcpStream, ToSocketAddrs},
    path::{Path, PathBuf},
    time::{Duration, Instant},
};

use anyhow::{Context, Result, anyhow, bail};
use mlx_rs::memory;
use serde::Serialize;
use serde_json::Value;
use sha2::{Digest, Sha256};

use crate::{
    engine::{GenerationResult, GigaChat4, VOCAB_SIZE},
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
    pub output: Option<PathBuf>,
    pub reasoning: bool,
    pub max_tokens: usize,
    pub prefill_chunk_size: usize,
    pub eos_token_id: u32,
    pub moe_backend: MoeBackend,
    pub speculation: SpeculationMode,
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
    validate_sample_count(config.samples)?;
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
            prefill_chunk_size: Some(config.prefill_chunk_size),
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
    let generated = model
        .generate_with_speculation(
            &prompt_ids,
            config.max_tokens,
            config.eos_token_id,
            config.prefill_chunk_size,
            config.speculation,
        )
        .context("generation failed")?;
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
    if config.model.trim().is_empty() {
        bail!("HTTP benchmark model ID must not be empty");
    }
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
}
