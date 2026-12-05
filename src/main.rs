use std::path::PathBuf;

use anyhow::{Context, Result};
use clap::{ArgGroup, Parser, Subcommand, ValueEnum};
use giga_engine::{
    bench::{self, HttpBenchmarkConfig, LocalBenchmarkConfig},
    doctor,
    engine::{DEFAULT_EOS_TOKEN_ID, GigaChat4},
    model::ModelPackage,
    moe::MoeBackend,
    serve::{self, ServeConfig},
    speculation::SpeculationMode,
    tokenizer::{DEFAULT_REASONING, LocalTokenizer},
};

#[derive(Parser)]
#[command(name = "giga", version, about = "Local-only GigaChat engine")]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Clone, Copy, Default, ValueEnum)]
enum MoeBackendArg {
    Legacy,
    #[default]
    GatherQmm,
}

impl From<MoeBackendArg> for MoeBackend {
    fn from(value: MoeBackendArg) -> Self {
        match value {
            MoeBackendArg::Legacy => Self::Legacy,
            MoeBackendArg::GatherQmm => Self::GatherQmm,
        }
    }
}

#[derive(Clone, Copy, Default, ValueEnum)]
enum SpeculationArg {
    #[default]
    Off,
    #[value(name = "nextn")]
    NextN,
    #[value(name = "dflash")]
    DFlash,
}

impl From<SpeculationArg> for SpeculationMode {
    fn from(value: SpeculationArg) -> Self {
        match value {
            SpeculationArg::Off => Self::Off,
            SpeculationArg::NextN => Self::NextN,
            SpeculationArg::DFlash => Self::DFlash,
        }
    }
}

#[derive(Subcommand)]
enum Command {
    /// Validate a local model package and print its metadata as JSON.
    Inspect {
        /// Existing local model directory.
        #[arg(long, alias = "model-dir", value_name = "PATH")]
        model: PathBuf,
    },
    /// Check Apple Silicon, memory, macOS, and Metal compatibility.
    Doctor,
    /// Benchmark complete local generation round trips with one model load.
    #[command(group(
        ArgGroup::new("benchmark_input")
            .required(true)
            .multiple(false)
            .args(["prompt", "prompt_tokens"])
    ))]
    Bench {
        /// Existing local model directory.
        #[arg(long = "model-dir", alias = "model", value_name = "PATH")]
        model_dir: PathBuf,
        /// Real user text rendered with the local chat template for every run.
        #[arg(long, value_name = "TEXT")]
        prompt: Option<String>,
        /// Exact raw-token prompt length, generated deterministically without a chat template.
        #[arg(long, value_parser = parse_positive_usize)]
        prompt_tokens: Option<usize>,
        /// SplitMix64 seed for --prompt-tokens.
        #[arg(long, conflicts_with = "prompt")]
        prompt_seed: Option<u64>,
        /// Number of measured runs after warmups.
        #[arg(long, default_value_t = 3, value_parser = parse_positive_usize)]
        samples: usize,
        /// Number of unmeasured warmup runs or isolated-serial+batched cohorts.
        #[arg(long, default_value_t = 1)]
        warmups: usize,
        /// Requests per batched cohort; values above 1 require --prompt-tokens and speculation off.
        #[arg(long, default_value_t = 1, value_parser = parse_parallel)]
        parallel: usize,
        /// Initial raw token IDs shared by every local parallel request; must be less than --prompt-tokens.
        #[arg(long, value_parser = parse_positive_usize)]
        shared_prefix: Option<usize>,
        /// Save all samples, settings, hashes, and summaries as JSON.
        #[arg(long, value_name = "PATH")]
        output: Option<PathBuf>,
        /// Enable reasoning in the chat template.
        #[arg(long, default_value_t = DEFAULT_REASONING, action = clap::ArgAction::Set)]
        reasoning: bool,
        /// Maximum number of greedy output tokens.
        #[arg(long, default_value_t = 24)]
        max_tokens: usize,
        /// Number of prompt tokens evaluated per prefill chunk; must be positive.
        #[arg(long, value_parser = parse_prefill_chunk_size)]
        prefill_chunk_size: Option<usize>,
        /// End-of-sequence token ID. EOS itself is not included in output_ids.
        #[arg(long, default_value_t = DEFAULT_EOS_TOKEN_ID)]
        eos_token_id: u32,
        /// Routed expert implementation; gather-qmm packs Q8 weights per layer at load time.
        #[arg(long, value_enum, default_value_t)]
        moe_backend: MoeBackendArg,
        /// Greedy speculation mode; NextN proposes one token and DFlash a seven-token block.
        #[arg(long, value_enum, default_value_t)]
        speculation: SpeculationArg,
    },
    /// Benchmark a running server's real HTTP request/response round trips.
    BenchHttp {
        /// Non-streaming chat-completions endpoint; HTTPS is not implemented.
        #[arg(long, default_value = "http://127.0.0.1:8000/v1/chat/completions")]
        url: String,
        /// Logical model ID configured on the running server.
        #[arg(long, default_value = "local/gigachat")]
        model: String,
        /// Base user text; parallel mode adds a distinct fixed-width request prefix.
        #[arg(long, value_name = "TEXT")]
        prompt: String,
        /// Concurrent requests per cohort; parallel mode also runs isolated serial baselines.
        #[arg(long, default_value_t = 1, value_parser = parse_parallel)]
        parallel: usize,
        /// Number of measured requests or serial+concurrent cohorts after warmups.
        #[arg(long, default_value_t = 3, value_parser = parse_positive_usize)]
        samples: usize,
        /// Number of unmeasured warmup requests or serial+concurrent cohorts.
        #[arg(long, default_value_t = 1)]
        warmups: usize,
        /// Save all samples, worker/client timings, hashes, and summaries as JSON.
        #[arg(long, value_name = "PATH")]
        output: Option<PathBuf>,
        /// Enable reasoning in the chat template.
        #[arg(long, default_value_t = DEFAULT_REASONING, action = clap::ArgAction::Set)]
        reasoning: bool,
        /// Maximum number of greedy output tokens.
        #[arg(long, default_value_t = 24)]
        max_tokens: usize,
    },
    /// Serve an OpenAI-compatible local HTTP API without Hub access.
    Serve {
        /// Logical model ID exposed by the API.
        #[arg(long, value_name = "ID")]
        model: String,
        /// Existing local model directory; required and never downloaded.
        #[arg(long, value_name = "PATH", required = true)]
        model_dir: PathBuf,
        /// Local interface to bind.
        #[arg(long, default_value = "127.0.0.1")]
        host: std::net::IpAddr,
        /// TCP port to bind.
        #[arg(long, default_value_t = 8000, value_parser = clap::value_parser!(u16).range(1..))]
        port: u16,
        /// Maximum static generation cohort size; batching is opt-in above 1.
        #[arg(long, default_value_t = serve::DEFAULT_MAX_BATCH_SIZE, value_parser = parse_max_batch_size)]
        max_batch_size: usize,
        /// Maximum waiting jobs, excluding the active cohort; overload returns HTTP 503.
        #[arg(long, default_value_t = serve::DEFAULT_MAX_QUEUE, value_parser = parse_positive_usize)]
        max_queue: usize,
    },
    /// Run ordinary greedy generation from a local Q8 model.
    #[command(group(
        ArgGroup::new("input")
            .required(true)
            .multiple(false)
            .args(["prompt", "prompt_ids"])
    ))]
    Generate {
        /// Existing local model directory.
        #[arg(long = "model-dir", alias = "model", value_name = "PATH")]
        model_dir: PathBuf,
        /// User text to render with the model's local chat template.
        #[arg(long, value_name = "TEXT")]
        prompt: Option<String>,
        /// Comma-separated prompt token IDs.
        #[arg(long, value_delimiter = ',', value_name = "ID,...")]
        prompt_ids: Option<Vec<u32>>,
        /// Enable reasoning in the chat template.
        #[arg(long, default_value_t = DEFAULT_REASONING, action = clap::ArgAction::Set)]
        reasoning: bool,
        /// Maximum number of greedy output tokens.
        #[arg(long, default_value_t = 24)]
        max_tokens: usize,
        /// Number of prompt tokens evaluated per prefill chunk; must be positive.
        #[arg(long, value_parser = parse_prefill_chunk_size)]
        prefill_chunk_size: Option<usize>,
        /// End-of-sequence token ID. EOS itself is not included in output_ids.
        #[arg(long, default_value_t = DEFAULT_EOS_TOKEN_ID)]
        eos_token_id: u32,
        /// Routed expert implementation; gather-qmm packs Q8 weights per layer at load time.
        #[arg(long, value_enum, default_value_t)]
        moe_backend: MoeBackendArg,
        /// Greedy speculation mode; NextN proposes one token and DFlash a seven-token block.
        #[arg(long, value_enum, default_value_t)]
        speculation: SpeculationArg,
    },
}

fn parse_positive_usize(value: &str) -> std::result::Result<usize, String> {
    let value = value
        .parse::<usize>()
        .map_err(|_| "value must be a positive integer".to_owned())?;
    if value == 0 {
        return Err("value must be greater than zero".to_owned());
    }
    Ok(value)
}

fn parse_prefill_chunk_size(value: &str) -> std::result::Result<usize, String> {
    let size = value
        .parse::<usize>()
        .map_err(|_| "prefill chunk size must be a positive integer".to_owned())?;
    if size == 0 {
        return Err("prefill chunk size must be greater than zero".to_owned());
    }
    Ok(size)
}

fn parse_parallel(value: &str) -> std::result::Result<usize, String> {
    let parallel = value
        .parse::<usize>()
        .map_err(|_| "parallel must be one of 1, 2, or 4".to_owned())?;
    if !matches!(parallel, 1 | 2 | 4) {
        return Err("parallel must be one of 1, 2, or 4".to_owned());
    }
    Ok(parallel)
}

fn parse_max_batch_size(value: &str) -> std::result::Result<usize, String> {
    let size = value
        .parse::<usize>()
        .map_err(|_| "max batch size must be one of 1, 2, or 4".to_owned())?;
    if !matches!(size, 1 | 2 | 4) {
        return Err("max batch size must be one of 1, 2, or 4".to_owned());
    }
    Ok(size)
}

fn main() -> Result<()> {
    match Cli::parse().command {
        Command::Inspect { model } => {
            let package = ModelPackage::load(&model)
                .with_context(|| format!("could not inspect model at {}", model.display()))?;
            println!("{}", serde_json::to_string_pretty(package.summary())?);
        }
        Command::Doctor => doctor::run()?,
        Command::Bench {
            model_dir,
            prompt,
            prompt_tokens,
            prompt_seed,
            samples,
            warmups,
            parallel,
            shared_prefix,
            output,
            reasoning,
            max_tokens,
            prefill_chunk_size,
            eos_token_id,
            moe_backend,
            speculation,
        } => bench::run_local(LocalBenchmarkConfig {
            model_dir,
            prompt,
            prompt_tokens,
            prompt_seed: prompt_seed.unwrap_or_default(),
            samples,
            warmups,
            parallel,
            shared_prefix,
            output,
            reasoning,
            max_tokens,
            prefill_chunk_size,
            eos_token_id,
            moe_backend: moe_backend.into(),
            speculation: speculation.into(),
        })?,
        Command::BenchHttp {
            url,
            model,
            prompt,
            parallel,
            samples,
            warmups,
            output,
            reasoning,
            max_tokens,
        } => bench::run_http(HttpBenchmarkConfig {
            url,
            model,
            prompt,
            parallel,
            samples,
            warmups,
            output,
            reasoning,
            max_tokens,
        })?,
        Command::Serve {
            model,
            model_dir,
            host,
            port,
            max_batch_size,
            max_queue,
        } => serve::run(ServeConfig {
            model,
            model_dir,
            host,
            port,
            max_batch_size,
            max_queue,
        })?,
        Command::Generate {
            model_dir,
            prompt,
            prompt_ids,
            reasoning,
            max_tokens,
            prefill_chunk_size,
            eos_token_id,
            moe_backend,
            speculation,
        } => {
            let model = GigaChat4::load_with_speculation(
                &model_dir,
                moe_backend.into(),
                speculation.into(),
            )
            .with_context(|| format!("could not initialize model at {}", model_dir.display()))?;
            let tokenizer = LocalTokenizer::load(model.package())
                .context("could not load the local tokenizer and chat template")?;
            let prompt_ids = match (prompt, prompt_ids) {
                (Some(prompt), None) => tokenizer
                    .encode_user(&prompt, reasoning)
                    .context("could not render and tokenize the prompt")?,
                (None, Some(ids)) => ids,
                _ => unreachable!("clap requires exactly one prompt input"),
            };
            let mut result = if let Some(chunk_size) = prefill_chunk_size {
                model.generate_with_speculation(
                    &prompt_ids,
                    max_tokens,
                    eos_token_id,
                    chunk_size,
                    speculation.into(),
                )
            } else {
                model.generate_auto(&prompt_ids, max_tokens, eos_token_id, speculation.into())
            }
            .context("generation failed")?;
            result.output_text = Some(
                tokenizer
                    .decode(&result.output_ids)
                    .context("could not decode generated token IDs")?,
            );
            println!("{}", serde_json::to_string_pretty(&result)?);
        }
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn generate_requires_exactly_one_input_form() {
        assert!(
            Cli::try_parse_from(["giga", "generate", "--model-dir", "model"]).is_err(),
            "missing input must be rejected"
        );
        assert!(
            Cli::try_parse_from([
                "giga",
                "generate",
                "--model-dir",
                "model",
                "--prompt",
                "hello",
                "--prompt-ids",
                "1,2",
            ])
            .is_err(),
            "simultaneous text and IDs must be rejected"
        );
        assert!(
            Cli::try_parse_from([
                "giga",
                "generate",
                "--model-dir",
                "model",
                "--prompt",
                "hello",
            ])
            .is_ok()
        );
        assert!(
            Cli::try_parse_from([
                "giga",
                "generate",
                "--model-dir",
                "model",
                "--prompt-ids",
                "1,2",
            ])
            .is_ok()
        );
    }

    #[test]
    fn generate_defaults_to_gather_qmm_and_accepts_legacy_override() {
        let default = Cli::try_parse_from([
            "giga",
            "generate",
            "--model-dir",
            "model",
            "--prompt",
            "hello",
        ])
        .unwrap();
        let Command::Generate {
            moe_backend,
            speculation,
            ..
        } = default.command
        else {
            unreachable!()
        };
        assert!(matches!(moe_backend, MoeBackendArg::GatherQmm));
        assert!(matches!(speculation, SpeculationArg::Off));

        let legacy = Cli::try_parse_from([
            "giga",
            "generate",
            "--model-dir",
            "model",
            "--prompt",
            "hello",
            "--moe-backend",
            "legacy",
        ])
        .unwrap();
        let Command::Generate { moe_backend, .. } = legacy.command else {
            unreachable!()
        };
        assert!(matches!(moe_backend, MoeBackendArg::Legacy));

        let nextn = Cli::try_parse_from([
            "giga",
            "generate",
            "--model-dir",
            "model",
            "--prompt",
            "hello",
            "--speculation",
            "nextn",
        ])
        .unwrap();
        let Command::Generate { speculation, .. } = nextn.command else {
            unreachable!()
        };
        assert!(matches!(speculation, SpeculationArg::NextN));

        let dflash = Cli::try_parse_from([
            "giga",
            "generate",
            "--model-dir",
            "model",
            "--prompt",
            "hello",
            "--speculation",
            "dflash",
        ])
        .unwrap();
        let Command::Generate { speculation, .. } = dflash.command else {
            unreachable!()
        };
        assert!(matches!(speculation, SpeculationArg::DFlash));
    }

    #[test]
    fn serve_requires_logical_model_and_explicit_local_directory() {
        assert!(
            Cli::try_parse_from(["giga", "serve", "--model", "local/gigachat"]).is_err(),
            "model-dir must be required"
        );
        assert!(
            Cli::try_parse_from(["giga", "serve", "--model-dir", "model"]).is_err(),
            "logical model ID must be required"
        );
        let cli = Cli::try_parse_from([
            "giga",
            "serve",
            "--model",
            "local/gigachat",
            "--model-dir",
            "model",
        ])
        .unwrap();
        let Command::Serve {
            model,
            host,
            port,
            max_batch_size,
            max_queue,
            ..
        } = cli.command
        else {
            unreachable!()
        };
        assert_eq!(model, "local/gigachat");
        assert_eq!(host, "127.0.0.1".parse::<std::net::IpAddr>().unwrap());
        assert_eq!(port, 8000);
        assert_eq!(max_batch_size, 1);
        assert_eq!(max_queue, 8);
        assert!(
            Cli::try_parse_from([
                "giga",
                "serve",
                "--model",
                "local/gigachat",
                "--model-dir",
                "model",
                "--host",
                "not-an-ip",
            ])
            .is_err()
        );
        assert!(
            Cli::try_parse_from([
                "giga",
                "serve",
                "--model",
                "local/gigachat",
                "--model-dir",
                "model",
                "--port",
                "0",
            ])
            .is_err()
        );
    }

    #[test]
    fn serve_cohorts_are_opt_in_and_queue_is_bounded() {
        for valid in ["1", "2", "4"] {
            let cli = Cli::try_parse_from([
                "giga",
                "serve",
                "--model",
                "local/gigachat",
                "--model-dir",
                "model",
                "--max-batch-size",
                valid,
                "--max-queue",
                "3",
            ])
            .unwrap();
            let Command::Serve {
                max_batch_size,
                max_queue,
                ..
            } = cli.command
            else {
                unreachable!()
            };
            assert_eq!(max_batch_size, valid.parse::<usize>().unwrap());
            assert_eq!(max_queue, 3);
        }
        for invalid in ["0", "3", "5", "8", "-1", "not-a-number"] {
            assert!(
                Cli::try_parse_from([
                    "giga",
                    "serve",
                    "--model",
                    "local/gigachat",
                    "--model-dir",
                    "model",
                    "--max-batch-size",
                    invalid,
                ])
                .is_err(),
                "invalid max batch size {invalid:?} must be rejected"
            );
        }
        for invalid in ["0", "-1", "not-a-number"] {
            assert!(
                Cli::try_parse_from([
                    "giga",
                    "serve",
                    "--model",
                    "local/gigachat",
                    "--model-dir",
                    "model",
                    "--max-queue",
                    invalid,
                ])
                .is_err(),
                "invalid queue bound {invalid:?} must be rejected"
            );
        }
    }

    #[test]
    fn benchmark_commands_validate_counts_and_expose_generation_options() {
        let cli = Cli::try_parse_from([
            "giga",
            "bench",
            "--model-dir",
            "model",
            "--prompt",
            "hello",
            "--samples",
            "2",
            "--warmups",
            "1",
            "--output",
            "bench.json",
            "--reasoning",
            "false",
            "--max-tokens",
            "7",
            "--prefill-chunk-size",
            "128",
            "--eos-token-id",
            "4294967295",
            "--moe-backend",
            "legacy",
            "--speculation",
            "nextn",
        ])
        .unwrap();
        let Command::Bench {
            samples,
            warmups,
            parallel,
            shared_prefix,
            reasoning,
            max_tokens,
            prefill_chunk_size,
            eos_token_id,
            moe_backend,
            speculation,
            ..
        } = cli.command
        else {
            unreachable!()
        };
        assert_eq!((samples, warmups, max_tokens), (2, 1, 7));
        assert_eq!(parallel, 1);
        assert_eq!(shared_prefix, None);
        assert!(!reasoning);
        assert_eq!(prefill_chunk_size, Some(128));
        assert_eq!(eos_token_id, u32::MAX);
        assert!(matches!(moe_backend, MoeBackendArg::Legacy));
        assert!(matches!(speculation, SpeculationArg::NextN));

        assert!(
            Cli::try_parse_from([
                "giga",
                "bench",
                "--model-dir",
                "model",
                "--prompt",
                "hello",
                "--samples",
                "0",
            ])
            .is_err()
        );
        assert!(Cli::try_parse_from(["giga", "doctor"]).is_ok());
        assert!(
            Cli::try_parse_from([
                "giga",
                "bench-http",
                "--prompt",
                "hello",
                "--samples",
                "2",
                "--warmups",
                "0",
            ])
            .is_ok()
        );
    }

    #[test]
    fn local_benchmark_parallel_is_opt_in_restricted_and_rejects_speculation() {
        let default = Cli::try_parse_from([
            "giga",
            "bench",
            "--model-dir",
            "model",
            "--prompt-tokens",
            "64",
        ])
        .unwrap();
        let Command::Bench {
            parallel,
            shared_prefix,
            ..
        } = default.command
        else {
            unreachable!()
        };
        assert_eq!(parallel, 1);
        assert_eq!(shared_prefix, None);

        for valid in ["1", "2", "4"] {
            let cli = Cli::try_parse_from([
                "giga",
                "bench",
                "--model-dir",
                "model",
                "--prompt-tokens",
                "64",
                "--parallel",
                valid,
            ])
            .unwrap();
            let Command::Bench { parallel, .. } = cli.command else {
                unreachable!()
            };
            assert_eq!(parallel, valid.parse::<usize>().unwrap());
        }
        for invalid in ["0", "3", "5", "8", "-1", "not-a-number"] {
            assert!(
                Cli::try_parse_from([
                    "giga",
                    "bench",
                    "--model-dir",
                    "model",
                    "--prompt-tokens",
                    "64",
                    "--parallel",
                    invalid,
                ])
                .is_err(),
                "invalid local parallel count {invalid:?} must be rejected"
            );
        }

        for speculation in ["nextn", "dflash"] {
            let cli = Cli::try_parse_from([
                "giga",
                "bench",
                "--model-dir",
                "model",
                "--prompt-tokens",
                "64",
                "--parallel",
                "2",
                "--speculation",
                speculation,
            ])
            .unwrap();
            let Command::Bench {
                parallel,
                speculation,
                ..
            } = cli.command
            else {
                unreachable!()
            };
            let config = LocalBenchmarkConfig {
                model_dir: PathBuf::from("unused"),
                prompt: None,
                prompt_tokens: Some(64),
                prompt_seed: 0,
                samples: 1,
                warmups: 0,
                parallel,
                shared_prefix: None,
                output: None,
                reasoning: false,
                max_tokens: 4,
                prefill_chunk_size: Some(1024),
                eos_token_id: DEFAULT_EOS_TOKEN_ID,
                moe_backend: MoeBackend::GatherQmm,
                speculation: speculation.into(),
            };
            let error = config.validate().unwrap_err().to_string();
            assert!(error.contains("only --speculation off"), "{error}");
        }
    }

    #[test]
    fn local_benchmark_shared_prefix_cli_parsing() {
        for parallel in ["2", "4"] {
            let cli = Cli::try_parse_from([
                "giga",
                "bench",
                "--model-dir",
                "model",
                "--prompt-tokens",
                "64",
                "--parallel",
                parallel,
                "--shared-prefix",
                "32",
            ])
            .unwrap();
            let Command::Bench {
                parallel,
                shared_prefix,
                ..
            } = cli.command
            else {
                unreachable!()
            };
            assert!(matches!(parallel, 2 | 4));
            assert_eq!(shared_prefix, Some(32));
        }

        for invalid in [
            "0",
            "-1",
            "not-a-number",
            "999999999999999999999999999999999999",
        ] {
            assert!(
                Cli::try_parse_from([
                    "giga",
                    "bench",
                    "--model-dir",
                    "model",
                    "--prompt-tokens",
                    "64",
                    "--parallel",
                    "2",
                    "--shared-prefix",
                    invalid,
                ])
                .is_err(),
                "invalid shared prefix {invalid:?} must be rejected"
            );
        }
    }

    #[test]
    fn http_benchmark_parallel_is_opt_in_and_restricted() {
        let default = Cli::try_parse_from(["giga", "bench-http", "--prompt", "hello"]).unwrap();
        let Command::BenchHttp { parallel, .. } = default.command else {
            unreachable!()
        };
        assert_eq!(parallel, 1);

        for valid in ["1", "2", "4"] {
            let cli = Cli::try_parse_from([
                "giga",
                "bench-http",
                "--prompt",
                "hello",
                "--parallel",
                valid,
            ])
            .unwrap();
            let Command::BenchHttp { parallel, .. } = cli.command else {
                unreachable!()
            };
            assert_eq!(parallel, valid.parse::<usize>().unwrap());
        }
        for invalid in ["0", "3", "5", "8", "-1", "not-a-number"] {
            assert!(
                Cli::try_parse_from([
                    "giga",
                    "bench-http",
                    "--prompt",
                    "hello",
                    "--parallel",
                    invalid,
                ])
                .is_err(),
                "invalid parallel count {invalid:?} must be rejected"
            );
        }
    }

    #[test]
    fn benchmark_accepts_exactly_one_deterministic_or_text_prompt() {
        let cli = Cli::try_parse_from([
            "giga",
            "bench",
            "--model-dir",
            "model",
            "--prompt-tokens",
            "1024",
            "--prompt-seed",
            "7",
        ])
        .unwrap();
        let Command::Bench {
            prompt,
            prompt_tokens,
            prompt_seed,
            ..
        } = cli.command
        else {
            unreachable!()
        };
        assert_eq!(prompt, None);
        assert_eq!(prompt_tokens, Some(1024));
        assert_eq!(prompt_seed, Some(7));
        assert!(
            Cli::try_parse_from([
                "giga",
                "bench",
                "--model-dir",
                "model",
                "--prompt",
                "hello",
                "--prompt-tokens",
                "128",
            ])
            .is_err()
        );
        assert!(Cli::try_parse_from(["giga", "bench", "--model-dir", "model"]).is_err());
        assert!(
            Cli::try_parse_from([
                "giga",
                "bench",
                "--model-dir",
                "model",
                "--prompt",
                "hello",
                "--prompt-seed",
                "7",
            ])
            .is_err()
        );
    }

    #[test]
    fn prefill_chunk_size_defaults_to_auto_and_rejects_zero() {
        let default = Cli::try_parse_from([
            "giga",
            "generate",
            "--model-dir",
            "model",
            "--prompt",
            "hello",
        ])
        .unwrap();
        let Command::Generate {
            prefill_chunk_size, ..
        } = default.command
        else {
            unreachable!()
        };
        assert_eq!(prefill_chunk_size, None);

        let custom = Cli::try_parse_from([
            "giga",
            "generate",
            "--model-dir",
            "model",
            "--prompt",
            "hello",
            "--prefill-chunk-size",
            "1",
        ])
        .unwrap();
        let Command::Generate {
            prefill_chunk_size, ..
        } = custom.command
        else {
            unreachable!()
        };
        assert_eq!(prefill_chunk_size, Some(1));

        for invalid in ["0", "-1", "not-a-number"] {
            assert!(
                Cli::try_parse_from([
                    "giga",
                    "generate",
                    "--model-dir",
                    "model",
                    "--prompt",
                    "hello",
                    "--prefill-chunk-size",
                    invalid,
                ])
                .is_err(),
                "invalid chunk size {invalid:?} must be rejected"
            );
        }
    }

    #[test]
    fn text_prompt_defaults_to_template_reasoning_and_accepts_explicit_false() {
        let default = Cli::try_parse_from([
            "giga",
            "generate",
            "--model-dir",
            "model",
            "--prompt",
            "hello",
        ])
        .unwrap();
        let Command::Generate { reasoning, .. } = default.command else {
            unreachable!()
        };
        assert_eq!(reasoning, DEFAULT_REASONING);

        let instant = Cli::try_parse_from([
            "giga",
            "generate",
            "--model-dir",
            "model",
            "--prompt",
            "hello",
            "--reasoning",
            "false",
        ])
        .unwrap();
        let Command::Generate { reasoning, .. } = instant.command else {
            unreachable!()
        };
        assert!(!reasoning);
    }
}
