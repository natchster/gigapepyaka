use std::path::PathBuf;

use anyhow::{Context, Result};
use clap::{Parser, Subcommand};
use giga_engine::{
    engine::{DEFAULT_EOS_TOKEN_ID, GigaChat4},
    model::ModelPackage,
};

#[derive(Parser)]
#[command(name = "giga", version, about = "Local-only GigaChat engine")]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Validate a local model package and print its metadata as JSON.
    Inspect {
        /// Existing local model directory.
        #[arg(long, alias = "model-dir", value_name = "PATH")]
        model: PathBuf,
    },
    /// Run ordinary greedy generation from a local Q8 model.
    Generate {
        /// Existing local model directory.
        #[arg(long = "model-dir", alias = "model", value_name = "PATH")]
        model_dir: PathBuf,
        /// Comma-separated prompt token IDs.
        #[arg(long, value_delimiter = ',', value_name = "ID,...")]
        prompt_ids: Vec<u32>,
        /// Maximum number of greedy output tokens.
        #[arg(long, default_value_t = 24)]
        max_tokens: usize,
        /// End-of-sequence token ID. EOS itself is not included in output_ids.
        #[arg(long, default_value_t = DEFAULT_EOS_TOKEN_ID)]
        eos_token_id: u32,
    },
}

fn main() -> Result<()> {
    match Cli::parse().command {
        Command::Inspect { model } => {
            let package = ModelPackage::load(&model)
                .with_context(|| format!("could not inspect model at {}", model.display()))?;
            println!("{}", serde_json::to_string_pretty(package.summary())?);
        }
        Command::Generate {
            model_dir,
            prompt_ids,
            max_tokens,
            eos_token_id,
        } => {
            let model = GigaChat4::load(&model_dir).with_context(|| {
                format!("could not initialize model at {}", model_dir.display())
            })?;
            let result = model
                .generate(&prompt_ids, max_tokens, eos_token_id)
                .context("generation failed")?;
            println!("{}", serde_json::to_string_pretty(&result)?);
        }
    }

    Ok(())
}
