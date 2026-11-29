use std::path::PathBuf;

use anyhow::{Context, Result};
use clap::{Parser, Subcommand};
use giga_engine::model::ModelPackage;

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
        #[arg(long, value_name = "PATH")]
        model: PathBuf,
    },
}

fn main() -> Result<()> {
    match Cli::parse().command {
        Command::Inspect { model } => {
            let package = ModelPackage::load(&model)
                .with_context(|| format!("could not inspect model at {}", model.display()))?;
            println!("{}", serde_json::to_string_pretty(package.summary())?);
        }
    }

    Ok(())
}
