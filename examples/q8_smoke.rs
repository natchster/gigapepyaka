use std::{fs, path::PathBuf};

use anyhow::{Context, Result};
use clap::Parser;
use mlx_rs::{
    Array,
    ops::{self, QuantizationMode, QuantizedMatmulOptions},
};

#[derive(Parser)]
struct Args {
    #[arg(long)]
    model: PathBuf,
    #[arg(long, default_value = "model.layers.0.mlp.gate_proj.weight")]
    weight: String,
}

fn main() -> Result<()> {
    let args = Args::parse();
    let index: serde_json::Value = serde_json::from_slice(
        &fs::read(args.model.join("model.safetensors.index.json"))?,
    )?;
    let shard = index["weight_map"][&args.weight]
        .as_str()
        .context("weight is absent from the shard index")?;
    let tensors = Array::load_safetensors(args.model.join(shard))?;
    let weight = &tensors[&args.weight];
    let scales = &tensors[&args.weight.replace(".weight", ".scales")];
    let biases = &tensors[&args.weight.replace(".weight", ".biases")];
    let input_size = weight.shape()[1] * 4;
    let input = Array::from_slice(&vec![0.001_f32; input_size as usize], &[1, input_size]);
    let output = ops::quantized_matmul(
        &input,
        weight,
        scales,
        Some(biases),
        QuantizedMatmulOptions {
            mode: QuantizationMode::Affine,
            group_size: Some(64),
            bits: Some(8),
            transpose: true,
        },
    )?;
    output.eval()?;
    println!(
        "{}",
        serde_json::json!({
            "weight": args.weight,
            "shard": shard,
            "weight_shape": weight.shape(),
            "weight_dtype": format!("{:?}", weight.dtype()),
            "output_shape": output.shape(),
            "output_prefix": output.to_vec_cast::<f32>()?[..2].to_vec(),
        })
    );
    Ok(())
}
