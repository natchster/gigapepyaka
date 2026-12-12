use std::time::Instant;

use anyhow::Result;
use clap::Parser;
use giga_engine::ops::Linear;
use half::bf16;
use mlx_rs::{Array, ops};

#[derive(Parser)]
struct Args {
    #[arg(long)]
    rows: i32,
    #[arg(long)]
    inputs: i32,
    #[arg(long)]
    tokens: i32,
    #[arg(long, default_value_t = 7)]
    samples: usize,
    #[arg(long, default_value_t = 8)]
    bits: u8,
}

fn main() -> Result<()> {
    let args = Args::parse();
    anyhow::ensure!([4, 6, 8].contains(&args.bits), "bits must be 4, 6, or 8");
    anyhow::ensure!(args.samples > 0, "samples must be positive");
    let weights = (0..args.rows * args.inputs)
        .map(|index| {
            let index = index as usize;
            bf16::from_f32(
                ((index * 37 + index / args.inputs as usize * 29) % 256) as f32 * 0.00390625 - 0.5,
            )
        })
        .collect::<Vec<_>>();
    let weights = Array::from_slice(&weights, &[args.rows, args.inputs]);
    let (packed, scales, biases) = ops::quantize(
        &weights,
        ops::QuantizeOptions {
            mode: ops::QuantizationMode::Affine,
            group_size: Some(64),
            bits: Some(i32::from(args.bits)),
        },
    )?;
    let linear = Linear::Affine {
        weight: packed,
        scales,
        biases: biases.expect("affine quantization returns biases"),
        bits: args.bits,
    };
    let input = (0..args.tokens * args.inputs)
        .map(|index| bf16::from_f32((index % 29) as f32 * 0.03125 - 0.4375))
        .collect::<Vec<_>>();
    let input = Array::from_slice(&input, &[args.tokens, args.inputs]);

    for _ in 0..2 {
        linear.forward_mlx(&input)?.eval()?;
    }
    let mut times = Vec::with_capacity(args.samples);
    for _ in 0..args.samples {
        let start = Instant::now();
        let output = linear.forward_mlx(&input)?;
        output.eval()?;
        times.push(start.elapsed().as_secs_f64());
        anyhow::ensure!(output.to_vec_cast::<f32>()?.iter().all(|x| x.is_finite()));
    }
    times.sort_by(f64::total_cmp);
    println!(
        "{}",
        serde_json::json!({
            "shape": [args.tokens, args.rows, args.inputs],
            "bits": args.bits,
            "mlx": {
                "mean_seconds": times.iter().sum::<f64>() / times.len() as f64,
                "median_seconds": times[times.len() / 2],
                "min_seconds": times[0],
                "max_seconds": times[times.len() - 1],
            },
        })
    );
    Ok(())
}
