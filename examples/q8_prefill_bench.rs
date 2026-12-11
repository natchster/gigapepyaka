use std::time::Instant;

use anyhow::Result;
use clap::Parser;
use giga_engine::ops::Linear;
use half::bf16;
use mlx_rs::Array;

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
}

fn main() -> Result<()> {
    let args = Args::parse();
    let elements = (args.rows * args.inputs) as usize;
    let quantized = (0..elements)
        .map(|index| ((index * 37 + index / args.inputs as usize * 29) % 256) as u8)
        .collect::<Vec<_>>();
    let packed = quantized
        .chunks_exact(4)
        .map(|bytes| {
            u32::from(bytes[0])
                | (u32::from(bytes[1]) << 8)
                | (u32::from(bytes[2]) << 16)
                | (u32::from(bytes[3]) << 24)
        })
        .collect::<Vec<_>>();
    let groups = args.inputs / 64;
    let scales = (0..args.rows * groups)
        .map(|index| bf16::from_f32(0.00003125 * (1 + index % 5) as f32))
        .collect::<Vec<_>>();
    let biases = (0..args.rows * groups)
        .map(|index| bf16::from_f32((index % 7) as f32 * 0.0000625 - 0.0001875))
        .collect::<Vec<_>>();
    let linear = Linear::Affine {
        weight: Array::from_slice(&packed, &[args.rows, args.inputs / 4]),
        scales: Array::from_slice(&scales, &[args.rows, groups]),
        biases: Array::from_slice(&biases, &[args.rows, groups]),
        bits: 8,
    };
    let input = (0..args.tokens * args.inputs)
        .map(|index| bf16::from_f32((index % 29) as f32 * 0.03125 - 0.4375))
        .collect::<Vec<_>>();
    let input = Array::from_slice(&input, &[args.tokens, args.inputs]);

    for variant in [0, 1, 2] {
        for _ in 0..2 {
            run(&linear, &input, variant)?.eval()?;
        }
    }
    let expected = run(&linear, &input, 0)?.to_vec_cast::<f32>()?;
    let mut times = [Vec::new(), Vec::new(), Vec::new()];
    let mut errors = [0.0_f32; 2];
    for sample in 0..args.samples {
        let order: &[usize] = if sample % 2 == 0 {
            &[0, 1, 2, 2, 1, 0]
        } else {
            &[2, 1, 0, 0, 1, 2]
        };
        for &variant in order {
            let start = Instant::now();
            let output = run(&linear, &input, variant)?;
            output.eval()?;
            times[variant].push(start.elapsed().as_secs_f64());
            if variant != 0 {
                let actual = output.to_vec_cast::<f32>()?;
                for (&actual, &expected) in actual.iter().zip(&expected) {
                    anyhow::ensure!(actual.is_finite() && expected.is_finite());
                    let error = (actual - expected).abs();
                    anyhow::ensure!(error <= 4.0 + 0.05 * expected.abs());
                    errors[variant - 1] = errors[variant - 1].max(error);
                }
            }
        }
    }
    let summaries = times.map(|mut values| {
        values.sort_by(f64::total_cmp);
        serde_json::json!({
            "mean_seconds": values.iter().sum::<f64>() / values.len() as f64,
            "median_seconds": values[values.len() / 2],
            "min_seconds": values[0],
            "max_seconds": values[values.len() - 1],
        })
    });
    println!(
        "{}",
        serde_json::json!({
            "shape": [args.tokens, args.rows, args.inputs],
            "mlx": summaries[0],
            "bm32": summaries[1],
            "bm64": summaries[2],
            "bm32_max_abs_error": errors[0],
            "bm64_max_abs_error": errors[1],
        })
    );
    Ok(())
}

fn run(linear: &Linear, input: &Array, variant: usize) -> Result<Array> {
    Ok(match variant {
        0 => linear.forward_mlx(input)?,
        1 => linear.forward_tiled(input, 32)?,
        2 => linear.forward_tiled(input, 64)?,
        _ => unreachable!(),
    })
}
