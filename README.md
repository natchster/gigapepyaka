# Gigapepyaka

Gigapepyaka is an experimental, local-only **GigaChat4-37B-A4B-MLX** inference engine for Apple Silicon with verified Q4/Q6/Q8 support. Rust owns model state, the CLI, and serving; MLX and custom Metal kernels perform computation. It supports direct generation, repeatable benchmarks, and an OpenAI-compatible local API using explicit local weights.

See the [user guide](docs/USER_GUIDE.md), [benchmark evidence](docs/BENCHMARKS.md), [optimization research](docs/RESEARCH.md), and [technical roadmap](docs/PLAN.md) for details.

![Gigapepyaka project cover](docs/giga.png)

## License and model sources

The engine code is available under the [MIT License](LICENSE). Engine code and model weights have separate licenses.

**GigaChat4-37B-A4B is noncommercial-only.** Its upstream *Noncommercial License 1.0* prohibits commercial use, including commercially generated outputs. Read the license supplied with the selected checkpoint. Model weights are not included.

- [Original GigaChat4-37B-A4B](https://huggingface.co/ai-sage/GigaChat4-37B-A4B)
- [Q8 checkpoint](https://huggingface.co/lesa80/GigaChat4-37B-A4B-MLX-Q8)
- [Q4 checkpoint](https://huggingface.co/lesa80/GigaChat4-37B-A4B-MLX-Q4)
- [Official Q6_K GGUF for local conversion](https://huggingface.co/ai-sage/GigaChat4-37B-A4B-GGUF/tree/main/GigaChat4-37B-A4B-Q6_K)
- [Private MLX Q6 conversion](https://huggingface.co/natchster/GigaChat4-37B-A4B-MLX-Q6) (owner access required)

## Requirements

- Apple Silicon Mac; **64 GB RAM or more** recommended.
- macOS with Metal support.
- Full Xcode at `/Applications/Xcode.app`.
- A current Rust toolchain.
- An existing local model directory. The engine never downloads model files automatically.

Only the reference M4 Pro/64 GB machine is physically verified. Other machines require local validation and calibration.

## Build and test

```bash
export DEVELOPER_DIR=/Applications/Xcode.app/Contents/Developer
cargo build --release
cargo test --release --all-targets
```

Set a model path and validate it:

```bash
export MODEL="$HOME/.lmstudio/models/lesa80/GigaChat4-37B-A4B-MLX-Q8"
target/release/giga doctor
target/release/giga inspect --model-dir "$MODEL"
```

## Generate text

```bash
target/release/giga generate \
  --model-dir "$MODEL" \
  --prompt "Назови столицу России." \
  --reasoning false \
  --max-tokens 24
```

Use `--prompt-ids` for deterministic input. `--speculation off|nextn|dflash` selects ordinary, NextN, or DFlash2 greedy generation. See [generation options](docs/USER_GUIDE.md#generate-text).

## Run the local server

```bash
target/release/giga serve \
  --model local/gigachat \
  --model-dir "$MODEL" \
  --host 127.0.0.1 \
  --port 8000
```

The server provides health/readiness, model discovery, and streaming or non-streaming OpenAI chat completions. See the [server API and examples](docs/USER_GUIDE.md#local-http-server).

## Current core performance

Measurements use the reference M4 Pro/64 GB and the local checkpoints identified below. Values are arithmetic means. Fixed64 uses 19 explicit input IDs and 64 greedy output tokens; round-trip throughput includes prefill and detokenization. Splash uses streaming HTTP and DFlash2; its warm prefill uses unique seeded prompts to prevent prefix-cache hits. Full conditions, output hashes, memory data, and historical controls are in [benchmark evidence](docs/BENCHMARKS.md).

Gigapepyaka leads every fresh warm GigaChat comparison, including llama.cpp PR32767. Q4's refreshed cold rows exceed current Q6 at every size. Q6 leads fresh Q8 warm prefill and fixed64; cold Q6 leads Q8 at 128/512/1K and fixed64, with 2K on par.

### Warm prefill tok/s

| Model | Implementation | 128 | 512 | 1024 | 2048 |
|---|---|---:|---:|---:|---:|
| GigaChat4-37B Q8 | applerum MLX-LM | 413.1 | 654.6 | 651.0 | 628.9 |
| GigaChat4-37B Q8 | llama.cpp PR32767 Q8_0 | 437.1 | 623.2 | 620.7 | 524.3 |
| GigaChat4-37B Q8 | Gigapepyaka | **566.7** | **909.2** | **988.3** | **1008.0** |
| GigaChat4-37B Q4 | applerum MLX-LM | 425.5 | 652.3 | 671.2 | 697.6 |
| GigaChat4-37B Q4 | llama.cpp PR32767 Q4_K_M | 443.1 | 636.1 | 625.1 | 537.9 |
| GigaChat4-37B Q4 | Gigapepyaka | **632.9** | **925.4** | **985.8** | **879.0** |
| GigaChat4-37B Q6 | applerum MLX-LM | 365.2 | 579.8 | 587.9 | 645.8 |
| GigaChat4-37B Q6 | llama.cpp PR32767 Q6_K | 431.8 | 623.8 | 626.9 | 546.1 |
| GigaChat4-37B Q6 | Gigapepyaka | **600.1** | **922.0** | **991.5** | **1009.8** |
| Qwen4-35B-A3B oQ4e | MLX-VLM, historical | 352.6 | 628.8 | 577.9 | 564.1 |
| Qwen4-35B-A3B Q8 | Splash 1.9.3 DFlash2, HTTP | 431.0 | 802.0 | 943.0 | 978.8 |

### Warm TTFT, s

| Model | Implementation | 128 | 512 | 1024 | 2048 |
|---|---|---:|---:|---:|---:|
| GigaChat4-37B Q8 | applerum MLX-LM | 0.31 | 0.78 | 1.58 | 3.26 |
| GigaChat4-37B Q8 | llama.cpp PR32767 Q8_0 | 0.29 | 0.82 | 1.65 | 3.91 |
| GigaChat4-37B Q8 | Gigapepyaka | **0.23** | **0.56** | **1.04** | **2.03** |
| GigaChat4-37B Q4 | applerum MLX-LM | 0.30 | 0.79 | 1.53 | 2.94 |
| GigaChat4-37B Q4 | llama.cpp PR32767 Q4_K_M | 0.29 | 0.80 | 1.64 | 3.81 |
| GigaChat4-37B Q4 | Gigapepyaka | **0.20** | **0.55** | **1.04** | **2.33** |
| GigaChat4-37B Q6 | applerum MLX-LM | 0.35 | 0.88 | 1.74 | 3.18 |
| GigaChat4-37B Q6 | llama.cpp PR32767 Q6_K | 0.30 | 0.82 | 1.63 | 3.75 |
| GigaChat4-37B Q6 | Gigapepyaka | **0.21** | **0.56** | **1.03** | **2.03** |
| Qwen4-35B-A3B oQ4e | MLX-VLM, historical | 0.36 | 0.81 | 1.77 | 3.63 |
| Qwen4-35B-A3B Q8 | Splash 1.9.3 DFlash2, HTTP | 0.30 | 0.64 | 1.09 | 2.09 |

### Warm decode and round trip

| Model | Implementation | Decode tok/s | Round-trip output tok/s |
|---|---|---:|---:|
| GigaChat4-37B Q8 | applerum MLX-LM | 43.1 | 39.9 |
| GigaChat4-37B Q8 | Gigapepyaka, speculation off | **57.3** | **53.3** |
| GigaChat4-37B Q4 | applerum MLX-LM | 57.4 | 52.9 |
| GigaChat4-37B Q4 | Gigapepyaka, speculation off | **93.7** | **85.2** |
| GigaChat4-37B Q6 | applerum MLX-LM | 49.4 | 45.4 |
| GigaChat4-37B Q6 | Gigapepyaka, speculation off | **69.9** | **63.9** |
| Qwen4-35B-A3B oQ4e | MLX-VLM, historical | 42.4 | 39.6 |
| Qwen4-35B-A3B Q8 | Splash 1.9.3 DFlash2, HTTP | 152.0 | 129.9 |

### Cold prefill tok/s

| Model | Implementation | 128 | 512 | 1024 | 2048 |
|---|---|---:|---:|---:|---:|
| GigaChat4-37B Q8 | applerum MLX-LM | 55.3 | 173.6 | 231.8 | 307.6 |
| GigaChat4-37B Q8 | Gigapepyaka | **336.2** | **640.3** | **942.4** | **973.7** |
| GigaChat4-37B Q4 | applerum MLX-LM | 401.0 | 670.0 | 731.9 | 740.8 |
| GigaChat4-37B Q4 | Gigapepyaka | **578.6** | **901.1** | **976.4** | **998.4** |
| GigaChat4-37B Q6 | applerum MLX-LM | 192.1 | 468.5 | 589.6 | 654.2 |
| GigaChat4-37B Q6 | Gigapepyaka | **560.5** | **899.7** | **948.7** | **973.5** |
| Qwen4-35B-A3B oQ4e | MLX-VLM, historical | 79.5 | 202.6 | 307.5 | 409.3 |
| Qwen4-35B-A3B Q8 | Splash 1.9.3 DFlash2, HTTP | 95.3 | 300.2 | 526.5 | 999.3 |

### Cold TTFT, s

| Model | Implementation | 128 | 512 | 1024 | 2048 |
|---|---|---:|---:|---:|---:|
| GigaChat4-37B Q8 | applerum MLX-LM | 2.32 | 2.97 | 5.11 | 6.72 |
| GigaChat4-37B Q8 | Gigapepyaka | **0.49** | **0.94** | **1.09** | **2.10** |
| GigaChat4-37B Q4 | applerum MLX-LM | 0.32 | 0.76 | 1.40 | 2.76 |
| GigaChat4-37B Q4 | Gigapepyaka | **0.22** | **0.57** | **1.05** | **2.05** |
| GigaChat4-37B Q6 | applerum MLX-LM | 0.67 | 1.09 | 1.74 | 3.13 |
| GigaChat4-37B Q6 | Gigapepyaka | **0.23** | **0.57** | **1.08** | **2.10** |
| Qwen4-35B-A3B oQ4e | MLX-VLM, historical | 1.70 | 2.53 | 3.33 | 5.00 |
| Qwen4-35B-A3B Q8 | Splash 1.9.3 DFlash2, HTTP | 1.39 | 1.72 | 1.95 | 2.05 |

### Cold decode and round trip

Cold values are means of fresh fixed64 processes.

| Model | Implementation | Decode tok/s | Round-trip output tok/s |
|---|---|---:|---:|
| GigaChat4-37B Q8 | applerum MLX-LM | 44.4 | 15.1 |
| GigaChat4-37B Q8 | Gigapepyaka, speculation off | **58.1** | **52.6** |
| GigaChat4-37B Q4 | applerum MLX-LM | 61.4 | 51.4 |
| GigaChat4-37B Q4 | Gigapepyaka, speculation off | **97.4** | **85.3** |
| GigaChat4-37B Q6 | applerum MLX-LM | 52.0 | 33.7 |
| GigaChat4-37B Q6 | Gigapepyaka, speculation off | **70.4** | **62.5** |
| Qwen4-35B-A3B oQ4e | MLX-VLM, historical | 38.7 | 20.7 |
| Qwen4-35B-A3B Q8 | Splash 1.9.3 DFlash2, HTTP | 66.4 | 38.7 |

## Benchmarks

```bash
target/release/giga bench \
  --model-dir "$MODEL" \
  --prompt "Назови столицу России." \
  --reasoning false \
  --max-tokens 64 \
  --eos-token-id 4294967295 \
  --samples 3 \
  --warmups 1
```

For real HTTP requests against a separately running server, use `giga bench-http`. See [benchmark definitions and reproduction commands](docs/BENCHMARKS.md#reproduction).
