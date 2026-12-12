import argparse
import hashlib
import json
import re
import shutil
from functools import lru_cache
from pathlib import Path

import mlx.core as mx
from gguf import GGUFReader, quants

SOURCE_REPO = "ai-sage/GigaChat4-37B-A4B-GGUF"
SOURCE_REVISION = "833bd9ec0f37a08bb16f142a915092cc27f8df72"
SHARD_COUNT = 34


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("reference", type=Path)
    parser.add_argument("target", type=Path)
    args = parser.parse_args()
    if args.target.exists() and any(args.target.iterdir()):
        raise ValueError(f"target is not empty: {args.target}")
    args.target.mkdir(parents=True, exist_ok=True)

    reader = GGUFReader(str(args.source))
    tensors = {tensor.name: tensor for tensor in reader.tensors}
    reference_index = json.loads((args.reference / "model.safetensors.index.json").read_text())
    reference_names = set(reference_index["weight_map"])
    used_sources = set()

    @lru_cache(maxsize=4)
    def raw_np(name):
        used_sources.add(name)
        tensor = tensors[name]
        return quants.dequantize(tensor.data, tensor.tensor_type)

    def mx_tensor(name):
        return mx.array(raw_np(name)).astype(mx.bfloat16)

    def source_array(expected):
        if expected == "model.embed_tokens.weight":
            return mx_tensor("token_embd.weight")
        if expected == "lm_head.weight":
            return mx_tensor("output.weight")
        if expected.startswith("model.norm."):
            suffix = expected.removeprefix("model.norm.")
            names = {
                "weight": "output_norm.weight",
                "gate_up_projection.weight": "output_norm_gate_up.weight",
                "gate_down_projection.weight": "output_norm_gate_down.weight",
            }
            return mx_tensor(names[suffix])

        match = re.match(r"model\.layers\.(\d+)\.(.+)", expected)
        if not match:
            raise KeyError(expected)
        layer = int(match.group(1))
        name = match.group(2)
        prefix = f"blk.{layer}."

        if name.startswith("mlp.experts."):
            match_expert = re.match(r"mlp\.experts\.(\d+)\.(gate_proj|up_proj|down_proj)\.weight", name)
            if not match_expert:
                raise KeyError(expected)
            expert = int(match_expert.group(1))
            projection = match_expert.group(2)
            source_name = {
                "gate_proj": "ffn_gate_exps.weight",
                "up_proj": "ffn_up_exps.weight",
                "down_proj": "ffn_down_exps.weight",
            }[projection]
            return mx.array(raw_np(prefix + source_name)[expert]).astype(mx.bfloat16)

        if name.startswith("mlp.shared_experts."):
            projection = name.removeprefix("mlp.shared_experts.")
            source_name = {
                "gate_proj.weight": "ffn_gate_shexp.weight",
                "up_proj.weight": "ffn_up_shexp.weight",
                "down_proj.weight": "ffn_down_shexp.weight",
            }[projection]
            return mx_tensor(prefix + source_name)

        if name.startswith("mlp."):
            projection = name.removeprefix("mlp.")
            source_name = {
                "gate_proj.weight": "ffn_gate.weight",
                "up_proj.weight": "ffn_up.weight",
                "down_proj.weight": "ffn_down.weight",
                "gate.weight": "ffn_gate_inp.weight",
                "gate.e_score_correction_bias": "exp_probs_b.bias",
            }.get(projection)
            if source_name is None:
                raise KeyError(expected)
            return mx_tensor(prefix + source_name)

        norm_match = re.match(
            r"(input_layernorm|post_attention_layernorm|post_self_attn_layernorm|post_feedforward_layernorm)\.(.+)",
            name,
        )
        if norm_match:
            norm = {
                "input_layernorm": "attn_norm",
                "post_attention_layernorm": "ffn_norm",
                "post_self_attn_layernorm": "post_attention_norm",
                "post_feedforward_layernorm": "post_ffw_norm",
            }[norm_match.group(1)]
            suffix = {
                "weight": ".weight",
                "gate_up_projection.weight": "_gate_up.weight",
                "gate_down_projection.weight": "_gate_down.weight",
            }[norm_match.group(2)]
            return mx_tensor(prefix + norm + suffix)

        if name.startswith("self_attn."):
            attention = name.removeprefix("self_attn.")
            if attention == "A_log":
                import numpy as np
                return mx.array(np.log(-raw_np(prefix + "ssm_a"))).astype(mx.bfloat16)
            if attention == "dt_bias":
                return mx_tensor(prefix + "ssm_dt.bias")
            if attention == "conv1d.weight":
                return mx.array(raw_np(prefix + "ssm_conv1d.weight")[:, None, :]).astype(mx.bfloat16)
            if attention == "norm.weight":
                return mx_tensor(prefix + "ssm_norm.weight")
            if attention == "out_proj.weight":
                return mx_tensor(prefix + "ssm_out.weight")
            if attention == "in_proj_qkvz.weight":
                qkv = raw_np(prefix + "attn_qkv.weight")
                z = raw_np(prefix + "attn_gate.weight")
                q = qkv[:2048].T.reshape(2560, 16, 128)
                k = qkv[2048:4096].T.reshape(2560, 16, 128)
                v = qkv[4096:].T.reshape(2560, 16, 256)
                z = z.T.reshape(2560, 16, 256)
                import numpy as np
                merged = np.concatenate([q, k, v, z], axis=-1).reshape(2560, 12288).T
                return mx.array(merged).astype(mx.bfloat16)
            if attention == "in_proj_ba.weight":
                beta = raw_np(prefix + "ssm_beta.weight").T.reshape(2560, 16, 2)
                alpha = raw_np(prefix + "ssm_alpha.weight").T.reshape(2560, 16, 2)
                import numpy as np
                merged = np.concatenate([beta, alpha], axis=-1).reshape(2560, 64).T
                return mx.array(merged).astype(mx.bfloat16)
            if attention == "kv_b_proj.weight":
                k = raw_np(prefix + "attn_k_b.weight").transpose(0, 2, 1)
                v = raw_np(prefix + "attn_v_b.weight")
                import numpy as np
                merged = np.concatenate([k, v], axis=1).reshape(8192, 512)
                return mx.array(merged).astype(mx.bfloat16)
            attention_names = {
                "q_a_proj.weight": "attn_q_a.weight",
                "q_b_proj.weight": "attn_q_b.weight",
                "kv_a_proj_with_mqa.weight": "attn_kv_a_mqa.weight",
                "o_proj.weight": "attn_output.weight",
                "gate_proj.weight": "attn_gate.weight",
                "q_a_layernorm.weight": "attn_q_a_norm.weight",
                "q_a_layernorm.gate_up_projection.weight": "attn_q_a_norm_gate_up.weight",
                "q_a_layernorm.gate_down_projection.weight": "attn_q_a_norm_gate_down.weight",
                "kv_a_layernorm.weight": "attn_kv_a_norm.weight",
                "kv_a_layernorm.gate_up_projection.weight": "attn_kv_a_norm_gate_up.weight",
                "kv_a_layernorm.gate_down_projection.weight": "attn_kv_a_norm_gate_down.weight",
                "indexer.wk.weight": "indexer.attn_k.weight",
                "indexer.wq_b.weight": "indexer.attn_q_b.weight",
                "indexer.weights_proj.weight": "indexer.proj.weight",
                "indexer.k_norm.weight": "indexer.k_norm.weight",
            }
            if attention in attention_names:
                return mx_tensor(prefix + attention_names[attention])
            raise KeyError(expected)

        nextn_names = {
            "embed_tokens.weight": "nextn.embed_tokens.weight",
            "enorm.weight": "nextn.enorm.weight",
            "enorm.gate_up_projection.weight": "nextn.enorm_gate_up.weight",
            "enorm.gate_down_projection.weight": "nextn.enorm_gate_down.weight",
            "hnorm.weight": "nextn.hnorm.weight",
            "hnorm.gate_up_projection.weight": "nextn.hnorm_gate_up.weight",
            "hnorm.gate_down_projection.weight": "nextn.hnorm_gate_down.weight",
            "eh_proj.weight": "nextn.eh_proj.weight",
            "shared_head.norm.weight": "nextn.shared_head_norm.weight",
            "shared_head.norm.gate_up_projection.weight": "nextn.shared_head_norm_gate_up.weight",
            "shared_head.norm.gate_down_projection.weight": "nextn.shared_head_norm_gate_down.weight",
            "shared_head.head.weight": "nextn.shared_head_head.weight",
        }
        if name in nextn_names:
            return mx_tensor(prefix + nextn_names[name])
        raise KeyError(expected)

    weight_map = {}
    total_size = 0
    for shard_index in range(SHARD_COUNT):
        if shard_index == 0:
            expected = {
                name for name in reference_names
                if not name.startswith("model.layers.")
            }
        else:
            prefix = f"model.layers.{shard_index - 1}."
            expected = {name for name in reference_names if name.startswith(prefix)}
        base_names = sorted(name for name in expected if not name.endswith((".scales", ".biases")))
        arrays = {}
        for name in base_names:
            source = source_array(name)
            companion = name.removesuffix(".weight") + ".scales"
            if companion in expected:
                packed, scales, biases = mx.quantize(source, group_size=64, bits=6)
                arrays[name] = packed
                arrays[companion] = scales
                arrays[name.removesuffix(".weight") + ".biases"] = biases
                mx.eval(packed, scales, biases)
            else:
                arrays[name] = source
                mx.eval(source)
        if set(arrays) != expected:
            missing = sorted(expected - set(arrays))
            unexpected = sorted(set(arrays) - expected)
            raise ValueError(f"shard {shard_index}: missing={missing[:4]} unexpected={unexpected[:4]}")
        shard_name = f"model-{shard_index + 1:05d}-of-{SHARD_COUNT:05d}.safetensors"
        mx.save_safetensors(str(args.target / shard_name), arrays)
        for name, array in arrays.items():
            weight_map[name] = shard_name
            total_size += array.nbytes
        print(f"saved {shard_name}: {len(arrays)} tensors", flush=True)
        del arrays

    if set(weight_map) != reference_names:
        raise ValueError("converted tensor set does not match reference")
    unused = sorted(set(tensors) - used_sources)
    if unused:
        raise ValueError(f"unmapped GGUF tensors: {unused[:10]}")

    (args.target / "model.safetensors.index.json").write_text(json.dumps({
        "metadata": {"total_size": total_size},
        "weight_map": weight_map,
    }, indent=2))
    config = json.loads((args.reference / "config.json").read_text())
    config["quantization"] = {"group_size": 64, "bits": 6, "mode": "affine"}
    (args.target / "config.json").write_text(json.dumps(config, indent=2))
    for name in ("LICENSE.txt", "tokenizer.json", "tokenizer_config.json", "chat_template.jinja", "generation_config.json"):
        shutil.copy2(args.reference / name, args.target / name)
    shutil.copytree(args.reference / "dflash_draft", args.target / "dflash_draft", dirs_exist_ok=True)
    hashes = {}
    for path in sorted(args.target.rglob("*.safetensors")):
        with path.open("rb") as stream:
            hashes[str(path.relative_to(args.target))] = hashlib.file_digest(stream, "sha256").hexdigest()
    (args.target / "sha256.json").write_text(json.dumps(hashes, indent=2))
    (args.target / "CONVERSION.json").write_text(json.dumps({
        "source_repo": SOURCE_REPO,
        "source_revision": SOURCE_REVISION,
        "source_file": args.source.name,
        "source_format": "Q6_K GGUF",
        "target_format": "MLX affine 6-bit, group_size=64",
        "conversion": "dequantize GGUF tensors and requantize to MLX; BF16 embeddings, routers, norms, and small projections",
        "reference_schema": "lesa80/GigaChat4-37B-A4B-MLX-Q8",
    }, indent=2))
    print(f"converted {len(weight_map)} tensors, {total_size} bytes", flush=True)


if __name__ == "__main__":
    main()
