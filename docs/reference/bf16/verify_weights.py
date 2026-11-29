"""Audit the target and draft safetensors without allocating model memory."""
import hashlib
import json
import math
import re
import struct
import sys
from collections import defaultdict
from pathlib import Path


def header(path):
    with path.open("rb") as stream:
        size, = struct.unpack("<Q", stream.read(8))
        tensors = json.loads(stream.read(size))
    tensors.pop("__metadata__", None)
    offset = 0
    for name, tensor in sorted(tensors.items(), key=lambda item: item[1]["data_offsets"][0]):
        start, end = tensor["data_offsets"]
        if tensor["dtype"] != "BF16" or start != offset or end - start != 2 * math.prod(tensor["shape"]):
            raise ValueError(f"Invalid BF16 tensor {path.name}/{name}")
        offset = end
    if path.stat().st_size != 8 + size + offset:
        raise ValueError(f"Incomplete file {path}")
    return tensors


def audit(root):
    index = json.loads((root / "model.safetensors.index.json").read_text())["weight_map"]
    files = defaultdict(set)
    for name, shard in index.items():
        files[shard].add(name)
    for shard, expected in files.items():
        if set(header(root / shard)) != expected:
            raise ValueError(f"Index mismatch in {shard}")
    config = json.loads((root / "config.json").read_text())
    for layer in range(config["first_k_dense_replace"], config["num_hidden_layers"]):
        prefix = f"model.layers.{layer}.mlp."
        expected = {f"{prefix}experts.{e}.{p}_proj.weight" for e in range(config["n_routed_experts"])
                    for p in ("up", "down", "gate")}
        expected.update(prefix + "shared_experts." + p + "_proj.weight" for p in ("up", "down", "gate"))
        if missing := expected.difference(index):
            raise ValueError(f"Missing expert tensor: {min(missing)}")
    if "model.layers.32.eh_proj.weight" not in index or "model.layers.32.shared_head.head.weight" not in index:
        raise ValueError("Missing NextN projection or output head")
    draft = header(root / "dflash_draft/model.safetensors")
    draft_layers = {int(m[1]) for k in draft if (m := re.search(r"(?:^|\.)layers\.(\d+)\.", k))}
    if draft_layers != set(range(5)):
        raise ValueError(f"Unexpected DFlash layers {draft_layers}")
    checksums = json.loads(Path(__file__).with_name("bf16-sha256.json").read_text())
    if set(checksums) != set(files) | {"dflash_draft/model.safetensors"}:
        raise ValueError("Unexpected set of shards")
    for name, expected_hash in checksums.items():
        with (root / name).open("rb") as stream:
            actual_hash = hashlib.file_digest(stream, "sha256").hexdigest()
        if actual_hash != expected_hash:
            raise ValueError(f"Checksum mismatch: {name}")
    print(f"{len(index)} target tensors, 31 × 192 routed experts, NextN, {len(draft)} DFlash tensors")


if __name__ == "__main__":
    audit(Path(sys.argv[1] if len(sys.argv) > 1 else "GigaChat4-BF16"))
