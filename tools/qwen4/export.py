#!/usr/bin/env python3
"""Export the pinned Qwen4 text target and DFlash2 into a single-stream MI50 pack."""
import argparse
import contextlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import struct
import tempfile

import numpy as np

PROTECTED = (0, 6, 7, 22)
EXPERT = re.compile(r"layers\.(\d+)\.mlp\.experts\.(down_proj|gate_up_proj)$")
NGRAM = re.compile(r"layers\.1\.ple\.ple_embedding\.ngram_embedding\.shard_(\d+)\.weight$")
CHUNK = 4 * 1024 * 1024


def tensors(path):
    with path.open("rb") as source:
        header_length, = struct.unpack("<Q", source.read(8))
        if header_length > 64 << 20:
            raise ValueError(f"invalid safetensors header in {path}")
        header = json.loads(source.read(header_length))
        header.pop("__metadata__", None)
        base = 8 + header_length
        end = os.fstat(source.fileno()).st_size
        for name, item in header.items():
            start, stop = item["data_offsets"]
            if not 0 <= start <= stop <= end - base:
                raise ValueError(f"invalid extent for {name}")
            yield name, (path, base + start, stop - start, item["dtype"], item["shape"])


def quantize_g32(values):
    groups = values.reshape(-1, 32)
    scales = (np.max(np.abs(groups), axis=1) / 7).astype("<f2")
    # Quantize with the same rounded scale that the GPU will read.
    divisor = np.where(scales == 0, np.float32(1), scales.astype(np.float32))
    codes = np.clip(np.rint(groups / divisor[:, None]), -7, 7).astype(np.int8).view(np.uint8)
    blocks = np.empty((len(scales), 18), dtype=np.uint8)
    blocks[:, :2] = scales.view(np.uint8).reshape(-1, 2)
    blocks[:, 2:] = (codes[:, ::2] & 15) | ((codes[:, 1::2] & 15) << 4)
    return blocks


def target_format(name, shape, dtype):
    if dtype == "I64":
        return "i64"
    if name.startswith("layers."):
        layer = int(name.split(".", 2)[1])
        if layer not in PROTECTED and (EXPERT.fullmatch(name) or len(shape) == 2):
            return "w4g32"
    if name == "lm_head.weight" or (name.startswith("hyper_connection_mixer.") and len(shape) == 2):
        return "w4g32"
    return "fp16"


def export_tensor(stream, record, fmt):
    path, offset, size, dtype, shape = record
    if dtype not in ("BF16", "I64") or size != math.prod(shape) * (8 if dtype == "I64" else 2):
        raise ValueError(f"unexpected source tensor in {path}")
    if fmt == "w4g32" and shape[-1] % 32:
        raise ValueError(f"unaligned W4 row of {shape[-1]} elements")
    start = stream.tell()
    with path.open("rb") as source:
        source.seek(offset)
        left = size
        while left:
            chunk = source.read(min(left, CHUNK))
            if len(chunk) != min(left, CHUNK):
                raise EOFError(path)
            left -= len(chunk)
            if fmt in ("bf16", "i64"):
                stream.write(chunk)
                continue
            bits = np.frombuffer(chunk, dtype="<u2").astype("<u4") << 16
            values = bits.view("<f4")
            if not np.isfinite(values).all():
                raise ValueError(f"nonfinite weights in {path}")
            data = quantize_g32(values) if fmt == "w4g32" else values.astype("<f2")
            if fmt == "fp16" and not np.isfinite(data).all():
                raise ValueError(f"FP16 overflow in {path}")
            stream.write(data)
    return [start, stream.tell() - start]


def export(target, draft, dest):
    config = json.loads((target / "config.json").read_text())["text_config"]
    dc = json.loads((draft / "config.json").read_text())
    if (config["hidden_size"], config["num_hidden_layers"], config["num_experts"],
        dc["dflash_config"]["target_layer_ids"], dc["block_size"]) != (2048, 40, 256, [19, 23, 27, 31, 35], 8):
        raise ValueError("incompatible target or draft")
    index = json.loads((target / "model.safetensors.index.json").read_text())["weight_map"]
    weights = {}
    ngrams = {}
    for shard in sorted(set(index.values())):
        for key, record in tensors(target / shard):
            if index.get(key) != shard:
                raise ValueError(f"index mismatch for {key}")
            if key == "lm_head.weight":
                name = key
            elif key.startswith("model.language_model."):
                name = key.removeprefix("model.language_model.")
            else:
                continue
            match = NGRAM.fullmatch(name)
            if match:
                ngrams[int(match[1])] = record
            else:
                weights[name] = record
    weights["draft.lm_head.weight"] = weights["lm_head.weight"]
    for key, record in tensors(draft / "model.safetensors"):
        weights["draft." + key] = record
    if sorted(ngrams) != list(range(128)) or sum(src[2] for src in ngrams.values()) != 40960917504:
        raise ValueError("incomplete Engram table")
    expected = {f"layers.{i}.mlp.experts.{p}" for i in range(40) for p in ("down_proj","gate_up_proj")}
    if not expected <= weights.keys() or "draft.fc.weight" not in weights:
        raise ValueError("missing expert or draft weights")
    if dest.exists():
        raise FileExistsError(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as staging:
        pack = Path(staging) / "pack"
        pack.mkdir()
        info = {}
        with contextlib.ExitStack() as stack:
            streams = {name: stack.enter_context((pack / name).open("xb")) for name in ("tensors.bin","embedding.bin","engram.bin")}
            for name, record in sorted(weights.items()):
                fmt = target_format(name, record[4], record[3])
                file = "embedding.bin" if name == "embed_tokens.weight" else "tensors.bin"
                stream = streams[file]
                stream.write(bytes(-stream.tell() % 64))
                extent = export_tensor(stream, record, fmt)
                info[name] = dict(file=file, format=fmt, shape=record[4], offset=extent[0], size=extent[1])
            for i in range(128):
                export_tensor(streams["engram.bin"], ngrams[i], "bf16")
        for filename in ("config.json","tiktoken.model","tokenizer_config.json","generation_config.json"):
            shutil.copyfile(target / filename, pack / filename)
        shutil.copyfile(draft / "config.json",pack / "draft.json")
        (pack / "plan.json").write_text(json.dumps(dict(version=2,protected_layers=PROTECTED,
            context=328704,engram_rows=160003584,tensors=info),indent=2) + "\n")
        os.rename(pack,dest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("target", "draft", "dest"):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    export(args.target, args.draft, args.dest)
