"""Prepare the three fixed MI50 requests from local GPQA-Diamond and MATH-500 data."""
import argparse
import base64
import hashlib
import json
from pathlib import Path
import random
import struct

import pyarrow.parquet as pq
import tiktoken


def encoding(model):
    ranks = {base64.b64decode(k): int(v) for k, v in
             (line.split() for line in (model / "tiktoken.model").read_bytes().splitlines())}
    config = json.loads((model / "tokenizer_config.json").read_text())["added_tokens_decoder"]
    specials = {config.get(str(i), {}).get("content", f"<|reserved_token_{i}|>"): i
                for i in range(248044, 248320)}
    pattern = (r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}"
               r"| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+")
    return tiktoken.Encoding(name="qwen4", pat_str=pattern, mergeable_ranks=ranks, special_tokens=specials)


def make_inputs(model, data, output):
    tokenizer = encoding(model)
    def control(s):
        return tokenizer.encode(s, allowed_special="all")
    ordinary = tokenizer.encode_ordinary
    before = (control("<|im_start|>system\n") + ordinary("Reasoning effort is set to off.")
              + control("<|im_end|>\n") + control("<|im_start|>user\n"))
    after = control("<|im_end|>\n") + control("<|im_start|>assistant\n") + control("<think>") + control("</think>")
    gpqa = pq.read_table(data / "gpqa_diamond.parquet", columns=["question"]).column(0)[150].as_py()
    with (data / "math500_test.jsonl").open() as f:
        math = json.loads(f.readline())["problem"]
    cases = {
        "math": before + ordinary(math + "\nGive a short explanation.") + after,
        "gpqa": before + ordinary(gpqa + "\nGive the letter and a short explanation.") + after,
    }
    rng = random.Random(41068)
    records = ordinary("".join(f"Record {i} contains batch {rng.randrange(10000000):07d} and quantity "
                               f"{rng.randrange(10000)}.\n" for i in range(26000)))
    first = before + ordinary("Inspect this register. Three signed records contain the requested codes.\n"
                              "First signed record: amber.\n")
    middle = ordinary("\nMiddle signed record: cobalt.\n")
    last = ordinary("\nLast signed record: orchid.\nReport the first, middle, and last signed codes in order. "
                    "Then write a detailed 1,200-word audit procedure for checking this register. "
                    "Use numbered steps, and distinguish quantities from batch identifiers.") + after
    length = 327680 - len(first) - len(middle) - len(last)
    cases["long"] = first + records[:length//2] + middle + records[length//2:length] + last
    output.mkdir(exist_ok=True, parents=True)
    for name, ids in cases.items():
        (output / (name + ".json")).write_text(json.dumps(ids, separators=(",", ":")))
        digest = hashlib.sha256(b"".join(struct.pack("<I", token) for token in ids)).hexdigest()
        print(name, len(ids), digest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("model", "data", "output"):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    make_inputs(args.model, args.data, args.output)
