"""Sum the device counters from QWEN4_PROFILE=all for one benchmark request."""

import argparse
from collections import Counter
import json
from pathlib import Path
import re


MIXERS = {
    "gdn_stages": ("input", "prepare", "state", "gate", "output"),
    "qsa_stages": ("input", "prepare", "index", "attention", "output"),
    "w4_stages": ("shared_and_route", "gate_up", "activate_and_quantize", "down_and_reduce"),
    "fp16_stages": ("shared_and_route", "gate_up", "activate", "down_and_reduce"),
}
LAYERS = ("hc", "gdn", "qsa", "fp16_moe", "w4_moe")
TARGET = re.compile(r"^target start=(\d+) rows=(\d+) wall=\S+ ticks (.+)$")
FIELD = re.compile(r"(\w+)=(\[[\d ]+\]|\d+)")


def profile(directory, case, clock_hz):
    with (directory / "output.jsonl").open() as output:
        results = [v for line in output if (v := json.loads(line)).get("Case") == case]
    if len(results) != 1:
        raise ValueError(f"expected a completed {case} request")
    result = results[0]
    prompt = result["PromptTokens"]
    rows = Counter()
    durations = {"prefill": result["PrefillTime"] * 1e-9, "decode": result["DecodeTime"] * 1e-9}
    ticks = {p: Counter() for p in durations}
    active = case == ""
    with (directory / "engine.log").open() as log:
        for line in log:
            if line.startswith("request "):
                active = line.strip() == f"request {case}"
            match = TARGET.match(line)
            if not active or not match:
                continue
            start, count = map(int, match.group(1, 2))
            if start == 0:
                # The two short cases run a serial comparison before the measured request.
                rows.clear()
                for counter in ticks.values():
                    counter.clear()
            phase = "prefill" if start < prompt else "decode"
            rows[phase] += count
            rows[phase + "_calls"] += 1
            for key, value in FIELD.findall(match[3]):
                if key in LAYERS:
                    ticks[phase][key] += int(value)
                elif key in MIXERS:
                    values = map(int, value[1:-1].split())
                    for name, amount in zip(MIXERS[key], values, strict=True):
                        ticks[phase][key.split("_")[0] + "." + name] += amount
    if rows["prefill"] != prompt - result["CachedTokens"]:
        raise ValueError("input trace is incomplete. Capture every tile with QWEN4_PROFILE=all")
    if result["Rounds"] and rows["decode_calls"] < result["Rounds"]:
        raise ValueError("decode trace is incomplete")
    report = {}
    for phase, counter in ticks.items():
        elapsed = durations[phase]
        report[phase] = {
            "wall_seconds": elapsed,
            "target_calls": rows[phase + "_calls"],
            "target_layer_seconds": sum(counter[k] for k in LAYERS) / clock_hz,
            "stages": {
                key: {"seconds": value / clock_hz, "percent_of_phase": 100 * value / clock_hz / elapsed}
                for key, value in counter.most_common()
            },
        }
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--case", choices=("long", "gpqa", "math", "single"), default="long",
                        help="select single for runs made with -ids or -prompt")
    parser.add_argument("--clock-hz", type=float, default=25e6, help="GPU real-time counter frequency")
    args = parser.parse_args()
    if args.clock_hz <= 0:
        parser.error("clock frequency must be positive")
    print(json.dumps(profile(args.directory, "" if args.case == "single" else args.case, args.clock_hz), indent=2))
