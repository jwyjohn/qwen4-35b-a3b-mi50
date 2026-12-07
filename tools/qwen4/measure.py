"""Run one benchmark command and record its output and sampled resources."""

import argparse
import csv
from pathlib import Path
import subprocess
import time


def memory_fields(path):
    result = {}
    for line in path.read_text().splitlines():
        if ":" in line:
            key, value = line.split(":", 1)
            result[key] = value.split()
    return result


def sensor_value(path):
    try:
        return path.read_text().strip()
    except OSError:
        return ""


def measure(directory, device, command):
    directory.mkdir(parents=True, exist_ok=True)
    monitor = next((device / "hwmon").glob("hwmon*"), None)
    channels = {}
    if monitor:
        for name, unit in (("freq", "hz"), ("temp", "millic"), ("power", "uw")):
            for label in sorted(monitor.glob(f"{name}[0-9]*_label")):
                source = label.with_name(label.name.replace("_label", "_input"))
                if source.exists():
                    channels[f"{name}_{(sensor_value(label) or label.stem).lower()}_{unit}"] = source
    with (directory / "output.jsonl").open("x") as output, (directory / "engine.log").open("x") as log, (
        directory / "resources.csv"
    ).open("x", newline="") as samples:
        writer = csv.writer(samples)
        writer.writerow(("unix_ns", "vram_bytes", "gpu_busy_pct", "engine_rss_kib",
                         "available_ram_kib", "swap_free_kib", *channels))
        with subprocess.Popen(command, stdout=output, stderr=log) as child:
            try:
                while child.poll() is None:
                    mem = memory_fields(Path("/proc/meminfo"))
                    try:
                        proc = memory_fields(Path(f"/proc/{child.pid}/status"))
                    except FileNotFoundError:
                        break
                    writer.writerow((time.time_ns(), (device / "mem_info_vram_used").read_text().strip(),
                                     (device / "gpu_busy_percent").read_text().strip(),
                                     proc.get("VmRSS", ["0"])[0], mem["MemAvailable"][0],
                                     mem["SwapFree"][0], *(sensor_value(sensor) for sensor in channels.values())))
                    samples.flush()
                    try:
                        child.wait(timeout=1)
                    except subprocess.TimeoutExpired:
                        pass
            finally:
                if child.poll() is None:
                    child.terminate()
            return child.wait()


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--device", type=Path, required=True, help="AMDGPU DRM sysfs device directory")
    cli.add_argument("command", nargs=argparse.REMAINDER)
    args = cli.parse_args()
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    if not command:
        cli.error("a benchmark command is required")
    raise SystemExit(measure(args.output, args.device, command))
