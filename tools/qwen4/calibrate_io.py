"""Measure random 4 KiB Engram reads from the NVMe file on Linux."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import mmap
import os
from pathlib import Path
import random
from statistics import median
import time


def measure(table, samples=4096):
    page = 4096
    fd = os.open(table, os.O_RDONLY | os.O_DIRECT)
    try:
        pages = os.fstat(fd).st_size // page
        if pages == 0:
            raise ValueError("the Engram file is empty")
        rates = {}
        for depth in (1, 16):
            def worker(offsets):
                with mmap.mmap(-1, page) as buf:
                    for offset in offsets:
                        if os.preadv(fd, [buf], offset) != page:
                            raise OSError("short direct read")

            with ThreadPoolExecutor(max_workers=depth) as pool:
                trials = []
                for trial in range(4):
                    rng = random.Random(2509 + trial)
                    offsets = [page * rng.randrange(pages) for _ in range(samples)]
                    start = time.monotonic()
                    list(pool.map(worker, [offsets[i::depth] for i in range(depth)]))
                    trials.append(samples / (time.monotonic() - start))
                rates[f"NVMe_4KiB_QD{depth}_IOPS"] = median(trials[1:])
        return rates
    finally:
        os.close(fd)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("table", type=Path)
    print(json.dumps(measure(parser.parse_args().table)))
