# Qwen4-35B-A3B on one AMD Instinct MI50

[简体中文](README.zh-CN.md)

**Technical report · 7 December 2026.** One 32 GiB MI50 processed 327,680 input tokens and generated 1,024 output tokens in one request. Prefill reached **2,134.90 tokens/s**. Decode reached **126.36 tokens/s**. The two rates reached **37.12%** and **30.16%** of their reference ceilings. Both phases remain below the 80% acceptance threshold.

## Test method and results

The test used one GPU, one request at a time, and greedy decoding. Each request started with zero cached prompt tokens. The benchmark timed the engine after model loading. Prefill throughput equals uncached input tokens divided by prefill time. Decode throughput equals output tokens after the first token divided by decode time. The first token uses the logits from prefill. Draft proposals count toward throughput only when they become output tokens. [Benchmark code](cmd/qwen4-mi50/main.go)

| Request | Input tokens | Output tokens | Prefill (tokens/s) | Decode (tokens/s) | Draft tokens accepted / verified |
| --- | ---: | ---: | ---: | ---: | ---: |
| MATH-500 | 76 | 104 | 638.78 | 179.91 | 77 / 133 |
| GPQA-Diamond | 303 | 256 | 1,288.95 | 182.52 | 175 / 264 |
| 320K retrieval | 327,680 | 1,024 | 2,134.90 | 126.36 | 580 / 997 |

The MATH answer `(3, π/2)` matched the reference. The GPQA answer was `C`. The reference answer was `D`. The long request returned the first, middle, and last markers in order. The values were `amber`, `cobalt`, and `orchid`. Both GPQA and the long request reached their output limits. All 360 output token IDs from the two short requests matched the serial target. All 1,384 output token IDs matched the previous build. Each row represents one request. The MATH and GPQA answer checks cover one item from each dataset. [Test inputs](tools/qwen4/bench_inputs.py)

## Quantization and memory

The target has 30 Gated DeltaNet (GDN) layers and 10 Qwen Sparse Attention (QSA) layers. Each layer selects eight of 256 routed experts and also uses a shared expert. Layer numbers start at zero.

| Component | Format and placement |
| --- | --- |
| Target layers 0, 6, 7, and 22 | All projection and expert weights use FP16 on the GPU. |
| Other 36 target layers | Dense projections, routers, shared experts, and routed experts use W4A8. Each group of 32 weights has one FP16 scale. The engine quantizes activations to INT8 during inference. |
| Final residual mixer and target output head | W4A8 G32 on the GPU. DFlash2 shares the target output head. |
| DFlash2 draft network | Five FP16 layers and an FP16 candidate selector. |
| Runtime state | GDN stores its recurrent state in FP16 and accumulates updates in FP32. The target and the draft store keys and values in INT8. |
| Engram and input embeddings | The 38.148 GiB Engram table stays on NVMe. Host RAM holds a row cache with a 256 MiB limit. The engine sends the requested row data to the GPU. It also reads input embeddings by row. |

At 328,704 total positions, the pack accounts for about 23.38 GiB of resident GPU weights. Target keys, values, scales, and compressed indices require another 3.429 GiB. The measured run also used memory for recurrent state, work buffers, and queues. The highest sampled GPU memory use was **28.93 GiB**. Available host RAM fell to **7.92 GiB**. [Weight exporter](tools/qwen4/export.py) · [Engram reader](internal/qwen4/engram.go)

## GPU execution and bottlenecks

The Go runtime submits precompiled gfx906 HIP kernels through Linux KFD. Prefill processes up to 7,168 input positions per tile. Large tiles use separate grids for dense GDN projections and sparse attention. Starting at a 32K prefix, long QSA tiles pack queries and compressed keys into an existing work buffer. At a 96K prefix, scoring and selection fell from 21.09–21.24 ms to 17.94–18.11 ms. All 3,670,016 selected block IDs matched in this comparison. [Target dispatch](internal/qwen4/device.go) · [GPU kernels](kernels/qwen4)

DFlash2 proposes continuations. One target megakernel verifies up to eight positions in a round, including the anchor. The engine commits the matching prefix. If a candidate differs, it restores the target state at the accepted boundary. On the long request it ran 443 verification rounds and accepted 580 of 997 candidate tokens (58.2%). [Generation and state handling](internal/qwen4/generate.go) · [Verification width policy](internal/qwen4/policy.go)

| 320K phase | Wall time | Largest measured target stages | Fixed reference (tokens/s) | 80% threshold (tokens/s) |
| --- | ---: | --- | ---: | ---: |
| Prefill | 153.49 s | GDN 43.83 s (28.6%), QSA 39.20 s (25.5%), W4 experts 37.88 s (24.7%) | 5,750.77 | 4,600.62 |
| Decode | 8.10 s | W4 experts 1.47 s (18.1%), residual mixing 1.32 s (16.3%), GDN 1.24 s (15.3%), QSA 1.23 s (15.2%) | 418.91 | 335.13 |

The shares use the wall time of each phase. The roofline uses a separate, fixed routing and acceptance trace and device calibration. For prefill, optimize the GDN input projections first. They took 21.92 s within GDN. State updates took 13.74 s. For decode, optimize W4 expert verification first. Use the same prompt and verification widths to compare kernel changes. Then measure the full request with adaptive widths. [Phase counters](tools/qwen4/phase_profile.py) · [Roofline calculation](tools/qwen4/roofline.py)

## Reproduce the measurement

The benchmark used engine commit `2649256`. Commit `9512a5d` set the HTTP bind address. The combined capacity is 328,704 tokens. The service supports streaming chat and tool calls. Compose binds to `0.0.0.0:16002` by default. [Service configuration](compose.qwen4.yaml)

1. Use Linux/amd64, Go 1.27, and one 32 GiB MI50. Give the process access to KFD and the GPU render device. The repository includes the gfx906 code objects.
2. Put the exported model pack in `models/qwen4-dense-g32`. To make a pack, install NumPy and run `python3 tools/qwen4/export.py TARGET DRAFT models/qwen4-dense-g32`. Use the two snapshot directories as inputs and a new destination directory. The three output binary files occupy about 63.42 GiB on disk. [Target revision](https://huggingface.co/Qwen/Qwen4-35B-A3B/tree/849378c8db0d4537b7c6731738147378729d8920) · [Draft revision](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2/tree/cb9d9b21871526620506c9a6fb4d3f5ffff1bdc7)
3. Put `gpqa_diamond.parquet` and `math500_test.jsonl` in `data/`. Install PyArrow and tiktoken for input preparation. Run the commands below from the repository root. Set `gpu_device` to the MI50 sysfs path on the test host. Use a new output directory for each run.

```bash
./build.sh qwen4-mi50
python3 tools/qwen4/bench_inputs.py models/qwen4-dense-g32 data models/qwen4-bench
gpu_device=/sys/class/drm/card1/device
run_dir=models/qwen4-bench/report-run
QWEN4_PROFILE=all python3 tools/qwen4/measure.py --output "$run_dir" --device "$gpu_device" -- \
  ./dist/qwen4-mi50 -model models/qwen4-dense-g32 -context 328704 -bench models/qwen4-bench -compare-prefix 256
python3 tools/qwen4/phase_profile.py "$run_dir" --case long
```

The original local run directory is `models/qwen4-bench/dense-g32-early-index-panels/`. It contains token IDs, engine timings, and resource samples. The engineering record contains earlier measurements and controlled comparisons. [Engineering record in Chinese](docs/QWEN4-35B-A3B-PLAN.zh-CN.md) · [Original Inkling engine documentation](README.inkling.md)
