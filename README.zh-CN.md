# 在单张 AMD Instinct MI50 上运行 Qwen4-35B-A3B

[English](README.md)

**技术报告 · 2026 年 12 月 7 日。** 一张 32 GiB MI50 在一次请求中处理了 327,680 个输入 token，并生成了 1,024 个输出 token。预填充（prefill）达到 **2,134.90 token/s**，解码（decode）达到 **126.36 token/s**。两阶段分别达到各自参考上限的 **37.12%** 和 **30.16%**，均低于 80% 的验收门槛。

## 测试方法和结果

测试使用单卡，每次处理一个请求，采用贪心解码。每条请求开始时，已缓存的输入 token 数为零。引擎在模型载入后计时。Prefill 吞吐量等于未缓存的输入 token 数除以 prefill 实耗时间。Decode 吞吐量等于首个输出之后的 token 数除以 decode 实耗时间。首个输出使用 prefill 产生的词表分数。只有成为正式输出的草稿 token 才计入吞吐量。[基准程序](cmd/qwen4-mi50/main.go)

| 请求 | 输入 token | 输出 token | Prefill（token/s） | Decode（token/s） | 草稿接受数 / 验证数 |
| --- | ---: | ---: | ---: | ---: | ---: |
| MATH-500 | 76 | 104 | 638.78 | 179.91 | 77 / 133 |
| GPQA-Diamond | 303 | 256 | 1,288.95 | 182.52 | 175 / 264 |
| 320K 检索 | 327,680 | 1,024 | 2,134.90 | 126.36 | 580 / 997 |

MATH 答案为 `(3, π/2)`，与参考答案一致。GPQA 回答 `C`，参考答案为 `D`。长请求依次取回开头、中间和末尾的标记 `amber`、`cobalt`、`orchid`。GPQA 和长请求均达到各自的输出长度限制。两条短请求的 360 个输出 token ID 均与目标模型逐 token 解码的结果一致。三条请求的 1,384 个输出 token ID 均与上一版一致。每行对应一次请求。MATH 和 GPQA 的答案核对各覆盖一道题。[测试输入生成器](tools/qwen4/bench_inputs.py)

## 量化和内存

目标模型有 30 层 Gated DeltaNet（GDN）和 10 层 Qwen Sparse Attention（QSA）。每层从 256 个路由专家中选 8 个，另有 1 个共享专家。层号从零开始。

| 组件 | 格式和位置 |
| --- | --- |
| 目标模型第 0、6、7、22 层 | 各层的全部投影权重和专家权重在显存中使用 FP16。 |
| 其余 36 层 | 稠密投影、路由器、共享专家和路由专家使用 W4A8。每 32 个权重共用一个 FP16 尺度。引擎在推理时将激活量化为 INT8。 |
| 最终残差混合投影和目标输出头 | 在显存中使用 W4A8 G32。DFlash2 共用目标输出头。 |
| DFlash2 草稿网络 | 五层网络和候选选择器均使用 FP16。 |
| 运行状态 | GDN 用 FP16 存储递推状态，用 FP32 累加更新。目标模型和草稿模型均用 INT8 存储键和值。 |
| Engram 和输入嵌入 | 38.148 GiB 的 Engram 表存放在 NVMe 上。主机内存中的行缓存上限为 256 MiB。引擎将所需行的数据送入显存。输入嵌入也按行读取。 |

在 328,704 个总位置的配置下，按权重包统计，常驻显存的权重约占 23.38 GiB。目标模型的键、值、尺度及压缩索引另占 3.429 GiB。运行时还需要递推状态、工作区和队列。实测显存采样峰值为 **28.93 GiB**，主机可用内存最低为 **7.92 GiB**。[权重导出器](tools/qwen4/export.py) · [Engram 读取实现](internal/qwen4/engram.go)

## GPU 执行方式和瓶颈

Go 运行时通过 Linux KFD 提交预编译的 gfx906 HIP 内核。Prefill 每块最多处理 7,168 个输入位置。处理长块时，GDN 稠密投影和稀疏注意力各自使用独立网格。前缀达到 32K 后，QSA 长块将查询和压缩键打包到已有工作区。在 96K 前缀上，打分与选块从 21.09–21.24 ms 降至 17.94–18.11 ms。两种实现选出的 3,670,016 个块 ID 全部一致。[目标模型调度](internal/qwen4/device.go) · [GPU 内核](kernels/qwen4)

DFlash2 提出候选 token。每轮由一个目标 megakernel 验证最多八个位置，其中包括锚点。引擎提交与目标匹配的前缀。若候选不匹配，引擎将目标状态恢复到已接受前缀的末端。长请求共执行 443 轮验证，997 个候选中有 580 个被接受，接受率为 58.2%。[生成和状态管理](internal/qwen4/generate.go) · [验证宽度选择](internal/qwen4/policy.go)

| 320K 阶段 | 实耗时间 | 用时最多的目标模型组件 | 固定参考上限（token/s） | 80% 门槛（token/s） |
| --- | ---: | --- | ---: | ---: |
| Prefill | 153.49 s | GDN 43.83 s（28.6%），QSA 39.20 s（25.5%），W4 专家 37.88 s（24.7%） | 5,750.77 | 4,600.62 |
| Decode | 8.10 s | W4 专家 1.47 s（18.1%），残差混合 1.32 s（16.3%），GDN 1.24 s（15.3%），QSA 1.23 s（15.2%） | 418.91 | 335.13 |

表中的占比以本阶段的实耗时间为分母。Roofline 参考上限来自独立采集并固定的路由、草稿接受轨迹和设备标定。Prefill 应优先优化 GDN 输入投影。它在 GDN 内用时 21.92 s，状态更新用时 13.74 s。Decode 应优先优化 W4 专家验证。比较内核改动时，固定输入和验证宽度。随后启用自适应宽度，复测整条请求。[阶段计数器](tools/qwen4/phase_profile.py) · [Roofline 计算](tools/qwen4/roofline.py)

## 复现测量

实测引擎提交为 `2649256`。提交 `9512a5d` 设置了 HTTP 监听地址。输入和输出共用 328,704 个位置。服务支持流式对话和工具调用。Compose 默认绑定到 `0.0.0.0:16002`。[服务配置](compose.qwen4.yaml)

1. 使用 Linux/amd64、Go 1.27 和一张 32 GiB MI50。给进程授予 KFD 和 GPU render 设备的访问权限。仓库包含已编译的 gfx906 代码对象。
2. 将导出的权重包放在 `models/qwen4-dense-g32`。若需制作权重包，安装 NumPy，执行 `python3 tools/qwen4/export.py TARGET DRAFT models/qwen4-dense-g32`。传入两个模型快照的目录，并指定一个尚未创建的输出目录。导出的三个二进制文件共占约 63.42 GiB 磁盘空间。[目标模型版本](https://huggingface.co/Qwen/Qwen4-35B-A3B/tree/849378c8db0d4537b7c6731738147378729d8920) · [草稿模型版本](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2/tree/cb9d9b21871526620506c9a6fb4d3f5ffff1bdc7)
3. 将 `gpqa_diamond.parquet` 和 `math500_test.jsonl` 放在 `data/`。安装 PyArrow 和 tiktoken，用于准备输入。在仓库根目录执行以下命令。将 `gpu_device` 设为测试机上 MI50 的 sysfs 路径。每次测试使用新的结果目录。

```bash
./build.sh qwen4-mi50
python3 tools/qwen4/bench_inputs.py models/qwen4-dense-g32 data models/qwen4-bench
gpu_device=/sys/class/drm/card1/device
run_dir=models/qwen4-bench/report-run
QWEN4_PROFILE=all python3 tools/qwen4/measure.py --output "$run_dir" --device "$gpu_device" -- \
  ./dist/qwen4-mi50 -model models/qwen4-dense-g32 -context 328704 -bench models/qwen4-bench -compare-prefix 256
python3 tools/qwen4/phase_profile.py "$run_dir" --case long
```

原始记录在测试机的 `models/qwen4-bench/dense-g32-early-index-panels/`，包含 token ID、引擎计时和资源采样。工程记录保存了历次测量和对照实验。[工程记录](docs/QWEN4-35B-A3B-PLAN.zh-CN.md) · [原 Inkling 引擎文档](README.inkling.zh-CN.md)
