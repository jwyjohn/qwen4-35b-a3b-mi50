# Qwen4-35B-A3B 单卡适配调研与执行计划

实施版 · 2026-12-07 · AMD Instinct MI50 32 GiB · 单请求文本推理

**第 0、6、7、22 层的全部路由专家使用 FP16 权重和激活。其余 36 层的路由专家使用 W4A8 G32。** 层号从 0 开始。共享专家、路由器、GDN、QSA 投影、残差和草稿权重使用 FP16。目标和草稿的 KV 使用 INT8，每 64 个值保存一个 FP16 尺度。Engram 表保留原始 BF16 格式，在 NVMe 上占 38.148 GiB。主机行缓存默认上限为 256 MiB。

**容量。** 按两个官方快照的张量形状逐项计算。输入嵌入和输出头各占 0.947 GiB。输入嵌入按行从主机读取。输出头驻留显存，目标与草稿共用。常驻 GPU 权重共 26.239 GiB，包括四层 FP16 路由专家 6.000 GiB、其他路由专家 15.188 GiB、其他目标权重 4.315 GiB 和草稿 0.736 GiB。327,680 个输入加 1,024 个输出共 328,704 个位置。目标 KV、尺度和压缩索引共占 3.429 GiB。两项小计 29.668 GiB。工作区、分配器对齐和队列另计。物理显存为 31.984 GiB。

**本轮验收。** 使用一条 GPQA-Diamond 物理题、一条 MATH-500 数学题和一条 327,680-token 长请求。逐项报告输入长度、实际输出长度、有效 prefill 和 decode 吞吐量、接受率及显存峰值。长请求在输入首、中、尾放置已知答案。相对验收要求两个阶段各达到独立 roofline 的 80%。保留历史绝对目标 2,500 和 300 tok/s。第 3 节的混合精度表记录调研方案。第 5、6 节中的额外长度和样本属于历史建议。正式请求使用本段的三条。

构建时执行 `./build.sh qwen4-mi50`。从目标与草稿快照导出时执行 `python tools/qwen4/export.py TARGET DRAFT models/qwen4-g32`，导出环境需要 NumPy。执行 `dist/qwen4-mi50 -probe` 检查 GPU 队列。执行 `docker compose -f compose.qwen4.yaml up` 启动本机 HTTP 服务。配置的最大输入与输出总长为 328,704。

### 当前实测

原生 Go/KFD 引擎已在 MI50 上加载完整模型包。可用总显存为 32,752 MiB。硬件微基准中，256 MiB 顺序读取的中位带宽为 646 GB/s。INT8 点积、FP16 点积和 FP32 FMA 的实测速率分别为 45.17 TOP/s、24.43 TFLOP/s 和 12.11 TFLOP/s。模型吞吐另用请求墙钟计时。

| 请求 | 输入 | 已提交输出 | 有效 prefill tok/s | 有效 decode tok/s | 接受 / 候选 |
| --- | ---: | ---: | ---: | ---: | ---: |
| MATH-500，第 0 题 | 76 | 110 | 126.97 | 37.56 | 91 / 140 |
| GPQA-Diamond，第 150 题，物理 | 303 | 256 | 144.09 | 28.78 | 196 / 409 |

两条请求的前 12 个输出 token 均与同一目标模型的逐 token 贪心结果一致。数学请求给出正确极坐标 $(3,\pi/2)$。GPQA 请求在 256 个输出位置达到长度上限。两条请求各运行一次投机解码。对照运行预热了 CPU 行缓存。以上结果尚未达到绝对性能目标。

DFlash2 第四个草稿层的残差超出 FP16 范围。草稿保留 FP16 权重和 GEMM 输入。临时残差和输出卷积改用 FP32 累加。专家保护范围与 KV 格式保持本页顶部的配置。

## 1. 交付条件

| 项目 | 审阅口径 |
| --- | --- |
| 硬件与服务 | 单张 gfx906，单流，批量为 1。交付静态 Go 服务、内嵌 GPU 代码对象、只读模型包和 Docker 启动方式。 |
| 上下文 | 至少接收 **262,144 个输入 token**。另留 1,024 个输出位置，总容量至少 **263,168**。输入含模板和工具定义。用真实文本跨过 128K 和 256K 边界，验证位置、检索、生成、前缀复用及越界处理。 |
| 性能 | 保留 Inkling 阶段目标，prefill 2,500 tok/s，decode 300 tok/s。另设用户指定的相对验收路径，同一负载下有效 prefill 和有效 decode **分别达到各自 roofline 的 80%**。每个长度单列两项，256K 必测。 |
| API | 保留 completions、chat、SSE、tokenize、detokenize、logprobs、工具选择和回填、单会话前缀复用、`cache_salt` 隔离及缓存重置。使用 Qwen 的 tokenizer、推理开关和工具协议。 |
| 精度 | 按第 3 节的方案量化路由专家，采用 INT8 KV。GDN、共享专家及其他敏感模块保留 FP16。验证草稿权重从 BF16 到 FP16 的转换误差。 |

Inkling 的 8K、32K、128K 冷请求历史结果分别为 **2,242 / 125、2,017 / 110、1,452 / 72 tok/s**，每对数字依次为 prefill 和 decode。128K 请求还返回 top-3 logprobs。每行是早期构建的一次测量。Qwen 验收要重新采样。[Inkling 测量与服务合同](../README.zh-CN.md)

## 2. 模型和现有实现

| 一手资料 | 可用于本项目的结论 |
| --- | --- |
| Qwen 官方模型 | 40 层，每组 3 层 Gated DeltaNet（GDN）和 1 层 Qwen Sparse Attention（QSA），共 10 组。每层从 256 个专家选 8 个，另有 1 个共享专家。4 路门控残差也消耗带宽。官方最大位置数为 1,048,576。[模型卡](https://huggingface.co/Qwen/Qwen4-35B-A3B/tree/849378c8db0d4537b7c6731738147378729d8920) · [配置](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/849378c8db0d4537b7c6731738147378729d8920/config.json) |
| vLLM、AMD | QSA 按 4 个位置分块。索引器最多选 512 个完整块，再处理当前局部块。KV 需要覆盖可选的全部历史。GDN 保留递推状态。可复用的思路有分块 prefill、稀疏读 KV、融合门控残差和减少小内核调度。AMD 公布的实现针对 MI350 系列。gfx906 需单独实现和计时。[vLLM 架构说明](https://vllm-project.github.io/2026/12/04/qwen4-35b-a3b.html) · [AMD 实现](https://www.amd.com/en/developer/resources/technical-articles/2026/day-0-support-for-qwen-4-0-on-amd-instinct-gpus.html) |
| SGLang | 已有文件型 Engram、DFlash2 块验证和专家分页参考。其 32 GB RTX 5090 配方使用 NVFP4，并将 PLE 放入主存。实验分页配方给专家后备区 24 GiB 主存。本机总 RAM 为 15.18 GiB。可借用调度方法，容量和吞吐需重算。[Qwen4 Cookbook](https://docs.sglang.io/cookbook/autoregressive/Qwen/Qwen4-35B-A3B) |
| 已发布的整数 W8A8 | Avesed 量化 40 层路由专家，保留动态逐 token A8，适合用作专家数值对照。Beling86 保留第 0、6、7、22 层专家为 BF16，并报告两种后端分别执行 W8A8 和 W8A16。优先检查这四层的激活误差，并检查 gfx906 实际执行的指令。[Avesed 量化说明](https://huggingface.co/Avesed/Qwen4-35B-A3B-INT8-W8A8) · [Beling86 精度分配](https://huggingface.co/Beling86/Qwen4-35B-A3B-W8A8-INT8) |
| 单卡磁盘 Engram 实测 | iNordic 在 64 GB CMP 170HX 上运行混合精度目标和 DFlash2。每轮提议 3 个候选时，单流代码解码为 196.3 tok/s，复制任务为 250.4 tok/s。另一组使用 MTP-2 的 250K prefill 为 7,426 tok/s。两组条件不同。本项目应分开测代码、复制和长文回答。[作者配置和原始结果](https://github.com/inordic/cmp170hx-vllm-qwen4-35b-a3b) |
| RadixArk DFlash2 | 固定草稿版本 cb9d9b21871526620506c9a6fb4d3f5ffff1bdc7。5 层，滑窗 2,048，验证块含 1 个锚点和 7 个候选。草稿读取目标特征层 19、23、27、31、35，并共享目标词嵌入和输出头。官方在 GB300、NVFP4 目标、并发 64、40,960 上下文下，每次验证平均提交 4.664 个 token（贪心）或 4.354 个（采样）。同一贪心测试中，MT-Bench 为 3.008。混合精度、单流和 256K 需在本机复测。[草稿模型与评测条件](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2/tree/cb9d9b21871526620506c9a6fb4d3f5ffff1bdc7) |
| Inkling 本地代码 | 复用 KFD 设备、AQL 队列、gfx906 打包点积、HTTP 和采样测试。为 Qwen 单独生成张量布局和代码对象。替换分词、路由、GDN/QSA、门控残差和草稿取层。用官方分词器生成控制 token 测例。相同的模板文本可能产生不同的 token ID。[KFD](../internal/kfd) · [点积内核](../kernels/inkling/engine.hip) · [Qwen 分词器](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/849378c8db0d4537b7c6731738147378729d8920/README-tokenizer.md) |

## 3. 路由专家的混合精度与最长上下文

### 3.1 固定的精度与放置

只对路由专家的 gate、up、down 投影使用 W4A8。在标出的例外处使用 W8A8 或 FP16。W4 是有符号的对称 INT4，每字节存两个权重。G32 和 G128 分别表示每 32 或 128 个连续输入权重共享一个 FP16 尺度，零点均为零。A8 使用动态 INT8 激活。所有专家在 GPU 上保留打包权重。内核按块解包并用 INT32 累加。

路由器、共享专家、GDN、QSA 投影与索引器、门控残差、归一化、输入嵌入和输出头使用 FP16。GDN 递推状态按 FP16 保存，归约和必要的累加使用 FP32。官方配置的递推状态为 FP32，须用该配置检查长序列的误差漂移。目标 QSA 和 DFlash2 的 K、V 均使用 INT8。草稿权重为 FP16。Engram 主表以原始 BF16 存在 NVMe，占 38.15 GiB。主机热行缓存预算为 256 MiB 至 1 GiB。主表和热行缓存均占 0 字节显存。[Qwen 配置](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/849378c8db0d4537b7c6731738147378729d8920/config.json) · [DFlash2 配置](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2/blob/cb9d9b21871526620506c9a6fb4d3f5ffff1bdc7/config.json)

### 3.2 混合量化研究

| 来源与测试条件 | 对本项目的影响 |
| --- | --- |
| FlagOS 在 Apple M5 Pro 发布 Qwen4 W4A8，专家使用 G32 对称 INT4，激活动态量化到 INT8，部分注意力投影为 INT8。Avesed 在同一 Qwen4 上仅对路由专家做 G32 W4A16，其 GPQA-Diamond 配对结果为参考 86.6%、量化 86.1%，差值的 95% 置信区间为 −2.9 至 +1.9 个百分点。 | 把 G32 列为第一项质量试验。使用相同的 INT4 权重分别运行 A16 和 A8，测出激活量化的额外误差。本机需单独验证 INT8 KV。[FlagOS W4A8](https://huggingface.co/FlagRelease/Qwen4-35B-A3B-W4A8-arm-FlagOS/blob/83f53cb256e4166050561473b41e46019f378ed5/README.md) · [Avesed W4A16](https://huggingface.co/Avesed/Qwen4-35B-A3B-INT4-W4A16/blob/6f04793c74d66204a46488a1911ae6c595185705/README.md) |
| Beling86 在 Qwen4 W8A8 实验中发现 L0、L6、L7、L22 的激活异常。保护这四层路由专家后，作者报告核心测试的平均 KL 从 0.03889 降到 0.03487。L22 的 down 投影有明显异常值。 | 以这四层作为首轮消融对象。对照只保护 down、保护全部投影两个方案。用 W4A8 校准数据重新排敏感度。这组层号来自 W8A8 实验。[作者的逐层校准与消融](https://huggingface.co/Beling86/Qwen4-35B-A3B-W8A8-INT8/blob/079dd6004facc0e5fc2c2d745c924cd6b06b184d/README.md) |
| MxMoE 联合考虑线性块敏感度、专家激活频率和内核代价。MoEQuant 用均衡的校准采样和路由权重改善稀有专家的观测。 | 对每层的专家统计覆盖率。在中文、代码、数学和工具对话上分别测误差。按恢复精度后的误差下降量选专家，再用分离的验证集复核。表中的每层 16 个是本项目的空间预算。[MxMoE](https://arxiv.org/abs/2505.05799) · [MoEQuant，ICML 2025](https://proceedings.mlr.press/v267/chen25aa.html) |
| QServe 在其他 GPU 上演示了 W4 权重、A8 激活的计算路径，并测量了解包与尺度处理开销。KIVI 的 KV 研究显示 K、V 可有不同的异常值分布。 | 在 gfx906 上测完整 W4A8 内核。分别测 K、V 的饱和率和长文检索误差。下文采用自选的 INT8 KV 格式。[QServe](https://arxiv.org/abs/2405.04532) · [KIVI，ICML 2024](https://proceedings.mlr.press/v235/liu24bz.html) |

### 3.3 上下文的显存成本

本机驱动报告 31.98 GiB 显存，引擎使用 30 GiB。单卡单流，所有专家、目标 KV、草稿和 QSA 索引驻留 GPU。已核对官方 33 个分片头。路由专家共 32,212,254,720 个参数，每层权重数相同，gate、up、down 各占三分之一。目标其余常驻权重与元数据合计 5.263 GiB，FP16 草稿权重另加 0.736 GiB。各方案均已计入权重尺度。[目标分片索引](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/849378c8db0d4537b7c6731738147378729d8920/model.safetensors.index.json)

| 每增加 1 个上下文位置 | 平均显存 |
| --- | ---: |
| 10 层 QSA 的 INT8 KV。每层存 K、V 各 2 个头，每头 256 维 | 10,240 字节 |
| INT8 KV 尺度。每个 K 或 V 头沿 256 维分 4 组，每 64 个值一个 FP16 尺度 | 320 字节 |
| QSA 索引。每层每 4 个位置保留一个 128 维 FP16 压缩键 | 640 字节 |
| **合计** | **11,200 字节** |

索引只对历史块打分。目标 KV 保留全部可选历史。按上表，192K 输入加 1K 输出占 2.061 GiB，256K 加 1K 占 2.745 GiB。索引尾块和页表计入工作区。采用分块 prefill、分段索引打分和按窗口消费的草稿特征。[参考索引实现](https://github.com/huggingface/transformers/blob/cff9901bbfb566efe5ff4aee9953f4ae8ce5e8a9/src/transformers/models/qwen4_moe/modeling_qwen4_moe.py#L1292)

工作区分别按 2 和 3 GiB 做敏感性分析。它包括 GDN 单份 FP16 递推状态（30 MiB）、2,048 位置的草稿 INT8 KV 及尺度（约 5.16 MiB）、卷积、验证回滚、草稿特征窗口、激活、累加器、打包对齐和分配器开销。该预算需要实测。若实现保存全长的五层草稿特征，还会增加每位置 20,480 字节，须按新的位置成本重算。

### 3.4 六种配置的上限

每行的常驻权重均含目标和草稿。W4 占比按路由专家的参数个数计算。除指定例外外，下表的权重均指路由专家权重。1K = 1,024 个位置。表中长度是可用显存推算值。每行须另验生成质量和有效 TPS。

| 路由专家方案 | W4 占比 | 常驻权重 GiB | 最大总上下文，2 GiB 工作区 | 最长输入，2 GiB 工作区 | 最长输入，3 GiB 工作区 | 256K 输入加 1K 输出后可用工作区 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 全部 W4A8，G128 | 100% | 21.47 | 611K | 610K | 516K | 5.79 GiB |
| 全部 W4A8，down 用 G32，gate/up 用 G128 | 100% | 21.94 | 567K | 566K | 473K | 5.32 GiB |
| 每层选 16/256 个专家用 W8A8，其余 W4A8。两者都用 G128 | 93.75% | 22.40 | 523K | 522K | 429K | 4.85 GiB |
| **全部 W4A8，G32** | **100%** | **22.87** | **479K** | **478K** | **385K** | **4.38 GiB** |
| L0、L6、L7、L22 的 down 用 FP16 权重和激活，其余 W4A8 G128 | 96.67% | 22.95 | 472K | 471K | 378K | 4.30 GiB |
| 上述四层的全部路由专家用 FP16 权重和激活，其余 W4A8 G128 | 90% | 25.92 | 194K | 193K | 100K | 1.33 GiB |

计算时使用字节。用 30 GiB 减去常驻权重和工作区，将剩余字节数除以 11,200。取该结果与官方 1,048,576 位置上限中的较小值，再向下取整到 1,024 的倍数。最长输入等于总上下文减去 1,024 个输出位置。每增加 1 GiB 工作区，可用总长约减少 95,870 个位置。即使使用最省空间的 G128，1M 总位置的缓存与权重也需 32.40 GiB，尚需另加工作区。

**选择。** 首测全部专家 G32。256K 输入并保留 1K 输出时，权重和缓存合计 25.62 GiB，剩余 4.38 GiB。若误差来自少数专家的权重，可选每层 16 个专家升到 W8，仍使用 A8。若校准显示 down 投影的 A8 输入误差占主导，试验四层 down 用 FP16 的方案。若优先尝试 512K 输入，先测 G128，它在 3 GiB 工作区预算下仍有 516K 输入容量。四层的路由专家全部恢复 FP16 只给 256K 留出 1.33 GiB 工作区，在上述两个预算下均达不到 256K。

**验证。** 用高精度参考导出相同输入的中间值和 logits。先固定高精度 KV，测 W4A16，再切换 W4A8。然后单独启用目标 INT8 KV、草稿 INT8 KV。记录层级误差、路由 top-8 重合度、困惑度和草稿每轮提交数。单独用官方 FP32 GDN 递推状态复测长文。正式档位按 192K、256K 递增。通过后再在候选上限附近实测完整 prefill、连续 1,024 个输出、首中尾检索、峰值显存和各自的 80% roofline。以容量、质量、吞吐三项均通过的最大实测长度作为发布上限。

## 4. 实现选项

1. **整数计算。** 从 BF16 分片流式转换路由专家。测 G32、G128、动态逐 token A8 及各精度例外。对异常通道试验平滑缩放，并验证高精度等价性。gfx906 内核按块解包四位权重，用 `v_dot4_i32_i8` 做整数点积，按组恢复尺度。分别标定 prefill、单 token 和验证块的实际带宽与算力。[Vega 7nm ISA](https://gpuopen.com/download/Vega_7nm_Shader_ISA_26November2019.pdf) · [SmoothQuant](https://arxiv.org/abs/2211.10438)
2. **专家放置。** 将选定格式的全部专家加载到 HBM。Prefill 按专家和精度归组。记录路由频率和每个验证块实际访问的不同专家数。申报峰值时计入各精度内核同时使用的工作区。
3. **磁盘 Engram。** 在 CPU 按官方哈希计算二元和三元组，每个位置最多查 16 行。保留前两枚 token，覆盖块和请求续接边界。用只读 NVMe 文件和有字节上限的 RAM 行缓存。初测 256、512、1,024 MiB 三档。对同一批查找去重，按页合并未命中项，用定址读（pread）批量读取后恢复行序。分别记录 RAM 行缓存与内核文件页的占用和命中。prefill 提前处理下一块。decode 在候选 ID 确定后提前取行。GPU 只接收本批激活，随后释放或覆写工作缓冲。按分配标签检查主表及跨步热行在显存均为零。[Qwen 配置](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/849378c8db0d4537b7c6731738147378729d8920/config.json) · [vLLM 磁盘读行](https://docs.vllm.ai/en/latest/features/engram/)
4. **长上下文。** Prefill 试验 512–8,192 的分块。分块扫描 GDN。分片计算 QSA 索引分数和 top-k，按选中块读取 KV。避免创建全长注意力分数矩阵。用高精度 KV 对照验证 INT8 KV 的位置、尺度和稀疏块选择。原发布实现使用 NVFP4 KV，可加入质量对照。gfx906 路径需计入量化、尺度读取与解量化成本。对前缀命中、截断和投机拒绝，同时恢复 KV、索引、GDN、卷积、Engram 历史和草稿状态。[QSA 说明](https://vllm-project.github.io/2026/12/04/qwen4-35b-a3b.html)
5. **投机解码。** 先取得同一混合精度目标的逐 token 对照。再接入 FP16 DFlash2、辅助层和词表选择器。比较固定验证宽度和按历史接受率选择宽度。每次只提交目标确认的 token，并正确处理首个拒绝、末块、EOS、采样和 logprobs。记录每轮提交数、验证宽度、草稿耗时、验证耗时和回滚耗时。[DFlash2 配置](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2/blob/cb9d9b21871526620506c9a6fb4d3f5ffff1bdc7/config.json)
6. **RAM 和 swap。** 系统有 15.18 GiB RAM 和已启用的 15.56 GiB swap 分区。清理后磁盘可用 202.59 GiB。目标 BF16 张量共 105.84 GiB，导出时避免同时保留多份中间模型。逐分片、逐块读写，限制并发转换和锁页缓冲。权重上传缓冲、行缓存、文件页缓存、临时张量和操作系统分别记账。若转换峰值仍接近内存上限，试加 8 GiB 临时 swapfile，完成后回收。运行时记录 cgroup `memory.peak`、`memory.events`、主缺页、内存压力和 swap-in/out。持续换页时缩小工作集并重测。swap 不能增加 GPU 显存。[Linux 内存控制器](https://www.kernel.org/doc/html/latest/admin-guide/cgroup-v2.html)

## 5. Roofline 与有效 TPS

**固定测试条件。** 使用单请求，冻结模型版本、输入 token ID、采样种子、草稿策略、缓存容量和专家放置。每个长度分别测冷前缀。对 Engram 再分别测冷文件页和已预热的热行缓存。记录计时开始时的缓存状态。预取成本从发起工作时计入。单列服务启动、首次请求、热前缀和整请求墙钟。保持 GPU 独占。使用 8,192、32,768、131,072、196,608、262,144 五档输入。每档至少 5 次，报告中位数、范围、TTFT 和逐请求原始记录。

| 指标 | 分子 | 分母 |
| --- | --- | --- |
| 有效 prefill TPS | 新计算的输入位置数 | 从已分词输入交给引擎至末个输入位置的目标 logits 就绪。含 Engram I/O、复制、同步及本阶段的草稿准备。 |
| 有效 decode TPS | 实际提交给客户端的输出 token 数减 1 | 从首个输出 token 提交至最后一个提交。计入草稿、目标验证、拒绝、回滚、I/O 和传输。用单调时钟记录每次提交和 SSE 分块时间。 |
| 检查并列指标 | 实际输入和输出长度、已复用输入、每轮提交数、拒绝数 | 记录首个 token 以前的全部时间、prefill 后到首 token 的间隔和请求总时长。短输出另列，避免单个验证块主导结果。 |

**先量上限。** AMD 标称 INT8 峰值 53 TOP/s、HBM 带宽 1 TB/s。用同机独立微基准分别测匹配形状的 INT8/FP16/FP32 算力、HBM 读写、CPU 点积与 DRAM、双向主机传输、NVMe 随机读 IOPS 和带宽。标注温度、时钟、并发深度、访问尺寸。将厂商峰值和本机可持续上限并排列出。[AMD MI50 规格](https://www.amd.com/en/support/downloads/drivers.html/accelerators/instinct/instinct-mi-series/instinct-mi50-32gb.html)

**再算每个阶段。** 对固定输入和参考路由轨迹，计算必要的操作数、HBM/DRAM 字节、主机链路字节及磁盘读数。每个资源的时间下限等于其工作量除以独立标定的上限。同一资源先累计工作量。可重叠的独立资源取最大值。对草稿后验证、索引后读 KV 等依赖，再求关键路径的时间下限。取资源下限与关键路径下限的最大值，记为 T_min。提交报告时列出各项分子、分母和瓶颈。

- Prefill roofline 等于新输入数除以该阶段 T_min。
- Decode roofline 等于固定参考轨迹的已提交输出数除以相应轮次的 T_min 总和。首 token 沿用上表口径。先从同一精度配置的独立参考实现生成轨迹，再冻结接受长度和必要的不同专家数。另报理想全接受上界及关闭 DFlash2 的结果。
- 实现测试前登记容量可行的放置方案和各自的上限。对同一负载采用其中最高的可行 roofline 作为验收分母。候选实现的额外读取、等待或接受率下降计入损失。仅当两项中位数各自达到 0.80 倍时，记为通过相对目标。保留绝对 TPS，防止慢路径掩盖回归。

**两个成本例子。** 若 prefill 为 2,500 tok/s，每位置 16 行 BF16 对应每秒 40,000 次逻辑行查找。若各行均触发独立 4 KiB 读，则需约 156 MiB/s 随机读。实际需求由页合并和缓存命中决定。若 decode 每轮提交 4 个 token，要达到 300 tok/s，整轮只有 13.33 ms。GPU 驻留专家所省的传输时间和新增的 W4 解包时间应分别记录。两个例子均为预算推算。

## 6. 执行次序

| 阶段 | 工作 | 通过条件与交付物 |
| --- | --- | --- |
| 1　容量和硬件 | 固定两份快照与校验值。完成逐张量放置。基准测试点积、HBM、主机链路和 NVMe。重放真实行查找与专家轨迹。 | 分别提交 197,632 和 263,168 位置的峰值预算、冷/热 I/O 曲线和每档 roofline 草表。若显存或 RAM 超限，先调整工作区、prefill 块长或专家保护范围，再重算容量。 |
| 2　数值基线 | 建立官方参考样本。对齐 token ID、哈希行、路由、GDN、QSA 和门控残差。交付所选专家混合精度和 INT8 KV 的逐 token 解码。 | 对固定输入逐层检查数值与 top-k。用独立留出文本检查质量。建议门槛为相对 BF16 的困惑度增加不超过 2%。MATH-500、GPQA-Diamond 分别报告同题配对得分和置信区间。 |
| 3　Engram 与长上下文 | 接入磁盘主表和 RAM 行缓存。先测 192K，再测 256K。每档运行冷请求和热请求。测试首、中、尾位置检索、多轮工具调用、前缀隔离及 1,024 输出位置。 | 分别交付 192K 和 256K 真实输入后连续生成 1,024 个 token 的容量测试记录、逐项分配、缓存命中、读放大、峰值 RAM/VRAM 和 swap 计数。若持续换页，返回容量阶段。 |
| 4　DFlash2 与内核优化 | 接入块验证。分别测 W4 解包、混合精度专家调度、INT8 KV 和 FP16 GDN。按瓶颈优化 GDN、QSA、分组点积、残差融合和预取。每次优化只改一个因素。 | 贪心输出与同一混合精度配置的逐 token 对照一致。采样检查分布和已提交 token 的目标 logprobs。拒绝后校验下一步状态。用数学、代码、中文和工具对话分别报告接受长度与净提速。 |
| 5　验收 | 独占 MI50。固定测试清单和缓存条件。重跑五档上下文、HTTP/SSE、工具回填和冷启动。长上下文核对早期信息仍可检索。 | 交付每档有效 TPS、roofline、两项比例和原始时间戳。标明达到的绝对或相对目标。未达标的档位列出资源差距。 |

已归档 Inkling 并创建工作分支。当前执行四层 FP16 保护配置。实测结果决定发布上限。
