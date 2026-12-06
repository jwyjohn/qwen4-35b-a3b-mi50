# Qwen4-35B-A3B 单卡适配调研与执行计划

审阅稿 · 2026-12-06 · AMD Instinct MI50 32 GiB · 单请求文本推理

**结论。** 保留 Inkling 的 Go 服务和 KFD 队列。目标模型采用整数 W8A8。使用 Qwen 专用 DFlash2 草稿模型。Engram 主表放在 NVMe，热行缓存放在主机 RAM。按官方张量计算，即使排除 Engram、视觉和内置 MTP，文本权重按每个参数 1 字节仍需 **32.63 GiB**。本机驱动报告 **31.98 GiB** 显存。必须把部分目标权重移出显存。先验证 256K 容量和专家访问成本，再决定内核投入。当前已有张量尺寸核算，Qwen 在本机的 TPS 和 roofline 达成率待测。[目标权重和分片](https://huggingface.co/Qwen/Qwen4-35B-A3B/tree/849378c8db0d4537b7c6731738147378729d8920)

## 1. 交付条件

| 项目 | 审阅口径 |
| --- | --- |
| 硬件与服务 | 单张 gfx906，单流，批量为 1。交付静态 Go 服务、内嵌 GPU 代码对象、只读模型包和 Docker 启动方式。 |
| 上下文 | 至少接收 **262,144 个输入 token**。另留 1,024 个输出位置，总容量至少 **263,168**。输入含模板和工具定义。用真实文本跨过 128K 和 256K 边界，验证位置、检索、生成、前缀复用及越界处理。 |
| 性能 | 保留 Inkling 阶段目标，prefill 2,500 tok/s，decode 300 tok/s。另设用户指定的相对验收路径，同一负载下有效 prefill 和有效 decode **分别达到各自 roofline 的 80%**。每个长度单列两项，256K 必测。 |
| API | 保留 completions、chat、SSE、tokenize、detokenize、logprobs、工具选择和回填、单会话前缀复用、`cache_salt` 隔离及缓存重置。使用 Qwen 的 tokenizer、推理开关和工具协议。 |
| 精度 | 目标的专家与主要线性层实际执行 INT8 × INT8，使用 INT32 累加。逐项列出其余算子的类型。草稿权重从官方 BF16 转成 FP16，先验证转换误差。 |

Inkling 的 8K、32K、128K 冷请求历史结果分别为 **2,242 / 125、2,017 / 110、1,452 / 72 tok/s**，每对数字依次为 prefill 和 decode。128K 请求还返回 top-3 logprobs。每行是早期构建的一次测量。Qwen 验收要重新采样。[Inkling 测量与服务合同](../README.zh-CN.md)

## 2. 模型和现有实现

| 一手资料 | 可用于本项目的结论 |
| --- | --- |
| Qwen 官方模型 | 40 层，每组 3 层 Gated DeltaNet（GDN）和 1 层 Qwen Sparse Attention（QSA），共 10 组。每层从 256 个专家选 8 个，另有 1 个共享专家。4 路门控残差也消耗带宽。官方最大位置数为 1,048,576。[模型卡](https://huggingface.co/Qwen/Qwen4-35B-A3B/tree/849378c8db0d4537b7c6731738147378729d8920) · [配置](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/849378c8db0d4537b7c6731738147378729d8920/config.json) |
| vLLM、AMD | QSA 按 4 个位置分块。索引器最多选 512 个完整块，再处理当前局部块。KV 需要覆盖可选的全部历史。GDN 保留递推状态。可复用的思路有分块 prefill、稀疏读 KV、融合门控残差和减少小内核调度。AMD 公布的实现针对 MI350 系列。gfx906 需单独实现和计时。[vLLM 架构说明](https://vllm-project.github.io/2026/12/04/qwen4-35b-a3b.html) · [AMD 实现](https://www.amd.com/en/developer/resources/technical-articles/2026/day-0-support-for-qwen-4-0-on-amd-instinct-gpus.html) |
| SGLang | 已有文件型 Engram、DFlash2 块验证和专家分页参考。其 32 GB RTX 5090 配方使用 NVFP4，并将 PLE 放入主存。实验分页配方给专家后备区 24 GiB 主存。本机总 RAM 为 15.18 GiB。可借用调度方法，容量和吞吐需重算。[Qwen4 Cookbook](https://docs.sglang.io/cookbook/autoregressive/Qwen/Qwen4-35B-A3B) |
| 已发布的整数 W8A8 | Avesed 量化 40 层路由专家，保留动态逐 token A8，适合用作专家数值对照。Beling86 保留第 0、6、7、22 层专家为 BF16，并报告两种后端分别执行 W8A8 和 W8A16。优先检查这四层的激活误差，并检查 gfx906 实际执行的指令。[Avesed 量化说明](https://huggingface.co/Avesed/Qwen4-35B-A3B-INT8-W8A8) · [Beling86 精度分配](https://huggingface.co/Beling86/Qwen4-35B-A3B-W8A8-INT8) |
| 单卡磁盘 Engram 实测 | iNordic 在 64 GB CMP 170HX 上运行混合精度目标和 DFlash2。每轮提议 3 个候选时，单流代码解码为 196.3 tok/s，复制任务为 250.4 tok/s。另一组使用 MTP-2 的 250K prefill 为 7,426 tok/s。两组条件不同。本项目应分开测代码、复制和长文回答。[作者配置和原始结果](https://github.com/inordic/cmp170hx-vllm-qwen4-35b-a3b) |
| RadixArk DFlash2 | 固定草稿版本 cb9d9b21871526620506c9a6fb4d3f5ffff1bdc7。5 层，滑窗 2,048，验证块含 1 个锚点和 7 个候选。草稿读取目标特征层 19、23、27、31、35，并共享目标词嵌入和输出头。官方在 GB300、NVFP4 目标、并发 64、40,960 上下文下，每次验证平均提交 4.664 个 token（贪心）或 4.354 个（采样）。同一贪心测试中，MT-Bench 为 3.008。W8A8、单流、256K 要分别复测。[草稿模型与评测条件](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2/tree/cb9d9b21871526620506c9a6fb4d3f5ffff1bdc7) |
| Inkling 本地代码 | 复用 KFD 设备、AQL 队列、gfx906 打包点积、HTTP 和采样测试。为 Qwen 单独生成张量布局和代码对象。替换分词、路由、GDN/QSA、门控残差和草稿取层。用官方分词器生成控制 token 测例。相同的模板文本可能产生不同的 token ID。[KFD](../internal/kfd) · [点积内核](../kernels/inkling/engine.hip) · [Qwen 分词器](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/849378c8db0d4537b7c6731738147378729d8920/README-tokenizer.md) |

## 3. 192K 和 256K 容量核算

读取目标版本 849378c8db0d4537b7c6731738147378729d8920 的索引和 33 个 safetensors 分片头。按 1,466 个张量的名称、形状和类型分类。下表采用二进制 GiB。W8 列假定每个权重 1 字节，实际还要加入缩放因子、对齐及保留高精度的参数。[官方分片索引](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/849378c8db0d4537b7c6731738147378729d8920/model.safetensors.index.json)

| 项目 | 尺寸 | 放置方案 |
| --- | ---: | --- |
| 40 层路由专家 | 30.00 GiB W8 | 常用专家放显存。其余 W8 专家放主存。一个专家的 3 个投影共 3 MiB。 |
| 输入嵌入与输出头 | 0.95 GiB W8 | 优先保留频繁读取的输出头。输入词嵌入可按 ID 在主存读取。 |
| 其余文本权重 | 1.68 GiB W8 | 包括共享专家、注意力、路由和门控残差。文本合计 35,037,607,040 个浮点权重。 |
| DFlash2 | 0.736 GiB FP16 | 另预算草稿 KV、特征窗口和验证回滚。按每位置 5,120 字节估算，保留 2,048 个位置需 10 MiB 草稿 KV。用分块 prefill 验证窗口裁剪。 |
| Engram | 38.15 GiB BF16 磁盘文件 | 128 个分片，共 160,003,584 行，每行 128 个值。先保留原始精度。主表及热行缓存的显存预算均为 **0 字节**。 |
| 目标 QSA KV | 5.02 GiB，FP16 对照 | 按 263,168 位置 × 10 层 × K/V 两份 × 2 个 KV 头 × 256 维 × 2 字节。4 位 KV 的原始数据约 1.25 GiB，另加块尺度、索引和页对齐。 |
| 其他状态 | 实测峰值 | 单列 QSA 索引、GDN 的 FP32 递推状态、卷积、草稿特征、回滚、prefill 分块和 KFD 工作区。记录同时存活的分配。 |

**最低缺口。** 全部文本 W8、FP16 草稿和 256K 输入加输出的 FP16 KV 合计 **38.39 GiB**。比可用硬件总量多 **6.40 GiB**，还没有计入工作区。即使 KV 使用 4 位原始数据，三项仍约 **34.62 GiB**。先测 30 GiB 显存分配上限，给驱动和峰值留约 2 GiB。在这个预算下，FP16 KV 方案至少要从显存移出 8.39 GiB，4 位 KV 方案至少要移出 4.62 GiB，另加实际工作区。导出器逐张量输出准确字节数。加载前按同时存活的缓冲区检查上限。

### 先测 192K，再验收 256K

192K 输入为 196,608 个 token。两档均另留 1,024 个输出位置。下表使用同一份 W8A8 目标和 FP16 草稿。文本权重与草稿合计 33.37 GiB。表内只计算 QSA KV 数据，另行预算索引、量化尺度、页对齐和工作区。

| QSA KV 格式 | 192K 输入的 KV | 256K 输入的 KV | 192K 可节省 | 192K 至少需移出显存的权重（30 GiB 分配预算） |
| --- | ---: | ---: | ---: | ---: |
| FP16 | 3.77 GiB | 5.02 GiB | 1.25 GiB | 7.14 GiB |
| 4 位 | 0.94 GiB | 1.25 GiB | 0.3125 GiB（320 MiB） | 4.31 GiB |

先用按需分配的 KV 页或单独的 197,632 位置容量测试 192K。若启动时已占满 256K 的 KV 缓冲，短请求只能减少实际访问量。采用 4 位 KV 时，320 MiB 最多可多放 106 个 3 MiB 的专家权重，实际数量取决于尺度和对齐。两档均需规划冷专家。

192K 输入要处理的 token 少 25%。按 4 个位置一块计算，输入结束时可供 QSA 索引器打分的完整历史块从 65,536 个减至 49,152 个。每个查询仍最多选取 512 个完整块。两档使用相同的 Engram 行缓存预算。分别记录首 token 时延、有效 prefill 和 decode TPS、冷专家传输量及每轮实际提交数。用各档独立计算的 roofline 评估 80% 目标。[QSA 结构](https://vllm-project.github.io/2026/12/04/qwen4-35b-a3b.html)

## 4. 实现选项

1. **整数计算。** 从 BF16 分片流式转换。先测逐输出通道的对称权重尺度和逐 token 激活尺度。用真实中英文、代码和长上下文样本校准。针对异常通道试验 SmoothQuant。对路由 top-8、GDN 状态和 QSA 索引单独检查误差。使用 gfx906 的 `v_dot4_i32_i8`。对不同 token 数分别标定 GEMV、分组 GEMM 和验证块。FP8 文件不能直接作为整数 W8A8 引擎的输入。[Vega 7nm ISA](https://gpuopen.com/download/Vega_7nm_Shader_ISA_26November2019.pdf) · [SmoothQuant](https://arxiv.org/abs/2211.10438)
2. **专家放置。** 先记录每层的专家频率、每个验证块的不同专家数和请求间漂移。比较两种实现。第一种在主机保存冷专家，按需向 GPU 传权重。第二种用 CPU 的 AVX-VNNI 计算冷专家，只往返激活，在 GPU 上合并结果。Prefill 按专家归组，再批量计算。分别报告 CPU、HBM、主机 DRAM 和链路时间。本机 MI50 位于 Thunderbolt 桥后。使用端到端 H2D/D2H 实测值。只在盲测保持收益时采用热度表。
3. **磁盘 Engram。** 在 CPU 按官方哈希计算二元和三元组，每个位置最多查 16 行。保留前两枚 token，覆盖块和请求续接边界。用只读 NVMe 文件和有字节上限的 RAM 行缓存。初测 256、512、1,024 MiB 三档。对同一批查找去重，按页合并未命中项，用定址读（pread）批量读取后恢复行序。分别记录 RAM 行缓存与内核文件页的占用和命中。prefill 提前处理下一块。decode 在候选 ID 确定后提前取行。GPU 只接收本批激活，随后释放或覆写工作缓冲。按分配标签检查主表及跨步热行在显存均为零。[Qwen 配置](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/849378c8db0d4537b7c6731738147378729d8920/config.json) · [vLLM 磁盘读行](https://docs.vllm.ai/en/latest/features/engram/)
4. **长上下文。** Prefill 试验 512–8,192 的分块。分块扫描 GDN。分片计算 QSA 索引分数和 top-k，按选中块读取 KV。避免创建全长注意力分数矩阵。先用高精度 KV 验证位置和稀疏块选择，再对照官方训练使用的 NVFP4 KV。gfx906 路径需计入解包和尺度读取。对前缀命中、截断和投机拒绝，同时恢复 KV、索引、GDN、卷积、Engram 历史和草稿状态。[QSA 说明](https://vllm-project.github.io/2026/12/04/qwen4-35b-a3b.html)
5. **投机解码。** 先取得同一 W8A8 目标的逐 token 对照。再接入 FP16 DFlash2、辅助层和词表选择器。比较固定验证宽度和按历史接受率选择宽度。每次只提交目标确认的 token，并正确处理首个拒绝、末块、EOS、采样和 logprobs。记录每轮提交数、验证宽度、草稿耗时、验证耗时和回滚耗时。[DFlash2 配置](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2/blob/cb9d9b21871526620506c9a6fb4d3f5ffff1bdc7/config.json)
6. **RAM 和 swap。** 系统有 15.18 GiB RAM 和已启用的 15.56 GiB swap 分区。清理后磁盘可用 202.59 GiB。目标 BF16 张量共 105.84 GiB，导出时避免同时保留多份中间模型。逐分片、逐块读写，限制并发转换和锁页缓冲。专家后备区、行缓存、文件页缓存、临时张量和操作系统分别记账。若转换峰值仍接近内存上限，试加 8 GiB 临时 swapfile，完成后回收。运行时记录 cgroup `memory.peak`、`memory.events`、主缺页、内存压力和 swap-in/out。持续换页时缩小工作集并重测。swap 不能增加 GPU 显存。[Linux 内存控制器](https://www.kernel.org/doc/html/latest/admin-guide/cgroup-v2.html)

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
- Decode roofline 等于固定参考轨迹的已提交输出数除以相应轮次的 T_min 总和。首 token 沿用上表口径。先从独立 W8A8 对照生成轨迹，再冻结接受长度和必要的不同专家数。另报理想全接受上界及关闭 DFlash2 的结果。
- 实现测试前登记容量可行的放置方案和各自的上限。对同一负载采用其中最高的可行 roofline 作为验收分母。候选实现的额外读取、等待或接受率下降计入损失。仅当两项中位数各自达到 0.80 倍时，记为通过相对目标。保留绝对 TPS，防止慢路径掩盖回归。

**两个成本例子。** 若 prefill 为 2,500 tok/s，每位置 16 行 BF16 对应每秒 40,000 次逻辑行查找。若各行均触发独立 4 KiB 读，则需约 156 MiB/s 随机读。实际需求由页合并和缓存命中决定。若 decode 每轮提交 4 个 token，要达到 300 tok/s，整轮只有 13.33 ms。假设链路实测为 2 GB/s，每复制一个 3 MiB 专家就用约 1.57 ms。两个例子均为预算推算。

## 6. 执行次序

| 阶段 | 工作 | 通过条件与交付物 |
| --- | --- | --- |
| 1　容量和硬件 | 固定两份快照与校验值。完成逐张量放置。基准测试点积、HBM、主机链路和 NVMe。重放真实行查找与专家轨迹。 | 分别提交 197,632 和 263,168 位置的峰值预算、冷/热 I/O 曲线和每档 roofline 草表。若显存或 RAM 超限，先调整专家放置、KV 格式或块长。 |
| 2　数值基线 | 建立官方参考样本。对齐 token ID、哈希行、路由、GDN、QSA 和门控残差。交付整数 W8A8 的逐 token 解码。 | 对固定输入逐层检查数值与 top-k。用独立留出文本检查质量。建议门槛为相对 BF16 的困惑度增加不超过 2%。MATH-500、GPQA-Diamond 分别报告同题配对得分和置信区间。 |
| 3　Engram 与长上下文 | 接入磁盘主表和 RAM 行缓存。先测 192K，再测 256K。每档运行冷请求和热请求。测试首、中、尾位置检索、多轮工具调用、前缀隔离及 1,024 输出位置。 | 分别交付 192K 和 256K 真实输入后连续生成 1,024 个 token 的容量测试记录、逐项分配、缓存命中、读放大、峰值 RAM/VRAM 和 swap 计数。若持续换页，返回容量阶段。 |
| 4　DFlash2 与内核优化 | 接入块验证。分别测专家传输和 CPU 冷专家路径。按瓶颈优化 GDN、QSA、分组点积、残差融合和预取。每次优化只改一个因素。 | 贪心输出与同配置 W8A8 逐 token 对照一致。采样检查分布和已提交 token 的目标 logprobs。拒绝后校验下一步状态。用数学、代码、中文和工具对话分别报告接受长度与净提速。 |
| 5　验收 | 独占 MI50。固定测试清单和缓存条件。重跑五档上下文、HTTP/SSE、工具回填和冷启动。长上下文核对早期信息仍可检索。 | 交付每档有效 TPS、roofline、两项比例和原始时间戳。标明达到的绝对或相对目标。未达标的档位列出资源差距。 |

本轮已完成 Inkling 归档、释放磁盘空间、创建分支、调研和容量核算。执行计划从阶段 1 开始，待审阅。
