# R1 总体方案与技术预检

**R1-1A、R1-1B 与 R1-2A 已完成独立验收并[归档](results/README.md)，下一步进入 R1-2B（35B 量化 17 例正式四组）。** R1（Phase 3A-0）用 `yuuka` 纯 Go CPU 路径检查 R0 现象能否迁移到量化 4B 与 35B MoE。首批 17 例用于复核指定现象，不估计总体失效率。算法探索与正式对照分别交给 [Phase 3A-1 与 3A-2](../roadmap.md#phase-3a-repair)，不在 R1 实现局部修复、选择器或 HIP 内核。

实施细节见 [R1-1A 实现规格](phase-1a.md)。文档路径索引见 [R1 README](README.md)。

## 1. 边界与固定环境

- **仓库**　预检基于 NOA `ed7d741`。R1 的实现放在 NOA，源码在本地编辑后单向同步。容器只做构建、测试和实验。
- **yuuka 固定版本**　预检时本地和 AI 容器均使用 `RandomLemon/yuuka` 的 `main` 提交 `8d76d5e236da3934d12b7eb197acf0868c4eacf4`，两端工作区均干净。R1 只读复用公开接口，保持生产路径的数值行为。
- **容器**　连接参数从本地环境变量 `NOA_AI_HOST` 和 `NOA_AI_PORT` 读取。Debian 13（trixie），Linux 7.0.14-28-pve，AMD Ryzen AI MAX+ 395（16 物理核 / 32 逻辑线程，AVX-512），内存 117 GiB（可用约 116 GiB），Go `1.27.4 linux/amd64`（`~/.local/go/bin`，本地为 1.27.3）。R0 已创建的 `~/noa-research/` 环境、`.venv`、`upstream/`、`runs/20261215T060127Z` 全部保留，不覆盖、不清理。
- **权重**（只读，不重新下载）：

| 模型 | 容器路径 | 大小 | SHA-256 | 本轮预检范围 |
| --- | --- | ---: | --- | --- |
| Qwen3.5-4B Q4_K_M | `/data/models/qwen3.5/Qwen3.5-4B-Q4_K_M.gguf` | 2,740,937,888 B | `00fe7986ff5f6b463e62455821146049db6f9313603938a70800d1fb69ef11a4` | 元数据、加载、构建、最小 CPU 基准 |
| Qwen3.6-35B-A3B UD-IQ2_XXS | `/data/models/qwen3.6/Qwen3.6-35B-A3B-UD-IQ2_XXS.gguf` | 10,756,586,464 B | `2e8f5f705355c56311432d0a8a5d14a696dbb7e4b197d05c75ba805fc1857bef` | 仅元数据、权重 tensor 与源码兼容检查，不执行前向 |

- **预检产物**：只读探针与日志留在容器 `~/noa-research/r1-precheck/20261216T113517Z/`，包括 `logs/yuuka-build-test.log`、`logs/inspect-qwen35-4b.log`、`logs/inspect-qwen36-35b.log`、`logs/tokenizer-*`、`logs/cpu-bench-4b-{p32,p128,p512,p1024}.log`。不写入 NOA Git。

## 2. 技术预检结论

### 2.1 构建与测试

容器在 pin 的 `yuuka@8d76d5e2` 上执行：

- `go build ./...`：RC=0，耗时 2,102 ms；
- `go test ./...`：RC=0，耗时 3,475 ms，`cmd/yuuka`、`cmd/yuuka-server`、`engine`、`gguf`、`memory`、`model/qwen35`、`model/qwen4exp`、`scheduler`、`serving`、`tensor`、`tokenizer` 等包全部通过。

命令与结果保存在 `logs/yuuka-build-test.log`。

### 2.2 Qwen3.5-4B Q4_K_M 与 35B-A3B 的 CPU 兼容性

`yuuka inspect` 通过 `qwen35.Load` 校验了所有必需 tensor 的名字、形状和 dtype，并成功加载 4B 与 35B 两份 GGUF：

| 项目 | 4B Q4_K_M | 35B-A3B UD-IQ2_XXS |
| --- | --- | --- |
| `general.architecture` | `qwen35` | `qwen35moe` |
| 层数 | 32（8 full + 24 recurrent） | 40（10 full + 30 recurrent） |
| hidden / FFN | hidden 2560，ffn 9216 | hidden 2048；MoE experts 256、used 8、expert_ffn 512、shared_ffn 512 |
| attention | heads 16，kv_heads 4，head_dim 256，rope_dim 64 | heads 16，kv_heads 2，head_dim 256，rope_dim 64 |
| SSM / GDN 配置 | conv 4，state 128，groups 16，time_step_rank 32，inner 4096 | 同左（conv 4，state 128，groups 16，rank 32，inner 4096） |
| 上下文 / rope_base | 262144 / 1e7 | 262144 / 1e7 |
| vocab / EOS | 248320 / 248046 | 248320 / 248046 |
| tensor dtypes | F32=177，Q8_0=48，Q4_K=131，Q5_K=48，Q6_K=22 | F32=361，Q4_K=2，Q5_K=180，Q6_K=70，IQ2_XXS=80，IQ3_S=3，IQ2_S=37 |

判断：

1. **4B CPU 兼容**：`tensor.DType.Supported()`（`yuuka/tensor/dtype.go:183-190`）覆盖全部实际 dtype（F32/Q8_0/Q4_K/Q5_K/Q6_K）。`qwen35.Load`（`yuuka/model/qwen35/load.go:80-215`）与 `forwardFullAttention`（`forward.go:158-227`）、`forwardRecurrent`（`forward.go:238-248`）、`forwardFFN`（`forward.go:250-270`）支持该架构；实际 CPU 前向已由向量探针（`yuuka bench`）验证。
2. **35B CPU 兼容性**：架构 `qwen35moe` 已由 `qwen35.Config` 支持（`config.go:54`，`IsMoE()` :276）；`forwardMoEFFN`（`forward.go:275-288`）调用 `cpu.MoEStep`（`backend/cpu/moe.go:41-102`），`SelectExperts`（`moe.go:106-152`）与 `ExpertSlice`（`moe.go:155-175`）实现路由与共享专家。额外 IQ2_XXS/IQ2_S/IQ3_S dtype 均在 `DType.Supported()` 中（`dtype.go:185`）；`inspect` 已实际通过 `qwen35.Load` 的全部 tensor 校验。**约束**：本轮按要求不对 35B 执行前向或计时，因此“可加载、元数据/源码兼容”成立，CPU 前向速度、MoE 路由数值与 35B 实际行为待 R1-2 实测，不能由 4B 结果外推。
3. **内存/状态规模（按代码推导）**：4B 每个 State 的循环快照为 24×548,864 float32 = 52,690,944 B（约 50.25 MiB），35B 为 30×548,864 float32 = 65,863,680 B（约 62.8 MiB）；4B 每例 768 个 GDN 头（24 层×32 头）+24 个 Conv 层，35B 为 960 个 GDN 头 +30 个 Conv 层。KV 侧按 K/V 两行计：4B 为 8 层×4 KV 头×256 dim×2 B×2（K/V）≈32 KiB/Token（F16），35B 为 10 层×2×256×2 B×2（K/V）=20 KiB/Token（F16）。

### 2.3 分词器、聊天模板与特殊 Token

在容器本地模块 `probe-tokenizer`（`replace` 指向 `~/yuuka`）对比 Go tokenizer 与 R0 使用的 HF tokenizer：

- **414 条文本**（`texts`）的 Go/HF `Encode` Token ID **0 条不一致**。
- **587 个 R0 冻结样本**来自 `b/matrix`、`b/distance`、`c/explore`、`supplement/position`、`supplement/behavior`，不含 C 留出。每例各有 P/X/S/Q 四段，共 2,348 段，含 20 个合法的零距离空后缀。587/587 例的各段 ID 均合法，逐段 `Decode → Encode` 往返一致。此项只验证 4B 分词器，35B 另验。
- **模板**：`RenderPrompt`（`yuuka/tokenizer/chat.go:168-175`）使用 `ChatOptions{AddGenerationPrompt:true, EnableThinking:false}` 与 HF 渲染结果的头部（`<|im_start|>user\n`）和尾部（`<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n`）完全一致；`RenderChat` 内置 Qwen 模板并检查 `tokenizer.chat_template` 含 `<|im_start|>`（`chat.go:29-109`）。
- **特殊 Token**：eos 两端一致为 `248046`（`<|im_end|>`，`tokenizer/bpe.go:283`；R0 `tokenizer_config.json` 的 `eos_token` 为 `<|im_end|>`，无独立 `generation_config.json` 额外 EOS）；Go vocab=248320，HF `len(tokenizer)=248077`，差值来自 GGUF 词表中包含但 HF 包装对象未导出的保留/特殊 Token；该差异不影响 587 个样本中各段已存 ID 的合法性与 414 条文本编码一致。R1-3 若构造新的行为题面/对照文本，必须用 Go tokenizer 重新编码并校验模板边界、规则位置与 `P+X+S+Q` 逐 Token 拼接，不得盲复用旧 ID。

判断：**可直接复用** `tokenizer.NewFromGGUF`、`Encode/Decode`、`RenderPrompt/RenderChat`、`EOSToken`；**无需新增**分词器代码，R1 新文本只在样本构建/核验层处理。日志见 `logs/tokenizer-check.log`、`logs/tokenizer-check-summary.json`、`logs/tokenizer-request.json`、`logs/tokenizer-response.json`（`pass: true`，`case_roundtrip: 587`）。

### 2.4 能力清单：可直接复用与需新增的最小实现

| 能力 | yuuka 路径/函数/行号 | 判断 | R1 处理 |
| --- | --- | --- | --- |
| 模型配置/加载/层映射 | `model/qwen35/config.go:19`（`Config`）、`:49`（`LoadConfig`）、`:279`（`IsRecurrent`）、`:284`（`FullAttentionLayers`）；`model/qwen35/load.go:68`（`Model`）、`:80`（`Load`） | 直接复用 | 全部层号从 `Config` 推导，不硬编码 |
| 4B/35B 前向与首步 logits | `model/qwen35/forward.go:13`（`Forward`）、`:49`（`Prefill`）、`:117`（`forwardOne`）、`:149-153`（仅末 Token 计算 LM head）；返回 `st.scratch.logits`，下次前向覆盖 | 直接复用；需复制 | NOA 封装 `ProbeQuestion`，立即拷贝 logits；不并行调用同一 State（State 非并发安全） |
| KV 逐层逐 Token 读/写 | `model/qwen35/kv_pool.go:131`（`WriteRow`）、`:149`（`ReadK`）、`:154`（`ReadV`）、`:119`（`rowOffset`） | 直接复用；需 NOA 组合 | 读取后自行拼接目标 State；layer 用绝对层号 |
| KV 删除/重排/紧凑化 | 无删除/重排/压缩 API；`memory/memory.go:180-340` 的 `Table` 仅 `Cover/Grow/Share/Map/DetachPrefix/SplitPrefix/Release`；`KVPool.CopyBlock`（`kv_pool.go:84`）仅同 pool 块级复制 | **需新增最小实现**（NOA） | 新建紧凑目标 State，`CopyDeletedKV` 按位置重映射；不修改 yuuka；块拷贝跨 State 不适用 |
| KV 精度与重编码 | `memory/kv_format.go:28`（`DefaultKVFormat=KVF16`）、`:75`（`RowBytes`）、`:93`（`EncodeRow`）、`:140`（`DecodeRow`）；F32/F16/Q8_0 | 直接复用；需误差控制 | 主格式默认 F16；F32 作为精确对照；Q8_0 有损，R1 不用；F16 逐位往返须由自检 #2/#5/#6/#9 验证 |
| 独立创建状态/块表/scratch | `model/qwen35/state.go:50`（`NewStateWithFormat`）→ `kv_pool.go:31`（`NewKVPoolWithFormat`）+ `memory.NewAllocator/NewTable`（`:67-75`）；`NewPagedState`（`:87`）；每状态独立 `rec`/`scratch`（`:104-132`） | 直接复用 | A/B/C/D 各自 `NewStateWithFormat`；互不共享 pool/table/rec/scratch；共享只读 `Model` |
| State 快照/恢复/位置 | `state.go:175`（`Snapshot`：仅 Conv+S，小端 float32，按 `rec` 层序）；`:202`（`Restore`：仅校验字节长度）；`:165`（`SetPos`：仅检查 `[0,Capacity]`） | 直接复用；**需 NOA 语义校验** | NOA 计算 `SnapshotLayout` 校验长度/层序；显式 `SetPos(PLen+SLen)`；KV 与位置不包含在 `Snapshot` 中，需单独复制 KV 并核对 `Pos` |
| GDN/Conv 状态访问与逐头统计 | `backend/cpu/gdn.go:389`（`GDNState{Conv,S}`）、`:394`（`NewGDNState`）、`:66`（`GDNPerTokenScan`）；`state.go:175` 的字节快照含全部 Conv/S | 直接复用 + NOA 解析 | 不修改 yuuka；NOA `ParseSnapshot` 按布局切片；每 GDN 头 `S` 元素 `stateSize*stateSize`；Conv 按层一条；相对 Frobenius 公式沿用 R0 定义 |
| Partial RoPE / Δ-RoPE | `backend/cpu/math.go:45-64`（`ApplyRoPE`：前 `rotDim=64` 维 split-half，`rotDim..headDim-1` 不变；`pos` 参数可传 `-delta`）；`forward.go:182-183` 在存储前按 `st.Pos` 旋转 K；`config.go:121`、`:150-164` 读取 RoPE 参数与 sections | 直接复用 `ApplyRoPE`；**需新增**删除时后缀旋转调用 | NOA `CopyDeletedKV` 对后缀 K 调用 `ApplyRoPE(..., -delta, ...)`；不旋转前缀/V；Qwen3.5 文本各位置轴相等，`RoPESections` 不引入额外轴；不支持非默认 rope scaling（`config.go:57` 校验） |
| 首步贪心/采样接口 | `engine/sampling.go:61`（`Argmax` 并列取最小下标）；`engine/engine.go:167`（`Generate` 绑定单 runtime，内部 `Reset`，不适用于四组独立 State） | 复用 `Argmax`；生成循环需新增 | NOA 在 `harness/generate.go` 实现最小贪心循环，严格记录 R0 的 EOS 包含/answer 排除语义；不用 `Engine.Generate` |
| 推理/服务适配层 | `engine/cpu/runtime.go:16-72`（包装单 State + `SnapshotState/RestoreState`）；`serving/backend_qwen35.go:21-75`（共享池会话）；`serving/adapter.go:68-82` | 参考复用，不作为四组主路径 | 四组实验直接操作 `qwen35.State`，避免共享前缀缓存/单会话限制 |
| CPU 算子与线程 | `tensor/quant.go:425-460`（按输出行分 worker）、`:462-568`（每行固定求和顺序，确定性）；`backend/cpu/math.go`、`backend/cpu/gdn.go` | 直接复用 | CPU `Forward` 对整段输入逐 Token 循环；GDN 使用 per-token 参考递推（`gdn.go:469-474`），与 R0 HF chunked 路径存在数值/实现差异，需在报告单列 |

**结论**：yuuka 公开 API 已覆盖模型加载、KV 行读写、独立 State、快照/恢复/位置、RoPE、首步 logits 与 tokenizer；R1 的全部缺口都可在 **NOA 侧**最小实现（KV 紧凑复制与删除、Δ-RoPE 调用封装、快照布局解析、四组独立构造、指标/生成/独立校验），**不需要修改 yuuka 生产代码**。不新增 yuuka 的 KV 快照或删除 API，避免污染其生产路径；若未来性能需要，另立任务评估。

### 2.5 数值与执行限制（必须在 R1 报告中披露）

1. **F16 KV 再编码**：`ReadK/V`→`WriteRow` 是 float32 解码后重新按 `KVFormat.EncodeRow` 编码；F32 精确，F16 对有限值预期逐位往返但必须由自检 #2/#5/#6/#9 验证；Q8_0 有损，不使用。F16 逐位往返失败时先修实现，按自检 #4 另验旋转舍入。
2. **执行路径差异**：R0 是 Qwen3.5-4B BF16 + HF Transformers（R0 预填充走整段/内含 chunked GDN 路径）；R1 是 Q4_K_M 量化权重 + yuuka 纯 Go CPU（`Forward` 逐 Token 循环、GDN per-token 递推）。因此跨模型比较以各模型自己的 A 为基准，**不能把差异直接归因于量化或 MoE**（与路线图要求一致）。
3. **数值参考不能沿用**：R0 的 `τKL=0.002371016424149275` 是 BF16/GPU 的旧经验参考，**R1 不沿用**；R1 在 4B Q4_K_M 与 35B 上各自标定确定性/重编码/格式敏感性控制包络并冻结，且不把阈值当作统计显著性；以原始指标和配对统计为主，按第 3.2 节报告可估的区间。
4. **快照语义限制**：`State.Snapshot` 不含 KV/Pos；`Restore` 不校验配置/层号；`SetPos` 不校验 `Table` 实际有效行；NOA 包装层必须自己校验布局、长度、层集合、容量与位置，错误显式失败。
5. **性能限制**：4B CPU 前向随序列长度超线性（见第 5 节实测与拟合）；长样本耗时以十分钟计，不能在未做预算门禁的情况下直接运行全量 R0 面板。35B 前向未测，仅完成加载/元数据/源码兼容；R1-2 必须先做小规模计时。
6. **Token 边界**：R1 复用 R0 冻结 ID 前需用 Go tokenizer 验证合法；新构造的行为对照/题面需要重新整串编码并校验边界；不改写 R0 样本。C 的 6 个留出任务零预测、禁止读取。

## 3. 四组定义与统计口径

### 3.1 四组与状态构造

对原始历史 `P + X + S` 与编辑后 `P + S` 各整段预填充一次，在问题 `Q` 前保存状态，按 R0 定义构造四个**完全独立**的 `qwen35.State`：

| 组 | 注意力 KV | 循环状态（GDN + Conv） | 含义 |
| --- | --- | --- | --- |
| A | 精确重算 `P+S` | 精确重算 `P+S` | 编辑后参考；模型仍可能答错 |
| B | 从旧历史删除 `X` 并修正后缀 Key 位置 | 精确重算 `P+S` | 单独测 KV 残留 |
| C | 精确重算 `P+S` | 沿用旧历史 `P+X+S` | 单独测循环状态残留 |
| D | 删除并修正后缀 Key 位置 | 沿用旧历史 | 直接复用 L0 的联合效果 |

固定约束：四组使用相同编辑后 Token 序列 `P+S+Q` 与相同逻辑位置 `len(P)+len(S)`；`S_old`/`S_exact` 均包含完整 GDN 矩阵与 Conv；`SetPos` 与 `Restore` 独立调用；四组状态交换后必须输入相同 `Q` 重新前向，**绝不沿用交换前 logits**；每个组的 KV、循环字节、scratch、logits 均独立。四组之间不能共享可写 State（自检 #7 验证执行顺序交换结果逐位一致）。

### 3.2 指标定义（不沿用旧阈值）

- 首步误差：`E_g = KL(p_A || p_g)`，其中 `p_g = softmax(z_g)`，`z_g` 是读完 `Q` 后、生成首个答案 Token 前的全词表 logits；`E_A=0`。同时报 Top-1 是否一致、首选 Token、原始分布差（如 `max_abs_logits`）。
- 单通道与联合增量：`kv_increment = E_B-E_A`，`rec_increment = E_C-E_A`，`joint_increment = E_D-E_A`。
- 恢复收益/配对变化：`G = kv_restore_delta = E_D - E_C`（正值表示保留旧循环状态后换回精确 KV 更接近 A；负值表示更远）；不设 `±τKL` 分类阈值，直接报连续值、正负计数和按任务配对 CI。
- 2×2 交互：`I = E_D - E_B - E_C + E_A`；`I<0` 只说明联合 KL 小于两个单通道 KL 之和，不能直接证明网络内部抵消或因果。
- 加性预测（不额外前向）：`z_add = (z_B + z_C) - z_A`（FP32 构造）；`kl_D_to_add = KL(p_D || p_add)`，`kl_A_to_add = KL(p_A || p_add)`；二者均非负；参照分布不同，不能相加解释 `E_D`。
- 主效应（路线图统计口径）：`M_KV = ((E_B-E_A)+(E_D-E_C))/2`，`M_S = ((E_C-E_A)+(E_D-E_B))/2`；按模型、语义、编辑长度、位置、距离分层报告独立任务数、配对样本数、四组误差、增量、主效应、交互、加性诊断与原始分母。准确率/答案保持率等任务指标先转换为错误率，再按同样口径计算；行为题额外报旧规则命中率与 `other_error` 原因，不混入 KL 统计。
- 配对 95% 置信区间按 `task_id` 整体重采样，固定 seed 42，记录重采样次数。同一任务的所有变体与四组一起抽取。逐层列出独立任务数、原始分子和分母，单任务层只列配对差并标区间不可估。小样本区间仅供描述。R1 只使用探索集，泛化与预测规则的留出检验放到策略冻结后。
- **R1 自己的数值控制**：自检 #4/#9/#10 冻结的 `noise_envelope`、`T_rope`、`T_rope_f16`、`recompute_atol` 仅用于实现/数值控制核验与“低于/高于执行噪声包络”的描述，不等于统计显著性，也不作为行为/答案正确性的判定标准；答案正确性用冻结的规则评分。

### 3.3 层/头统计口径

- 每例在输入 `Q` **之前**从 old 与 exact 的完整循环快照解析：每个循环层 `SSMTimeStepRank` 个 GDN 头（`S` 的 `stateSize×stateSize` 矩阵）与 1 个 Conv 向量（Layer 单列，head=-1）。4B 每例 `24×32=768` 条 GDN + `24` 条 Conv = `792` 条；35B 为 `30×32=960` + `30` = `990` 条。
- 相对偏差：`rel = ||old - exact||_F / max(||exact||_F, 1e-8)`（分子/分母/相对值同时落盘）；使用与 R0 相同的定义与分母下限。按类别/方向/距离条件在任务上取中位数，前 5% 头数 `ceil(0.05*gdn_heads)`（4B 39，35B 48）；持久性统计（进入列表次数、在全部条件出现次数、与先前 D0/Behavior 并集的重合）按 R0 口径计算，跨模型只比较可对应的观测，**不假定层号/头号等价**。
- 层头排名只作为线索，不能证明修复该头能改善回答；R1 不实现局部修复原型。

## 4. R1 阶段划分（R1-1A / R1-1B / R1-2A / R1-2B / R1-3 / R1-4）

| 阶段 | 目标 | 样本/输入 | 产出与门禁 | 预计改动/运行 |
| --- | --- | --- | --- | --- |
| **R1-1A** | 纯 Go CPU 实验平台、10 项自检/阈值标定、3 例真实冒烟 | 固定短 fixture + 3 个 explore 冒烟样本；不跑正式矩阵 | `research/r1` 模块、自检 `thresholds.json`、冒烟产物、独立 `verify` pass；不改 yuuka/R0 | 约 1,760–2,590 行生产 Go、1,070–1,640 行测试；容器运行约 1.3–1.7 小时（见第 5 节）；必须在 R1-1B 前独立验收 |
| **R1-1B** | Qwen3.5-4B Q4_K_M 靶向复核 | 17 例、8 个基础任务，见 4.1 | 核验四组、配对、生成、状态和负例，独立 `verify` 通过 | 不共享前缀的前向估算约 7.7–7.9 h，另计校验和运行开销，先用冒烟校准 |
| **R1-2A** | Qwen3.6-35B-A3B UD-IQ2_XXS 轻量摸底（不跑 B/C/D） | 静态/分词校验、阶梯短输入、Behavior 双向精确 `A` 探针、条件 `selfcheck-f16` | 独立速度拟合、精确 `A` 基线与自检结果；任一硬止损触发即停，零改动本地 Git 仓库 | 不得沿用 `budget.go` 硬编码的 4B 系数；按 4.2 节阶梯门禁控制 |
| **R1-2B** | Qwen3.6-35B-A3B UD-IQ2_XXS 冻结精简四组复核 | 按 R1-2A 实测冻结的精简配对（零/短/长距、位置、双向规则、真实轨迹） | 每模型用自己的精确 A 与数值标定，标出基准失败和无法判定的任务，独立 `verify` 通过 | R1-2A 通过后按 35B 独立拟合冻结预算 |
| **R1-3** | 区分旧规则残留、题面偏好和证据位置 | 已复核样本及最小配对对照 | 说明失效条件，冻结下一阶段的对照输入 | 新输入单独计时，不扫修复窗口 |
| **R1-4** | 决定场景 A 的 3A-1 方向 | 汇总 R1-1B/2/3 证据，只冻结下一阶段假设与对照 | 决策记录：是否有可复现的 L0 质量损失、主导通道/交互/不可预测性是否支持 L1 候选；仅作用于场景 A（历史删除），决定是否进入 3A-1 场景 A 或转向精确回退/停止复杂修复，**不阻断场景 B（单块独立装配）的独立筛选**；**不在此阶段实现 L1/L3** | 文档与冻结决策；不改变 D0 裁决 |

### 4.1 R1-1B 首批 17 例

在 AI 容器 `~/noa-research/runs/20261215T060127Z/` 下按下表选择，花括号逐项展开。仅使用 `split=explore`，不读取 C 的 6 个留出任务。执行前按文件核对 ID、内容与哈希，冻结顺序、模式、主指标、主 KV 格式、共享策略与总预算。任一缺失或重复均停止。R1-1A 的冒烟记录不计入正式测量。

| 来源文件 | case_id | 例数 | 模式与目的 |
|---|---|---:|---|
| `b/matrix/cases.jsonl` | `m04-RETRACT-dx{64,256,1024}-p128` | 3 | probe，复核同一编辑后输入下 G 的方向 |
| `b/distance/cases.jsonl` | `dist-t00-RETRACT-d{0,64,1024}`、`dist-t00-EVICT-d64` | 4 | probe，零、短、长距离。d64 两例的 P/S/Q 逐 ID 相同，只有 X 不同 |
| `supplement/position/cases.jsonl` | `pos-t19-p128-{long_near,long_far}` | 2 | probe，固定删除长度，改变旧事实位置 |
| `supplement/behavior/cases.jsonl` | `bh00-{en_to_zh,zh_to_en}-d256`、`bh06-{bare_to_json,json_to_bare}-d256`、`bh08-{number_to_kv,kv_to_number}-d256` | 6 | generate，语言、格式、结构各一对，两个方向必须一起报告 |
| `c/explore.jsonl` | `c-b7dbcd97f43c8734`、`c-285531f1a59bcb6d` | 2 | generate，真实 RETRACT 失效例和 EVICT 正常例。两例属于不同任务，不用差值估计语义效应 |

**验收分母**　8 个任务、17 例（9 RETRACT、2 EVICT、6 BEHAVIOR），共 68 条组记录、17 行配对、13,464 行状态、68 份首步 logits。9 例仅探测，8 例完整生成，共 32 条生成记录。每个文件独立运行并核对汇总并集，预算按整批累计。正式运行使用同版源码与该模型、格式对应的冻结自检，逐批 `verify`，不得把多次运行当独立任务。

已只读核对表中五份探索文件。48 条行为样本的 `kind` 均为大写 `BEHAVIOR`，仅 24 条真实轨迹的 `case_id` 以 `c-` 开头。按此区分完整生成与首步探测，首批执行前再确认 8 例完整生成和 9 例首步探测。

R1-1B 补齐 R0 冻结评分器，Behavior 检查 `obey_new/hit_old/other_error`、EOS 与双向均正确，C 检查 `gold/stale` 和 A 正确条件下的保持率。探测题报告 G、I、两项加性 KL 和 Top-1，不从首步 KL 推算完整答案错误。

**扩展样本单列**　原 40 例方案不再默认执行。首批不覆盖第二个 C 失效例 `c-5ad7f7530a58719f`、同语义正常对照 `c-b07cd9fcd6459d57`、位置五格 `pos-t04-p{128,896}` 或长距行为题。需要判断长距迁移或反转普遍性时，另批预注册相应正反例、双向配对和预算，单独报告。不得用扩展样本替换首批结果。

### 4.2 各阶段说明

**R1-1A**　按 [实现规格](phase-1a.md)完成 10 项自检、F16/F32 标定和 3 例冒烟（`dist-t00-RETRACT-d0`、`m04-RETRACT-dx64-p128`、`bh00-en_to_zh-d256`）。独立复算后停止验收。

**R1-1B**　通过平台验收后，以 4B Q4_K_M 执行第 4.1 节。复核配对效应是否同向，保留无差异、反例和 A 自身失败，不以复现 R0 正向结论作为通过条件。

**R1-2（拆分为 R1-2A / R1-2B）**　因现有 35B `UD-IQ2_XXS` 从未执行前向，且 `research/r1/internal/harness/budget.go:11-12` 当前硬编码 4B 速度系数（不得直接用于 35B 预检），不直接跑 17 例正式四组，先拆出轻量摸底：

- **R1-2A（轻量摸底，不跑 B/C/D 四组）**：只读执行、零改动本地 Git 仓库，按由快到慢 4 步阶梯推进（任一步失败或触及止损即停）：
  1. 静态与分词检查：用 `r1lab inspect` 核对 35B 元数据与权重哈希，校验 35B 分词器在 587 条 R0 `explore` 样本上的往返与模板/EOS。
  2. CPU 吞吐阶梯测速：用现有 `yuuka` CPU 基准按 `p32 → p128 → p512` 测速并拟合 35B 独立速度模型（硬止损：`p32 > 180 s` 直接停止汇报）。
  3. 精确 `A` 基准探针：预估 `≤ 2.5 h` 时，仅跑三类 Behavior 双向 6 例（`bh00/06/08` × 2 方向 @ `d256`）的精确 `P+S+Q` 前向与贪心生成，并用冻结 R0 评分器检查 `obey_new` 与双向均正确（若 `> 2.5 h` 则退回仅跑 `bh00` 1 对并汇报）。
  4. 条件 `selfcheck-f16`：仅在前三步通过且预估 `≤ 3,600 s` 时运行 10 项自检，验证 `qwen35moe` 在 `yuuka` CPU 上的 Δ-RoPE、快照恢复与确定性。
  - 出口分支：速度合理且精确 `A` 正常 → 进入 `R1-2B`；极慢或精确 `A` 大面积失效 → 立即止损，评估换用同基础模型 `Q4_K_M`（尚未获取与核实）或先用 4B 推进 `Phase 3A-1`。
- **R1-2B（冻结精简四组）**：在 `R1-2A` 通过后，按 35B 自己的拟合系数与数值标定，在预算内预先选定零/短/长距、位置正反例、双向规则和真实轨迹，复核四组。冒烟与正式批次分开，不能根据 A 的对错更换正式样本。若某类 A 无正确样本或无双向成功对，该条件保持率记 NA，保留原始分母，优先核查模板、分词和精度。

该 GGUF 混用多种量化格式。A 失败或 C 掉点不能单独归因于低比特量化或 MoE。若 35B 的关键结论受基准失败限制，或进入正式 3A-2，优先在同一基础模型的 Q4_K_M 上复核相同输入，保持后端、KV 格式和解码设置一致，记录权重来源、哈希与各自的 A。当前只核实 UD-IQ2_XXS，未获取或验证 Q4_K_M。缺少对照时只报告该权重上的发现，跨精度结论待验证。

**R1-3**　先分析已有配对，每次只改变一个因素，新增对照另行冻结和计时。用目标分词器整串重编码，核对边界、总长度、规则范围与答案互斥性。

- 对固定 P/S/Q 等长替换 X 为中性文本或一致指令。另在同一事实下互换双语题面顺序，区分旧指令残留与默认偏好。
- 在同长度 S 的开头、中部、尾部放置相同新规则，保持 P/X/Q 和双向配对。记录规则 Token 区间，分别计算各版本的 A。R1 只测四组，留给 3A-1 对比接缝覆盖、截断和不触及规则三种情况。
- 区分首步分布变化、加性预测失配、完整回答失败与明确旧值命中。层头排名只作为干预线索。首批配对不足以识别的效应标为待验证。

**R1-4**　只做决策。由于 R1 样本仅覆盖场景 A（历史删除），本步结论**仅作用于场景 A，不阻断场景 B（单块独立装配）在 [3A-1](../roadmap.md#phase-3a-repair) 的独立筛选**（仅在自检无效或预算受阻时一并暂停）。对场景 A：若 L0 的完整回答损失可复现，冻结正反例与依赖对照，进入 3A-1 场景 A 无转移矩阵筛选；若 L0 足够好，优先验证连续删除与精确回退边界；若两模型均无可利用信号，停止场景 A 的复杂修复。证据不足单列，不把 A 失败、预算不足或单题 KL 变化视为算法裁决。R1 不实现 L1/L3 原型或选择器，不改 D0。

## 5. 预检实测性能与耗时估算

### 5.1 4B Q4_K_M 纯 Go CPU 基准（实测）

容器命令均使用同一 `yuuka-bin`（pin `8d76d5e2`）、同一 GGUF、`--backend cpu --ctx 4096 --warmup 0 --reps 1 --kv-type f16`、`GOMAXPROCS=32`，记录 wall time 与 `peak_rss_kb`（`resource.getrusage(RUSAGE_CHILDREN)`）。日志位于 `logs/cpu-bench-4b-*.log`：

| prompt_tokens | decode_tokens | prefill p50 (s) | prefill 速率 | decode p50 (s) | decode 速率 | wall (s) | peak RSS (kB) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 32 | 2 | 13.921 | 2.30 tok/s | 0.497 | 2.01 tok/s | 14.622 | —（未记录） |
| 128 | 3 | 58.579 | 2.19 tok/s | 1.098 | 1.82 tok/s | 59.873 | 3,140,428 |
| 512 | 2 | 277.203 | 1.85 tok/s | 0.706 | 1.42 tok/s | 278.121 | 3,255,116 |
| 1024 | 2 | 660.314 | 1.55 tok/s | 0.908 | 1.10 tok/s | 661.431 | 3,226,740 |

每档 `warmup=0, reps=1`，p50/p95 对应同一次观测，只用于估算。`decode p50` 是首 Token 后 `decode_tokens−1` 步的总耗时，p128 为两步，其余为一步。模型加载与启动计入 wall。p512 的 RSS 峰值约 3.10 GiB。p1024 的本地 SSH 等待超时，远端日志以 `rc=0 wall_s=661.430505` 完整结束，计为一次成功测量。

### 5.2 按历史长度估算机时

同一 4B、CPU、F16 KV 和 32 线程条件下，用 p128 和 p512 拟合从空上下文预填充 n 个 Token 的耗时 `F(n) = 0.42973 n + 0.00021813 n²` 秒。按未取整系数，p32 预测 13.975 秒，p1024 预测 668.771 秒。以（预测−实测）/实测计，误差分别为 +0.39% 和 +1.28%。超过 1024 Token 属于外推，不能直接用于 F32 或 35B。

注意力扫描已有 KV。从长度 L 续写 m 个 Token 时使用增量 `D(L,m) = F(L+m) − F(L)`。设 `L = |P| + |S|`、`q = |Q|`，不跨样本共享时，单例预估如下。

```text
历史预填充     F(L+Δ) + F(L)
四组问题探测   4 × D(L,q)
四组追加生成   Σ_g D(L+q, max(0, generated_tokens_g−1))
```

首个生成 Token 已由 Q 的 logits 给出。预检按 generate 每组最多再输入 31 个 Token、probe 为 0 估算。逐步解码还有 LM head 等开销，用冒烟实测的逐步速率和历史长度复核，取较保守的估计。下表为拟合值，未含加载、快照、校验、独立重放与生成。

| 样本 | P/X/S/Q | old + edit 预填充（秒） | 四组 Q（秒） | 合计（分钟） |
|---|---|---:|---:|---:|
| `dist-t00-RETRACT-d0` | 512/256/0/32 | 458.69 + 277.20 | 84.49 | 13.67 |
| `m04-RETRACT-dx64-p128` | 128/64/896/30 | 725.76 + 668.77 | 105.96 | 25.01 |
| `bh00-en_to_zh-d256` | 256/128/256/27 | 364.37 + 277.20 | 71.17 | 11.88 |
| `c-b7dbcd97f43c8734` | 80/450/1667/36 | 1996.99 + 1416.47 | 172.76 | 59.77 |
| `c-285531f1a59bcb6d` | 127/131/1797/32 | 1804.26 + 1634.27 | 163.34 | 60.03 |

- **R1-1A**　三例约 50.6 分钟，加双格式自检、构建、生成与至少一例重放，初估 1.3–1.7 小时。以完整运行日志校准，SSH 等待时间与实验预算分开记录。
- **R1-1B**　按 17 例冻结输入逐条求和。不共享历史约 7.25 h，理想共享约 5.37 h，四组 Q 共 0.45 h，按 31 步外推追加生成约 0–0.23 h。前向合计约 **7.70–7.93 h** 或 **5.82–6.05 h**。理想共享按任务内所有 old/edit Token 序列排序，相邻序列公共前缀长为 k 时只累加 `F(n)−F(k)`，首条 k=0。此为乐观算量参考，不承诺墙钟上限。默认按不共享加实际开销核准预算。
- **复用边界**　每例只构建一次 old 和一次 exact 源。A/C 的 KV 取 exact，B/D 的 KV 取删块修正后的 old。A/B 的循环状态取 exact，C/D 取 old。各组独立输入 Q、独立生成。仅在自检 #2(b)/#6/#8 逐位通过且有不共享对照时允许跨样本克隆相同 Token 前缀，记录实际命中长度与拷贝成本，禁止共用可写状态。
- **35B**　未实测前向；`research/r1/internal/harness/budget.go:11-12` 当前硬编码 4B 系数，不得直接用于 35B 预检，待 R1-2A 阶梯测速后另定拟合和预算。

### 5.3 内存估算

- 4B：权重映射 2.6 GiB；单 State 循环状态约 50.25 MiB + KV F16 `32 KiB/token × Capacity`（ctx 4096 约 128 MiB）+ 约 1 MiB 输出 logits/scratch；基准 p512 实测 peak RSS 约 3.26 GB。四组独立 State 加源 old/exact State（容量按实际样本长度，最大 ctx 4096 时 6×约 178 MiB）预计总 RSS 约 3.5–4.5 GB，远低于容器 117 GiB。
- 35B：权重 10.0 GiB；每 State 循环约 62.8 MiB、KV F16 `20 KiB/token × Capacity`（ctx 4096 约 80 MiB）、logits 约 1 MiB；四组加源状态预计 12–14 GiB，内存可行；实际前向峰值待 R1-2 记录。
- 首步 logits 每例 4×248,320×4 B，17 例共约 67.54 MB，状态表 13,464 行。另计测试、日志及校验产物。`~/noa-research/r1-runs/` 位于容器系统盘，运行前检查该路径余量。权重挂载在 `/data/models`，两者分开统计。

## 6. 代码放置方案与改动规模

### 6.1 推荐放置：NOA 侧独立 Go 实验模块

采用 `research/r1/` 独立 Go 模块（`module github.com/Grosser-Kurfuerst/NOA/research/r1`），通过每环境生成的未跟踪 `go.work` 引用现有 `yuuka`（本地 `research/r1/go.work` 指向 `../../../yuuka`，容器 `~/noa-research/r1/go.work` 指向 `../../yuuka`）；不改 NOA 根 `go.mod`、不改 yuuka、不复制 yuuka 源码。理由与备选比较：

- **NOA 独立模块（推荐）**：保持 R0 的 `research/` + 单向同步约定，实验代码与生产 `internal/`、`cmd/noa` 分离；`go test ./...` 仅在本模块测试；直接复用 yuuka 公开包（`gguf`、`model/qwen35`、`tokenizer`、`backend/cpu`、`memory`），不修改 yuuka 生产路径；输出和日志留在容器 `~/noa-research/r1-runs/`，不污染 R0、不依赖 Python 环境。
- **直接改 yuuka 增加实验命令（不推荐）**：需要改 yuuka 生产代码或新增内部入口，破坏 yuuka 纯净运行时边界且扩大代码审查/上游同步成本；若后续需要高性能 KV 快照再单独立项，不在 R1 做。
- **复制 yuuka 源码进 NOA（禁止）**：违反三仓库边界且产生版本漂移；不采用。
- **实验后端**　R1 仅使用纯 Go CPU，不动 R0 冻结源码。3A-1 另设 Python 入口，在 4B BF16 上筛选。3A-2 可先在 PyTorch/ROCm 上比较强基线，按[路线图](../roadmap.md#phase-3a-repair)另验 `yuuka` GPU 可用性、等价性与机时。当前预检不覆盖该 GPU 路径。

具体包边界见 [phase-1a.md 第 1 节](phase-1a.md#1-目录布局与模块边界)：`internal/verify` 不导入 NOA 主实现包，文件/指标复算只用标准库、模型重放仅用 `yuuka` 公开包并独立重写最小流程；其余包分层依赖；同步脚本 `research/scripts/r1-sync.sh` / `r1-run.sh` 与 R0 脚本分开，避免影响已冻结的 R0 流程。

### 6.2 改动规模（R1-1A 预估）

按 [R1-1A 实现规格](phase-1a.md)估算，生产 Go 约 1,760–2,590 行，测试约 1,070–1,640 行，脚本约 70–120 行。R1 不改 `yuuka`。后续样本评分与分组汇总单独估算。

## 7. 风险与待决策事项

1. **机时与范围**　R0 在 Behavior 测量后约余 37.775880 h，未含后续验收。该数值仅作历史记录，不自动转为 R1 授权。R1-1A 可独立实施。R1-1B 在独立验收后用实测值重估 17 例、复核和必要开销，确认总预算并为 35B 计时和 R1-3 预留时间。预算不足先报 `blocked`，不按已出结果裁剪。
2. **KV 精度**　验收要求 F16 与 F32 分别通过自检。主格式建议采用 `yuuka` 默认 F16，选定配对用 F32 检查敏感性，额外机时另列。普通复制要求逐位一致，旋转后的 F16 对照按自检 #4 单独验收。逐位不变量失败先定位并复验，不能用 F32 结果替代 F16 验收。
3. **前缀复用**　R1-1A 与首批预算默认关闭 `--share-prefix`。若启用，按第 5.2 节验证后在运行前冻结，逐例记录实际节省，未命中的部分全额计入。
4. **35B 前向性能与行为（中）**：仅完成元数据/加载/源码兼容，未测前向。R1-2 必须先小规模冒烟测时并检查 MoE 数值有限性/内存，再决定样本量；不得用 4B 线性外推。`qwen35moe` 的 CPU 路径虽支持，但 IQ2/IQ3 反量化速度、路由确定性、与 4B 输出差异均需实测记录。
5. **跨后端差异解释（中）**：R0 BF16/GPU 的 HF 预填充与 R1 4B Q4_K_M/CPU 的 yuuka 逐 Token per-token GDN 递推同时改变权重精度、KV 精度、执行路径与可能的 chunked/逐 Token 数值；仅凭 R1 结果不能把差异归因于量化或 MoE。报告必须分列模型/后端/精度/架构与 A 基准差异。
6. **Token 边界与新对照（低–中）**：R1-3 的新行为对照需要等长 Token 构造、题面双语顺序交换和中性文本替换，必须用 Go tokenizer 重新整串编码并校验 `P/X/S/Q` 位置与规则互斥，执行前冻结；不能直接改 R0 样本或按结果挑对照。Go vocab 比 HF 多 243 个表项，但不影响已验证的冻结 ID；新文本仍需单独校验。
7. **评分与阶段边界（低）**：R1-1A 只实现生成字段与通用指标，不实现 Behavior/C 完整评分；评分属于 R1-1B，必须按 R0 冻结规则实现并测试，不得改变 `obey_new/hit_old/other_error` 定义。R1 全程不读取 C 留出、不重跑/覆盖 R0、不修改 `docs/r0/results/`、不实现 L1/HIP/llama.cpp。
8. **同步与产物合规（低）**：本地 `go.work` 不提交；容器产物/日志/权重/完整 logits 不进 Git；每个运行目录唯一、不覆盖；代码变更仅在本地 `research/r1/` 并经单向同步；不推远程。

## 8. 结论：是否具备进入 R1-1A 的条件

**具备。** 技术预检已确认：yuuka 固定提交 `8d76d5e2` 在容器可构建且全部测试通过；4B Q4_K_M 可在纯 Go CPU 实际加载与前向；35B-A3B 的 GGUF/元数据/tensor dtype/源码路径兼容（未跑前向，留给 R1-2）；4B 的 Go 与 HF 分词器在 414 条文本上编码一致，587 个冻结样本的 2,348 段 ID 通过往返检查，模板首尾与 EOS 一致；`Snapshot/Restore/SetPos`、KV 读/写、RoPE、GDN 状态访问接口足够，四组构造与 10 项自检所需的缺口均可在 NOA 侧最小实现，无需改动 yuuka 或 R0；代码布局、CLI/产物字段、同步/运行流程与错误/预算边界已给出可直接实现的规格。

先实现 `research/r1`，完成自检、三例冒烟与独立复算后停止。首批 17 例须在 R1-1A 通过独立验收后，按第 7 节冻结样本、预算、主 KV 格式和前缀复用配置。
