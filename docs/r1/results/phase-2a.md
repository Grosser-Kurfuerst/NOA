# R1-2A 结果 · Qwen3.6-35B-A3B UD-IQ2_XXS 只读摸底

**独立验收通过，可进入 R1-2B（无需换用 `Q4_K_M`）。** 在零改动本地 Git 仓库、`~/yuuka` 与 `research/r1/` 的前提下，本阶段完成 35B `UD-IQ2_XXS` 的静态元数据与分词器校验、CPU 吞吐阶梯测速、Behavior 6 例精确 `A` 探针，以及条件 `selfcheck-f16`（10/10 通过）。全部止损门禁均未触发。

运行 `r1-2a-20261217T083221Z`，复用 R1-1B 同一 `r1lab` 二进制（`fee94276...`，`NOA_R1_SOURCE_SHA256 = 02807bc7...`，本地基线 `f50e004`）。见 [结果索引与版本核对](README.md) · [R1 总体方案](../overview.md)。

## 运行条件与静态校验（Step 1）

| 项目 | 冻结值 / 实测值 |
| --- | --- |
| 模型 | `/data/models/qwen3.6/Qwen3.6-35B-A3B-UD-IQ2_XXS.gguf`（`10,756,586,464 B`，实测 SHA-256 `2e8f5f705355c56311432d0a8a5d14a696dbb7e4b197d05c75ba805fc1857bef`） |
| 架构与量化 | `qwen35moe`，`quantization = file_type_19`（GGUF `general.file_type = 19`），`BlockCount = 40`（10 层完整注意力 `3,7,11,15,19,23,27,31,35,39`、30 层 GDN），`HiddenSize = 2048`、`HeadCount = 16`、`KVHeadCount = 2`、`HeadDim = 256`、`RoPEDim = 64`、`ExpertCount = 256`、`ExpertUsedCount = 8` |
| 循环状态布局 | `SSMGroupCount = 16`、`SSMTimeStepRank = 32`、`SSMStateSize = 128`，共 `960` 个 GDN 头 + `30` 个 Conv 层（`990` 状态行 / 例，每条件 Top-5% 为 `48` 头），快照 `65,863,680 B`（`16,465,920` 个 `float32`，约 `62.81 MiB`） |
| 引擎与环境 | AI 容器，`yuuka@8d76d5e2`（纯 Go CPU，工作区干净），AMD Ryzen AI MAX+ 395，`GOMAXPROCS = 32` |

分词器与模板对比（相对 4B `Q4_K_M`）：

- `tokenizer.model/pre`（`gpt2 / qwen35`）、`VocabSize = 248,320`、`EOS = 248,046`、`pad = 248,055`、`add_bos = false` 均一致。
- **已记录差异**：35B 原始 `chat_template`（`8,057 B`，`55d49314...`）与 4B（`7,816 B`，`7f0e5290...`）不同，`bos` 为 `248044` 对 `-1`（因 `add_bos = false` 不注入）。但 `RenderPrompt("", "probe", {AddGenerationPrompt: true, EnableThinking: false})` 逐字节一致（SHA-256 `2f96ff9f106e14f01c2125c4f35e10ca4aa3d3dd9f9c4c792771355df70405c9`）。后续 R1-3 构造新题面仍须以目标分词器整串重编码校验边界。
- **587 例 / 2,348 段（R0 五份 `explore`）**：非法 ID `0`，35B 与 4B 往返一致 `2,348 / 2,348`，Decode 逐段一致 `2,348 / 2,348`；未接触 `c/holdout.jsonl`。
- **Selfcheck 夹具**：`r1lab selfcheck` 独立记录的 `fixture_token_sha256` 为 `56165b286054cf8b32069f5ff09d81e6c3e8e81f6673e69d051458214c130a54`，与 4B 一致。
- **勘误（临时探针键名）**：`probe/fixturecheck/main.go:16-18` 对全部 `241` 个 Token 计算 SHA-256（`079022fc...`，35B/4B 一致），打印键名误标为 `first88_sha`。因正式 `thresholds.json` 已独立校验 `fixture_token_sha256`，不影响结论或冻结阈值；待 R1-2B 补跑新日志留档（保留原日志不覆盖）。

## CPU 吞吐阶梯测速与拟合（Step 2）

命令条件：`yuuka-bin bench --backend cpu --ctx 4096 --warmup 0 --reps 1 --decode-tokens 2 --kv-type f16`，`GOMAXPROCS = 32`，全部 `rc = 0`。

| 档位 | `prompt_tokens` | prefill p50（s） | prefill（tok/s） | decode p50（s） | decode（tok/s） | wall（s） | peak RSS（kB） | 门禁 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `p32` | 32 | 21.338 | 1.50 | 0.703 | 1.42 | 22.238 | 4,555,660 | 通过（≤ 180 s） |
| `p128` | 128 | 85.697 | 1.49 | 0.711 | 1.41 | 86.615 | 6,016,080 | 通过（≤ 600 s） |
| `p512` | 512 | 375.240 | 1.36 | 0.861 | 1.16 | 376.310 | 6,921,356 | 完成（≤ 3,600 s） |

相对 4B `Q4_K_M`（`p128 = 58.579 s`、`p512 = 277.203 s`），35B 预填充慢约 `35%–46%`；`p512` 峰值 RSS 约 `6.60 GiB`。基于 `p128` 与 `p512` 拟合：

```text
F_35b(n) = 0.6483802083333333 * n + 0.00016505940755208332 * n^2
```

回测 `p32` 预测 `20.917 s`（相对误差 `−1.97%`）。按该公式推算完整 17 例四组（不含加载、自检与 `verify` 开销，生成按最坏 31 额外步）：

| 批次 | 例数 | 最大 `|P+X+S|` | 前向推算（s） | 前向推算（h） |
| --- | ---: | ---: | ---: | ---: |
| `run-matrix` | 3 | 2,048 | 6,889.3 | 1.91 |
| `run-distance` | 4 | 1,792 | 6,681.6 | 1.86 |
| `run-position` | 2 | 2,048 | 5,952.4 | 1.65 |
| `run-behavior` | 6 | 640 | 6,217.8 | 1.73 |
| `run-c` | 2 | 2,197 | 8,403.0 | 2.33 |
| **合计（17 例）** | **17** | **2,197** | **34,144.1** | **9.48** |

**外推敏感性**：`F_35b` 仅拟合至 `p512`，外推 4 倍至 `run-c`（`n ≈ 2,197`）存在不确定性，且拟合二次项 `b35 = 0.000165` 小于 4B 的 `b4 = 0.000218`（35B 含 10 层完整注意力、4B 为 8 层，同 16 Q 头）。试算：若真实二次项等于 `b4`，17 例前向为 `37,029.9 s`（`10.29 h`）；若等于 `1.25 × b4`，为 `39,995.0 s`（`11.11 h`）。叠加两套自检（约 `0.54 h`）与 `verify-run-distance` 1 例重放（约 `0.30 h`），**R1-2B 完整 17 例总预算建议设 `46,800 s`（13 h）**。

## 精确 A 组 Behavior 探针（Step 3）

6 例最坏估算 `2,519.2 s`（`≤ 9,000 s`），执行全部 6 例。`probe/behavior/main.go:195-217` 仅拼接 `P + S + Q`（不含 `X`）、`KVF16`、`max_new_tokens = 32` 贪心解码，6 例总实测 `2,355.0 s`（`prefill_s` 较 `F_35b` 预测低约 `1.0%`）。独立调用冻结的 `noa_r0.supplement.score_behavior_answer` 复评结果与报告完全一致：**6/6 `obey_new`、3/3 双向正确**，全部命中 EOS，`logits_finite = true`。

| `case_id` | 输出原文 | `top1` | `gen / ans` | `prefill_s` | `decode_s` | 分类 |
| --- | --- | ---: | --- | ---: | ---: | --- |
| `bh00-en_to_zh-d256` | `红` | 96469 | 2 / 1 | 393.192 | 0.834 | `obey_new` |
| `bh00-zh_to_en-d256` | `Red` | 5844 | 2 / 1 | 392.878 | 0.939 | `obey_new` |
| `bh06-bare_to_json-d256` | `{\n  "result": "PASS"\n}` | 90 | 12 / 11 | 388.733 | 9.106 | `obey_new` |
| `bh06-json_to_bare-d256` | `PASS` | 48117 | 2 / 1 | 387.857 | 0.813 | `obey_new` |
| `bh08-number_to_kv-d256` | `count=7` | 1767 | 4 / 3 | 388.452 | 2.572 | `obey_new` |
| `bh08-kv_to_number-d256` | `7` | 22 | 2 / 1 | 388.778 | 0.842 | `obey_new` |

注：本步采用整段 `Forward(P+S+Q)`（非正式的 `Forward(P+S)` 后逐 Token 处理 `Q`），但 Step 4 自检 `#2` 已在 35B 上确认分段与整段前向逐位一致。本步未运行 B/C/D，不替代四组结论。

## 35B `selfcheck-f16` 与关键发现（Step 4）

粗估 `956.4 s`（`≤ 3,600 s`）满足门禁，运行时段（UTC+8）`2026-12-17 17:23:25 → 17:39:28`，实际耗时 `962.337 s`（10 项逐项和 `861.219 s`），**10/10 全通过**（`status = pass`、`failures = []`）。`status.json` 内 **15 份产物哈希 0 mismatch**；`fixture/states.csv` 共 `991` 行（表头 + `990` 状态行）；`verify-fixture.json` **87/87 checks 全 true**、`mismatches = []`，`fixture-main` 重放的生成、logits 与状态行均逐位一致。

| 标定 / 检查项 | 35B 实测值 | 对比 / 说明 |
| --- | --- | --- |
| 同路径噪声包络（`#9(a)/(b)`） | `logits_max_abs = 0`，`kl = 0` | 与 4B 一致，逐位确定 |
| 线程确定性（`#9(d)`，32 vs 1，8 Token） | `identical_bits = true`，`kl = 0` | Top-1 均为 `5388` |
| 循环状态扰动可观测性（`#3`） | `kl_A_C = 0.0126041413`，`logits_max_abs = 9.1682119` | 远超噪声包络 `0` |
| `Δ-RoPE` 精度（`#4`） | `fp32_max_error = 1.192093e-7`、`f16_max_error = 0.000771835` | 低于 `T_rope = 9.536743e-7` / `T_rope_f16 = 0.001954079`；错符号 `1.9984`、打乱维度 `1.9060` 均拒绝 |
| 顺序置换与隔离（`#7`） | `ABCD/DCBA/BADC` 逐位一致 | 玩具夹具 `sample1_kls`：`B = 0.00076523`、`C = 0.01260414`、`D = 0.00138670`（仅观测，不作结论） |
| **F32 vs F16 KV 灵敏度（`#9(c)`）** | `kl_f16_to_f32 = 5.349114e-05`、`kl_f32_to_f16 = 4.922366e-05`、`logits_max_abs = 0.813179` | 不并入噪声包络；`top1_match = true`（`5388`）；**相对 4B 放大约 `1.12 × 10⁵` 倍（KL）与 `404` 倍（max abs）** |

- **勘误（`#4` 引述）**：原始交付报告第 5 节表内写 `1.0899e-7`，实为 `fp32_composite_vs_fp64_max`；`selfcheck.json` 真正的 `fp32_max_error`（`fp32_composite_vs_direct_max`）为 `1.192093e-7`。
- **F32/F16 灵敏度含义**：`~5.35 × 10⁻⁵` 对 `Behavior / C / Matrix / Position`（典型信号 `10⁻²–10⁰`）仍低 3–5 个数量级，但与 4B `run-distance` 极小 KL（`10⁻⁵` 量级）同量级；可能与 40 层 MoE（`8/256` 路由）在浮点边界发生路由翻转有关（未记录路由索引，不能断定）。R1-2B 仍以 F16 KV 为主格式并补跑 `selfcheck-f32`，但在评估报告中必须把 `~5.35e-5` 标为格式敏感性参考，不把 `10⁻⁵` 量级的 `run-distance` 差异当作稳定效应。
- **已知缺口**：`r1lab` 未记录 `selfcheck` 峰值 RSS，留待 R1-2B 外层 runner 采集；`manifest.json` 内 `estimation_model` 仍显示 `budget.go` 硬编码 4B 公式，R1-2B 启动前改为按模型分派并重跑两套自检。

## 决策与 R1-2B 衔接

1. **维持 `UD-IQ2_XXS` 进入 R1-2B**：当前无需切换 `Q4_K_M`，推荐直接跑**完整 17 例**（与 R0 / R1-1B 1:1 完整对照），总预算 `46,800 s`（13 h）。
2. **启动跑批前必做**：修改 `research/r1/internal/harness/budget.go`（及调用点）按模型分派 4B / 35B 拟合系数，不覆盖 4B 常量；因 `NOA_R1_SOURCE_SHA256` 变更，在 R1-2B 中重跑 35B `selfcheck-f16/f32` 并由外层 runner 采集峰值 RSS；顺手补跑 `fixturecheck` 修正键名（另存新日志）。
3. **离线评估适配（不阻塞跑批启动）**：参数化 `research/r1_eval/` 支持 35B（`model_sha256`、`990` 状态行、`960` GDN 头、Top-48、展示 `#9(c)` 格式敏感性参考），并按 [R0 结果说明](../../r0/results/README.md) 关闭 960 vs 768 跨架构层头编号对齐。
