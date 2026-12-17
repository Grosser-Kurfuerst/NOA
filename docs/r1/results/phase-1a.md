# R1-1A 结果 · 纯 Go CPU 平台自检与冒烟验收

**验收通过。** 独立 Go 实验模块 `research/r1/`（`28bba3c..970a9fa`，7 个提交）在不改动 `yuuka` 的前提下，完成了 F16 与 F32 两套十项数值自检、三例端到端冒烟与独立复算校验。补丁后的最终代码在进入 R1-1B 正式测量前已重新执行两套自检；三例冒烟的首步 logits 与生成 Token 经独立核对与 R1-1B 正式产物逐位一致。

运行 `20261216T181116Z` 与补丁预检 `20261216T194740Z-p13-preflight`。见 [结果索引与版本核对](README.md) · [R1-1A 实现规格](../phase-1a.md)。

## 运行条件

| 项目 | 冻结值 |
| --- | --- |
| 模型 | `Qwen3.5-4B-Q4_K_M.gguf`（`2,740,937,888 B`，SHA-256 `00fe7986...11a4`），32 层（8 层完整注意力、24 层 GDN），`HeadDim=256`、`RoPEDim=64`、`KVHeadCount=4`、`SSMGroupCount=16`、`SSMTimeStepRank=32` |
| 推理引擎 | `yuuka` 提交 `8d76d5e236da3934d12b7eb197acf0868c4eacf4`（纯 Go CPU，零修改） |
| 设备与运行时 | AI 容器，AMD Ryzen AI MAX+ 395，`linux/amd64`，`go1.27.4`，`GOMAXPROCS=32`，`122,880,000 KiB` 内存 |
| 固定参数 | `seed=42`、`max_new_tokens=32`、`share_prefix=false`、`mode=auto`、`state_stats=true`，独立验证器 `internal/verify` 零导入 NOA 实验代码 |

## 主运行计时（`20261216T181116Z`）

总运行时段为 `2026-12-16T18:11:16Z` → `19:34:35Z`（UTC+8 `2026-12-17 02:11:16` → `03:34:35`），总耗时 `4,999 s`（1 小时 23 分 19 秒），`exit_code=0`，`NOA_R1_SOURCE_SHA256 = c4b9edc5af9a33eb199c3992832ee62635493e7332e95c469d93a58bf698613e`。

| 阶段 | 开始（UTC） | 结束（UTC） | 耗时（s） | 结果 |
| --- | --- | --- | ---: | --- |
| `build` 与单测 | `18:11:16Z` | `18:11:18Z` | 2 | 7 个测试包全通过 |
| `selfcheck-f16` | `18:11:18Z` | `18:21:56Z` | 638 | `pass`（10/10） |
| `selfcheck-f32` | `18:21:56Z` | `18:32:27Z` | 631 | `pass`（10/10） |
| `smoke-zero` | `18:32:27Z` | `18:45:45Z` | 798 | `pass` |
| `smoke-b2` | `18:45:45Z` | `19:09:38Z` | 1,433 | `pass` |
| `smoke-behavior` | `19:09:38Z` | `19:21:16Z` | 698 | `pass` |
| `verify-smoke-zero` | `19:21:16Z` | `19:34:32Z` | 796 | `pass`（93 项，`mismatches=0`，含 1 例模型重放） |
| `verify-smoke-b2` | `19:34:32Z` | `19:34:33Z` | 1 | `pass`（92 项，`mismatches=0`） |
| `verify-smoke-behavior` | `19:34:33Z` | `19:34:35Z` | 2 | `pass`（92 项，`mismatches=0`） |

## 十项自检与数值标定

F16 与 F32 两套自检均 10/10 通过（含补丁后在 `20261216T201223Z` 重跑的新两套自检）。10 项覆盖：空删除对照（`delta=0` 逐位一致）、分段前向与快照恢复一致性、固定 KV 扰动循环状态可观测性、`Δ-RoPE` 相对 FP64 原生参考精度与负例拒绝、非旋转 192 维与 Value 逐位不变、零距离同源分支（A/B 与 C/D 逐位一致）、执行顺序置换（`ABCD`/`DCBA`/`BADC`）与缓存隔离、源快照跨轮不可变性、量化噪声标定、以及独立子进程产物回读复算与模型重放。

以下标定值在 `20261216T181116Z` 与补丁后 `20261216T201223Z` 中一致：

| 标定项 | 冻结阈值 / 实测值 | 说明 |
| --- | --- | --- |
| 同路径复跑噪声包络 | `logits_max_abs = 0`，`kl = 0` | F16 与 F32 均逐位确定 |
| `T_rope`（FP32 `Δ-RoPE` 限值） | `9.5367431640625e-7` | `R1B` F16 自检实测最大合成误差 `7.343816e-8` |
| `T_rope_f16`（F16 KV `Δ-RoPE` 限值） | `0.0019540786743164062` | 实测最大合成误差 `4.883712e-4` |
| `Δ-RoPE` 负例拒绝 | 错符号 `1.9984`、打乱维度 `1.9060` | 均被显式拒绝 |
| `recompute_atol` | `1e-10` | 独立复算固定绝对容差 |
| F32 vs F16 KV 灵敏度（另行报告） | `KL(f16‖f32) = 4.7864e-10`、`KL(f32‖f16) = 4.7835e-10`、`logits_max_abs = 0.002013` | 不计入同路径噪声包络；Top-1 一致（token `5388`），位模式不同；因此正式主格式选定 F16 KV |

## 三例冒烟结果与预算模型校准

预算估算沿用 `overview.md` 5.2 节的 4B 二次预填充拟合公式（`F(n) = 0.4297272135416667·n + 0.00021813456217447902·n²`）加问题/生成增量步。三例实际耗时均低于估算（表内预估与实测均取 `status.json` `budget`，括号内为 `paired.csv` 纯测量 `elapsed_s`，差值约 `1.5 s` 为清单与写盘开销）。

| 样本 ID | 模式 | 预估（s） | 实测（s） | 相对预估 | `G` | `I` | 与 R1-1B 正式产物核对 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| `dist-t00-RETRACT-d0` | `probe` | 820.38 | 798.24（796.77） | −2.7% | `0` | `0` | 首步 logits 逐位一致 |
| `m04-RETRACT-dx64-p128` | `probe` | 1,500.49 | 1,432.63（1,431.17） | −4.5% | `−0.027802` | `−0.074075` | 首步 logits 逐位一致 |
| `bh00-en_to_zh-d256` | `generate` | 796.03 | 697.60（696.14） | −12.4% | `+1.148356` | `+1.093818` | 首步 logits 与生成 Token 均一致 |

三例均写入 4 组记录、1 行配对、792 行状态（768 GDN + 24 Conv）与 4 份 logits 文件。

## 补丁预检与流程差异说明

评审 `20261216T181116Z` 后，合入针对 `cases.go`、`verify.go`、`replay.go` 与真实冻结输入单测（`TestRealFrozenExploreFilesAndR1BSelection`）的修补，形成最终提交 `970a9fa`（`NOA_R1_SOURCE_SHA256 = 02807bc7746ccc8df47ca9c0247f8d330294a62da217e6cee6dbaa4c18aba436`）。随后运行 `20261216T194740Z-p13-preflight`（`exit_code=0`）：

- 使用新编译的 `r1lab` 复验 `20261216T181116Z` 的旧自检夹具与三例冒烟：`old-fixture-f16/f32` 均 `pass`（86 项，`mismatches=0`），`old-smoke-{zero,b2,behavior}` 均 `pass`（92 项，`mismatches=0`）。
- 两项篡改负例 `old-fixture-tampered-result.json` 与 `old-smoke-as-fixture-result.json` 均返回 `status=invalid`、`mismatches=4`、退出码 `4`。
- **流程差异**：因源码摘要变更，后续 [R1-1B 正式运行](phase-1b.md) 在测量前以 `02807bc7...` 重新跑完了 F16 与 F32 两套自检（未复用旧 `thresholds.json`），没有单独再跑三例冒烟。鉴于 R1-1B 正式产物中对应三例的首步 logits 与生成 Token 与 `20261216T181116Z` 逐位一致，且补齐了 `verify-run-distance` 的 1 例模型重放，独立验收判定无需补跑。
