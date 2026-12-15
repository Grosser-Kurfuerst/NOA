# R0-B 修复与验收记录

**2026-12-15**　两项 P2 均已修复。源码版本 `aba2680` 已在 AI 容器通过真实模型 A、B1 复验。后续 B2、B3 沿用 **`RUN_ID=20261215T060127Z`**。本次仅用合成推理结果验证 B2、B3 的程序和交接，未运行正式批次。旧版 `f24a7fc` 的运行 `20261215T041635Z` 保留作对照。

B1 会核对 `measure.py` 的哈希，A、B1 还须属于同一轮运行。因此本次在新目录重新执行 A、B1，保留旧目录的源码哈希与噪声记录。校验见 [research/noa_r0/measure.py:184](../../research/noa_r0/measure.py#L184) 和 [research/noa_r0/measure.py:340](../../research/noa_r0/measure.py#L340)。

## P2-1　B2 报告单列平局

旧版用总数减去 `B>C` 的数量计算 `C>B`。每种语义的 180 例全部平局时，`report.md` 却各记了 180 例 `C>B`。原始 KL 和 CSV 中的严格比较计数不受影响。

**修复 `d6ea309`**　Markdown 和 CSV 共用 [research/noa_r0/measure.py:1485](../../research/noa_r0/measure.py#L1485) 的计数逻辑，直接比较未舍入的 KL。CSV 新增 `b_eq_c_count`。按语义从 `b/matrix/paired.csv` 复算 `B>C`、`C>B`、`B=C` 后，三项应与两份汇总一致，每种语义合计 180。

回归测试覆盖全平局与三种结果混合的样本，见 [research/tests/test_b.py:1344](../../research/tests/test_b.py#L1344)。

## P2-2　B3 校验正式批次规模

旧版按传入的任务数和距离档数推算预期行数。使用 `--per-kind 1 --distances 0` 时，仅 2 例、8 条组记录、1,584 条状态记录也返回了 `pass`。

**修复 `aba2680`**　[research/noa_r0/measure.py:2216](../../research/noa_r0/measure.py#L2216) 在加载模型和写入结果前检查任务数和距离集合。[research/noa_r0/measure.py:1786](../../research/noa_r0/measure.py#L1786) 独立核对实际任务、语义、距离及各案例的四组记录。正式参数见 [R0-B 正式命令](phase-b.md#3-分三批运行)。

| 文件 | 正式批次要求 |
| --- | --- |
| `cases.jsonl` | 100 个唯一案例。EVICT、RETRACT 各覆盖五档距离，每档均为同一批前 10 个基础任务。 |
| `groups.jsonl`、`paired.csv` | 400 条组记录、100 行配对。每个案例各有 A/B/C/D 一条及配对一行。 |
| `states.csv` | 79,200 条。每例含 24 层 × 32 头 GDN 和 24 层 Conv，主键唯一。 |

回归测试覆盖缩小批次、缺档、重复、替换距离或任务、缺失组记录及完整配置，见 [research/tests/test_b.py:1105](../../research/tests/test_b.py#L1105) 和 [research/tests/test_b.py:1195](../../research/tests/test_b.py#L1195)。

## 复验记录

- **环境**　AI 容器使用 AMD Radeon 8060S（gfx1151）、Qwen3.5-4B BF16、PyTorch 2.10.0+rocm7.1 和 Transformers 5.12.0，seed 为 42。修复后的 A、B 测试共 53 项全部通过。
- **合成回归**　用真实分词器和合成推理结果测试批次写出与交接。B2 两种语义的 Markdown 和 CSV 均为 0 例 `B>C`、0 例 `C>B`、180 例平局。B3 完整配置产生 100 例、400 条组记录、79,200 条状态记录。缩小至 2 例或将 4096 替换为 2048 时，命令返回非零且未创建输出目录。
- **真实模型 A**　上游复现、快照隔离与 6 个异常用例通过。Tokenwise、Chunked 的恢复误差均为 0，扰动结果与旧运行一致。
- **真实模型 B1**　20 例、80 条组记录、20 行配对。与旧运行逐组比较，KL 最大差异为 0，首选 Token 全部一致。`summary.csv` 仅新增平局列。样本、配对表、两份逐头原始记录和 `noise.json` 的 SHA-256 均与旧运行一致。独立复算得到 `τKL = 0.002371016424149275`，768 个 `τH` 全部与冻结值一致。
- **运行记录**　新运行的 `logs/` 下保留 `tests.log`、`check-audit.log`、`smoke-audit.log` 和 `synthetic-from-b1.log`。交接校验通过，旧运行的 26 个文件及其哈希均未改变。
