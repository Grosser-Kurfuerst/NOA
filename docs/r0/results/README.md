# R0 正式实验结果

**R0 已完成独立验收，下一步交给 R1 复核。** 截至 2026-12-16，运行 `20261215T060127Z` 已完成 A、B1–B3、C、D0、Position 和 Behavior。D0 裁决为 `skipped`，未运行 D1–D3。两项补充实验独立归档，不改变 D0 票数。

本轮使用 Qwen3.5-4B BF16、Radeon 8060S、seed 42。真实轨迹中，直接复用保住精确重算答对的 18 题中的 16 题。行为约束题中，直接复用有 23/48 例遵守新规则，但 24 对中无一对能双向答对。两批的任务与评分不同，不能合并估计失效率。

## 分阶段记录

- [R0-A 环境与复现](phase-a.md) — 记录上游复现、带 KV 的状态恢复、隔离检查和分段计时。
- [R0-B 受控删除](phase-b.md) — 记录噪声标定、双通道归因、恢复方向反转及五档距离扫描。
- [R0-C 真实轨迹](phase-c.md) — 记录完整答案保持率、两例失效、加性诊断和探索集的代表性限制。
- [R0-D0 原型裁决](phase-d0.md) — 记录两条候选的逐项淘汰依据、独立复算和自动校验缺口。
- [Position 旧事实位置与删除长度](supplement-position.md) — 记录四格配对、原始长距端点、收益反转及其适用范围。
- [Behavior 双向行为约束撤销](supplement-behavior.md) — 记录规则切换、联合失效、层头排名复现以及日志与预算勘误。

## 如何读这批结果

删除前的历史为前缀 P、待删块 X、后缀 S，删除后只保留 P、S，再输入问题 Q。`EVICT` 删除冗余内容，`RETRACT` 撤销过期事实。**阶段名**用 R0-A 至 R0-D0 表示。**实验组** A/B/C/D 是同一问题的四种状态组合。

| 组 | 注意力 KV | 循环状态（GDN + Conv） | 比较目的 |
| --- | --- | --- | --- |
| A | 精确重算 | 精确重算 | 编辑后参考，模型仍可能答错 |
| B | 删除 X 并修正后缀 Key 的位置 | 精确重算 | 只保留 KV 偏差 |
| C | 精确重算 | 沿用旧状态 | 只保留循环状态偏差 |
| D | 删除 X 并修正后缀 Key 的位置 | 沿用旧状态 | 直接复用 L0 |

- 首步误差 `E_g = KL(p_A ‖ p_g)` 比较读完 Q 后、生成答案前的全词表分布。交互量 `I = E_D − E_B − E_C`，其中 `E_A = 0`。负值只表示联合 KL 小于两个单通道 KL 之和。
- 恢复完整 KV 的变化量 `G = E_D − E_C`。按 B1 冻结的 `τKL = 0.002371016424149275`，`G > τKL` 记改善，`G < −τKL` 记恶化，其余记未超参考。该参考来自数值对照，不能据此判断统计显著性或回答对错。
- B、C 组使用重算得到的精确状态做诊断。局部修复 L1 的计算成本与收益尚未实测。

## R1 优先复核样本

下表列出探索集中的代表样本。用各批次的 `cases.jsonl`（C 用 `explore.jsonl`）和 `paired.csv` 对照输入与结果。花括号内为可替换的 ID 片段。保留同任务的反向、未反转和正常对照，C 的 6 个留出任务仍为零预测，不参与选型。

| 来源 | 样本或配对 | 要核对的现象 |
| --- | --- | --- |
| B2 · `b/matrix/` | `m04-RETRACT-dx{64,256,1024}-p128` | 同一 P、S、Q 下 G 从负转正，分别约为 −0.101、−0.079、+0.046。比较三档 G 和 I。 |
| Position · `supplement/position/` | `pos-t19-p128-{long_near,long_far}`，另取 `pos-t04-p{128,896}` 两组全部五格 | 区分固定长度下移动旧事实的反转、仅加入原端点才出现的反转、五格均恶化。 |
| C · `c/` | `c-b7dbcd97f43c8734`、`c-5ad7f7530a58719f`，对照 `c-b07cd9fcd6459d57` | 复核 D 多出符号或漏前缀的两例，比较 A 正确时的完整答案和明确旧值命中。 |
| Behavior · `supplement/behavior/` | `bh{00,02}-en_to_zh-d{256,2048}`、`bh{01,03}-zh_to_en-d{256,2048}` 与各自反向，另取 `bh08-{number_to_kv,kv_to_number}-d256` | 覆盖仅 D 失败的 10 例及语言反向对照。记录双向均正确、原文相同和旧规则命中，另查题面顺序与默认偏好。 |
| Behavior · 格式对照 | `bh06-{bare_to_json,json_to_bare}-d{256,2048}` | 同一事实检查生成 JSON 与裸字符串的差异，区分额外解释和明确命中旧规则。 |
| B3 与 Behavior · `b/distance/states.csv`、`supplement/behavior/states.csv` | `dist-t{01,00}-RETRACT-d{0,64,1024,4096}`，对照 `bh02-{zh_to_en,en_to_zh}-d2048` | 先核零距离自检，再比较长短距离的输出和排名。按 4B 的零基 `(layer, head)` 对照 `(12, 6)` 和 `(24, 1)`，分别入选 Behavior 的 12/12 和 1/12 个条件。 |

[R1](../overview.md) 在 `yuuka` 纯 Go CPU 上先复核 4B Q4_K_M，再复核量化 35B-A3B。按各模型的分词器重核边界，重标数值参考，使用各自的 A。跨架构只比较可对应的观测，不假定层头编号等价。

## 复核入口

在 AI 容器的 `~/noa-research/` 下，`$RUN` 指向 `runs/20261215T060127Z`。各页产物路径均相对该目录。原始表、轨迹、权重和日志保留在容器。阶段代码版本按各自冻结的 `source_sha256` 与对应 Git 提交或运行快照核对。

| 阶段 | NOA 提交或运行快照 | 运行记录 | 核对范围 |
| --- | --- | --- | --- |
| A、B1–B3 | `aba2680` | `a/manifest.json`、`b/{smoke,matrix,distance}/status.json` | 每份清单 14 个文件 |
| C | `0679823` | `c/manifest.json`、`c/status.json` | 各 14 个文件，另存于 `c-revisions/source-before-d0/` |
| D0 | `59300ff` | `d/status.json`、`d/decision.json` | 22 个文件，含测试 |
| Position | `supplement-revisions/source-at-position-run/` | `supplement/position/{manifest,status}.json` | 24 个文件，运行后报告修正见 Position 结果 |
| Behavior | `4dc1ba3` | `supplement/behavior/{manifest,status}.json` | 25 个文件，另存于 `supplement-revisions/source-at-behavior-run/` |

在容器内可用以下只读命令核对本次归档的关键文件。复跑时按各阶段的实施文档使用独立目录，保留原运行及留出集。

```bash
cd "$HOME/noa-research/runs/20261215T060127Z" || exit 1
sha256sum -c <<'SHA256'
26638c6aee8a1fd8b69d4662c944730eff0dd8f9321b16b8e255ea2b092fbdda  a/manifest.json
de75e6ba0e2f612079737c4d23126762219015c33cecd180d2c660e3152d3893  a/checks.json
da242655f5f086a51d5f08542fac6905f83344bd125e70cd690db99e80ee7acf  b/smoke/noise.json
ad01f07c661ec4576f8de09fb7773155e2f42bd233a805ad8dac15b6d2fba5af  b/matrix/paired.csv
f1af2e3f5a623321bd071ab2364d4416c891f95908e2af3e900e3ccfbbf130ba  b/distance/paired.csv
bc27f0828cf5eb9de6832fb542b129c7f7bedb96174b146ca097bbe5fbfd06c6  b/distance/states.csv
d7c9778f23013ac1e0596df165ebcd6071245eaa4ac0f8af85da857de8259024  c/manifest.json
f21afd2f987886dfeb1f5f27a490422b4da57b9b38164f4f4a78e9b21081aa7e  c/status.json
c7f03de9d5454d90322d3b513640c134283b8f3bce0eed2a8fb08222c985f707  c/paired.csv
b06c0b10fe69c1648c24feef757d7ba9de992bb234f79b1e7797e409ea2aece2  c/metrics.csv
1bf9574857347919f51b8037909c4aeb106d7e4bcab2ce17387b6665adc7fd90  d/decision.json
8f6aab83d5e42df077d86beeb316701ce982c2d2618551054f273111521d1771  d/status.json
c34fe15baf0a0fe7e3361794ecafbec6446a9c374728c34c8a5317f1c1b6aab8  supplement-revisions/source-at-position-run/SHA256SUMS
3294b8dfa8d1de0979c1fdafc04d1b33b21f38e47fddf2db0975c48245f86d3a  supplement/position/status.json
40cb63ec6c235156ceacddc817a4b15453a368f5c355e2aadcf3b29ab07fc6dd  supplement-revisions/source-at-behavior-run/SHA256SUMS
7c0bda02998b98060cfb451192c5fd65608242782b774945e8efcf7ca3503afb  supplement/behavior/status.json
e3b9042c33f5dc7966810e261924f46e4d5c5199c114cd090fabb7e853233e63  logs/behavior-formal-verification.log
SHA256
```

两批补充实验各自的 `status.json` 在 `artifacts` 中列出其他文件的 SHA-256。Position 正式测量使用归档快照，不能用后续报告修正版本代替。运行报告只追加，按字节前缀核对各时点，例如在运行目录执行 `head -c 237442 report.md | sha256sum`。

| 报告时点 | 字节数 | SHA-256 |
| --- | ---: | --- |
| D0 归档后 | 176246 | `158cd1b5d5863836b884a5537258469b8ef46efa12ca9ab4ad42f4b46ebbc273` |
| Position 验收后 | 198877 | `7039986bc46c453104889284a0b97ce59985705706d12f285fb85ab8a60b26c8` |
| Behavior 复算后、独立验收前 | 234756 | `f029106987cf6f8165f778959b5ae5f03558e8d35fc78beb6736a3db6827b090` |
| Behavior 验收及勘误后 | 237442 | `265d2bb2719f47e85151b9559e335882dc1f76600958e4c5397b1cc8a528719c` |

后续安排见[总体方案](../overview.md)，实验定义见[两项补充实验](../supplement.md)。D0 输入摘要的核对方式见[裁决记录](phase-d0.md)。
