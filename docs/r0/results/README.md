# R0 正式实验结果

截至 2026-12-16，运行 `20261215T060127Z` 的 A、B1–B3、C 和 D0 均已通过独立验收。**本轮跳过 D1–D3。** 在 Qwen3.5-4B BF16 的 24 个真实轨迹探测题中，精确重算答对 18 题，直接复用保住其中 16 题。恢复完整 KV 能挽回另外两题，但现有数据还不足以选定低成本的局部修复方法。

## 分阶段记录

- [R0-A 环境与复现](phase-a.md) — 记录上游复现、带 KV 的状态恢复、隔离检查和分段计时。
- [R0-B 受控删除](phase-b.md) — 记录噪声标定、双通道归因、恢复方向反转及五档距离扫描。
- [R0-C 真实轨迹](phase-c.md) — 记录完整答案保持率、两例失效、加性诊断和探索集的代表性限制。
- [R0-D0 原型裁决](phase-d0.md) — 记录两条候选的逐项淘汰依据、独立复算和自动校验缺口。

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

## 复核入口

在 AI 容器的 `~/noa-research/` 下，`$RUN` 指向 `runs/20261215T060127Z`。各页产物路径均相对该目录。原始表、轨迹、权重和日志保留在容器。阶段代码版本按各自冻结的 `source_sha256` 与 Git 文件内容核对。

| 阶段 | NOA 提交 | 运行记录 | 核对范围 |
| --- | --- | --- | --- |
| A、B1–B3 | `aba2680` | `a/manifest.json`、`b/{smoke,matrix,distance}/status.json` | 每份清单 14 个文件 |
| C | `0679823` | `c/manifest.json`、`c/status.json` | 各 14 个文件，另存于 `c-revisions/source-before-d0/` |
| D0 | `59300ff` | `d/status.json`、`d/decision.json` | 22 个文件，含测试 |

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
SHA256
```

本次归档时 `report.md` 共 176,246 字节，SHA-256 为 `158cd1b5d5863836b884a5537258469b8ef46efa12ca9ab4ad42f4b46ebbc273`。后续追加新批次会改变整份报告的摘要。D0 记录的输入摘要对应追加 D0 章节前的版本，核对方式见[裁决记录](phase-d0.md)。

后续安排见[总体方案](../overview.md)和[两项补充实验](../supplement.md)。本目录仅收录已核验的结果。
