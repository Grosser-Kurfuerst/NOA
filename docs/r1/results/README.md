# R1 正式实验结果

**R1-1A、R1-1B 与 R1-2A 已完成独立验收，下一步进入 R1-2B（35B 量化 17 例正式四组）。** 截至 2026-12-17，纯 Go CPU 实验平台（`research/r1/`）与离线评估程序（`research/r1_eval/`）已完成 `Qwen3.5-4B Q4_K_M` 的十项自检、三例冒烟与 17 例正式靶向复核，并完成 `Qwen3.6-35B-A3B UD-IQ2_XXS` 的只读摸底、吞吐拟合、精确 `A` 探针与 `selfcheck-f16`。`yuuka` 与 `research/noa_r0/` 均保持零改动；R0-C 的 6 个留出任务（`c/holdout.jsonl`）保持零读取、零预测。

本轮运行在 AI 容器的 AMD Ryzen AI MAX+ 395 CPU（`go1.27.4`、`GOMAXPROCS=32`、`yuuka@8d76d5e2`）上，主格式为 F16 KV、`seed=42`、`max_new_tokens=32`、`share_prefix=false`。正式 17 例总耗时 `28,191 s`（7 小时 49 分 51 秒，含两套自检与五批独立复验），余预算 `7,809 s`。所有正式结论均以只读评估目录 `eval-v6/`（`schema_version=r1-1b-eval-v2`）为准；此前迭代产生的 `eval/` 至 `eval-v5/` 保留在 AI 容器中作为不可变历史，不作为归档口径。

## 分阶段记录

- [R1-1A 平台自检与冒烟](phase-1a.md) — 记录十项数值自检、三例冒烟计时与校验、补丁回归预检及与正式运行的逐位一致核对。
- [R1-1B 4B 量化靶向复核](phase-1b.md) — 记录 17 例四组实测、完整答案与错误率效应、GDN 头号映射双口径对照及独立验收边界。
- [R1-2A 35B 量化只读摸底](phase-2a.md) — 记录 35B `UD-IQ2_XXS` 分词校验、CPU 吞吐拟合与外推、Behavior 6 例精确 `A`、`selfcheck-f16` 及 F32/F16 灵敏度发现。

## 核心结论摘要

- **实验平台可信**：F16 与 F32 两套十项自检均 10/10 通过；同路径复跑噪声包络均为 `0`；F32 与 F16 KV 灵敏度为单向 `KL ≈ 4.79 × 10⁻¹⁰`、Top-1 一致（token `5388`）。独立 Python/NumPy 复算全部 17 例标量的最大绝对误差为 `2.6934 × 10⁻¹³`（低于 `1e-10`）。
- **Behavior 联合失效在量化 4B 上完整复现**：6 例（3 双向对）中，精确重算 `A` 与仅循环状态偏差 `C` 均为 `6/6`（3/3 双向正确），仅 KV 偏差 `B` 为 `5/6`（2/3），直接复用 `D` 仅为 `2/6`（0/3）。按错误率计算的交互项 `I = +0.50`（95% CI `0–1`），`D→C` 挽回 `G = +0.6667`（95% CI `0.5–1`）。
- **单通道修复风险出现首例完整答案反例**：真实轨迹 EVICT 样本 `c-285531f1a59bcb6d` 中，`C` 的首步 KL 比 `D` 低约 79.5%（`0.0527791` 对 `0.257673`），但 `D` 答对而 `C` 漏掉前缀答错。首步探测中的单通道负收益（`G < 0`）仅在 `m04-RETRACT-dx64-p128`（`−0.0278024`）与 `dist-t00-EVICT-d64`（`−0.000117829`）保留。
- **高持久 GDN 层头在跨运行时头号对齐后高度复现**：`yuuka` 与 HF 对 GDN 32 个时间步头采用不同的 `(group, repeat)` 交织顺序。按双射映射对齐后，守卫样本 `dist-t00-RETRACT-d1024`（768 头）的 `corr_den` 从 `0.434525` 升至 `0.999794`。R1 的 17 个高持久头（≥ 10/13 条件）全部落在 R0 Behavior 并集内（`17/17`）；R0 D0 严格高排名口径（22 头）中有 `21/22` 在 R1 曾入选。
- **4B 阶段性判断与方法论约束**：4B 靶向复核未出现推翻路线的反常，作为阶段性证据支持维持现有研究主线并进入 `R1-2A`（正式裁决留待 `R1-4`）。Behavior 上全量精确 KV 的 `C` 组达 `6/6`（C 组 2 例中为 `1/2`），支持 `Phase 3A-1` 优先测无转移矩阵接缝 KV，但须以完整回答质量为主判据、不硬编码删除长度阈值、继续暂缓按头修复；因 F32/F16 灵敏度极低，不再补跑 4B F32 敏感性批。
- **35B `UD-IQ2_XXS` 摸底通过（R1-2A）**：587 例 / 2,348 段分词全一致，`p128/p512` 预填充仅比 4B 慢 `35%–46%`（`p512` 峰值 RSS 约 `6.60 GiB`），Behavior 精确 `A` **6/6、3/3 双向全对**，`selfcheck-f16` **10/10 全通过**（同路径噪声包络 `0/0`、32 vs 1 线程逐位一致）。但 35B `#9(c)` F32 vs F16 KV 灵敏度升至 `KL ≈ 5.35 × 10⁻⁵`（`logits_max_abs = 0.813`，约 4B 的 `1.12 × 10⁵` 倍），R1-2B 须标为格式敏感性参考、不把 `run-distance` 的 `10⁻⁵` 量级差异当作稳定效应。

上述结果仅针对 17 例定向复核样本，不能用于估计总体失效率。与 [R0 4B BF16](../../r0/results/README.md) 的差异同时包含权重精度、运行时实现与 KV 格式变化，不归因于单一因素。

## 复核入口与版本核对

在 AI 容器的 `~/noa-research/r1-runs/` 下保存原始运行产物、模型权重引用、独立复验与离线评估目录。R0 冻结源数据位于同目录下的 `runs/20261215T060127Z/`。

| 阶段 / 目录 | NOA 提交 | 源码摘要（`NOA_R1_SOURCE_SHA256`） | 说明 |
| --- | --- | --- | --- |
| R1-1A · `20261216T181116Z` | 补丁前快照（`research/r1/`） | `c4b9edc5af9a33eb199c3992832ee62635493e7332e95c469d93a58bf698613e` | 两套十项自检 + 三例冒烟 + 独立 verify |
| R1-1A 补丁预检 · `20261216T194740Z-p13-preflight` | `28bba3c..970a9fa`（7 个提交） | `02807bc7746ccc8df47ca9c0247f8d330294a62da217e6cee6dbaa4c18aba436` | 修补校验与用例读取后复验旧产物及篡改负例 |
| R1-1B 测量 · `20261216T201223Z` | `970a9fa` | `02807bc7746ccc8df47ca9c0247f8d330294a62da217e6cee6dbaa4c18aba436` | 重跑两套自检 + 5 批 17 例 + 独立 verify |
| R1-1B 评估 · `20261216T201223Z/eval-v6` | `7cd4bed..f4918ed`（13 个提交） | 评估器 `5c7a209368ce0952de689a7268e5fa701809b750a615f9a8c53675b433f60db3` | 权威离线评估产物，含现场 `r1lab verify` |
| R1-2A 摸底 · `r1-2a-20261217T083221Z` | `f50e004`（零改动） | `02807bc7746ccc8df47ca9c0247f8d330294a62da217e6cee6dbaa4c18aba436` | 35B 分词、测速拟合、精确 `A` 探针与 `selfcheck-f16`（复用 R1-1B `r1lab`） |

固定外部依赖：

- `yuuka` 提交：`8d76d5e236da3934d12b7eb197acf0868c4eacf4`（工作区干净）。
- 权重 `/data/models/qwen3.5/Qwen3.5-4B-Q4_K_M.gguf`（`2,740,937,888 B`），SHA-256 `00fe7986ff5f6b463e62455821146049db6f9313603938a70800d1fb69ef11a4`。
- 权重 `/data/models/qwen3.6/Qwen3.6-35B-A3B-UD-IQ2_XXS.gguf`（`10,756,586,464 B`），SHA-256 `2e8f5f705355c56311432d0a8a5d14a696dbb7e4b197d05c75ba805fc1857bef`。
- `eval-v6` 现场复验二进制 `r1lab` SHA-256：`fee942769d4dd1203d70cc3ea7807d1a2281ce82f263309e30f8500b9b91d7fc`。
- 复用的 R0 冻结评分器：`noa_r0/score.py` = `3ea38c4bce7213e652b642d059ef71c1679ae7ed097a02a762d4e6c4649d1194`、`noa_r0/supplement.py` = `6e0943d9401e3a37bcf4109a0d7cf7e0a1f9b83c0f3f72c03d9ae3a831cc4176`。

在 AI 容器内执行以下只读命令核对 R1-1A 与补丁预检产物：

```bash
cd "$HOME/noa-research/r1-runs" || exit 1
sha256sum -c <<'SHA256'
c4b9edc5af9a33eb199c3992832ee62635493e7332e95c469d93a58bf698613e  20261216T181116Z/source-sha256.txt
96c76447b1ed56c579e64f4a8ea6833439b16694a2504a2058232438a9b23122  20261216T181116Z/selfcheck-f16/status.json
d794c486d6b4d4af5c17ce5434bf7db6ded59dadcdb02c57f89a52151704744b  20261216T181116Z/selfcheck-f16/thresholds.json
a224fbe0a27c72b5ad736d20d778bb40a7a09e06a5448544b5b14f88e407b007  20261216T181116Z/selfcheck-f32/status.json
9f16bb0ba98d4241ef3cc46a72b8ecff66a86416d594ae6ad9e9bf3211d90cb6  20261216T181116Z/selfcheck-f32/thresholds.json
92f813b959cf3cd2591a0837fcefa050e7af364cf321cdbb8e4e7bf420b07b70  20261216T181116Z/smoke-zero/status.json
3bab1d7cd653eb58361ae876c64810e34bddb66f6a861cd149cdbab6572b23af  20261216T181116Z/smoke-b2/status.json
a1e5f0204d72b963e72e6bb6b2d7c3d1e07428fa488eeb82be3bed1e29e69a5f  20261216T181116Z/smoke-behavior/status.json
9ebbe598603517d1e0a57e14f262540ea4204e6da409a028330f34c925e2b804  20261216T181116Z/verify-smoke-zero.json
5dfc726f231fd4e44d2b7e92f1754323e1379bfb517ae559127e43e70e27df8b  20261216T181116Z/verify-smoke-b2.json
62c4b96b6686bde0da054bfa1c2cb4dca646d45c19513145b18193ecc5a6a9bf  20261216T181116Z/verify-smoke-behavior.json
02807bc7746ccc8df47ca9c0247f8d330294a62da217e6cee6dbaa4c18aba436  20261216T194740Z-p13-preflight/source-sha256.txt
aa93d5c1fd7aeb92f4a43d1e9269a0658ed0228bd172676c0a3f5bbb065f91d9  20261216T194740Z-p13-preflight/old-fixture-f16.json
87a5275e0b742c310d5104df2231358be5f446b0a8de3b4f74a78b99d895d930  20261216T194740Z-p13-preflight/old-fixture-f32.json
93c665355f2110f55cbe09fb96193768e32c115775e8e28fa64a2c8b630c9349  20261216T194740Z-p13-preflight/old-fixture-tampered-result.json
63137b590c8770ee7805b84b2ff097a89ef5e625acd578057cb535f7b656658a  20261216T194740Z-p13-preflight/old-smoke-as-fixture-result.json
097b8fd27cdb7f4b2f89f4d2b14e7325c6f3b5191cdbcd74b8586842a8249010  20261216T194740Z-p13-preflight/old-smoke-zero.json
SHA256
```

在 AI 容器内执行以下只读命令核对 R1-1B 正式测量与 `eval-v6/` 权威评估产物：

```bash
cd "$HOME/noa-research/r1-runs/20261216T201223Z" || exit 1
sha256sum -c <<'SHA256'
02807bc7746ccc8df47ca9c0247f8d330294a62da217e6cee6dbaa4c18aba436  source-sha256.txt
510f2045eb9d8217330ffa0d161e237f6ca2c9be5340ca6881e903bdb5c77edf  r1-1b-frozen-plan.json
93afbb2ed7bd41068e232ecc834223eb4588913b279e2ffc3ba7107fba963234  selfcheck-f16/status.json
0808489ba02bce7cbc90e2ed959d1433ba054db5e75094ae02c7ac65a6cca8b4  selfcheck-f16/thresholds.json
1a9a4af83bf8b1d063e8faac61151c3277ceb4a734057ef090e102571724793f  selfcheck-f32/status.json
7074ccb8e63c6752ec0b013e3973ac1197fea35f5aae260255e77d96b5538a19  selfcheck-f32/thresholds.json
998a139b8d2cec4348f15d04ad052000c4ce3566840c89d8eecd9d1cf61fce69  run-matrix/status.json
2997990c4b065e307a4af9f58df437d84a7cab6bae64ef1c7ffb629739f80f77  run-distance/status.json
10cd75261aa275b886e2372c12d6095444ff92659680d57e03fcfc6e0f8b691c  run-position/status.json
8b7fb79d44642b4d55f212ee0efb416766b312ef0db3999ebe3c0ad42855a21b  run-behavior/status.json
997550ebd968af6d8ce0443963103d9ae3c35d72724de44d522fc5715afd3287  run-c/status.json
c73474534967b6b823c1491cff5da493c31f4ba47bbfe36ae410236b07cd6305  verify-run-matrix.json
15b6d85ebe80c1fb95c66f34b15aa0caf34401c28505cd2976bf3653db9dcf53  verify-run-distance.json
f752dde4131c7b0389ce7fc758671d11a7c5cc18dce295f2c479c0dc2f07452c  verify-run-position.json
d95a87dd71f4d2e2108ce818d4d244e6a880639e4f3cfe8d43b33e64f782d6b1  verify-run-behavior.json
821e5d9acb9923e69714385a51c3f464e285c3e0cc5bf806bef7034545d6a5c3  verify-run-c.json
f048fd5b30638e42fff11e0daffd1eb43d4699ba73461cbf5b35c395a6727664  eval-v6/status.json
56e848d11c42a663ec8ec8ce20dcbe7bc3fc3dda3270c1a09c6c7ad7e3e9b6fc  eval-v6/eval_manifest.json
d79f2f44459b1340b187767464e1b475674b8cb98555283224ec84c6b035c705  eval-v6/eval_report.md
9288f209e14de0b1721c8e60c0bcadd8553563e2b0b6f4db3c515bc459ca77e3  eval-v6/scored_groups.jsonl
33a2ea7acfb00903d4faf323f5bd2af216fa22648338eb7e8e0e8913187a0365  eval-v6/scored_paired.csv
0ee2ea81b8b0f3d06f6b7c6a4181c1d5aeb48f0866edafe51c1696eea1b5294b  eval-v6/state_heads.csv
c7abac4020be2cebf883f26cbb654b2d9ef1f089dcba41f9ecb9d1d24860608c  eval-v6/summary_metrics.json
SHA256
```

在 AI 容器内执行以下只读命令核对 R1-2A 摸底产物：

```bash
cd "$HOME/noa-research/r1-runs" || exit 1
sha256sum -c <<'SHA256'
f8819f78646f11d420c4221ddc7bd44c5bc24a5f8caaee47ed73f09152c3b7b9  r1-2a-20261217T083221Z/inspect-35b.json
f763487ee446114d98b13cd6cfecd94d1103a5ee86b03e8386b967bacb4be352  r1-2a-20261217T083221Z/probe/logs/tokenizer-check.json
73970870d2393abc30e8834830986ae36f97f6d4d7c120b7be5b83c306e1be0d  r1-2a-20261217T083221Z/probe/logs/fixturecheck.log
382c66bbc04df4bf12b4449bd61ddfa014bd70072c0cbd9d4ac7289e58ba4197  r1-2a-20261217T083221Z/step2/p32/result.json
ee2cc15f3380fbf2e48a19e9d4c5e6a452b6da1e4b3357b143313cf00bef26be  r1-2a-20261217T083221Z/step2/p128/result.json
2f0672b378d83b820fbe85d5e9e03e6daf17cb61a7f6b1644bc4d9c605cdd3a0  r1-2a-20261217T083221Z/step2/p512/result.json
213f2b6cc18addf2c405a95e6189b4e5d4922a4851d8fc7f5544722ca5bce397  r1-2a-20261217T083221Z/step2/estimates.json
edbb79010a58fdca7d7d2fb88f9d6dcd12fdaeb283d6e7927a3bda8596e15298  r1-2a-20261217T083221Z/step3/probe_a_results.jsonl
a89e42e5c5b282de8003488b1f71e35e84e8547c7fde23c8a72b6e2c9928ce80  r1-2a-20261217T083221Z/step3/scores.jsonl
7d04f9b74c7add0dec9628f8b23639d2a1f4450e1971dd10d393a32629576613  r1-2a-20261217T083221Z/step3/scores_summary.json
e8aff78b352e7888b12771473ceb9415578941991eadb4a96f7b0476efc1d695  r1-2a-20261217T083221Z/selfcheck-f16/status.json
c7cf646c5143ca6033c51462c4ed5e622f4244dc9ef579c60fed859afe1c7a72  r1-2a-20261217T083221Z/selfcheck-f16/manifest.json
0496e5015f90a94f7ed4b01990f9a1b54b0ef0b5ec34c3f8a6ebdf3aaa0a30c7  r1-2a-20261217T083221Z/selfcheck-f16/thresholds.json
3049900c89f162903df59a745389786078c19671734b7713fb78679b3b63dbab  r1-2a-20261217T083221Z/selfcheck-f16/verify-fixture.json
SHA256
```

各批次其余原始文件（`manifest.json`、`groups.jsonl`、`paired.csv`、`states.csv`、`logits/*.f32`）的 SHA-256 链分别记录在对应 `status.json` 与 `eval-v6/eval_manifest.json` 中。

后续安排见 [R1 总体方案](../overview.md)，实验平台规格见 [R1-1A 实现规格](../phase-1a.md)，组别与指标定义沿用 [R0 结果说明](../../r0/results/README.md)。
