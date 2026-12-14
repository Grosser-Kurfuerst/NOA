# R0-B 双通道误差与局部性

对应 R0-2、R0-3、R0-4。依赖 [R0-A](phase-a.md) 的 `a/status.json=pass`、同一模型和 `tokenwise` 路径。用一套实验程序判断删除后哪个通道带来误差、误差随距离怎样变化，以及偏差是否集中在部分 GDN 头。预计 3–5 天、约 200–500 行自研 Python。这里只筛选线索，真实轨迹与干预留到后续阶段。

## 1. 文件与输入约定

在 AI 容器 `~/noa-research` 内继续使用 A 的虚拟环境与 `$RUN`。在 `__main__.py` 增加 `matrix` 和 `distance` 子命令。输出分别放在 `b/smoke/`、`b/matrix/`、`b/distance/`。每次先核对 A 的配置、版本、feed 和状态，输入不匹配立即中止。

| 新增文件 | 最小职责 |
| --- | --- |
| `noa_r0/cases.py` | 生成受控样本，验证整串分词与删除边界，保存可回放的 JSONL。C 复用同一校验器。 |
| `noa_r0/edit.py` | 实现 `drop_kv(old, start, end)` 和原生旋转对照。只返回新的 KV 通道，不修改原快照。 |
| `noa_r0/measure.py` | 实现 `run_case(case)`、四组配对比较、逐头归约与结果写出。复用 A 的 prefill、snapshot、restore、probe。 |
| `tests/test_b.py` | 小张量、边界、异常、已知指标和分组测试。实际模型验收通过 smoke 命令完成。 |

**统一样本格式**　每行包含 `task_id, case_id, split, kind, prefix_ids, removed_ids, suffix_ids, query_ids, gold, stale, source`。四段为一维整数数组，分别记作 P、X、S、Q。按原始历史的零基半开区间删除 `[len(P), len(P)+len(X))`，记录实际删除长度 Δ 和后缀距离 d。gold 是可判分的字符串，stale 是被撤销值，EVICT 设为 null。source 记录模板版本、种子或轨迹引用。B 均标为 explore，每个 case_id 唯一，同一任务变体共用 task_id。

### 构造可复现的配对样本

1. 用固定种子 42 生成 20 个基础任务，轮换端口、测试结果、配置值等问题和答案，记录具体取值。P 给出权威当前值，X 为重复当前值（EVICT）或过期日志中的不同值（RETRACT），Q 只问当前值。S 用与答案无关的固定工具日志。不要让题干暗示某一种删除。
2. 每个基础任务各生成 `2 种语义 × 3 种 Δ（64/256/1024）× 3 种位置`。建议固定编辑后历史共 1024 Token，P 长 128、512、896，S 补齐余额。因而每一对语义的 P、S、Q 相同，X 等长且只替换待测事实。20 × 18 = 360 个四组样本。报告实际 P、Δ、d，位置变化也会改变 d，不能据此单独归因于位置。
3. 用一次用户轮模板，关闭思考，包含生成前缀。把模板头算入 P，问题和模板尾算入 Q。原始与编辑后文本分别整串渲染、`add_special_tokens=False` 编码。用换行分隔完整记录，用可重复的中性文本补齐长度，通过整串 Token 的边界验证后再切片。必须同时满足 `old_ids=P+X+S+Q` 和 `edited_ids=P+S+Q`。不满足时更换分隔符或填充并重建，禁止静默截断事实、拼接不一致的分词或跳过缺失单元。
4. 先固化 `cases.jsonl` 及 SHA-256。矩阵中的 20 例冒烟覆盖全部 18 种组合、另取两例不同任务，正式矩阵不重复计数。距离扫描只取每类 10 个相同基础任务，保留完整原始与编辑后分词校验。

## 2. 实现 Δ-RoPE 和四组执行器

### 2.1 删除 KV 并对齐位置

每个完整注意力层的 K/V 形状为 `[1, kv_heads, T, head_dim]`。检查同一 T、`0 ≤ start ≤ end ≤ T`。沿倒数第二维保留前缀和后缀。V 只拼接，K 的前缀不动。对原位置 p 的后缀 K 补旋转 `−Δ`，目标位置为 `p−Δ`。Δ=0 时直接复制，空后缀跳过旋转。越界或层缺失即拒绝。

目标模型仅跑纯文本，各位置轴相同。按[原生实现](https://github.com/huggingface/transformers/blob/v5.12.0/src/transformers/models/qwen3_5/modeling_qwen3_5.py#L570-L605)读取文本 rotary embedding 的 inv_freq。确认默认 RoPE、head_dim=256、旋转维度 64。将前 64 维分成两个连续 32 维向量 x、y，以 FP32 计算 `θ=−Δ×inv_freq`，输出 `(x cosθ−y sinθ, y cosθ+x sinθ)`，再转回原 dtype。后 192 维逐位复制。配置或布局不符时拒绝沿用该实现。

**参考自检**　取固定种子、分量在 [−1,1] 的未旋转 Key。在多个位置（含边界、短距和 4096）和三档 Δ 上令 p≥Δ，调用模型自己的 `Qwen3_5TextRotaryEmbedding` 与 `apply_rotary_pos_emb` 分别得到 R(p)K 和 R(p−Δ)K。比较生产补旋转作用于前者与后者的最大绝对差。首轮 FP32 上限定为 0.002，BF16 上限为 0.03，记录两种误差；后者模拟原生 BF16 缓存。空删除、非旋转维、前缀与 V 必须完全相同。故意反转符号应使非零删除测试失败。不能把整段重算所得后缀 K 当作旋转参考，因为它的隐藏态也可能变化。

### 2.2 按同一问题重放

每例通常只需两次历史预填充。表中 X 表示删除块，D 表示直接复用基线，后文“阶段 D”指可选修复实验。

```text
old   = snapshot(prefill(P + X + S))
exact = snapshot(prefill(P + S))
drop  = drop_kv(old, len(P), len(P)+len(X))
A = restore(exact, exact)    B = restore(drop,  exact)
C = restore(exact, old)      D = restore(drop,  old)
```

- 先计算本例需要的层头统计，再逐组恢复、调用 `probe(live, Q, "tokenwise")`、释放临时缓存。保留 A 的 FP32 logits 用于比对。禁止用另一组续写后的缓存或历史的最后一个 logit。
- 四组 KV 长度必须等于 `len(P)+d`。首个问题位置即该长度，随后每步加一。让已验证的文本模型按缓存长度推导位置，核对实际输入和续写后缓存长度。循环通道始终成对恢复 GDN 和 Conv。禁止把旧历史长度作为位置。
- 冒烟时交换执行顺序重跑。相同组输出须在 A 的恢复误差上限内，源快照不得变化。遇到非有限值、缺层或缺组，保存 case_id 和错误并将本批标为 invalid，修复后重跑。

## 3. 分三批运行

```bash
cd "$HOME/noa-research"
source .venv/bin/activate
: "${RUN:?请恢复阶段 A 的绝对运行目录}"
python -m unittest tests.test_a tests.test_b -v
python -m noa_r0 matrix --run "$RUN" --mode smoke --seed 42
```

**B1 · 正确性门槛**　20 例应有 80 条唯一组记录。另跑独立的空删除和零距离对照，不混入 20 例。空删除四组一致。零距离时 A≈B、C≈D，两项自检均按最大绝对 logit 差不超过 `1e-4` 验收。重估机时，超过 A 的剩余预算则停止放量并记录转 R1 的原因。

**零距离与其他四档必须共用相同的预填充方式。** 五档主实验都按 2.2 分别整段计算 old 和 exact，不单独切换零距离路径。若零距离超差，将本批标为 invalid，并额外从同一 P 活缓存分叉，逐 Token 续写 X 得 old，保留未续写副本作 exact，排查不同输入长度引入的数值差。诊断结果另存，不混入主曲线或层头排名。即使诊断通过也不能替换失败点。若需改变预填充分块，先复核 A 自检和机时，再以同一策略重跑全部受影响的批次。

```bash
python -m noa_r0 matrix --run "$RUN" --mode full --seed 42
python -m noa_r0 distance --run "$RUN" --per-kind 10 --distances 0 64 256 1024 4096 --seed 42
```

**B2 · 双通道归因**　仅接受 B1 通过。运行 360 例并检查每个分层单元 20 例、每例四组，共 1440 条记录。以相同任务配对比较编辑类型，同时列出每项的样本数、中位数、均值及反转样本。缺少稳定差异也如实报告。

**B3 · 距离与层头**　仅接受 B2 完整结果。固定前 10 个任务的 P 长 512、Δ=256，按相同中性文本前 d 个 Token 生成五档 S。每档重新构造符合整串分词约束的历史，保持 P、X、Q、答案不变。每个距离独立计算 A。共 100 例、400 条组记录。不得按误差大小挑样本，不能把 360 例全部乘五。

每例在输入问题前，从 old 与 exact 的同层 GDN 状态读取 `[batch, value_heads, key_dim, value_dim]`，运行时确认 24 层、32 个 Value 头。以 FP32 对每头计算 `||old−exact||F / max(||exact||F, 1e−8)`，保存分子、分母与相对值。Conv 按层单列。按语义和距离汇总中位数与各任务排名，输出曲线表和层头热力图矩阵。只保存归约值，无需再跑一次推理或落盘整份状态。

## 4. 结果、验收与交接

每批目录写入下列文件。所有表通过 `case_id` 关联，拒绝重复主键。数值阈值仅用于验证实现，不能用作论证修复有效的阈值。

| 文件 | 必填内容与检查 |
| --- | --- |
| `cases.jsonl`、`status.json` | 样本、生成参数、输入及代码哈希、A 运行 ID、预期/实际计数、各自检及预算结果、pass/invalid/blocked。仅前一批 pass 才允许下一批。 |
| `groups.jsonl` | 每例每组一行，含 case_id、group、首选 Token ID、与 A 的 Top-1 一致标记、KL、问题起始位置、耗时。A 的 KL=0 且 Top-1 一致。 |
| `paired.csv` | 每例一行，含任务、语义、Δ、位置、d、A/B/C/D 误差、三项增量和交互效应。按任务保留结果，便于 R1 成对重采样。 |
| `distance/states.csv`、`distance/curves.csv`、`distance/heads.csv` | 状态原始归约、按距离汇总的误差及热力图数值。每例 24×32 条 GDN 和 24 条 Conv，100 例合计 79,200 条状态记录。 |
| `b/report.md` | 记录运行条件、计数、失败与反例、语义和距离差异、候选窗口或头、尚未证实的解释。列出可回放 case_id。 |

主指标使用问题末尾全词表 `KL(A‖g)`，先求 FP32 log_softmax，再求 `sum(exp(logpA) × (logpA−logpg))`。辅助指标用 Top-1 不一致记 1，否则 0。每种误差 E 独立计算 `B−A`、`C−A`、`D−A` 及 `I=D−B−C+A`，这里字母指对应组的 E。用四个误差 `0, 0.1, 0.2, 0.5` 验证 I=0.2，再测相同分布 KL 为零及交换 B/C 后 I 不变。

**完成条件**　三批计数、数值和配对检查全部通过，交给 C 固定的样本接口、指标代码和待验证假设。输出偏差随距离变化只能提出窗口候选，层头偏差不能证明修复收益。若各任务规律不一致，保留负例并继续真实轨迹验证。
