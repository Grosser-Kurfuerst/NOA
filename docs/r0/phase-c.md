# R0-C 真实编码轨迹验证

对应 R0-5。把 [R0-B](phase-b.md) 的四组实验搬到真实编码上下文，检查双通道偏差是否改变可核对的事实回答。每例只做一次连续区间删除，不回放工具、不运行仓库测试、不评价完整 GitHub Issue 的修复成功率。含共用诊断和测试预计 2–4 天、约 300–600 行 Python，另留人工核对样本的时间。以下是待实现的接口与验收要求。

## 1. 前置条件与数据来源

确认同一 `$RUN` 的 A 及 B 三个批次均为 pass，保留 B 的模型、模板、分词器、feed 和 KL 方向。先实现[加性诊断与自检](supplement.md)，再运行真实轨迹。将以下假设、适用语义、证据位置、分层、比较方向与反例条件写入 `c/hypotheses.md`，在 `traces freeze` 前准备好该文件，连同样本一起冻结。报告 C 节逐项对照，不依据测量结果增删假设。

- EVICT 中 `E_B > E_C` 的倾向是否还能在同类题型和相近位置复现？并列原始计数和至少一个单通道超过 τKL 的子集。
- RETRACT 中负交互是否更常见？从 D 换回全部精确 KV 得 C 后，是否出现 KL 增大、完整答案由对变错或改答旧值？三种事件分别计数，也报告反向变化。
- 自然叙述相对结构化键值、多个 Token 相对单 Token 的答案，是否伴随更大的偏差或更低的保持率？按新旧答案是否共享首 Token 及题型分层。仅做探索性的共同分层比较，样本不足时报告缺口。

在本地 `research/` 实现代码与测试，从仓库根目录使用 [A0 的远程执行入口](phase-a.md)。在 AI 容器下载 [SWE-rebench OpenHands trajectories](https://huggingface.co/datasets/nebius/SWE-rebench-openhands-trajectories/tree/35455389ab51bf5e2306bfd436ef72d0f98bf882) 的固定版本。数据集、人工标注和样本划分均留在容器中。数据集采用 CC BY 4.0，报告保留作者 Nebius、来源、版本、许可证与所做裁剪和标注说明。工具参数和输出只当作文本读取。

```bash
bash research/scripts/run.sh "${RUN_ID:?请设置 A1 的运行 ID}" <<'BASH'
mkdir -p "$RUN/c" data/swe
uv pip check
uv pip freeze | diff - "$RUN/a/requirements.txt"
python -c 'import pyarrow.parquet'
hf download nebius/SWE-rebench-openhands-trajectories trajectories.parquet README.md LICENSE \
  --repo-type dataset --revision 35455389ab51bf5e2306bfd436ef72d0f98bf882 --local-dir data/swe
echo '14048dd1fcd22ce094b6e85f8a38f223a9ef1327031aaaad052804870212efa1  data/swe/trajectories.parquet' | sha256sum -c -
BASH
```

文件约 2.08 GB。pyarrow 已在 A2 安装。依赖清单不一致时先查明原因，恢复 A 环境或重新验证，禁止使用新旧环境的混合结果。

## 2. 实现抽样和标注

新增 `noa_r0/traces.py` 负责读取、候选提取和生成 B 格式样本，`noa_r0/score.py` 负责答案判定与汇总，`tests/test_c.py` 覆盖下述异常和算例。在 `__main__.py` 注册 `traces` 的三个动作。共用指标与生成路径见第 3 节。保持 B 的冻结文件清单和校验逻辑不变（[research/noa_r0/measure.py:115](../../research/noa_r0/measure.py#L115)），新增模块、入口和测试按本批实际版本记录。

### C1　先校准提示格式和长度，再抽样

在 `traces candidates` 开始时完成两项预检，把配置与结果保存在 `c/precheck.json`，后续 freeze 和 evaluate 读取同一配置。

- **输出格式**　使用 3 条与 SWE 任务无关的合成题，覆盖整数和字面量。用 A 的模板、贪心解码和下文严格评分器，先试“只回答值”，格式不合格时统一改为“只输出一行原值，不加单位、标点或代码块”。冻结提示后缀并记录格式通过数。若仍有失败，标注覆盖率风险，禁止针对具体任务改提示、放宽评分或按答对与否筛选。
- **长度预算**　按 A5 中通过显存和总机时评估的最大安全总长度 L，首轮取 `cap=min(L,4096)`，包含模板、问题与生成预留。人工标注前按完整消息构造最小候选片段，预留 64 Token 给含提示后缀的问题和 32 Token 给回答。用真实模板分词，无问题正文的历史及模板开销加 96 仍超过 cap 时排除并记录原因。标注后再用实际 Q 复核 `len(P+X+S+Q)+32 ≤ cap`。额度不足时优先裁掉外围消息，不能拆开 X 或正确依据。

1. 用 `pyarrow.parquet.ParquetFile.iter_batches` 分批读取 `instance_id, trajectory_id, repo, trajectory`，不把整张表转为 pandas。记录原文件行号和消息下标。按消息顺序将 assistant 的 `tool_calls[].id` 与 tool 的 `tool_call_id` 配对。只对字符串形式的 `function.arguments` 做 JSON 解析。缺失、重复或无法配对的事件写入剔除记录，不能靠相邻顺序猜测。
2. 从参数中提取文件路径、配置项或测试命令，按同一对象查找两次可比的完整工具输出。先筛重复读取和同一测试命令的两次结果，再核对之间的写入、参数、测试范围与退出状态。应用长度预检后，优先选能提取一个短标量的候选，如失败用例数或配置项值。
3. 按 `sha256("42|" + instance_id)` 的十六进制值升序遍历任务，同任务按 trajectory_id、消息位置排序。先列 100 个不同任务供人工核对，不足则继续取下一批。先按下表每类初选 10 个不同任务，每任务选一条轨迹、一个问题。完成下文题型覆盖检查后，每类内按相同哈希顺序前 8 个为 explore、后 2 个为 holdout，共 30 个任务。选择顺序与补样理由留档，禁止按模型是否答对选样。
4. 若不足 30 个，仍以 **20–50 个不同任务** 为范围。每类至少保留一条探索、一条留出，按各类任务数的 20% 向上取整留出。无法满足则报告数据缺口、继续找候选或标记 blocked。所有拆分以 instance_id 为单位，后续新增变体必须继承原划分。

**题型覆盖检查**　在抽样前定义失败测试数、配置值、路径或标识符等题型标签。候选提取同时覆盖测试与非测试工具输出，按既定哈希顺序记录可用数、入选数与排除原因。若首批可用候选全为失败测试数，冻结前再按哈希顺序检查下一批非测试候选。在查看模型输出前冻结覆盖规则。默认保持哈希顺序，单一题型时按事先声明的题型分层和配额补样，同一层内仍按哈希顺序选取，记录补样原因后再划分探索与留出集。无法补齐则保留缺口，不能把单一题型的结果外推到全部编码任务。

| 类型 | 删除 X | 保留的正确依据 | 拒绝条件 |
| --- | --- | --- | --- |
| EVICT | 第一次冗余工具返回 | 后一次对同一对象的等价读取 | 内容变化影响被问事实，或后一次输出被截断 |
| 干净 RETRACT | 记录旧值的工具返回 | 之后明确成功的更新或重测给出新值 | 保留文本仍转述该旧事实 |
| 自然耦合 RETRACT | 同上 | 新值仍可核实，但后缀另有旧值引用，如修订说明 | 无法判断哪个值生效，或只在待删块中有答案 |

### C2　人工核对并冻结样本

```bash
bash research/scripts/run.sh "${RUN_ID:?请设置 A1 的运行 ID}" <<'BASH'
python -m unittest tests.test_diagnostics tests.test_c -v
python -m noa_r0 traces candidates --run "$RUN" --input data/swe/trajectories.parquet --seed 42 --tasks 100
BASH
```

`c/candidates.jsonl` 为待核对条目。逐例核实原始上下文，填写 `c/labels.jsonl`，带回来源主键和消息下标。下面仅示意字段，序号均从 0 开始，示例不能当作真实样本。

```json
{"instance_id":"example-task","trajectory_id":"example-trace","kind":"RETRACT","subtype":"clean","start_msg":6,"end_msg":15,"remove_msg":8,"evidence_msg":13,"question":"最后一次运行该测试集有多少个失败用例？只回答整数。","gold":"2","stale":"5","answer_type":"integer","reason":"同一测试命令，最近一次结果有明确汇总"}
```

- `[start_msg,end_msg)` 是上下文片段。用统一的纯文本记录逐条渲染消息，保留顺序、角色、工具名和必要参数。以一条完整的旧工具返回记录为 X，之前为 P，之后为 S。保留完整证据消息，要求 `start_msg ≤ remove_msg < evidence_msg < end_msg`。工具调用仅作文本描述，不能留下会触发聊天模板校验的孤立工具消息。封装成 B 的单用户轮并追加问题 Q。
- `kind` 使用 EVICT 或 RETRACT，`subtype` 使用 redundant、clean、coupled。EVICT 的 stale 必须为 null，RETRACT 的旧值与新值必须可区分。删除旧事实后要读到新值，禁止将“旧值已不出现”当成答对。只接受能在 32 个新 Token 内回答的 integer 或 literal 标量问题。
- 用 B 的整串分词校验确定 P/X/S/Q，要求 P 非空。超出实测预算时按完整消息收缩外围上下文并重新核对标签。不能截断 X、证据或为制造干净撤销而过滤中间消息。保留原有题意，剔除无解、多解或会跨分词边界的条目，记录具体原因。
- 记录 Δ、P 长、d 和删除起点占原历史的比例。按 Δ 和 d 各分为 `[0,256)`、`[256,1024)`、`[1024,+∞)`，位置按前三分之一、中间、后三分之一分层。优先补齐不同语义共有的组合。只在共同分层内比较语义差异，没有匹配样本的层仅描述，不能将覆盖不均解释为语义效应。
- 冻结时保存 `family`、`evidence_form`（键值、自然叙述或其他）、`answer_type`、`gold_tokens` 和 `shared_first_token`。用当前分词器将 gold 和 stale 字符串分别以 `add_special_tokens=False` 编码，记录正确值长度及两者首 ID 是否相同。EVICT 的 `shared_first_token` 为 null。题型与证据形式由人工核对，分词属性由程序生成。

```bash
bash research/scripts/run.sh "${RUN_ID:?请设置 A1 的运行 ID}" <<'BASH'
python -m noa_r0 traces freeze --run "$RUN" --labels "$RUN/c/labels.jsonl" --seed 42
python -m noa_r0 traces evaluate --run "$RUN" --split explore --max-new-tokens 32
BASH
```

freeze 生成 `c/explore.jsonl`、`c/holdout.jsonl`、`c/excluded.csv` 与 `c/manifest.json`。任务 ID 直接用 instance_id，case_id 从来源主键、消息范围、删除下标和问题哈希派生。将标注字段、仓库、数据 SHA、原消息定位、裁剪范围和 `evidence=suffix` 放入 source。保存预检配置、`c/hypotheses.md` 的文本与哈希、抽样规则、划分和各层任务数，校验标签、输入样本与脚本哈希。重复任务、集合相交、标签非法或后续哈希不符均拒绝执行。**R0 只在 explore 上运行和选型，holdout 随清单交给 R1。** 不因试跑结果重划样本。

## 3. 运行和评分

B 的 `execute_case` 在 Q 后释放各组缓存，见 [research/noa_r0/measure.py:636](../../research/noa_r0/measure.py#L636)。C 与行为实验在新增的 `noa_r0/generate.py` 共用带答案的执行路径。复用既有 `prefill`、`snapshot`、`drop_kv_with_stats`、`group_channels`、`restore` 和 `probe`，对原始与编辑后历史各整段预填充一次。四组分别恢复独立缓存，核对问题起点为 `len(P)+len(S)`。问题 Q 沿用 `tokenwise`。A 阶段的分块检查只说明相同分块下恢复一致，不能据此更换正式问题的执行路径。

每组在 Q 末尾保存一份全词表 FP32 logits，再从该组的首个 argmax Token 开始贪心续写。每步只追加刚选中的 Token，遇 EOS 或 32 个新 Token 停止。保留原始生成文本、停止原因和规范化后的值，随后释放本组缓存。四组就绪后用同一时点的 logits 计算原 KL、Top-1、I 和两项加性诊断，不重复预填充。正式运行前用 B1 样本和 `execute_case` 对照首步输出，并验证换组顺序不影响结果、贪心首 Token 和记录一致。

两种答案均只去除首尾空白。integer 要求整串匹配带可选正负号的十进制整数，按整数值比较。literal 区分大小写，整串精确匹配。空答、解释性长句和达到上限仍未结束的输出记答错并单列格式失败。旧值命中也用相同规则，不能按子串搜索。该指标只衡量明确回答旧值的频率，无法判断没有显式答出旧值时模型是否仍受其影响。

| 报告项 | 分母与算法 |
| --- | --- |
| 输出偏差 | 全部探索样本，包括 A 答错的样本。分别报告 B/C/D 相对 A 的 KL 均值、中位数和 Top-1 一致率。 |
| 条件保持率 | 在 A 答对的样本中，分别统计 B/C/D 也答对的比例。同时报告 A 答对数、总数和覆盖率。分母为 0 写 NA。 |
| 额外旧事实残留率 | 每个 RETRACT 子集分别对全部配对样本求 `mean(1[g回答旧值] − 1[A回答旧值])`，g 取 B/C/D。报告两组各自原始率和有符号百分点差。 |
| 恢复精确 KV 的配对变化 | 按 `E_D−E_C` 报告改善、恶化及未超参考数量。另在相同 A 正确样本中列 D→C 的对转错、错转对和不变数。撤销样本另列旧值命中双向变化。 |
| 加性预测 | 全部探索样本报告 `kl_D_to_add`、`kl_A_to_add` 的分布及反例，对照原 I。两列不参与 D0，也不替代答案评分。 |
| 真实轨迹中的误差方向 | 复用 B 的单通道增量和交互效应，按语义与共同分层列出任务数、反例和可比范围。不同问题之间的距离差异不能代替 B 的受控距离扫描。 |

**评分算例**　4 条撤销样本中，A 答对前 3 条，第 4 条回答旧值。D 答对前 2 条，后 2 条回答旧值。则覆盖率 3/4，D 的条件保持率 2/3，额外残留率为 2/4−1/4，即 +25 个百分点。另测 A 全错、残留为负、数字 2 与 12、无效输出、同任务两条轨迹和错误关联的工具 ID。

## 4. 验收与交接

- `c/groups.jsonl` 扩展 B 的组记录，增加生成文本、规范值、correct、stale_hit、停止原因和格式标记。`c/paired.csv` 每例一行，显式写出 `kl_D_to_add`、`kl_A_to_add`、`kv_restore_delta` 和分层字段。默认 24 个探索任务需要 96 条组记录、24 行配对，6 个留出任务应有零条预测。非默认规模按实际探索任务数乘四核对。
- `c/metrics.csv` 同时给出全体和各子集的分母、覆盖率、格式失败数及上述指标。`$RUN/report.md` 的 C 节对照已冻结假设，列出支持、反转和证据不足的 case_id。样本不足、A 覆盖率低或差异不稳定时标记待复核，禁止以全任务成功率或因果结论对外报告。
- `c/status.json` 记录 pass、blocked 或 invalid。来源可追溯、拆分无泄漏、样本量与配对完整、评分算例通过且各指标可从原始记录复算时通过。来源不足记 blocked，错配、泄漏或计算错误记 invalid，修正后重新验证。
- C 通过后执行 [D0](phase-d.md)，无候选也写决策记录。随后独立运行[两项补充实验](supplement.md)。汇总探索结果、失败样本和未使用的留出清单交给 R1，不得因想做原型而删除负例。
