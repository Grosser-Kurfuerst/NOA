# R0-A 实验基础与论文复现

对应 R0-0、R0-1。交付一个能重复加载 Qwen3.5-4B BF16、独立保存和组合两类状态、用相同问题验证输出的实验环境。预计 1–2 天，新增 Python 约 100–250 行，不含上游。此阶段不编辑 KV，不做误差归因。

**执行约定**　四阶段均在指定 AI 容器的 `~/noa-research` 内执行，下面的 shell 以 Bash 为准。上游命令可在安装后执行。所有 `python -m noa_r0 …`、`tests.*` 和产物路径都是待实现的接口约定。先按文档写对应模块与测试，再运行验收命令。NOA 仓库只放方案，不存权重、数据、实验脚本或报告。

## A1　确认设备并准备隔离环境

从开发机登录指定 AI 容器，进入 Bash。首次创建目录，复跑进入已有目录并复用已核对的版本。不要在已有目录上覆盖安装另一套实验。

```bash
ssh -p 11022 kurfuerst@192.168.254.101
```

```bash
bash
set -euo pipefail
mkdir -p "$HOME/noa-research"
cd "$HOME/noa-research"
export RUN="$PWD/runs/$(date -u +%Y%m%dT%H%M%SZ)"
mkdir -p "$RUN/a"
echo "$RUN"
ls -l /dev/kfd /dev/dri/renderD128
rocminfo | grep -E 'gfx1151|Marketing Name'
df -h .
mkdir -p upstream models configs runs noa_r0 tests
if ! command -v uv >/dev/null; then
  curl -fsSL https://astral.sh/uv/0.13.7/install.sh -o uv-install.sh
  UV_INSTALL_DIR="$PWD/.tools" UV_NO_MODIFY_PATH=1 sh uv-install.sh
  export PATH="$PWD/.tools:$PATH"
fi
uv python install 3.12
uv venv --python 3.12 .venv
source .venv/bin/activate
uv pip install 'torch==2.10.0+rocm7.1' --index-url https://download.pytorch.org/whl/rocm7.1
python - <<'PY'
import torch
assert torch.version.hip and torch.cuda.is_available()
print(torch.__version__, torch.version.hip, torch.cuda.get_device_properties(0))
x = torch.ones((128, 128), dtype=torch.bfloat16, device="cuda:0")
assert (x @ x).eq(128).all().item()
PY
```

上面的 [ROCm wheel](https://download.pytorch.org/whl/rocm7.1/torch/) 是首试组合，尚未在本机验证。核对输出确为 8060S / gfx1151。设备不可访问、缺少目标架构内核或 BF16 运算失败时，保留错误和版本，先核对适配该 APU 的 ROCm 发行包。禁止悄悄退回 CPU 或伪造设备架构。**环境排障累计 2 小时仍无法得到可用组合时，记录阻塞并转 R1，由 yuuka 补做 2×2 和五档距离实验。** 不改宿主，也不自动租用云资源。

## A2　锁定依赖、模型和上游

首次运行以下命令。复跑时进入项目目录，执行 `export PATH="$PWD/.tools:$PATH"` 和 `source .venv/bin/activate`，核对已有上游 HEAD 与模型版本。使用 [split-prefill 固定提交](https://github.com/kirillTerra/split-prefill/tree/22de30d112c43f132ace0f6ac756acc022bdd5a6) 的 MIT 代码，保留许可证，上游目录只读引用。

```bash
git clone https://github.com/kirillTerra/split-prefill.git upstream/split-prefill
git -C upstream/split-prefill checkout --detach 22de30d112c43f132ace0f6ac756acc022bdd5a6
uv pip install 'torch==2.10.0+rocm7.1' 'transformers==5.12.0' \
  accelerate pyyaml pandas lingua-language-detector safetensors \
  --extra-index-url https://download.pytorch.org/whl/rocm7.1
uv pip install --no-deps -e ./upstream/split-prefill
uv pip check
hf download Qwen/Qwen3.5-4B --revision 851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a \
  --local-dir models/qwen35-4b
cat > configs/4b.yaml <<'YAML'
name: qwen35-4b
hf_id: models/qwen35-4b
dtype: bfloat16
device_map: "cuda:0"
trust_remote_code: false
query_feed: tokenwise
YAML
```

[上游快照](https://github.com/kirillTerra/split-prefill/blob/22de30d112c43f132ace0f6ac756acc022bdd5a6/splitprefill/cache.py) 按 Tensor 克隆循环状态。[5.12.0 的缓存定义](https://github.com/huggingface/transformers/blob/v5.12.0/src/transformers/cache_utils.py#L862-L866) 符合这一假设，仍需实测。上游锁文件中的 5.16.1 已改为字典，避免直接在上游目录执行 `uv run`。首轮不引入 FLA 或 causal-conv1d。若需适配，在本项目内统一转换状态字段并重跑 A，不在不同实验中分别打补丁。

## A3　实现最小状态接口

在 `noa_r0/` 与 `tests/` 添加空的 `__init__.py`。用 `__main__.py` 和标准库 argparse 接收下文的命令。默认 batch=1、seed=42、模型 eval、inference_mode、无采样，文本输入无 padding。各阶段共享以下约定。

| 文件与接口 | 实现要求 |
| --- | --- |
| `runtime.py · load(config)` | 调用上游 `ModelConfig.load`、`splitprefill.model.load`，返回 model、tokenizer。验证权重在 GPU 上，读取文本配置，保存实际 dtype、设备、层类型和注意力实现。 |
| `runtime.py · prefill(ids)` | 接收一维整数 ID 序列，构造 [1,T] 的输入。用上游 `new_cache` 新建空缓存，从位置 0 一次前向，`use_cache=True`、`logits_to_keep=1`。返回未经问题续写的活缓存。 |
| `runtime.py · snapshot(live), restore(kv, rec)` | 封装上游同名快照与 `build_cache(model, kv=…, rec=…)`。两个入参均为 CacheSnapshot，各取一个通道。按层号深拷贝 K/V、GDN 矩阵和 Conv 历史。恢复后检查层集合、形状、dtype、device、初始化标记和 KV 长度，禁止共享可写存储。 |
| `runtime.py · probe(live, ids, feed)` | 从当前 KV 长度继续，默认逐 Token 前向。每次使用返回的缓存，位置从当前长度递增。另支持一次输入完整问题的 chunked 对照。返回最后一个问题 Token 之后的全词表 FP32 logits 和更新后缓存。不得取预填充时的 logits。 |
| `check.py`、`tests/test_a.py` | 实现带 KV 自检、快照隔离测试和耗时采集。校验失败明确报告样本、模式与层号，返回非零。 |

对照[目标配置](https://huggingface.co/Qwen/Qwen3.5-4B/blob/851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a/config.json)核查 32 层中有 8 层完整注意力、24 层 GDN。完整快照必须包含 8 对 K/V 和 24 对非空 GDN/Conv。恢复两份副本，只推进一份，另一份及源快照的长度和内容必须不变。模拟漏掉任一层、Conv 为空和交换后长度错误，测试均须识别。

## A4　上游最小复现与独立自检

在项目根执行。后续示例复用 A1 打印的 `$RUN`。重新登录时恢复该变量，切换模型、依赖或输入划分则另建目录。命令失败时先保留输出，若尚未生成报告，在对应的 `a/status.json` 手工记录失败步骤、报错、已用时间和处置。禁止在旧目录混写两次结果。

```bash
uv pip freeze > "$RUN/a/requirements.txt"
git -C upstream/split-prefill rev-parse HEAD > "$RUN/a/upstream.txt"
cp configs/4b.yaml "$RUN/a/config.yaml"
python upstream/split-prefill/run.py verify --config configs/4b.yaml --out "$RUN/a"
python upstream/split-prefill/run.py battery --config configs/4b.yaml --n 3 --seed 42 --out "$RUN/a"
python upstream/split-prefill/run.py stateswap --config configs/4b.yaml --n 3 --seed 42 --out "$RUN/a"
python -m unittest tests.test_a -v
python -m noa_r0 check --config configs/4b.yaml --run "$RUN" --seed 42
```

核对 `a/qwen35-4b/` 中的 `verify.csv` 和各任务的 `summary.csv`、`aggregate.csv`。按上游 [实验入口](https://github.com/kirillTerra/split-prefill/blob/22de30d112c43f132ace0f6ac756acc022bdd5a6/splitprefill/experiments.py)，verify 检查所选 feed 的最大 logit 差大于 0.5。battery 对三个任务分别核对 3 个样本 × 3 种模式，stateswap 核对 3 个样本 × 4 种来源组合。记录检索值与回答语言各跟随哪个通道。样本少，仅报告差异，不用论文准确率作通过线。

**NOA 自检**　上游 verify 没有携带完整 KV。另取 `kv_retrieve` 前 3 例，固定模板、分词结果和非空问题，在两种 feed 下分别执行以下比较。记录逐例最大绝对 logit 差，所有张量必须有限。以下数值是首轮拟定的验收阈值，运行前冻结。

1. 使用同一前缀预填充的活缓存，直接续写问题作为参考。再从问题输入前的快照恢复，在相同分块方式下续写两次。K/V、GDN、Conv 恢复瞬间须逐元素相同，两次输出相对参考的最大绝对差均不超过 `1e-4`。不混用整串计算和分段计算的数值基准。
2. 保持完整 KV 和 Conv 相同，用 `zero_recurrent` 清零 GDN 后重复两次。至少一例的两次最大绝对差均须大于 `max(1e-3, 10 × 该例恢复误差)`。若无变化，检查初始化标志与续写路径，不能解释为模型不依赖循环状态。
3. 正式路径固定为 tokenwise，必须通过上游 verify、完整恢复与扰动检查。chunked 单独标记是否通过，失败则禁用该路径。首次从空缓存处理历史仍允许整段预填充。

## A5　验收与交接

- `a/manifest.json` 记录 run ID、硬件、ROCm 与 Python 版本、模型和分词器 revision、上游 SHA、依赖快照位置、种子、feed、阈值及实验源码版本或文件哈希。后续阶段沿用同一配置并记录新增脚本哈希。
- `a/checks.json` 保存上游样本数、每个样本两种 feed 的恢复差与扰动差、快照隔离和失败原因。用 `a/status.json` 给出 `pass`、`blocked` 或 `invalid` 与依据。后续阶段只接收 `pass`。
- `a/timing.csv` 至少覆盖 256 和 4096 Token 两档历史及同一个短问题。预热一次，重复三次，GPU 同步后分段计时，记录预填充、快照、恢复、续写中位耗时及峰值显存。
- **预算判定**　每例耗时按原始、编辑后各一次预填充与快照，加四次独立恢复与问题续写估算。按长度就近向上匹配计时档，长于已测范围的单列并补测。分别求和 360 个矩阵样本和 `5 × N` 个距离样本（首轮预估每类 10 个基础样本，合计 N=20）。逐头统计共用距离样本，不再计一轮推理。在 `a/status.json` 记录长度假设、N、两项总耗时、为冒烟与真实轨迹预留的机时及剩余可用机时。两项总和须落在扣除预留后的机时内。B 冒烟后用实际分布和完整单例耗时重新估算再放量。
- 全部必需自检和上游输出检查通过且能在 1–2 周总预算内完成，进入 B。环境或成本受阻记 `blocked`，按 A1 转 R1。自检失败记 `invalid`，修正后重跑，不能把无效观测作为负结果提交。
