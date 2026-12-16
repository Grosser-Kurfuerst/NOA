# R0-A 实验基础与论文复现

对应 R0-0、R0-1。交付一个能重复加载 Qwen3.5-4B BF16、独立保存和组合两类状态、用相同问题验证输出的实验环境。预计 1–2 天，新增 Python 约 100–250 行，不含上游。此阶段不编辑 KV，不做误差归因。

**执行约定**　A–D 的源码、测试和配置只在本地 NOA 仓库的 `research/` 下编辑。文中模块路径相对于该目录，运行时映射到指定 AI 容器的 `~/noa-research/`。所有安装、测试与实验均在容器内执行。首轮环境、恢复自检与计时见 [R0-A 正式结果](results/phase-a.md)。

## A0　准备本地源码与远程执行入口

在本地 NOA 仓库根目录创建 `research/`，沿用主仓库的 Git 历史。在其中创建 `noa_r0/`、`tests/`、`configs/`、`scripts/` 和 `pyproject.toml`。按 A1、A2 声明 Python 版本和运行依赖，将以下内容保存为本地 `research/configs/4b.yaml`。模型路径相对于容器工作目录。

```yaml
name: qwen35-4b
hf_id: models/qwen35-4b
dtype: bfloat16
device_map: "cuda:0"
trust_remote_code: false
query_feed: tokenwise
```

在 `research/scripts/` 实现两个本地 Bash 脚本，合计预计 30–60 行。下文用 `noa-ai` 代指指定 AI 容器。SSH 与 rsync 共用开发机上的连接配置。没有可用的 SSH 别名时，由本地环境传入目标和端口，使用 `ssh -F /dev/null -p "$NOA_AI_PORT" "$NOA_AI_HOST"`，rsync 的 `-e` 使用相同的 SSH 选项。地址、端口和凭据不写入仓库。

| 入口 | 职责 |
| --- | --- |
| `sync.sh` | 首次创建远端 `~/noa-research/`。用 rsync 单向同步 `noa_r0/`、`tests/`、`configs/`、`pyproject.toml` 及已有的依赖锁文件，排除 Python 缓存。仅在这三个镜像子目录内清理已删除的源码文件，禁止对远端根目录使用 `--delete`。 |
| `run.sh <run-id>` | 先调用 `sync.sh </dev/null`，为远程命令保留标准输入。同步成功后通过 SSH 在远端工作目录启动 Bash，开启 `set -euo pipefail`，将 `.tools/` 加入 PATH、激活 `.venv`，将 `RUN` 设为已有的 `$HOME/noa-research/runs/<run-id>`。从标准输入读取命令，把输出和退出状态传回本地。 |

**验收**　两端先确认有 rsync。连续同步两次，第二次无内容变化。核对两端同步范围内的相对路径和文件 SHA-256 一致，远端的 `.tools/`、`.venv/`、`upstream/`、`models/`、`data/`、`runs/` 均保持原样。同步失败时不得启动实验。A2 完成后用 `run.sh` 核对工作目录、Python 路径和 `$RUN`，再用 `exit 7` 验证本地收到相同退出码。实验运行中不向同一目录同步另一版源码。

## A1　确认设备并准备隔离环境

首次在本地仓库根目录执行以下命令。A1、A2 在登录后的容器 Bash 中完成。复跑时复用已核对的环境，另建运行目录，避免覆盖旧实验。

```bash
bash research/scripts/sync.sh && ssh noa-ai
```

```bash
bash
set -euo pipefail
cd "$HOME/noa-research"
mkdir -p upstream models runs
export RUN="$PWD/runs/$(date -u +%Y%m%dT%H%M%SZ)"
mkdir "$RUN" "$RUN/a"
printf 'RUN_ID=%s\n' "${RUN##*/}"
ls -l /dev/kfd /dev/dri/renderD128
rocminfo | grep -E 'gfx1151|Marketing Name'
test "$(findmnt -n -M /data/models -o FSROOT)" = /srv/models
df -h . /data/models
if ! command -v uv >/dev/null; then
  curl -fsSL --max-time 60 https://astral.sh/uv/0.13.7/install.sh -o uv-install.sh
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

上面的 [ROCm wheel](https://download.pytorch.org/whl/rocm7.1/torch/) 是首试组合，尚未在指定容器验证。核对输出确为 8060S / gfx1151。设备不可访问、缺少目标架构内核或 BF16 运算失败时，保留错误和版本，先核对适配该 APU 的 ROCm 发行包。禁止悄悄退回 CPU 或伪造设备架构。**环境排障累计 2 小时仍无法得到可用组合时，记录阻塞并转 R1，由 yuuka 补做 2×2 和五档距离实验。** 不改宿主，也不自动租用云资源。

**指定容器（gfx1151）实测环境兼容说明**　以下仅为当前 AI 容器的实测兼容处理，不是所有 ROCm 环境的通用要求，也不修改宿主系统：

- **适用环境**：AMD Ryzen AI MAX+ 395 / Radeon 8060S（gfx1151）、宿主内核 7.0.14-28-pve 且安装 ROCm 10.1 的用户态（`/opt/rocm`），Python 3.12 + `torch==2.10.0+rocm7.1`（HIP 7.1.25424）。
- **现象**：`import torch`、`torch.cuda.is_available()`、`mem_get_info()` 与 `torch.empty(..., device="cuda:0")` 正常，但首次实际 GPU 运算（如 `torch.zeros`、bf16 矩阵乘）在 wheel 自带的 `libhsa-runtime64.so`（ROCr 1.18 / ROCm 7.1）内段错误，内核日志可见 `segfault ... in libhsa-runtime64.so`。用宿主 ROCm 10.1 的 `hipcc` 编译最小 gfx1151 kernel（`hipMalloc` + launch + `hipDeviceSynchronize`）可正常执行，说明硬件与驱动本身可用，问题在于旧 ROCr 用户态与宿主驱动的兼容性。
- **处理方式**：不改宿主、不降级或替换 torch 包，在远端虚拟环境 `.venv/bin/activate` 末尾追加一行，使本 venv 进程预加载宿主匹配的 ROCr 用户态：

  ```bash
  export LD_PRELOAD=/opt/rocm/lib/libhsa-runtime64.so.1
  ```

  该值随 `a/manifest.json` 的 `env.ld_preload` 记录，排障记录写入 `a/env_notes.txt`；重建 `.venv` 后需重新追加。
- **验证方法**：激活 venv 后确认 `LD_PRELOAD` 已设置，再执行 A1 中的 HIP 与 bf16 矩阵乘断言；如可用，再补一个 `torch.nn.functional.conv1d` bf16 运算，并确认 `uv pip freeze` 仍为 `torch==2.10.0+rocm7.1`。A 阶段验收中的 `Qwen3_5ForCausalLM + Qwen3_5TextModel`、bf16 参数校验与 A4 自检均在该环境通过。若预加载仍不能运行，按上文保留错误并走 2 小时阻塞处置。

## A2　锁定依赖、模型和上游

首次运行以下命令。复跑时进入项目目录，执行 `export PATH="$PWD/.tools:$PATH"` 和 `source .venv/bin/activate`，核对已有上游 HEAD 与模型版本。使用 [split-prefill 固定提交](https://github.com/kirillTerra/split-prefill/tree/22de30d112c43f132ace0f6ac756acc022bdd5a6) 的 MIT 代码，保留许可证，上游目录只读引用。

**指定 AI 容器的权重位置**　宿主机 `/srv/models/` 挂载到容器 `/data/models/`。下载前核对挂载，挂载缺失时停止，避免将权重写入容器根盘。已有共享权重只读复用，切换版本时另建目录。

| 模型 | 容器内实际路径 |
| --- | --- |
| R0 · Qwen3.5-4B BF16 | `/data/models/qwen3.5/4B-BF16/` |
| R1 · Qwen3.5-4B Q4_K_M | `/data/models/qwen3.5/Qwen3.5-4B-Q4_K_M.gguf` |
| Qwen3.6-35B-A3B 现有量化候选，R1 版本待定 | `/data/models/qwen3.6/Qwen3.6-35B-A3B-UD-IQ2_XXS.gguf` |

R0 保持 `configs/4b.yaml` 的相对路径不变，`models/qwen35-4b` 软链接指向上表的 BF16 目录，版本记录 `models/qwen35-4b.revision.json` 留在工作目录。GGUF 直接使用表中的路径，避免依赖旧的基准目录或 `/var/tmp`。

```bash
set -euo pipefail
cd "$HOME/noa-research"
git clone https://github.com/kirillTerra/split-prefill.git upstream/split-prefill
git -C upstream/split-prefill checkout --detach 22de30d112c43f132ace0f6ac756acc022bdd5a6
uv pip install -r pyproject.toml
uv pip install --no-deps -e ./upstream/split-prefill
uv pip check
python - <<'PY'
import torch, transformers, pyarrow, splitprefill
assert torch.__version__ == "2.10.0+rocm7.1" and torch.version.hip and torch.cuda.is_available()
assert transformers.__version__ == "5.12.0"
print(torch.cuda.get_device_properties(0), pyarrow.__version__, splitprefill.__file__)
PY
test "$(findmnt -n -M /data/models -o FSROOT)" = /srv/models
revision=851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a
model_dir=/data/models/qwen3.5/4B-BF16
if [[ ! -e "$model_dir" && ! -L "$model_dir" ]]; then
  hf download Qwen/Qwen3.5-4B --revision "$revision" --local-dir "$model_dir"
fi
(cd "$model_dir" && sha256sum -c - <<'SHA256'
ddc63e1c717afa86c865bb5e01313d89d72bb53b97ad4a8a03ba8510c0621670  config.json
316230d6a809701f4db5ea8f8fc862bc3a6f3229c937c174e674ff3ca0a64ac8  tokenizer_config.json
26a93f066e1916adb13453dae5a0c707c0fbc71299ed98779571a907b8e74c61  model.safetensors-00001-of-00002.safetensors
cb544bd9bfae93dc59b0f22b292f5933573854a7f9b97835c67060d7d910e188  model.safetensors-00002-of-00002.safetensors
SHA256
)
if [[ ! -L models/qwen35-4b ]]; then
  ln -sT "$model_dir" models/qwen35-4b
fi
test "$(readlink -e models/qwen35-4b)" = "$model_dir"
test -r configs/4b.yaml
```

本地 `research/pyproject.toml` 的 `project.dependencies` 包含 `torch==2.10.0+rocm7.1`、`transformers==5.12.0`、`accelerate`、`pyyaml`、`pandas`、`lingua-language-detector`、`safetensors` 与 `pyarrow`。A1 先从专用索引安装 ROCm 版 torch，A2 再按声明补齐依赖。上游检出由固定 SHA 管理。实际解析版本在 A4 保存为本轮环境快照。

固定提交的 [pyproject.toml](https://github.com/kirillTerra/split-prefill/blob/22de30d112c43f132ace0f6ac756acc022bdd5a6/pyproject.toml) 要求 `torch>=2.4`、`transformers>=4.53`，上述组合满足声明。保留 `uv pip check` 及安装后的 HIP 检查，防止依赖解算改变运行后端。若改用其他已验证的 ROCm 包，先同步版本断言和环境记录。

[上游快照](https://github.com/kirillTerra/split-prefill/blob/22de30d112c43f132ace0f6ac756acc022bdd5a6/splitprefill/cache.py) 按 Tensor 克隆循环状态。[5.12.0 的缓存定义](https://github.com/huggingface/transformers/blob/v5.12.0/src/transformers/cache_utils.py#L862-L866) 符合这一假设，仍需实测。上游锁文件中的 5.16.1 已改为字典，避免直接在上游目录执行 `uv run`。首轮不引入 FLA 或 causal-conv1d。若需适配，在本项目内统一转换状态字段并重跑 A，不在不同实验中分别打补丁。

## A3　实现最小状态接口

在 `noa_r0/` 与 `tests/` 添加空的 `__init__.py`。用 `__main__.py` 和标准库 argparse 接收下文的命令。入口统一对本批输出目录执行 `mkdir(parents=True, exist_ok=True)`，已有同名结果时停止，避免混写。默认 batch=1、seed=42、模型 eval、inference_mode、无采样，文本输入无 padding。

**共用记录**　用 `a/manifest.json` 保存一次运行环境，各阶段的 status 只记录本批输入标识、计数、门槛和结论。对冻结样本、划分和代码版本做校验，不给每个派生表建立哈希链。B、C、D 将发现按阶段写入同一份 `$RUN/report.md`。保留逐例原始结果，可从原始记录重建的图表按需生成。

| 文件与接口 | 实现要求 |
| --- | --- |
| `runtime.py · load(config)` | 调用上游 `ModelConfig.load`、`splitprefill.model.load`，返回 model、tokenizer。验证权重在 GPU 上，读取文本配置，保存实际 dtype、设备、层类型和注意力实现。 |
| `runtime.py · prefill(ids)` | 接收一维整数 ID 序列，构造 [1,T] 的输入。用上游 `new_cache` 新建空缓存，从位置 0 一次前向，`use_cache=True`、`logits_to_keep=1`。返回未经问题续写的活缓存。 |
| `runtime.py · snapshot(live), restore(kv, rec)` | 封装上游同名快照与 `build_cache(model, kv=…, rec=…)`。两个入参均为 CacheSnapshot，各取一个通道。按层号深拷贝 K/V、GDN 矩阵和 Conv 历史。恢复后检查层集合、形状、dtype、device、初始化标记和 KV 长度，禁止共享可写存储。 |
| `runtime.py · probe(live, ids, feed)` | 从当前 KV 长度继续，默认逐 Token 前向。每次使用返回的缓存，位置从当前长度递增。另支持一次输入完整问题的 chunked 对照。返回最后一个问题 Token 之后的全词表 FP32 logits 和更新后缓存。不得取预填充时的 logits。 |
| `check.py`、`tests/test_a.py` | 实现带 KV 自检、快照隔离测试和耗时采集。校验失败明确报告样本、模式与层号，返回非零。 |

**文本位置**　记录实际加载的类，要求 [Qwen3_5ForCausalLM + Qwen3_5TextModel](https://github.com/huggingface/transformers/blob/v5.12.0/src/transformers/models/qwen3_5/modeling_qwen3_5.py#L1613-L1644)。多模态外壳不在本实验范围。每次前向根据本组逻辑起点 t 和输入长度 n 显式传入形状 [1,n] 的 `position_ids=arange(t,t+n)[None,:]`，放在输入设备上。校验前后 KV 长度为 t 和 t+n，并以同一缓存副本对照模型默认推导的位置。该版本文本路径不使用多模态 `rope_deltas` 或独立的 `cache_position` 参数。上游原样复现与 NOA 运行时的结果分开记录。

对照[目标配置](https://huggingface.co/Qwen/Qwen3.5-4B/blob/851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a/config.json)核查 32 层中有 8 层完整注意力、24 层 GDN。完整快照必须包含 8 对 K/V 和 24 对非空 GDN/Conv。恢复两份副本，只推进一份，另一份及源快照的长度和内容必须不变。模拟漏掉任一层、Conv 为空和交换后长度错误，测试均须识别。

## A4　上游最小复现与独立自检

回到本地 NOA 仓库根目录，将 A1 打印的 `RUN_ID=…` 赋值行复制到本地 Bash 执行。A4 至 D 的命令均从本地发起，带引号的 `<<'BASH'` 让 `$RUN` 在容器内展开。重新打开终端时恢复同一个 `RUN_ID`。切换模型、依赖或输入划分则另建运行目录。命令失败时先保留输出，若尚未生成报告，在容器的 `a/status.json` 手工记录失败步骤、报错、已用时间和处置。禁止在旧目录混写两次结果。

```bash
bash research/scripts/run.sh "${RUN_ID:?请设置 A1 的运行 ID}" <<'BASH'
test ! -e "$RUN/a/requirements.txt"
uv pip freeze > "$RUN/a/requirements.txt"
git -C upstream/split-prefill rev-parse HEAD > "$RUN/a/upstream.txt"
cp configs/4b.yaml "$RUN/a/config.yaml"
python upstream/split-prefill/run.py verify --config configs/4b.yaml --out "$RUN/a"
python upstream/split-prefill/run.py battery --config configs/4b.yaml --n 3 --seed 42 --out "$RUN/a"
python upstream/split-prefill/run.py stateswap --config configs/4b.yaml --n 3 --seed 42 --out "$RUN/a"
python -m unittest tests.test_a -v
python -m noa_r0 check --config configs/4b.yaml --run "$RUN" --seed 42
BASH
```

核对 `a/qwen35-4b/` 中的 `verify.csv` 和各任务的 `summary.csv`、`aggregate.csv`。按上游 [实验入口](https://github.com/kirillTerra/split-prefill/blob/22de30d112c43f132ace0f6ac756acc022bdd5a6/splitprefill/experiments.py)，verify 检查所选 feed 的最大 logit 差大于 0.5。battery 对三个任务分别核对 3 个样本 × 3 种模式，stateswap 核对 3 个样本 × 4 种来源组合。记录检索值与回答语言各跟随哪个通道。样本少，仅报告差异，不用论文准确率作通过线。

**NOA 自检**　上游 verify 没有携带完整 KV。另取 `kv_retrieve` 前 3 例，固定模板、分词结果和非空问题，在两种 feed 下分别执行以下比较。记录逐例最大绝对 logit 差，所有张量必须有限。以下数值是首轮拟定的验收阈值，运行前冻结。

1. 使用同一前缀预填充的活缓存，直接续写问题作为参考。再从问题输入前的快照恢复，在相同分块方式下续写两次。K/V、GDN、Conv 恢复瞬间须逐元素相同，两次输出相对参考的最大绝对差均不超过 `1e-4`。不混用整串计算和分段计算的数值基准。
2. 保持完整 KV 和 Conv 相同，用 `zero_recurrent` 清零 GDN 后重复两次。至少一例的两次最大绝对差均须大于 `max(1e-3, 10 × 该例恢复误差)`。若无变化，检查初始化标志与续写路径，不能解释为模型不依赖循环状态。
3. 问题续写固定为 tokenwise，必须通过上游 verify、完整恢复与扰动检查。chunked 仅在该模式的 verify 和两项带 KV 自检也通过时可用于 D 的历史接续。对准备使用的多 Token 块长再做一次活缓存与恢复副本同分块对照，检查块末状态及后续探测输出。单 Token 尾块走单步路径。将每种模式和验证过的块长写入 `a/checks.json`。失败时禁用相应模式，不影响从空缓存整段预填充。

## A5　验收与交接

- `a/manifest.json` 记录 run ID、硬件、ROCm 与 Python 版本、模型和分词器 revision、上游 SHA、依赖快照位置、种子、feed、阈值，以及容器实际运行的源码和配置文件 SHA-256。交接时将这些哈希与本地提交核对，不能只用本地 HEAD 代表同步内容。
- 后续各批次记录当批源码哈希。允许增加阶段模块、测试与命令入口。修改共享状态逻辑、模型配置或依赖后，须重新验证受影响的阶段，禁止沿用失效的通过记录。
- `a/checks.json` 保存上游样本数、每个样本两种 feed 的恢复差与扰动差、快照隔离和失败原因。用 `a/status.json` 给出 `pass`、`blocked` 或 `invalid` 与依据。后续阶段只接收 `pass`。
- `a/timing.csv` 至少覆盖 256、4096 及 B 最长历史 4864 Token 与同一个短问题。预热一次，重复三次，GPU 同步后分段计时，记录预填充、快照、恢复、续写中位耗时及峰值显存。为 C 另测带问题和最多 32 个生成 Token 的总长度上限。D 单独按实际历史接续模式估时，不能拿空缓存预填充吞吐代替。
- **预算判定**　每例耗时按原始、编辑后各一次预填充与快照，加四次独立恢复与问题续写估算。按长度就近向上匹配计时档，长于已测范围的单列并补测。分别求和 360 个矩阵样本和 `5 × N` 个距离样本（首轮预估每类 10 个基础样本，合计 N=20）。逐头统计共用距离样本，不再计一轮推理。在 `a/status.json` 记录长度假设、N、两项总耗时、为冒烟与真实轨迹预留的机时及剩余可用机时。两项总和须落在扣除预留后的机时内。B 冒烟后用实际分布和完整单例耗时重新估算再放量。
- 全部必需自检和上游输出检查通过且能在 1–2 周总预算内完成，进入 B。环境或成本受阻记 `blocked`，按 A1 转 R1。自检失败记 `invalid`，修正后重跑，不能把无效观测作为负结果提交。
