# R1-1A 纯 Go CPU 实验平台实现规格

本阶段只实现并验证 R1 的本地 Go 实验平台、10 项自检/数值标定和三例真实模型冒烟，**不运行 R1-1B 正式复核矩阵，也不读取或预测 C 的 6 个留出任务**。实现者可据此直接开发；完成后停在 R1-1A 验收，不自动进入 R1-1B。

总体阶段、技术预检和统计口径见 [R1 总体方案](overview.md)。本文件中的相对路径若无特别说明，均相对 NOA 仓库根目录或容器 `$HOME/noa-research/`；`yuuka` 路径相对固定版本 `yuuka@8d76d5e236da3934d12b7eb197acf0868c4eacf4`。

## 0. 范围、依赖与初始条件

- **代码边界**：本地只编辑与同步源码，测试、构建、标定和模型实验均在 AI 容器执行。在 NOA 新增独立 Go 模块 `research/r1/`，通过 Go workspace 引用既有 `yuuka`；不修改 `yuuka` 生产代码、`yuuka/go.mod`、NOA 根 `go.mod`、R0 `research/noa_r0/`、`research/tests/`、`configs/`、`runs/20261215T060127Z`、`docs/r0/` 或 `docs/r0/results/`。不改 `.gitignore`，不推远程，不在容器提交或改动源码。
- **依赖**：Go 1.27.3（本地）或 1.27.4（容器）；`yuuka@8d76d5e2`；已有 GGUF 权重，不重新下载、不启用 llama.cpp、不做 HIP、不实现 L1/自适应修复。
- **初始条件**：`yuuka` 本地和容器均已在 `main = 8d76d5e2` 且 clean；容器有 `/data/models/qwen3.5/Qwen3.5-4B-Q4_K_M.gguf` 和 `/data/models/qwen3.6/Qwen3.6-35B-A3B-UD-IQ2_XXS.gguf`；R0 运行目录 `~/noa-research/runs/20261215T060127Z` 只读。
- **交付物**：可编译的 `research/r1` 模块及单元测试、`research/scripts/r1-sync.sh` 与 `r1-run.sh`、F16/F32 两套通过的 `selfcheck` 输出、3 例 `smoke` 输出及通过 `verify` 的独立回读结果、R1-1A 验收记录（本地源码提交/哈希与容器运行 ID）。不生成正式 R1 结论或文档结果页。

## 1. 目录布局与模块边界

```text
research/r1/
├── go.mod                              # module github.com/Grosser-Kurfuerst/NOA/research/r1
├── cmd/r1lab/main.go                   # CLI：inspect / selfcheck / smoke / run / verify
├── internal/modelio/
│   ├── model.go                        # GGUF + tokenizer 加载、模型/模型元信息与哈希
│   ├── layout.go                       # 循环快照布局、GDN/Conv 维度、层号与头数
│   └── model_test.go
├── internal/statekit/
│   ├── snapshot.go                     # Snapshot 解析、SHA-256、逐层/逐头相对 Frobenius
│   ├── kv.go                           # KV 行拷贝、删块、Δ-RoPE 与校验
│   ├── fourgroup.go                    # A/B/C/D 独立状态构造与隔离校验
│   ├── statekit_test.go
│   └── rope_test.go
├── internal/metrics/
│   ├── logits.go                       # 稳定 log-softmax、KL、Top-1、加性预测
│   ├── stats.go                        # G、I、分组统计与按任务 bootstrap
│   └── metrics_test.go
├── internal/harness/
│   ├── cases.go                        # R0 case JSONL 只读加载、schema/边界校验
│   ├── generate.go                     # 贪心解码循环与生成字段校验
│   ├── run.go                          # 单例四组执行、顺序/重复/状态统计
│   ├── output.go                       # JSONL/CSV/二进制 logits、manifest、status
│   ├── budget.go                       # 预算估算、硬上限与停止规则
│   └── harness_test.go
├── internal/verify/
│   ├── verify.go                       # 独立回读/指标复算（纯标准库）；可选 yuuka 公开包重放
│   └── verify_test.go
├── internal/selfcheck/
│   ├── selfcheck.go                    # 10 项自检与 fixture
│   ├── calibrate.go                    # 数值控制组、阈值冻结、F32/F16 对照
│   └── selfcheck_test.go
└── internal/testutil/
    └── model.go                        # 测试用极小模型/伪状态辅助（不导生产逻辑）
research/scripts/
├── r1-sync.sh                          # 单向镜像 research/r1 -> 容器 ~/noa-research/r1
└── r1-run.sh                           # 先 r1-sync.sh，再在容器 Go 模块目录执行 stdin Bash
```

**依赖方向**：`cmd/r1lab` 只依赖 internal 包；`internal/harness` 可依赖 `modelio/statekit/metrics`；`internal/selfcheck` 可依赖前四者；`internal/verify` **禁止导入 NOA 的** `modelio/statekit/metrics/harness`，文件/指标复算路径只用 Go 标准库与外部文件格式；仅 `--replay-case-count >0` 的模型重放路径允许使用 `yuuka` 公开包（`gguf`、`model/qwen35`、`tokenizer`、`backend/cpu`、`memory`）并自行重写最小状态构造/KV 删除/Δ-RoPE/贪心循环，避免复用被验实现掩盖错误。`internal/metrics`、`internal/statekit` 不依赖 `harness`。

**go.mod**：

```go
module github.com/Grosser-Kurfuerst/NOA/research/r1

go 1.27.3

require github.com/yuuka-ai/yuuka v0.0.0
```

不在 `go.mod` 写死机器相关的 `replace` 路径，不提交机器相关的 `go.work`；除 workspace 内的 yuuka 外不引入任何外部 Go 依赖（因此不产生额外 `go.sum` 条目）。本地在 `research/r1/` 生成 `go.work`：

```go
go 1.27.3
use (
    .
    ../../../yuuka
)
```

（实际 `go 1.27.3` 行可省略，由 `go work init . ../../../yuuka` 生成；本地 `go.work` 不提交，同步时排除。）容器在同步完成后于 `~/noa-research/r1/` 执行 `go work init . ../../yuuka`。两端构建都不得访问网络下载 `yuuka`；若 workspace 未配置，`go build` 必须显式失败而不是尝试抓取远端。

## 2. 模型、分词器与布局封装（`internal/modelio`）

### 2.1 加载与检查

```go
type ModelInfo struct {
    Path            string
    SHA256          string
    GGUFVersion     uint32
    Architecture    string
    Quantization    string
    Config          qwen35.Config
    FullLayers      []int
    RecurrentLayers []int
    VocabSize       int
    EOS             int32
    TokenizerModel  string
    TokenizerPre    string
    TemplateSHA256  string
    YuukaCommit     string
}

type Loaded struct {
    Reader    *gguf.Reader
    Model     *qwen35.Model
    Tokenizer *tokenizer.Tokenizer
    Info      ModelInfo
    Layout    SnapshotLayout
}

func LoadModel(path string) (*Loaded, error)
func (m *Loaded) Close() error
func InspectModel(path string) (ModelInfo, SnapshotLayout, error)
```

实现顺序与必须检查项：

1. `gguf.Open(path)`；读取 `general.architecture`，仅接受 `qwen35` 与 `qwen35moe`（R1 不使用 `qwen4exp`）；读取 `general.file_type` 并自行映射已知 GGUF file_type 标签，未知值原样记为 `file_type_<N>`（不猜测量化名、不改用文件名替代）；完整文件 SHA-256 分块计算（不加载第二份权重到内存）。
2. `tokenizer.NewFromGGUF(reader)`；要求 `tok.EOSToken() >= 0 && int(tok.EOSToken()) < tok.VocabSize()`；`TokenizerModel`/`TokenizerPre` 直接从 GGUF 元数据读取 `tokenizer.ggml.model`/`tokenizer.ggml.pre`（yuuka 对应字段未导出）；记录 `VocabSize`、EOS、chat template 原文 SHA-256（不执行模板）。分词器与模型必须来自同一 GGUF reader。
3. `qwen35.Load(reader)`；检查 `model.Config.VocabSize == tok.VocabSize()`；检查 `reader.Tensors()` 中每个 tensor 的 `DType.Supported()` 为真，否则返回带 tensor 名和 dtype 的 `ErrUnsupportedModel`。不得吞掉 `qwen35.Load` 的 shape/缺失 tensor 错误。
4. 计算 `FullLayers = cfg.FullAttentionLayers()`、`RecurrentLayers` 为其补集；禁止硬编码 4B 的 32/8/24 或 35B 的 40/10/30；所有下游逻辑从 `Config` 派生。
5. `TemplateSHA256` 对 `tok.ChatTemplate()` 做 SHA-256；`YuukaCommit` 从编译期 `-ldflags` 注入或 `debug.ReadBuildInfo`/独立常量记录，运行 manifest 同时写源码目录 `git rev-parse HEAD`（本轮固定 `8d76d5e2`；若容器源码目录缺失则记空并让运行 `blocked`，不得从 GitHub 拉取）。
6. `LoadModel` 不执行任何前向；`Close` 关闭 reader，调用后不得再访问模型指针。

**禁止**：在模型加载后修改 `model.Config`、权重切片、`Output`、`Embedding` 或任何 `Layer` 字段；所有 group 共享同一只读 `Model`。

### 2.2 循环快照布局

`yuuka/model/qwen35/state.go:175` 的 `State.Snapshot()` 只序列化非 nil 的 `rec` 层，顺序为模型层号升序；每层先 `Conv`（长度 `(SSMConvKernel-1) * (2*SSMGroupCount*SSMStateSize + SSMInnerSize)` 个 float32），再 `S`（长度 `SSMInnerSize * SSMStateSize` 个 float32），小端 float32。R1 必须独立计算并校验，不能依赖 `Restore` 的长度检查作为语义校验：

```go
type RecurrentSlot struct {
    Layer int
    ConvOffset, ConvLen int // float32 元素偏移/长度
    SOffset, SLen       int
}
type SnapshotLayout struct {
    Slots          []RecurrentSlot // 仅循环层，按 Layer 升序
    Elements       int             // float32 元素总数
    Bytes         int
    Rank          int // SSMTimeStepRank，也是 GDN Value 头数
    StateSize     int // SSMStateSize
    GDNHeads      int // len(RecurrentLayers) * Rank
    ConvLayers    int // len(RecurrentLayers)
    TopHeads      int // ceil(0.05 * GDNHeads)
}

func BuildSnapshotLayout(cfg *qwen35.Config) (SnapshotLayout, error)
```

- 校验 `cfg.SSMInnerSize == cfg.SSMTimeStepRank*cfg.SSMStateSize`（yuuka `config.go:248` 已校验，但布局计算再次显式检查），`SSMConvKernel >= 2`。
- `ConvLen`/`SLen` 用模型配置推导；4B 预期是每循环层 `Conv=24576`、`S=524288` float32，总 `len(st.Snapshot()) == 52,690,944`（约 50.25 MiB），24 个 GDN 层、768 个 GDN 头（每头 128×128）与 24 个 Conv 向量；35B 预期 30 个循环层、960 个 GDN 头与 30 个 Conv 向量，`Bytes == 65,863,680`。这些数值只作为测试断言，不在运行逻辑中写死。
- `TopHeads` 与 R0 的 4B `39 = ceil(0.05*768)` 一致；35B 为 `48 = ceil(0.05*960)`。并列排序固定按 `(layer 升序, head 升序)`。
- `len(st.Snapshot())` 若与布局不符，立即 `ErrInvalidState`；`Restore` 前由 NOA 再次校验长度。

## 3. 状态算法与四组构造（`internal/statekit`）

### 3.1 KV 行访问约定

`yuuka/model/qwen35/kv_pool.go` 提供：

- `State.Pool() *KVPool`、`State.Table() *memory.Table`、`State.Pos`、`State.Capacity`；
- `KVPool.ReadK(layer int, table *memory.Table, pos int, dst []float32) error`（kv_pool.go:149）
- `KVPool.ReadV(...)`（:154）；`KVPool.WriteRow(layer, table, pos, k, v)`（:131）；
- `layer` 是**模型绝对层号**（`forwardFullAttention(index=...` 中 `index` 为 `m.Layers` 下标），遍历 `cfg.FullAttentionLayers()`，不能按 full-attention 子序号索引；
- `rowOffset` 内部通过 `table.Map(pos)` 定位物理块；`KVPool.CopyBlock` 只作用于同一个 pool 的块号，不能跨 State 复制，也没有行级删除/重排 API；
- `memory.Table` 只有覆盖/分配/前缀拆分等操作（`memory/memory.go:180-340`），没有删除中间位置或重排 API。

因此 R1 **不修改 yuuka**，由 NOA 新建紧凑目标 State，再经公开 `ReadK/ReadV/WriteRow` 逐行复制。所有 KV 操作必须遵守：

1. 源 State 只读；不得对源 State 调用 `Forward`、`Step`、`Prefill`、`Reset`、`SetPos` 或写入其 pool/table。
2. 目标 State 必须是新 `qwen35.NewStateWithFormat(cfg, capacity, format)`（state.go:50），拥有独立 pool/table/rec/scratch；不得与任何组或源共享指针。
3. `ReadK/V` 解码为 float32，`WriteRow` 依目标格式重新编码。F32 与有限 F16 在未旋转处须逐位往返，覆盖负零和次正规值。旋转部分另按 #4 检查。Q8_0 不在 R1 范围。F16 逐位不变量失败要排查并复验，不以 F32 结果代替。
4. 每次操作显式检查 `src.Pos`、`dst.Pos`、`dst.Capacity`、层号、`k/v` 长度、非有限值（读到 NaN/Inf 立即失败）。

### 3.2 构造签名与函数

```go
type KVRequestSpec struct {
    PLen, Delta, SLen int // P/X/S 长度；X 可为 0，S 可为 0
    QLen, MaxNewTokens int // 用于容量上限检查；probe-only 时 MaxNewTokens=0
    Capacity int // 目标组容量，必须 >= PLen+SLen+QLen+MaxNewTokens 且 <= cfg.ContextLength
}

type DropStats struct {
    PLen, Delta, SLen int
    TargetLen int // PLen+SLen
    FullLayers int
    CopiedPrefixRows int
    CopiedSuffixRows int
    Rotated bool // delta>0 且 SLen>0
    RotatedRows int // fullLayers * SLen when Rotated
    RotatedDims int // cfg.RoPEDim
}

func NewGroupState(cfg *qwen35.Config, capacity int, format qwen35.KVFormat) (*qwen35.State, error)
func CloneState(src *qwen35.State, cfg *qwen35.Config, capacity int, format qwen35.KVFormat) (*qwen35.State, error)
func CopyExactKV(dst, src *qwen35.State, cfg *qwen35.Config, srcOffset, dstOffset, n int) error
func CopyDeletedKV(dst, src *qwen35.State, cfg *qwen35.Config, pLen, delta, sLen int) (DropStats, error)
func ApplyDeltaRoPE(keys []float32, cfg *qwen35.Config, delta int) // keys 宽 KVHeadCount*HeadDim，调用 cpu.ApplyRoPE(..., pos=-delta, ...)
```

- `CloneState` 新建同格式、独立 pool/table/rec/scratch 的目标 State（`capacity >= src.Pos` 且 `<= cfg.ContextLength`），用 `CopyExactKV` 复制 `[0, src.Pos)` 的 K/V，再用独立拷贝的 `Snapshot` 调用 `dst.Restore` 并 `dst.SetPos(src.Pos)`；不修改 `src`，不共享指针，用于自检 #2/#9/#10 与 `--share-prefix` 的前缀克隆。

两种复制函数显式接收 `model.Config`（类型为 `*qwen35.Config`），调用前校验配置非空、源与目标同模型同格式、两侧 `Pool().KVDim()` 均等于 `cfg.KVHeadCount*cfg.HeadDim`。层号来自 `cfg.FullAttentionLayers()`，旋转参数来自同一份配置。`State` 和 `KVPool` 均未公开模型配置，禁止反射取私有字段或使用全局默认值。

`CopyDeletedKV` 的精确语义（与 R0 `drop_kv` 一致）：

```text
目标位置 [0, pLen)            <- 源位置 [0, pLen) 原样 K/V
目标位置 [pLen, pLen+sLen)    <- 源位置 [pLen+delta, pLen+delta+sLen)
     K 先复制，再对每个 head 的旋转维应用 R(-delta)（delta>0 才调用 ApplyDeltaRoPE）
     V 原样复制，不旋转
源 X 区间 [pLen, pLen+delta) 不复制；旧后缀之后的源行忽略
```

- 先在函数入口检查 `src.Pos == pLen+delta+sLen`、`dst.Pos == 0`、`src != dst`、`dst.Pool() != src.Pool()`、`dst.Table() != src.Table()`、`pLen >= 0`、`delta >= 0`、`sLen >= 0`、`pLen+delta+sLen == src.Pos`、`pLen+sLen <= dst.Capacity`、层集合大于 0；任意不满足返回 `ErrInvalidEdit` 且不写目标。
- 对所有 `fullLayers` 分配复用的 `kBuf/vBuf`（长度 `cfg.KVHeadCount*cfg.HeadDim`），逐位置 `ReadK/ReadV`→必要时 `ApplyDeltaRoPE`→`WriteRow`。`delta==0` 时**不得**调用 `ApplyDeltaRoPE`，且 `Rotated=false, RotatedRows=0`。
- `ApplyDeltaRoPE` 仅调用 `cpu.ApplyRoPE(keys, cfg.KVHeadCount, cfg.HeadDim, cfg.HeadDim, cfg.RoPEDim, -delta, cfg.RoPEFreqBase)`，要求 `delta >= 0`、`len(keys)==cfg.KVHeadCount*cfg.HeadDim`、`cfg.RoPEDim%2==0 && cfg.RoPEDim<=cfg.HeadDim`。不改变非旋转维（`RoPEDim..HeadDim-1`）和 V；不覆盖 `cfg.RoPESections` 的其它轴（Qwen3.5 纯文本位置各轴相等，`backend/cpu/math.go:44-64` 已按文本 RoPE 实现）。
- `CopyExactKV` 在 `0 <= srcOffset, dstOffset, n`、`srcOffset+n <= src.Pos`、`dstOffset+n <= dst.Capacity` 下逐行复制（不旋转）；用于 A/C 的精确 KV、`CloneState` 和上界校验。
- 调用方在 `CopyDeletedKV`/`CopyExactKV` 和 `Restore` 之后调用 `dst.SetPos(targetLen)`（state.go:165），并检查 `dst.Pos == targetLen`。位置是编辑后逻辑位置 `PLen+SLen`，绝不能是旧长度 `PLen+Delta+SLen`。

### 3.3 状态快照、解析与统计

```go
type SnapshotDigest struct {
    SHA256 string
    Bytes  int
}

func ParseSnapshot(layout SnapshotLayout, raw []byte) error // 只校验长度/布局，不复制
func SnapshotSHA256(raw []byte) SnapshotDigest
func SnapshotEqual(a, b []byte) bool
func GDNHeadRelativeFrobenius(layout SnapshotLayout, oldRaw, exactRaw []byte, layer, head int) (num, den, rel float64, err error)
func ConvRelativeFrobenius(layout SnapshotLayout, oldRaw, exactRaw []byte, layer int) (num, den, rel float64, err error)
func HeadStatsRows(caseID, taskID, kind, model, kvFormat string, distance int, layout SnapshotLayout, oldRaw, exactRaw []byte) ([]StateRow, error)
```

- 快照原始字节在构造四组前复制为独立 `[]byte`（`append([]byte(nil), st.Snapshot()...)`），保存原字节 SHA-256；`Restore` 只读取不改写入参，但 NOA 仍须在组执行结束后复核原始字节和 SHA 不变。
- `GDNHeadRelativeFrobenius` 只解析 `layer` 对应的 `S` 段第 `head` 个 128×128（通用为 `StateSize×StateSize`）矩阵；`ConvRelativeFrobenius` 解析该层 `Conv` 向量；以 float64 累加：`num=sqrt(Σ(old-exact)^2)`、`den=sqrt(Σ(exact^2))`、`rel=num/max(den,1e-8)`（`1e-8` 是与 R0 `relative_frobenius` 相同的分母下限，不是模型噪声阈值）。所有元素必须有限。
- `StateRow`（对应 R0 `states.csv` 字段）：
  `case_id, task_id, kind, distance, model, kv_format, channel ("gdn"|"conv"), layer, head (-1 for conv), num, den, rel`。
  每个循环层输出 `Rank` 条 GDN 行（4B 32 条/层，共 768 条）和 1 条 Conv 行（共 24/30 条）；缺少层/头、重复主键、非有限值一律失败，不得跳过。

### 3.4 四组独立状态构造

```go
type FourGroups struct {
    A, B, C, D *qwen35.State
    Spec       KVRequestSpec
    Drop       DropStats
    OldRecSHA  string
    ExactRecSHA string
}

func BuildFourGroups(
    model *qwen35.Model,
    oldState, exactState *qwen35.State,
    format qwen35.KVFormat,
    spec KVRequestSpec,
) (*FourGroups, error)
```

构造顺序（与 R0 `measure.execute_case` 一致）：

```text
cfg = model.Config
oldState   = prefill(model, P + X + S)       // 一次整段前向，源状态只读
exactState = prefill(model, P + S)            // 一次整段前向，源状态只读
oldRec   = oldState.Snapshot()          // 校验布局长度；复制为独立字节
exactRec = exactState.Snapshot()
A = NewGroupState(cfg, cap, format); CopyExactKV(A, exactState, cfg, 0, 0, PLen+SLen); A.Restore(exactRec); A.SetPos(PLen+SLen)
B = NewGroupState(cfg, cap, format); CopyDeletedKV(B, oldState, cfg, PLen, Delta, SLen); B.Restore(exactRec); B.SetPos(PLen+SLen)
C = NewGroupState(cfg, cap, format); CopyExactKV(C, exactState, cfg, 0, 0, PLen+SLen); C.Restore(oldRec); C.SetPos(PLen+SLen)
D = NewGroupState(cfg, cap, format); CopyDeletedKV(D, oldState, cfg, PLen, Delta, SLen); D.Restore(oldRec); D.SetPos(PLen+SLen)
```

必须校验：

- `oldState.Pos == PLen+Delta+SLen`、`exactState.Pos == PLen+SLen`、`QLen > 0`；目标容量 `Capacity >= PLen+SLen+QLen+MaxNewTokens` 且不超过 `cfg.ContextLength`；源/目标 `Pool().Format()` 与传入 `format` 一致；所有四个状态指针、`Pool()`、`Table()` 两两不同。
- 构造前记录 `oldRec`/`exactRec` 的 SHA-256 与源 KV 摘要；构造后再次核对源 `Pos`、快照字节哈希和源 KV 行摘要未变（`KVStateDigest` 见下文）；任一变化返回 `ErrSourceMutated`。
- `B`/`D` 各自从 `oldState` 独立复制，不共用中间可写缓存；自检 #6 要求 `B` 与 `D` 的 KV 行、`A` 与 `C` 的 KV 行逐位相同。生产路径可选做一次行摘要校验，失败即 `invalid`。
- `FourGroups` 的释放只丢弃引用（Go GC）；不对共享只读 `Model` 或源状态调用 `Reset`。若运行器需要显式释放 KV 内存，可在确认不再使用后丢弃引用并等待 GC；不得在组之间复用 `State`。

**源状态只读摘要**：

```go
func KVStateDigest(st *qwen35.State, cfg *qwen35.Config) ([32]byte, error)
```

按 `FullLayers` 升序、位置 `0..st.Pos-1`、每层先全部 K 后全部 V，将 `ReadK/ReadV` 解码出的 float32 按大端/小端固定约定写入 SHA-256；与 `st.Pos`、层号集合一起使用，任何源被修改都会导致摘要变化。源状态不作为组使用；执行四组前向只针对 A/B/C/D 的新状态。

## 4. 首步 logits、KL/交互指标与完整生成

### 4.1 问题探测

```go
type ProbeResult struct {
    FirstLogits []float32 // 独立拷贝，长度 VocabSize
    QuestionStart int
    KVLengthAfter int
    ProbeSeconds float64
}

func ProbeQuestion(model *qwen35.Model, st *qwen35.State, queryIDs []int32) (ProbeResult, error)
```

- 前检查 `st.Pos == PLen+SLen`，`QLen > 0`，`st.Pos+len(queryIDs) <= st.Capacity`；记录 `QuestionStart`。
- 对 Q 输入使用 `model.Forward(queryIDs, st)` 或 `model.Prefill(queryIDs, st, true)`；Qwen35 CPU `Forward/Prefill` 内部本来就逐 Token 循环（`forward.go:30-37,60-67`），`wantLogits=true` 只在最后一个 Q Token 计算 LM head（`forward.go:34,149`），与 R0 tokenwise 输入 Q 的数学路径相同。调用后检查 `st.Pos == QuestionStart+QLen`，`len(logits)==cfg.VocabSize`，全部有限；**立刻复制** `append([]float32(nil), logits...)`，因为返回值是 `st.scratch.logits` 的别名（`forward.go:11-12`），下一次前向会覆盖。
- 首步 logits 在任何后续生成/Step 之前保存到内存和输出（见第 6 节 `logits/`），生成使用同一份拷贝的 argmax 作为首个 Token，绝不从生成后的 logits 反推首步指标。

### 4.2 KL、Top-1 与交互指标

```go
func Top1(logits []float32) (int32, error) // 并列取最小下标
func LogSoftmaxFP64(logits []float32) ([]float64, error)
func KL(ref, other []float32) (float64, error) // KL(p_ref || p_other)，第一参数为参照
func AdditiveLogits(a, b, c []float32) ([]float32, error) // z_add=(B+C)-A，FP32 运算
func ComputeCaseMetrics(logits map[string][]float32) (CaseMetrics, error)
```

契约：

- 四组向量必须同长、非空、全部有限；`ComputeCaseMetrics` 要求集合恰为 `A/B/C/D`；使用 `E_g = KL(p_A || p_g)`，`E_A` 必须为 `0`、Top-1 一致标记 `A=0`。
- `KL` 在 Go 内以 float64 做稳定 log-sum-exp 与求和（logits 为 float32 输入）；数学公式与 R0 `util.kl_divergence` 相同，但因求和顺序/精度不同不承诺与 torch FP32 位相同。结果必须有限且 `>= -1e-12`；极小负舍入按 `0` 记录，`CaseMetrics.NegativeClamps` 累计所有 KL/加性 KL 的钳制次数并写入 `paired.csv` 的 `negative_clamps` 整数列（小于 `-1e-12` 显式失败，不静默钳制）。
- `kv_increment = E_B - E_A`、`rec_increment = E_C - E_A`、`joint_increment = E_D - E_A`；`I = E_D - E_B - E_C + E_A`；`G = E_D - E_C`（同时输出 `kv_restore_delta=G`）；主效应按总览第 3.2 节从各组 KL 推导，先冻结四组定义，不改变符号约定。`E_A=0` 时 `I` 与 R0 `interaction_effect` 一致。
- 加性诊断：`z_add = (z_B + z_C) - z_A` 在 float32 逐元素计算（与 R0 `diagnostics.additive_logits` 的 FP32 顺序一致）；`kl_D_to_add = KL(p_D || p_add)`，`kl_A_to_add = KL(p_A || p_add)`；两列均非负，负舍入按上述规则处理并记录。
- 核心指标测试（无模型）：四组相同→A/B/C/D KL=0、Top-1 一致；交换 B/C→I 不变、单通道/M 值互换；`z_A=z_C=z_D=(0,0), z_B=(ln 3,0)` 时两加性 KL 约 `0.143841`（绝对容差 `1e-6`，FP64 独立计算）；`z_A=z_C` 且 `z_D=z_B` 时 `z_add=z_B=z_D`、`kl_D_to_add=0`；`z_B-z_A=-(z_C-z_A), z_D=z_A` 时 `I<0` 而两列约 0；形状不等、空向量、NaN/Inf 必须报错。
- 按任务汇总使用中位数/均值与原始分母；R1-1B 的配对 95% CI 按 `task_id` 整体 bootstrap，单任务分层仅列配对差（固定 seed 42，重采样次数写入 manifest；不混入其它任务）；不对任何指标使用 R0 `τKL≈0.002371` 分类或显著性判断。R1 自有的数值控制包络只作为执行/格式噪声描述，不替代任务统计。

### 4.3 完整贪心生成

不复用 `engine.Engine.Generate`（它绑定内部单个可变 runtime，会 `Reset` 并隐藏 state，不适合四组独立状态）。在 `internal/harness/generate.go` 实现最小循环，严格保持 R0 `generate.py` 的字段语义：

```go
type GenOptions struct {
    MaxNewTokens int // 默认 32，必须 >=1
    // R1 仅支持 tokenizer EOS 作为停止 Token；显式额外 stop token 暂不支持，传非空即返回错误
    StopTokens []int32
}

type GenResult struct {
    FirstTokenID    int32
    GeneratedIDs    []int32 // 含结尾 EOS（若命中）
    AnswerIDs       []int32 // 去掉结尾 EOS
    GeneratedTokens int     // len(GeneratedIDs), >=1
    AnswerTokens    int     // len(AnswerIDs)
    EOSHit          bool
    StopReason      string // "eos" | "max_new_tokens"
    Text            string // tokenizer.Decode(AnswerIDs)，无答案时 ""
}

func GenerateGreedy(model *qwen35.Model, tok *tokenizer.Tokenizer, st *qwen35.State, firstLogits []float32, opts GenOptions) (GenResult, error)
func ValidateGenResult(res GenResult, maxNew int) error
```

循环伪代码：

```text
validate firstLogits length == vocab, all finite; st.Pos == qEnd; MaxNewTokens >= 1
logits = copy(firstLogits)
generated = []
for step := 0; step < MaxNewTokens; step++ {
    tokID = engine.Argmax(logits)  // 并列取最小下标，engine/sampling.go:61
    if tokID out of vocab -> error
    generated = append(generated, tokID)
    if tokID == tok.EOSToken() {
        stopReason = "eos"; break
    }
    if step == MaxNewTokens-1 {
        stopReason = "max_new_tokens"; break
    }
    next, err := model.Step(tokID, st) // 或 Forward([]int32{tokID}, st)
    if err != nil -> error
    validate len(next)==vocab && all finite
    logits = copy(next)
}
```

- 生成的 `GeneratedIDs` **包含**最后一步 EOS；`AnswerIDs=GeneratedIDs[:-1]`（EOS 命中时）否则等于全部；`Text=tok.Decode(AnswerIDs)`，无答案时 `""`；`EOSHit = len(generated)>0 && generated[len-1]==tok.EOSToken()`；`(StopReason=="eos") == EOSHit` 必须成立；`max_new_tokens` 时 `GeneratedTokens==MaxNewTokens && !EOSHit`；`AnswerTokens==GeneratedTokens-(1 if EOSHit else 0)`；`GeneratedTokens>=1`（即使首 Token 是 EOS）。与 R0 `_validate_behavior_generation_fields` 规则一致。
- 每步前向检查 `st.Pos` 按 Step 次数递增、不越过容量；不得把 EOS 再输入模型；不得在 EOS 后继续解码。
- 生成前先复制并保存首步 logits；生成使用该拷贝的 argmax 作为第一个 Token；不得用生成后的缓存重新探测 Q。
- `max_new_tokens` 与 EOS 两种停止路径都要有单元测试（覆盖首 Token EOS、最后一步正好 EOS、`MaxNewTokens=1`、非 EOS 截断、非有限 logits、越界 token）。
- `internal/harness/run.go` 统一提供两种模式：`probe`（只计算首步 logits/KL/交互与状态统计，不生成，用于 B2/B3/Position）与 `generate`（首步 logits 后继续完整生成，用于 C/Behavior）；模式写入 manifest 与每组行，不允许 probe 模式伪造生成字段。`first_token_id` 在所有模式均记录为首步 logits 的 argmax；probe 模式明确输出 `generated:false`、`generated_ids:[]`、`answer_ids:[]`、`generated_tokens:0`、`answer_tokens:0`、`eos_hit:false`、`stop_reason:""`、`text:""`，不得用 `null` 或占位 Token 冒充生成。

## 5. 样本输入校验（`internal/harness/cases.go`）

R1 直接读取 R0 冻结的 `cases.jsonl` 中的 explore 样本，**不重新构造样本、不改写 R0 样本文件**。读取器按 `--cases` 文件与 `--case-ids` 选定行，保留原始 JSON 行用于输出核对。

必需校验（全部显式失败，不跳过）：

1. 打开前检查规范化路径及实际指向，只允许当前阶段的探索文件（见[总览第 4.1 节](overview.md)）或自检专用 fixture。禁止读取留出文件。逐行校验 JSON，`case_id` 非空且匹配 `^[A-Za-z0-9][A-Za-z0-9._-]*$`，`task_id` 非空，`split == "explore"`。拒绝缺失、重复、留出标识和其他 split。
2. `prefix_ids/removed_ids/suffix_ids/query_ids` 必须存在且为一维整数数组；`removed_ids`/`suffix_ids` 可为长度 0（`delta=0`/`d=0`），`query_ids` 必须非空；`prefix_ids` 允许非负长度；所有 ID 在 `[0, vocab)`；不得重复 `case_id`。
3. 若行含 `delta`/`d`，必须分别等于 `len(removed_ids)`/`len(suffix_ids)`；`kind/family/direction/position/task_id` 等元数据按存在字段原样保留到输出；`gold/stale` 等仅用于后续 R1-1B 评分，R1-1A 不得改写或预测它们。
4. 序列长度上限：`len(P)+len(X)+len(S) <= cfg.ContextLength` 且 `len(P)+len(S)+len(Q)+maxNewTokens <= cfg.ContextLength`；`Capacity` 取满足下界的最小值（目标组容量），有效输入超过模型容量时记 `blocked` 并报出 case 与长度，字段与实际长度不符记 `invalid`；不允许静默截断。
5. 模型加载前校验路径、JSON 结构、字段类型、ID 唯一性与选择完整性。选定集合为空、请求 ID 缺失或结构不合法返回 `ErrInvalidCases`。依赖模型词表和容量的检查在读取配置后、第一次前向前完成。任何阶段失败均遵循第 9 节。

## 6. CLI、参数与结果字段（`cmd/r1lab`）

统一约定：创建输出的命令（`selfcheck`/`smoke`/`run`）的 `--out` 必须是**不存在**的目录（`os.Mkdir` 成功后才写；已存在立即返回 `ErrOutputExists`，退出码 3）；`inspect --out FILE` 文件也不得已存在；`verify --out DIR` 指向**已存在**的只读运行目录，仅读取不修改，其结果写到 `--result-out FILE`（不得已存在）或 stdout。所有输入文件只读；日志写 stderr/stdout，不写仓库；成功退出码 0，校验/运行失败 4，预算/前置缺失 5，参数错误 2（与 Go flag 约定一致时在文档记录）。

### 6.1 子命令

```text
r1lab inspect   --model PATH [--out FILE]
r1lab selfcheck --model PATH --out DIR [--kv-format f16|f32] [--seed 42]
                [--max-wall-seconds N]
r1lab smoke     --model PATH --cases PATH --case-ids ID1,ID2,... --out DIR
                --kv-format f16|f32 --max-new-tokens 32 --seed 42
                --mode probe|generate|auto [--state-stats=true] [--max-wall-seconds N]
r1lab run       --model PATH --cases PATH --case-ids ID1,ID2,... --out DIR
                --kv-format f16|f32 --max-new-tokens 32 --seed 42
                --mode probe|generate|auto [--state-stats=true]
                --thresholds FILE --max-wall-seconds N
                [--share-prefix=false]
r1lab verify    --out DIR --model PATH (--thresholds FILE | --recompute-atol X)
                [--replay-case-count 0] [--result-out FILE]
```

- `inspect` 只读加载，输出 `ModelInfo` JSON（可写 `--out` 文件，但不创建目录）；不执行前向。
- `selfcheck` 运行 10 项自检与 F32/F16 标定；只使用固定短 fixture（长度由参数/常量指定，见第 7 节），不读取正式样本；必须全部通过并把 `thresholds.json`/`selfcheck.json` 写入新目录。
- `smoke` 运行指定真实样本（R1-1A 固定三例，见 [总览](overview.md)），默认 `mode=auto`：`kind=="BEHAVIOR"` 或 `case_id` 以 `c-` 开头时完整生成，其余 `probe`；也可显式传 `--mode probe|generate` 覆盖并记录到 manifest。R1-1A 冒烟至少包含一例完整生成；`--case-ids` 必须与 `cases` 中全部匹配且非空。
- `run` 是 R1-1B 正式入口：必须提供 `--thresholds`（来自本次运行同源码、同模型和格式的通过记录），启动前核对 `thresholds` 的 model SHA、yuuka commit、kv_format、源码哈希；预算估算超限即 `blocked`，不加载模型、不写部分结果。R1-1A 阶段实现 `run` 的公共路径但**不执行正式样本**。
- `verify` 默认 `--replay-case-count 0`，只读输出目录与模型元信息完成文件/指标复算，不加载模型权重做前向；`--replay-case-count >0` 时加载模型，按 `cases.jsonl` 输出顺序重放前 N 个探针/生成用例，把首步 logits、生成 Token 和状态行与落盘结果逐项核对；重放使用 `yuuka` 公开包并自行实现最小构造/删除/Δ-RoPE/贪心流程，不导入 NOA 主实现包。重放不得修改 `--out` 任何文件（只写 `verify-result.json` 到 `--result-out` 指定的新路径或 stdout）。正式和冒烟复核必须传 `--thresholds`，核对模型、格式、源码、yuuka 版本与自检通过记录。仅第 10 项内部 fixture 用 `--recompute-atol` 引导复算，值必须等于预先确定的 FP64 验收容差。两项同时给出、同时缺失或试图放宽容差均返回 `ErrInvalidArgs`。

### 6.2 参数与默认值

| 参数 | 默认 | 说明 |
| --- | --- | --- |
| `--kv-format` | `f16` | `f16`/`f32`；与 yuuka 默认 `DefaultKVFormat=KVF16` 一致；自检 #9 同时做 F32/F16 对照；正式 R1-1B 主格式在 manifest 冻结 |
| `--seed` | `42` | bootstrap/固定 fixture 种子；不影响模型贪心确定性 |
| `--max-new-tokens` | `32` | 完整生成上限；R0 Behavior 上限 32 |
| `--state-stats` | `true` | 每例输出 GDN/Conv 相对偏差行（4B 792 行/例；35B 990 行/例） |
| `--mode` | `auto` | `probe`（仅首步）/`generate`（首步+完整生成）/`auto`（`kind==BEHAVIOR` 或 `c-` 前缀为 generate，其余 probe） |
| `--share-prefix` | `false` | 跨样本前缀状态复用优化；仅在自检 #2(b)/#6/#8 逐位通过且显式开启时可用，记录在 manifest；R1-1A 默认关闭 |
| `--max-wall-seconds` | 必填于 `run`；自检/冒烟必须提供或使用保守上限 | 预估 `> limit` 即 `blocked`；中途超过上限在当前样本结束时停止并标 `blocked`，已完成数据保留但不标 `pass` |
| `--thresholds` | 无 | `run` 与非 fixture 的 `verify` 必填，只接受同版通过自检的冻结文件。`smoke` 的外部复核也必须核对对应格式的阈值文件 |
| `--replay-case-count` | `0` | 仅 `verify`：按 `cases.jsonl` 输出顺序重放前 N 个 case 的模型前向；`0` 不做模型前向，仅做文件/指标独立复算 |
| `--recompute-atol` | 无 | 仅内部 fixture 的首次独立复算使用，与 `--thresholds` 互斥，见 #10 |

环境变量：记录 `GOMAXPROCS`、`GOGC`、`GODEBUG`、Go 版本、CPU/内存、`yuuka` commit、`NOA_R1_SOURCE_SHA256`；不读取任何含密钥环境变量。同步脚本按相对路径排序生成模块源码文件清单（每行 `SHA-256  相对路径`，LF 结尾，不含机器本地工作区文件、二进制和产物）。两端逐项核对后，由 `r1-run.sh` 将清单的 SHA-256 导出为 `NOA_R1_SOURCE_SHA256`，随清单存档并写入 manifest。

### 6.3 输出目录与字段

每次运行使用全新目录，例如容器 `$HOME/noa-research/r1-runs/<RUN_ID>/<stage>/`（与 R0 `runs/` 分开）。`manifest.json` 的 `artifact_sha256` 列出除 `manifest.json`/`status.json` 外的文件哈希（避免自引用），`status.json.artifacts` 再补入 `manifest.json` 哈希，形成完整校验链。文件：

| 文件 | 内容与必需字段 |
| --- | --- |
| `manifest.json` | `schema_version`, `stage` (`selfcheck/fixture/smoke/run`), `run_id`, `created_utc`, `model {path, sha256, architecture, quantization, config, full_layers, recurrent_layers}`, `tokenizer {model, pre, vocab, eos, template_sha256}`, `yuuka_commit`, `noa_source_sha256`, `cli_args`, `seed`, `kv_format`, `max_new_tokens`, `mode`, `state_stats`, `share_prefix`, `cases {path, sha256, case_ids, count}`, `thresholds`（`fixture` 和 `smoke` 为 null，`selfcheck` 成功时记录生成文件的路径和 SHA-256，`run` 记录外部冻结来源），`budget`, `environment`, `artifact_sha256`（写完后回填） |
| `cases.jsonl` | 选定输入的原始 JSON 行逐行复制（不改字段）；顺序按 `--case-ids` 或输入文件顺序固定并记录；每行对应一个 `case_id`；若样本来自 R0 冻结文件，记录源文件路径与 SHA-256 |
| `thresholds.json` | 每次 `selfcheck --kv-format` 验证通过后写出一份匹配该格式的冻结文件，包含 `model_sha256`, `yuuka_commit`, `kv_format`, `primary_format_choice`, 10 项自检结果摘要、数值控制组原始值、`noa_source_sha256`、`noise_envelope {logits_max_abs, kl}`、`T_rope`、`T_rope_f16`、`recompute_atol`、负控制标记；文件 SHA 写入 manifest/status；正式 `run` 只读匹配文件，不重新计算或手改阈值 |
| `selfcheck.json` | 10 项逐项 `id/name/pass/raw/controls/threshold_key/notes/elapsed_s`；任一失败总体 `invalid` |
| `groups.jsonl` | 每例×每组一行，必需字段：`case_id, task_id, kind, group (A/B/C/D), generated, first_token_id, preferred_token_A, top1_mismatch, kl_A_to_g, kl (same as kl_A_to_g), question_start_position, kv_len_after_probe, state_pos_after, probe_s, restore_s, generate_s, generated_ids, answer_ids, generated_tokens, answer_tokens, eos_hit, stop_reason, text, mode, error`；probe 模式不得出现 `generated=true`，固定为 `false` 且生成字段为空/0/`""`，`first_token_id` 仍为首步 argmax；结构错误立即失败，不写半行 |
| `paired.csv` | 每例一行；列：`task_id, case_id, kind, delta, d, position, family, direction, split, kl_A, kl_B, kl_C, kl_D, top1_A, top1_B, top1_C, top1_D, preferred_token_A, preferred_token_B, preferred_token_C, preferred_token_D, kv_increment, rec_increment, joint_increment, M_KV, M_S, interaction, G, kv_restore_delta, kl_D_to_add, kl_A_to_add, negative_clamps, question_start_position, prefill_old_s, prefill_edited_s, snapshot_old_s, snapshot_edited_s, drop_s, restore_total_s, probe_total_s, generate_total_s, elapsed_s, error` |
| `states.csv` | 启用 `--state-stats` 时输出：`case_id, task_id, kind, distance, model, kv_format, channel, layer, head, num, den, rel`；逐例数量由布局推导并在 status 记录预期/实际（4B 792，35B 990） |
| `logits_index.json` | 每例每组：`{case_id, group, path, vocab, dtype:"float32-le", bytes, sha256}`；路径相对输出目录 |
| `logits/<case_id>/<group>.f32` | 首步 logits 原始小端 float32，长度 `4*VocabSize`（4B/35B 约 993 KB/组，约 3.97 MB/例/四组）；所有向量非有限即失败；不得存生成步 logits |
| `timing.jsonl`（可选合并） | 每例阶段耗时与 `peak_rss`（如运行器可采集），实际字段写入 manifest 说明 |
| `status.json` | `status` (`pass/invalid/blocked`), `pending_independent_acceptance`（测量通过时必填），`checks`（计数/哈希/配对/非有限/预算等逐项布尔），`counts {cases,groups,paired_rows,state_rows,expected_state_rows,logit_files}`, `failures []`, `budget`, `artifacts {rel: sha256}`（覆盖除 `status.json` 自身外的全部输出文件，包括 `manifest.json`）, `error_class`, `started_utc`, `ended_utc` |
| `verify-result.json` | `r1lab verify` 的独立输出：检查项、`mismatches []`、`status`；不写到原输出目录 |

字段级约束：所有数值列写十进制或 `float64` 可精确读回；JSON/CSV 不得出现 `NaN/Inf` 字符串；`groups/paired` 主键唯一；每例 `A` 的 `kl_A_to_g == 0`、`top1_mismatch == 0`；`question_start_position == len(P)+len(S)`；`kv_len_after_probe == len(P)+len(S)+len(Q)`；完整生成字段通过 `ValidateGenResult`；probe 模式 `generated=false`、`first_token_id` 为首步 argmax、生成字段为空/0 且 `stop_reason/error` 为空；缺失/重复/非法值立即 `invalid`。`status=pass` 仅在全部测量、自检/阈值核对、文件写完且哈希回填一致后写入；独立 `verify` 通过是 R1-1A 最终验收前置。

## 7. 10 项自检与阈值标定（`internal/selfcheck`）

**总原则**：不得沿用 R0 BF16 的 `τKL=0.002371016424149275`、B1 `1e-4/0.002/0.03` 或旧 `τH`。结构性不变量必须**逐位相等**（容差 0）；同路径噪声包络由本轮实测，旋转与复算上限按第 7.1 节预设。将两类检查分别冻结到 `thresholds.json`，记录原始值、样本、环境、源码和模型哈希。冻结后的阈值只用于自检/独立复算和执行噪声描述；R1-1B 仍报告原始 KL/G/I/加性值、任务配对统计与 bootstrap CI，不用阈值宣布显著性。自检使用固定短 fixture（由 Go 分词器对固定中性文本编码后取指定长度，采用 `P=32, X=16, S=32, Q=8` 以及变体 `delta=0`/`S=0`，使单次预填充约 14–36 s；fixture 文本与 token 序列 SHA 写入 `selfcheck.json`），在真实 4B 模型上运行；另配不依赖模型的纯数学/伪模型单元测试。#4 的长位置/大 delta 用合成向量与纯数学参考测试，不要求在实际序列上预填充到 1024；#9(d) 的线程对比只使用 8 Token 固定短输入，避免单线程下长序列预填充过慢。真实模型自检单格式约 6–10 分钟、F16/F32 两格式合计约 15–25 分钟，R1-1A 应留足墙钟；不得用极小随机模型替代真实 4B 的模型路径检查，但极小模型可用于负控制和测试覆盖。

| # | 自检 | 实现步骤 | 通过条件与标定方法 |
| --- | --- | --- | --- |
| 1 | 空删除对照（Δ=0） | 令 `old=exact`（同为 `P+S` 源状态），调用 `CopyDeletedKV(dst, old, cfg, PLen, 0, SLen)` 构造 B/D；构造 A/C；比较所有 full layer 的 prefix/suffix K/V 与源行。 | `DropStats.Delta==0`, `Rotated==false`, `RotatedRows==0`；所有行/维度与 `A/C` 的 KV 逐位相同；对同一 Q 探测四组，`A==B`、`C==D` 的 `logits` max-abs **精确为 0**、Top-1/生成 Token 相同（四组均同源时四组都相等）。无需数值阈值；非零即 `invalid`。 |
| 2 | 连续/分段前向与快照恢复一致 | (a) 对编辑后序列 `P+S` 一次整段 `Forward` 得独立测试状态，用 `CloneState` 复制到新 State（复制 KV + 独立拷贝 `Snapshot` + `Restore` + `SetPos(P+S)`），复制前后的测试状态各输入一次 Q，不使用四组流程的只读源；(b) 前缀复用等价：独立 State 整段 `Forward(P+S+Q)` 得基准 logits；另新建 State 整段 `Forward(P)` 后用 `CloneState` 克隆前缀状态，再 `Forward(S+Q)`，以及在 `P+S` 边界克隆后 `Forward(Q)`，分别与基准 logits 比较。 | (a) 两状态 `Snapshot` 字节相同、KV 摘要相同、`Pos` 相同，Q 后 logits max-abs **精确为 0**；(b) 两个分段边界的 logits 与整段基准 max-abs **精确为 0**、Top-1 相同；(a)(b) 的 `Restore` 错长度/`SetPos` 越界必须报错。F16 与 F32 各测一次；任一非零或错误吞掉即 `invalid`。**#2(b) 是 `--share-prefix` 的启用门禁**。 |
| 3 | 固定 KV 扰动循环状态可观测 | 分别预填充 P+X+S 与 P+S 得到 old 与 exact 源；固定 KV 使用 exact，循环状态换成 old（即 C），对比 A；再用单元测试对单个 GDN 头/Conv 写入非零可控扰动验证可观测路径。 | KV 行摘要 A 与 C 完全相同；oldRec 与 exactRec 字节不同；A/C 的 logits 与 `KL(p_A‖p_C)` 非零且大于第 9 项冻结的控制包络（`noise_envelope.logits_max_abs`/`kl`），重复执行数值一致；单元测试中扰动后输出必须改变且响应可重复。若模型完全不响应恢复的循环状态（差异不大于控制包络），自检失败，不将其解释为“无效应”。 |
| 4 | Δ-RoPE 与原生 RoPE | 从固定向量开始，覆盖短、长位置、`p≥Δ`、`Δ∈{64,256,1024}`。用独立 FP64 公式验证原位旋转、负移位组合与目标位置直算。按下方定义另测实际 F16 缓存读写。 | 两种精度各用自己的旋转误差上限，报告最大值及对应位置。反转符号及打乱配对的负控制须被拒绝。前缀、V 和未旋转维另按 #5 逐位验证。 |
| 5 | 非旋转维与 Value 不变 | 对自检序列执行 `CopyDeletedKV`（delta>0, S>0），逐层读取 source old 与目标 B/D：检查前缀全部 K/V、后缀 V 全部维度、后缀 K 的 `[RoPEDim,HeadDim)` 与 source 相同；再测 delta=0。 | 上述位置/维度全部 **逐位相等**（0 个不等）；仅后缀 K 的 `[0,RoPEDim)` 允许变化；delta=0 时全部行/维度逐位相等；层缺失/越界即失败。无容差。 |
| 6 | 零距离同源分叉 A/B、C/D 一致 | 两个子测：(a) 同一源 State 做空删除（与 #1 共享）比较 A/B 与 C/D；(b) 取 `S=0`（零距离）从同一个 `P` 前向状态分叉：保留一份作 exact 分支（不续写），另一份续写 `X` 得 old 再删 X；按四组构造后输入同一 Q（问题紧跟前缀）。 | 源前缀 K/V 逐位不变且 `Rotated==false`（无后缀可转）；A vs B、C vs D 的首步 logits max-abs **精确为 0**、Top-1 与问题位置相同。若格式 F16 导致复制/再编码非逐位一致，本项失败，定位并修正后重验两种格式；不得放宽容差掩盖。 |
| 7 | 四组执行顺序交换与缓存隔离 | 对同一真实 fixture/样本分别以 `ABCD`、`DCBA`（并至少再测 `BADC`）顺序运行四个独立状态，输入同一 Q；记录每组 logits/生成 Token/KL；检查四个 State 的 `Pool/Table` 指针互不相同、源状态未参与前向。 | 同一组在不同顺序下的首步 logits **逐位相同**、Top-1/生成 Token/KL 相同（max-abs 0）；四个 State/Pool/Table 互异；任一顺序依赖或共享指针即 `invalid`。 |
| 8 | 重复执行与源快照不可变 | 对同一 fixture 连续执行两轮完整四组流程（每轮新建所有 State，重用相同源 old/exact 与快照字节）；每轮前后核对 `oldRec/exactRec` SHA-256、`SnapshotEqual`、`KVStateDigest`、`source.Pos`；核对两轮输出。 | 两轮的首步 logits/生成 Token/KL/状态行全部逐位一致；源快照字节与哈希、源 KV 摘要、`source.Pos` 完全不变；`Restore` 后入参字节不变；任一变化或非确定性即 `invalid`。同时验证 `Restore` 不修改入参字节。 |
| 9 | 量化模型噪声标定 | 在目标 GGUF 上执行：(a) 从同一快照分别恢复 3 份独立状态，各输入一次相同 Q；(b) `CloneState` 拷贝再编码（F16/F32）与原生 A 对比；(c) 同 token/配置分别以 F32 与 F16 原生预填充计算 A 与 Q 首步 logits 的差异；(d) 不同 `GOMAXPROCS`（默认 32 与 1）在固定 8 Token 输入上的同输入对比（不跑长序列）；(e) 记录重复/拷贝的 Top-1 与首步 argmax。 | 全部数值有限；(a)(b)(d) 的同路径确定性差异必须为 0（若不为 0 记 `invalid` 或明确标为环境非确定并阻断，不得用均值掩盖）；冻结 `noise_envelope.logits_max_abs = max((a),(b),(d) 的同路径 max-abs)`、`noise_envelope.kl = max(对应 KL)`（预期为 0，以实测为准）；(c) F32 vs F16 作为“KV 格式敏感性”单独记录，不并入噪声包络；所有原始值写入 `thresholds.json`，禁止写死任何旧阈值。五项控制记录及环境哈希一并冻结。 |
| 10 | 产物回读与独立复算 | 将短 fixture 四组产物写到单独的 `fixture/`，执行独立进程 `r1lab verify --out DIR --model PATH --recompute-atol 1e-10 --replay-case-count 1`。校验文件、哈希、计数、主键、有限值与配对，用独立 FP64 实现从原始 logits 重算 KL、G、I、主效应及加性指标，独立重放四组。 | 仅浮点派生指标允许下方复算容差。首步 logits 逐位一致，Top-1、生成 Token、文本与结构字段精确相同。状态行键一致并核验 num、den、rel。任一失配即 `invalid`。 |

### 7.1 区分复制、位置修正与复算容差

- **普通复制**　未旋转的已存 F16 行解码再编码应逐位相同。#9 的同路径差异为零时也不能把零当成旋转链的误差上限。
- **旋转控制 #4**　使用旋转部分范数接近 1 的有限向量（单位基与归一化随机向量），在每个头的旋转维上计算相对 L2，分母取目标参考的范数。用独立 FP64 正余弦公式作基准，比较 FP32 的 `R(p−Δ)K`、`R(−Δ)R(p)K` 各自与基准及彼此的差异。F16 路径用真实 KV 行读写比较 `H(R(−Δ) H(R(p) K))` 与 `H(R(p−Δ) K)`，H 表示按 F16 存储再解码。必须包含源 Key 的第一次舍入。不要把两次旋转简化为一次后再测试。
- **预先设定的数值上限**　对上述单位尺度控制向量，令 `T_rope = 16 × 2⁻²⁴`、`T_rope_f16 = T_rope + 4 × 2⁻¹¹`。两者分别给 FP32 多次乘加、F16 源及目标多次舍入留出余量，属于本规格的工程上限。先用固定校准种子 41 核验，再用独立种子 42 及实际 KV 拷贝路径验收。记录每组原始误差、负控制和上限，超限先排查，不能用同批最大值放宽。不得把这些上限用于模型质量判断。
- **独立复算 #10**　实现前固定 `recompute_atol = 1e-10`，仅用于 FP64 派生标量的绝对差。先用第 4.2 节解析样例和固定全词表合成向量验证两套实现，记录最大差并要求不越界。真实 fixture 不参与生成该容差。篡改派生值超过上限并同步更新测试副本的文件哈希后，复算仍须报错。

### 7.2 自检输出与冻结顺序

1. 先执行独立数学控制与 #9 的同路径标定，再检查依赖其结果的 #3 等项目。编号为报告主键，不要求按编号运行。各格式独立记录，失败保留原始值并写 `invalid`。
2. #1–#9 通过后，先完成 fixture 的文件、清单和测量状态，再运行 #10。此时不读取尚未发布的 `thresholds.json`。自检父目录只在复算与模型重放通过后发布最终阈值、10 项结果、fixture 哈希、源码和环境记录，最后原子写入父目录状态。
3. F16 与 F32 分别全部通过才允许 R1-1A 验收。后续 `run` 核对同一格式、版本及该自检目录的清单与状态。修改源码后重新自检，不复用旧阈值。
4. 必须包含的负控制/异常测试：反转 Δ-RoPE 符号、打乱旋转维度、F16 强行破坏、`Restore` 错长度、`SetPos` 越界、缺层/缺头、非有限 logits、重复 case_id、holdout split、非 EOS stop token、生成 `max_new_tokens` 与 EOS 路径、`--out` 已存在、预算不足、独立复算篡改一个数值后必须失败。

## 8. 本地—远端同步、构建、测试与运行

### 8.1 同步脚本

在 `research/scripts/` 新增（不修改 R0 的 `sync.sh`/`run.sh`）：

- `r1-sync.sh`：要求 `NOA_AI_HOST`，端口默认 `NOA_AI_PORT=22`，远端根默认 `NOA_AI_REMOTE_ROOT=noa-research`；用 rsync 单向镜像本地 `research/r1/` → 容器 `~/noa-research/r1/`，允许仅在该镜像目录内 `--delete`，排除 `go.work`、`*.test`、`*.out`、日志/产物/临时文件；不同步权重、R0 runs 或其它远端根内容；同步后核对两端文件清单与 SHA-256 一致，不一致即失败退出（不得用同步失败后的旧源码启动实验）。
- `r1-run.sh <run-id>`：先调用 `r1-sync.sh </dev/null` 并按第 6.2 节传递源码摘要，再通过 SSH 将 stdin 中的 Bash 脚本送到容器，按下条启动；脚本开头 `set -euo pipefail`，`cd "$HOME/noa-research/r1"`，设置 `PATH="$HOME/.local/go/bin:$PATH"`，`export RUN_ROOT="$HOME/noa-research/r1-runs/$RUN_ID"`，原子创建 `$RUN_ROOT`，已存在即拒绝执行；不自动激活 R0 `.venv`、不设 `LD_PRELOAD`、不使用 R0 `$RUN`。若远端 `go.work` 不存在则创建 `go work init . ../../yuuka`，若已存在则检查包含 `../../yuuka` 与 `.`，错误即失败。容器源码目录 `~/yuuka` 必须存在且 `git -C "$HOME/yuuka" rev-parse HEAD` 的输出等于 `8d76d5e236da3934d12b7eb197acf0868c4eacf4`，否则 `blocked`；不得在容器修改 `~/yuuka`。
- 同步前确认同一远端模块没有作业运行。长作业由 `r1-run.sh` 在容器的 `tmux` 会话或等价的独立进程中执行。先将完整 stdin 脚本保存在新建的 `$RUN_ROOT`，再用已设置工作目录和环境的 Bash 执行。记录 run ID、日志和实际退出码。启动成功只表示已提交作业，验收须检查退出码和完整产物。SSH 超时或断开时先检查远端，不重复启动。

### 8.2 本地与容器命令

本地在 NOA 仓库根目录准备脚本和源码，按需生成未跟踪的 `go.work`。先在本地设置 `NOA_AI_HOST`（SSH 别名或 `用户名@主机`），使用非默认端口时设置 `NOA_AI_PORT`。以下完整工作负载按第 8.1 节在容器中脱离 SSH 执行。每次使用新运行 ID。

```bash
: "${NOA_AI_HOST:?请先设置 AI 容器的 SSH 目标}"
export NOA_AI_HOST NOA_AI_PORT="${NOA_AI_PORT:-22}"
export R1_RUN_ID="$(date -u +%Y%m%dT%H%M%SZ)"
bash research/scripts/r1-run.sh "$R1_RUN_ID" <<'BASH'
set -euo pipefail
export PATH="$HOME/.local/go/bin:$PATH"
cd "$HOME/noa-research/r1"
# r1-run.sh 已校验 go.work 与 ~/yuuka commit；首次会生成 go.work
export GOPROXY=off GOTOOLCHAIN=local GOMAXPROCS=32
go build ./...
go test ./...
go vet ./...
go build -o "$RUN_ROOT/r1lab" ./cmd/r1lab

MODEL4B=/data/models/qwen3.5/Qwen3.5-4B-Q4_K_M.gguf
CASES="$HOME/noa-research/runs/20261215T060127Z"
"$RUN_ROOT/r1lab" inspect --model "$MODEL4B" --out "$RUN_ROOT/inspect-4b.json"
"$RUN_ROOT/r1lab" selfcheck --model "$MODEL4B" --out "$RUN_ROOT/selfcheck-f16" --kv-format f16 --seed 42 --max-wall-seconds 3600
"$RUN_ROOT/r1lab" selfcheck --model "$MODEL4B" --out "$RUN_ROOT/selfcheck-f32" --kv-format f32 --seed 42 --max-wall-seconds 3600
"$RUN_ROOT/r1lab" smoke --model "$MODEL4B" \
  --cases "$CASES/b/distance/cases.jsonl" \
  --case-ids dist-t00-RETRACT-d0 --out "$RUN_ROOT/smoke-zero" \
  --kv-format f16 --mode probe --max-new-tokens 32 --seed 42 --max-wall-seconds 3600
"$RUN_ROOT/r1lab" smoke --model "$MODEL4B" \
  --cases "$CASES/b/matrix/cases.jsonl" \
  --case-ids m04-RETRACT-dx64-p128 --out "$RUN_ROOT/smoke-b2" \
  --kv-format f16 --mode probe --max-new-tokens 32 --seed 42 --max-wall-seconds 3600
"$RUN_ROOT/r1lab" smoke --model "$MODEL4B" \
  --cases "$CASES/supplement/behavior/cases.jsonl" \
  --case-ids bh00-en_to_zh-d256 --out "$RUN_ROOT/smoke-behavior" \
  --kv-format f16 --mode generate --max-new-tokens 32 --seed 42 --max-wall-seconds 3600
"$RUN_ROOT/r1lab" verify --out "$RUN_ROOT/smoke-zero" --model "$MODEL4B" \
  --thresholds "$RUN_ROOT/selfcheck-f16/thresholds.json" \
  --replay-case-count 1 --result-out "$RUN_ROOT/verify-smoke-zero.json"
for d in smoke-b2 smoke-behavior; do
  "$RUN_ROOT/r1lab" verify --out "$RUN_ROOT/$d" --model "$MODEL4B" \
    --thresholds "$RUN_ROOT/selfcheck-f16/thresholds.json" \
    --replay-case-count 0 --result-out "$RUN_ROOT/verify-$d.json"
done
BASH
```

**注意**：

- `run` 正式入口在 R1-1A 实现共用流程并用 fixture 测试预算、参数与拒绝路径，不在真实模型上跑 R1-1B 样本；`smoke` 只运行总览指定的三例，且每例独立输出目录；`verify` 输出写到 `--out` 之外的路径或 stdout，不修改运行目录。
- 以上命令中的 `selfcheck` 两套格式和三例 smoke 预计总耗时在总览中按实测吞吐估算；若 `--max-wall-seconds` 估算超限，命令必须在加载模型前退出并记录原因，不得通过缩小模型/跳过自检继续。
- 首次实现或后续改动后，本地提交遵循 Conventional Commits（如 `feat(r1): ...`），但 R1-1A 实施轮是否提交、是否等待验收由总任务指令决定；所有输出/日志只留容器。
- 提交时只 `git add` 显式路径（`research/r1/` 源码、脚本与必要文档），禁止 `git add -A`/`commit -a`；不得暂存/提交机器相关的 `research/r1/go.work`、`go.work.sum`及无关工作区改动。

## 9. 错误状态、预算与不可覆盖约束

### 9.1 错误分类与状态

定义显式错误类型（`errors.Is/As` 可区分）：

- `ErrInvalidArgs`：参数非法（退出码 2，不写输出目录）。
- `ErrOutputExists`：目标输出目录已存在（退出码 3；绝不覆盖、清空或复用旧目录）。
- `ErrBlocked`：前置缺失/预算不足（退出码 5）：模型/`yuuka`/cases 文件缺失、yuuka commit 不符、预算估算超过上限、同步校验失败、上下文容量不足且无法在运行前满足；写 `status=blocked` 并列出缺失项。
- `ErrInvalid`：数据/模型/自检/数值/结构失败（退出码 4）：schema 错误、重复 ID、holdout、越界 Token、缺层/缺头、快照长度不符、`Restore`/`SetPos` 错误、非有限值、顺序/重复/源快照不变量失败、独立复算失配。

启动前，运行脚本先核对镜像和版本。CLI 检查参数与输出路径，拒绝已存在的目录和留出路径。测量命令只在新目录记录状态，先查输入结构、长度、预算与来源，再加载模型完成词表、容量和格式检查，最后前向。参数错误与已存在目录不写入。脚本在 CLI 前失败时报告非零退出码并保留运行日志，不能伪造模型状态。

`smoke`、`run` 和内部 fixture 的 `status=pass` 仅表示测量、本地检查、文件写入及哈希完成，置 `pending_independent_acceptance=true`，先写临时文件再原子重命名。外部 `verify` 只读这些文件，另写结果。测量通过且独立复核通过才算验收通过，复核失败保留原记录并拒绝放行。`selfcheck` 父目录另按第 7.2 节处理。

### 9.2 预算

- 模型加载前按[总览第 5.2 节](overview.md)用已核验的长度模型预估。两份历史用 `F(L+Δ)+F(L)`，四组 Q 用 `4×[F(L+q)−F(L)]`，完整生成再按剩余步数计费。自检单列两种格式、负控制和重放开销。预检通过后用短预热或已完成冒烟校准，更新剩余预估。预热也计入墙钟，记录系数和适用后端，禁止用 4B 速度推定 35B。
- 启动前预估超限、执行中已超限、下一例预估无法完成，均写 `blocked` 并返回 5。至少在每例开始、结束及最终发布前核对墙钟，最后一例超时也不能写 `pass`。已完成数据保留，注明已跑和剩余的 case，不跳过长样本。`budget` 至少记录 `limit_seconds, estimated_seconds, elapsed_seconds, remaining_seconds, estimation_model, prefill_rate, decode_rate, fits`。
- 自检、冒烟、正式批次分别留存预算。R1-1B 的 17 例分文件运行时，前序耗时从整批上限中扣除，不为每个文件重置总预算。R1 与 R0 的机时分开记录。

### 9.3 不可覆盖与数据边界

- 只读输入：R0 运行目录 `~/noa-research/runs/20261215T060127Z` 下的 `cases.jsonl`/`paired.csv`/`manifest.json` 等历史文件只读打开；禁止写入、修改、重命名、删除 R0 运行、R0 产物、R0 报告、`docs/r0/results/`、`yuuka` 或模型文件。
- 不读取 C 的留出预测/留出文件：`--cases` 校验要求所有选定行 `split=="explore"`；不提供读取 `c/holdout.jsonl`（或任何 `holdout` 路径）的代码路径；发现 `holdout` 立即 `ErrInvalidCases`。
- 输出唯一。测量命令的 `--out` 必须不存在；同一 `RUN_ROOT` 内子阶段目录分开（`selfcheck-f16`/`selfcheck-f32`/`smoke-*`/`run-*`）；禁止覆盖旧运行或重跑后覆盖结果；如需修正代码，使用新 run ID 并保留旧目录。
- 禁止在容器内修改同步来的 `research/r1/` 源码后直接运行；本地改、单向同步、运行前校验两端 SHA；禁止在容器做 git commit/push 或把 `runs/`、模型、日志、完整 logits 加入 NOA Git。
- 禁止修改 `.gitignore`、NOA 根 Go 模块、yuuka、R0 源码/样本/阈值/结果、C 留出；不实现 L1、自适应选择器、HIP、D1–D3 原型、llama.cpp 或 `qwen4exp` 支线。

## 10. 阶段交付、验收与改动规模

### 10.1 R1-1A 验收清单

1. AI 容器内 `research/r1` 可离线（workspace + 现有 yuuka）`go build ./...`、`go test ./...`、`go vet ./...` 全通过；新增源码文件 SHA 与 manifest 记录一致；无 `yuuka`/R0 文件改动。
2. 自检：`selfcheck.json` 10 项全部 `pass`；`thresholds.json` 已冻结且包含本轮实测控制值、包络和负控制；4B 上 `f16` 与 `f32` 两套自检均通过；#1/#2/#5/#6/#7/#8 结构不变量逐位一致，#3/#4 数值控制通过；#9 噪声标定与 #10 独立复算完成；未引用任何 R0 旧阈值。
3. 冒烟：运行总览指定的 3 例（`dist-t00-RETRACT-d0`、`m04-RETRACT-dx64-p128`、`bh00-en_to_zh-d256`；均在 `explore`，只读自 R0 输入），每例输出完整 `cases/groups/paired/states/logits_index/logits/status`；四组计数正确、A 自参照 KL/Top-1=0、位置正确、无 NaN/Inf；至少一例包含完整生成并符合 `ValidateGenResult`；`r1lab verify` 对每例的文件/指标独立复算均 `status=pass`、`mismatches=[]`，并至少对 1 个 smoke case 完成 `--replay-case-count 1` 模型重放且逐位一致（其余可 `--replay-case-count 0`）。
4. EOS 与 `max_new_tokens` 两种正常终止路径均通过测试。缺失本轮阈值、已存在输出目录、预算超限、holdout、重复或缺失 case、错快照长度、旋转符号错误、非有限 logits、生成字段不一致与复算篡改均须触发预期错误与非零退出。
5. 边界：未读取/预测 C holdout；未修改 R0/`yuuka`/`.gitignore`/模型；未执行 R1-1B 正式批次；容器输出与日志不在 Git。

### 10.2 改动规模预估

| 位置 | 生产代码（不含测试） | 测试代码 | 备注 |
| --- | ---: | ---: | --- |
| `internal/modelio` | 160–240 | 100–160 | 加载/布局/哈希/元信息 |
| `internal/statekit` | 280–400 | 220–340 | KV 删除/Δ-RoPE、快照解析、四组、统计 |
| `internal/metrics` | 180–260 | 160–240 | KL/加性/统计/bootstrap |
| `internal/harness` | 380–560 | 240–360 | case 校验、执行、生成、产物、预算 |
| `internal/verify` | 300–460 | 150–220 | 文件/指标复算纯标准库；重放仅用 yuuka 公开包并独立重写最小流程 |
| `internal/selfcheck` | 300–430 | 160–240 | 10 项自检、标定 fixture |
| `cmd/r1lab` | 160–240 | 40–80 | CLI 入口 |
| `research/scripts/r1-*.sh` | 70–120（脚本） | — | 同步/运行 |
| **合计** | **约 1,760–2,590** | **约 1,070–1,640** | 不含生成产物与脚本；`yuuka` 0 行改动 |

该估算包含 10 项自检、独立校验器、完整生成与预算/错误路径。优先保持模块接口简单，验收记录列出实际行数。

### 10.3 后续衔接（不在本阶段执行）

R1-1A 独立验收后，按[总览](overview.md)校准机时并冻结 R1-1B 首批 17 例、主 KV 格式和共享策略，再依次开展 R1-2（35B 冒烟与靶向复核）、R1-3（迁移与失效分析）、R1-4（候选决策）。不提前读取 C 留出，不在 R1 实现 L1/L3。
