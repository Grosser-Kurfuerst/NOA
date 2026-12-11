# NOA 总体技术路线与分阶段推进规划

> **文档状态**：方案规划阶段（Phase 0）。文中出现的性能指标与验收阈值为设计目标，实际基准数据将在 Phase 1 真机压测完成后单独记录。

---

## 1. 项目定位、约束与核心问题

### 1.1 目标与硬件/模型前提

**NOA**（*Near-Inference On-Demand Assembler — An Agent Context & Memory System Co-Optimized for Inference-Level KV/State Reuse*）是一个独立、可被通用 Agent 复用的 Go 上下文编排服务。

本项目的落地依托以下明确的硬件与模型前提：

- **目标硬件**：AMD Ryzen AI Max+ 395 / Radeon 8060S（`gfx1151`，120 GiB 统一内存 UMA）。内存容量充裕，几乎没有慢速磁盘/主机内存搬运瓶颈，**核心稀缺资源是 Prefill 算力**。
- **底层推理引擎**：自研 Go + HIP 推理框架 **`yuuka`**（Go 层负责模型解析、分页 KV、前缀缓存、连续调度、采样与 HTTP 服务；HIP/C++ 仅负责底层算子，且自带纯 Go CPU Reference Oracle）。
- **主力模型梯度**：
  1. **`qwen35`（Qwen3.5-4B）**：开发联调与 CPU/GPU 数值等价对齐；
  2. **`qwen35moe`（Qwen3.6-35B-A3B，256 选 8 稀疏 MoE）**：同 KV/State 底座下的真实多轮 Agent 压测主力；
  3. **`qwen4exp`（Qwen3.8-Flash-Next，含 QSA 稀疏索引与 PLE）**：复杂度最高，延后适配。
- **架构共性**：上述主力模型均为 **3:1 混合注意力架构**（75% Gated DeltaNet 线性循环状态层 + 25% Full/QSA 注意力层），同时设计需向下兼容纯 Transformer 模型。

### 1.2 两重核心矛盾与设计原则

上下文管理与本地混合架构推理结合时，需要同时处理两重约束：
1. **“动态精准选块”与“前缀/状态缓存稳定性”的矛盾**；
2. **3:1 混合注意力模型（GDN 循环状态无法按任意 Token 切片，也无法仅靠 RoPE 旋转做中间删改）与传统纯 Transformer 缓存假设之间的不匹配**。

由此收敛出五条工程原则：

1. **底层同构、先通用后群聊、保留零负向扩展口**：当前聚焦单用户通用 Agent 场景；统一存储的 `scope` 硬过滤、轻量 `ContextEdge` 边表、四区静动排布和边界快照对通用 Agent 本身有益且无额外负担，后续拓展多人群聊时可直接复用。
2. **存储与呈现解耦（Compiled View）**：不手工拼接可变消息字符串，由编译器输出按变化频率从静到动排列的结构化区块，区块边界直接作为引擎的缓存快照对齐点。
3. **读写路径分离**：在线读路径只做毫秒级索引与编译，绝不阻塞等待 LLM 总结；离线摘要、事实提炼与冲突合并下沉至后台异步管线，显式记忆指令走快速直写通道。
4. **轻核启动、避免过早重造存储**：第一期集中精力做「`NOA` 四区编排 × `yuuka` 混合缓存协同」的高差异化能力；数据源通过 `ContextSource` 接口解耦，Phase 1 先用零外部依赖的本地文件夹具最快跑通压测闭环，后期按需桥接成熟开源或补齐原生 Go 存储底座。
5. **先验证、再写 HIP Kernel**：Phase 1 保持 `yuuka` **零 HIP Kernel 改动**；进入非前缀状态合成与轨迹裁剪（`AKV × HYPIC`）前，必须先在 `yuuka` 现有的纯 Go CPU Reference Oracle 上用真实录制轨迹实测精度掉点与高稀疏 MoE 路由稳定性，达标且确为瓶颈后再投入编写 GPU 内核。

---

## 2. 总体架构与仓库边界

### 2.1 三仓库职责分工

```text
  [pi (Phase 1 深度 Extension)]  [其他通用 Agent (MCP / Proxy)]  [kei-plugin-agent (Phase 4)]
                   │                           │                             │
                   └───────────────────────────┼─────────────────────────────┘
                                               ▼
  ┌──────────────────────── NOA (独立 Go 单仓 · 轻核启动) ─────────────────────────────┐
  │  adapters/ : 三档薄入口 — pi Extension (TS) / 透明 OpenAI Proxy / MCP              │
  │  compiler/ : 四区静动编译器 (Zone 1-4) + 断点标注 + 大产物外置 / 瞬时退场策略        │
  │  gateway/  : OpenAI/yuuka 代理网关 (接普通后端自动剥离扩展降级) + TTFT/命中率观测   │
  │  source/   : 可插拔 ContextSource 接口 (Phase 1 零依赖夹具 → 后期开源桥接/原生三表) │
  │  bench/    : 真实多轮 Agent 轨迹录制、回放与对比压测套件                            │
  └────────────────────────────────────────────┬───────────────────────────────────────┘
                                               │ 标准 OpenAI + 轻量缓存/遮罩扩展协议
                                               ▼
  ┌───────────────────── yuuka (自研 Go+HIP 引擎 · Boring Runtime) ────────────────────┐
  │  Go 层 : OpenAI tools 协议 / 多断点混合前缀池 (KV+GDN+Pin+可选落盘) / LogitProcessor│
  │  CPU Reference Oracle : 低成本离线验证 AKV × HYPIC 精度与 MoE 路由稳定性             │
  │  HIP 层 : Phase 1 零改动 → 仅在 Phase 2 门禁通过后按需落地 HYPIC 融合内核            │
  └────────────────────────────────────────────────────────────────────────────────────┘
```

- **`yuuka`**：保持 *Boring runtime*，只负责底层算力、分页 KV、GDN 状态快照、前缀池、工具协议和采样钩子，不掺杂业务语义。
- **`noa`**：单仓结构（根目录为 Go 模块，薄 TypeScript `pi` 适配插件收拢在 `adapters/pi-extension/` 下，工具链与依赖彼此隔离），作为语义编排到引擎缓存原语的中间翻译枢纽。
- **`kei-plugin-agent`**：既有群聊插件，Phase 1–3 保持稳定不动，Phase 4 群聊能力就绪后作为客户端接入 `NOA`。

### 2.2 对外三档渐进集成

为了与自带上下文管理的通用 Agent 和平共存、避免两个系统同时改写/压缩会话历史，NOA 通过同一核心对外暴露三档薄入口：

| 集成档位 | 适用对象 | 职责划分 | 核心收益 |
| --- | --- | --- | --- |
| **档位 1：纯 MCP 外挂** | 封闭/黑盒 Agent（Claude Code、Cursor、Codex 等） | 不干涉宿主会话压缩，仅暴露 `ctx_search` / `ctx_read` / `ctx_remember` 工具 | 零冲突获得跨会话统一记忆与渐进披露 |
| **档位 2：透明 OpenAI Proxy** | 可配置 `base_url` 的开源 Agent | 透传 `/v1/chat/completions`，自动标注前缀断点、记录观测指标，可选在末梢注入高置信短记忆 | 零改宿主源码即可吃上 `yuuka` 混合前缀缓存 |
| **档位 3：深度 Extension / SDK** | 开放生命周期钩子的 Agent（阶段 1 为 `pi`，后续为 `kei-plugin-agent`） | 经官方 Hook 移交压缩与视图编译权，消除双重压缩冲突 | 满血能力：四区编译、大产物外置与瞬时退场、多断点 + Logit Masking |

### 2.3 核心设计模式选型

不堆砌冗余抽象，仅选用 4 个直接对应边界的模式：

- **Repository / Adapter（`ContextSource`）**：隔离底层数据源（夹具 / 开源桥接 / 原生存储）。
- **Pipeline + Profile（`compiler`）**：轻量责任链（权限裁剪 → 召回评分 → 预算控制 → 四区排序）配合场景 Profile，使单用户与未来群聊共享同一编译内核。
- **Proxy / Handle（大产物外置）**：长工具输出与长尾文档仅向模型暴露 L0 摘要和句柄，按需展开。
- **Hook / Decorator（`LogitProcessor`）**：在 `yuuka` Go 采样阶段注入轻量回调函数屏蔽禁用工具名 Token，不触碰前缀。

---

## 3. 五大逻辑模块技术路线

### 模块 ①：统一上下文存储与索引（Context Store）

- **Phase 1 轻核形态**：只定义 `ContextSource` 读写与检索接口，内置**零外部依赖的本地文件/内存夹具**（承载系统/工作区规则、示例文档、技能与模拟记忆），最快跑通真机压测。
- **Phase 3B 完整演进形态**（按实际体验决定桥接开源如 `OpenViking`/`Hindsight`，或落原生 Go 单库三表）：
  - `raw_events`：原始消息与工具流水顺序缓冲池，未归档尾部直接供 Zone 3 使用；
  - `ContextNode`：统一承载 `episode` / `fact` / `profile` / `doc` / `skill` / `tool` / `artifact`，包含 `uri`、`kind`、`version`（内容哈希）、`scope`、`subject_id`、`source_id`、`l0_abstract`、`l1_overview`、`l2_payload`、`volatility`、`valid_until`（软失效替代覆盖）；
    - 正交去重：`episode` 的 `L1` 即话题摘要、`L2` 为指向 `raw_events` 区间的引用指针；短命题 `fact` 合并 `L0/L1` 不强拆三档；
  - `ContextEdge`：同库轻量关系边表（`src_uri, relation, dst_uri, scope, weight, evidence_uri`），在线支持带 `scope` 硬过滤的 1–2 跳查询——通用 Agent 用于技能/工具/文档依赖，群聊直接复用承载成员社交图谱。
  - 检索采用 BM25/Trigram + 向量 + URI 前缀过滤，`scope` 权限白名单强制下沉至存储索引层执行。
- **明确不做**：不引入操作系统级 FUSE 或重型虚拟文件系统（如 OpenViking `AGFS`），不单独部署独立图数据库，不做 Markdown 文件原地并发 `MERGE`。

### 模块 ②：异步摄入与记忆治理（Ingestion & Consolidation）

- **双通道写入**：
  - **慢通道（Slow Path，后台异步）**：攒够消息条数或定时消费 `raw_events`，离线生成文档/技能 L0–L2 及任务轨迹沉淀；推进 `archived_seq` 归档游标后才允许 Zone 3 整块裁除旧消息，避免滑窗失忆空窗。
  - **快通道（Fast Path，毫秒级直写）**：用户明确发出“记住 X”指令或产出关键结论时，通过 `ctx_remember` 同步写入文本与词法索引（向量后台补齐），跨会话立即可查。
- **收敛约束**：日常任务轨迹默认提炼为 `episode` 与 `fact`，仅在多步流程高频复用或用户显式确认时才高门槛晋升为 `skill`，防止低质技能污染 Zone 1 的 L0 目录。
- **群聊专项算子（话题解缠、主体/信源分离、群黑话自学习）**：推迟至 Phase 4 按需挂载。

### 模块 ③：能力访问与渐进披露（Access & Progressive Disclosure）

- **静态核心工具表 + 解码期遮罩（Manus 模式）**：按场景 `Profile` 固定精简核心工具表（运行期静态排序、仅离线低频统计升降级）；状态机或权限变化时不下架 Schema，向 `yuuka` 传 `allowed_tools` 白名单，由 Go 采样器在工具名位置做 Logit Masking（遵循软引导为主、硬掩码作护栏原则，不强行扭转思考链意图）。
- **长尾渐进披露（Anthropic `defer_loading` / `SKILL.md` 思路）**：前缀仅保留极简 L0 目录，提供 `ctx_search`、`ctx_read(uri, level)`、`ctx_remember` 三个元工具，拉取结果追加在对话流后部。
- **大产物外置与前缀保护边界**（结合 ADK 与 `AKV` 实证）：
  - 工具返回超长文本（如 >1.5k Token）自动转存为 Artifact，上下文中仅留 L0 摘要与句柄，减少无谓 LLM 摘要开销；
  - **单轮用完即退场的瞬时大对象一律落 Zone 4 末梢**（下轮不注入，零击穿 Zone 1–3）；
  - **进入 Zone 3 的常规 `ctx_read` 返回**保持严格 Append-Only 至整块归档，Phase 1 不在 Zone 3 中途挖洞。

### 模块 ④：上下文编译器（Context Compiler）

- **四区静动排布契约**（变化频率严格递增）：
  - **Zone 1 `[极静 · Profile 级共享]`**：System Prompt + 当前 Profile 静态核心工具 Schema + 顶层 L0 能力/知识目录；
  - **Zone 2 `[低频 · 工作区/群共享]`**：工作区说明与项目常驻规则（Phase 4 群聊切为本群 L1 摘要与高频群梗热快照）；
  - **Zone 3 `[追加 · Append-Only 历史窗]`**：近期原始对话流与常规拉取块，超阈值按整块 Chunk 归档（借鉴 Mastra Chunked Compaction），杜绝逐条滑窗击穿缓存；
  - **Zone 4 `[瞬态 · 每轮动态末梢]`**：前置检索的高置信短 `fact`（<256 Token 直接现场 Prefill）、RAG L1、当前时间，以及单轮瞬时 Artifact 展开。
- **面向 `yuuka` 真实约束的断点协议**：
  - 由于 `yuuka` 的 Qwen 聊天模板只允许 `messages[0]` 为 `system`，Zone 1 与 Zone 2 通过 `messages[0]` 的多段 `content parts` 拆分；
  - 缓存断点统一按 **`(msg_index, part_index)`** 声明（支持 `pin` 与 `persist` 标记），由 `yuuka` 在自身 `RenderChat()` 渲染时记录精确 `token_offset`，使 `NOA` 与模型 Tokenizer 彻底解耦。
- **Phase 1 `pi` Extension 适配边界**：不 fork 修改 `pi` 内核，通过薄 TypeScript 扩展挂载官方钩子：
  - `before_agent_start`：剥离动态系统提示词（如时间）至 Zone 4，防污染 Zone 1；
  - `context`：调用 `NOA` 编译器输出四区视图；
  - `tool_result`：拦截超长工具返回并外置为 Artifact 句柄；
  - `session_before_compact`：拦截 `pi` 内置自动压缩，由 `NOA` 统一控制分块归档；
  - `before_provider_request`：向 `yuuka` 透传断点、`allowed_tools` 与观测配置。

### 模块 ⑤：推理引擎缓存协同（`yuuka` 侧）

分两个阶段建设，严格遵守“先零 HIP 改动拿基线，再经 CPU Oracle 门禁决定是否写 HIP”：

1. **阶段 A（Phase 1，纯 Go，零 HIP Kernel 改动）**：
   - **OpenAI 工具协议补齐**：补齐 `yuuka-server` 对 `tools`、`tool_choice`、`messages` 中 `tool_calls` / `role: "tool"` 的支持，渲染 Qwen 工具模板并解析 `<tool_call>`（含 SSE 流式），同时补齐 SSE 末包的 `usage` 与 `yuuka` 缓存耗时观测块。
   - **显式多断点快照与同轮 Decode 锚点**：`PrefillOnce` 在经过每个 `(msg_index, part_index)` 对应的 `token_offset` 时截断步长并顺手调用 `seq.Snapshot()` 存入前缀池；对于非 `preserve_thinking` 模板跨用户轮会剥除历史 `<think>` 的特性，`cache_decode_end` 重点服务于**同用户轮内的多步工具调用**，跨轮复用由 Zone 1/2/3 断点锚点保证。
   - **混合 Radix 前缀池与 Pin 保护**：参考 SGLang `UnifiedRadixCache`，扩大容量吃满 120 GiB 统一内存，严守三条不变量（`match_prefix` 回退对齐到 KV 与 GDN 快照均有效的最深节点；命中共享 GDN 状态即 `fork` 写时拷贝到私有槽位；回收时协同清理不可恢复的孤儿 KV），支持 `Pin` 钉住 Zone 1/2 热锚点；沿用现有 Post-RoPE Paged KV，不提前改 Pre-RoPE。
   - **Zone 1/2 热快照 SSD 落盘（Phase 1 末期增量）**：吸收 `Agent Memory Below the Prompt`（`arXiv:2603.04428`）思路，利用 `yuuka` 既有 `Snapshot()` 字节序列化能力支持 Zone 1/2 持久化落盘与重启秒启（明文始终是唯一真相源，快照仅作可重建加速层）。
   - **Go 采样层 `LogitProcessor`**：在采样前根据 `allowed_tools` 将禁用工具名对应 Token 置为 `-Inf`。
2. **阶段 B（Phase 2 先 CPU 验证 → Phase 3A 按需 HIP 落地）：`AKV × HYPIC` 混合架构缓存工程**：
   - **技术组合**：控制面采用 `AKV`（`arXiv:2610.28577`）无状态声明式滚动 `drop` 策略；数据面采用 `HYPIC`（`arXiv:2607.01299`，向下兼容 `EPIC`）——75% GDN 层离线 Chunkwise 预编译段转移二元组 $(T_C, S_{C|0})$ 并做 $O(1)$ 合成（衔接 `Conv1d` 边界），25% 注意力层引入 Pre-RoPE/$\Delta$-RoPE 与页对齐 Seam Window（默认 8–16 Token）。
   - **硬性护栏**：
     - **块长门控**：只对高频长块（≥512–1024 Token）启用 `HYPIC`，<256 Token 短记忆块留在 Zone 4 现场 Prefill；
     - **MoE 路由风险兜底**：针对 `qwen35moe`（256 选 8）高路由敏感度，若后段精度掉点超线，引入 `DARIC`（`arXiv:2611.09109`）放宽后段重算配额；
     - **Zone 3 裁中留尾前提**：在线执行须伴随计算并保存各 Chunk 局部 $(T_C, S_{C|0})$，并经 CPU Oracle 消融确认跨段语义漂移可控。
   - **明确不做**：不以 `CacheBlend` 为主底座，不引入 `Pie` Wasm 运行时（违背 Boring runtime 原则），不照搬 `MemOS/MemCube`、`CARVE`、`ReCache` 或将 `AgentKVShift` 作为短块主线。

---

## 4. 单仓目录结构与更改规模预估

### 4.1 `noa` 仓库结构规划

```text
noa/
├── go.mod
├── .gitignore
├── README.md
├── docs/
│   ├── README.md              # 文档索引
│   ├── roadmap.md             # 本文：总体技术路线与推进规划
│   └── protocol.md            # Phase 0 产出：NOA ↔ yuuka 协议契约规范
├── cmd/
│   └── noa/                   # 服务与 CLI 入口
├── internal/
│   ├── protocol/              # OpenAI 子集与 yuuka_cache 扩展结构、降级转换
│   ├── compiler/              # 四区静动编译器、断点标注、产物外置策略
│   ├── gateway/               # HTTP/SSE 代理网关与逐轮 TTFT/命中率观测
│   └── source/                # ContextSource 接口（Phase 1 零外部依赖本地夹具）
├── bench/                     # 真实多轮轨迹录制、回放与对比压测工具
└── adapters/
    └── pi-extension/          # 独立 TS 子项目（自带 package.json / tsconfig.json）
```

### 4.2 各阶段代码规模预估汇总

| 阶段 | 涉及仓库与范围 | 预估新增/改动规模 |
| --- | --- | --- |
| **Phase 0** | `noa` 文档契约与最小模块骨架 | ~100–200 LOC（文档为主） |
| **Phase 1（1a + 1b）** | `yuuka` 纯 Go 4 项改造（含 1b 快照落盘）<br>`noa` 轻核（Go 核心 + TS `pi` Extension + 压测套件） | `yuuka`: **800–1,300 LOC**（0 HIP）<br>`noa`: **900–1,500 LOC**（Go 500–800 + TS 200–400 + Bench 200–300） |
| **Phase 2** | `yuuka` 纯 Go CPU Reference 离线验证 `AKV × HYPIC` | **400–700 LOC**（0 HIP） |
| **Phase 3A**（条件触发） | `yuuka` `HYPIC` HIP 内核 + Pre-RoPE/Seam Window + 可选 `DARIC`/QSA | **2,000–3,000 LOC**（含 HIP） |
| **Phase 3B** | `noa` 三档完整接入 + `ContextSource`（桥接开源或原生 Go 三表） | 开源桥接 **500–800 LOC** / 原生三表 **1,800–2,500 LOC** |
| **Phase 4**（按需拓展） | `noa` 群聊异步算子与 Push Profile + `kei-plugin-agent` 客户端接入 | **1,200–1,500 LOC** |

---

## 5. 分阶段推进计划与验收标准

### Phase 0：协议契约定型与仓库骨架

- **实现需求**：定死 `NOA ↔ yuuka` 跨仓库接口规范，搭好 `noa` 仓库基础骨架与文档索引。
- **具体改动点**：
  - `noa/docs/protocol.md`：精确定义 OpenAI `tools` 子集、`yuuka_cache`（`(msg_index, part_index)` 断点、`pin`、`persist`、`cache_decode_end`、`allowed_tools`）、SSE 末包 `usage`/`yuuka` 观测块、错误码与普通后端剥离规则；
  - `noa/`：初始化 `go.mod`、`.gitignore` 与最小包骨架。
- **验收条件**：
  1. 协议字段完整覆盖 `pi` 工具调用、四区断点和逐轮观测需求，与 `yuuka` 的 `DisallowUnknownFields` 校验规则完全一致；
  2. 明确无 `yuuka_cache` 字段时的零行为变化兼容性，以及对接普通 OpenAI/`llama.cpp` 的字段剥离规则。

---

### Phase 1：基线闭环与真实轨迹录制（分 1a / 1b 两小步）

#### Phase 1a：纯内存混合前缀池 + `NOA` 轻核 + 薄 `pi` Extension 联调压测
- **实现需求**：零 HIP 改动跑通 `pi → NOA → yuuka` 多轮真实编码任务闭环，拿到对比 `llama.cpp` 的真实 TTFT 与命中率基线，并录制 10–20 条长程多轮工具轨迹。
- **具体改动点**：
  - **`yuuka` 侧**：
    1. `tokenizer/chat.go` + `cmd/yuuka-server/main.go`：补齐 OpenAI `tools` / `tool_choice` / `tool` 角色消息、`<tool_call>` 解析（含 SSE）、多段 `content parts` 偏移追踪与 SSE 观测指标回传；
    2. `serving/task.go` + `serving/manager.go`：支持按断点 `token_offset` 切分 Chunked Prefill 并触发 `Snapshot()`，以及同轮工具调用场景的 Decode 终态锚点；
    3. `memory/prefix.go`：升级为支持多断点、Zone 1/2 `Pin` 保护、扩大默认容量（适配 120 GiB UMA）与防孤儿回收的混合前缀池；
    4. `engine/sampling.go`：增加 `LogitProcessor` 钩子并接入 `allowed_tools` 工具名遮罩。
  - **`noa` 侧**：
    1. `internal/protocol/`：实现协议结构体与普通后端降级剥离；
    2. `internal/source/`：定义 `ContextSource` 接口并实现零外部依赖本地文件/内存夹具；
    3. `internal/compiler/`：实现四区静动编译器、超长输出句柄化、单轮瞬时展开落 Zone 4、Zone 3 分块归档；
    4. `internal/gateway/`：实现代理服务与逐轮 TTFT/命中率日志统计；
    5. `adapters/pi-extension/`：实现 ~200–400 行薄 TypeScript 扩展对接 5 个官方 Hook；
    6. `bench/`：实现多轮轨迹录制与 `yuuka` / `llama.cpp` 同轨迹回放对比脚本。
- **验收条件**：
  1. `qwen35` 4B 上，多断点缓存恢复与无缓存全量 Prefill 在 CPU/GPU oracle 上达到数值与行为等价；
  2. `LogitProcessor` 切换 `allowed_tools` 正确屏蔽禁用工具，且 Zone 1 前缀命中率保持 100%；
  3. `qwen35moe` 35B-A3B 接 `pi` 执行连续多轮真实任务时，Zone 1–3 混合前缀命中率 **≥85%**，平均 TTFT 相比无缓存下降 **≥60%**；
  4. 产出对比常规 `llama.cpp` 的实测基准、Zone 3 归档与 Zone 4 动态块真实耗时拆解，以及 **10–20 条真实多轮录制轨迹**。

#### Phase 1b（小增量）：Zone 1/2 热快照本地 SSD 持久化
- **实现需求**：基于 Phase 1a 已验证的混合前缀池，增量支持 `persist: true` 断点的本地磁盘序列化与启动热加载，实现服务重启或切换工作区免 Prefill 秒启。
- **具体改动点**：
  - `yuuka/memory/`：基于现有 `Snapshot()` 字节流与 KV 页数据实现带模型哈希/KV 格式版本校验的落盘读写；启动加载校验失败时显式跳过并回退现场 Prefill。
- **验收条件**：
  1. 重启 `yuuka-server` 后，带有相同模型标识与 Zone 1/2 内容的首次请求直接命中落盘热快照，与冷启动全量 Prefill 数值一致；
  2. 模型权重、KV 格式或模板变更时，版本哈希校验准确失效旧快照，不产生静默错算。

---

### Phase 2：CPU Reference Oracle 先验 `AKV × HYPIC`（核心决策门禁）

- **实现需求**：不写任何 HIP 内核，使用 Phase 1a 录制的真实 `pi` 轨迹，在 `yuuka` 纯 Go CPU Reference 路径上验证 `Hybrid-AKV`（`AKV` 冗余工具滚动 `drop` + `HYPIC` GDN 状态合成 & 注意力 Seam Window）的真实精度与 MoE 路由稳定性。
- **具体改动点**：
  - `yuuka` 纯 Go 离线实验路径：实现 GDN 段转移算子 $(T_C, S_{C|0})$ 计算、$O(1)$ 状态合成与 `Conv1d` 边界衔接、以及 25% 注意力层 `seam_window = 8 / 16 / 32` 重算，对比全量 Prefill 统计输出偏差、MoE 专家路由一致率及任务准确率。
- **验收条件（Go / No-Go 门禁）**：
  1. 产出 `qwen35` 4B 与 `qwen35moe` 35B-A3B 在静态长文档拼接（Zone 4）和动态工具轨迹滚动 `drop`（Zone 3）两类负载下的完整消融报告；
  2. **分叉结论**：
     - 若精度衰减可控（**≤1%–2%**）且 Phase 1 实测确认动态长块/轨迹折叠确实是主要 TTFT 瓶颈 → 启动 **Phase 3A** 编写 HIP 内核；
     - 若高稀疏 MoE 路由漂移超线，或 Phase 1 纯前缀缓存已使交互足够流畅 → **果断止损**，跳过 Phase 3A，锁定 Phase 1 零掉点收益并直接推进 **Phase 3B**。

---

### Phase 3：按需双线补强

#### Phase 3A：引擎侧 `AKV × HYPIC` HIP 内核落地（仅 Phase 2 通过时启动）
- **实现需求**：为 3:1 Hybrid 模型落地高性能非前缀长块拼接与轨迹跳块复用。
- **具体改动点**：在 `yuuka` 扩展 `BlockCacheState`，实现高频长块（严格门控 **≥512–1024 Token**）的 GDN 转移算子离线 Chunkwise 预编译与 $O(1)$ HIP 融合合成（衔接 `Conv1d`）、25% 注意力层 Pre-RoPE/$\Delta$-RoPE 与页对齐 Seam Window；必要时补 `DARIC` 后段配额与 `qwen4exp` QSA 索引器缓存。
- **验收条件**：
  1. 任意组合拼接 3–5 个预编译长文档/技能块（总计 ≥4k Token），动态区 Prefill 耗时相比纯文本重算下降 **≥50%**；
  2. 内部长上下文问答与多步工具调用评测集上，准确率衰减控制在 **≤1%–2%** 以内。

#### Phase 3B：`NOA` 完整通用上下文服务底座
- **前置动作**：速览 Anthropic `defer_loading` 与 `SKILL.md` 两篇工程短文，对齐元工具交互细节。
- **实现需求**：补齐三档对外接入与完整渐进披露协议，并决定 `ContextSource` 长期形态（持续桥接 `OpenViking`/`Hindsight` 等成熟开源，或落原生 Go 单库三表 + 双通道写入 + `archived_seq` 游标）。
- **验收条件**：
  1. 挂载 ≥50 个工具/技能时，常驻 Zone 1 前缀稳定控制在 **≤2k Token**，模型能按需拉取 L1/L2；
  2. `ctx_remember` 写入后新会话立即可查；超长 Artifact 瞬时展开落 Zone 4，下轮退场零击穿 Zone 1–3；
  3. 维持 Phase 1 缓存命中率与 TTFT 收益，在线检索+编译耗时 **P95 ≤30ms**。

---

### Phase 4：按需拓展多人群聊场景

- **实现需求**：在不改动通用 Agent 与引擎内核的前提下，平滑拓展至多人群聊并接入 `kei-plugin-agent`。
- **具体改动点**：启用 `subject_id`/`source_id` 与群聊关系边写入；挂载群聊异步治理算子（话题解缠、主体归因、群梗自学习）；新增群聊 Push Profile（Zone 2 本群摘要热快照 + Zone 4 活跃发言人卡片）；`kei-plugin-agent` 作为客户端接入。
- **验收条件**：
  1. 私聊→群聊诱导测试集中，跨作用域敏感记忆召回泄漏率为 **0%**；
  2. 群内不同成员交替发言时，Zone 1–2 混合快照保持命中，仅重算 Zone 4 与新消息；
  3. 在线检索+编译全链路 **P95 ≤30ms**。

---

## 6. 各模块参考基准与资料对照

| 模块 / 阶段 | 首选设计基准 | 按需参考机制 | 明确不照搬 |
| --- | --- | --- | --- |
| **模块① 存储与索引** | Phase 1 零依赖本地夹具；后期按需单库三表 + 逻辑 URI（借鉴 `Turso AgentFS`） | OpenViking（URI 分类、L0–L2 定义）；Graphiti（`valid_until`、混合检索） | 重型虚拟文件系统（`AGFS`）、独立图库、Markdown 原地并发 `MERGE` |
| **模块② 异步治理** | 慢通道队列 + `ctx_remember` 快通道 + `archived_seq` 游标 | OpenViking（去重与摘要 Prompt、变更比例刷新节流）；Mastra（Chunked Compaction） | Phase 1–2 不做重型抽取；Phase 4 前不做群聊解缠 |
| **模块③ 渐进披露** | Manus 静态核心工具表 + 解码期遮罩；Anthropic `defer_loading` / `SKILL.md` | Google ADK（瞬时大对象加载落 Zone 4）；`AKV`（冗余工具输出优先句柄化/退场） | 每轮增删 Prompt 工具定义；Phase 1 在 Zone 3 中途挖洞；`ReCache` |
| **模块④ 编译器** | Google ADK（Compiled View + Processor 管线）+ 四区静动排布 + `(msg_index, part_index)` 断点 | Manus（确定性序列化、Append-Only 历史窗） | Fork 修改 `pi` 内核；过度复杂的多 Agent 路由层 |
| **模块⑤ 阶段 A** | `yuuka` 纯 Go 改造 + SGLang `UnifiedRadixCache` 混合前缀池与 Pin | `Agent Memory Below the Prompt`（`arXiv:2603.04428`，Zone 1/2 热快照落盘） | Phase 1 改 HIP Kernel 或提前改 Pre-RoPE；把快照当真相源；`Pie` Wasm |
| **模块⑤ 阶段 B** | `AKV`（`arXiv:2610.28577`）× `HYPIC`（`arXiv:2607.01299`，限 ≥512 Token 长块，兼容 `EPIC`） | `DARIC`（`arXiv:2611.09109`）；`Leyline`（`arXiv:2606.01065`）；`Penelope`（`arXiv:2611.00391`） | 未经 CPU Oracle 验证直接写 HIP；对 <256 Token 短块上 HYPIC；`CacheBlend` / `MemOS` / `CARVE` |

### 后续按需查阅资料（不阻塞 Phase 0/1 开工）
- **Phase 3B 前速览（~10 分钟）**：Anthropic [Advanced Tool Use (`defer_loading`)](https://www.anthropic.com/engineering/advanced-tool-use) 与 [Agent Skills (`SKILL.md`)](https://www.anthropic.com/engineering/equipping-agents-for-the-real-world-with-agent-skills)。
- **Phase 2 前定向查阅**：[AKV (`arXiv:2610.28577`)](https://arxiv.org/abs/2610.28577) 滚动 `drop` 策略；若 CPU Oracle 出现后段或 MoE 掉点，再按需对照 [DARIC (`arXiv:2611.09109`)](https://arxiv.org/abs/2611.09109) 与 [Leyline (`arXiv:2606.01065`)](https://arxiv.org/abs/2606.01065)。
- **Phase 4 前查阅**：[GroupMemBench (`arXiv:2605.14498`)](https://arxiv.org/abs/2605.14498)、[Graphiti](https://github.com/getzep/graphiti)、[MaiBot](https://github.com/Mai-with-u/MaiBot)。
