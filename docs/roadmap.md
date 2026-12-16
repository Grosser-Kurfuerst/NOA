# NOA 总体技术路线与分阶段推进规划

> **文档状态 · 2026-12-16**　Phase 0 [协议契约](protocol.md)已冻结。[R0 正式实验及两项补充对照](r0/results/README.md)已验收。窗口和层头候选未达门槛，跳过 D1–D3。下一步由 `yuuka` 在 R1（Phase 3A-0）复核量化 4B 与 35B MoE。第一期先研究双通道误差与交互机制（C1），再据此验证低成本历史删除（C2）。Phase 1 工程按需穿插，Phase 3B 仍须通过 Phase 3A 验收。
>
> C3 自适应选择器为 P1 条件触发项。C4 编辑与快照联合规划和 `L2-B` 跨会话记忆注入（`INJECT`）留至 P2。复杂白名单遮罩与 SSD 持久化为可选工程支线。文中性能指标、状态映射与研究命题均待验证。

---

## 1. 项目定位、约束与核心研究主线

### 1.1 项目定位与硬件/模型前提

**NOA**（*Near-Inference On-Demand Assembler — An Inference-Aware Agent Context & Memory Orchestration System*）是一个面向动态 Agent 工作负载与混合注意力模型的独立 Go 上下文编排服务。其核心研究目标是：**联合管理上下文生命周期、历史编辑与混合模型底层推理状态（KV + GDN 循环状态），在质量与资源约束下最小化长期推理成本。**

项目落地依托以下明确的硬件与模型前提：

- **目标硬件**：AMD Ryzen AI Max+ 395 / Radeon 8060S（`gfx1151`，120 GiB 统一内存 UMA）。内存容量相对充裕，几乎无慢速主机内存/SSD 搬运瓶颈，**核心稀缺资源是 Prefill 算力与长程 Decode 内存带宽**。
- **底层推理引擎**：自研 Go + HIP 推理框架 **`yuuka`**（Go 层负责模型解析、分页 KV、前缀缓存、连续调度、采样与 HTTP 服务；HIP/C++ 负责底层算子，且自带纯 Go CPU Reference Oracle）。同时掌控 `noa` 编排层与 `yuuka` 推理层，构成跨层研究与实证的独特条件。
- **主力模型梯度**：
  1. **`qwen35`（Qwen3.5-4B）**：开发联调、双 GGUF golden 与 CPU/GPU 数值等价对齐；
  2. **`qwen35moe`（Qwen3.6-35B-A3B，256 选 8 稀疏 MoE）**：同 KV/State 底座下的真实多轮编码 Agent 压测与消融主力；
  3. **`qwen4exp`（Qwen3.8-Flash-Next，含 QSA 稀疏索引与 PLE）**：复杂度最高，延后适配。
- **架构共性**：上述主力模型均为 **3:1 混合注意力架构**（75% Gated DeltaNet 线性循环状态层 + 25% Full/QSA 注意力层），同时设计向下兼容纯 Transformer 模型。

### 1.2 核心矛盾、差异化研究主线与工程原则

截至 2026 年底，单点工程能力（静态工具表 + Logit Masking、四区排布、显式多断点、混合状态 SSD 落盘、纯 Transformer 侧延迟删改、独立文档块 GDN 合成）均已有成熟工业实践或学术先例。针对前后步骤相互依赖的 Agent 多轮轨迹，NOA 将检验历史编辑如何影响混合模型的两类状态，以及已有方法在这类任务上的适用边界。

结合混合架构中观察到的**双通道功能偏向与非对称可修复性假设**（`arXiv:2609.04434` 在检索、风格与语言遵循任务上显示 25% Full Attention KV 偏向精确事实召回且随长度 $O(L)$ 膨胀，75% GDN 循环状态偏向行为/风格控制且为常数 $O(1)$ 空间/带宽；需明确：**3:1 GDN 与 Attention 层在真实前向中交替更新同一条隐藏状态流并经过 MoE，功能偏向不等于计算独立**），NOA 将第一期研究聚焦于一个核心科学问题（工作方向：*Selective State Repair for Context Editing in Hybrid Language Models*）：

> **核心科学问题**　历史删除后，注意力 KV 与 GDN/Conv 的偏差如何传播和相互作用？为什么只恢复一个通道有时会让输出离精确结果更远？能否利用可复现的非对称性与局部性，在守住任务质量的前提下减少后缀重算？

（注：编辑语义 `EVICT` / `RETRACT` 仍是核心实验变量，但不再提前限定必须由语义预测才能解释误差规律——主导因素也可能是编辑距离、注意力依赖、GDN 衰减特性或模型层级。）

```text
  [核心研究主线 · P0 = C1 + C2]                       [工程支撑 · 按需分批穿插]
  R0：Python / Transformers 直接运行 Qwen3.5-4B BF16（1–2 周）
    双通道归因与距离扫描 → 加性诊断 → 真实轨迹 → D0 选型 → 位置与行为对照
        │
        ▼
  R1（Phase 3A-0）：yuuka 纯 Go CPU 复核关键发现、失效条件与候选修复方法
    Qwen3.5-4B Q4_K_M → Qwen3.6-35B-A3B 量化 MoE
        │                                             ◄── Phase 1 (E1) 工程支撑按需分批落地
        ▼                                                 工具协议 / pi 联通 / 精确多断点缓存
  C1 机制研究：双通道交互 / 距离与位置 / 任务类型           真实编码轨迹与同字节预算测量
        │
        ▼
  C2 低成本历史删除：按 R1 证据选择主攻方向
    L0 质量不足且有可利用的局部性 → 验证 L1 联合或选择性修复
    L0 已能维持质量 → 验证复用边界、连续编辑风险与 L3 精确回退
    对照：精确重算 L3、HYPIC、LinearKV
        │
        ▼
  离线 Oracle 估算逐次选择相对最佳固定策略的额外收益 x
        ├── x < 10%        保留固定方案
        ├── 10% ≤ x < 20%  只验证简单规则
        ├── x ≥ 20%        启动 P1 研究，验证 C3 自适应选择
        │
        ▼
  Phase 3A 统一验收：任务质量、连续编辑误差、成本与强基线对照
        ├── 未通过 → 记录发现和失效条件，停止 GPU 移植
        └── 通过 → Phase 3B：胜出算法写入 yuuka HIP，在 AMD AI Max+ 395 上验证真实编码任务
  [P2 移出第一期主线] C4 (原 Phase 2 联合规划) / L2-B (跨会话记忆注入 INJECT) / Phase 4 产品化
```

由此确立五条工程与研究原则：

1. **聚焦历史删除**　第一期围绕 **C1（机制）和 C2（低成本历史删除）**，先做单次 `EVICT` / `RETRACT`，再验证连续多次编辑的误差累积。C3 条件触发，C4（联合规划）、L2-B（记忆注入）、任意重排、多段同时删除、复杂遮罩与 SSD 落盘均移出第一期必经主线。
2. **存储与呈现解耦（Compiled View）**：编译器按变化频率与语义生命周期组织上下文，在合法消息或内容段边界标注缓存断点，工具续写保持消息顺序，并记录轻量生命周期元信息。
3. **先验证核心假设、再分批投入工程**：先以低成本 `R0 → R1` 验证双通道与局部性假设；`Phase 1` 工程基础设施按研究需求分批穿插实现，不要求先做完所有 Agent 工程与联合规划才研究核心算法。
4. **先过 CPU Oracle 门禁、再写 HIP Kernel**：`R1`（3A-0）与 Phase 1 保持 `yuuka` **零 HIP Kernel 改动**；进入 Phase 3B（HIP 落地）前，必须先在 Phase 3A 的 `yuuka` 纯 Go CPU Reference Oracle 上完成三层评测与双口径消融，仅将胜出原语落入 HIP 生产路径。
5. **底层同构、保留长期扩展口**：保留 NOA 作为长期通用上下文与记忆系统的完整愿景；`ContextSource`、`Scope`、精确多断点基础工程与 `yuuka_cache` 命名空间保持干净扩展口，供后续独立推进 `C4`、`L2-B` 与 Phase 4 产品化/群聊（`kei-plugin-agent`）。

### 1.3 预期研究贡献优先级、已有工作边界与第一轮范围

以下预期贡献均待实证验证；复用的代码、数据集及基线见第 5 节预研计划与第 6 节文献对照。

| 优先级 | 预期贡献 | 已有工作基础 | NOA 要验证的新增问题与定位 |
| --- | --- | --- | --- |
| **P0（核心保留）** | **C1 机制研究** | `Split-Prefill`、`HyLaMAS` 的双通道分离与状态交换 | 系统揭示混合模型在历史删除后的双通道误差归因、跨层传播、随距离衰减、层/GDN 头影响差异以及 `EVICT` vs `RETRACT` 编辑语义的影响，验证能否在新任务上复现。 |
| **P0（核心保留）** | **C2 低成本历史删除** | `HYPIC`、`LinearKV` 的状态复用及 `DASC` 的保留周期研究 | 若 L0 损害质量，验证 L1 能否比 L0 准确且比 L3 便宜。若 L0 已足够，验证可复用条件、回退规则及净收益。两条路线均与 `HYPIC`、`LinearKV` 对照。 |
| **P1（条件触发）** | **C3 语义感知的在线选择** | `AKV`、`Contexture`、`CARTA` 的历史管理与缓存协同 | **不预设必做**。先以离线 Oracle 对比最佳固定策略的理论额外省算空间：**`x < 10%` 不开展独立选择器研究 / `10% ≤ x < 20%` 使用简单规则 / `x ≥ 20%` 才单立 C3 自适应选择器研究**。 |
| **P2（移出第一期主线）** | **C4 精确层联合规划**（原 Phase 2） | `CADOC`、`Contexture`、`CARTA`、`Sparse Prefix Caching` | **保留精确前缀、多断点快照与真实成本测量基础工程**，暂停联合规划算法及专用离线优化器研发；作为独立后续课题，仅在未来轨迹暴露严重冲突或 C1/C2 证伪时重启。 |
| **P2（移出第一期主线）** | **`L2-B` 跨会话记忆注入（`INJECT`）** | `Split-Prefill` State-swap、`HyLaMAS` | 属于外部记忆引入而非历史影响消除，目标、算法与评测方式均独立，剥离为未来第二项独立研究课题。 |

**第一轮研究范围边界**：
- **必须包含**：`EVICT` 冗余删除、`RETRACT` 过期事实撤销，以及后期必要的**连续多次编辑误差累积验证**；
- **明确推迟**：`INJECT` 跨会话记忆注入、任意历史重排、多段同时删除、完整长期记忆系统、多 Agent 共享缓存与群聊。

---

## 2. 总体架构与仓库边界

### 2.1 三仓库职责分工

```text
  [pi (Phase 1 深度 Extension)]  [其他通用 Agent (Phase 4 MCP/Proxy)]  [kei-plugin-agent (Phase 4)]
                   │                               │                                 │
                   └───────────────────────────────┼─────────────────────────────────┘
                                                   ▼
  ┌──────────────────────── NOA (独立 Go 单仓 · 研究轻核启动) ──────────────────────────┐
  │  adapters/ : Phase 1 薄 pi Extension (TS) ；Phase 4 补透明 Proxy / MCP              │
  │  compiler/ : 四区静动编译器 + 语义生命周期/编辑候选标注 + 产物外置 / 联合决策规划   │
  │  gateway/  : OpenAI/yuuka 代理网关 (接普通后端自动降级) + TTFT/命中率/失配观测      │
  │  source/   : 可插拔 ContextSource 接口 (Phase 1 零依赖夹具 → Phase 4 开源/原生三表) │
  │  bench/    : 真实多轮轨迹录制、语义标注、同预算对比压测、Rewrite/Eviction 归因与模拟│
  └────────────────────────────────────────────┬───────────────────────────────────────┘
                                               │ 标准 OpenAI + yuuka_cache v1 (v2 按需演进)
                                               ▼
  ┌───────────────────── yuuka (自研 Go+HIP 引擎 · Boring Runtime) ────────────────────┐
  │  Go 层 : OpenAI tools 协议 / 多断点混合前缀池 (KV+GDN+Pin) [支线: Mask / Persist]  │
  │  CPU Reference Oracle : R1 (3A-0) 2×2 配对实验 → 3A-1/3A-2 C1 机制与 C2 方案消融     │
  │  HIP 层 : R1 与 Phase 1 零改动 → 仅在 Phase 3A 门禁通过后为胜出方案编写 HIP 内核│
  └────────────────────────────────────────────────────────────────────────────────────┘
```

- **`yuuka`**：保持 *Boring runtime*，只提供通用算力、分页 KV、GDN 循环状态快照、前缀池、工具协议与未来双通道状态操作原语，不掺杂业务语义。
- **`noa`** 承担语义生命周期建模、编译、决策规划与实验评测。根目录为 Go 模块，TypeScript 适配插件放在 `adapters/pi-extension/`，R0 的 Python 实验放在 `research/`。各自管理依赖。
- **`kei-plugin-agent`**：既有群聊插件，Phase 1–3 保持稳定不动，Phase 4 按需接入。

### 2.2 对外三档渐进集成

| 集成档位 | 适用对象 | 职责划分 | 规划阶段 |
| --- | --- | --- | --- |
| **档位 3：深度 Extension / SDK** | 开放生命周期钩子的 Agent（Phase 1 为 `pi`，Phase 4 为 `kei-plugin-agent`） | 经官方 Hook 移交压缩与视图编译权，消除双重压缩冲突，采集真实轨迹并承载研究实验 | **Phase 1 主线优先** |
| **档位 2：透明 OpenAI Proxy** | 可配置 `base_url` 的开源 Agent | 透传 `/v1/chat/completions`，自动标注前缀断点、消除格式/历史 Rewrite 失配并记录观测 | **Phase 4（主线网关预留入口）** |
| **档位 1：纯 MCP 外挂** | 封闭/黑盒 Agent（Claude Code、Cursor、Codex 等） | 不干涉宿主会话压缩，仅暴露 `ctx_search` / `ctx_read` / `ctx_remember` 工具 | **Phase 4** |

### 2.3 核心设计模式选型

仅选用 4 个直接对应架构边界的模式，不做过度抽象：

- **Repository / Adapter（`ContextSource`）**：隔离底层数据源（Phase 1 本地夹具 / Phase 4 开源桥接或原生三表）。
- **Pipeline + Profile（`compiler`）**：轻量责任链（权限/作用域裁剪 → 生命周期标注 → 预算与编辑规划 → 四区排序）配合场景 Profile。
- **Proxy / Handle（大产物外置）**：长工具输出仅向模型暴露 L0 摘要和句柄，配合 `ctx_read` 按需分段展开。
- **Strategy（状态修复与策略抽象）**：在 Phase 3A CPU Oracle 消融中统一抽象 L0/L1 状态修复算子、强基线及条件触发的策略选择器，便于同台可复现对比。

---

## 3. 五大逻辑模块技术路线

### 模块 ①：统一上下文存储与生命周期模型（Context Store）

- **Phase 1–3 研究轻核形态**：只定义 `ContextSource` 读写与检索接口，内置**零外部依赖的本地文件/内存夹具**；重点围绕上下文块维护与推理成本直接相关的轻量生命周期元信息（无需引入重型数据库或 LLM 预测）：
  - 基础量度：`length`（Token 长度）、`zone`（Zone 1–4 归属）、`semantic_class`（`Control` / `Evictable` / `Retractable` / `Fact` / `Transient`）；
  - 生命周期与成本信号：`lifetime`（预期保留轮次）、`edit_probability`（未来替换/删除概率）、`required_until`（硬保留约束）、`recovery_cost`（外置后重读成本）。
- **Phase 4 完整演进形态**（按实际体验决定桥接成熟开源如 `OpenViking`/`Hindsight`，或落原生 Go 单库三表）：
  - `raw_events` 原始消息缓冲池 + `ContextNode`（`episode`/`fact`/`profile`/`doc`/`skill`/`tool`/`artifact`，含 `scope`/`version`/`l0-l2`/`valid_until`）+ `ContextEdge`（同库轻量 1–2 跳关系边表），检索采用 BM25/Trigram + 向量 + `scope` 硬过滤。
- **明确不做**：不做操作系统级 FUSE/虚拟文件系统（如 `AGFS`），不部署独立图数据库，不做 Markdown 文件原地并发 `MERGE`。

### 模块 ②：异步摄入与记忆治理（Ingestion & Consolidation，Phase 4）

- **双通道写入**：慢通道后台异步消费 `raw_events` 生成 L0–L2 与轨迹沉淀并推进 `archived_seq` 归档游标；快通道经 `ctx_remember` 毫秒级直写显式指令与关键结论。
- **Phase 1–3 约束**：主线研究阶段不投入重型后台抽取与群聊算子（话题解缠、主体/信源分离、群梗学习均排入 Phase 4）。

### 模块 ③：能力访问、产物外置与渐进披露（Access & Progressive Disclosure）

- **Phase 1 主线（静态核心工具表 + 最小 `tool_choice: "none"` 禁用）**：按场景固定精简核心工具表与确定性 Schema 顺序，Phase 1 主线开放 `tool_choice: "auto"` / `"none"`，不因每轮增删工具定义击穿 Zone 1 前缀；其中 `tool_choice: "none"` 在主线通过 `yuuka` 极简 `LogitProcessor` 禁用单个规范控制 token `<tool_call>` 实现。
- **拆出为可选工程支线 `Phase 1-ext-mask`（复杂 `allowed_tools` 工具名白名单遮罩）**：`<function=...>` 字节级前缀匹配、共享名称前缀、跨 `>` Token 处理、非空 `allowed_tools` 遮罩与 NOA 受限模式 Fail-Closed 策略已在 [`docs/protocol.md`](protocol.md) 定稿，因属已有成熟工业实践（Manus 模式）且显著拉长进入实验闭环的周期，拆出主线按需独立实现。
- **大产物外置与最小读取闭环（Phase 1a-2）**：
  - 工具返回超长文本（如 >1.5k Token）自动转存为 Artifact，上下文中仅留 L0 摘要与句柄；
  - 提供极简工具 `ctx_read(uri, offset, limit)` 供模型按需分段读回原文，且 `tool_result` 拦截器对 `ctx_read` 自身返回豁免二次外置（完整 `ctx_search`/`ctx_remember` 与长尾 `defer_loading` 留至 Phase 4）；
  - **前缀保护边界**：一次性大产物仅在当次请求末梢展开；Phase 1 常规进入 Zone 3 的 `ctx_read` 返回保持严格 Append-Only 至整块归档，历史中途删除与状态修复留给 Phase 3 系统研究。

### 模块 ④：上下文编译器与联合规划层（Context Compiler & Planner）

- **四区静动排布契约**（按变化频率划分逻辑区域，工具续写时 Zone 4 后面仍可追加 Zone 3 消息）：
  - **Zone 1 `[极静 · Profile 级共享]`**：System Prompt + 静态核心工具 Schema + 顶层 L0 目录（`messages[0].content[0]` + 尾部分隔符 `\n\n`）；
  - **Zone 2 `[低频 · 工作区/群共享]`**：固定标题 + 工作区常驻规则（`messages[0].content[1]`）；
  - **Zone 3 `[追加 · Append-Only 历史窗]`**：近期原始对话流与常规工具/拉取块，Phase 1 按整块 Chunk 归档；Phase 3 在此区域研究因果链历史删除（`EVICT`/`RETRACT`）的选择性状态修复；
  - **Zone 4 `[瞬态]`**：时间、短记忆和 RAG L1 附在当轮 `user` 消息尾部，工具续写期间保持不变，下一用户轮剥离。
- **断点协议与 `pi 1.10.0` 适配边界**：
  - 严格对齐目标 GGUF 原生模板（工具表输出在 `system` 正文之前，单 `system` 在 `messages[0]`）；断点统一按 `msg_index` 声明（仅 `messages[0]` 开放 `part_index: 0`，连续 `tool` 组仅在组尾打断点），由 `yuuka` 单次整串分词并做字节→排他 `token_offset` 映射；
  - `pi` Extension 固定 Provider `baseUrl` 指向 NOA 入口并配置 `compat`（详见 [protocol.md 第 3.2 节](protocol.md#32-pi-适配器hook-职责边界与-reasoning_content-往返约定)），主线使用 `before_agent_start`、`context_with_system`、`tool_result`、`session_before_compact`、`before_provider_request` 五个 Hook 传递 `session_id` 与结构化 `system`（`policy_id` 与 `tool_call` 白名单复核归属 `Phase 1-ext-mask` 支线）。
- **P2 可选扩展（C4 联合规划，移出第一期主线）**：Phase 1 保留精确缓存、多断点快照与真实耗时观测；「编辑时机 + 快照位置」双向联合优化模型（$\min \mathbb{E}[C_{\text{prefill}} + C_{\text{decode}} + C_{\text{snapshot}} + C_{\text{restore}} + C_{\text{retrieval}}]$）暂移至 P2 独立后续课题，仅在未来真实轨迹暴露严重快照/编辑冲突或 C1/C2 证伪时重启。

#### 四区编译与动态装配的渐进式实施计划

**动态装配**决定本轮需要哪些内容、哪些内容到期退出。**四区编译**按生命周期组织消息，保持稳定前缀并标注缓存断点。历史发生变化时，**状态修复**尝试减少保留内容的重算成本。

R0、R1 和 C1/C2 初期可以独立开展。需要真实工具调用和轨迹时，按 1a-1 → 1a-2 分批接入工程能力，可与研究并行。

| 阶段 | 所需能力 | 验证重点 |
| --- | --- | --- |
| R0 | 用 Python / Transformers 直接运行 4B BF16，无需 `yuuka` 或四区编译器 | 已完成归因、距离扫描、真实轨迹、D0 裁决及位置与行为对照。本轮跳过 L1 原型 |
| R1 | 在 `yuuka` 纯 Go CPU 参考实现上回放关键样本，无需接入 `pi` | 在量化 4B 和 35B MoE 上复核误差趋势、失效条件和候选修复方法 |
| C1 / C2 初期 | 用公开轨迹和受控样本标注块边界、生命周期与删除类型 | 定位误差集中的区域，比较直接复用、局部修复和精确重算 |
| Phase 1a-1 | 接通 `pi → NOA → yuuka`，将系统规则与工作区规则分别编入 Zone 1、Zone 2 | 只修改工作区规则时，Zone 1 的 Token 与断点保持不变 |
| Phase 1a-2 | 补齐 Zone 3 历史追加与 Zone 4 按用户轮装配，接入多断点、长输出外置和 `ctx_read` | 验证同一用户轮内工具续写、跨轮动态内容退出与外置原文按需读回 |
| Phase 3B | 仅在 Phase 3A 通过后，将 `EVICT` / `RETRACT` 编译为已验证的修复指令或精确回退 | 在相同编辑后输入下对比精确重算，测量任务质量与累计推理成本 |
| Phase 4 | 接入长期记忆存储、检索与治理，扩展按需装配 | 验证跨会话召回、作用域隔离和检索到编译的总延迟 |

例如，检索片段随当轮用户消息进入 Zone 4，后续工具结果仍按顺序追加到 Zone 3。下一用户轮移除旧片段时，Phase 1 只能恢复首个变化 Token 之前仍有快照的最长匹配前缀并重算后缀。Phase 3B 才对符合条件的删除尝试局部修复。权限撤销与敏感信息删除始终走精确路径并清理缓存。

### 模块 ⑤：推理引擎状态与缓存协同（`yuuka` 侧）

`yuuka` 在 `R1`（Phase 3A-0）先用纯 Go 验证双通道假设，随后按 C1 的证据选择 C2 消融方案。Phase 1 精确多断点工程按需穿插推进，仅将通过验收的胜出原语移入 HIP。

1. **阶段 A（Phase 1 主线，纯 Go，零 HIP Kernel 改动）**：
   - **OpenAI 工具协议与最小 `tool_choice: "none"` 支持**：支持 `tools`、`tool_choice`（`"auto"` / `"none"`）、`tool_calls` / `role: "tool"`、`reasoning_content` 往返、Qwen 原生 XML `<tool_call>` 渲染与 `serving` 层规范控制 Token 解析状态机（流式与非流式共用）、SSE 末包 `usage` + `yuuka` 观测块；`engine/sampling.go` 保留极简 `LogitProcessor` 回调与 greedy/随机双路径全 `-Inf` 显式报错，主线仅用于 `tool_choice: "none"` 在正文阶段屏蔽单个规范控制 token `<tool_call>`（保留遮罩前原始 `logits` 防缓存污染）；
   - **显式多断点非破坏性混合缓存与 EOS 前终态锚点**：`PrefillOnce` 经过合法断点时执行保留活跃页表的非破坏性快照（整页 `Retain` + 非对齐尾页 CoW 拷贝 + 配对 GDN/Conv `Snapshot()`）；严格查找契约（等长命中必须有有效 `logits`，绝不对无 `logits` 混合快照回退 1 Token）；`cache_decode_end` 仅保存自然 EOS 前已实际送入模型执行的真实序列状态；
   - **混合前缀池与研究级内部观测**：扩展平铺 `PrefixCache` 支持多断点与 Pin 保护（共享页回收按实际归还 `free` 列表的物理块数判定）；内部统计按**实际物理常驻字节（KV 页 + GDN/Conv 状态 + Logits）**计量，并记录 `snapshot_ms`、`restore_ms`、`snapshot_bytes` 以及快照 `created / skipped / evicted` 生命周期事件供 `bench` 离线归因；沿用现有 Post-RoPE Paged KV，不把 Radix 树作为 1a 正确性前提；
   - **拆出为可选工程支线（`Phase 1-ext`，均零破坏兼容协议）**：
     - `Phase 1-ext-mask`：非空 `allowed_tools` 字节级工具名白名单遮罩（共享前缀、跨 `>` Token）与 NOA 受限入口 Fail-Closed 策略复核；
     - `Phase 1-ext-persist`（原 Phase 1b）：Zone 1/2 热快照（KV 页 + 循环状态 + 版本校验）本地 SSD 持久化。
2. **阶段 B（Phase 3A-1/3A-2 CPU Oracle 消融 → 3B 胜出原语 HIP 落地）**：
   - **C2 历史删除的算子与基线分工**
     - **L0（`KV-Only Drop` — 最低成本基线）**：保留 75% GDN 状态，**免去保留历史的模型前向重算**与 $(T_C, S_{C|0})$ 存储，仅在 25% Full Attention 层执行 KV 删除、位置修正与页管理（用于检验最简复用下限，不默认用于错误撤销或敏感删除）；
     - **L1（局部状态修复候选）**　若 L0 有可复现的质量损失且干预显示局部收益，比较固定原层输入修复循环状态与重算有限窗口隐藏态、同步更新 KV 和循环状态的方案。按头修复需要单独的输出干预证据。
     - **`HYPIC` / `LinearKV`（已有强基线）**：`HYPIC`（$(T_C, S_{C|0})$ + `Conv1d` 衔接 + Seam Window）与 `LinearKV`（单状态初始化 + 注意力修复）作为非前缀复用强对照；
     - **L3（精确前缀回退重算 — 正确性与性能基线）**：数值参考、精确性能基线，以及强污染 `RETRACT`、权限撤销与敏感信息删除的强制精确路径；
     - **`L2-B`（跨会话选择性记忆注入 `INJECT` — P2 移出第一期）**：独立后续研究课题，第一轮不纳入核心实验范围。
   - **近似状态缓存隔离硬不变量（防 `AKV` history dependence 污染）**：L0/L1 等近似编辑产生的状态默认仅在对应实验或会话内隔离使用，**严禁写入仅按 Token 序列匹配的公共精确前缀缓存**；未来确需跨请求复用时，缓存键必须显式编码状态的形成历史。
   - **条件触发的在线选择特征纪律（P1 · C3）**：CPU Oracle 阶段允许利用离线指标（如相对精确重算的隐藏态偏移）揭示误差传播规律；仅当离线 Oracle 证明相对最佳固定策略有足够额外省算空间（`x ≥ 20%`）而触发 C3 时，在线自适应选择器**仅允许使用决策当时低成本可得特征**，且特征采集、选择器执行与失败回退开销均须计入总成本。
   - **明确不做**：不以 `CacheBlend` 为主底座，不引入 `Pie` Wasm 运行时，不对 <256 Token 短块做重型状态合成，未经 CPU Oracle 实证不直接写重型 HIP 内核。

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
│   ├── r0/                    # R0 总体方案、阶段实施与验收
│   └── protocol.md            # Phase 0 产出：NOA ↔ yuuka 协议契约规范
├── research/                  # R0 本地源码，与主项目共用 Git 仓库
│   ├── noa_r0/                # Python 实验模块
│   ├── tests/                 # 单元测试与模型自检
│   ├── configs/               # 实验配置
│   ├── scripts/               # 本地同步与远程执行入口
│   └── pyproject.toml         # Python 依赖声明
├── cmd/
│   └── noa/                   # 服务与 CLI 入口
├── internal/
│   ├── protocol/              # OpenAI 子集与 yuuka_cache 扩展结构、降级转换
│   ├── compiler/              # 四区静动编译器、生命周期标注、产物外置与联合规划
│   ├── gateway/               # HTTP/SSE 代理网关与逐轮 TTFT/命中率/失配观测
│   └── source/                # ContextSource 接口（Phase 1 零外部依赖本地夹具）
├── bench/                     # 轨迹录制、语义标注、同预算压测、失配归因与离线模拟器
└── adapters/
    └── pi-extension/          # 独立 TS 子项目（自带 package.json / tsconfig.json）
```

### 4.2 各阶段代码规模预估汇总

| 阶段 | 涉及仓库与范围 | 预估新增/改动规模（含测试） |
| --- | --- | --- |
| **Phase 0**（已完成） | `noa` 协议契约冻结与仓库骨架 | ~100–200 LOC（文档为主） |
| **预研阶段 `R0`（P0，已完成）** | `research/` 复用 `split-prefill` 与 `SWE-rebench`，借鉴 `HyLaMAS` 自检。已验收到两项补充对照 | [实验结果与 R1 交接](r0/results/README.md)，机时口径见[总体方案](r0/overview.md) |
| **Phase 3A-0 / `R1`（P0 · 目标模型复核）** | `yuuka` 在 4B 量化与 35B MoE 上复核关键实验，筛选候选方法 | **约 300–800 LOC**（纯 Go，0 HIP，含补充对照复核，候选原型移植另计） |
| **Phase 1（`E1` 工程支撑 · 按实验需求分批推进）** | `yuuka` 纯 Go（1a-1 工具协议/模板/状态机/最小 `tool_choice: "none"` + 1a-2 多断点缓存/同字节统计/快照事件日志）<br>`noa` 轻核（四区编译 + 薄 `pi` Extension + `ctx_read` + 研究级 `bench/`） | 合计 **2,500–4,500 LOC**（0 HIP；按实验需求分批落地，不阻塞核心算法研究） |
| **Phase 1-ext（可选工程支线，不阻塞主线）** | `1-ext-mask`：非空 `allowed_tools` 字节级白名单遮罩 + 受限入口 Fail-Closed<br>`1-ext-persist`（原 1b）：Zone 1/2 热快照 SSD 持久化 | `1-ext-mask`: `yuuka` **450–750** + `noa` **250–450 LOC**<br>`1-ext-persist`: `yuuka` **500–900** + `noa` **50–150 LOC** |
| **Phase 3A-1 / 3A-2（P0 · C1 机制与 C2 方案验证）** | `yuuka` 纯 Go 离线实验台，按证据验证局部修复或 L0 适用边界，均测连续编辑累积并对照 `HYPIC`、`LinearKV`。C3 仅在 Oracle 额外收益 ≥20% 时触发 | **含 L1 时 1,500–3,200 LOC**，仅 L0/L3 时按 R1 结果重估。纯 Go 0 HIP，若触发 C3 另增约 500–800 LOC |
| **Phase 3B（P0 条件触发 · 胜出原语 HIP 落地）** | `yuuka` 仅实现胜出原语的 HIP + `yuuka_cache` v2；`noa` 接入真实 Coding Agent 端到端验证 | **待 Phase 3A 确定胜出算法后再精确估算**（粗估约 1,400–3,200 LOC 区间，高不确定性） |
| **P2 可选后续研究（移出第一期必经主线）** | **C4（原 Phase 2 联合规划）**：离线摸底 300–600 + 在线联合规划 800–1,600 LOC（推迟 **1,100–2,200 LOC**）<br>**`L2-B`（跨会话记忆注入 `INJECT`）**：独立第二研究课题 | 均从第一期主线推迟，按需单独立项 |
| **Phase 4（长期产品化与场景拓展，可并行）** | `noa` 完整记忆治理与三档接入（MCP/Proxy）+ `kei-plugin-agent` 群聊接入 | 开源桥接 **500–800** / 原生三表 **1,800–2,500 LOC**；群聊 **1,200–1,500 LOC** |

---

## 5. 分阶段推进计划与验收标准

### Phase 0：协议契约定型与仓库骨架（已完成）

- **产出**：冻结 [`docs/protocol.md`](protocol.md)（定义 `yuuka-cache/v1` 请求/观测/降级契约及双工具往返示例），初始化 `go.mod`、`.gitignore` 与 [`docs/README.md`](README.md)。

---

### 预研阶段 `R0` → `R1`（先验证研究假设，再按需接入工程能力）

R0 在本地 `noa/research/` 开发，源码、测试、配置与 [R0 实施文档](r0/README.md) 同仓管理。由开发机单向同步到指定 AI 容器的 `~/noa-research/`，在容器内安装依赖、下载模型与数据、运行测试和实验。原始数据与运行产物留在容器，核验后的结论写回 `docs/r0/`。同步范围、运行版本和验收步骤见 [R0-A](r0/phase-a.md)。

R0 用 PyTorch 和 Hugging Face Transformers 直接加载 Qwen3.5-4B BF16，无需启动 NOA 服务或 `yuuka`。在 Radeon 8060S、seed 42 下，[受控撤销](r0/results/phase-b.md)有 21/180 例在恢复完整 KV 后首步 KL 恶化超过数值参考。[真实轨迹](r0/results/phase-c.md)的 16 例撤销中未复现这种恶化。精确重算答对 10 例，直接复用保住其中 8 例。两批的任务和证据位置不同，后续按样本复核。在 `yuuka` 完成 R1 后，再按结果推进 Phase 3A-1/3A-2 和 Phase 3B。

- **第一阶段引入的开源项目与边界**（严格收敛，避免多线维护）：
  - **P0 直接复用**：[`kirillTerra/split-prefill`](https://github.com/kirillTerra/split-prefill)（MIT，复用 Qwen3.5-4B 缓存快照与交叉组合；注意上游 `uv.lock` 锁定的 `transformers==5.16.1` 已将状态字段改为字典与快照代码不兼容，优先试 `transformers==5.12.0` 或做小型适配，暂不装 `FLA`/`causal-conv1d`，且须补充“带完整 KV 的恢复一致性 + 同 KV 扰动循环状态可观测”两项自检）、[`nebius/SWE-rebench-openhands-trajectories`](https://huggingface.co/datasets/nebius/SWE-rebench-openhands-trajectories)（CC BY 4.0，6.7 万+ 完整工具轨迹，用于按 `instance_id` 划分构造真实上下文中的受控 `EVICT`/`RETRACT` 样本）；
  - **P1 局部借鉴**：[`aaron-sz/HyLaMAS`](https://github.com/aaron-sz/HyLaMAS)（Apache-2.0，借鉴微型随机模型 CPU 自检与状态操作）；
  - **明确推迟/不移植**：[`redai-studio/Nebula`](https://github.com/redai-studio/Nebula)（`HYPIC` 继任仓，CUDA-only，仅读源码与提取 PyTorch Reference，不移植 AMD）、`AKV`（仅借策略与操作历史表达）、`TraceLab` 与 `Sparse Prefix Caching`（后者无明确许可证，仅参考算法思路独立实现，不复制源码）。
- **R0 实验顺序**（第 1–8 步已验收，第 7 步按规则跳过原型）
  1. **`R0-0` 环境与兼容性验证**。在指定 AI 容器核验 ROCm、BF16、模型与缓存接口。环境排障累计 2 小时仍受阻，或机时超出预研预算，记录原因并转 R1 补做核心实验。
  2. **`R0-1`（论文最小复现）**：抽样复现 `split-prefill` 的 `verify` / `battery` / `stateswap` 并通过 NOA 补充的两项带 KV 自检。
  3. **`R0-2`（NOA 2×2 原创实验）**。按下文 Phase 3A-0 的 A/B/C/D 定义与变量控制，执行中间区间 KV 删除、后缀 Post-RoPE Key 位置修正与四组评测。**Δ-RoPE 须先通过原生 RoPE 参考自检**（对同一未旋转 Key 验证 $R(-\Delta)R(p)K \approx R(p-\Delta)K$，核对 Qwen3.5-4B 192 维非旋转维、Value 与空删除严格不变）。先跑 20 样本冒烟，再放量至 360 样本探索矩阵（EVICT/RETRACT × 64/256/1024 × 前/中/后）。当前答案依据放在后缀开头，按需抽样做窗口 KV 替换诊断。
  4. **`R0-3` 后缀距离扫描**。从 `EVICT` 和 `RETRACT` 各抽取一组受控样本，固定前缀、删除块和问题。用同一段中性文本的前 $d$ 个 Token 作为后缀，取 0、64、256、1024、4096，保持正确答案不变。每个距离分别构造原始与编辑后历史，按相同编辑后位置运行四组。无需把 360 个样本全部扩展到五档距离。
     - 扫描将答案依据固定在前缀。$d=0$ 的同源快照分叉自检中，A 与 B、C 与 D 的输出应分别在数值容差内一致。正式五档统一整段预填充，单独标定不同输入长度引起的数值偏差。
     - 以每个距离自己的 A 组为基准，绘制 KV、循环状态和联合误差增量随距离的曲线，记录衰减、持续、放大或非单调变化。曲线反映前缀证据固定时的输出偏差，不能单独证明窗口修复有效。
  5. **`R0-4` 逐层、逐头初筛**。在同一批样本上，对齐问题输入前的状态，逐层、逐 GDN 头比较原历史与精确删除后的循环矩阵，Conv 状态分开统计。按距离汇总相对偏差，检查高偏差是否集中在少数层或头。偏差大小不能直接说明修复该头能改善任务质量。
  6. **`R0-5` 公开真实轨迹验证**。通过[共用加性诊断](r0/supplement.md)自检后，从 `SWE-rebench` 冻结 30 个不同任务，按[真实轨迹方案](r0/phase-c.md)拆分冗余删除、干净撤销和自然耦合撤销。24 个探索任务用于测量首步 KL、Top-1、完整答案保持率、额外旧事实残留率及两个加性 KL。6 个留出任务零预测，交给 R1。
  7. **`R0-6` 决策与可选原型**。按 [D0 规则](r0/phase-d.md)计票，两档窗口在两种语义下均为 0/10，单头最高分别为 1/10、0/10，均低于 6/10。[正式裁决](r0/results/phase-d0.md)为 `skipped`。本轮未执行 L0/L1/L3 原型对照，直接换入精确状态只作诊断。
  8. **R0 补充机制实验**。[Position](r0/results/supplement-position.md) 的 11 个配对组中，四格内有 2 组恢复 KV 的收益反转，计入原 B2 长距端点后有 7 组。端点填充也有变化，不能确定反转距离。[Behavior](r0/results/supplement-behavior.md) 中，直接复用有 23/48 例遵守新规则，24 对中无一对能双向答对。两批使用与 C 相同的[加性指标](r0/supplement.md)，独立保存，不回填 D0 票数。

R0 仅在探索集筛选窗口、层和头，独立留出任务不参与选型。向 R1 交付样本与任务划分、删除边界、问题、模型与分词器版本、四组结果、代表距离和失效例。有原型时附配置与对照结果。保留负例，不在 Python 中扩展完整基线或在线选择器。

---

### Phase 1（`E1` 工程支撑 · 按实验需要分批穿插推进）

> **执行衔接**：Phase 1 为整个研究提供真实 `pi → NOA → yuuka` 工具闭环、精确多断点混合缓存底座与真实编码轨迹，可随 `R0 → R1 → Phase 3A` 的实验需求分批落地，**不再要求先做完全部 Agent 工程才开始核心算法研究**。
>
> **裁剪说明**：非空 `allowed_tools` 字节级白名单遮罩与受限策略中心（`Phase 1-ext-mask`）、Zone 1/2 热快照 SSD 落盘（`Phase 1-ext-persist`）拆出主线，协议字段保持兼容，不阻塞主线实验节奏。

#### Phase 1a-1：模板、工具调用解析、最小 `tool_choice: "none"` 与 `pi` 联通
- **实现需求**：零 HIP 改动打通 `pi → NOA → yuuka` 多轮真实工具调用与 `reasoning_content` 往返闭环，并保持 `tool_choice: "none"` 零前缀破坏。
- **具体改动点**：
  1. **`yuuka` 模板、工具协议与最小单 Token 禁用**（`tokenizer/chat.go`、`tokenizer/bpe.go`、`engine/sampling.go`、`serving/task.go`、`cmd/yuuka-server/main.go`）：原生顺序 `tools` 渲染（`tool_choice: "auto"` / `"none"`，`"required"` 与单函数返回 `400 unsupported_parameter`）、参数对象确定性往返、修正 35B `preserve_thinking` 默认 `false`、单次整串分词与字节→排他 `token_offset` 映射、`serving` 层规范控制 Token `<tool_call>` 解析状态机（完整调用缓冲 SSE、回传 `reasoning_content`，流式与非流式共用）；`engine` 增加极简 `LogitProcessor` 回调与 greedy/随机双路径全 `-Inf` 报错，用于 `tool_choice: "none"` 在正文位置禁用单个规范控制 token `<tool_call>`（保留遮罩前原始 `logits`）；
  2. **`noa` 网关与薄 `pi` Extension**（`internal/protocol/`、`internal/gateway/`、`adapters/pi-extension/`）：按 [protocol.md 第 3.2 节](protocol.md#32-pi-适配器hook-职责边界与-reasoning_content-往返约定) 固定 Provider 地址与 `compat`，消费 `noa` 结构化 `system` 构造两段 `system`（Zone 1 / Zone 2），转发前移除本地 `noa` 元数据并处理普通后端安全降级。
- **验收条件**：
  1. 4B 与 35B 两份目标 GGUF 通过字节及 Token golden（覆盖 Zone 2 改写不伤 Zone 1、连续工具结果合并、参数对象往返、普通多切分 `<tool_call>` 不误触发、`tool_choice: "none"` 禁用规范控制 token 且双路径全 `-Inf` 显式报错、遮罩不污染缓存原始 `logits`、长度截断、**中文 UTF-8 跨 Token + `stop` 字符串 + 工具调用**回归）；
  2. 校验 `pi` 入口两段 `system` 逐字节内容与顺序、上游收不到 `noa`、且 `pi` 开启各档 `cacheRetention` 时均不发出未知字段；
  3. 本机 `pi` 经 SSE 完成真实多轮工具调用与 `reasoning_content` 历史重建。

#### Phase 1a-2：多断点非破坏性混合缓存、最小 `ctx_read` 与研究级压测剖析
- **实现需求**：跑通四区编译与混合前缀缓存闭环，录制 10–20 条带语义标注的真实 35B-A3B 长程编码轨迹，并建立**同物理常驻字节预算、可精确归因失配根因**的评测基线。
- **具体改动点**：
  - **`yuuka`**（`serving/task.go`、`serving/manager.go`、`memory/prefix.go`、`memory/memory.go`）：保留单前缀基线对照能力，实现非破坏性多断点快照、严格等长 `logits` 查找、EOS 前真实终态缓存、`Pin` 保护、共享页按实际空闲页回收、`skipped_covered` 观测、按**实际物理常驻字节（KV 页 + GDN/Conv + Logits）**统计缓存预算，并在内部日志/事件流中记录 `snapshot_ms`/`restore_ms`/`snapshot_bytes` 及快照 `created / skipped / evicted` 事件；另在引擎内部实验开关下支持 **Teacher Forcing 确定性 Decode 回放**（按录制 Token ID 强制送入 `Decode` 执行真实前向，不污染标准 HTTP 协议）；
  - **`noa`**（`internal/source/`、`internal/compiler/`、`adapters/pi-extension/`、`bench/`）：零依赖本地夹具、四区编译（含常规 Zone 4 单用户轮生命周期与上下文块生命周期元信息标注）、超长工具输出外置 + 极简 `ctx_read(uri, offset, limit)`（豁免二次外置），以及研究级轨迹录制、双模式回放与失配剖析套件。
- **验收条件**：
  1. **4B 数值等价与命中证明**：同后端冷算与恢复满足 **greedy Top-1 一致 + GPU Logits 最大绝对误差 ≤ `0.05`**，显式断言 `prefix_hit == true`、精确 `prefix_tokens`/`prefill_tokens` 及非对齐尾页分叉触发 `CopyBlock`；覆盖等长无 `logits` 回退、EOS 前锚点、`skipped_covered`、共享页 Pin 满池降级；验证模型可经 `ctx_read` 分段读回外置 Artifact 原文；
  2. **35B 同字节预算六配置归因对照（拆清两种回放模式）**：录制 10–20 条真实长程编码轨迹，在**相同固定消息、工具结果与相同物理常驻字节预算（KV + GDN/Conv + Logits）**下对比：**A（`yuuka` 关缓存）/ B（`yuuka` 单前缀缓存）/ C-no-multi-bp（四区编排 + 原有单前缀缓存，剥离四区消 Rewrite 独立收益）/ C-no-decode-end（关闭 `cache_decode_end` 剥离终态缓存独立收益）/ C（`NOA + yuuka` 四区多断点 + 终态缓存）/ D（`llama.cpp`）**；明确区分两套回放口径——① **确定性轨迹回放**（Teacher Forcing 按录制 Token ID 执行真实前向，同时保留 `pi` 真实重渲染产生的 Token 差异，隔离回放发散以测缓存机制独立收益）；② **自由生成回放**（模型正常采样并随真实输出演变，测真实命中率与任务收益）。按 [protocol.md 第 5.3 节](protocol.md#53-轨迹回放的-token-复用口径) 分别报告整体复用率与 Zone 1–3 复用率（待测设计目标：C 组 Zone 1–3 复用率 ≥85%、平均引擎 TTFT 相对 A 降低 ≥60%）；
  3. **研究级失配与轨迹解剖报告**：`bench/` 关联 `yuuka` 内部快照生命周期事件，精确区分每次未完全命中的根因（Zone 1–4 哪一区 Rewrite、从未建快照、快照被 Eviction 淘汰或 Token 失配），并定量统计真实轨迹中可编辑历史的占比（过期工具结果 `EVICT`、被修改/错支失效内容 `RETRACT`、跨轮复用块），直接作为 Phase 3 输入。

#### 可选工程支线：`Phase 1-ext`（独立按需实现，不阻塞主线）
- **`Phase 1-ext-mask`**：实现非空 `allowed_tools` 字节级工具名白名单遮罩（共享前缀、跨 `>` Token）与 NOA 受限入口 Fail-Closed 策略复核（验收遵循 [protocol.md 第 9.3 节](protocol.md#93-可选工程支线phase-1-ext-mask--1-ext-persist)）；
- **`Phase 1-ext-persist`（原 Phase 1b）**：实现 `persist: true` 断点的 KV 页导入导出、循环状态打包与模型/KV 版本校验落盘，重启秒启且写盘失败/版本不匹配显式可观测并回退明文 Prefill。

---

### Phase 3（P0 核心研究主线）　混合模型历史删除的误差机制与低成本处理

#### Phase 3A-0 / `R1`（纯 Go，0 HIP）：目标模型复核与候选筛选

R1 复用 `yuuka` 的 KV 页表与 GDN/Conv 快照，不依赖 Phase 1 工具协议。沿用 R0 的样本划分与编辑语义，从[探索集复核清单](r0/results/README.md#r1-优先复核样本)选取正反例，按目标分词器核对 Token 边界和逻辑位置。

1. **`R1-1` 4B 量化复核**。用 `yuuka` 纯 Go CPU 参考实现，在 Qwen3.5-4B Q4_K_M 上复核 2×2 误差归因及代表距离，至少含零距离自检、短距和长距。有拐点或反例时纳入复核。
2. **`R1-2` 35B MoE 复核**。在 Qwen3.6-35B-A3B 量化 MoE 上复核关键样本和失效例。4B 未见规律时仍做小规模复核。
3. **`R1-3` 迁移与失效分析**。复核 D→C 收益反转、位置对照、双向规则切换失效及真实回答失败例，也保留未反转对照。对行为题固定新规则，改变旧规则或题面顺序，区分旧指令残留与默认偏好。以各模型自己的 A 为基准，重核分词距离与数值参考，区分 KL 非加性、logits 加性预测失配和完整答案错误。记录后端、精度和架构差异，不能将差异直接归因于量化或 MoE。
4. **`R1-4` 候选筛选**。有 L1 候选时，仅移植最小必要操作，检查相对 L0 的质量改善与相对 L3 的重算开销。无原型时按机制证据决定是否进入 Phase 3A-1。完整消融、强基线与任务质量验收留在 Phase 3A-1/3A-2。

若环境受阻跳过 R0，R1 直接用受控样本补做 2×2 与五档距离扫描，独立报告两份目标模型的结果。无需复刻整套 Python 探索工具。

- **R0 与 R1 共用的 2×2 交叉实验设计**（原始历史 `[A][B][C]`，删除 `B` 得目标 `[A][C]`）：
  - **A（`KV_exact`, `S_exact`）**：完整精确基准；
  - **B（`KV_drop`, `S_exact`）**：单独测量 Attention KV 残留影响；
  - **C（`KV_exact`, `S_old`）**：单独测量 GDN/Conv 残留影响；
  - **D（`KV_drop`, `S_old`）**：真实 L0 效果与两通道交互放大/抵消效应。
- **四项严格变量控制与 Δ-RoPE 自检**（R1 中 `yuuka` 的 `SetPos()` 与 `Restore()` 独立调用）：① Δ-RoPE 必须先过原生 RoPE 参考自检（$R(-\Delta)R(p)K \approx R(p-\Delta)K$，非旋转维、Value 与空删除严格不变）；② 四组使用完全相同的编辑后 Token 序列与后续测试问题；③ 四组对齐相同的编辑后逻辑位置（不可直接交换快照而漏调位置），且 `S_old` / `S_exact` 均包含完整 GDN 矩阵与 Conv1d 状态；④ 状态交换后必须输入相同的后续测试 Token 重新前向计算输出分布，绝不沿用交换前保存的 Logits。
- 距离复核沿用 R0-3 的零距离自检和逐距离 A 组基准，标注实际复测的距离。R0-4 的层头排序仅作为线索，Phase 3A-1 再用干预实验验证。
- **R1 最小统计报告**
  1. 按模型、编辑语义、删除长度和位置分层。比较编辑语义时匹配后缀长度，距离扫描则单独按 $d$ 报告。每组列出独立任务数、配对样本数和四组误差 $E_A,E_B,E_C,E_D$。各指标分别计算，准确率等先转换为错误率。
  2. 以 A 为基准，报告单独改变 KV 和循环状态的误差增量 $E_B-E_A$、$E_C-E_A$，以及实际 L0 的总增量 $E_D-E_A$。另报 2×2 主效应 $M_{KV}=((E_B-E_A)+(E_D-E_C))/2$、$M_S=((E_C-E_A)+(E_D-E_B))/2$ 和交互效应 $I=E_D-E_B-E_C+E_A$。
  3. 按任务划分探索集和独立留出集（公开轨迹用 `instance_id`），同一任务的所有编辑、距离和四组结果保持配对。按任务整体重采样，报告各增量、主效应和交互效应的配对 95% 置信区间。
  4. 在探索集确定主指标、主导通道的判定规则（含无明显差异的情形）和预测规则，评估前冻结。用在线可得特征预测留出任务的主导通道，与始终预测探索集最常见类别的基线比较，报告命中率、命中率差及其配对 95% 置信区间。样本不足或差异不确定时标为待验证。实际成本收益由 Phase 3A-1/3A-2 验证。
- **三层递进研究门禁与 7 档 Go/No-Go 决策表**（**交互效应 $I$ 是解释机制的重要指标，但不具一票否决权**；围绕 **① 非对称性/局部性 → ② 可预测性 → ③ 可利用性** 三层判定，且权限撤销与敏感删除始终走精确路径）：
  - L0 出现可复现的质量损失，且局部干预跨任务有效 → 推进 C2 的 L1 选择性修复。
  - 两通道联合偏差与加性预测持续不符 → 深入 C1 跨层传播，比较单通道和联合干预，不凭 I 的符号决定算法。
  - L0 在大部分冗余编辑上已足够好 → 将 L0 适用边界与 L3 精确回退作为独立候选，单独验证撤销场景和连续编辑。
  - 非对称性存在但无法由在线特征预测 → 暂缓复杂选择器，优先验证固定方案。
  - 4B 未发现明显规律 → 先在 35B MoE 上做小规模复核；
  - 两个目标模型均未发现可利用规律 → 停止复杂近似修复投入，保留实证发现、精确缓存主线，或按需启用 P2 备选方向；
  - 自检失败或数值实现存在问题 → 实验无效，优先修正实现。

#### Phase 3A-1 / 3A-2（C1 机制与 C2 方案验证，C3 条件触发，纯 Go，0 HIP）
- **推进顺序（第一轮严格聚焦历史删除 `EVICT` / `RETRACT`）**：
  - **Phase 3A-1**　基于公开或录制轨迹与受控编辑集，刻画距离、层与 GDN 头、编辑语义及 MoE 路由变化。按 R1 证据选择联合局部修复，或界定 L0 可用范围与 L3 回退条件。两条路线都验证连续多次编辑的误差累积。
  - **Phase 3A-2（强基线对照 + C3 条件触发评估）**：补齐 **`HYPIC` 与 `LinearKV` 强基线对照**；使用离线 Oracle 计算相对最佳固定策略的理论额外省算空间，**仅当满足 C3 触发门禁时才立项在线自适应选择器**（`L2-B` 跨会话记忆注入移至 P2，不在本阶段展开）。
- **硬性实验纪律**：
  1. **五组完整对照**　A（编辑后全量重算）/ B（L3 精确前缀与后缀重算）/ C（`HYPIC`）/ D（`LinearKV`）/ E（NOA 的 L0 与 L3 回退方案，或已冻结的 L1 方案，触发 C3 后再测自适应选择）。这里的组名只用于算法评测，与 R0/R1 的状态交换四组分开。
  2. **历史删除的差异化正确性目标**：
     - **`EVICT`**（冗余工具输出去壳）：不再直接访问已移除内容，允许保留隐式历史影响，维持任务能力；
     - **`RETRACT`**（错误/过期事实撤销）：须拆分“编辑后全量重算本身能否消除（防止把后续保留文本已引用的旧错归因于 GDN 泄漏）”与“近似修复相对全量重算的额外幽灵残留”；**权限撤销与敏感信息删除强制走精确路径 L3 + 缓存清理**；
  3. **近似状态缓存隔离**：L0/L1 等近似状态严禁进入按 Token 序列索引的公共精确前缀池；
  4. **三层评测样本量**（避免 20 条样本无法支撑 1%–2% 质量结论）：
     - ① 10–20 条真实长轨迹：性能测量、失败模式剖析与参数筛选；
     - ② 大量可自动生成的受控编辑任务：精确检索、旧事实干扰、状态误差与边界消融（支撑 1%–2% 级精度差异统计）；
     - ③ 独立真实编码任务集：报告配对任务成功率与统计置信区间（不拿同轨迹相邻请求冒充独立样本）；
  5. **在线成本闭环**。简单规则与自适应选择器都只能用决策时低成本可得的特征。总成本计入特征采集、决策、修复与回退。
- **P0 对照与离线上限**（不依赖 C3）

  | 子组 | 实验设计 | 要验证的问题 |
  |---|---|---|
  | E-L0 | 固定删除 KV 并修正位置，保留旧循环状态 | 最简单的复用方式会损失多少质量？ |
  | E-L1（有候选时） | 在开发集选定并冻结一套局部修复配置，无候选时列出依据 | 与 E-L0 配对比较，质量改善多少、成本增加多少？与 L3 相比节省多少重算？ |
  | E-Oracle | 在固定回放中，事后根据各候选算子的实测结果，在质量和内存约束下选出总成本最低的组合 | 相对最佳固定策略，逐次选择最多还能节省多少成本？ |

  在开发集上，用同一批编辑、相同候选集（L0、L3，有冻结的 L1 时一并纳入）与相同强制回退规则，计算满足约束的最佳固定策略总成本 $C_{fixed}$ 和离线组合总成本 $C_{oracle}$。额外节省比例为 $x=(C_{fixed}-C_{oracle})/C_{fixed}$。E-Oracle 仅估计固定回放下的收益上限，不能作为在线结果或 GPU 候选。

- **P1 · C3 立项决策**。$x$ 只决定选择策略的研究投入，所有分支均须通过下方 Phase 3A 验收。
  - `x < 10%` 时保留固定方案，不开展独立选择器研究。
  - `10% ≤ x < 20%` 时仅验证按语义或长度分档的简单规则，与固定方案比较。
  - `x ≥ 20%` 时启动 C3，追加以下三组消融，继续使用 P0 的固定策略作对照。

  | 子组 | 实验设计 | 要验证的问题 |
  |---|---|---|
  | E-语义 | 仅按编辑语义选择算子 | 简单的语义规则是否已经足够？ |
  | E-结构 | 仅按编辑长度、位置、后缀长度等结构特征选择 | 不提供语义时能取得多少收益？ |
  | E-完整 | 联合使用语义和其他低成本在线特征 | 自适应选择相对最佳固定策略有多少净收益？ |

  为隔离语义贡献，将 E-完整与仅移除语义输入的版本配对比较，报告成本差及 95% 置信区间。若语义没有额外收益，不主张 C3 成立。

- **Phase 3A 统一验收（进入 Phase 3B 的必要条件）**
  1. 实验前在 1–2 个百分点范围内冻结唯一的任务质量衰减红线及 95% 置信区间判定方法。用开发集选定并冻结策略，在同一批独立留出任务和同一内存预算下配对比较。E-L0 和所有已测 E-L1 即使未达质量红线也要报告，单列超线幅度。无 L1 候选时报告原因和 L0/L3 的实际回退率与总成本。
  2. 在 4B 与 35B-A3B 上完成三层评测，报告分布一致性、端到端任务有效性和连续多次编辑的误差累积。
  3. L0 配合精确回退、固定 L1、简单规则和自适应方案适用同一标准。只有满足质量红线、相对 B（L3 精确前缀回退重算）显著降低计算成本，且在成本与质量的权衡上优于 C（`HYPIC`）与 D（`LinearKV`）的方案，才能进入 Phase 3B。
  4. 若无方案通过，记录实证发现与失效条件，停止 GPU 移植，转入 Phase 4。

#### Phase 3B：胜出原语 HIP 落地与真实 Coding Agent 端到端验证（仅 Phase 3A 通过时启动）
- **实现需求**　将 Phase 3A 实证胜出的复用、修复与回退方案落地到 `yuuka` GPU 推理路径与 `noa` 编译器，在 AMD AI Max+ 395 上测量 35B MoE Coding Agent 端到端表现。按胜出方案实际需要的原语排期。
- **具体改动点**：
  - `yuuka`：扩展 `yuuka_cache` v2 协议，**仅为胜出方案所需的原语编写 HIP 内核**（并维持近似状态与公共精确池隔离）；必要时补 `DARIC` 后段配额或 `qwen4exp` QSA 适配；
  - `noa`：升级编译器对接 `yuuka_cache` v2，将历史删除（`EVICT` / `RETRACT`）编译为已验证的复用、修复或精确回退指令。
- **验收条件（拆清三类对照对象与 GPU 实测口径）**：
  1. **相对不编辑的完整历史**：验证上下文缩短带来的后续 **Decode 带宽、内存与生成速度收益**；
  2. **相对编辑后的精确前缀重算（B）**：验证状态修复带来的 **Prefill 算力、TTFT 与累计推理耗时收益**（两者编辑后 KV 长度相同，不强求相对 B 降低常规 Decode 带宽）；
  3. **相对 `HYPIC` / `LinearKV`**：验证质量、计算量与额外状态存储的综合帕累托优势（CPU 阶段比较算法成本与质量，GPU 真机阶段**仅对具备可比 HIP 实现的方法声明实测时延优势**）；
  4. 在独立编码评测集与受控编辑集上满足 Phase 3A 冻结的质量衰减红线与置信区间要求，产出可复现轨迹评测集与完整技术报告。

---

### P2 可选后续研究（移出第一期必经主线，按需单独立项）

1. **C4：精确层编辑时机 × 快照位置双向联合规划（原 Phase 2，推迟约 1,100–2,200 LOC）**
   - **现状处理**：Phase 1 已保留精确前缀缓存、多断点快照、精确回退与真实成本测量等基础工程；暂停联合规划算法及专用离线优化器研发。
   - **重启条件与既有门禁保留**：仅当真实长程轨迹暴露出严重的快照/编辑冲突，或 C1/C2 被证伪需切换研究方向时启动；届时沿用两套分离口径（固定轨迹离线摸底仅联合优化「编辑时机 + 快照位置」测条件上限 vs 模型参与在线任务）、120 GiB UMA（内部实验模式全边界基线）与受限常驻字节双设定、单设定三分叉门禁（`x < 10%` / `10% ≤ x < 20%` / `x ≥ 20%`）及双预算冲突决策规则。
2. **`L2-B`：跨会话选择性记忆注入（`INJECT`）**
   - **现状处理**：剥离为独立第二项研究课题，未来围绕不同语义记忆类型（精确配置、API 文档、用户偏好、行为规则）到最优模型状态通道（KV 优先 / 局部修复 / GDN 策略 / 完整 Prefill）的映射假设独立设计数据集与实验。

---

### Phase 4：产品化、完整记忆底座与场景拓展（可与研究并行或按需推进）

- **实现需求**：将研究成果包装为可长期日常使用的通用 Agent 上下文与记忆服务，并平滑拓展多人群聊。
- **具体改动点**：
  1. **通用上下文服务完整化**：补齐 MCP / 透明 OpenAI Proxy（含 History Stabilizer 消除黑盒宿主 Rewrite）三档接入与完整渐进披露（`ctx_search` / `ctx_read` / `ctx_remember`、`defer_loading`）；按体验决定 `ContextSource` 桥接开源（`OpenViking`/`Hindsight`）或落原生 Go 单库三表 + 双通道异步治理 + `archived_seq` 游标；按需合并 `Phase 1-ext` 支线能力；
  2. **多人群聊按需拓展**：启用 `subject_id`/`source_id` 与群聊关系边写入，挂载群聊异步治理算子（话题解缠、主体归因、群梗学习）与 Push Profile，接入 `kei-plugin-agent`。
- **验收条件**：
  1. 挂载 ≥50 个工具/技能时，常驻 Zone 1 前缀稳定控制在 **≤2k Token**，`ctx_remember` 写入后新会话立即可查；
  2. 在线检索+编译全链路 **P95 ≤30ms**；
  3. 群聊模式下私聊→群聊跨作用域敏感记忆召回泄漏率为 **0%**，群内成员交替发言时 Zone 1–2 快照保持命中。

---

## 6. 各模块参考基准与 2026 前沿文献对照

| 模块 / 阶段 | 首选设计基准 / 对照基线 | 按需参考机制 | 明确不照搬 / 场景边界 |
| --- | --- | --- | --- |
| **Phase 1 前缀协同与失配归因** | `yuuka` 纯 Go 多断点池 + `Residency Is Not Enough`（`arXiv:2612.11419`，Rewrite/Eviction 归因）+ Google ADK（Compiled View） | Manus（确定性工具表与 Append-Only）；Mastra（Chunked Compaction）；SGLang `UnifiedRadixCache` | Phase 1 零 HIP 改动；不因高并发数据中心结论引入 `FrontierReplay`（`arXiv:2611.26020`）重放内核或 `HiState`（`arXiv:2610.41508`）SSD 扩容；不 fork `pi` 内核 |
| **P2 可选研究（C4 联合规划）** | `CADOC`（`arXiv:2609.37012`，可逆句柄与批量编辑成本模型）、`Contexture`（`arXiv:2611.26980`，语义取代与混合状态延迟删除）、`CARTA`（`arXiv:2612.14381`，压缩计划协同） | `Sparse Prefix Caching`（`arXiv:2605.05219` / `arabel1a/sparse-prefix-caching`，无明确许可证仅借鉴思路）；`TraceLab`（`uw-syfi/TraceLab`，成本回放参考）；`KVTether`（`arXiv:2609.39819`）；`SmoothAgent`（`arXiv:2607.00151`） | 移出第一期必经主线；若未来重启须先通过 120 GiB UMA 摸底门禁；不直接复制无许可证源码 |
| **Phase 3 混合双通道状态修复（P0 主线）** | **机理与预研复用**：`What Attention Recalls and Recurrence Controls`（`arXiv:2609.04434` / `kirillTerra/split-prefill` MIT）、`HyLaMAS`（`arXiv:2610.37779` / `aaron-sz/HyLaMAS` Apache-2.0）、`SWE-rebench-openhands-trajectories`（CC BY 4.0）；**对照基线**：`AKV`（`arXiv:2610.28577`，仅借策略层）、`HYPIC` / `Nebula`（`arXiv:2607.01299` / `redai-studio/Nebula`）、`LinearKV`（`arXiv:2608.11231`） | `DASC`（`arXiv:2608.30386`，GDN 头保留周期差异）；`Spool`（`arXiv:2611.23228`，仿射滑窗去帧）；`DARIC`（`arXiv:2611.09109`，MoE 后段配额）；`Leyline`（`arXiv:2606.01065`）；`StateTier`（`arXiv:2612.07603`） | 未经 `R1`（3A-0）与 CPU Oracle 三层评测不写 HIP；第一轮聚焦历史删除（`INJECT` 移至 P2）；不移植 CUDA-only 的 `Nebula` 到 AMD；不把功能偏向等同于计算独立；近似状态严禁写回公共精确缓存；不对 <256 Token 短块做状态合成；不以 `CacheBlend` / `Pie` / `MemOS` / `CARVE` 为主底座 |
| **Phase 4 存储、渐进披露与群聊** | Phase 1 零依赖夹具；Phase 4 按需单库三表 + `Turso AgentFS` + Anthropic `defer_loading` / `SKILL.md` | OpenViking（URI 与 L0–L2）；Graphiti（双时态与混合检索）；`Agent Memory Below the Prompt`（`arXiv:2603.04428`，`1-ext-persist` 参考） | 不做重型 FUSE（`AGFS`）、独立图库或 Markdown 原地并发 `MERGE` |

### 后续按需定向查阅（不阻塞 `R0` / Phase 1 开工）
- **Phase 3A 实验前查阅**：[What Attention Recalls and Recurrence Controls (`arXiv:2609.04434`)](https://arxiv.org/abs/2609.04434)、[LinearKV (`arXiv:2608.11231`)](https://arxiv.org/abs/2608.11231)、[AKV (`arXiv:2610.28577`)](https://arxiv.org/abs/2610.28577)、[DASC (`arXiv:2608.30386`)](https://arxiv.org/abs/2608.30386) 与 [HyLaMAS (`arXiv:2610.37779`)](https://arxiv.org/abs/2610.37779)；若 MoE 后段掉点超线再对照 [DARIC (`arXiv:2611.09109`)](https://arxiv.org/abs/2611.09109)。
- **P2（若重启 C4 联合规划）前查阅**：[CADOC (`arXiv:2609.37012`)](https://arxiv.org/abs/2609.37012)、[Contexture (`arXiv:2611.26980`)](https://arxiv.org/abs/2611.26980)、[CARTA (`arXiv:2612.14381`)](https://arxiv.org/abs/2612.14381) 的成本函数与基线定义。
- **Phase 4 前查阅**：Anthropic [Advanced Tool Use (`defer_loading`)](https://www.anthropic.com/engineering/advanced-tool-use)、[Agent Skills (`SKILL.md`)](https://www.anthropic.com/engineering/equipping-agents-for-the-real-world-with-agent-skills)、[GroupMemBench (`arXiv:2605.14498`)](https://arxiv.org/abs/2605.14498)、[Graphiti](https://github.com/getzep/graphiti)、[MaiBot](https://github.com/Mai-with-u/MaiBot)。
