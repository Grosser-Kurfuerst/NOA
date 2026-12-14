# NOA ↔ yuuka 协同协议契约（Phase 1）

> **文档状态**：Phase 0 协议定稿（已冻结，供 Phase 1 实现）。本文件是 `noa` 与 `yuuka` 跨仓库集成的唯一接口口径；任何字段或语义调整必须先更新本文件，再同步修改两边代码。其中主线 Phase 1a-1 保留 `tool_choice: "none"` 所需的最小单控制 Token（`<tool_call>`）禁用与全 `-Inf` 报错能力；复杂 `allowed_tools` 工具名白名单遮罩与受限入口策略归属可选工程支线 **`Phase 1-ext-mask`**，`persist` 落盘归属可选工程支线 **`Phase 1-ext-persist`**（原 Phase 1b），主线 Phase 1a 按能力探测不声明该两项能力、不阻塞主线实验闭环。

---

## 1. 范围与设计边界

本契约定义 Phase 1 阶段 `NOA`（上下文编排与代理网关）与 `yuuka`（自研混合注意力推理引擎）之间的 HTTP 交互接口。第 3.2 节另列 `pi` 到 NOA 的本地输入，第 5.3 节规定离线压测的统计方式。引擎接口覆盖以下四类能力。

1. **能力探测与安全降级**：`NOA` 通过 `GET /v1/models` 按目标 `model.id` 逐项探测上游扩展能力；对接普通 OpenAI / `llama.cpp` 后端时，剥离纯性能缓存提示，但不静默放宽工具权限约束。
2. **OpenAI 工具调用子集**：补齐 `yuuka` 当前缺失的 `tools`、`tool_choice`、`tool` 角色消息、`<tool_call>` 解析、`reasoning_content` 往返与 `stream_options`，满足 `pi` 及通用 Agent 运行需求。
3. **声明式缓存与遮罩协同（`yuuka_cache`）**：通过顶层单一扩展对象传递显式缓存断点、Pin/持久化意图、Decode 终态缓存开关以及解码期工具白名单。
4. **统一可观测性回传**：在非流式响应与 SSE 流式末包中返回一致的 `usage` 与 `yuuka` 耗时/缓存命中明细。

### 核心边界约束

- **无状态 HTTP 外壳**：协议只传递声明式上下文与缓存意图，绝不暴露物理 KV Block ID 或绑定服务端长期会话对象；前缀复用的存储、匹配、写时拷贝与回收完全封装在 `yuuka` 内部。
- **严格校验与零静默忽略**：沿用 `yuuka` 现有的 `DisallowUnknownFields` 校验原则——未在契约中声明的未知字段或非法组合一律返回 `400` 显式错误，绝不静默丢弃。
- **不改变既有合法请求语义**：不携带 `yuuka_cache` 的标准 OpenAI 请求，在 `yuuka` 上必须保持与目标模型原生模板及既有整串分词完全一致。
- **不做超前设计**：Phase 3 的选择性状态修复原语及 P2 可选联合规划扩展不在 Phase 1 接受或实现，仅保证未来在同一 `yuuka_cache` 扩展命名空间下增量演进。

---

## 2. 能力探测与普通后端降级

### 2.1 `GET /v1/models` 能力声明

`yuuka` 现有 `GET /v1/models` 已返回 `data[0].meta`（含 `architecture`、`context`、`vocab_size`、`backend`、`graph`、`block_size`）。Phase 1 在对应 `model.id` 的 `meta` 中新增 `protocol_version` 与 `capabilities`（下方示例展示**含 `Phase 1-ext-mask` 支线启用后的完整形态**；主线 Phase 1a 未启用该支线时**不声明 `"logit_tool_mask"`**）：

```json
{
  "object": "list",
  "data": [
    {
      "id": "qwen3.6-35b-a3b",
      "object": "model",
      "created": 1765420000,
      "owned_by": "yuuka",
      "meta": {
        "architecture": "qwen35moe",
        "context": 32768,
        "vocab_size": 248320,
        "backend": "hip",
        "graph": false,
        "block_size": 16,
        "protocol_version": "yuuka-cache/v1",
        "capabilities": [
          "tools",
          "cache_breakpoints",
          "breakpoint_pin",
          "decode_end_cache",
          "logit_tool_mask",
          "stream_usage"
        ]
      }
    }
  ]
}
```

- `protocol_version`：固定为 `"yuuka-cache/v1"`。
- `capabilities`：按该 `model.id` 实际启用能力逐项声明：
  - `"tools"`：支持第 3 节 OpenAI 工具调用子集（`tool_choice: "auto"` / `"none"` 与工具往返）；
  - `"tool_choice_forced"`：Phase 1a **不实现也不声明**；仅当未来实现了完整的 `tool_choice: "required"` 与指定单函数强制语法约束时才对外声明；
  - `"cache_breakpoints"`：支持 `yuuka_cache.breakpoints` 显式中间断点快照；
  - `"breakpoint_pin"`：支持断点 `pin: true` 防普通 LRU 淘汰；
  - `"breakpoint_persist"`：可选工程支线 **`Phase 1-ext-persist`**（原 Phase 1b）启用本地磁盘快照（KV 页 + 循环状态 + 版本校验）落盘后才对外声明；
  - `"decode_end_cache"`：支持 `yuuka_cache.cache_decode_end`；
  - `"logit_tool_mask"`：可选工程支线 **`Phase 1-ext-mask`** 启用 `yuuka_cache.allowed_tools` 工具名白名单解码期遮罩后才对外声明（未启用时服务端仍支持主线 `tool_choice: "none"` 的单控制 Token `<tool_call>` 禁用，但不声明 `"logit_tool_mask"`；若客户端传非空 `allowed_tools` 按第 2.2 节安全边界拒绝，绝不静默放宽权限）；
  - `"stream_usage"`：支持 `stream_options.include_usage` 并在 SSE 末包回传 `usage` 与 `yuuka`。

### 2.2 `NOA` 面向普通 OpenAI 后端的降级规则

`NOA` 网关按请求的 `model` 查找对应上游的 `protocol_version` 与 `capabilities`，逐项决定转发行为：

1. **纯性能缓存提示可直接剥离**：若上游不支持对应能力，直接剥离 `breakpoints`、`pin`、`persist`、`cache_decode_end`（若 `yuuka_cache` 因此为空则整体移除）。
2. **`allowed_tools` 绝不静默丢弃（安全边界与 Fail-Closed）**：
   - `allowed_tools` 改变了模型的可执行动作集合，若上游不支持 `"logit_tool_mask"`：
     - 当 `allowed_tools` 为空数组 `[]` 且上游支持 `tool_choice: "none"` 时，可等价映射为 `tool_choice: "none"` 并移除 `allowed_tools`；
     - 当 `allowed_tools` 为非空真子集时，仅在上游存在等价工具限制能力时转发，否则网关必须**显式返回错误（拒绝静默放宽工具权限）**；
   - **受限模式 Fail-Closed**。NOA 按网关入口配置判定是否受限，不能依赖请求 Hook 提供的标识开启限制。受限入口只接受配置授权的工具策略，策略标识缺失、无效或越权时返回 `400 invalid_request`，不向上游发包。有效策略中的空白名单 `[]` 表示禁用全部工具，与缺失策略分开处理。
   - 无论上游是否支持解码期遮罩，Agent 工具执行器（如 `pi` Extension 的 `tool_call` Hook）在真正执行调用前仍必须按本轮有效白名单做二次校验。
3. **多段 `system` 文本折叠**：若上游不接受 `messages[0]` 的数组型 `content`，网关将各 text part **直接拼接**（与 `yuuka` 和目标模板一致，**不额外插入 `\n\n`**）为单个字符串。
4. **跨后端 A/B 压测口径**：只在两端都能准确表达的相同消息、工具结果与工具策略下做对照比较。

---

## 3. 标准 OpenAI 工具调用子集与 `pi` 适配边界

### 3.1 请求扩展字段（`POST /v1/chat/completions`）

在 `yuuka` 现有请求字段基础上，Phase 1 新增并正式放开以下标准字段：

| 字段 | 类型 | 语义与校验约束 |
| --- | --- | --- |
| `messages[].content` | `string \| []ContentPart \| null` | 既有 `string` 与 `[{"type":"text","text":"..."}]` 保持兼容，数组型 text parts **直接拼接**不插入额外分隔符；当 `role == "assistant"` 且 `tool_calls` 非空时允许 `content` 为 `null` 或省略（渲染视为空串）。 |
| `messages[].tool_calls` | `[]ToolCall` | 仅允许出现在 `role == "assistant"` 消息中；每项含非空 `id`、`type: "function"`、`function: {name, arguments}`。**`arguments` 必须为可解码成 JSON 对象（mapping）的合法 JSON 字符串**（非对象 JSON 或非法 JSON 返回 `400 invalid_request`）。 |
| `messages[].tool_call_id` | `string` | 仅允许且必须出现在 `role == "tool"` 消息中（非空），且必须对应紧邻前一组 `assistant.tool_calls` 中尚未返回结果的 `id`（无效或重复 `tool_call_id` 返回 `400 invalid_request`）。 |
| `messages[].name` | `string` | 可选，用于 `role == "tool"` 标识工具名；若提供必须非空。 |
| `messages[].reasoning_content` | `string` | 可选，用于 `role == "assistant"` 显式传入历史思考文本（与既有从 `content` 提取 `<think>...</think>` 兼容；两者同时存在时返回 `400 invalid_request`）。 |
| `tools` | `[]ToolDef` | 可选；每项必须为 `{"type":"function","function":{"name":...,"description":...,"parameters":...}}`。`name` 非空且数组内不可重复；其他 `type` 返回 `400 unsupported_parameter`。 |
| `tool_choice` | `string \| ToolChoiceObj` | 可选，默认 `"auto"`（当 `tools` 非空时）。Phase 1a 仅支持 `"auto"` 与 `"none"`；当 `tools` 为空时仅允许省略或 `"none"`（否则 `400 invalid_request`）。`"required"` 与指定单函数对象 `{"type":"function","function":{"name":"..."}}` 在 Phase 1a 显式返回 `400 unsupported_parameter`（不声明 `"tool_choice_forced"` 能力）。 |
| `stream_options` | `{"include_usage": bool}` | 可选，仅允许在 `stream: true` 时提供（`stream: false` 时返回 `400 invalid_request`）；其他未知键返回 `400 unsupported_parameter`。 |

### 3.2 `pi` 适配器、Hook 职责边界与 `reasoning_content` 往返约定

以本机 `pi-coding-agent 1.10.0` 和 `pi-ai 1.10.0` 为适配基线，约定 OpenAI-compatible Provider 与 Extension Runner 的职责边界如下。

**固定请求路径**。`pi-ai` 在调用 `before_provider_request` 之前已按 `model.baseUrl` 创建客户端，Hook 抛错后 Runner 仍可能发送原请求。注册 Provider 时将 `baseUrl` 固定指向 NOA 的 `pi` 入口，只有网关配置 `yuuka` 上游地址。受限入口按第 2.2 节独立校验，缺少元数据不能转入透明代理。

**Provider 配置**。启用模型的 `reasoning` 能力，在 `compat` 中固定 `supportsStore: false`、`supportsReasoningEffort: false`、`supportsDeveloperRole: false`、`thinkingFormat: "qwen"`。显式选择思考档位，让 `pi-ai` 发送 `enable_thinking` 布尔值。

在同一 `compat` 中固定 `supportsLongCacheRetention: false` 和 `promptCacheKeyMode: "disabled"`。即使 `pi` 启用 `cacheRetention: "long"`，请求体也不得包含顶层字段 `prompt_cache_retention` 或 `prompt_cache_key`。这两个字段会触发 `yuuka` 的未知字段校验，返回 `400 invalid_request`。

**`pi` → NOA 的分区输入**。`before_agent_start` 分离时间等动态信息。每次 `context_with_system` 用 `getCurrentSystemMessage(messages)` 取得本次生效的正文和有序章节，保留工具声明。`before_provider_request` 只附加当前请求的 `noa` 元数据，不沿用上次请求的输入。以下为受限入口的示例片段。

```json
{
  "noa": {
    "session_id": "s1",
    "policy_id": "read-only",
    "system": {
      "content": "You are a coding assistant.",
      "sections": [
        {"name": "project_context", "text": "Always check tests before editing."}
      ]
    }
  }
}
```

- `system.content` 保留原正文（可为空），`sections` 按原顺序传递生效的章节名和原文，无章节时传 `[]`。Go 网关将 `project_context`、`cwd` 归入 Zone 2，正文和其余常驻章节归入 Zone 1。区内非空文本按原顺序用 `\n\n` 连接。Phase 1 在 Zone 1 末尾加 `\n\n`，在 Zone 2 开头加 `Workspace rules\n`，用这两段替换首条 `system` 的正文。不得重复拼入 Provider 折叠后的字符串或按换行、标题反拆。
- `pi` 入口缺少本次 `session_id` 或结构化 `system` 时返回 `400 invalid_request`。受限入口模式、授权策略 `policy_id` 解析与 `tool_call` 白名单复核归属可选工程支线 **`Phase 1-ext-mask`**；启用受限入口时，缺少有效 `policy_id` 返回 `400 invalid_request`，网关从本地授权配置解析白名单写入 `yuuka_cache.allowed_tools`，且 `tool_call` 执行前按发起该调用的同一策略复核，找不到策略或工具不在白名单内均阻止执行。
- 网关在最终消息上标注断点，按上游能力转发，`noa` 对象只在本地入口消费。独立的透明代理入口保留原始 `system`，只有字符串时只允许整条消息断点。两种入口均不得向上游转发 `noa`。
- `tool_result` 外置超长输出并豁免 `ctx_read` 自身返回。`session_before_compact` 将归档交给 NOA。

**`reasoning_content` 回传**。思考模式下，`yuuka` 将 `<think>...</think>` 块拆出，分别通过非流式 `choices[0].message.reasoning_content` 与流式 `choices[0].delta.reasoning_content` 回传，供 `pi` 重建下一轮助手历史。

### 3.3 确定性模板渲染与 `<tool_call>` 往返规范

基于对目标 GGUF（`Qwen3.5-4B` 与 `Qwen3.6-35B-A3B`）内嵌 `tokenizer.chat_template` 的核对，模板渲染与解析遵循以下硬规则：

1. **原生渲染顺序（工具表在 `system` 正文之前）**：
   - 目标 4B 与 35B 模型的原生模板均在 `<|im_start|>system\n` 之后**先输出工具表与调用格式说明，再输出 `messages[0]` 的系统正文，最后输出 `<|im_end|>\n`**；
   - `yuuka` 必须严格保留请求中 `tools` 数组的原始顺序，且 `parameters` JSON Schema 对象键按字典序规范化序列化，防止 Go `map` 乱序破坏 Zone 1 前缀缓存。
2. **工具调用格式与参数往返**：
   - 两份目标 GGUF 使用 `<tool_call>\n<function=名称>\n<parameter=参数名>\n值\n</parameter>\n</function>\n</tool_call>` 带换行 XML 风格格式，且渲染历史 `assistant.tool_calls` 时按 JSON 对象（mapping）遍历键值；
   - **参数值往返规则**：`arguments` 解码为 JSON 对象后，字符串值按原文本写入 `<parameter=k>...</parameter>`，布尔/数值/数组/嵌套对象按确定性紧凑 JSON（键字典序）序列化写入；模型输出解析回 `arguments` JSON 字符串时，依据工具 Schema 参数类型或合法 JSON 还原为确定性 JSON 对象字符串。
   - **连续工具结果合并**：两份目标模板会把紧邻的连续多条 `role: "tool"` 消息合并包进同一个渲染后的 `<|im_start|>user\n` 块内，每条用 `<tool_response>...</tool_response>` 包裹，**仅在整组最后一条 `tool` 消息之后输出 `<|im_end|>\n`**。
   - **历史思考链（`preserve_thinking`）渲染口径纠正**：Phase 1a-1 须修正 `yuuka/tokenizer/chat.go` 对 `preserve_thinking` 的判断——不再使用 `strings.Contains(template, "preserve_thinking")` 对 35B 无条件判真，改为按显式默认逻辑（默认 `false`，仅保留 `i > lastUser` 的思考链，并在 `yuuka` 文档记录此兼容性修正）；实验与联调请求始终显式传 `enable_thinking`，且分别针对 4B / 35B 两份目标 GGUF 建立跨用户轮与同轮工具续写的字节级与 Token ID 级 golden test。
3. **响应解析、流式缓冲与 `yuuka` 分层接入边界（与遮罩共享状态机）**：
   - 模型输出中的工具调用由**每请求独立状态机**负责解析（并与第 4.4 节 `LogitProcessor` 共享同一调用识别口径，确保对同一串 Token 序列得出完全一致的结论）；
   - **分层接入边界**：由于 HTTP `sink` 接收的是经过 `utf8Stream` 拼字节与 `stopFilter` 截断缓冲后的文本增量（与采样 Token ID 不再 1:1 对应），该状态机必须接入 **`yuuka` 的 `serving` 层**（`serving/task.go` 及配套解析器）——采样前经通用 `engine.LogitProcessor` 回调施加遮罩，采样拿到真实 Token ID 后立即推进状态并产出结构化 `reasoning` / `content` / 闭合 `tool_call` 事件，**流式与非流式共用同一份解析结果**；`engine` 层不掺杂工具 XML 语义，`cmd/yuuka-server` 只负责 OpenAI HTTP/SSE 编解码；
   - **规范控制 Token 唯一识别口径**：仅将词表中的规范特殊控制 token `<tool_call>`（Qwen3.5 / Qwen3.6 词表控制 ID，如 `248058`，启动时从加载的 GGUF 词表按符号名解析）视为真实工具调用起点；普通文本 token 拼接出的 `<tool_call>` 字面量（如 4B 的 `[27,13766,13042,29]`）一律视为普通正文，不进入调用状态机也不作为工具解析；
   - 流式 SSE 下，检测到调用起始后进入缓冲，**待单个完整工具调用闭合且参数解析成功后，再发出单条完整的 `choices[0].delta.tool_calls`**（带单调递增 `index` 与 `id: "call_<req_seq>_<idx>"`），避免出现“已发送可执行工具增量、后续畸形又需退回正文”的矛盾；
   - 若因达到 `max_tokens` 触发截断（`finish_reason: "length"`），任何尚未闭合的残缺工具调用**绝不**输出为 `tool_calls`；若模型自然停止时输出了残缺/无法解析的工具块，将其原始文本退回 `content`、`finish_reason` 保持 `"stop"` 并在服务端日志标记解析失败。

---

## 4. `yuuka_cache` 声明式协同对象

`yuuka_cache` 为 `POST /v1/chat/completions` 请求体的顶层可选 JSON 对象。

### 4.1 四区到请求消息的标准排布

结合目标 GGUF 原生模板将工具表置于 `system` 正文之前的事实，NOA 编译器与 `yuuka` 统一采用以下四区排布，使静态工具表、系统规则与工作区规则自然分离且各自拥有独立缓存锚点：

| 逻辑分区 | NOA 发送的内容形态 | 推荐声明的断点 | 覆盖的前缀范围 |
| --- | --- | --- | --- |
| **Zone 1**（极静 · Profile 级共享） | 顶层固定顺序 `tools` + `messages[0].content[0]`（系统提示 + L0 目录 + 显式尾部分隔符如 `\n\n`） | `{ "msg_index": 0, "part_index": 0, "pin": true, "persist": true, "tag": "zone1" }` | `<\|im_start\|>system\n` + 整张静态 `tools` 表 + Zone 1 正文（不含 `<\|im_end\|>\n`） |
| **Zone 2**（低频 · 工作区/会话组级共享） | `messages[0].content[1]`（固定非空标题如 `Workspace rules\n` + 可变工作区规则） | `{ "msg_index": 0, "pin": true, "tag": "zone2" }` | 整条 `system` 消息，含结尾 `<\|im_end\|>\n` |
| **Zone 3**（追加 · Append-Only 历史窗） | `messages[1..N]`（用户、助手、工具历史消息） | 在闭合消息组末尾声明 `{ "msg_index": N, "tag": "zone3_tail" }` | 至第 `N` 条消息闭合 `<\|im_end\|>\n` 后的完整前缀 |
| **Zone 4**（瞬态） | 常规动态信息（时间、短记忆、前置检索）附在当轮 `user` 消息尾部，后面可继续追加 Zone 3 工具历史。一次性大产物仅单次请求注入 | 不单独申请热锚点 | 常规项在同一用户轮内保持稳定，下一用户轮编译历史时剥离 |

#### Zone 4 实际消息载体与生命周期约定

为避免“瞬态信息退场”与“同用户轮多步工具调用复用 `cache_decode_end`”互相打架，明确区分 **用户轮**（用户发起一次任务到 Agent 完成交付）与 **模型请求轮**（Agent 每次调用 LLM 推理）：

1. **常规 Zone 4（当前时间、前置短记忆 / RAG 片段）**：
   - **消息载体**：在每个用户轮起始时，以固定包裹块（如 `\n\n<noa_context>\n...\n</noa_context>`）附着在该轮 `role: "user"` 消息尾部，**绝不单独追加多余的 `user` 消息**（避免在工具循环中途推进 `lastUser` 导致历史 `<think>` 折叠）；
   - **生命周期为一个用户轮**。同一用户轮内复用完全相同的注入块，下一用户轮从原始历史重新编译，不再注入旧块。只有重新渲染的前缀 Token ID 完全匹配且对应快照仍可恢复时，才能命中 `cache_decode_end`（见第 4.3 节）。
2. **一次性超长瞬时对象（如单轮展开的外部大产物）**：
   - 仅在当次模型请求末梢提供，下一次请求退场。与常规块剥离一样，只能复用首个变化 Token 之前仍可恢复的最长前缀，后续内容（包括 Zone 3 工具历史）重新 Prefill。没有可用快照时从头计算。

#### Zone 4 跨步命中示意（检索 → 工具调用 → 工具结果 → 下一用户轮）
以下假设所示快照均已保存且仍可用，未改动的前缀重新渲染后 Token ID 一致。

```text
用户轮 1 · 请求 1:
  [Z1 tools+sys0] [Z2 sys1] [Z3 历史 (BP:z3_prev)] [U1 + <noa_context>时间/文档A</noa_context>]
  → 命中 z3_prev；模型输出 A1(tool_call)；保存 cache_decode_end = [Z1..U1+ctx+A1]

用户轮 1 · 请求 2 (工具续写，保留本用户轮 <noa_context>):
  [Z1] [Z2] [Z3 历史] [U1 + <noa_context>时间/文档A</noa_context>] [A1] [T1 (BP:z3_t1)]
  → 命中请求 1 的 cache_decode_end；增量 Prefill <|im_end|>\n、T1 和生成前缀；模型输出最终答复 A2

用户轮 2 · 请求 1 (新用户轮，编译历史时剥离旧 U1 内的 <noa_context>):
  [Z1] [Z2] [Z3 历史 (BP:z3_prev)] [U1(纯问题)] [A1] [T1] [A2 (BP:z3_u1_done)] [U2 + <noa_context>新时间/文档B</noa_context>]
  → 旧 z3_t1 包含已移除的文档 A，回退至 z3_prev，从 U1 起重算并保存 z3_u1_done
```

### 4.2 `breakpoints`（显式缓存断点）

#### 字段定义
| 字段 | 类型 | 必填 | 默认值 | 说明 |
| --- | --- | --- | --- | --- |
| `msg_index` | `int` | 是 | — | 目标消息在 `messages` 中的 0-based 下标（`0 <= msg_index < len(messages)`）。 |
| `part_index` | `*int` | 否 | `nil` | **受限段坐标**：Phase 1a 仅允许在 `msg_index == 0`（`system` 消息，用于区分 Zone 1 尾）且 `content` 为文本数组时指定（`0 <= *part_index < len(parts)`）；指向该 text part 末尾（不含 `<\|im_end\|>\n`）。省略时表示断点落在整条消息闭合 `<\|im_end\|>\n` 之后。 |
| `pin` | `bool` | 否 | `false` | 请求将该断点对应的前缀条目纳入普通 LRU 保护。省略或为 `false` 不会撤销已存在条目的 Pin 状态。 |
| `persist` | `bool` | 否 | `false` | 请求将该断点持久化到本地磁盘（归属可选支线 `Phase 1-ext-persist` 生效）。主线 Phase 1a 未启用持久化时合法接受该字段但不写盘，响应中 `persisted` 为 `false`。 |
| `tag` | `string` | 否 | `""` | 调用方可读标签（限长 ≤64 ASCII 字符），仅透传至响应观测与日志，不参与缓存键哈希。 |

#### 校验与单次整串分词坐标映射（禁止分段重新分词）
- 单次请求最多声明 **8** 个断点（超限返回 `400 invalid_request`；后续若重启 P2 C4 联合规划研究，其“全合法边界快照”强基线优先通过**引擎内部实验模式**实现，不依赖容易受 Rewrite/淘汰/`skipped_covered` 干扰的逐轮累积，也不突破标准 HTTP 单次 8 断点上限）；
- `breakpoints` 必须按 `(msg_index, part_index)` **严格单调递增**且不可重复（同一 `msg_index` 下非 `nil` 的 `part_index` 排在 `nil` 之前）；
- 对 `msg_index != 0` 指定 `part_index`，或对字符串 `content` 指定 `part_index`，返回 `400 invalid_request`；
- **连续 `tool` 消息组约束**：对紧邻连续 `role: "tool"` 消息组中**非最后一条**消息声明断点，返回 `400 invalid_request`（因其尚未输出 `<|im_end|>\n` 闭合）；
- **单次整串分词 + 字节偏移精确映射**：
  1. `yuuka` 始终按原生模板渲染出完整 Prompt 字符串（数组型 `content` 直接拼接，不插入额外 `\n\n`），并**整串调用一次 `EncodePrompt`**；
  2. 渲染同时记录每个合法断点在完整 Prompt 字符串中的字节偏移 `byte_offset`，在同一次分词过程中将其映射为**排他 `token_offset`**（即断点前已完整消费的 Token 数）；
  3. **禁止为了凑断点而拆分重新分词**：若某个 `part_index` 对应的字节边界恰好落入某个跨边界合并 Token 的内部，引擎必须**显式返回 `400 invalid_request`** 拒绝该断点（NOA 通过在 `part 0` 末尾与 `part 1` 开头使用显式固定分隔符如 `\n\n` + 固定非空标题确保稳定落于 Token 边界，并经 golden test 验证）。

#### 引擎侧非破坏性快照、Lookup 规则与 Pin 满池行为
1. **严格查找规则（禁止对无 `logits` 混合快照回退 1 Token）**：
   - 在 75% GDN 混合注意力架构下，长度为 `N` 的快照其循环状态已消费第 `N` 个 Token，**绝不可**调低 position 回退 1 个 Token 再重喂（会导致线性循环层重复推进）；
   - 查找契约写死为：**严格前缀命中（`len < len(prompt)`）允许无 `logits`**，从 `len` 处继续 Prefill 后缀；**等长命中（`len == len(prompt)`）必须同时具备有效的原始 `logits`**，否则不得使用该条目，必须继续查找更短的可恢复快照，找不到则从 0 全量 Prefill；
   - `prefix_tokens` 严格记录最终实际恢复的前缀长度。
2. **活跃请求非破坏性多断点快照**：
   - `yuuka` 现有 `Table.SplitPrefix` 会把前段从请求页表移走，不能在活跃请求中途反复调用；
   - Phase 1a 在 `PrefillOnce` 经过每个中间断点 `token_offset`（`token_offset < len(prompt)`，调用 `Prefill(..., wantLogits=false)`）时，执行**保留活跃页表的非破坏性快照**：完整 KV 页对缓存 `Retain` 增加引用计数，非对齐末尾 partial block 拷贝一份私副本给缓存，活跃请求继续使用原页表映射，并配对保存该精确 `token_offset` 处的 GDN/Conv `Snapshot()`（写入失败则立即释放本次取得的页引用）；
   - Phase 1a 可先扩展现有平铺 `PrefixCache` 实现上述语义，无需把 Radix 树作为 1a 正确性前提。
3. **Pin 保护与满池降级**：
   - `pin: true` 为普通 LRU 淘汰保护；若新 Pin 请求超出服务端 Pin 配额，仅拒绝本次加 Pin（响应 `pinned: false`），不影响其他条目；
   - 当活跃请求申请物理 KV 页且非 Pin 缓存已全部回收完毕仍不足时，允许回收层按 LRU 降级解除 Pin 并释放缓存引用；在多断点共享前缀页的场景下，`EvictBlocks` 必须持续回收直至分配器**实际归还到空闲列表的物理块数**满足需求（而非仅统计释放的引用计数），若活跃请求本身工作集耗尽容量，仍返回 `503 insufficient_capacity`。

### 4.3 `cache_decode_end`（EOS 前真实终态缓存）

- **核心不变量**：任何缓存条目的 `tokens`、KV 有效位置、GDN/Conv 快照必须严格描述**同一段已实际送入模型执行的前缀**。
- **保存内容与 `usage` 计数口径**：沿用 `yuuka` 现有 `usage.completion_tokens` 统计口径（**不含停止 Token**）。当 `cache_decode_end: true` 且本次请求经**自然 EOS 停机**（`finish_reason` 为 `"stop"` 或 `"tool_calls"`，且未触发字符串 `stop`、长度截断 `length`、取消、错误或畸形工具调用）完成时，最后一个非停止生成 Token 已在触发 EOS 那一步之前送入 `seq.Decode`，而 EOS 与后续 `\n` 未送入 `seq.Decode`；引擎保存的是 **EOS 之前已实际执行的完整序列 `prompt + generated`**（长度为 `len(prompt) + len(generated)`，对应 KV 页与 GDN/Conv 快照，不含 `logits`；缓存长度始终直接依据真实执行序列确定，不从 `usage` 反推）。
- **下轮自然补尾**：下一轮工具续写若重新渲染后的前缀与该序列完全一致，引擎自动从该位置继续 Prefill `<|im_end|>\n` 与新增的 `<tool_response>`；**不为了命中额外 Decode EOS，也不把未执行的 EOS 计入缓存键**。
- **失配降级**：若客户端回传格式化参数或重新分词导致 token IDs 局部失配，下一轮按真实 IDs 匹配自然回退到更早锚点（如 Zone 3 尾或 Zone 2 尾）；`decode_end_cached: true` 仅代表本轮成功写入该终态条目。

### 4.4 `allowed_tools`（解码期工具名白名单遮罩，归属 `Phase 1-ext-mask` 支线；单控制 Token 禁用留主线）

- **取值与一致性校验**：
  - `nil`（省略）：不启用额外工具遮罩；
  - 非空字符串数组：每项必须是请求 `tools` 中已声明的工具名且不可重复，否则 `400 invalid_request`；
  - 空数组 `[]`：保留 `tools` 静态前缀，但在正文生成位置屏蔽真实工具调用起点；
  - 冲突校验：`tool_choice == "none"` 且 `allowed_tools` 非空 → `400 invalid_request`。（注：Phase 1a 已在 `tool_choice` 校验层对 `"required"` 与指定单函数对象返回 `400 unsupported_parameter`；未来启用 `"tool_choice_forced"` 时须补充校验 `"required"` 不得配 `[]`、指定函数 `F` 须满足 `F ∈ allowed_tools`。）
- **Go 采样层执行与安全不变量**：
  1. **共享每请求状态机与规范控制 Token 口径**：遮罩与解析共享同一调用识别状态机，明确区分思考链（`<think>...</think>`）、正文与真实工具调用；仅将规范特殊控制 token `<tool_call>`（按 GGUF 词表解析，如 ID `248058`）视为调用起点。当 `tool_choice == "none"` 或 `allowed_tools` 为空数组 `[]` 时，在正文生成阶段直接将该规范控制 token ID 置为 `-Inf`；普通字符拼接的 `<tool_call>` 字面量始终作正文处理，不误触发调用。
  2. **按解码全字节匹配工具名**：进入调用后，在 `<function=` 到 `>` 之间依据候选 token 解码出的**全部字节**判定是否仍可匹配某个允许名称（覆盖共享名称前缀如 `read` vs `read_file`、单 token 跨过 `>` 结束符，以及单轮连续多次调用）。
  3. **保留遮罩前原始 `logits`**：若当前步需要序列化保存 `logits` 进前缀缓存（如 prompt 末步），必须**在应用任何 `LogitProcessor` 遮罩之前**复制/序列化原始 `logits`，防止把本请求的 `allowed_tools` 污染进共享缓存。
  4. **无合法候选显式报错**：`Sampler.Sample` 的 **greedy / `top_k == 1` 与随机采样两条路径**在全部候选被遮罩为 `-Inf` 时均必须返回显式错误，绝不静默返回 token 0。

---

## 5. 响应观测契约（非流式 & SSE 流式）

### 5.1 统一观测字段（`yuuka` 扩展对象）

```json
{
  "usage": {
    "prompt_tokens": 8200,
    "completion_tokens": 180,
    "total_tokens": 8380
  },
  "yuuka": {
    "queue_ms": 0.4,
    "prefill_ms": 215.2,
    "ttft_ms": 216.1,
    "decode_ms": 3420.5,
    "sampling_ms": 12.8,
    "backend": "hip",
    "prefix_hit": true,
    "prefix_tokens": 7680,
    "prefill_tokens": 520,
    "matched_breakpoint_tag": "zone3_tail",
    "saved_breakpoints": [
      {
        "msg_index": 0,
        "part_index": 0,
        "token_offset": 1420,
        "tag": "zone1",
        "pinned": false,
        "persisted": false,
        "status": "skipped_covered"
      },
      {
        "msg_index": 12,
        "token_offset": 7680,
        "tag": "zone3_tail",
        "pinned": false,
        "persisted": false,
        "status": "already_cached"
      },
      {
        "msg_index": 14,
        "token_offset": 8050,
        "tag": "zone3_next",
        "pinned": false,
        "persisted": false,
        "status": "saved"
      }
    ],
    "decode_end_cached": true,
    "tool_mask_active": true
  }
}
```

#### `saved_breakpoints[].status` 枚举语义
| `status` | 精确含义 |
| --- | --- |
| `"saved"` | 本次 Prefill 经过该断点并成功写入新快照。 |
| `"already_cached"` | 缓存池中已存在**该精确 `token_offset`** 的匹配条目（可按需提升 Pin）。 |
| `"skipped_covered"` | 本次请求在更深位置（`prefix_tokens > token_offset`）命中了快照，GDN 状态已越过该断点，且缓存池中不存在该精确 `token_offset` 条目，故未补写。 |
| `"skipped_capacity"` | 缓存池容量/条目数限制导致本次跳过写入（不影响生成结果）。 |
| `"skipped_disabled"` | 服务端关闭了 `--prefix-cache`。 |

- `pinned` 与 `persisted` 严格反映**本次处理后该条目的真实结果**：仅当实际落盘成功时才报 `persisted: true`；`Phase 1-ext-persist` 启用后落盘失败时在独立字段 `persist_error`（可选非空字符串）中显式区分“能力未启用”与“落盘失败”。

### 5.2 SSE 流式顺序与 TTFT 观测口径

1. 流开始前发现参数或准入错误，返回标准 HTTP 错误响应；流开始后出错，发送既有顶层 `{"error": {...}}` SSE 事件并接 `data: [DONE]`（错误或断连允许无统计终结包）。
2. 正常流式事件顺序：
   - 初始角色包：`delta: {"role": "assistant"}`（注意：`yuuka` 在请求入队后即发出此包，**不可作为客户端 TTFT 首 Token 计时点**）；
   - 过程增量包：`delta.reasoning_content`、`delta.content`、或单条缓冲闭合后的 `delta.tool_calls`；
   - 结束包：携带 `finish_reason`（`"stop"` / `"length"` / `"tool_calls"`）；
   - 若 `stream_options.include_usage == true`，追加一个 `choices: []` 的观测终结包，携带顶层 `usage` 与 `yuuka` 对象；
   - 最终发送 `data: [DONE]`。
3. **`bench/` 计时口径**：压测工具必须分别记录引擎回传的 `yuuka.ttft_ms` 与客户端收到**首个非空内容/思考/工具增量**的耗时，并注明本轮是否发生工具调用缓冲。

### 5.3 轨迹回放的 Token 复用口径

对第 $i$ 个请求，$N_i$ 为 `prompt_tokens`，$P_i$ 为实际恢复的 `prefix_tokens`（未命中为 0）。两项指标都按整组请求的 Token 总数加权。

- **整体复用率** $R_{\mathrm{total}} = \sum_i P_i / \sum_i N_i$，覆盖完整输入，包含 Zone 4。
- **Zone 1–3 复用率** $R_{1–3} = \frac{\sum_i |S_i \cap [0,P_i)|}{\sum_i |S_i|}$。$S_i$ 是实际输入中属于 Zone 1、2、3 的 Token 位置并集，可由多个不连续区间组成。分区统计时只取对应区间。路线图中的 85% 目标只适用于 $R_{1–3}$。

`bench/` 用编译时记录的内容范围与引擎整串分词的字节→Token 映射对齐。从第 4.1 节定义的消息范围中扣除 Zone 4 包裹块（含分隔符）及瞬时展开覆盖的 Token，跨界 Token 只计入 Zone 4。分区对齐仅用于压测，不增加 HTTP 字段或缓存断点，不分段重分词。缺少位置数据时将分区指标标为不可用，不用其他后端的偏移代算，也不能判定 85% 目标达成。

示意请求共 2,000 Token，Zone 4 占 `[1000,1500)`，其余均为 Zone 1–3。恢复前 1,500 Token 时，整体复用率为 `1500/2000 = 75%`，Zone 1–3 复用率为 `1000/1500 ≈ 66.7%`。

---

## 6. 错误模型与显式校验清单

完全复用 `yuuka` 现有错误体（`{message, type, code, request_id, retryable}`）：

| 失败场景 | HTTP 状态码 | Error `code` |
| --- | --- | --- |
| NOA 的 `pi` 入口缺少会话或系统分区输入，或受限入口缺少有效授权策略（网关拒绝，不转发） | 400 | `invalid_request` |
| 请求体包含本契约与既有 OpenAI 子集之外的未知字段（如未关闭 `pi` 的 `store` / `reasoning_effort`） | 400 | `invalid_request` |
| `tools[].type != "function"`、`stream_options` 含未知键、或 Phase 1a 未实现的 `tool_choice`（`"required"` 或指定单函数对象） | 400 | `unsupported_parameter` |
| `tools` 存在空函数名或重名函数；`tool_choice` 指向不存在工具或无 `tools` 时传非 `"none"` | 400 | `invalid_request` |
| `role: "tool"` 缺 `tool_call_id` 或无法匹配紧邻前组未返回调用；非 `assistant` 含 `tool_calls`；`arguments` 非合法 JSON 对象；`assistant` 同时含 `reasoning_content` 与 `<think>` | 400 | `invalid_request` |
| `breakpoints` 超 8 个、越界、非严格递增、重复、对 `msg_index != 0` 或字符串 `content` 指定 `part_index`、对连续 `tool` 组非末尾消息打断点、或字节边界落进跨段合并 Token 内 | 400 | `invalid_request` |
| `allowed_tools` 含未声明/重复名称、或与 `tool_choice` 语义冲突 | 400 | `invalid_request` |
| `stream: false` 时传入 `stream_options` | 400 | `invalid_request` |
| 解码期所有候选 Token 均被遮罩为 `-Inf`（无合法候选） | 500 | `generation_error` |

---

## 7. 完整双工具往返示例与错误示例

### 7.1 第 1 轮请求（Zone 1 + Zone 2 + 用户问题，启用工具遮罩与终态缓存）

> **支线说明**：下方请求中的 `allowed_tools` 展示 **`Phase 1-ext-mask` 支线启用后的完整形态**；主线 Phase 1a 运行时请求体应**省略 `allowed_tools`**（响应 `tool_mask_active` 对应为 `false`，除非使用 `tool_choice: "none"`）。

```json
POST /v1/chat/completions
{
  "model": "qwen3.6-35b-a3b",
  "stream": true,
  "stream_options": { "include_usage": true },
  "enable_thinking": true,
  "tools": [
    {
      "type": "function",
      "function": {
        "name": "read",
        "description": "Read a file from workspace",
        "parameters": {
          "type": "object",
          "properties": { "path": { "type": "string" } },
          "required": ["path"]
        }
      }
    },
    {
      "type": "function",
      "function": {
        "name": "bash",
        "description": "Run a shell command",
        "parameters": {
          "type": "object",
          "properties": { "cmd": { "type": "string" } },
          "required": ["cmd"]
        }
      }
    }
  ],
  "tool_choice": "auto",
  "messages": [
    {
      "role": "system",
      "content": [
        { "type": "text", "text": "You are a coding assistant.\n\n" },
        { "type": "text", "text": "Workspace rules\nAlways check tests before editing." }
      ]
    },
    { "role": "user", "content": "Inspect go.mod and README.md." }
  ],
  "yuuka_cache": {
    "breakpoints": [
      { "msg_index": 0, "part_index": 0, "pin": true, "persist": true, "tag": "zone1" },
      { "msg_index": 0, "pin": true, "tag": "zone2" }
    ],
    "cache_decode_end": true,
    "allowed_tools": ["read"]
  }
}
```

- **原生渲染顺序**：`<|im_start|>system\n` → 工具声明（`read`、`bash` 固定顺序）→ `"You are a coding assistant.\n\n"` **[断点 `zone1` 排他 `token_offset`]** → `"Workspace rules\nAlways check tests before editing.<|im_end|>\n"` **[断点 `zone2` 排他 `token_offset`]** → `<|im_start|>user\nInspect go.mod and README.md.<|im_end|>\n<|im_start|>assistant\n<think>\n`。
- **第 1 轮 SSE 输出序列**（模型连续发起两次 `read` 调用）：

```text
data: {"id":"chatcmpl-1","object":"chat.completion.chunk","created":1765420001,"model":"qwen3.6-35b-a3b","choices":[{"index":0,"delta":{"role":"assistant"},"finish_reason":null}]}

data: {"id":"chatcmpl-1","object":"chat.completion.chunk","created":1765420001,"model":"qwen3.6-35b-a3b","choices":[{"index":0,"delta":{"reasoning_content":"Need to read go.mod and README.md."},"finish_reason":null}]}

data: {"id":"chatcmpl-1","object":"chat.completion.chunk","created":1765420001,"model":"qwen3.6-35b-a3b","choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"id":"call_1_0","type":"function","function":{"name":"read","arguments":"{\"path\":\"go.mod\"}"}}]},"finish_reason":null}]}

data: {"id":"chatcmpl-1","object":"chat.completion.chunk","created":1765420001,"model":"qwen3.6-35b-a3b","choices":[{"index":0,"delta":{"tool_calls":[{"index":1,"id":"call_1_1","type":"function","function":{"name":"read","arguments":"{\"path\":\"README.md\"}"}}]},"finish_reason":null}]}

data: {"id":"chatcmpl-1","object":"chat.completion.chunk","created":1765420001,"model":"qwen3.6-35b-a3b","choices":[{"index":0,"delta":{},"finish_reason":"tool_calls"}]}

data: {"id":"chatcmpl-1","object":"chat.completion.chunk","created":1765420001,"model":"qwen3.6-35b-a3b","choices":[],"usage":{"prompt_tokens":340,"completion_tokens":48,"total_tokens":388},"yuuka":{"queue_ms":0.2,"prefill_ms":185.0,"ttft_ms":185.5,"decode_ms":640.0,"sampling_ms":3.1,"backend":"hip","prefix_hit":false,"prefix_tokens":0,"prefill_tokens":340,"matched_breakpoint_tag":"","saved_breakpoints":[{"msg_index":0,"part_index":0,"token_offset":290,"tag":"zone1","pinned":true,"persisted":false,"status":"saved"},{"msg_index":0,"token_offset":315,"tag":"zone2","pinned":true,"persisted":false,"status":"saved"}],"decode_end_cached":true,"tool_mask_active":true}}

data: [DONE]
```

### 7.2 第 2 轮请求（连续两条 `tool` 结果续写，仅在闭合组尾打断点）

```json
POST /v1/chat/completions
{
  "model": "qwen3.6-35b-a3b",
  "stream": true,
  "stream_options": { "include_usage": true },
  "enable_thinking": true,
  "tools": [ /* 与第 1 轮完全相同的静态工具表 */ ],
  "tool_choice": "auto",
  "messages": [
    {
      "role": "system",
      "content": [
        { "type": "text", "text": "You are a coding assistant.\n\n" },
        { "type": "text", "text": "Workspace rules\nAlways check tests before editing." }
      ]
    },
    { "role": "user", "content": "Inspect go.mod and README.md." },
    {
      "role": "assistant",
      "content": null,
      "reasoning_content": "Need to read go.mod and README.md.",
      "tool_calls": [
        { "id": "call_1_0", "type": "function", "function": { "name": "read", "arguments": "{\"path\":\"go.mod\"}" } },
        { "id": "call_1_1", "type": "function", "function": { "name": "read", "arguments": "{\"path\":\"README.md\"}" } }
      ]
    },
    { "role": "tool", "tool_call_id": "call_1_0", "name": "read", "content": "module github.com/Grosser-Kurfuerst/NOA\ngo 1.27.3" },
    { "role": "tool", "tool_call_id": "call_1_1", "name": "read", "content": "# NOA\nNear-Inference On-Demand Assembler" }
  ],
  "yuuka_cache": {
    "breakpoints": [
      { "msg_index": 0, "part_index": 0, "pin": true, "tag": "zone1" },
      { "msg_index": 0, "pin": true, "tag": "zone2" },
      { "msg_index": 4, "tag": "zone3_tail" }
    ],
    "cache_decode_end": false,
    "allowed_tools": []
  }
}
```

- **命中效果**：第 1 轮 `prompt_tokens=340`、`completion_tokens=48`（不含 EOS），48 个生成 Token 均已实际送入 `seq.Decode`，因此第 2 轮前 **`388`** Token（`340 + 48`，即第 1 轮 EOS 前真实终态）命中前缀缓存，仅对 `<|im_end|>\n` + 合并后的双 `<tool_response>` 块 + 生成前缀做增量 Prefill；`zone1` 与 `zone2` 精确条目已存在报 `"already_cached"`，`zone3_tail`（`msg_index: 4`，连续 `tool` 组末尾）报 `"saved"`。

### 7.3 典型错误响应示例（对连续 `tool` 组内非末尾消息 `msg_index: 3` 打断点）

```json
HTTP/1.1 400 Bad Request
{
  "error": {
    "message": "breakpoint at msg_index=3 cannot target a non-final message inside a consecutive tool response group",
    "type": "invalid_request",
    "code": "invalid_request",
    "request_id": "chatcmpl-2",
    "retryable": false
  }
}
```

---

## 8. Phase 1-ext / Phase 3B+ 演进预留边界

本契约在 `yuuka_cache` 命名空间下为可选支线与后续研究阶段保留干净的演进位置（主线 Phase 1a 均不声明对应扩展能力）：
- **`Phase 1-ext-mask`（可选工程支线）**：启用 `"logit_tool_mask"` 能力，在主线已有 `engine.LogitProcessor` 与单控制 Token 禁用基础上，补齐 `serving` 层非空 `allowed_tools` 字节级工具名白名单遮罩（含共享前缀、跨 `>` Token）与 NOA 受限入口 Fail-Closed；
- **`Phase 1-ext-persist`（原 Phase 1b，可选工程支线）**：新增 `capabilities` 项 `"breakpoint_persist"`，补齐 KV 页导入导出、循环状态序列化与版本校验，并允许观测返回 `persisted: true` 或 `persist_error`；
- **Phase 3B（`yuuka_cache` v2，仅 Phase 3A 门禁通过后）**：可在 `yuuka_cache` 下增量引入面向 3:1 Hybrid 历史删除的选择性状态修复原语（聚焦胜出的 L1 局部修复与 L0 基线），并严守**近似状态与仅按 Token 序列匹配的公共精确前缀池隔离**不变量，不修改 Phase 1 的 `breakpoints` / `allowed_tools` / 观测字段。

---

## 9. 契约验证测试清单

### 9.1 Phase 1a-1（主线）：模板、工具调用解析、最小 `tool_choice: "none"` 与 `pi` 联通
1. **双 GGUF 字节及 Token Golden Test（`yuuka/tokenizer`）**：分别对 `Qwen3.5-4B` 与 `Qwen3.6-35B-A3B` 校验：① 原生模板、断点开、断点关三份 Token IDs 一致；② 仅改写 Zone 2 正文时 Zone 1 的 Token IDs 与 `token_offset` 完全不变；③ 字节边界落进跨段合并 Token 时返回 `400 invalid_request`；④ 连续 `tool` 消息合并与组内非末尾断点拒绝；⑤ 修正 `preserve_thinking` 默认 `false` 后的跨用户轮与同轮工具续写 `thinking` 渲染，以及参数对象往返。
2. **工具调用解析与最小 `tool_choice: "none"` 回归（`yuuka/engine` + `serving` + `cmd/yuuka-server`）**：核实 4B/35B 正常发起工具调用均输出规范特殊控制 token `<tool_call>`，且普通文本多切分拼接（如 `[27,13766,13042,29]`）仅作正文不误触发；覆盖单轮多工具调用、`tool_choice: "none"` 禁用单个规范控制 token `<tool_call>`（保留遮罩前原始 `logits` 不污染缓存，greedy 与随机双路径全 `-Inf` 显式报错）、`"required"` / 指定单函数返回 `400 unsupported_parameter`、长度截断 `length` 不泄露半截调用、畸形调用退回正文，以及**中文多字节 UTF-8 跨 Token + 字符串 `stop` + 工具调用**组合回归（且流式与非流式解析结果一致）。
3. **协议降级与 `pi` 联调（`noa/internal/protocol`、`gateway`、`adapters/pi-extension`）**：用第 3.2 节结构化 `system` 输入核对第 7.1 节两段 `system` 的逐字节内容及顺序，断言上游收不到 `noa`；再用折叠后文本相同、原章节边界不同的两组输入检查分区；验证透明代理不反拆字符串、普通后端剥离纯性能缓存提示且不静默放宽非空 `allowed_tools`；用本机 `pi` 经 SSE 接收工具调用并发起带 `reasoning_content` 的续写。
4. **`pi` 缓存配置回归**：按第 3.2 节配置 Provider，传入非空 `sessionId`，分别将 `cacheRetention` 设为 `"none"`、`"short"`、`"long"`；检查 `pi` 发往 NOA 的实际 HTTP 请求体，断言顶层均无 `prompt_cache_key` 和 `prompt_cache_retention`。

### 9.2 Phase 1a-2（主线）：多断点混合缓存、同字节预算归因压测与失配剖析
1. **4B 数值等价矩阵（`yuuka/serving` + `memory`）**：同后端比较冷算与恢复，必须同时满足：**greedy Top-1 一致 + GPU Logits 最大绝对误差 ≤ `0.05`**（参考 `yuuka` 既有分块 Prefill 容差，CPU 路径按更严基准校验），且显式断言 **`prefix_hit == true`、精确 `prefix_tokens` / `prefill_tokens` 与非对齐分叉实际触发 `CopyBlock`**（防止冷算回退被误判为命中）。覆盖：等长命中无 `logits` 回退至更短锚点、非对齐尾页双分支分叉 CoW 隔离、`cache_decode_end` EOS 前真实锚点续写与字符串 stop 跳过、`skipped_covered`、以及共享页下 Pin 满池按真实空闲页降级回收。
2. **35B 真实任务与同字节预算六配置归因压测（`noa/bench`）**：在同一套固定消息、工具结果与**相同物理常驻字节预算（KV 页 + GDN/Conv 循环状态 + Logits）**下对比 A（`yuuka` 关缓存）/ B（`yuuka` 现有单前缀缓存）/ C-no-multi-bp（四区编排 + 原有单前缀缓存，剥离四区消 Rewrite 独立收益）/ C-no-decode-end（关闭 `cache_decode_end` 剥离终态缓存独立收益）/ C（`NOA + yuuka` 多断点 + 终态缓存）/ D（`llama.cpp`）。回放区分两种口径：① **确定性轨迹回放**（引擎内部实验开关启用 Teacher Forcing 按录制 Token ID 执行真实前向，同时保留 `pi` 真实重渲染差异，隔离采样发散以测缓存机制独立收益）；② **自由生成回放**（正常采样并随输出演变，测实际命中率与任务收益）。分别记录渲染后 Token 数、请求命中率、第 5.3 节两项复用率、引擎 `ttft_ms` 与客户端首个非空增量耗时；`yuuka` 内部记录 `snapshot_ms`、`restore_ms`、`snapshot_bytes` 及快照 `created / skipped / evicted` 生命周期事件供 `bench` 离线精确归因（区分 Rewrite / 从未建快照 / 被 Eviction 淘汰 / Token 失配）。用第 5.3 节示例验证中间插入 Zone 4 后的计数。

### 9.3 可选工程支线（`Phase 1-ext-mask` / `1-ext-persist`）
1. **`Phase 1-ext-mask` 工具名白名单遮罩与受限入口验证**：覆盖共享名称前缀（`read` vs `read_file`）、单 Token 跨过 `>`、全遮罩 `allowed_tools: []`、遮罩不污染缓存原始 `logits`；在受限入口分别模拟 `before_provider_request` 抛错、缺失策略、未授权策略，确认请求仍到达 NOA、返回 `400 invalid_request` 且上游调用次数为零，另测有效空白名单禁止全部工具及 `tool_call` 拦截未授权调用。
2. **`Phase 1-ext-persist` 落盘恢复验证**：重启 `yuuka-server` 后命中落盘快照与冷算逐 Token 等价；模型权重、KV 格式不匹配或写盘失败通过 `persist_error` / 日志显式可观测，且请求回退明文 Prefill 正常完成生成。
