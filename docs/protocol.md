# NOA ↔ yuuka 协同协议契约（Phase 1）

> **文档状态**：Phase 0 协议定稿（已冻结，供 Phase 1a 实现）。本文件是 `noa` 与 `yuuka` 跨仓库集成的唯一接口口径；任何字段或语义调整必须先更新本文件，再同步修改两边代码。

---

## 1. 范围与设计边界

本契约定义 Phase 1 阶段 `NOA`（上下文编排与代理网关）与 `yuuka`（自研混合注意力推理引擎）之间的 HTTP 交互接口，覆盖四类能力：

1. **能力探测与安全降级**：`NOA` 通过 `GET /v1/models` 按目标 `model.id` 逐项探测上游扩展能力；对接普通 OpenAI / `llama.cpp` 后端时，剥离纯性能缓存提示，但不静默放宽工具权限约束。
2. **OpenAI 工具调用子集**：补齐 `yuuka` 当前缺失的 `tools`、`tool_choice`、`tool` 角色消息、`<tool_call>` 解析、`reasoning_content` 往返与 `stream_options`，满足 `pi` 及通用 Agent 运行需求。
3. **声明式缓存与遮罩协同（`yuuka_cache`）**：通过顶层单一扩展对象传递显式缓存断点、Pin/持久化意图、Decode 终态缓存开关以及解码期工具白名单。
4. **统一可观测性回传**：在非流式响应与 SSE 流式末包中返回一致的 `usage` 与 `yuuka` 耗时/缓存命中明细。

### 核心边界约束

- **无状态 HTTP 外壳**：协议只传递声明式上下文与缓存意图，绝不暴露物理 KV Block ID 或绑定服务端长期会话对象；前缀复用的存储、匹配、写时拷贝与回收完全封装在 `yuuka` 内部。
- **严格校验与零静默忽略**：沿用 `yuuka` 现有的 `DisallowUnknownFields` 校验原则——未在契约中声明的未知字段或非法组合一律返回 `400` 显式错误，绝不静默丢弃。
- **不改变既有合法请求语义**：不携带 `yuuka_cache` 的标准 OpenAI 请求，在 `yuuka` 上必须保持与目标模型原生模板及既有整串分词完全一致。
- **不做超前设计**：Phase 2/3 的 `AKV × HYPIC` 非前缀段拼接与轨迹 `drop` 字段不在 Phase 1 接受或实现，仅保证未来在同一 `yuuka_cache` 扩展命名空间下增量演进。

---

## 2. 能力探测与普通后端降级

### 2.1 `GET /v1/models` 能力声明

`yuuka` 现有 `GET /v1/models` 已返回 `data[0].meta`（含 `architecture`、`context`、`vocab_size`、`backend`、`graph`、`block_size`）。Phase 1 在对应 `model.id` 的 `meta` 中新增 `protocol_version` 与 `capabilities`：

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
  - `"breakpoint_persist"`：Phase 1b 启用本地磁盘快照（KV 页 + 循环状态 + 版本校验）落盘后才对外声明；
  - `"decode_end_cache"`：支持 `yuuka_cache.cache_decode_end`；
  - `"logit_tool_mask"`：支持 `yuuka_cache.allowed_tools` 解码期工具遮罩；
  - `"stream_usage"`：支持 `stream_options.include_usage` 并在 SSE 末包回传 `usage` 与 `yuuka`。

### 2.2 `NOA` 面向普通 OpenAI 后端的降级规则

`NOA` 网关按请求的 `model` 查找对应上游的 `protocol_version` 与 `capabilities`，逐项决定转发行为：

1. **纯性能缓存提示可直接剥离**：若上游不支持对应能力，直接剥离 `breakpoints`、`pin`、`persist`、`cache_decode_end`（若 `yuuka_cache` 因此为空则整体移除）。
2. **`allowed_tools` 绝不静默丢弃（安全边界）**：
   - `allowed_tools` 改变了模型的可执行动作集合，若上游不支持 `"logit_tool_mask"`：
     - 当 `allowed_tools` 为空数组 `[]` 且上游支持 `tool_choice: "none"` 时，可等价映射为 `tool_choice: "none"` 并移除 `allowed_tools`；
     - 当 `allowed_tools` 为非空真子集时，仅在上游存在等价工具限制能力时转发，否则网关必须**显式返回错误（拒绝静默放宽工具权限）**；
   - 无论上游是否支持解码期遮罩，Agent 工具执行器在真正执行调用前仍必须按本轮白名单做二次校验。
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

### 3.2 `pi` 适配器与 `reasoning_content` 往返约定

针对 `pi`（`pi-coding-agent` / `pi-ai`）的 OpenAI-compatible provider 实际请求特征，约定以下固定适配边界：

1. **固定 `pi` Provider 配置**：`pi` 在默认开启 reasoning 时会附带 `store: false` 与 `reasoning_effort`，这会被 `yuuka` 的 `DisallowUnknownFields()` 拒绝。`adapters/pi-extension/` 必须固定 Provider 能力为 `supportsStore: false`、`supportsReasoningEffort: false`，并将需要的思考开关通过 `NOA` 显式映射为 `yuuka` 的 `enable_thinking`（实验期间显式传 `true`/`false`，不依赖不同模型的缺省分支）。
2. **`reasoning_content` 响应回传**：当开启思考模式且模型输出包含 `<think>...</think>` 块时，`yuuka` 同步将其拆出并回传在非流式 `choices[0].message.reasoning_content` 与流式 `choices[0].delta.reasoning_content` 中，确保 `pi` 在下一轮工具调用请求时能完整重建助手历史。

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
3. **响应解析与流式缓冲（与遮罩共享状态机）**：
   - 模型输出中的工具调用由**每请求独立状态机**负责解析（并与第 4.4 节 `LogitProcessor` 共享同一调用识别口径，确保对同一串 Token 序列得出完全一致的结论）；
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
| **Zone 4**（瞬态 · 每轮动态末梢） | 当轮动态检索片段、时间、单轮瞬时 Artifact | 不申请热锚点 | 每轮按需 Prefill，不污染前方热锚点 |

*(注：因 4B 与 35B 统一按 `preserve_thinking=false` 默认口径仅保留 `i > lastUser` 的思考链，在工具循环续写中途 NOA 避免用普通 `user` 消息挂载 Zone 4，以免推进 `lastUser` 导致历史 `<think>` 折叠、破坏工具循环前缀稳定性。)*

### 4.2 `breakpoints`（显式缓存断点）

#### 字段定义
| 字段 | 类型 | 必填 | 默认值 | 说明 |
| --- | --- | --- | --- | --- |
| `msg_index` | `int` | 是 | — | 目标消息在 `messages` 中的 0-based 下标（`0 <= msg_index < len(messages)`）。 |
| `part_index` | `*int` | 否 | `nil` | **受限段坐标**：Phase 1a 仅允许在 `msg_index == 0`（`system` 消息，用于区分 Zone 1 尾）且 `content` 为文本数组时指定（`0 <= *part_index < len(parts)`）；指向该 text part 末尾（不含 `<\|im_end\|>\n`）。省略时表示断点落在整条消息闭合 `<\|im_end\|>\n` 之后。 |
| `pin` | `bool` | 否 | `false` | 请求将该断点对应的前缀条目纳入普通 LRU 保护。省略或为 `false` 不会撤销已存在条目的 Pin 状态。 |
| `persist` | `bool` | 否 | `false` | 请求将该断点持久化到本地磁盘（Phase 1b 生效）。Phase 1a 未启用持久化时合法接受该字段但不写盘，响应中 `persisted` 为 `false`。 |
| `tag` | `string` | 否 | `""` | 调用方可读标签（限长 ≤64 ASCII 字符），仅透传至响应观测与日志，不参与缓存键哈希。 |

#### 校验与单次整串分词坐标映射（禁止分段重新分词）
- 单次请求最多声明 **8** 个断点（超限返回 `400 invalid_request`）；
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
   - 当活跃请求申请物理 KV 页且非 Pin 缓存已全部回收完毕仍不足时，允许回收层按 LRU 降级解除 Pin 并释放缓存引用；回收必须以**实际可重新分配的空闲页**而非仅释放引用计数为准，若活跃请求本身工作集耗尽容量，仍返回 `503 insufficient_capacity`。

### 4.3 `cache_decode_end`（EOS 前真实终态缓存）

- **核心不变量**：任何缓存条目的 `tokens`、KV 有效位置、GDN/Conv 快照必须严格描述**同一段已实际送入模型执行的前缀**。
- **保存内容**：当 `cache_decode_end: true` 且本次请求经**自然 EOS 停机**（`finish_reason` 为 `"stop"` 或 `"tool_calls"`，且未触发字符串 `stop`、长度截断 `length`、取消、错误或畸形工具调用）完成时，因为模型采到 EOS 后立即结束、并未把 EOS 与后续 `\n` 送入 `seq.Decode`，引擎保存的是 **EOS 之前的真实已执行序列 `prompt + generated_before_eos`**（对应的 KV 页与 GDN/Conv 快照，不含 `logits`）。
- **下轮自然补尾**：下一轮工具续写若重新渲染后的前缀与该序列完全一致，引擎自动从该位置继续 Prefill `<|im_end|>\n` 与新增的 `<tool_response>`；**不为了命中额外 Decode EOS，也不把未执行的 EOS 计入缓存键**。
- **失配降级**：若客户端回传格式化参数或重新分词导致 token IDs 局部失配，下一轮按真实 IDs 匹配自然回退到更早锚点（如 Zone 3 尾或 Zone 2 尾）；`decode_end_cached: true` 仅代表本轮成功写入该终态条目。

### 4.4 `allowed_tools`（解码期工具遮罩）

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
        "pinned": true,
        "persisted": false,
        "status": "skipped_covered"
      },
      {
        "msg_index": 12,
        "token_offset": 7680,
        "tag": "zone3_tail",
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

- `pinned` 与 `persisted` 严格反映**本次处理后该条目的真实结果**：仅当实际落盘成功时才报 `persisted: true`；Phase 1b 落盘失败时在独立字段 `persist_error`（可选非空字符串）中显式区分“能力未启用”与“落盘失败”。

### 5.2 SSE 流式顺序与 TTFT 观测口径

1. 流开始前发现参数或准入错误，返回标准 HTTP 错误响应；流开始后出错，发送既有顶层 `{"error": {...}}` SSE 事件并接 `data: [DONE]`（错误或断连允许无统计终结包）。
2. 正常流式事件顺序：
   - 初始角色包：`delta: {"role": "assistant"}`（注意：`yuuka` 在请求入队后即发出此包，**不可作为客户端 TTFT 首 Token 计时点**）；
   - 过程增量包：`delta.reasoning_content`、`delta.content`、或单条缓冲闭合后的 `delta.tool_calls`；
   - 结束包：携带 `finish_reason`（`"stop"` / `"length"` / `"tool_calls"`）；
   - 若 `stream_options.include_usage == true`，追加一个 `choices: []` 的观测终结包，携带顶层 `usage` 与 `yuuka` 对象；
   - 最终发送 `data: [DONE]`。
3. **`bench/` 计时口径**：压测工具必须分别记录引擎回传的 `yuuka.ttft_ms` 与客户端收到**首个非空内容/思考/工具增量**的耗时，并注明本轮是否发生工具调用缓冲。

---

## 6. 错误模型与显式校验清单

完全复用 `yuuka` 现有错误体（`{message, type, code, request_id, retryable}`）：

| 失败场景 | HTTP 状态码 | Error `code` |
| --- | --- | --- |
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

- **命中效果**：前 `387` Token（第 1 轮 EOS 前真实终态）命中前缀缓存，仅对 `<|im_end|>\n` + 合并后的双 `<tool_response>` 块 + 生成前缀做增量 Prefill；`zone1` 与 `zone2` 精确条目已存在报 `"already_cached"`，`zone3_tail`（`msg_index: 4`，连续 `tool` 组末尾）报 `"saved"`。

### 7.3 典型错误响应示例（对连续 `tool` 组内非末尾消息 `msg_index: 3` 打断点）

```json
HTTP/1.1 400 Bad Request
{
  "error": {
    "message": "breakpoint at msg_index=3 cannot target a non-final message inside a consecutive tool response group",
    "type": "invalid_request_error",
    "code": "invalid_request",
    "request_id": "chatcmpl-2",
    "retryable": false
  }
}
```

---

## 8. Phase 2+ 演进预留边界

本契约在 `yuuka_cache` 命名空间下为后续阶段保留干净的演进位置（Phase 1 均**不实现、不接受**）：
- **Phase 1b**：新增 `capabilities` 项 `"breakpoint_persist"`，补齐 KV 页导入导出、循环状态序列化与版本校验，并允许观测返回 `persisted: true` 或 `persist_error`；
- **Phase 2 / 3A（`AKV × HYPIC`）**：可在 `yuuka_cache` 下增量引入预编译段引用或声明式 `drop` 指令，不修改 Phase 1 的 `breakpoints` / `allowed_tools` / 观测字段。

---

## 9. 契约验证测试清单

### 9.1 Phase 1a-1：模板、工具调用与遮罩
1. **双 GGUF 字节及 Token Golden Test（`yuuka/tokenizer`）**：分别对 `Qwen3.5-4B` 与 `Qwen3.6-35B-A3B` 校验：① 原生模板、断点开、断点关三份 Token IDs 一致；② 仅改写 Zone 2 正文时 Zone 1 的 Token IDs 与 `token_offset` 完全不变；③ 字节边界落进跨段合并 Token 时返回 `400 invalid_request`；④ 连续 `tool` 消息合并与组内非末尾断点拒绝；⑤ 修正 `preserve_thinking` 默认 `false` 后的跨用户轮与同轮工具续写 `thinking` 渲染，以及参数对象往返。
2. **遮罩与状态机回归测试（`yuuka/engine` + `cmd/yuuka-server`）**：核实 4B/35B 正常发起工具调用均输出规范特殊控制 token `<tool_call>`，且普通文本多切分拼接（如 `[27,13766,13042,29]`）仅作正文不误触发；覆盖共享名称前缀（`read` vs `read_file`）、单 Token 跨过 `>`、单轮多工具调用、全遮罩 `allowed_tools: []`、`"required"` / 指定单函数返回 `400 unsupported_parameter`、长度截断 `length` 不泄露半截调用、greedy 与随机采样全 `-Inf` 均显式失败，以及遮罩不污染缓存原始 `logits`。
3. **协议降级与 `pi` 联调测试（`noa/internal/protocol` + `adapters/pi-extension`）**：验证普通后端剥离缓存提示、拒绝静默丢弃非空受限 `allowed_tools`，以及本机 `pi` 经 SSE 收到工具调用并成功发起下一轮带 `reasoning_content` 的续写请求。

### 9.2 Phase 1a-2：多断点混合缓存与 A/B 压测
1. **4B 数值等价矩阵（`yuuka/serving` + `memory`）**：同后端比较冷算与恢复的逐 Token logits，覆盖：① 等长命中但无 `logits` 回退至更短锚点（绝不回退 1 Token）；② 非对齐尾页双分支分叉 CoW 隔离；③ `cache_decode_end` EOS 前真实锚点续写与字符串 stop 跳过；④ 较深命中跨过新断点返回 `skipped_covered`；⑤ Pin 满池降级回收与实际可分配页验证。
2. **35B 真实任务与跨后端 A/B（`noa/bench`）**：跨后端回放固定消息、工具结果与工具策略，分别记录渲染后 Token 数、冷/暖状态、引擎 `ttft_ms` 与客户端首个非空增量耗时。
