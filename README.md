# NOA

**Near-Inference On-Demand Assembler**  
*An Agent Context & Memory System Co-Optimized for Inference-Level KV/State Reuse*

NOA 是一个面向通用 Agent 场景的独立 Go 上下文与记忆编排服务。它将固定系统提示词之外的动态上下文（Memory、RAG 文档、工具定义、技能 `SKILL.md`、历史对话与工具大产物）纳入统一抽象进行按需筛选与编译，并针对底层推理引擎的 KV Cache 与混合注意力循环状态复用进行协同优化。

## 为什么需要 NOA

在长程多轮 Agent 任务中，上下文管理面临两类典型问题：

1. **动态选块与缓存复用的矛盾**：每轮检索、工具加载或历史滑窗变动都会改写序列前缀，导致底层 KV Cache 与循环状态频繁失效，首字延迟（TTFT）与 Prefill 算力消耗居高不下。
2. **混合注意力模型的状态约束**：新一代本地主力模型（如 Qwen 3.5 / Qwen 3.6 MoE / Qwen 3.8-Flash-Next）普遍采用 **3:1 混合注意力架构**（75% Gated DeltaNet 线性循环状态 + 25% Full/QSA 注意力）。线性层不保存逐 Token KV，无法在任意位置截断或仅靠 RoPE 旋转做中间拼接，必须由上层编排与底层引擎在区块边界上协同对齐。

传统记忆框架通常假设下游是黑盒云端 API，而推理引擎只处理 Token 与张量、不理解业务语义。NOA 位于两者之间，负责把上层的语义结构翻译成底层推理引擎最省算力的状态与缓存操作原语；当下游是标准 OpenAI 兼容服务时，则自动降级为纯文本静动分区输出。

## 核心思路

- **四区静动编译视图（Compiled View）**：将底层存储与发送给模型的即时视图解耦，按变化频率严格划分为极静前缀（Zone 1）、低频工作区规则（Zone 2）、Append-Only 历史窗（Zone 3）与瞬态动态末梢（Zone 4），区边界直接作为引擎的缓存快照断点。
- **贴近推理引擎协同（`yuuka`）**：按消息/内容段边界声明显式断点与 `Pin` 保护、支持解码期 `LogitProcessor` 工具遮罩，使前缀保持稳定；在实测验证通过后再按需演进至混合架构非前缀状态合成与轨迹裁剪（`AKV × HYPIC`）。
- **三档渐进集成**：对外通过纯 MCP 外挂、透明 OpenAI Proxy 与深度 Extension/SDK 三档方式接入不同开放程度的 Agent，避免与宿主自带上下文管理产生冲突。
- **轻核启动、按需演进**：第一期优先打通四区编排与混合前缀缓存闭环，数据源通过可插拔 `ContextSource` 接口先采用零外部依赖的本地夹具，避免前期过早投入重型存储开发。

## 相关仓库分工

| 仓库 | 定位与职责 |
| --- | --- |
| **`yuuka`** | 自研 Go + HIP 本地推理引擎（目标硬件 AMD AI Max+ 395 UMA）。保持纯净运行时，负责底层算力、多断点混合前缀池、OpenAI `tools` 协议与解码期采样钩子，不掺杂业务语义。 |
| **`noa`**（本仓库） | 独立 Go 编排枢纽与单仓适配层，负责四区上下文编译、代理网关、可插拔知识源接口、薄 Agent 适配器（如 `pi` Extension）以及轨迹录制与压测工具。 |
| **`kei-plugin-agent`** | 既有群聊机器人插件。前期保持不变，待多人群聊能力在 NOA 中成熟后作为客户端接入复用。 |

## 计划目录结构

```text
noa/
├── docs/                  # 设计文档与推进规划
├── cmd/noa/               # 服务与 CLI 入口（计划）
├── internal/              # 核心 Go 包：protocol / compiler / gateway / source（计划）
├── bench/                 # 多轮轨迹录制、回放与对比压测套件（计划）
└── adapters/
    └── pi-extension/      # 薄 TypeScript pi 适配扩展（计划）
```

## 当前状态与文档

项目目前处于 **Phase 0（契约设计与文档定型）** 阶段，尚未进入编码实现。详细技术路线、分阶段推进计划与后续设计文档请从 [`docs/README.md`](docs/README.md) 查阅。
