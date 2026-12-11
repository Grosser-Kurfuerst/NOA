# AGENTS.md

本文件定义 `NOA`（`github.com/Grosser-Kurfuerst/NOA`）仓库的通用协作规则与边界约束。具体技术路线、协议契约与分阶段规划维护在 [`docs/`](docs/README.md)，查阅文档时先读 [`docs/README.md`](docs/README.md) 索引再按需阅读。

## 1. 仓库定位与边界

- **项目定位**：面向推理级 KV/State 复用的独立 Go 上下文与记忆编排服务（*Near-Inference On-Demand Assembler*）。
- **三仓库边界**：
  - `noa`（本仓库）：上下文编排、协议网关、可插拔 `ContextSource`、薄 Agent 适配器与轨迹压测套件。
  - `yuuka`（同级推理引擎仓库）：保持纯净运行时，只负责底层算力与混合状态缓存原语，不掺杂业务语义。
  - `kei-plugin-agent`（既有群聊插件）：前阶段保持不动，Phase 4 再作为客户端接入。
- **单仓布局约束**：
  - 根目录为 Go 模块（`cmd/noa/`、`internal/`、`bench/`、`docs/`）；
  - TypeScript 适配代码及 `package.json` 全部收敛在 `adapters/pi-extension/` 目录内，不污染仓库根目录。

## 2. 工程与代码约定

1. **文档先于行为变更**：修改外部协议或模块边界时，先同步更新对应文档；新增、删除、重命名或调整文档主题范围时，必须同步更新 [`docs/README.md`](docs/README.md) 并随同一提交入库。
2. **克制依赖**：Go 核心优先使用标准库（`context`、`net/http`、`encoding/json`、`log/slog`、`sync`、`testing` 等）；Phase 1 的 `ContextSource` 保持零外部依赖。
3. **显式失败**：所有错误必须显式返回，不用 `panic` 表达运行期失败；避免为极端情况堆积复杂兜底逻辑。
4. **并发与生命周期**：阻塞操作必须接受 `context.Context`；所有 goroutine 必须有明确退出机制，共享 `map` 访问必须加锁。
5. **实证口径**：文档与提交中不得把设计目标写成实测性能；所有基准数据须注明模型、量化、硬件与测试条件。
6. **提交规范**：遵循 Conventional Commits（`类型(范围): 简短描述`），按模块清晰标注 scope（如 `protocol`、`compiler`、`gateway`、`pi-ext`、`bench`、`docs`）。
