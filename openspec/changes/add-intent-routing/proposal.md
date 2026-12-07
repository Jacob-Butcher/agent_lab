# Proposal: 为问答增加意图识别节点

## Why

当前 LangGraph 是 `normalize → retrieve → respond` 线性流程：所有输入都会执行完整检索，闲聊、建议澄清、领域外问题也走同一条链路；MCP 工具是否调用完全依赖模型自由决定，知识库问题也可能误触发工具。

需要显式的意图分流，让不同问题走不同路径，并让“工具意图”与“知识库意图”边界清晰。

## What Changes

- 新增 `classify` 节点，放在 `normalize` 之后。
- 五类意图：`chit_chat`、`kb_question`、`tool_use`、`clarify`、`out_of_scope`。
- 分类策略：
  - 规则优先：问候/感谢、天气类工具词、过短模糊问题；
  - 模型兜底：输出 JSON `{"intent","confidence"}`，超时/解析失败回退 `kb_question`；
  - 置信度低于阈值回退 `kb_question`。
- LangGraph 条件边：
  - `kb_question` / `tool_use` → `retrieve` → `respond`
  - `chit_chat` / `clarify` / `out_of_scope` → `respond`（跳过检索）
- 工具绑定收紧：只有 `tool_use` 才绑定 MCP 工具；`kb_question` 保持纯 RAG。
- 闲聊使用独立提示词；澄清/越界返回固定文案。
- `/api/chat` 增加 `intent` SSE 事件，并写入 span 属性 `chat.intent`。
- 配置：`INTENT_ROUTING_ENABLED`、`INTENT_CONFIDENCE_THRESHOLD`、`INTENT_CLASSIFY_TIMEOUT_SECONDS`；默认关闭，保持原行为。

**不做**：多意图拆分、意图纠错、按意图切换不同模型。

## Capabilities

### New Capabilities

- `intent-routing`：意图分类、置信度回退、图条件路由、工具绑定边界与可观测性。

## Impact

- **代码**：`graph/nodes.py`、`graph/build.py`、`graph/state.py`、`api/chat.py`、`core/config.py`。
- **配置**：`.env.example`、`docker-compose.auth.yml`、README。
- **兼容性**：默认关闭；关闭时图仍为线性，现有问答行为不变。
- **测试**：规则/模型分类、图分流、SSE `intent` 事件。
