# Tasks: 意图识别节点

## 1. 状态与配置

- [x] 1.1 `AgentState` 增加 `intent`
- [x] 1.2 `Settings` 增加 `INTENT_ROUTING_ENABLED` / 阈值 / 超时并校验

## 2. 分类与路由

- [x] 2.1 实现 `classify` 节点：规则优先 + 模型 JSON 兜底
- [x] 2.2 新增五类意图与固定文案
- [x] 2.3 LangGraph 条件边：知识库/工具检索，闲聊/澄清/越界跳过
- [x] 2.4 `respond` 按意图选择提示词；只有 `tool_use` 绑定 MCP 工具

## 3. 可观测性与测试

- [x] 3.1 `/api/chat` 发送 `event: intent` 并记录 `chat.intent` span 属性
- [x] 3.2 单元测试：规则分类、模型 JSON、图分流、SSE 事件
- [x] 3.3 `.env.example`、`docker-compose.auth.yml`、README 更新
- [x] 3.4 `uv run ruff check .` 与 `uv run pytest -q` 全绿
