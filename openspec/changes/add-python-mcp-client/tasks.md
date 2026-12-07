# Tasks: Python MCP Tool Client

## 1. 配置与客户端

- [x] 1.1 `Settings` 增加 `MCP_*` 配置，复用 `TOOL_GATEWAY_URL`
- [x] 1.2 实现 `agentlab.mcp.McpClient`：initialize、initialized、tools/list、tools/call
- [x] 1.3 支持 JSON 与 SSE 响应；保存/复用 session；失效时重初始化一次
- [x] 1.4 错误类型与超时处理，不泄露 token
- [x] 1.5 `tools/list` 缓存：ttlMs、cacheScope、兜底 TTL、session 重建清空
- [x] 1.6 `classify` 使用缓存目录，`respond` 复用同一缓存

## 2. FastAPI 接入

- [x] 2.1 `create_app` 装配 `McpClient`，允许测试注入
- [x] 2.2 增加 `GET /api/mcp/tools` 与 `POST /api/mcp/tools/{name}/call`
- [x] 2.3 token 选择：用户 token → service token → 无认证

## 3. 问答工具调用

- [x] 3.1 `AgentState` 增加 `mcp_token`，聊天路由解析用户/service token
- [x] 3.2 `respond` 节点绑定 MCP 工具并执行 tool-call 循环
- [x] 3.3 工具不可用时回退纯 RAG；支持 `MCP_CHAT_TOOLS` / `MCP_MAX_TOOL_ROUNDS`
- [x] 3.4 单元测试覆盖工具调用与回退

## 4. 测试与文档

- [x] 4.1 客户端测试：JSON/SSE、session 头、失效重试、Authorization 透传
- [x] 4.2 API 测试：认证保护、工具列表/调用、错误映射
- [x] 4.3 `.env.example`、`docker-compose.auth.yml`、README 更新
- [x] 4.4 `uv run ruff check .` 与 `uv run pytest -q` 全绿
