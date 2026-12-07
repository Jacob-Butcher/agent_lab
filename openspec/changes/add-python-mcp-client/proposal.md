# Proposal: Python Agent 接入 MCP Tool Client

## Why

Python `agent-lab` 目前只有本地 RAG，无法调用 Java `tool-gateway` 暴露的 MCP 工具。Java agent 已经通过 MCP 调用 Gateway，但 Python 侧没有客户端，导致：

- 不能复用 Gateway 的统一工具/权限体系；
- 无法验证 Python 用户 token 透传到 MCP 工具后的 scope/role 校验；
- 后续把知识库检索或外部工具接入 Python 问答时缺少基础设施。

## What Changes

- 新增 `agentlab.mcp`：基于 Streamable HTTP 的最小 MCP 客户端。
  - `initialize` / `notifications/initialized` / `tools/list` / `tools/call`
  - 支持 JSON 与 `text/event-stream` 两种响应
  - 保存并复用 `Mcp-Session-Id`；会话失效时自动重新初始化
- 认证：
  - 有登录用户时透传用户 access token；
  - 无用户上下文时用 `service-client` 的 client_credentials token；
  - 可通过 `MCP_SEND_AUTH=false` 关闭认证（仅本地无鉴权 Gateway）。
- `tools/list` 缓存：
  - 尊重服务端 `ttlMs` / `cacheScope`；
  - `ttlMs=0` 不缓存；缺失时用 `MCP_TOOLS_CACHE_TTL_SECONDS` 兜底；
  - session 重建时清空缓存；
  - 分类节点与工具执行节点共享缓存。
- 新增受认证保护的 API：
  - `GET /api/mcp/tools`
  - `POST /api/mcp/tools/{name}/call`
- 问答工具调用：`MCP_CHAT_ENABLED=true` 时，`respond` 节点把 Gateway 工具绑定给模型，
  最多执行 `MCP_MAX_TOOL_ROUNDS` 轮 tools/call，再把工具结果回填生成最终回答。
- 配置：`MCP_TIMEOUT_SECONDS`、`MCP_PROTOCOL_VERSION`、`MCP_CLIENT_NAME`、`MCP_SEND_AUTH`、
  `MCP_CHAT_ENABLED`、`MCP_CHAT_TOOLS`、`MCP_MAX_TOOL_ROUNDS`，复用 `TOOL_GATEWAY_URL`。
- 文档、`.env.example`、Docker 认证栈同步。

**不做**：工具调用审批、按工具结果流式输出、把 MCP 工具结果写入长期知识库。

## Capabilities

### New Capabilities

- `mcp-tool-client`：Python 侧 MCP 连接、token 选择、工具列表/调用、会话恢复与错误隔离。

## Impact

- **代码**：新增 `src/agentlab/mcp/`、`src/agentlab/api/mcp.py`；修改 `app/main.py`、`core/config.py`。
- **配置**：`.env.example`、`docker-compose.auth.yml`、README。
- **外部系统**：Java `tool-gateway` 的 `/mcp` 与 `token-service`。
- **兼容性**：默认不改变问答链路；新增 API 需要登录，auth 关闭时沿用本地公开模式。
- **测试**：MCP 客户端单元测试（JSON/SSE、session 恢复、token header）与 API 测试。
