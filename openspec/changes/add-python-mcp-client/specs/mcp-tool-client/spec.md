# Delta Spec: mcp-tool-client

## Purpose

Python Agent 通过 MCP Streamable HTTP 调用 Java tool-gateway 暴露的工具，并复用现有 JWT 认证与 token 获取逻辑。

## ADDED Requirements

### Requirement: MCP 工具列表与调用

客户端 SHALL 支持 `initialize`、`notifications/initialized`、`tools/list` 与 `tools/call`，并 SHALL 同时解析 `application/json` 与 `text/event-stream` 响应。

#### Scenario: 列出并调用工具

- **WHEN** Gateway 已启动且调用方携带有效 token
- **THEN** `GET /api/mcp/tools` 返回工具列表，`POST /api/mcp/tools/{name}/call` 返回工具结果

#### Scenario: SSE 响应

- **WHEN** Gateway 对 `tools/call` 返回 `text/event-stream`
- **THEN** 客户端从 `data:` 中解析匹配 JSON-RPC `id` 的结果，不等待完整流结束再猜测

### Requirement: 会话管理

客户端 SHALL 保存 `Mcp-Session-Id` 并在后续请求中携带；session 失效时 SHALL 自动重新 initialize 并重试一次。

#### Scenario: session 失效

- **WHEN** 带旧 session 的请求返回 400/404
- **THEN** 客户端重新初始化并重试，成功后返回结果

### Requirement: 工具目录缓存

客户端 SHALL 缓存 `tools/list`：服务端返回 `ttlMs` 时按其过期，`ttlMs=0` 时不缓存；未返回时使用可配置兜底 TTL。`cacheScope=private` 时 MUST 按 token 隔离，`public` 时可按 Gateway 共享。session 重建时 SHALL 清空缓存。

#### Scenario: 缓存命中

- **WHEN** 短时间内多次需要工具目录
- **THEN** 未过期时复用缓存，不重复发送 `tools/list`

#### Scenario: 明确不缓存

- **WHEN** 服务端返回 `ttlMs=0`
- **THEN** 下一次请求重新发起 `tools/list`

### Requirement: 出站认证选择

客户端 SHALL 优先使用调用方 access token；无调用方时 SHALL 使用 service-client 的 client_credentials token；`MCP_SEND_AUTH=false` 时 MUST NOT 发送 Authorization。

#### Scenario: 用户 token 透传

- **WHEN** 已登录用户调用 `/api/mcp/tools`
- **THEN** 发往 Gateway 的请求携带该用户的 Bearer token，权限由 Gateway 工具级 scope/role 判断

### Requirement: 问答工具调用

`MCP_CHAT_ENABLED=true` 时，聊天 SHALL 允许模型调用 Gateway 工具：

- 工具列表 SHALL 按 `MCP_CHAT_TOOLS` 过滤；
- 模型返回 tool calls 时 SHALL 执行 `tools/call` 并把结果回填；
- 工具轮次 SHALL 不超过 `MCP_MAX_TOOL_ROUNDS`；
- 工具失败、Gateway 不可用或模型不支持 tool calling 时 SHALL 回退到纯 RAG，不阻断聊天。

#### Scenario: 天气问题触发工具

- **WHEN** 用户询问实时天气且 Gateway 暴露 `get_weather`
- **THEN** 模型先调用 `get_weather`，再基于工具结果生成最终回答

#### Scenario: 工具不可用回退

- **WHEN** Gateway 不可达或返回 401
- **THEN** 聊天仍返回本地 RAG 答案，不向用户暴露 token 或内部错误

### Requirement: 失败隔离

MCP 调用失败 MUST NOT 泄露 token；Gateway 不可达、JSON-RPC 错误或 token 获取失败 SHALL 返回可读的 502/400，不影响其他 API。

#### Scenario: Gateway 不可达

- **WHEN** `TOOL_GATEWAY_URL` 无法连接
- **THEN** API 返回 502 和简短错误，不包含 Authorization 或响应体的敏感内容
