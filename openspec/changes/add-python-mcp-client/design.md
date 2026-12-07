# Design: Python MCP Tool Client

## 1. 协议

使用 MCP Streamable HTTP，最小实现：

1. `POST /mcp`，`initialize`：
   - headers：`Content-Type: application/json`、`Accept: application/json, text/event-stream`
   - 响应头 `Mcp-Session-Id` 保存到客户端
2. `POST /mcp`，`notifications/initialized`（无 `id`，带 session）
3. `POST /mcp`，`tools/list`（带 `id` + session）
4. `POST /mcp`，`tools/call`（带 `id` + session）

响应可能是：

- `application/json`：直接解析 JSON-RPC
- `text/event-stream`：逐行取 `data:`，匹配 JSON-RPC `id`

## 2. 会话与并发

- 客户端持有单个 `Mcp-Session-Id`，用 `asyncio.Lock` 保护初始化。
- 任何带 session 的请求返回 400/404 时，丢弃 session，重新 initialize 并重试一次。
- token 每次请求重新获取（用户 token 或 service token），session 不绑定 token；
  Gateway 的 `contextExtractor` 按请求 JWT 注入 claims，因此同一 session 可由不同请求复用。

## 3. 认证选择

| 场景 | Header |
|---|---|
| 有登录用户 | `Authorization: Bearer <用户 access token>` |
| 后台/无用户 | `Authorization: Bearer <service-client token>` |
| 本地 Gateway 无鉴权 | 不发送（`MCP_SEND_AUTH=false`） |

token 获取复用 `AuthService.outbound_token(principal)`，失败返回 502，不泄露 token。

## 4. API

- `GET /api/mcp/tools`：返回 gateway URL、工具列表、token 来源（caller/service/none）
- `POST /api/mcp/tools/{name}/call`：body `{"arguments": {...}}`，返回 MCP result 的 content/isError
- 两个接口位于 `/api/*`，由现有认证中间件保护；权限最终由 Gateway 的 `requiredScopes/requiredRoles` 决定
- `McpError` 映射 502；参数错误映射 400

## 5. 失败与隔离

| 场景 | 行为 |
|---|---|
| Gateway 不可达/超时 | 502，错误信息不含 token |
| JSON-RPC error | 502，返回 error.message |
| session 失效 | 自动重新 initialize 一次 |
| token-service 不可用 | 502（仅当需要 service token） |
| `MCP_SEND_AUTH=false` | 不取 token，直接调用 |
| 工具不存在 | 502/400，透传 Gateway 错误 |

## 6. 配置

| 变量 | 默认值 |
|---|---|
| `TOOL_GATEWAY_URL` | `http://127.0.0.1:8082/mcp` |
| `MCP_TIMEOUT_SECONDS` | `30` |
| `MCP_PROTOCOL_VERSION` | `2025-11-25` |
| `MCP_CLIENT_NAME` | `agentlab-python` |
| `MCP_SEND_AUTH` | `true` |
| `MCP_CHAT_ENABLED` | `false` |
| `MCP_CHAT_TOOLS` | 空（全部） |
| `MCP_MAX_TOOL_ROUNDS` | `3` |
| `MCP_TOOLS_CACHE_TTL_SECONDS` | `60` |

## 7. tools/list 缓存

- 服务端返回 `ttlMs` 时按该值缓存；`ttlMs=0` 表示不缓存。
- 服务端未返回 `ttlMs` 时使用 `MCP_TOOLS_CACHE_TTL_SECONDS`；0 表示不缓存。
- `cacheScope=public` 按 Gateway URL 共享；`private` 或缺失时按 token 哈希隔离。
- session 失效重建时清空全部工具缓存。
- `classify` 与 `respond` 共用同一 `McpClient` 缓存，同一次问答最多一次 `tools/list`。
- 当前 Java Gateway 使用 legacy schema，不返回 `ttlMs`/`cacheScope`，因此实际使用兜底 TTL；
  后续可迁移 modern schema 或增加 list_changed 监听。

## 8. 问答工具调用

## 7. 问答工具调用

`MCP_CHAT_ENABLED=true` 时，`respond` 节点：

1. 用当前请求的 token 调 `tools/list`，按 `MCP_CHAT_TOOLS` 过滤；
2. 通过 `chat.bind_tools` 绑定 function schema；
3. 模型流式输出；若本轮包含 `tool_calls`，逐个执行 `tools/call`，
   把文本结果作为 `ToolMessage` 回填；
4. 最多循环 `MCP_MAX_TOOL_ROUNDS` 轮，最后一轮仍请求工具时返回提示；
5. 工具不可用、Gateway 401/超时、模型不支持 tool calling 时回退到纯 RAG 回答。

工具结果与检索资料一样只作为数据；token 选择复用 `AuthService.outbound_token`。
SSE token 仍来自 LangGraph `stream_mode="messages"`，最终答案来自 `updates`。
