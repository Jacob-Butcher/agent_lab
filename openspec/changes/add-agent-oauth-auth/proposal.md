# Proposal: Python Agent 接入 OAuth2 入站与出站认证

## Why

Python `agent-lab` 目前没有用户认证：`/api/chat` 完全公开，知识库/评测管理仅靠静态 `ADMIN_TOKEN`，而 Java `token-service` 已经能签发 OAuth 2.1 / OIDC 的 JWT。继续各用一套凭据会导致：

- 无法把用户身份、租户、角色传到 Python 服务，权限只能做“有无 admin token”的二值判断；
- Python 调用外部 MCP/Gateway 时没有统一的服务身份，未来只能再引入一套凭据；
- 浏览器与管理页无法复用同一套登录态。

因此需要把 Python Agent 接入现有 token-service：**入站**作为 Resource Server 校验 JWT 并按 roles/scopes 授权，**出站**作为 OAuth Client 获取服务 token 并优先透传调用方 token。

## What Changes

- 新增 `agentlab.security` 模块：JWKS 缓存、JWT 校验、Principal、OAuth Authorization Code + PKCE、client_credentials token 缓存。
- FastAPI 接入 ASGI 认证中间件：
  - `/api/chat`、`/api/sessions` 需要登录；可配置额外 scope；
  - `/api/kb`、`/api/eval`、`/api/stats`、`/api/auth/diagnostics`、`/admin*` 需要管理员角色；
  - 未登录的 API 返回 401，管理页跳转登录。
- 浏览器登录：`/auth/login` → token-service `/oauth2/authorize` → `/callback` 换取 token，创建服务端会话（HttpOnly Cookie），`/auth/logout` 退出。
- 管理接口在 `AUTH_ENABLED=true` 时改用 JWT 角色鉴权，保留 `AUTH_ENABLED=false` 时的 `ADMIN_TOKEN` 行为。
- 出站：`ServiceTokenClient` 用 client_credentials 获取并刷新服务 token；`/api/auth/diagnostics` 优先透传调用方 token，其次使用服务 token，探测 MCP Gateway。
- 前端：demo 页展示登录态并处理 401；管理页在 JWT 模式下跳过 `ADMIN_TOKEN` 输入。
- 配置：新增 `AUTH_*` 与 `TOOL_GATEWAY_URL`，默认 `AUTH_ENABLED=false`，保证 mock 模式与现有部署不受影响。
- token-service 默认 redirect URI 补齐 `:8081/callback`，匹配 Python Docker 映射端口。

**不做**：多副本共享会话（当前沿用进程内会话，多副本需 Redis）；token introspection 端点；前端 JS 直接持有 token。

## Capabilities

### New Capabilities

- `agent-inbound-auth`：Python 服务的 JWT 校验、权限矩阵、浏览器登录与会话、关闭时的兼容行为。
- `agent-outbound-auth`：服务 token 获取/缓存/刷新、调用方 token 透传与不回显。

## Impact

- **代码**：新增 `src/agentlab/security/`、`src/agentlab/api/security.py`；修改 `app/main.py`、`api/auth.py`、`core/config.py`；修改 demo 与三个管理页。
- **依赖**：新增 `pyjwt[crypto]`。
- **配置**：`.env.example`、`docker-compose.yml`、`README.md`。
- **外部系统**：token-service（JWKS/token/authorize）与可选 MCP Gateway。
- **兼容性**：默认关闭认证；未开启时所有现有接口、测试与本地 mock 行为不变。
- **安全**：token 不写日志、不下发前端；Cookie HttpOnly + SameSite=Lax；`next` 仅允许站内相对路径。
