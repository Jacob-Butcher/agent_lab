# Design: Python Agent 入站与出站认证

## 1. 信任模型

- token-service 是唯一签发方；Python 只信任其 JWKS 中 `kid` 对应的 RS256 公钥。
- 校验签名、`iss`、`aud`、`exp/nbf`，并要求 `sub` 非空。
- claims 映射：
  - `sub` → `Principal.subject`
  - `roles` → 角色集合（大小写不敏感，token-service 输出 `SUPPORT`）
  - `scope` → scope 集合（兼容空格分隔字符串与数组）
  - `tenant_id` → 租户
- 权限规则集中在 `AuthService.permitted(path, principal)`，不在各路由散落判断。

## 2. 入站流程

### 2.1 API 调用

1. 从 `Authorization: Bearer <token>` 取 token；否则读取会话 Cookie。
2. JWT 路径：`JwtVerifier.verify()` → `Principal`，失败返回 401。
3. 会话路径：按 session id 取服务端会话；access token 临近过期时用 refresh token 续期并重新校验；失败删除会话并要求重新登录。
4. 按路径执行权限矩阵；未登录返回 401，权限不足返回 403。

### 2.2 权限矩阵

| 路径 | 要求 |
|---|---|
| `/api/chat`、`/api/sessions/*` | 已认证；配置了 `AUTH_CHAT_SCOPES` 时还需对应 scope |
| `/api/kb/*`、`/api/eval/*`、`/api/stats/*`、`/api/auth/diagnostics` | 管理员角色（`AUTH_ADMIN_ROLES`） |
| `/admin`、`/admin/*` | 管理员角色；浏览器 GET 未登录时 302 到登录页 |
| 其他路径（demo 静态资源等） | 公开 |

### 2.3 浏览器登录

- Python 是 public client（`mcp-client`），使用 Authorization Code + PKCE，不持有 client_secret。
- `/auth/login` 生成 `state` + `code_verifier`，存进程内 flow（TTL 300s），302 到 authorize。
- `/callback` 校验 state、用 code_verifier 换 token、验证 access token，创建进程内会话。
- Cookie 只保存随机会话 id（HttpOnly、SameSite=Lax），不保存 access/refresh token；token 留在服务端。
- `/auth/logout` 删除会话并清 Cookie。
- 会话 7 天有效；access token 15 分钟，过期前 30 秒自动 refresh。
- 单进程内存会话；多副本需外置到 Redis（本次不做）。

### 2.4 关闭认证

`AUTH_ENABLED=false` 时：

- 中间件直接放行；
- `/auth/me` 返回 `{"enabled": false}`；
- 管理接口继续使用 `X-Admin-Token` + `ADMIN_TOKEN`，现有部署与 mock 测试不变。

## 3. 出站流程

- `ServiceTokenClient`：client_credentials 取 token，按 `expires_in - 30s` 缓存，过期后刷新。
- `AuthService.outbound_token(principal)`：
  1. 优先返回调用方 access token（用户/服务身份透传给下游）；
  2. 无调用方 token（如后台任务）时用服务 token。
- `/api/auth/diagnostics`（管理员）用该 token 对 `TOOL_GATEWAY_URL` 发起 MCP `initialize`，只返回状态码与布尔结果，不返回 token。
- 所有错误日志不得包含 token、client_secret 或完整 Authorization 头。

## 4. 失败与安全

| 场景 | 行为 |
|---|---|
| JWKS 不可达 | 401，记录 WARNING；不缓存空结果 |
| token 过期/签名错误/issuer 或 audience 不符 | 401 |
| 权限不足 | 403 |
| 登录 code 交换失败 / state 不匹配 | 302 回 `/?auth_error=1` |
| `next` 非法（非站内相对路径） | 回退 `/` |
| 出站 token 获取失败 | diagnostics 返回 502 语义的错误信息，不影响聊天 |
| 认证关闭 | 行为与接入前完全一致 |

## 5. 配置

| 变量 | 默认值 |
|---|---|
| `AUTH_ENABLED` | `false` |
| `AUTH_ISSUER` | `http://localhost:9000` |
| `AUTH_JWKS_URI` / `AUTH_TOKEN_URI` / `AUTH_AUTHORIZE_URI` | 由 issuer 推导 |
| `AUTH_AUDIENCE` | `agentlab-mcp` |
| `AUTH_CLIENT_ID` | `mcp-client` |
| `AUTH_REDIRECT_URI` | `http://localhost:8080/callback` |
| `AUTH_SCOPES` | `openid profile tools:read tickets:write` |
| `AUTH_ADMIN_ROLES` | `SUPPORT` |
| `AUTH_CHAT_SCOPES` | 空 |
| `AUTH_COOKIE_NAME` | `agentlab_session` |
| `AUTH_COOKIE_SECURE` | `false` |
| `AUTH_SESSION_TTL_SECONDS` | `604800` |
| `AUTH_SERVICE_CLIENT_ID/SECRET/SCOPE` | `service-client` / `service-secret` / `tools:read` |
| `TOOL_GATEWAY_URL` | `http://127.0.0.1:8082/mcp` |

## 6. 测试策略

- JWT 校验：本地生成 RSA key + httpx MockTransport 提供 JWKS，覆盖成功、错误 audience、过期、未知 kid。
- 权限/会话：Principal 角色与 scope、会话创建/刷新/失效、开发认证关闭时的兼容分支。
- FastAPI：无 token 401、非管理员 403、管理员通过、登录重定向、callback 设置 HttpOnly Cookie。
- 全部测试不依赖网络；外部 token-service/网关验证手动执行。
