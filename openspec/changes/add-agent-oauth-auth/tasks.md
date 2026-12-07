# Tasks: Python Agent 接入 OAuth2 入站与出站认证

## 1. 依赖与配置

- [x] 1.1 增加 `pyjwt[crypto]` 依赖并同步 `uv.lock`
- [x] 1.2 `Settings` 增加 `auth_*` / `tool_gateway_url` 字段与 URI 推导属性，默认 `AUTH_ENABLED=false`
- [x] 1.3 `.env.example` / `docker-compose.yml` 增加认证配置段
- [x] 1.4 token-service 默认 redirect URI 补充 `:8081/callback`

## 2. 安全模块

- [x] 2.1 实现 `Principal` / `AuthError` 与 claims 归一化（roles 大小写、scope 字符串/数组）
- [x] 2.2 实现 `JwtVerifier`：JWKS 缓存、RS256 校验、issuer/audience/exp 校验
- [x] 2.3 实现 `OAuthClient`：authorize URL、code 交换、refresh（PKCE public client）
- [x] 2.4 实现 `ServiceTokenClient`：client_credentials 缓存与提前刷新
- [x] 2.5 实现 `AuthService`：登录 flow、服务端会话、权限矩阵、出站 token 选择

## 3. FastAPI 接入

- [x] 3.1 增加 ASGI 认证中间件：Bearer/Cookie 解析、401/403/管理页跳转、`request.state.principal`
- [x] 3.2 增加 `/auth/login`、`/callback`、`/auth/logout`、`/auth/me`
- [x] 3.3 `require_admin_services` 在认证开启时改用管理员角色，关闭时保留 `ADMIN_TOKEN`
- [x] 3.4 增加管理员 `/api/auth/diagnostics`，用出站 token 探测 MCP Gateway
- [x] 3.5 未登录 `/` 重定向 `/login`，登录后回问答页
- [x] 3.6 退出登录同时清 token-service 会话，回到 `/login`

## 4. 前端

- [x] 4.1 demo 页展示登录态；聊天 401 时跳转登录
- [x] 4.2 三个管理页在 JWT 模式下跳过 `ADMIN_TOKEN` 输入

## 5. 测试与文档

- [x] 5.1 JWT 校验测试（成功/audience/过期/未知 kid）
- [x] 5.2 权限与会话测试（角色、scope、刷新、关闭兼容）
- [x] 5.3 FastAPI 认证测试（401/403/管理员/登录/callback Cookie）
- [x] 5.4 README 增补认证配置、登录流程与出站说明
- [x] 5.5 `uv run ruff check .` 与 `uv run pytest -q` 全绿
- [x] 5.6 提供 `docker-compose.auth.yml` 与远程 `AUTH_PUBLIC_ORIGIN` / `APP_PUBLIC_ORIGIN` 说明
