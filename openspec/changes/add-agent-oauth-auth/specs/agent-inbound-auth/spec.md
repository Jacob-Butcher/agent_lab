# Delta Spec: agent-inbound-auth

## Purpose

Python Agent 作为 OAuth2 Resource Server，校验 token-service 签发的 JWT，并按 roles/scopes 对 API 与管理页授权；同时提供浏览器 Authorization Code + PKCE 登录。认证关闭时保持现有行为。

## ADDED Requirements

### Requirement: JWT 校验

当 `AUTH_ENABLED=true` 时，Python 服务 SHALL 校验调用方 JWT 的 RS256 签名、`iss`、`aud`、`exp/nbf`，并要求 `sub` 非空。校验 MUST 使用 token-service 的 JWKS，并缓存公钥；未知 `kid` 时 SHALL 刷新一次 JWKS。

#### Scenario: 合法 token 通过

- **WHEN** 请求带 token-service 签发、audience 匹配的未过期 token
- **THEN** 请求进入业务逻辑，`request.state.principal` 包含 `sub/roles/scopes/tenant_id`

#### Scenario: 非法 token 拒绝

- **WHEN** token 签名错误、issuer/audience 不匹配或已过期
- **THEN** API 返回 401，响应不泄露 token 内容

### Requirement: 权限矩阵

认证开启时，API 路径 SHALL 按以下规则授权：

- `/api/chat`、`/api/sessions/*`：已认证；配置了 `AUTH_CHAT_SCOPES` 时还需具备对应 scope；
- `/api/kb/*`、`/api/eval/*`、`/api/stats/*`、`/api/auth/diagnostics`、`/admin*`：必须具备 `AUTH_ADMIN_ROLES` 中的任一角色；
- 其他路径：公开。

#### Scenario: 普通用户访问管理接口

- **WHEN** 已登录用户不具备管理员角色访问 `/api/kb/docs`
- **THEN** 返回 403，不执行知识库操作

### Requirement: 浏览器登录与会话

服务 SHALL 提供 `/auth/login`、`/callback`、`/auth/logout`、`/auth/me`。登录使用 Authorization Code + PKCE，服务端保存 access/refresh token，浏览器 Cookie 只保存随机会话 id，且 MUST 为 HttpOnly、SameSite=Lax。

#### Scenario: 登录成功

- **WHEN** 用户完成 token-service 登录并回调到 `/callback`
- **THEN** 服务校验 access token 后创建会话并设置 Cookie，后续 API 请求凭 Cookie 通过

#### Scenario: access token 过期

- **WHEN** 会话 access token 临近过期且存在 refresh token
- **THEN** 服务自动刷新并继续处理请求；刷新失败则删除会话并要求重新登录

### Requirement: 登录落地页与完整退出

`AUTH_ENABLED=true` 时，未认证访问 `/` SHALL 重定向到 `/login`；`/login` SHALL 提供登录入口；登录成功后 `/` SHALL 返回问答页；退出登录 SHALL 同时退出 token-service 并回到 `/login`。

#### Scenario: 未登录访问首页

- **WHEN** 浏览器访问 `GET /` 且没有有效会话
- **THEN** 302 到 `/login`，登录页提供“统一认证登录”入口

#### Scenario: 退出登录

- **WHEN** 用户点击退出
- **THEN** Python 会话被清除并跳转 token-service 退出，随后回到 `/login`，`/auth/me` 返回 401

### Requirement: 关闭兼容

`AUTH_ENABLED=false` 时，认证中间件 SHALL 放行所有请求，管理接口 SHALL 继续使用 `ADMIN_TOKEN`，现有本地 mock 与部署行为 MUST 不变。

#### Scenario: 默认关闭

- **WHEN** 未设置 `AUTH_ENABLED` 启动应用
- **THEN** `/api/chat` 无需 token 即可访问，`/auth/me` 返回 `{"enabled": false}`
