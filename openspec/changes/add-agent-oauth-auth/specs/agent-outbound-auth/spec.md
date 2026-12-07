# Delta Spec: agent-outbound-auth

## Purpose

Python Agent 调用外部服务时使用 token-service 签发的 access token：优先透传调用方 token，无调用方上下文时使用 client_credentials 获取的服务 token。

## ADDED Requirements

### Requirement: 服务 token 获取与刷新

服务 SHALL 支持通过 client_credentials 从 token-service 获取 access token，并按 `expires_in` 缓存；在过期前 SHALL 自动刷新。客户端凭据 MUST 只从配置读取，MUST NOT 写入日志或返回给前端。

#### Scenario: 缓存复用

- **WHEN** 连续多次请求需要服务 token
- **THEN** 未临近过期时复用缓存，不重复调用 token 端点

#### Scenario: 自动刷新

- **WHEN** 缓存 token 临近或已过期
- **THEN** 服务重新获取 token，后续调用使用新 token

### Requirement: 调用方 token 透传

存在已认证调用方时，出站调用 SHALL 优先使用调用方 access token，使下游按同一用户/租户权限鉴权；无调用方上下文时使用服务 token。

#### Scenario: 管理员诊断探测 Gateway

- **WHEN** 管理员调用 `/api/auth/diagnostics`
- **THEN** 服务使用调用方 token（缺失时用服务 token）调用 MCP Gateway 的 `initialize`，返回状态码/布尔结果且不返回 token

### Requirement: 不泄露凭据

认证与出站日志 MUST NOT 包含 access token、refresh token、client_secret 或完整 Authorization 头。

#### Scenario: 出站失败

- **WHEN** token 端点或 Gateway 不可达
- **THEN** 记录可读错误摘要，但不记录凭据；聊天等主业务不受影响
