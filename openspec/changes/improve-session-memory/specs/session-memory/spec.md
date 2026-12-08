# Delta Spec: session-memory

## Purpose

让会话记忆与登录主体绑定，并在窗口溢出时用滚动摘要保留较早上下文；前端在重新登录后恢复当前会话历史。

## ADDED Requirements

### Requirement: 记忆归属隔离

会话记忆 SHALL 按服务端认证主体隔离；认证开启时 owner 为 `Principal.subject`，认证关闭时 MAY 使用 `anonymous`。客户端 MUST NOT 通过请求体指定 owner。

#### Scenario: 不同用户使用相同 session_id

- **WHEN** 用户 A 与用户 B 使用相同的 `session_id` 进行问答
- **THEN** 双方分别读取和写入各自的记忆，MUST NOT 看到对方的对话

#### Scenario: 历史接口归属

- **WHEN** 用户 B 请求用户 A 的 `session_id` 历史
- **THEN** 接口返回空消息列表，MUST NOT 返回用户 A 的内容

### Requirement: 滚动摘要

当保留的原始消息数超过 `SUMMARY_TRIGGER_MESSAGES` 时，系统 SHALL 将较早消息与已有摘要合并为新的摘要，并在成功持久化后裁剪旧消息。摘要 SHALL 注入后续 Prompt。摘要失败时 MUST NOT 裁剪消息。

#### Scenario: 触发摘要

- **WHEN** 会话消息数超过触发阈值且摘要调用成功
- **THEN** 保存新摘要、裁剪到最近 `MAX_HISTORY_MESSAGES` 条消息，后续回答能使用摘要

#### Scenario: 摘要失败

- **WHEN** 摘要模型超时或返回空内容
- **THEN** 保留原摘要与全部已存消息，本轮回答继续使用最近窗口

### Requirement: 前端历史恢复

页面初始化或重新登录后，前端 SHALL 请求当前 `session_id` 的历史并展示 user/assistant 消息；不同用户登录后 MUST NOT 展示上一用户的历史。

#### Scenario: 同一用户重新登录

- **WHEN** 同一用户退出后重新登录并打开问答页
- **THEN** 前端展示该用户当前 `session_id` 的历史消息

#### Scenario: 不同用户登录

- **WHEN** 同一浏览器更换登录用户
- **THEN** 历史接口返回空列表，前端不展示上一用户的消息
