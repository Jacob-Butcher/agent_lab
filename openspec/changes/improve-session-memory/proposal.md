# Proposal: 会话记忆归属隔离与滚动摘要

## Why

当前会话记忆只按客户端传入的 `session_id` 隔离：同一浏览器更换登录用户后仍会读到上一位用户的对话；`/api/sessions/{session_id}/messages` 也没有校验记忆归属。另一方面，记忆只保留最近约 6 轮，更早的信息直接丢失，模型无法延续较早的约束和结论。

## What Changes

- 记忆键增加登录主体 `sub` 维度：
  - 认证开启时使用 `Principal.subject`；
  - 认证关闭（本地演示）时使用 `anonymous`；
  - 客户端只能决定 `session_id`，不能指定归属。
- `/api/chat`、`/api/sessions/{session_id}/messages` 与图节点统一使用同一归属。
- 记忆后端增加摘要读取与“保存摘要 + 裁剪旧消息”原子操作。
- `normalize` 在原始消息超过触发阈值时，把较早消息与已有摘要滚动压缩为一段摘要；摘要随 Prompt 注入。
- 前端页面初始化/重新登录后调用历史接口，恢复当前会话的 user/assistant 气泡。
- 新增配置：`MEMORY_RETAIN_MESSAGES`、`SUMMARY_ENABLED`、`SUMMARY_TRIGGER_MESSAGES`、`SUMMARY_MAX_CHARS`、`SUMMARY_TIMEOUT_SECONDS`。

**不做**：不引入向量化长期记忆、用户画像或跨会话检索；不自动迁移旧的无归属 Redis key。

## Capabilities

### New Capabilities

- `session-memory-scoping`：按登录主体隔离会话记忆与历史接口。
- `rolling-summary`：超出窗口的对话滚动摘要，并注入后续 Prompt。
- `history-restore`：前端加载并展示服务端历史。

## Impact

- **代码**：`core/memory.py`、`graph/nodes.py`、`graph/state.py`、`api/chat.py`、`app/bootstrap.py`、`core/config.py`、`demo/index.html`。
- **配置**：`.env.example`、README 配置表。
- **兼容性**：旧 Redis key 不再读取；认证关闭时仍可用匿名会话。摘要失败时不裁剪消息，不影响回答。
- **测试**：归属隔离、摘要触发/失败、历史接口、前端静态检查。
