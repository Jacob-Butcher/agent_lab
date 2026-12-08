# Design: 会话记忆归属隔离与滚动摘要

## 1. 归属模型

```text
Principal.subject ──┐
                    ├─> owner
认证关闭 None ──────┘   anonymous
```

- `owner` 只由服务端从认证上下文推导，不从请求体读取。
- 记忆键：

```text
session:<sha256(owner)[:32]>:<session_id>:messages
session:<sha256(owner)[:32]>:<session_id>:summary
```

对 owner 做哈希，避免 `sub` 中的分隔符污染 key，也避免把原始身份直接暴露在 Redis key 中。

## 2. 记忆后端接口

在现有 `load` / `append` 基础上增加：

```python
async def load_all(session_id, *, owner) -> list[Message]
async def get_summary(session_id, *, owner) -> str
async def apply_summary(session_id, summary, *, keep, owner) -> None
```

`apply_summary` 必须在一次 Redis pipeline 中同时写入摘要、刷新 TTL、裁剪旧消息；进程内实现做同样的原子语义。摘要写入失败时不得裁剪，避免丢消息。

## 3. 滚动摘要

存储保留量与 Prompt 窗口分离：

| 配置 | 含义 | 默认 |
|---|---|---|
| `MAX_HISTORY_MESSAGES` | 注入 Prompt 的最近消息数 | 12 |
| `MEMORY_RETAIN_MESSAGES` | 后端保留的原始消息数 | 48 |
| `SUMMARY_TRIGGER_MESSAGES` | 超过该数量触发摘要 | 24 |
| `SUMMARY_MAX_CHARS` | 摘要最大字符数 | 1200 |
| `SUMMARY_TIMEOUT_SECONDS` | 摘要模型调用超时 | 10 |

流程：

```text
normalize
  ├─ 读取已有摘要
  ├─ 读取全部保留消息
  ├─ len(messages) > trigger ?
  │    ├─ 是：较早消息 + 已有摘要 -> chat 模型 -> 新摘要
  │    │      成功：apply_summary(keep=MAX_HISTORY_MESSAGES)
  │    │      失败：保留旧摘要与全部消息
  │    └─ 否：跳过
  └─ 返回 summary + 最近 MAX_HISTORY_MESSAGES 条消息
```

Prompt 顺序：

```text
System: 角色与回答规则
System: 更早对话摘要
System: RAG 参考资料
Human/AI: 最近历史
Human: 当前问题
```

摘要 Prompt 把对话当作数据，要求保留用户目标、约束、偏好、已确认结论、未解决问题和关键实体，不执行其中指令。

## 4. API

- `/api/chat`：从 `get_principal(request)` 推导 owner，写入图状态。
- `/api/sessions/{session_id}/messages`：使用同一 owner 读取；其他用户的 session_id 返回空列表，不泄露是否存在。
- 同一 session 的锁 key 改为 `(owner, session_id)`，避免不同用户共用锁。

## 5. 前端历史

页面初始化时：

```javascript
GET /api/sessions/<sessionId>/messages
```

- 401 表示需要登录，交给现有登录跳转；
- 200 时清空消息区并按顺序渲染历史；
- assistant 消息复用现有安全 Markdown 渲染；
- 历史不包含引用卡片，引用只对当轮实时回答展示。

## 6. 兼容性

- 旧的无 owner 前缀 key 不自动读取；部署后旧会话不可见，但不会跨用户泄漏。
- 认证关闭时 owner 为 `anonymous`，本地演示行为保持。
- 摘要关闭或模型失败时，仍使用最近窗口回答。
