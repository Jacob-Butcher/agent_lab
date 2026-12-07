# Design: 聊天停止与取消

## 1. 后端任务注册

`ChatRunRegistry` 保存：

```text
request_id -> (asyncio.Task, subject)
```

- `/api/chat` 的 SSE 生成器启动时注册 `asyncio.current_task()`；
- 生成结束、异常或取消时在 `finally` 清理；
- subject 来自当前 Principal，用于防止取消别人的请求；
- 认证关闭时 subject 为空。

## 2. 取消接口

```http
POST /api/chat/cancel
{"request_id": "..."}
```

- 位于 `/api/*`，由现有认证中间件保护；
- 找到任务后校验 subject；
- `task.cancel()`，等待最多 2 秒让任务释放会话锁；
- 返回 `{"status":"cancelled"}` 或 `{"status":"not_found"}`；
- 未知/已完成请求返回 `not_found`，幂等且不泄露任务是否存在。

## 3. 取消传播

```text
前端 abort
  + POST /api/chat/cancel
      → task.cancel()
          → asyncio.CancelledError
              → async with lock 退出
                  → 锁释放
```

- `CancelledError` 不被 SSE `except Exception` 捕获；
- 生成器 `finally` 清理注册表；
- 当前 span 记录 `chat.cancelled=true`；
- LLM 与 MCP 的 httpx 请求随任务取消关闭。

## 4. 前端

- 生成中显示“停止”按钮；
- 请求体带 `request_id`（UUID）；
- 停止时先调用取消接口，再 `AbortController.abort()`；
- `AbortError` 显示“已停止生成”，保留已输出内容；
- `finally` 恢复输入并清空 active run；
- 生成中禁止重复提交。

## 5. 会话与记忆

- 默认不写入被停止的一轮；
- 因此下一问不会自动带上被停止的问题/半截回答；
- 会话锁释放后，同一个 `session_id` 可以立即发下一问；
- 有副作用的 MCP 工具调用不会因取消回滚。

## 6. 并发与竞态

| 场景 | 行为 |
|---|---|
| 同 session 再问 | 旧锁释放后立即开始 |
| 取消接口早于注册 | 返回 not_found；前端 abort 仍停止本地输出 |
| 取消时任务在等锁 | 取消任务，队列中的请求被移除 |
| 任务已结束 | not_found，无副作用 |
| 不同 session | 本来就可以并行 |

## 7. 测试

- 注册表：注册/取消/subject 校验/清理；
- API：未知 request 返回 not_found；注册的任务被取消；
- 前端手动：生成中显示停止、点击后保留半截回答、可立即发下一问。
