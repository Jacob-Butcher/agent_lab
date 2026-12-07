# Proposal: 支持停止正在生成的聊天回答

## Why

当前 `/api/chat` 一旦开始流式生成，前端没有停止入口；即使客户端断开，后端也不一定能立即取消 LLM/MCP 调用。用户停止后重新提问时，同一 `session_id` 会被会话锁阻塞，必须等上一条完整结束。

需要显式取消：

- 前端立即停止渲染；
- 后端取消 LangGraph/LLM 任务；
- 释放会话锁；
- 同一个会话可以马上提出下一个问题。

## What Changes

- 前端：
  - 新增“停止”按钮，仅生成中显示；
  - `fetch` 使用 `AbortController`；
  - 请求体携带 `request_id`；
  - 点击停止先调用取消接口，再 abort 前端流。
- 后端：
  - `ChatRunRegistry`：`request_id -> asyncio.Task + subject`；
  - `/api/chat` 注册/清理当前 SSE 任务；
  - 新增 `POST /api/chat/cancel`；
  - 取消时 `task.cancel()`，触发 `CancelledError`，释放 `async with lock`；
  - 记录 span `chat.cancelled=true`。
- 会话：
  - 被取消的一轮默认不写入记忆；
  - 下一个问题可以立即开始，但不会自动带上被停止的内容。
- `meta` SSE 事件增加 `request_id`。
- 文档与测试更新。

**不做**：回滚已经执行的有副作用工具调用；取消后自动补写半截回答到记忆。

## Capabilities

### New Capabilities

- `chat-cancellation`：聊天任务注册、取消接口、前端停止、锁释放与并发行为。

## Impact

- **代码**：`api/chat.py`、新增 `api/chat_runs.py`、`app/main.py`、`demo/index.html`。
- **API**：新增 `POST /api/chat/cancel`；`/api/chat` 请求体增加可选 `request_id`。
- **兼容性**：不传 `request_id` 的客户端仍可正常聊天，只是无法精确取消。
- **测试**：注册表、取消接口、前端手动验证。
