# Design: 思考过程展示

## 1. 执行阶段事件

节点使用：

```python
from langgraph.config import get_stream_writer

writer = get_stream_writer()
writer({"stage": "retrieval", "status": "started", "query": "..."})
```

`/api/chat` 的 `stream_mode` 增加 `"custom"`，把 payload 转成：

```text
event: thinking
data: {"stage": "...", ...}
```

事件类型：

| stage | status | 字段 |
|---|---|---|
| `intent` | `started` / `done` | `intent`、`confidence` |
| `retrieval` | `started` / `done` | `query` / `count` |
| `tools` | `available` | `count` |
| `tool_call` | - | `tool`、`arguments`（截断） |
| `tool_result` | - | `tool`、`isError`、`preview`（截断） |
| `tool_error` | - | `tool`、`error` |
| `generation` | `started` | - |
| `answer` | `done` | `kind`（clarify/out_of_scope） |

工具参数和结果最多 300 字符；不包含 token。

## 2. 模型 reasoning

从 `AIMessageChunk` 提取：

1. `additional_kwargs.reasoning_content` / `additional_kwargs.reasoning`
2. `response_metadata.reasoning_content` / `response_metadata.reasoning`
3. content blocks 中 `type` 为 `reasoning` / `thinking`

仅当 `SHOW_MODEL_REASONING=true` 时发送：

```text
event: reasoning
data: {"text": "..."}
```

单条按 `THINKING_MAX_CHARS` 截断。

## 3. 前端

- 收到 `thinking` 时在回答气泡中创建 `<details class="thinking">`，
  显示步骤列表；
- 收到 `reasoning` 时创建单独的 `<details class="reasoning">`，
  默认折叠；
- 生成中思考面板展开，`done` / `stopped` 后折叠；
- 思考内容与回答正文分离，不参与 Markdown 渲染。

## 4. 配置

| 变量 | 默认值 |
|---|---|
| `SHOW_THINKING` | `true` |
| `SHOW_MODEL_REASONING` | `false` |
| `THINKING_MAX_CHARS` | `4000` |

## 5. 安全

- 默认不展示原始 CoT：可能包含系统提示词、错误假设或敏感上下文；
- 工具参数/结果做长度截断；
- 不把 Authorization、token 写入 thinking 事件；
- 思考事件只是辅助 UI，不改变最终答案。
