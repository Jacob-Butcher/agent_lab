# Design: 基于 Langfuse 的 Badcase 迭代闭环

## Context

- 现有 `observability/__init__.py` 装配全局 TracerProvider，`/api/chat` 已用 `trace_attributes` + `observation("chat-response")` + Langfuse `CallbackHandler` 产出 trace；`root.trace_id` 可获取当前 trace id。
- `api/chat.py` 每轮生成唯一 `request_id` 并已通过 SSE `meta` 事件发给前端，取消接口也按 `request_id` 定位任务。
- `SessionMemory` 按 `owner + session_id` 隔离；认证开启时 owner 为 JWT `sub`，否则 `anonymous`。
- 已有 `eval/metrics.py`（recall@k / MRR / nDCG / negative_fp）与 `eval/judge.py`（RAGAS + fallback judge）可复用到 Langfuse Dataset 实验。

## Goals / Non-Goals

**Goals:**

- 用户反馈能可靠关联到 Langfuse trace，并写入结构化 score；多实例部署下映射在 Redis 中共享。
- trace 上带 `user_id` / `version`，可区分用户与发布版本。
- 坏例可以落入 Langfuse Dataset，并能被离线实验复用现有检索与回答指标回归。
- 观测链路任何失败不影响聊天与反馈接口。

**Non-Goals:**

- 不改变 `/api/chat` 的 SSE 事件协议（不新增 trace_id 到 SSE）；通过服务端映射关联。
- 不自动信任 AI 生成的参考答案；提升为坏例时 `expected_output` 由人工确认。
- 不引入新的运行时依赖（Langfuse SDK、Redis、fakeredis 已在依赖中）。

## Decisions

### D1: `request_id → trace_id` 映射放 Redis（内存兜底），不暴露给前端

在 `produce()` 进入根 observation 后获取 `root.trace_id`，写入 `TraceLinkStore.put(owner, request_id, trace_id)`。反馈接口凭 `(owner, request_id)` 反查，认证开启时 owner 强制匹配，防止越权给他人 trace 打分。内存实现用于 mock/测试，Redis 实现带 TTL（`feedback_link_ttl_seconds`，默认 1 天）。

### D2: `observability.record_score()` 封装安全写入

统一封装 `Langfuse.create_score`，未启用时返回 `False`，异常仅记 warning 并返回 `False`，保证观测层故障不冒泡。score 命名描述观察信号：`user_feedback`（BOOLEAN）、`user_feedback_reason`（CATEGORICAL）、`answer_empty` / `retrieval_empty` / `tool_error` / `cancelled` / `error`（BOOLEAN）。

### D3: 确定性隐式信号在 `/api/chat` 流式结束时上报

- 从 `updates` 的 `retrieve` 节点更新统计命中数，得到 `retrieval_empty`；
- 从 `custom` 的 `tool_error` / `tool_result.isError` 事件得到 `tool_error`；
- 结束时按回答文本判断空回答/兜底文案得到 `answer_empty`；
- `CancelledError` 记 `cancelled`，兜底异常记 `error`。

### D4: 坏例脚本复用现有指标，不改变本地评测页面

`scripts/langfuse_badcase.py` 提供 `import-sets`（`data/eval/sets` → Langfuse Dataset）与 `promote-trace`（trace + 人工确认的 expected_output → dataset item，带 `source_trace_id`）。`scripts/run_langfuse_experiment.py` 用 `Langfuse.run_experiment` 跑数据集，task 复用 `kb.retrieve_full` + `eval/answers.answer_question`，evaluators 复用 `eval/metrics.py` 与 `eval/judge.py`。

## Risks / Trade-offs

- 隐式信号基于文本特征判断（如兜底文案），存在误判；仅作筛选辅助，坏例仍需人工确认。
- 两个 Redis 客户端（记忆 + trace 映射）各建连接；资源开销可接受，后续可共享。
- `/api/chat` 结束时同步调用 `create_score`（SDK 内部入队异步发送），不阻塞流；失败仅记日志。
