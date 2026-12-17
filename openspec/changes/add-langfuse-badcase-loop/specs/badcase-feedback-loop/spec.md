# Delta Spec: badcase-feedback-loop

## Purpose

为应用提供 Langfuse 驱动的 Badcase 迭代闭环所需的基础能力：线上反馈与隐式信号采集、trace 关联、坏例数据集导入与离线实验回归。所有能力在 Langfuse 未配置时 MUST 保持 no-op。

## ADDED Requirements

### Requirement: 反馈关联与评分

系统 SHALL 在 `/api/chat` 每次请求产生 Langfuse trace 时，按 `(owner, request_id)` 保存 `trace_id` 映射；映射 SHALL 在 Redis（生产）或进程内存（测试/本地）中可用，并按 `owner` 隔离。系统 SHALL 提供 `POST /api/chat/feedback` 接收 `request_id`、`value`（0/1）与可选 `reason` / `comment`，校验归属后向对应 trace 写入 `user_feedback`（BOOLEAN）评分，提供原因时同时写入 `user_feedback_reason`（CATEGORICAL）评分。观测未启用时反馈接口 SHALL 返回成功且不产生外部请求。

#### Scenario: 用户点踩写入 trace 评分

- **WHEN** 一次 `/api/chat` 完成且已写入 `(owner, request_id) → trace_id`，用户调用 `POST /api/chat/feedback` 提交 `value=0`、`reason=wrong_answer`
- **THEN** 对应 trace 收到 `user_feedback=0` 与 `user_feedback_reason=wrong_answer` 两条评分

#### Scenario: 反馈归属校验

- **WHEN** 认证开启且请求者 subject 与映射中的 owner 不一致
- **THEN** 接口 MUST NOT 写入评分，并返回未找到/不可用响应

#### Scenario: 观测未配置时为 no-op

- **WHEN** 未配置 Langfuse 凭据或 `MODEL_PROVIDER=mock`
- **THEN** 聊天与反馈接口行为不受影响，不写入任何 score、不产生网络请求

### Requirement: trace 归属与版本属性

Langfuse trace SHALL 携带 `user_id`（认证 subject 或 `anonymous`）与 `version`（配置的 `APP_VERSION`，为空时不附加）。这些属性 MUST 通过现有 trace 上下文传播，不改变业务数据流。

#### Scenario: 对话 trace 带 user_id 与版本

- **WHEN** 配置 Langfuse 且 `APP_VERSION=1.2.3` 时发起一轮 `/api/chat`
- **THEN** 该 trace 下导出的 span 携带 `user_id` 与 `version` 属性

### Requirement: 确定性隐式信号评分

`/api/chat` 结束时系统 SHALL 向当前 trace 写入确定性 BOOLEAN 评分：`answer_empty`（空回答或兜底/未收录文案）、`retrieval_empty`（执行了检索但命中 0 条）、`tool_error`（工具调用失败，出现工具使用时）、`cancelled`（用户取消）、`error`（SSE 兜底异常）。观测未启用或写入失败时 MUST 静默忽略。

#### Scenario: 检索为空与空回答

- **WHEN** 知识库问题走完 `retrieve` 节点但命中 0 条，且回答为未收录文案
- **THEN** trace 收到 `retrieval_empty=1` 与 `answer_empty=1`

#### Scenario: 取消与异常

- **WHEN** 用户在生成中取消或图执行抛出异常
- **THEN** trace 分别收到 `cancelled=1` 或 `error=1` 评分

### Requirement: 坏例数据集与离线实验脚本

系统 SHALL 提供脚本将现有 `data/eval/sets/*.json` 导入 Langfuse Dataset，并支持将单条 trace（附人工确认的参考答案）提升为 dataset item（记录 `source_trace_id`）。脚本 SHALL 基于 Langfuse Dataset 运行实验，复用检索指标（recall@1/3/5、MRR、nDCG、negative_fp）与回答评审（RAGAS / 规则检查），并在实验 metadata 记录配置快照以便对比。

#### Scenario: 导入评测集

- **WHEN** 运行导入脚本并指定本地评测集名称
- **THEN** Langfuse Dataset 中出现对应 item，`input.question`、`expected_output.reference_answer`、`expected_output.relevant_pages` 与 metadata 正确映射

#### Scenario: 配置快照可对比

- **WHEN** 使用不同检索参数运行两次实验
- **THEN** 两次 experiment metadata 包含各自的 top_k / threshold / 模型 / chunker 版本等配置，可用于对比指标
