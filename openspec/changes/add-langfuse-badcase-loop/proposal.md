# Proposal: 基于 Langfuse 的 Badcase 迭代闭环

## Why

项目已经接入 Langfuse trace（`chat-response` / `eval-answer` / `eval-judge`），也已有一套本地 evalseed + RAGAS 评测体系，但线上对话质量信号没有回流：用户不满意无法定位到具体 trace，坏例不能沉淀成可回归的数据集，prompt/检索/切块/知识库的每次修改缺少固定的坏例回归门禁。需要一个从「信号采集 → 人工分诊 → 坏例数据集 → 离线实验回归 → 修复关闭」的闭环。

## What Changes

- 观测补齐：trace 携带 `user_id` 与 `app_version`；新增 `observability.record_score()` 安全写 Langfuse score（未启用/失败时 no-op）。
- 线上信号采集：
  - 新增 `POST /api/chat/feedback`（👍/👎 + 可选原因），按 `request_id` 服务端映射到 Langfuse trace 并写入 `user_feedback` / `user_feedback_reason` score；
  - 新增 `request_id → trace_id` 短期映射存储（Redis / 内存双实现，按 owner 隔离，TTL 可配）；
  - `/api/chat` 结束时记录确定性信号 score：`answer_empty`、`retrieval_empty`、`tool_error`、`cancelled`、`error`。
- 前端：回答气泡下提供 👍/👎 与点踩原因选择。
- 坏例数据：脚本把现有 `data/eval/sets/*.json` 导入 Langfuse Dataset，并支持把单条 trace 人工确认后提升为 dataset item（带 `source_trace_id`）。
- 离线回归：脚本基于 Langfuse Dataset 运行 `run_experiment`，复用现有检索指标（recall@k / MRR / nDCG / negative_fp）与 RAGAS/规则评审，记录配置快照用于对比。
- 配置与文档：`Settings` 新增 `app_version`、`feedback_link_ttl_seconds`；同步 `.env.example` 与 README。

**不做**：Langfuse 托管在线 evaluator 与 Annotation Queue 的自动创建（在 Langfuse UI/CLI 中按需配置）；多轮坏例回放；引用点击评分；前端管理页坏例管理界面。

## Impact

- 代码：`observability/`、`api/chat.py`、`security/service.py`、`app/bootstrap.py`、`app/services.py`、`core/config.py`、新增 `core/trace_links.py`、`demo/index.html`、`scripts/`。
- 对外 API：新增 `POST /api/chat/feedback`；既有 SSE 事件形状不变。
- 兼容性：未配置 Langfuse 凭据或 `MODEL_PROVIDER=mock` 时所有 score/反馈路径 no-op，不影响业务与现有测试。
