# Tasks: 基于 Langfuse 的 Badcase 迭代闭环

## 1. 观测与配置扩展

- [x] 1.1 `Settings` 新增 `app_version`、`feedback_link_ttl_seconds` 并校验正数；同步 `.env.example` 与 README 配置表
- [x] 1.2 `observability.trace_attributes` 支持 `user_id` / `version` 并传给 `propagate_attributes`
- [x] 1.3 `observability.record_score()` 实现安全写入与 no-op 降级；新增 `langfuse_enabled()` 查询

## 2. trace 链接与反馈接口

- [x] 2.1 新增 `core/trace_links.py`：`TraceLinkStore` 协议、内存实现、Redis 实现（TTL、owner 哈希 key、health/close）
- [x] 2.2 `bootstrap.build_backends` 装配 `TraceLinkStore`，`Services` 暴露并在 `close()` 中关闭
- [x] 2.3 `POST /api/chat/feedback`：校验 `request_id`/`value`/`reason`/`comment`，按 owner 查 trace，写入 `user_feedback` 与 `user_feedback_reason`；观测关闭时 no-op 成功
- [x] 2.4 认证权限：`/api/chat/feedback` 纳入聊天 scope 检查
- [x] 2.5 `/api/chat` 保存 `(owner, request_id) → trace_id` 映射，并在 trace 上传播 `user_id` / `version`

## 3. 隐式确定性信号

- [x] 3.1 统计 retrieve 命中数，写入 `retrieval_empty` 评分
- [x] 3.2 跟踪 tool 事件，写入 `tool_error` 评分（仅工具被调用时）
- [x] 3.3 判定空回答/兜底文案，写入 `answer_empty` 评分
- [x] 3.4 取消分支写 `cancelled`，兜底异常写 `error` 评分

## 4. 前端反馈

- [x] 4.1 `demo/index.html` 回答完成后显示 👍/👎；点踩支持选择原因或跳过并调用 `/api/chat/feedback`

## 5. 坏例数据集与实验脚本

- [x] 5.1 `scripts/langfuse_badcase.py`：`import-sets` 将 `data/eval/sets/*.json` 映射导入 Langfuse Dataset
- [x] 5.2 `scripts/langfuse_badcase.py`：`promote-trace` 基于 trace + 人工参考答案创建 dataset item（带 `source_trace_id`）
- [x] 5.3 `scripts/run_langfuse_experiment.py`：执行 Langfuse 实验，复用检索指标与回答评审，记录配置快照

## 6. 测试与验证

- [x] 6.1 新增 `tests/test_feedback.py`：trace link store、feedback API、隐式信号、record_score 降级、scope 校验
- [x] 6.2 更新受影响的 `tests/test_langfuse_tracing.py`、`tests/test_auth_api.py` 等
- [x] 6.3 运行 `uv run ruff check .`、`uv run pytest -q` 全绿；`openspec validate add-langfuse-badcase-loop` 通过
