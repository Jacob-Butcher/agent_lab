# Tasks: 接入 OpenTelemetry 与 Langfuse 可观测性

> 本次执行范围:`otel-tracing`(组 1–5)。`llm-tracing-langfuse`(组 6)保留为后续阶段,不在本轮实现。

## 1. 依赖与配置

- [x] 1.1 `pyproject.toml` 增加 `opentelemetry-sdk` 与 `opentelemetry-exporter-otlp-proto-http`;运行 `uv sync` 成功,`uv.lock` 同步更新,`python -c "import opentelemetry.sdk.trace, opentelemetry.exporter.otlp.proto.http.trace_exporter"` 通过
- [x] 1.2 `Settings` 增加 `otel_exporter_otlp_endpoint`、`otel_exporter_otlp_headers`、`otel_service_name`、`otel_sdk_disabled` 字段(默认空/关),验证 `Settings(_env_file=None, OTEL_EXPORTER_OTLP_ENDPOINT="http://x")` 能读到该值,且 `validate_runtime` 不因观测配置缺失失败
- [x] 1.3 `.env.example` 增加 OTEL 配置段(端点、服务名、headers、禁用开关),验证文件内容与 `Settings` 字段名一致

## 2. 观测装配模块

- [x] 2.1 新增 `src/agentlab/observability/` 并实现 `setup_observability(settings)`:未配置 endpoint 或 `OTEL_SDK_DISABLED=true` 时返回 `None` 且不创建 SDK 对象;已装配时幂等返回同一 provider;装配时创建单个 `TracerProvider` + `BatchSpanProcessor(OTLPSpanExporter)`,初始化异常仅记 WARNING;用单元测试断言 no-op、幂等与仅一个 processor
- [x] 2.2 实现 `shutdown_observability()`,在进程退出时 `force_flush + shutdown`;用单元测试断言二者被调用且重复调用安全
- [x] 2.3 为装配模块提供测试注入点(可传入 `InMemorySpanExporter`),用测试验证导出的 span 名称、属性与服务名正确

## 3. FastAPI 主应用接入

- [x] 3.1 `app/main.py` 的 lifespan 在构建 services 之前调用 `setup_observability`,finally 中调用 `shutdown_observability`;用内存 exporter 断言 `GET /health` 产生带 `http.route`、`http.response.status_code` 的 SERVER span
- [x] 3.2 `api/chat.py` 的 SSE `error` 分支把异常类型写入当前 span 属性并将状态置为 ERROR(SSE 事件形状不变);用测试强制图执行抛错,断言该请求 SERVER span 状态为 ERROR 且含异常类型属性

## 4. MCP 进程接入

- [x] 4.1 `app/mcp_server.py` 的 lifespan 早期装配、finally 关闭观测;用 `FastMCP Client` 调用 `tools/call`,断言导出 span 含 `mcp.method.name=tools/call`、`gen_ai.operation.name=execute_tool` 与工具名
- [x] 4.2 验证跨进程上下文续接:客户端在 `params._meta.traceparent` 注入 trace 后调用工具,断言 MCP 侧 span 的 `trace_id` 与注入值一致

## 5. 导出配置、失败隔离与文档

- [x] 5.1 测试 `OTEL_SDK_DISABLED=true` / 未配置 endpoint 时不产生导出;OTLP endpoint 不可达时业务请求照常完成、仅后台导出失败;验证现有测试全绿
- [x] 5.2 `docker-compose.yml` 增加可选 Jaeger 注释样例(OTLP/HTTP 4318),README 增补观测配置与启动说明
- [x] 5.3 运行 `uv run pytest` 与 `uv run ruff check .`,`otel-tracing` 相关测试通过且无回归

## 6. Langfuse 接入(后续阶段,不在本轮)

- [x] 6.1 引入 `langfuse>=5.3`,在共享 provider 上挂 `LangfuseSpanProcessor`(默认 LLM 过滤),凭据缺失时静默禁用
- [x] 6.2 `api/chat.py` 挂 `CallbackHandler` 并用 `propagate_attributes` 传播 `trace_name` / `session_id`;测试验证同一 session 的 trace 归组
- [x] 6.3 `eval/answers.py`、`eval/judge.py` 用显式 observation 覆盖图外 LLM 调用,验证回答与评审可区分
- [x] 6.4 增加 langfuse-lite `integration` 可选测试,验证后端可切换;补 README Langfuse 段落
