# Proposal: 接入 OpenTelemetry 与 Langfuse 可观测性

## Why

项目当前没有任何链路追踪:无 Langfuse 依赖与配置,`uv.lock` 中仅有的 `opentelemetry-api` 是 FastAPI/fastmcp 带入的间接依赖,没有 SDK 与 exporter,导不出任何 span。检索质量、LLM 成本与一次会话的完整行为只能靠零散的 `logging`,无法按 session 追溯与复盘。

与此同时,已安装的依赖栈(FastAPI 0.163、FastMCP 4.2 / mcp 2.3)已内置大量 OpenTelemetry 埋点,只等一个真实的 TracerProvider 即可零代码产出基础设施 span(本仓库已通过一次性实验验证);Langfuse Python SDK v5 本身以 `opentelemetry-sdk` 与 OTLP exporter 为硬依赖。接入成本低、收益直接,且原设计文档 §11 规划的 Jaeger 链路(M5)尚未实现——其中"主应用经 HTTPX 调用 MCP"的跨进程假设与现状(两个进程互不调用)不符,需要一并修正验收口径。

## What Changes

- 新增 `src/agentlab/observability/` 模块:在每个进程(主应用与 MCP)启动时装配一个全局 `TracerProvider`,挂两个 span processor——Langfuse(默认仅导 LLM 相关 span)+ OTLP/HTTP exporter(导出全部 span 到可配置后端,如 Jaeger)。
- 接入 Langfuse Python SDK v5:在 `/api/chat` 的 `graph.astream` 处挂 `CallbackHandler`,并用 `propagate_attributes` 附加 `trace_name` 与 `session_id`;经实验验证顶层 callbacks 会覆盖图节点内的裸 LLM 调用。
- 覆盖请求上下文之外的 LLM 调用:评测(judge/answers)、启动期 OCR 与查询扩展已由图内 callbacks 覆盖的部分除外,评测与解析侧用 Langfuse observation 显式包裹。
- 修正错误可见性:`/api/chat` 的 SSE `error` 分支把异常显式记录到当前 span(现状是异常被吞、HTTP 层恒为 200)。
- 启用 FastAPI 内置 telemetry(默认已开)并经环境变量自动挂 OTLP exporter;MCP 进程同样装配,FastMCP/mcp 的 `tools/call` span 与 `_meta.traceparent` 提取随之生效。
- 新增依赖:`langfuse`(必备);`opentelemetry-instrumentation-httpx`(可选,用于重排调用可见性)。
- 配置与部署:`.env.example` 增加 `LANGFUSE_*` / `OTEL_*` 段;`docker-compose.yml` 增加可选 Jaeger 服务注释样例;README 增补使用说明。
- 后端可切换:Langfuse Cloud、本地 langfuse-lite、自托管均只改三个环境变量,接入代码不变。

**不做**(明确排除):Prometheus 指标与日志信号(Langfuse 不接收,且非本次痛点);psycopg / redis instrumentation;采样与脱敏策略(仅预留配置项)。

## Capabilities

### New Capabilities

- `otel-tracing`: OTel span 管线行为——全局 TracerProvider 装配、FastAPI/FastMCP 自动 span 的产生条件、OTLP 导出配置、错误状态记录、跨进程 trace 上下文提取。
- `llm-tracing-langfuse`: LLM 观测行为——Langfuse 回调覆盖范围、trace 属性(trace_name/session_id)传播、图外 LLM 调用的观测、Langfuse 后端可切换性(Cloud / lite / 自托管)、失败不阻断业务。

### Modified Capabilities

<!-- openspec/specs/ 当前为空,无既有能力需要修改。 -->

## Impact

- **代码**:新增 `src/agentlab/observability/`;接入点:`app/main.py`、`app/mcp_server.py`、`api/chat.py`、`eval/judge.py`、`eval/answers.py`、`parsing/images.py`、`rag/rerank.py`(仅可选 httpx instrumentation)。
- **依赖**:`pyproject.toml` + `uv.lock` 新增 `langfuse`;可选新增 `opentelemetry-instrumentation-httpx`。
- **配置**:`.env.example`、`docker-compose.yml`、`README.md`。
- **外部系统**:Langfuse Cloud 免费层(或本地 langfuse-lite / 自托管);可选本地 Jaeger(OTLP/HTTP 4318)。
- **兼容性**:无对外 API 变化;`MODEL_PROVIDER=mock` 与无 Langfuse 凭据时全部观测路径静默禁用,测试与本地演示行为不变。
- **测试**:新增 span 产出断言(内存 exporter),既有 37 个测试文件不受影响。
