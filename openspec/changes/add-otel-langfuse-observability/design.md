# Design: 接入 OpenTelemetry 与 Langfuse 可观测性

## Context

当前状态与探索结论(详见会话探索记录与一次性实验):

- **免费埋点已内置但未接通**:FastAPI 0.163 内置 `fastapi/telemetry`(SERVER span + endpoint/依赖/序列化子 span + 指标 + 异常日志,支持环境变量自动挂 OTLP exporter);FastMCP 4.2 / mcp 2.3 为每个 JSON-RPC 方法产出 SERVER span(含 `gen_ai.*` 属性)并从 `params._meta.traceparent` 提取上下文。三者默认走 no-op,只等真实 TracerProvider。实验 2/3 已在本机验证 span 产出与 traceparent 续接。
- **LLM 层无 OTel**:langchain-core 1.8.5、langchain-openai、openai SDK、psycopg、httpx 均无 OTel 钩子;LangChain/LangGraph 的标准观测通道是 callbacks。实验 1 验证:`graph.astream(config={"callbacks":[...]})` 会传播到图节点内的裸 `chat.astream()/ainvoke()`,一处挂 handler 即覆盖 respond 与查询扩展。
- **Langfuse SDK v5**(5.3.0)以 `opentelemetry-sdk`、`opentelemetry-exporter-otlp-proto-http` 为硬依赖;`LangfuseSpanProcessor` 默认仅导出 LLM 相关 span;到达 Langfuse 的每个 span 均为计费 observation;Langfuse 只接收 trace 信号(不收指标/日志)。
- **现状代码事实**:全部外部 I/O 调用点已盘点(见 proposal);`chat.py` SSE `error` 分支吞掉异常(HTTP 恒 200);主应用与 MCP 进程互不调用,原设计 §11 的"主应用 HTTPX 调 MCP"假设不成立。

## Goals / Non-Goals

**Goals:**

- 两个进程各装配一个全局 TracerProvider,挂两个 span processor:Langfuse(LLM 视角)+ OTLP/HTTP(基础设施视角)
- 聊天、评测两条 LLM 路径在 Langfuse 中可按 session/名称追溯
- 未配置任何后端时零行为差异(no-op),配置只经环境变量
- 观测层任何失败不冒泡到业务响应

**Non-Goals:**

- Prometheus 指标与 OTel 日志信号(Langfuse 不接收;留待后续 change)
- psycopg / redis instrumentation;采样、脱敏策略(仅预留 SDK 回调位)
- 将 Langfuse 或 Jaeger 作为 compose 默认服务(仅注释样例)
- 修改 SSE 事件协议或对外 API 形状

## Decisions

### D1:单 provider + 双 span processor(而非隔离 provider 或双 provider)

在一个全局 `TracerProvider` 上同时挂 `LangfuseSpanProcessor`(默认 LLM 过滤)与 `BatchSpanProcessor(OTLPSpanExporter)`(全量)。

- 备选"Langfuse 隔离 provider":SDK 文档明确该模式存在孤儿 span 问题(HTTP 父 span 在另一个 provider),且父 span 过滤会破坏层级。
- 备选"只装 Langfuse SDK":丢失 FastAPI/FastMCP 基础设施 span,违背"全链路"目标。
- Langfuse 侧保持默认过滤,避免 HTTP/DB span 变成计费 observation;Jaeger 侧全量。

### D2:Langfuse 集成用官方 CallbackHandler + `propagate_attributes`,不引第三方自动埋点

在 `chat.py` 的 `astream` 处:

```python
with propagate_attributes(
    trace_name="chat-response", session_id=body.session_id, tags=["chat"]
):
    with observation("chat-response", as_type="span", input=[user_message]) as root:
        graph.astream(
            ...,
            config={"callbacks": [CallbackHandler()], "run_name": "handle-chat-message"},
        )
        root.update(output=[assistant_message])
```

- 备选 OpenLLMetry/OpenLIT 自动埋点:额外重依赖,且对 langchain-core 1.x 的适配需验证;官方 handler 路径零适配成本,实验 1 已验证传播语义。
- `CallbackHandler()` 在 `propagate_attributes` 上下文内创建,自动继承 trace 上下文(官方 LangGraph cookbook 模式)。
- 按 Langfuse best practices 补充:根 observation 显式设置用户消息/助手回答作为 trace I/O,`run_name` 命名 LangGraph 根链;trace 携带 `chat` 标签与 environment;评测与 MCP 的图外调用同样设置 I/O。

### D3:基础设施 span 全部依赖内置 telemetry,零 instrumentation 包

FastAPI、FastMCP/mcp 的 span 由内置模块产出;应用只负责"装配 provider + 允许环境变量自动挂 exporter"。

- FastAPI 走其内置 `FASTAPI_OTEL_AUTO_CONFIGURE=true` 路径在 lifespan 中自动配置;`telemetry` 构造参数保持默认。
  - 实现修正:provider 与 OTLP exporter 由 `observability` 模块统一装配(FastAPI 仅复用全局 provider),并显式传入 `telemetry={"auto_configure": False}`,避免环境变量再次注册 processor 造成重复导出。
- 重排是唯一绕过 LangChain 的独立 HTTP 出口([rag/rerank.py](../../../src/agentlab/rag/rerank.py)),装 `opentelemetry-instrumentation-httpx` 一行 instrument 即可,列为可选任务;若跳过,重排在 Langfuse 无观测、在 Jaeger 有 `fastapi.endpoint` 之下的间接可见性。

### D4:错误可见性——手动记录,不改协议

在 `chat.py` SSE `error` 分支,通过 `trace.get_current_span()` 将异常类型/摘要写入属性并置 ERROR 状态。SSE 事件形状不变,客户端无感。

### D5:装配模块幂等、进程级单例、默认关闭

新增 `src/agentlab/observability/`:

- `setup_observability(settings)`:进程内幂等(模块级标志位);`mock` 模式或未配置任何后端时直接返回 no-op,不创建 SDK 对象。
- 装配顺序:在 `create_app`/`create_mcp_app` 的 lifespan 早期、services 装配之前调用。
- 进程退出时 `force_flush + shutdown`(复用 SDK atexit,长驻进程在 lifespan finally 中显式调用)。
- `Settings` 新增 `langfuse_*`、`otel_*` 字段,全部默认空/关;`validate_runtime` 不因观测配置缺失而失败。

### D6:评测与启动期路径的观测方式

- 评测回答与评审(`eval/answers.py`、`eval/judge.py`):用 `@observe()` 装饰或 `start_as_current_observation` 包裹,独立成 trace,trace_name 区分 `eval-answer` / `eval-judge`。
- 启动期 OCR([parsing/images.py](../../../src/agentlab/parsing/images.py))与入库嵌入:跟随同一开关,默认 no-op;入库属于批量行为,不做细粒度 span(仅 HTTP instrumentation 层面自然可见,若装了 httpx)。

### D7:测试策略——OTel 侧用内存 exporter 断言,Langfuse 侧不做服务端依赖

- 单元/集成测试用 `InMemorySpanExporter` 替换 OTLP processor,断言 span 名称、属性与父子关系(实验 2/3 的脚本可直接改造成 fixture)。
- Langfuse 集成路径(回调覆盖、session 归组)以 `integration` marker 的可选测试对接本地 langfuse-lite(`uvx langfuse-lite serve`),CI 不依赖外网。
- 回归保障:未配置时全部测试与现状一致。

### D8:依赖引入

- `langfuse`(>=5.3,硬依赖:otel-sdk 1.45+ 与项目锁定的 otel-api 1.45.2 对齐,无版本冲突);需 Python>=3.11,项目为 3.12;需 `langchain-core>=1`,项目 1.8.5。
- 可选:`opentelemetry-instrumentation-httpx`(wrapt-based,与现有栈无冲突)。
- uv.lock 体积预计增长约 15–20 包(otel-sdk/exporter 族),可接受。

## Risks / Trade-offs

- **SDK v5 CallbackHandler 与 langchain-core 1.8.5 的实际兼容性**——官方文档明确支持(要求 core>=1),但实验只验证了回调传播机制、未实测 v5 handler 本体 → 任务清单第一项即做最小冒烟(vendor 安装、mock 模式跑通),失败则降级为纯 OTel 方案(LangChain 调用用 `@observe` 手动包裹),不影响 specs 行为。
- **asyncio 下的上下文传播**(LangGraph astream + SSE)——OTel context 为 contextvars 实现,asyncio 原生支持;实验 1 已在 astream 路径验证回调传播,apply 时补一条带真实流式调用的验证。
- **免费层额度与计费**——到达 Langfuse 的每个 span 为计费 observation;保持默认 LLM 过滤,预计每轮对话 5–10 observation,Hobby 层 50k/月足够演示。
- **数据出境**——trace 含 prompt、检索上下文与回答;当前语料为生成式 Java 文档,可接受;切自托管/lite 只改三个环境变量(见 spec 后端可切换要求)。
- **BatchSpanProcessor 的进程退出丢数据**——短命进程(评测 CLI 类脚本)需显式 flush;长驻服务在 lifespan finally 调用 shutdown。
- **观测配置错误掩盖业务错误**——所有观测初始化包 try/except,失败仅记 WARNING 日志。

## Migration Plan

1. 合入 `observability/` 模块与 OTel 管线(env 全默认关,行为零变化)→ 2. Langfuse 接入(chat + eval 覆盖)→ 3. 文档、compose 注释样例与集成测试。
回滚:观测层完全由环境变量驱动,任何阶段把变量清空即回到现状;单 PR 粒度可整体 revert,无数据迁移。

## Open Questions

- DashScope 兼容接口对 chat 响应是否返回 `usage` 字段——决定 Langfuse 中 token 用量/成本是否可直接呈现;不阻塞结构与任务拆分,apply 阶段实测即可。
- Jaeger 是否需要一条 `docker-compose.jaeger.yml` 而非注释样例——纯文档形态选择,任务清单中二选一。
