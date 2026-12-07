# Delta Spec: otel-tracing

## Purpose

为两个进程(主应用与 MCP)提供统一的 OpenTelemetry span 管线:HTTP 请求、工具调用与异常在不改动业务代码的情况下自动产出 span,并可经 OTLP 导出到任意兼容后端。观测未配置或不可用时系统行为与现状完全一致。

## ADDED Requirements

### Requirement: 全局 TracerProvider 装配

每个进程(主应用、MCP)启动时 SHALL 装配至多一个 SDK TracerProvider 并为其注册 span processor;重复初始化 MUST NOT 产生重复的 processor 或重复导出。当未配置任何观测后端时,进程 SHALL 以 OTel API 的 no-op 模式运行。

#### Scenario: 未配置时静默禁用

- **WHEN** 未设置任何 OTEL/LANGFUSE 环境变量启动应用与 MCP 进程
- **THEN** 两个进程正常启动,不产生任何导出请求或日志噪声,接口响应与接入前一致

#### Scenario: 配置后单例装配

- **WHEN** 配置了 OTLP endpoint 并启动任一进程,随后再触发一次装配逻辑(如测试中重复调用)
- **THEN** 该进程内仅存在一个生效的 provider 装配结果,同一 span 不会被导出两次

### Requirement: HTTP 请求自动 span

配置生效后,每个入站 HTTP 请求 SHALL 产生一个 SERVER span(含 `http.route`、`http.response.status_code`),并 SHALL 包含依赖解析、端点执行、响应序列化的内部子 span。SSE 流式响应的 SERVER span SHALL 持续到流结束(覆盖完整生成过程)。

#### Scenario: 聊天请求的 span 结构

- **WHEN** 客户端发起 `POST /api/chat` 并等待 SSE 流结束
- **THEN** 导出的 span 中存在名为该路由的 SERVER 根 span 与至少一个端点执行子 span,根 span 的时间跨度不早于流式 token 的产生区间

### Requirement: 错误状态记录

处理请求时的未捕获异常 SHALL 记录到当前请求 span 的错误状态。`/api/chat` 的 SSE `error` 兜底分支虽然保持 HTTP 200,SHALL 将异常类型与摘要写入当前请求 span 的错误状态与属性,使基础设施侧可以按错误过滤。

#### Scenario: SSE 错误分支可观测

- **WHEN** 图执行抛出异常并被 SSE `error` 分支兜底
- **THEN** 该请求的 SERVER span 状态为 ERROR,属性中可区分异常类型;Langfuse trace 中对应 observation 的 level 为 ERROR

### Requirement: MCP 工具调用 span 与上下文续接

MCP 进程 SHALL 为每个入站 JSON-RPC 方法产生 SERVER span;对 `tools/call` SHALL 包含工具名与操作类型属性。当请求 `params._meta` 携带 W3C `traceparent` 时,MCP 进程 MUST 续接调用方 trace(子 span 的 trace_id 与之一致)。

#### Scenario: 工具调用 span 属性

- **WHEN** MCP 客户端调用 `tools/call` 执行任一知识库工具
- **THEN** 导出 span 含 `mcp.method.name=tools/call`、工具名与 `gen_ai.operation.name=execute_tool` 属性

#### Scenario: 外部客户端传播 trace 上下文

- **WHEN** 客户端在 `params._meta.traceparent` 注入其 trace 上下文后调用 MCP 工具
- **THEN** 该次调用在 MCP 进程产生的 span 与客户端 trace_id 相同,形成跨进程同一链路

### Requirement: OTLP 导出配置

span 导出 SHALL 通过标准 `OTEL_EXPORTER_OTLP_ENDPOINT` 等环境变量配置,SHALL 支持 OTLP/HTTP;`OTEL_SDK_DISABLED=true` 或未配置 endpoint 时 MUST 禁用导出且不影响应用。导出 MUST 为后台异步,单次导出失败或超时 MUST NOT 阻塞业务请求。

#### Scenario: 导出开关

- **WHEN** 设置 `OTEL_EXPORTER_OTLP_ENDPOINT` 指向可用后端并运行一轮对话
- **THEN** 该请求产生的 span(含 MCP 进程外的 HTTP span)出现在该后端

#### Scenario: 导出失败不阻塞

- **WHEN** OTLP endpoint 不可达(连接拒绝或超时)
- **THEN** 业务请求照常完成,导出失败仅记录在应用日志中
