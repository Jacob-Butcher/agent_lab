# Delta Spec: llm-tracing-langfuse

## Purpose

让一次会话的 LLM 行为(生成、检索触发的辅助调用、token 用量、错误)以 Langfuse trace 形式可追溯,并保证 Langfuse 不可用、凭据缺失或后端不可达时业务完全不受影响。接入代码与 Langfuse 后端形态(Cloud / 本地 lite / 自托管)无关。

## ADDED Requirements

### Requirement: 聊天对话的 trace 覆盖

`/api/chat` 的每轮对话 SHALL 产生一条 Langfuse trace,覆盖图内全部 LLM 调用:回答生成与查询扩展。trace 中每个 LLM 调用 MUST 呈现为 generation observation(含模型名;token 用量在提供商返回时可用)。

#### Scenario: 一轮对话一条完整 trace

- **WHEN** 开启查询扩展且使用真实模型的会话发送一条消息
- **THEN** Langfuse 中出现一条新 trace,内含回答生成的 generation 与查询扩展的 generation,均位于同一 trace_id 下

### Requirement: Trace 属性传播

聊天 trace SHALL 携带 `trace_name` 与 `session_id` 属性;同一 `session_id` 的多轮对话 MUST 归组到同一 Langfuse session,可按 session 检索全部轮次。

#### Scenario: 会话归组

- **WHEN** 同一 session 连续发送两条消息
- **THEN** Langfuse 中产生两条 trace,均归属同一 session,trace_name 一致可过滤

### Requirement: 图外 LLM 调用观测

不在聊天请求上下文内的 LLM 调用(评测回答生成、评测评审)SHALL 在 Langfuse 中以显式 observation 呈现,与聊天 trace 相互独立。启动期入库与 OCR 的批量处理 SHALL 受同一开关控制,关闭观测时不执行任何导出。

#### Scenario: 评测调用可见

- **WHEN** 运行一轮评测任务(含回答生成与评审)
- **THEN** Langfuse 中出现对应的 observation,能区分回答与评审两类调用

### Requirement: 观测失败不阻断业务

Langfuse 凭据缺失、后端不可达或 SDK 内部异常时,业务行为 MUST 不受影响:响应内容、时延与错误码不变;观测层异常 SHALL 仅写应用日志,SHALL NOT 冒泡为用户可见错误。未配置凭据时 SHALL 不初始化 Langfuse 客户端,`mock` 模式下整条观测路径保持 no-op。

#### Scenario: 凭据缺失降级

- **WHEN** 未设置 LANGFUSE 凭据但设置了 OTLP endpoint 启动应用并对话
- **THEN** OTLP span 正常导出,无 Langfuse trace 产生,对话响应正常

#### Scenario: 后端不可达不阻塞

- **WHEN** Langfuse base URL 指向不可达地址并发起聊天
- **THEN** SSE 流正常完成,导出在后台重试或丢弃,不产生用户可见延迟或错误

### Requirement: 后端可切换

通过 `LANGFUSE_BASE_URL`、`LANGFUSE_PUBLIC_KEY`、`LANGFUSE_SECRET_KEY` 三个环境变量 SHALL 支持指向 Langfuse Cloud、本地 langfuse-lite 或自托管实例,且 MUST NOT 需要修改接入代码。

#### Scenario: 指向本地 lite 同样产出 trace

- **WHEN** 凭据与 base URL 指向本地 langfuse-lite 并发送一条聊天消息
- **THEN** lite 的本地存储中出现结构相同的 trace(同一接入代码路径)
