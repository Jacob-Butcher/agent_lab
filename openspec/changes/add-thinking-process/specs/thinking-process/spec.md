# Delta Spec: thinking-process

## Purpose

在不暴露系统提示词和敏感数据的前提下，向用户展示问答的执行阶段，并在模型支持时可选展示 reasoning_content。

## ADDED Requirements

### Requirement: 执行阶段事件

开启 `SHOW_THINKING` 时，聊天 SHALL 通过 SSE 发送 `event: thinking`，至少覆盖意图、检索、工具调用和生成阶段。工具参数与结果 SHALL 截断，MUST NOT 包含 Authorization/token。

#### Scenario: 知识库问答

- **WHEN** 用户提出知识库问题
- **THEN** SSE 依次出现 intent、retrieval started/done、generation 事件

#### Scenario: 工具调用

- **WHEN** 意图为 tool_use 且模型调用 MCP 工具
- **THEN** SSE 出现 tool_call 和 tool_result（或 tool_error）事件

### Requirement: 模型推理可选展示

`SHOW_MODEL_REASONING=true` 且模型返回 reasoning 内容时，系统 SHALL 发送 `event: reasoning`。默认 MUST NOT 发送原始 CoT。

#### Scenario: 默认关闭

- **WHEN** 未设置 `SHOW_MODEL_REASONING`
- **THEN** 即使模型返回 reasoning_content，也不发送 reasoning 事件

### Requirement: 前端展示

前端 SHALL 在回答气泡中展示可折叠思考过程；生成中展开，结束或停止后折叠；模型推理 SHALL 与执行阶段分开显示。

#### Scenario: 面板折叠

- **WHEN** 回答完成
- **THEN** 思考过程面板折叠，用户可手动展开查看步骤
