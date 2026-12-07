# Delta Spec: intent-routing

## Purpose

在问答入口增加显式意图识别，将闲聊、知识库问答、MCP 工具、澄清和越界问题分流到不同链路，并保持关闭时的原有行为。

## ADDED Requirements

### Requirement: 意图分类

开启 `INTENT_ROUTING_ENABLED` 时，系统 SHALL 输出以下意图之一：`chit_chat`、`kb_question`、`tool_use`、`clarify`、`out_of_scope`。分类 MUST 先走低成本规则，再使用模型 JSON；模型超时、解析失败或置信度低于阈值时 SHALL 回退 `kb_question`。

#### Scenario: 问候被识别为闲聊

- **WHEN** 用户输入“你好”
- **THEN** 意图为 `chit_chat`，跳过检索，返回自然问候

#### Scenario: 天气问题被识别为工具意图

- **WHEN** MCP 已开启且用户询问“北京天气”
- **THEN** 意图为 `tool_use`，进入检索/工具链路

#### Scenario: 分类失败回退

- **WHEN** 分类模型超时或输出非 JSON
- **THEN** 按 `kb_question` 处理，不阻断问答

### Requirement: 图条件路由

`kb_question` SHALL 经过 `retrieve` 再回答；`tool_use` / `chit_chat` / `clarify` / `out_of_scope` SHALL 跳过检索直接回答。关闭意图识别时 SHALL 保持 `normalize → retrieve → respond`。

#### Scenario: 闲聊跳过检索

- **WHEN** 意图为 `chit_chat`
- **THEN** 不调用 retrieve 节点

### Requirement: 工具绑定边界

只有 `tool_use` 意图 SHALL 把 MCP 工具绑定给模型；`kb_question` MUST NOT 绑定工具。工具不可用时 `tool_use` SHALL 返回可读的“工具暂时不可用”，MUST NOT 回退到本地 RAG 用无关资料回答。

#### Scenario: 知识库问题不误调工具

- **WHEN** 意图为 `kb_question` 且 MCP 已开启
- **THEN** 模型不会收到工具定义，只基于检索资料回答

### Requirement: 意图可观测性

`/api/chat` SHALL 发送 `event: intent`，并在当前 span 记录 `chat.intent` 属性。

#### Scenario: SSE 意图事件

- **WHEN** 一次聊天完成意图分类
- **THEN** SSE 流中出现 `event: intent`，data 包含 `{"intent": "..."}`
