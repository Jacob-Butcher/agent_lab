# Proposal: 在问答中展示思考过程

## Why

当前聊天只展示 token 回答和引用，用户看不到意图判断、检索、工具调用等执行阶段；模型若支持 `reasoning_content`，也没有展示入口。需要在不依赖模型 CoT 的前提下提供可折叠的“思考过程”。

## What Changes

- 后端节点通过 LangGraph `get_stream_writer()` 发送自定义事件：
  - 意图识别开始/结果；
  - 检索开始/命中数量；
  - 工具可用、工具调用参数、工具结果/错误；
  - 开始生成。
- `/api/chat` 增加 `custom` 流处理，转成 `event: thinking`。
- 可选读取模型 `additional_kwargs.reasoning_content` / `response_metadata` / reasoning content blocks，发送 `event: reasoning`。
- 前端每条回答增加可折叠“思考过程”面板；模型推理单独折叠，默认关闭。
- 配置：`SHOW_THINKING`、`SHOW_MODEL_REASONING`、`THINKING_MAX_CHARS`。
- 文档与测试更新。

**不做**：默认暴露原始 chain-of-thought；不在思考面板中展示 token、内部 URL 或系统提示词。

## Capabilities

### New Capabilities

- `thinking-process`：执行阶段事件、可选模型推理、前端折叠展示与隐私控制。

## Impact

- **代码**：`graph/nodes.py`、`api/chat.py`、`core/config.py`、`demo/index.html`。
- **配置**：`.env.example`、`docker-compose.auth.yml`、README。
- **兼容性**：不开启时无额外事件；前端忽略未知事件的行为保持。
- **测试**：custom 事件、SSE thinking/reasoning、reasoning 提取。
