# Design: 意图识别节点

## 1. 意图定义

| intent | 含义 | 路由 |
|---|---|---|
| `chit_chat` | 问候、感谢、闲聊 | `respond`，跳过检索 |
| `kb_question` | Java/JVM/Spring/并发/性能知识库问题 | `retrieve → respond` |
| `tool_use` | 需要 MCP 工具获取实时/外部信息 | `respond`，只走工具，不回退 RAG |
| `clarify` | 问题过短/模糊，缺少关键信息 | `respond`，固定澄清文案 |
| `out_of_scope` | 明显不属于 Java 技术问答且不需要工具 | `respond`，固定边界文案 |

## 2. 分类策略

### 2.1 规则优先

- 问候/感谢正则 → `chit_chat`（置信度 1.0）
- MCP 开启且包含天气类关键词 → `tool_use`（0.9）
- 长度 ≤ 3 或命中“怎么办/帮我看看”等 → `clarify`（0.7）

规则命中直接返回，避免每个请求都调用分类模型。

### 2.2 模型兜底

分类前会通过带缓存的 `tools/list` 读取工具目录，把工具名/描述写入提示词；新增工具无需改分类代码。

`chat.ainvoke` + JSON 提示词：

```json
{"intent": "kb_question", "confidence": 0.0}
```

- 使用 `INTENT_CLASSIFY_TIMEOUT_SECONDS` 超时；
- 解析失败/超时/非法意图 → `kb_question`；
- 置信度低于 `INTENT_CONFIDENCE_THRESHOLD` → `kb_question`；
- `tool_use` 但 MCP 未开启 → `kb_question`。

## 3. 图结构

```text
START → normalize → classify
                       ├─ kb_question → retrieve → respond
                       └─ chit_chat / tool_use / clarify / out_of_scope → respond
respond → END
```

`INTENT_ROUTING_ENABLED=false` 时：

```text
START → normalize → retrieve → respond → END
```

## 4. 回答节点

- `chit_chat`：专用提示词，不带知识库上下文、不绑定工具。
- `clarify` / `out_of_scope`：固定文案，不调用模型。
- `kb_question`：原 RAG 提示词与上下文；即使 MCP 开启也不绑定工具。
- `tool_use`：不检索，只绑定 MCP 工具；工具不可用时返回“工具暂时不可用”，不会用无关知识库内容回答实时问题。

## 5. 可观测性

- `classify` 节点 update 被 `/api/chat` 转为 `event: intent`；
- 同时设置当前 span 的 `chat.intent` 属性；
- 日志记录 `intent`、`confidence` 与截断后的 query。

## 6. 配置

| 变量 | 默认值 |
|---|---|
| `INTENT_ROUTING_ENABLED` | `false` |
| `INTENT_CONFIDENCE_THRESHOLD` | `0.6` |
| `INTENT_CLASSIFY_TIMEOUT_SECONDS` | `3` |
