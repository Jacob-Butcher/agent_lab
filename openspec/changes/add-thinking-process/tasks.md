# Tasks: 思考过程展示

## 1. 后端

- [x] 1.1 节点通过 `get_stream_writer()` 发送 intent/retrieval/tools/generation 事件
- [x] 1.2 `/api/chat` 支持 `custom` 流并转成 `event: thinking`
- [x] 1.3 提取 reasoning_content 并发送 `event: reasoning`
- [x] 1.4 配置 `SHOW_THINKING` / `SHOW_MODEL_REASONING` / `THINKING_MAX_CHARS`

## 2. 前端

- [x] 2.1 回答气泡增加可折叠“思考过程”
- [x] 2.2 模型推理单独折叠，默认关闭
- [x] 2.3 生成中展开、结束/停止后折叠

## 3. 测试与文档

- [x] 3.1 custom 事件与 SSE thinking/reasoning 测试
- [x] 3.2 README / `.env.example` / compose 更新
- [x] 3.3 `uv run ruff check .` 与 `uv run pytest -q` 全绿
