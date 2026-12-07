# Tasks: 聊天停止与取消

## 1. 后端

- [x] 1.1 新增 `ChatRunRegistry`：注册、清理、subject 校验、取消并等待
- [x] 1.2 `/api/chat` 请求体增加 `request_id`，注册/清理当前 SSE 任务
- [x] 1.3 新增 `POST /api/chat/cancel`
- [x] 1.4 取消时记录 `chat.cancelled` span 属性
- [x] 1.5 `meta` 事件返回 `request_id`

## 2. 前端

- [x] 2.1 新增停止按钮与生成中状态
- [x] 2.2 使用 `AbortController`，取消接口 + abort
- [x] 2.3 停止后保留已输出内容并显示“已停止生成”
- [x] 2.4 停止后可立即发送下一个问题

## 3. 测试与文档

- [x] 3.1 注册表与取消接口测试
- [x] 3.2 README 更新
- [x] 3.3 `uv run ruff check .` 与 `uv run pytest -q` 全绿
