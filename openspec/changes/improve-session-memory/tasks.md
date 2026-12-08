# Tasks: 会话记忆归属隔离与滚动摘要

## 1. 记忆后端

- [x] 1.1 `SessionMemory` 增加 owner 参数、`load_all`、`get_summary`、`apply_summary`
- [x] 1.2 Redis 键加入 owner 哈希，摘要与消息同 TTL
- [x] 1.3 进程内后端实现相同的归属与摘要语义
- [x] 1.4 `build_backends` 传入 `MEMORY_RETAIN_MESSAGES`

## 2. 对话图

- [x] 2.1 `AgentState` 增加 `owner` 与 `summary`
- [x] 2.2 `normalize` 读取归属记忆并触发滚动摘要
- [x] 2.3 `respond` 将摘要注入 Prompt，并按 owner 写回记忆

## 3. API 与前端

- [x] 3.1 `/api/chat` 从 Principal 推导 owner，锁按 owner+session
- [x] 3.2 历史接口按 owner 读取
- [x] 3.3 前端初始化/重新登录后加载并渲染历史

## 4. 配置、测试与文档

- [x] 4.1 新增摘要与保留量配置并校验
- [x] 4.2 单测覆盖归属隔离、摘要触发/失败、历史接口
- [x] 4.3 README 与 `.env.example` 更新
- [x] 4.4 `uv run ruff check .`、`uv run pytest -q`、`openspec validate improve-session-memory`
