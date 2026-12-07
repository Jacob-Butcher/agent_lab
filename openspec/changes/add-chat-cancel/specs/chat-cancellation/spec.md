# Delta Spec: chat-cancellation

## Purpose

允许用户停止正在生成的聊天回答，并在同一会话中立即提出下一个问题。

## ADDED Requirements

### Requirement: 运行任务注册

`/api/chat` SHALL 为每次请求注册当前 SSE 任务，键为客户端提供的 `request_id`；任务结束、异常或取消时 SHALL 清理注册表。认证开启时 SHALL 记录并校验调用方 subject。

#### Scenario: 任务注册与清理

- **WHEN** 一次聊天开始并结束
- **THEN** 注册表在生成期间包含该 request_id，结束后不再包含

### Requirement: 取消接口

系统 SHALL 提供 `POST /api/chat/cancel`，接收 `request_id`。找到任务后 SHALL 调用 `task.cancel()`，并 SHALL 等待至多 2 秒让任务释放会话锁。未知或已完成请求 SHALL 返回 `not_found`。

#### Scenario: 取消活跃生成

- **WHEN** 生成中调用取消接口
- **THEN** 任务收到 `CancelledError`，会话锁释放，接口返回 `cancelled`

#### Scenario: 幂等取消

- **WHEN** 对不存在的 request_id 调用取消
- **THEN** 返回 200 + `not_found`，不报错

### Requirement: 前端停止

前端 SHALL 在生成中显示停止按钮；点击后 SHALL 调用取消接口并 abort 当前 fetch。停止后 SHALL 保留已输出内容并显示“已停止生成”，同时恢复输入。

#### Scenario: 停止后继续提问

- **WHEN** 用户停止当前回答后立即发送新问题
- **THEN** 旧任务不再输出，新问题在同一 session_id 下开始生成

### Requirement: 取消语义

取消 SHALL NOT 回滚已执行的有副作用工具调用。被取消的一轮默认 SHALL NOT 写入会话记忆。

#### Scenario: 取消不写入记忆

- **WHEN** 生成中途取消
- **THEN** 该轮问题和半截回答不出现在下一轮历史中
