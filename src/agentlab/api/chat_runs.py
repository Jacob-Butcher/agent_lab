"""聊天运行注册表：按 request_id 取消正在生成的 SSE 任务。"""

import asyncio
from dataclasses import dataclass

_CANCEL_WAIT_SECONDS = 2.0


@dataclass
class ChatRun:
    task: asyncio.Task
    subject: str | None


class ChatRunRegistry:
    """保存当前活跃聊天任务；取消后等待任务释放会话锁。"""

    def __init__(self) -> None:
        self._runs: dict[str, ChatRun] = {}

    def register(self, request_id: str, task: asyncio.Task, subject: str | None) -> None:
        self._runs[request_id] = ChatRun(task=task, subject=subject)

    def unregister(self, request_id: str, task: asyncio.Task) -> None:
        run = self._runs.get(request_id)
        if run is not None and run.task is task:
            self._runs.pop(request_id, None)

    async def cancel(self, request_id: str, subject: str | None) -> bool:
        run = self._runs.get(request_id)
        if run is None:
            return False
        if run.task.done():
            self._runs.pop(request_id, None)
            return False
        if run.subject is not None and run.subject != subject:
            return False
        if run.task is asyncio.current_task():
            return False
        run.task.cancel()
        # 等任务退出 async with lock，确保紧接着的新问题可以开始。
        await asyncio.wait({run.task}, timeout=_CANCEL_WAIT_SECONDS)
        self._runs.pop(request_id, None)
        return True
