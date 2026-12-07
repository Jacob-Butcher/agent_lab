"""聊天取消：运行注册表与 /api/chat/cancel。"""

import asyncio

import httpx
import pytest

from agentlab.api.chat_runs import ChatRunRegistry
from agentlab.app.main import create_app
from agentlab.core.config import Settings


async def _sleeping_task() -> asyncio.Task:
    async def wait() -> None:
        await asyncio.sleep(30)

    return asyncio.create_task(wait())


async def _drain(task: asyncio.Task) -> None:
    with pytest.raises(asyncio.CancelledError):
        await task


async def test_registry_cancels_matching_task():
    registry = ChatRunRegistry()
    task = await _sleeping_task()
    registry.register("req-1234", task, "alice")

    assert await registry.cancel("req-1234", "alice") is True
    await _drain(task)
    assert await registry.cancel("req-1234", "alice") is False


async def test_registry_rejects_other_subject():
    registry = ChatRunRegistry()
    task = await _sleeping_task()
    registry.register("req-1234", task, "alice")

    assert await registry.cancel("req-1234", "bob") is False
    assert await registry.cancel("req-1234", "alice") is True
    await _drain(task)


async def test_registry_unregister_removes_run():
    registry = ChatRunRegistry()
    task = await _sleeping_task()
    registry.register("req-1234", task, None)
    registry.unregister("req-1234", task)

    assert await registry.cancel("req-1234", None) is False
    task.cancel()
    await _drain(task)


async def test_cancel_api_cancels_registered_task():
    app = create_app(settings=Settings(_env_file=None, model_provider="mock"))
    task = await _sleeping_task()
    app.state.chat_runs.register("req-1234", task, None)

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as client:
        response = await client.post(
            "/api/chat/cancel", json={"request_id": "req-1234"}
        )

    assert response.status_code == 200
    assert response.json() == {"status": "cancelled"}
    await _drain(task)


async def test_cancel_api_unknown_request_is_idempotent():
    app = create_app(settings=Settings(_env_file=None, model_provider="mock"))

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as client:
        response = await client.post(
            "/api/chat/cancel", json={"request_id": "req-missing"}
        )

    assert response.status_code == 200
    assert response.json() == {"status": "not_found"}


async def test_cancel_api_rejects_invalid_request_id():
    app = create_app(settings=Settings(_env_file=None, model_provider="mock"))

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as client:
        response = await client.post("/api/chat/cancel", json={"request_id": "bad"})

    assert response.status_code == 422
