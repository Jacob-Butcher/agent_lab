"""Badcase 闭环基础：trace 链接存储、反馈接口、隐式信号与 score 写入。"""

from __future__ import annotations

import asyncio
from contextlib import contextmanager
from types import SimpleNamespace

import fakeredis.aioredis
import httpx
import pytest

import agentlab.api.chat as chat_module
import agentlab.observability as obs
from agentlab.app.main import create_app
from agentlab.app.services import build_services
from agentlab.core.config import Settings
from agentlab.core.trace_links import InMemoryTraceLinkStore, RedisTraceLinkStore


def _settings(**overrides) -> Settings:
    values = {
        "_env_file": None,
        "model_provider": "mock",
        "memory_backend": "memory",
        "store_backend": "memory",
        "ingest_on_startup": False,
        "hybrid_search_enabled": False,
        "rerank_enabled": False,
        "query_expansion_enabled": False,
        "auth_enabled": False,
    }
    values.update(overrides)
    return Settings(**values)


async def _make_app(settings: Settings | None = None):
    settings = settings or _settings()
    services = await build_services(settings)
    app = create_app(settings=settings, services=services)
    return app, services


def _client(app) -> httpx.AsyncClient:
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test")


# ---- trace link store ----


async def test_in_memory_trace_links_owner_isolation_and_eviction():
    store = InMemoryTraceLinkStore(max_entries=2)
    await store.put("alice", "req-12345678", "trace-a")
    assert await store.get("alice", "req-12345678") == "trace-a"
    assert await store.get("bob", "req-12345678") is None

    await store.put("alice", "req-b", "trace-b")
    await store.put("alice", "req-c", "trace-c")
    assert await store.get("alice", "req-12345678") is None
    assert await store.get("alice", "req-c") == "trace-c"
    assert await store.health() is True
    await store.close()


async def test_redis_trace_links_roundtrip_with_ttl():
    redis = fakeredis.aioredis.FakeRedis(decode_responses=True)
    try:
        store = RedisTraceLinkStore(redis, ttl_seconds=600)
        await store.put("alice", "req-12345678", "trace-a")
        assert await store.get("alice", "req-12345678") == "trace-a"
        assert await store.get("bob", "req-12345678") is None
        keys = await redis.keys("feedback:*")
        assert len(keys) == 1
        ttl = await redis.ttl(keys[0])
        assert 0 < ttl <= 600
        assert await store.health() is True
    finally:
        await redis.aclose()


# ---- observability.record_score ----


async def test_record_score_forwards_and_swallows_failures(monkeypatch):
    calls: list[dict] = []

    class RecordingClient:
        def create_score(self, **kwargs):
            calls.append(kwargs)

    class FailingClient:
        def create_score(self, **kwargs):
            raise RuntimeError("langfuse down")

    monkeypatch.setattr(obs, "_langfuse", RecordingClient())
    assert obs.langfuse_enabled() is True
    assert (
        obs.record_score(
            "user_feedback", 1, trace_id="trace-1", data_type="BOOLEAN", comment="ok"
        )
        is True
    )
    assert calls == [
        {
            "trace_id": "trace-1",
            "name": "user_feedback",
            "value": 1,
            "data_type": "BOOLEAN",
            "comment": "ok",
            "metadata": None,
        }
    ]

    monkeypatch.setattr(obs, "_langfuse", FailingClient())
    assert obs.record_score("user_feedback", 0, trace_id="trace-1") is False

    monkeypatch.setattr(obs, "_langfuse", None)
    assert obs.langfuse_enabled() is False
    assert obs.record_score("user_feedback", 0, trace_id="trace-1") is False


# ---- /api/chat/feedback ----


async def test_feedback_records_scores_for_mapped_trace(monkeypatch):
    app, services = await _make_app()
    calls: list[tuple] = []

    def fake_record_score(name, value, **kwargs):
        calls.append((name, value, kwargs))
        return True

    monkeypatch.setattr(chat_module, "record_score", fake_record_score)
    try:
        await services.trace_links.put("anonymous", "req-12345678", "trace-xyz")
        async with _client(app) as client:
            response = await client.post(
                "/api/chat/feedback",
                json={
                    "request_id": "req-12345678",
                    "value": 0,
                    "reason": "wrong_answer",
                    "comment": "  答错了  ",
                },
            )
        assert response.status_code == 200
        assert response.json() == {"status": "recorded"}
        assert calls[0][0] == "user_feedback"
        assert calls[0][1] == 0.0
        assert calls[0][2]["trace_id"] == "trace-xyz"
        assert calls[0][2]["data_type"] == "BOOLEAN"
        assert calls[0][2]["comment"] == "答错了"
        assert calls[1][0] == "user_feedback_reason"
        assert calls[1][1] == "wrong_answer"
        assert calls[1][2]["data_type"] == "CATEGORICAL"
    finally:
        await services.close()


async def test_feedback_is_noop_when_langfuse_disabled():
    app, services = await _make_app()
    try:
        async with _client(app) as client:
            response = await client.post(
                "/api/chat/feedback", json={"request_id": "req-12345678", "value": 1}
            )
        assert response.status_code == 200
        assert response.json() == {"status": "ignored"}
    finally:
        await services.close()


async def test_feedback_rejects_missing_or_foreign_mapping(monkeypatch):
    app, services = await _make_app()
    monkeypatch.setattr(chat_module, "langfuse_enabled", lambda: True)
    try:
        await services.trace_links.put("alice", "req-12345678", "trace-xyz")
        async with _client(app) as client:
            foreign = await client.post(
                "/api/chat/feedback", json={"request_id": "req-12345678", "value": 0}
            )
            missing = await client.post(
                "/api/chat/feedback", json={"request_id": "req-unknown1", "value": 0}
            )
        assert foreign.status_code == 404
        assert missing.status_code == 404
    finally:
        await services.close()


async def test_feedback_rejects_invalid_payload():
    app, services = await _make_app()
    try:
        async with _client(app) as client:
            bad_value = await client.post(
                "/api/chat/feedback", json={"request_id": "req-12345678", "value": 2}
            )
            bad_reason = await client.post(
                "/api/chat/feedback",
                json={"request_id": "req-12345678", "value": 0, "reason": "meh"},
            )
            bad_id = await client.post(
                "/api/chat/feedback", json={"request_id": "bad", "value": 0}
            )
        assert bad_value.status_code == 422
        assert bad_reason.status_code == 422
        assert bad_id.status_code == 422
    finally:
        await services.close()


# ---- /api/chat implicit signals ----


class _FakeGraph:
    def __init__(self, events, *, error: Exception | None = None) -> None:
        self.events = events
        self.error = error

    async def astream(self, *args, **kwargs):
        if self.error is not None:
            raise self.error
        for event in self.events:
            yield event


@contextmanager
def _fake_observation(*args, **kwargs):
    yield SimpleNamespace(trace_id="trace-chat-1", update=lambda **kw: None)


@contextmanager
def _fake_trace_attributes(*args, **kwargs):
    yield


def _patch_chat_observability(monkeypatch, calls: list[tuple]):
    def fake_record_score(name, value, **kwargs):
        calls.append((name, value, kwargs))
        return True

    monkeypatch.setattr(chat_module, "observation", _fake_observation)
    monkeypatch.setattr(chat_module, "trace_attributes", _fake_trace_attributes)
    monkeypatch.setattr(chat_module, "record_score", fake_record_score)


async def test_chat_records_empty_signals_and_trace_link(monkeypatch):
    app, services = await _make_app()
    calls: list[tuple] = []
    _patch_chat_observability(monkeypatch, calls)
    services.graph = _FakeGraph(
        [
            ("updates", {"retrieve": {"retrieved": [], "citations": [], "context": ""}}),
            ("updates", {"respond": {"answer": "知识库暂未收录相关内容"}}),
        ]
    )
    try:
        async with _client(app) as client:
            response = await client.post(
                "/api/chat",
                json={
                    "session_id": "session-1234",
                    "message": "一个知识库问题",
                    "request_id": "req-12345678",
                },
            )
        assert response.status_code == 200
        assert await services.trace_links.get("anonymous", "req-12345678") == "trace-chat-1"
        scores = {name: value for name, value, _ in calls}
        assert scores["answer_empty"] == 1.0
        assert scores["retrieval_empty"] == 1.0
        assert "tool_error" not in scores
    finally:
        await services.close()


async def test_chat_records_positive_signals(monkeypatch):
    app, services = await _make_app()
    calls: list[tuple] = []
    _patch_chat_observability(monkeypatch, calls)
    services.graph = _FakeGraph(
        [
            (
                "updates",
                {"retrieve": {"retrieved": [{"doc_id": "d", "chunk_index": 0}]}},
            ),
            ("updates", {"respond": {"answer": "这是有依据的回答。"}}),
        ]
    )
    try:
        async with _client(app) as client:
            response = await client.post(
                "/api/chat", json={"session_id": "session-1234", "message": "问题"}
            )
        assert response.status_code == 200
        scores = {name: value for name, value, _ in calls}
        assert scores["answer_empty"] == 0.0
        assert scores["retrieval_empty"] == 0.0
        assert "tool_error" not in scores
    finally:
        await services.close()


async def test_chat_records_tool_error_signal(monkeypatch):
    app, services = await _make_app()
    calls: list[tuple] = []
    _patch_chat_observability(monkeypatch, calls)
    services.graph = _FakeGraph(
        [
            ("custom", {"stage": "tool_call", "tool": "weather", "arguments": "{}"}),
            ("custom", {"stage": "tool_error", "tool": "weather", "error": "boom"}),
            ("updates", {"respond": {"answer": "工具暂时不可用，请稍后再试。"}}),
        ]
    )
    try:
        async with _client(app) as client:
            response = await client.post(
                "/api/chat", json={"session_id": "session-1234", "message": "天气"}
            )
        assert response.status_code == 200
        scores = {name: value for name, value, _ in calls}
        assert scores["tool_error"] == 1.0
        assert "retrieval_empty" not in scores
    finally:
        await services.close()


async def test_chat_records_cancelled_signal(monkeypatch):
    app, services = await _make_app()
    calls: list[tuple] = []
    _patch_chat_observability(monkeypatch, calls)
    services.graph = _FakeGraph([], error=asyncio.CancelledError())
    try:
        async with _client(app) as client:
            response = await client.post(
                "/api/chat", json={"session_id": "session-1234", "message": "问题"}
            )
        assert response.status_code == 200
        assert "event: stopped" in response.text
        scores = {name: value for name, value, _ in calls}
        assert scores["cancelled"] == 1.0
    finally:
        await services.close()


async def test_chat_records_error_signal(monkeypatch):
    app, services = await _make_app()
    calls: list[tuple] = []
    _patch_chat_observability(monkeypatch, calls)
    services.graph = _FakeGraph([], error=RuntimeError("boom"))
    try:
        async with _client(app) as client:
            response = await client.post(
                "/api/chat", json={"session_id": "session-1234", "message": "问题"}
            )
        assert response.status_code == 200
        assert "event: error" in response.text
        scores = {name: value for name, value, _ in calls}
        assert scores["error"] == 1.0
    finally:
        await services.close()


@pytest.mark.parametrize(
    ("answer", "expected"),
    [
        ("", True),
        ("   ", True),
        ("知识库暂未收录相关内容", True),
        ("抱歉，本次未能生成有效回答，请稍后重试或联系人工客服。", True),
        ("正常回答", False),
    ],
)
def test_is_empty_answer(answer, expected):
    assert chat_module._is_empty_answer(answer) is expected
