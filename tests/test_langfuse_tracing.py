"""Langfuse 接入：CallbackHandler 冒烟、session 归组、图外调用与调用点接线。"""

from __future__ import annotations

import asyncio
import os
from contextlib import contextmanager

import httpx
import opentelemetry.trace as otel_trace
import pytest
from fastmcp import Client
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langchain_core.messages import AIMessage
from langfuse import Langfuse
from langfuse._client.resource_manager import LangfuseResourceManager
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.util._once import Once

import agentlab.api.chat as chat_module
import agentlab.app.mcp_server as mcp_module
import agentlab.eval.judge as judge_module
import agentlab.eval.run as run_module
import agentlab.observability as obs
from agentlab.app.main import create_app
from agentlab.app.mcp_server import McpState, build_mcp
from agentlab.app.services import build_services
from agentlab.core.config import Settings
from agentlab.core.models import Retrieved
from agentlab.rag.retriever import RetrievalResult


def _settings(**kwargs) -> Settings:
    return Settings(
        _env_file=None,
        model_provider="mock",
        memory_backend="memory",
        store_backend="memory",
        ingest_on_startup=False,
        **kwargs,
    )


def _reset_global_provider() -> None:
    otel_trace._TRACER_PROVIDER = None
    otel_trace._TRACER_PROVIDER_SET_ONCE = Once()


def _drain_langfuse_instances() -> None:
    for instance in list(LangfuseResourceManager._instances.values()):
        try:
            instance.shutdown()
        except Exception:
            pass
    LangfuseResourceManager._instances.clear()


@pytest.fixture(autouse=True)
def _isolate_observability():
    obs.reset_observability()
    _reset_global_provider()
    _drain_langfuse_instances()
    yield
    obs.shutdown_observability()
    obs.reset_observability()
    _reset_global_provider()
    _drain_langfuse_instances()


def _install_langfuse(monkeypatch, exporter: InMemorySpanExporter) -> Settings:
    """用真实 Langfuse client + 内存 exporter 替换网络导出。"""

    def fake_create(settings: Settings, provider) -> Langfuse:
        return Langfuse(
            public_key=settings.langfuse_public_key,
            secret_key=settings.langfuse_secret_key,
            base_url="http://localhost:1",
            tracer_provider=provider,
            span_exporter=exporter,
        )

    monkeypatch.setattr(obs, "_create_langfuse", fake_create)
    settings = Settings(
        _env_file=None,
        model_provider="dashscope",
        dashscope_api_key="test-key",
        langfuse_public_key="pk-otel-test",
        langfuse_secret_key="sk-otel-test",
    )
    assert obs.setup_observability(settings) is not None
    return settings


async def test_callback_handler_exports_generation_and_session(monkeypatch):
    exporter = InMemorySpanExporter()
    _install_langfuse(monkeypatch, exporter)

    handler = obs.langfuse_callback()
    assert handler is not None
    model = FakeListChatModel(responses=["你好"])

    with obs.trace_attributes(
        trace_name="chat-response", session_id="session-1234", tags=["chat"]
    ):
        await model.ainvoke("hi", config={"callbacks": [handler]})

    obs._provider.force_flush()
    generation = [
        span
        for span in exporter.get_finished_spans()
        if span.attributes.get("langfuse.observation.type") == "generation"
    ]
    assert generation
    span = generation[-1]
    assert span.attributes["session.id"] == "session-1234"
    assert span.attributes["langfuse.trace.name"] == "chat-response"


async def test_observation_helper_creates_standalone_generation(monkeypatch):
    exporter = InMemorySpanExporter()
    _install_langfuse(monkeypatch, exporter)

    with obs.trace_attributes(
        trace_name="eval-answer", tags=["eval"]
    ), obs.observation(
        "eval-answer",
        model="fake-model",
        input=[{"role": "user", "content": "Q"}],
    ) as span:
        span.update(output=[{"role": "assistant", "content": "A"}])

    obs._provider.force_flush()
    spans = [span for span in exporter.get_finished_spans() if span.name == "eval-answer"]
    assert spans
    attributes = spans[-1].attributes
    assert attributes.get("langfuse.observation.type") == "generation"
    assert attributes.get("langfuse.trace.name") == "eval-answer"
    assert "Q" in attributes.get("langfuse.observation.input", "")
    assert "A" in attributes.get("langfuse.observation.output", "")


async def test_chat_passes_callback_and_session(monkeypatch):
    record: dict = {}

    @contextmanager
    def fake_trace_attributes(
        *, trace_name, session_id=None, tags=None, metadata=None
    ):
        record["trace"] = (trace_name, session_id, tags)
        yield

    class RecordingGraph:
        async def astream(self, input, stream_mode=None, config=None):
            record["config"] = config
            if False:  # pragma: no cover - 仅让方法成为异步生成器
                yield None

    monkeypatch.setattr(chat_module, "langfuse_callback", lambda: "handler")
    monkeypatch.setattr(chat_module, "trace_attributes", fake_trace_attributes)

    settings = _settings()
    services = await build_services(settings)
    services.graph = RecordingGraph()
    app = create_app(settings=settings, services=services)
    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as client:
            response = await client.post(
                "/api/chat", json={"session_id": "session-1234", "message": "hi"}
            )
        assert response.status_code == 200
        assert record["trace"] == ("chat-response", "session-1234", ["chat"])
        assert record["config"] == {
            "callbacks": ["handler"],
            "run_name": "handle-chat-message",
        }
    finally:
        await services.close()


class _FakeChat:
    model_name = "fake"

    async def ainvoke(self, messages):
        return AIMessage(content='{"correctness": 1, "faithfulness": 1}')


class _FakeKB:
    def __init__(self, rows: list[Retrieved] | None = None) -> None:
        self._rows = rows or []

    async def retrieve_full(
        self, query, top_k=None, threshold=None, *, expand_neighbors=False
    ) -> RetrievalResult:
        return RetrievalResult(chunks=list(self._rows), citations=[], context="")


class _FakeServices:
    def __init__(self) -> None:
        self.settings = _settings()
        self.chat = _FakeChat()
        self.kb = _FakeKB()


def _recording_helpers(record: list):
    @contextmanager
    def fake_trace_attributes(
        *, trace_name, session_id=None, tags=None, metadata=None
    ):
        record.append(("trace", trace_name))
        yield

    @contextmanager
    def fake_observation(
        name, *, as_type="generation", model=None, input=None, metadata=None
    ):
        record.append(("observation", name, model))
        yield None

    return fake_trace_attributes, fake_observation


async def test_run_evaluation_wraps_answer_generation(monkeypatch):
    record: list = []
    trace_attributes, observation = _recording_helpers(record)
    monkeypatch.setattr(run_module, "trace_attributes", trace_attributes)
    monkeypatch.setattr(run_module, "observation", observation)

    row = Retrieved("doc", 0, "标题", "小节", "正文", 0.9)
    services = _FakeServices()
    services.kb = _FakeKB([row])

    report = await run_module.run_evaluation(
        services,
        [
            {
                "id": "q001",
                "question": "Q",
                "type": "factual",
                "relevant": [{"doc_id": "doc"}],
                "reference_answer": "A",
            }
        ],
        use_judge=False,
    )

    assert len(report["per_question"]) == 1
    assert report["errors"] == 0
    assert ("trace", "eval-answer") in record
    assert ("observation", "eval-answer", "fake") in record


@pytest.mark.integration
async def test_langfuse_lite_receives_generation():
    """可选集成测试：对接本地 ``uvx langfuse-lite serve``，验证后端可切换。"""
    base_url = os.getenv("LANGFUSE_TEST_BASE_URL")
    if not base_url:
        pytest.skip("set LANGFUSE_TEST_BASE_URL to run against langfuse-lite")

    settings = Settings(
        _env_file=None,
        model_provider="dashscope",
        dashscope_api_key="test-key",
        langfuse_public_key=os.getenv("LANGFUSE_TEST_PUBLIC_KEY", "pk-lf-local"),
        langfuse_secret_key=os.getenv("LANGFUSE_TEST_SECRET_KEY", "sk-lf-local"),
        langfuse_base_url=base_url,
    )
    assert obs.setup_observability(settings) is not None
    try:
        handler = obs.langfuse_callback()
        assert handler is not None
        model = FakeListChatModel(responses=["你好"])

        with obs.trace_attributes(trace_name="integration-chat", session_id="lite-session"):
            with obs.observation("integration-root", as_type="span") as root:
                trace_id = root.trace_id
                await model.ainvoke("hi", config={"callbacks": [handler]})

        obs._provider.force_flush()
        client = obs._langfuse
        generation = None
        for _ in range(50):
            result = client.api.observations.get_many(trace_id=trace_id)
            generation = next(
                (item for item in result.data if item.type == "GENERATION"), None
            )
            if generation is not None:
                break
            await asyncio.sleep(0.2)

        assert generation is not None
        assert generation.session_id == "lite-session"
    finally:
        obs.shutdown_observability()
        obs.reset_observability()
        _reset_global_provider()
        _drain_langfuse_instances()


async def test_mcp_answer_wraps_observation(monkeypatch):
    record: list = []
    trace_attributes, observation = _recording_helpers(record)
    monkeypatch.setattr(mcp_module, "trace_attributes", trace_attributes)
    monkeypatch.setattr(mcp_module, "observation", observation)

    async def fake_answer(chat, question, rows, *, context=None):
        return "A"

    monkeypatch.setattr(mcp_module, "answer_question", fake_answer)

    settings = _settings()
    services = await build_services(settings)

    async def fake_retrieve(*args, **kwargs):
        return RetrievalResult(
            chunks=[Retrieved("doc", 0, "标题", "小节", "正文", 0.9)],
            citations=[],
            context="ctx",
        )

    monkeypatch.setattr(services.kb, "retrieve_full", fake_retrieve)
    state = McpState(settings, services)
    await state.mark_ready()
    mcp = build_mcp(settings, state)
    try:
        async with Client(mcp) as client:
            result = await client.call_tool("ask_knowledge_base", {"question": "Q"})
        assert result.data["answer"] == "A"
        assert ("trace", "mcp-answer") in record
        assert any(
            entry[0] == "observation" and entry[1] == "mcp-answer" for entry in record
        )
    finally:
        await services.close()


async def test_fallback_judge_wraps_judge_calls(monkeypatch):
    record: list = []
    trace_attributes, observation = _recording_helpers(record)
    monkeypatch.setattr(judge_module, "trace_attributes", trace_attributes)
    monkeypatch.setattr(judge_module, "observation", observation)
    monkeypatch.setattr("agentlab.core.llm.build_chat_model", lambda settings: _FakeChat())

    scores = await judge_module.fallback_judge(
        _settings(),
        [{"question": "Q", "reference": "A", "answer": "A", "contexts": []}],
    )

    assert scores == [{"correctness": 1.0, "faithfulness": 1.0}]
    assert ("trace", "eval-judge") in record
    assert ("observation", "eval-judge", "fake") in record
