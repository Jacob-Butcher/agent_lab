"""OTel 管线集成：FastAPI/MCP span、SSE 错误记录与跨进程上下文续接。"""

from __future__ import annotations

from types import SimpleNamespace

import httpx
import opentelemetry.trace as otel_trace
import pytest
from fastmcp import Client
from opentelemetry import trace
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.trace import SpanKind, StatusCode
from opentelemetry.util._once import Once

import agentlab.app.main as main_module
import agentlab.app.mcp_server as mcp_module
from agentlab.app.mcp_server import McpState, build_mcp
from agentlab.app.services import Services, build_services
from agentlab.core.config import Settings
from agentlab.observability import (
    reset_observability,
    setup_observability,
    shutdown_observability,
)


def _otel_settings() -> Settings:
    return Settings(
        _env_file=None,
        model_provider="dashscope",
        dashscope_api_key="test-key",
        memory_backend="memory",
        store_backend="memory",
        ingest_on_startup=False,
        hybrid_search_enabled=False,
        rerank_enabled=False,
        query_expansion_enabled=False,
        otel_exporter_otlp_endpoint="http://collector:4318",
    )


def _reset_global_provider() -> None:
    """清空 OTel 进程级单例，仅测试使用。"""
    otel_trace._TRACER_PROVIDER = None
    otel_trace._TRACER_PROVIDER_SET_ONCE = Once()


@pytest.fixture(scope="module")
def tracing():
    reset_observability()
    _reset_global_provider()
    exporter = InMemorySpanExporter()
    settings = _otel_settings()
    provider = setup_observability(settings, exporter=exporter)
    assert provider is not None
    yield SimpleNamespace(provider=provider, exporter=exporter, settings=settings)
    shutdown_observability()
    reset_observability()
    _reset_global_provider()


@pytest.fixture(autouse=True)
def _clear_spans(tracing):
    tracing.exporter.clear()
    yield


def _server_spans(tracing, route: str):
    spans = [
        span
        for span in tracing.exporter.get_finished_spans()
        if span.kind == SpanKind.SERVER and span.attributes.get("http.route") == route
    ]
    assert spans, [span.name for span in tracing.exporter.get_finished_spans()]
    return spans


def _tool_server_spans(tracing):
    return [
        span
        for span in tracing.exporter.get_finished_spans()
        if span.kind == SpanKind.SERVER
        and span.attributes.get("mcp.method.name") == "tools/call"
    ]


def _client(app) -> httpx.AsyncClient:
    return httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    )


async def test_health_emits_server_span(tracing):
    services = await build_services(tracing.settings)
    app = main_module.create_app(settings=tracing.settings, services=services)
    try:
        async with _client(app) as client:
            response = await client.get("/health")
        assert response.status_code == 200

        tracing.provider.force_flush()
        span = _server_spans(tracing, "/health")[-1]
        assert span.attributes["http.request.method"] == "GET"
        assert span.attributes["http.response.status_code"] == 200
    finally:
        await services.close()


async def test_sse_error_records_span_error(tracing):
    services = await build_services(tracing.settings)

    async def boom(*args, **kwargs):
        raise RuntimeError("graph exploded")
        yield  # pragma: no cover

    services.graph = SimpleNamespace(astream=boom)
    app = main_module.create_app(settings=tracing.settings, services=services)
    try:
        async with _client(app) as client:
            response = await client.post(
                "/api/chat",
                json={"session_id": "session-1234", "message": "退款多久到账"},
            )
        assert response.status_code == 200
        assert "event: error" in response.text

        tracing.provider.force_flush()
        span = _server_spans(tracing, "/api/chat")[-1]
        assert span.status.status_code == StatusCode.ERROR
        assert span.attributes["error.type"] == "RuntimeError"
        assert "graph exploded" in span.attributes["error.message"]
    finally:
        await services.close()


async def test_main_lifespan_wires_observability(monkeypatch, tracing):
    events: list[str] = []
    monkeypatch.setattr(
        main_module, "setup_observability", lambda settings: events.append("setup")
    )
    monkeypatch.setattr(
        main_module, "shutdown_observability", lambda: events.append("shutdown")
    )

    services = await build_services(tracing.settings)
    app = main_module.create_app(settings=tracing.settings, services=services)
    try:
        async with app.router.lifespan_context(app):
            pass
    finally:
        await services.close()

    assert events == ["setup", "shutdown"]


async def _build_mcp(tracing) -> tuple[Services, object]:
    services = await build_services(tracing.settings)
    state = McpState(tracing.settings, services)
    await state.mark_ready()
    return services, build_mcp(tracing.settings, state)


async def test_mcp_tool_call_emits_server_span(tracing):
    services, mcp = await _build_mcp(tracing)
    try:
        async with Client(mcp) as client:
            await client.call_tool("list_documents", {})

        tracing.provider.force_flush()
        spans = _tool_server_spans(tracing)
        assert spans
        span = spans[-1]
        assert span.attributes["gen_ai.operation.name"] == "execute_tool"
        assert span.attributes["gen_ai.tool.name"] == "list_documents"
    finally:
        await services.close()


async def test_mcp_continues_traceparent(tracing):
    services, mcp = await _build_mcp(tracing)
    tracer = trace.get_tracer("otel-tracing-test")
    try:
        with tracer.start_as_current_span("upstream") as parent:
            parent_trace_id = parent.get_span_context().trace_id
            async with Client(mcp) as client:
                await client.call_tool("list_documents", {})

        tracing.provider.force_flush()
        spans = _tool_server_spans(tracing)
        assert spans
        assert spans[-1].context.trace_id == parent_trace_id
    finally:
        await services.close()


async def test_mcp_lifespan_wires_observability(monkeypatch, tracing):
    events: list[str] = []
    monkeypatch.setattr(
        mcp_module, "setup_observability", lambda settings: events.append("setup")
    )
    monkeypatch.setattr(
        mcp_module, "shutdown_observability", lambda: events.append("shutdown")
    )

    services = await build_services(tracing.settings)
    app = mcp_module.create_mcp_app(tracing.settings, services)
    try:
        async with app.router.lifespan_context(app):
            pass
    finally:
        await services.close()

    assert events == ["setup", "shutdown"]
