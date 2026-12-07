"""观测装配单元测试：no-op、幂等、关闭、地址与头部解析。"""

import pytest
from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

import agentlab.observability as obs
from agentlab.core.config import Settings


def _settings(**kwargs) -> Settings:
    return Settings(
        _env_file=None,
        model_provider="dashscope",
        dashscope_api_key="test-key",
        **kwargs,
    )


@pytest.fixture(autouse=True)
def _reset_module_state():
    obs.reset_observability()
    yield
    obs.reset_observability()


def test_traces_endpoint_normalization():
    assert obs._traces_endpoint("") == ""
    assert obs._traces_endpoint("http://collector:4318/") == (
        "http://collector:4318/v1/traces"
    )
    assert obs._traces_endpoint("http://collector:4318/v1/traces") == (
        "http://collector:4318/v1/traces"
    )


def test_headers_parsing():
    assert obs._parse_headers("") is None
    assert obs._parse_headers("x-honeycomb-team=abc, X-Env = prod") == {
        "x-honeycomb-team": "abc",
        "X-Env": "prod",
    }
    assert obs._parse_headers("malformed") is None


def test_noop_without_endpoint(monkeypatch):
    calls = []
    monkeypatch.setattr(obs.trace, "set_tracer_provider", calls.append)
    assert obs.setup_observability(_settings()) is None
    assert calls == []


def test_noop_when_sdk_disabled(monkeypatch):
    calls = []
    monkeypatch.setattr(obs.trace, "set_tracer_provider", calls.append)
    settings = _settings(
        otel_exporter_otlp_endpoint="http://collector:4318",
        otel_sdk_disabled=True,
    )
    assert obs.setup_observability(settings) is None
    assert calls == []


def test_noop_in_mock_mode(monkeypatch):
    calls = []
    monkeypatch.setattr(obs.trace, "set_tracer_provider", calls.append)
    settings = Settings(
        _env_file=None,
        model_provider="mock",
        otel_exporter_otlp_endpoint="http://collector:4318",
        langfuse_public_key="pk-test",
        langfuse_secret_key="sk-test",
    )
    assert obs.setup_observability(settings) is None
    assert calls == []


def test_langfuse_not_created_without_credentials(monkeypatch):
    calls = []
    monkeypatch.setattr(obs.trace, "set_tracer_provider", calls.append)
    settings = _settings(otel_exporter_otlp_endpoint="http://collector:4318")

    provider = obs.setup_observability(settings, exporter=InMemorySpanExporter())

    assert provider is not None
    assert obs._langfuse is None
    assert calls == [provider]


def test_langfuse_helpers_noop_when_disabled():
    assert obs.langfuse_callback() is None
    with obs.trace_attributes(trace_name="chat", session_id="session-1234"):
        pass
    with obs.observation("eval-answer") as span:
        assert span is None


def test_setup_is_idempotent_with_single_processor(monkeypatch):
    calls = []
    monkeypatch.setattr(obs.trace, "set_tracer_provider", calls.append)
    settings = _settings(otel_exporter_otlp_endpoint="http://collector:4318")

    first = obs.setup_observability(settings, exporter=InMemorySpanExporter())
    second = obs.setup_observability(settings, exporter=InMemorySpanExporter())

    assert first is not None
    assert first is second
    assert calls == [first]
    assert len(first._active_span_processor._span_processors) == 1


def test_shutdown_flushes_and_is_idempotent(monkeypatch):
    class FakeProvider:
        def __init__(self) -> None:
            self.flushed = 0
            self.shut = 0

        def force_flush(self) -> None:
            self.flushed += 1

        def shutdown(self) -> None:
            self.shut += 1

    fake = FakeProvider()
    monkeypatch.setattr(obs, "_provider", fake)

    obs.shutdown_observability()
    obs.shutdown_observability()

    assert fake.flushed == 1
    assert fake.shut == 1
    assert obs._provider is None


def test_export_failure_does_not_raise():
    provider = TracerProvider()
    provider.add_span_processor(
        BatchSpanProcessor(
            OTLPSpanExporter(endpoint="http://127.0.0.1:9/v1/traces", timeout=0.1)
        )
    )
    with provider.get_tracer("test").start_as_current_span("unreachable-export"):
        pass
    # 导出失败只能留在后台日志里，不能向调用方抛出。
    provider.force_flush(timeout_millis=500)
    provider.shutdown()
