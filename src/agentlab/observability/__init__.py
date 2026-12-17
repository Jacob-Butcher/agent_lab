"""OpenTelemetry 装配：进程级 TracerProvider、OTLP/HTTP 与 Langfuse 导出。

观测完全由配置驱动：未设置任何后端、显式禁用或 ``mock`` 模式下保持 no-op，
与接入前行为一致。FastAPI 的内置埋点会自动复用这里设置的全局 provider；
Langfuse 通过同一 provider 上的 span processor 导出 LLM trace。
"""

from __future__ import annotations

import logging
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from typing import Any

from opentelemetry import trace
from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor, SpanExporter

from agentlab.core.config import Settings

logger = logging.getLogger(__name__)

_provider: TracerProvider | None = None
_langfuse: Any | None = None
_disabled = False


def _traces_endpoint(base: str) -> str:
    """按 OTLP/HTTP 约定补全 ``/v1/traces``；已是完整地址时原样返回。"""
    endpoint = base.strip().rstrip("/")
    if not endpoint or endpoint.endswith("/v1/traces"):
        return endpoint
    return f"{endpoint}/v1/traces"


def _parse_headers(raw: str) -> dict[str, str] | None:
    """解析 ``key=value,key2=value2`` 形式的 OTLP 认证头。"""
    headers: dict[str, str] = {}
    for item in raw.split(","):
        key, sep, value = item.partition("=")
        if sep and key.strip():
            headers[key.strip()] = value.strip()
    return headers or None


def _otlp_configured(settings: Settings) -> bool:
    return bool(settings.otel_exporter_otlp_endpoint.strip())


def _langfuse_configured(settings: Settings) -> bool:
    return bool(settings.langfuse_public_key.strip() and settings.langfuse_secret_key.strip())


def _create_langfuse(settings: Settings, provider: TracerProvider) -> Any:
    """创建 Langfuse client，并把 span processor 挂到共享 provider 上。"""
    from langfuse import Langfuse

    return Langfuse(
        public_key=settings.langfuse_public_key,
        secret_key=settings.langfuse_secret_key,
        base_url=settings.langfuse_base_url,
        environment=settings.langfuse_tracing_environment,
        tracer_provider=provider,
    )


def setup_observability(
    settings: Settings,
    *,
    exporter: SpanExporter | None = None,
) -> TracerProvider | None:
    """装配进程级 TracerProvider，返回 provider；no-op 时返回 ``None``。

    幂等：同一进程重复调用返回既有 provider，不会重复注册 processor。
    ``exporter`` 仅用于测试注入（如 ``InMemorySpanExporter``）。
    """
    global _provider, _langfuse, _disabled

    if _provider is not None:
        return _provider
    if _disabled:
        return None
    if settings.otel_sdk_disabled or settings.is_mock:
        _disabled = True
        return None

    otlp = exporter is not None or _otlp_configured(settings)
    langfuse_configured = _langfuse_configured(settings)
    if not otlp and not langfuse_configured:
        _disabled = True
        return None

    try:
        provider = TracerProvider(
            resource=Resource.create({"service.name": settings.otel_service_name})
        )
        if otlp:
            if exporter is None:
                exporter = OTLPSpanExporter(
                    endpoint=_traces_endpoint(settings.otel_exporter_otlp_endpoint),
                    headers=_parse_headers(settings.otel_exporter_otlp_headers),
                )
            provider.add_span_processor(BatchSpanProcessor(exporter))

        client = None
        if langfuse_configured:
            try:
                client = _create_langfuse(settings, provider)
            except Exception:
                # Langfuse 失败不能连带关闭已配置的 OTLP 导出。
                logger.warning("langfuse setup failed, LLM tracing disabled", exc_info=True)

        trace.set_tracer_provider(provider)
        _provider = provider
        _langfuse = client
        return provider
    except Exception:
        # 观测层任何失败都不能影响业务启动。
        logger.warning("observability setup failed, tracing disabled", exc_info=True)
        _disabled = True
        return None


def shutdown_observability() -> None:
    """刷新并关闭当前 provider；未装配或重复调用均安全。"""
    global _provider, _langfuse, _disabled

    client, _langfuse = _langfuse, None
    provider, _provider = _provider, None
    if client is None and provider is None:
        return
    _disabled = True
    if client is not None:
        try:
            client.shutdown()
        except Exception:
            logger.warning("langfuse shutdown failed", exc_info=True)
    if provider is not None:
        try:
            provider.force_flush()
            provider.shutdown()
        except Exception:
            logger.warning("observability shutdown failed", exc_info=True)


def reset_observability() -> None:
    """重置进程级状态（仅供测试使用，不关闭既有 provider）。"""
    global _provider, _langfuse, _disabled
    _provider = None
    _langfuse = None
    _disabled = False


def langfuse_enabled() -> bool:
    """Langfuse 是否已启用（用于反馈接口区分 no-op 与映射缺失）。"""
    return _langfuse is not None


def record_score(
    name: str,
    value: float | str,
    *,
    trace_id: str | None = None,
    data_type: str | None = None,
    comment: str | None = None,
    metadata: dict[str, Any] | None = None,
) -> bool:
    """向指定 trace 写入 Langfuse 评分；未启用或失败返回 False，不影响业务。"""
    client = _langfuse
    if client is None or not trace_id:
        return False
    try:
        client.create_score(
            trace_id=trace_id,
            name=name,
            value=value,
            data_type=data_type,
            comment=comment,
            metadata=metadata,
        )
    except Exception:
        logger.warning("langfuse score failed: %s", name, exc_info=True)
        return False
    return True


def langfuse_callback() -> Any | None:
    """返回 LangChain CallbackHandler；Langfuse 未启用时返回 ``None``。"""
    if _langfuse is None:
        return None
    try:
        from langfuse.langchain import CallbackHandler

        return CallbackHandler()
    except Exception:
        logger.warning("langfuse callback handler unavailable", exc_info=True)
        return None


@contextmanager
def trace_attributes(
    *,
    trace_name: str,
    session_id: str | None = None,
    user_id: str | None = None,
    version: str | None = None,
    tags: list[str] | None = None,
    metadata: dict[str, Any] | None = None,
) -> Iterator[None]:
    """为当前 trace 附加 name / session / user / version / tags / metadata。"""
    if _langfuse is None:
        yield
        return
    try:
        from langfuse import propagate_attributes
    except Exception:
        logger.warning("langfuse propagate_attributes unavailable", exc_info=True)
        yield
        return
    with ExitStack() as stack:
        try:
            stack.enter_context(
                propagate_attributes(
                    trace_name=trace_name,
                    session_id=session_id,
                    user_id=user_id,
                    version=version,
                    tags=tags,
                    metadata=metadata,
                )
            )
        except Exception:
            # 观测层失败降级为 no-op，业务继续执行。
            logger.warning("langfuse trace attributes failed", exc_info=True)
        yield


@contextmanager
def observation(
    name: str,
    *,
    as_type: str = "generation",
    model: str | None = None,
    input: Any = None,
    metadata: Any = None,
) -> Iterator[Any]:
    """创建显式 Langfuse observation；未启用或失败时产出 ``None``。"""
    client = _langfuse
    if client is None:
        yield None
        return
    with ExitStack() as stack:
        try:
            span = stack.enter_context(
                client.start_as_current_observation(
                    as_type=as_type,
                    name=name,
                    model=model,
                    input=input,
                    metadata=metadata,
                )
            )
        except Exception:
            logger.warning("langfuse observation failed", exc_info=True)
            yield None
            return
        yield span
