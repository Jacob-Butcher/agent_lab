"""OpenTelemetry 装配：进程级 TracerProvider、OTLP/HTTP 与 Langfuse 导出。

观测完全由配置驱动：未设置任何后端、显式禁用或 ``mock`` 模式下保持 no-op，
与接入前行为一致。FastAPI 的内置埋点会自动复用这里设置的全局 provider；
Langfuse 通过同一 provider 上的 span processor 导出 LLM trace。
"""

from __future__ import annotations

import logging
import re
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

# 导出前脱敏：JSON 中的敏感凭证字段、JWT 与 Bearer token 一律替换为占位符。
_SENSITIVE_KEY_RE = re.compile(
    r'(?i)(\\?"(?:mcp_token|access_token|refresh_token|id_token|authorization'
    r'|api_key|secret_key|password)\\?"\s*:\s*\\?")[^"\\]*(\\?")'
)
_JWT_RE = re.compile(r"\beyJ[A-Za-z0-9_-]{4,}\.[A-Za-z0-9_-]{4,}\.[A-Za-z0-9_-]{4,}\b")
_BEARER_RE = re.compile(r"(?i)\bBearer\s+[A-Za-z0-9._~+/=-]{8,}")


def mask_sensitive_text(text: str) -> str:
    """对 trace 字符串脱敏：敏感 JSON 键值、JWT 与 Bearer token。"""
    masked = _SENSITIVE_KEY_RE.sub(r"\1[REDACTED]\2", text)
    masked = _JWT_RE.sub("[REDACTED_JWT]", masked)
    return _BEARER_RE.sub("Bearer [REDACTED]", masked)


def _mask_attribute(value: Any) -> Any:
    if isinstance(value, str):
        return mask_sensitive_text(value)
    if isinstance(value, (list, tuple)) and any(isinstance(item, str) for item in value):
        masked = [
            mask_sensitive_text(item) if isinstance(item, str) else item for item in value
        ]
        return tuple(masked) if isinstance(value, tuple) else masked
    return value


def _mask_otel_spans(params: Any) -> Any:
    """Langfuse 导出阶段脱敏：扫描所有 span 字符串属性并替换敏感内容。"""
    from langfuse.types import MaskOtelSpansResult, OtelSpanPatch

    patches: dict[Any, Any] = {}
    for identifier, span in params.spans.items():
        replacements: dict[str, Any] = {}
        for key, value in span.attributes.items():
            masked = _mask_attribute(value)
            if masked != value:
                replacements[key] = masked
        if replacements:
            patches[identifier] = OtelSpanPatch(set_attributes=replacements)
    if not patches:
        return None
    return MaskOtelSpansResult(span_patches=patches)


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
        mask_otel_spans=_mask_otel_spans,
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

        class ReasoningCallbackHandler(_ReasoningCaptureMixin, CallbackHandler):
            pass

        return ReasoningCallbackHandler()
    except Exception:
        logger.warning("langfuse callback handler unavailable", exc_info=True)
        return None


# 推理模型把思考放在 reasoning_content / response_metadata / content part 中；
# LangChain 默认 CallbackHandler 只序列化 content，这里捕获后附加到 generation output。
_REASONING_KEYS = ("reasoning_content", "reasoning")


def _message_reasoning(message: Any) -> str:
    additional = getattr(message, "additional_kwargs", None) or {}
    if isinstance(additional, dict):
        for key in _REASONING_KEYS:
            value = additional.get(key)
            if value:
                return str(value)
    metadata = getattr(message, "response_metadata", None) or {}
    if isinstance(metadata, dict):
        for key in _REASONING_KEYS:
            value = metadata.get(key)
            if value:
                return str(value)
    content = getattr(message, "content", None)
    if isinstance(content, list):
        parts: list[str] = []
        for part in content:
            if isinstance(part, dict) and part.get("type") in {"reasoning", "thinking"}:
                parts.append(str(part.get("text") or part.get("reasoning") or ""))
        return "".join(parts)
    return ""


def _attach_reasoning(response: Any, captured: str) -> None:
    """把捕获到的 reasoning 写入每个 generation 消息的 additional_kwargs。"""
    for generations in getattr(response, "generations", None) or []:
        for generation in generations:
            message = getattr(generation, "message", None)
            if message is None:
                continue
            reasoning = captured or _message_reasoning(message)
            if not reasoning:
                continue
            additional = getattr(message, "additional_kwargs", None)
            if not isinstance(additional, dict):
                continue
            if any(additional.get(key) for key in _REASONING_KEYS):
                continue
            additional["reasoning_content"] = reasoning


class _ReasoningCaptureMixin:
    """为 Langfuse CallbackHandler 补充 reasoning 捕获（流式累计 + 响应元数据）。"""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._reasoning_tokens: dict[Any, list[str]] = {}

    def on_llm_new_token(
        self,
        token: str,
        *,
        run_id: Any = None,
        parent_run_id: Any = None,
        chunk: Any = None,
        **kwargs: Any,
    ) -> Any:
        if run_id is not None and chunk is not None:
            message = getattr(chunk, "message", chunk)
            text = _message_reasoning(message)
            if text:
                self._reasoning_tokens.setdefault(run_id, []).append(text)
        return super().on_llm_new_token(
            token, run_id=run_id, parent_run_id=parent_run_id, **kwargs
        )

    def on_llm_end(
        self,
        response: Any,
        *,
        run_id: Any = None,
        parent_run_id: Any = None,
        **kwargs: Any,
    ) -> Any:
        captured = ""
        if run_id is not None:
            captured = "".join(self._reasoning_tokens.pop(run_id, []))
        try:
            _attach_reasoning(response, captured)
            return super().on_llm_end(
                response, run_id=run_id, parent_run_id=parent_run_id, **kwargs
            )
        finally:
            if run_id is not None:
                self._reasoning_tokens.pop(run_id, None)

    def on_llm_error(
        self,
        error: BaseException,
        *,
        run_id: Any = None,
        parent_run_id: Any = None,
        **kwargs: Any,
    ) -> Any:
        if run_id is not None:
            self._reasoning_tokens.pop(run_id, None)
        return super().on_llm_error(
            error, run_id=run_id, parent_run_id=parent_run_id, **kwargs
        )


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
