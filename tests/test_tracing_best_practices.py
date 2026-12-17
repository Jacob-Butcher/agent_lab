"""Langfuse tracing 最佳实践：脱敏、retriever / tool observation 与 trace 元数据。"""

from __future__ import annotations

import json
from contextlib import contextmanager
from types import SimpleNamespace
from typing import Any
from uuid import uuid4

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, AIMessageChunk, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatGenerationChunk, ChatResult, LLMResult
from langfuse.types import OtelSpanIdentifier
from pydantic import Field

import agentlab.graph.nodes as nodes_module
import agentlab.observability as obs
from agentlab.core.config import Settings
from agentlab.core.llm import HashEmbeddings
from agentlab.core.memory import InMemorySessionMemory
from agentlab.core.models import Retrieved
from agentlab.graph.nodes import make_nodes
from agentlab.rag.retriever import RetrievalResult
from agentlab.rag.store import InMemoryChunkStore

JWT = "eyJhbGciOiJSUzI1NiJ9.eyJzdWIiOiJkZW1vIiwic2NvcGUiOiJ0b29scyJ9.c2lnbmF0dXJl"


def test_mask_sensitive_text_redacts_tokens_and_json_fields():
    raw = json.dumps(
        {
            "query": "退款多久到账",
            "mcp_token": JWT,
            "authorization": "Bearer abcdefghijklmnop",
        },
        ensure_ascii=False,
    )
    masked = obs.mask_sensitive_text(raw)
    assert JWT not in masked
    assert "abcdefghijklmnop" not in masked
    assert "退款多久到账" in masked
    assert "[REDACTED]" in masked

    escaped = json.dumps(json.dumps({"mcp_token": JWT}))
    assert JWT not in obs.mask_sensitive_text(escaped)
    assert obs.mask_sensitive_text("普通文本") == "普通文本"


def test_mask_otel_spans_patches_only_changed_attributes():
    identifier = OtelSpanIdentifier(trace_id="a" * 32, span_id="b" * 16)
    attributes: dict[str, Any] = {
        "langfuse.observation.input": json.dumps({"query": "q", "mcp_token": JWT}),
        "langfuse.trace.tags": ("chat", "production"),
        "clean": 42,
    }
    params = SimpleNamespace(
        spans={identifier: SimpleNamespace(attributes=attributes)}
    )
    result = obs._mask_otel_spans(params)
    assert result is not None
    patch = result.span_patches[identifier]
    patched_input = patch.set_attributes["langfuse.observation.input"]
    assert JWT not in patched_input
    assert "q" in patched_input
    assert "clean" not in patch.set_attributes
    assert "langfuse.trace.tags" not in patch.set_attributes

    clean_params = SimpleNamespace(
        spans={identifier: SimpleNamespace(attributes={"clean": "ok", "n": 1})}
    )
    assert obs._mask_otel_spans(clean_params) is None


def _settings(**overrides) -> Settings:
    values = {
        "_env_file": None,
        "model_provider": "mock",
        "memory_backend": "memory",
        "mcp_chat_enabled": True,
        "mcp_chat_tools": "get_weather",
        "mcp_max_tool_rounds": 3,
    }
    values.update(overrides)
    return Settings(**values)


def _recording_observation(records: list[dict]):
    @contextmanager
    def fake_observation(name, *, as_type="generation", model=None, input=None, metadata=None):
        record: dict[str, Any] = {
            "name": name,
            "as_type": as_type,
            "input": input,
            "metadata": metadata,
        }
        records.append(record)

        class Span:
            def update(self, **kwargs: Any) -> None:
                record["update"] = kwargs

        yield Span()

    return fake_observation


class _FakeRetriever:
    async def retrieve(self, query, top_k, threshold, *, expand_neighbors=False):
        row = Retrieved("gc-tuning", 2, "GC 调优", "第 3 页", "正文", 0.91234)
        return RetrievalResult.from_chunks([row], mode="hybrid+rerank")


async def test_retrieve_node_emits_retriever_observation(monkeypatch):
    records: list[dict] = []
    monkeypatch.setattr(nodes_module, "observation", _recording_observation(records))
    nodes = make_nodes(
        BaseChatModelMock(),
        HashEmbeddings(dim=16),
        InMemoryChunkStore(),
        InMemorySessionMemory(max_messages=4),
        _settings(),
        retriever=_FakeRetriever(),
    )
    await nodes.retrieve({"query": "G1 停顿时间"})

    assert len(records) == 1
    record = records[0]
    assert record["name"] == "retrieve-context"
    assert record["as_type"] == "retriever"
    assert record["input"] == {"query": "G1 停顿时间"}
    update = record["update"]
    assert update["output"]["mode"] == "hybrid+rerank"
    assert update["output"]["chunks"][0]["doc_id"] == "gc-tuning"
    assert update["output"]["chunks"][0]["score"] == 0.9123
    assert update["metadata"]["chunk_count"] == 1


class _ToolCallingChat(BaseChatModel):
    call_count: int = 0
    bound_tools: list = Field(default_factory=list)

    @property
    def _llm_type(self) -> str:
        return "fake-tool-chat"

    def bind_tools(self, tools, **kwargs):
        self.bound_tools = tools
        return self

    def _generate(self, messages: list[BaseMessage], **kwargs) -> ChatResult:
        raise NotImplementedError

    async def _astream(self, messages: list[BaseMessage], **kwargs):
        self.call_count += 1
        if self.call_count == 1:
            yield ChatGenerationChunk(
                message=AIMessageChunk(
                    content="",
                    tool_calls=[
                        {
                            "name": "get_weather",
                            "args": {"city": "北京"},
                            "id": "call-1",
                            "type": "tool_call",
                        }
                    ],
                )
            )
            return
        yield ChatGenerationChunk(message=AIMessageChunk(content="北京今天大雨。"))


class _FakeMcp:
    async def list_tools(self, token: str):
        return [
            {
                "name": "get_weather",
                "description": "查询天气",
                "inputSchema": {"type": "object", "properties": {"city": {"type": "string"}}},
            }
        ]

    async def call_tool(self, token: str, name: str, arguments: dict[str, Any]):
        return {"content": [{"type": "text", "text": "北京大雨"}], "isError": False}


async def test_tool_call_emits_tool_observation(monkeypatch):
    records: list[dict] = []
    monkeypatch.setattr(nodes_module, "observation", _recording_observation(records))
    nodes = make_nodes(
        _ToolCallingChat(),
        HashEmbeddings(dim=16),
        InMemoryChunkStore(),
        InMemorySessionMemory(max_messages=4),
        _settings(),
        mcp=_FakeMcp(),
    )
    result = await nodes.respond(
        {
            "query": "北京天气",
            "session_id": "session-1234",
            "history": [],
            "context": "",
            "mcp_token": "user-token",
        }
    )
    assert "北京今天大雨" in result["answer"]
    tool_records = [item for item in records if item["as_type"] == "tool"]
    assert len(tool_records) == 1
    tool_record = tool_records[0]
    assert tool_record["name"] == "call-tool"
    assert tool_record["input"] == {
        "tool": "get_weather",
        "arguments": {"city": "北京"},
    }
    assert tool_record["update"]["output"] == "北京大雨"
    assert tool_record["update"]["metadata"]["isError"] is False


class BaseChatModelMock(BaseChatModel):
    @property
    def _llm_type(self) -> str:
        return "unused"

    def _generate(self, messages: list[BaseMessage], **kwargs) -> ChatResult:
        raise NotImplementedError


def test_create_langfuse_passes_masking_hook(monkeypatch):
    captured: dict[str, Any] = {}

    class FakeLangfuse:
        def __init__(self, **kwargs: Any) -> None:
            captured.update(kwargs)

    monkeypatch.setattr("langfuse.Langfuse", FakeLangfuse)
    settings = _settings(
        model_provider="dashscope",
        dashscope_api_key="test-key",
        langfuse_public_key="pk-lf-test",
        langfuse_secret_key="sk-lf-test",
    )
    obs._create_langfuse(settings, object())
    assert captured["mask_otel_spans"] is obs._mask_otel_spans


def test_reasoning_capture_mixin_attaches_stream_and_response_reasoning():
    class DummyBase:
        def __init__(self) -> None:
            self.ended = False

        def on_llm_new_token(self, token, *, run_id=None, parent_run_id=None, **kwargs):
            return None

        def on_llm_end(self, response, *, run_id=None, parent_run_id=None, **kwargs):
            self.ended = True

        def on_llm_error(self, error, *, run_id=None, parent_run_id=None, **kwargs):
            return None

    class Handler(obs._ReasoningCaptureMixin, DummyBase):
        pass

    handler = Handler()
    run_id = uuid4()
    chunk = SimpleNamespace(
        message=SimpleNamespace(
            additional_kwargs={},
            response_metadata={"reasoning_content": "第一段思考"},
        )
    )
    handler.on_llm_new_token("", run_id=run_id, chunk=chunk)
    streamed = AIMessage(content="回答")
    response = LLMResult(generations=[[ChatGeneration(message=streamed)]])
    handler.on_llm_end(response, run_id=run_id)
    assert streamed.additional_kwargs["reasoning_content"] == "第一段思考"
    assert handler.ended is True

    non_streamed = AIMessage(
        content="回答", response_metadata={"reasoning_content": "非流式思考"}
    )
    response2 = LLMResult(generations=[[ChatGeneration(message=non_streamed)]])
    handler.on_llm_end(response2, run_id=uuid4())
    assert non_streamed.additional_kwargs["reasoning_content"] == "非流式思考"
