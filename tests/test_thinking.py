"""思考过程：LangGraph custom 事件、SSE thinking 与 reasoning。"""

from types import SimpleNamespace

import httpx
from langchain_core.messages import AIMessageChunk

from agentlab.api.chat import _reasoning_text
from agentlab.app.main import create_app
from agentlab.app.services import build_services
from agentlab.core.config import Settings
from agentlab.core.llm import HashEmbeddings, MockChatModel
from agentlab.core.memory import InMemorySessionMemory
from agentlab.graph.build import build_graph
from agentlab.graph.nodes import make_nodes
from agentlab.rag.store import InMemoryChunkStore


def _nodes(settings):
    return make_nodes(
        MockChatModel(),
        HashEmbeddings(dim=16),
        InMemoryChunkStore(),
        InMemorySessionMemory(max_messages=12),
        settings,
    )


async def test_graph_emits_thinking_events():
    settings = Settings(_env_file=None, model_provider="mock", intent_routing_enabled=True)
    graph = build_graph(_nodes(settings))

    events = []
    async for mode, payload in graph.astream(
        {"query": "Spring 事务传播行为", "session_id": "session-1234"},
        stream_mode=["custom"],
    ):
        if mode == "custom":
            events.append(payload)

    assert any(e.get("stage") == "intent" for e in events)
    assert any(
        e.get("stage") == "retrieval" and e.get("status") == "started" for e in events
    )
    assert any(e.get("stage") == "generation" for e in events)


async def test_reasoning_text_supports_additional_kwargs():
    chunk = AIMessageChunk(content="", additional_kwargs={"reasoning_content": "先思考"})

    assert _reasoning_text(chunk) == "先思考"


class ReasoningGraph:
    async def astream(self, *args, **kwargs):
        yield (
            "messages",
            (
                AIMessageChunk(
                    content="", additional_kwargs={"reasoning_content": "先思考"}
                ),
                {"langgraph_node": "respond"},
            ),
        )
        yield (
            "messages",
            (AIMessageChunk(content="答案"), {"langgraph_node": "respond"}),
        )
        yield ("updates", {"respond": {"answer": "答案"}})


async def test_chat_emits_thinking_and_reasoning_events():
    settings = Settings(
        _env_file=None,
        model_provider="mock",
        show_thinking=True,
        show_model_reasoning=True,
    )
    services = SimpleNamespace(settings=settings, graph=ReasoningGraph())
    app = create_app(settings=settings, services=services)

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as client:
        response = await client.post(
            "/api/chat",
            json={"session_id": "session-1234", "message": "你好"},
        )

    assert "event: reasoning" in response.text
    assert "先思考" in response.text
    assert "event: token" in response.text


async def test_chat_emits_thinking_from_real_graph():
    settings = Settings(_env_file=None, model_provider="mock", show_thinking=True)
    services = await build_services(settings)
    app = create_app(settings=settings, services=services)
    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as client:
            response = await client.post(
                "/api/chat",
                json={"session_id": "session-1234", "message": "Spring 事务传播行为"},
            )
        assert "event: thinking" in response.text
        assert '"stage": "generation"' in response.text
    finally:
        await services.close()
