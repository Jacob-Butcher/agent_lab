"""意图识别：规则兜底、模型 JSON、图分流与 SSE intent 事件。"""

from types import SimpleNamespace

import httpx
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, AIMessageChunk, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatGenerationChunk, ChatResult
from pydantic import Field

from agentlab.app.main import create_app
from agentlab.app.services import build_services
from agentlab.core.config import Settings
from agentlab.core.llm import HashEmbeddings, MockChatModel
from agentlab.core.memory import InMemorySessionMemory
from agentlab.graph.build import build_graph
from agentlab.graph.nodes import make_nodes
from agentlab.rag.store import InMemoryChunkStore


class FakeMcp:
    async def list_tools(self, token):
        return [{"name": "get_weather", "description": "天气", "inputSchema": {}}]

    async def call_tool(self, token, name, arguments):
        return {"content": [{"type": "text", "text": "晴"}], "isError": False}


class FakeIntentChat(BaseChatModel):
    seen_prompts: list[str] = Field(default_factory=list)

    @property
    def _llm_type(self) -> str:
        return "fake-intent"

    def _generate(
        self, messages: list[BaseMessage], stop=None, run_manager=None, **kwargs
    ) -> ChatResult:
        self.seen_prompts.extend(str(message.content) for message in messages)
        return ChatResult(
            generations=[
                ChatGeneration(
                    message=AIMessage(
                        content='{"intent":"out_of_scope","confidence":0.95}'
                    )
                )
            ]
        )

    async def _astream(
        self, messages: list[BaseMessage], stop=None, run_manager=None, **kwargs
    ):
        yield ChatGenerationChunk(message=AIMessageChunk(content="不在范围内。"))


class SpyRetriever:
    def __init__(self):
        self.calls: list[str] = []

    async def retrieve(self, query, *, top_k, threshold, expand_neighbors=False):
        self.calls.append(query)
        return SimpleNamespace(chunks=[], citations=[], context="")


def settings(**overrides):
    values = {
        "_env_file": None,
        "model_provider": "mock",
        "intent_routing_enabled": True,
        "mcp_chat_enabled": True,
    }
    values.update(overrides)
    return Settings(**values)


def nodes(chat, *, mcp=None, retriever=None):
    return make_nodes(
        chat,
        HashEmbeddings(dim=16),
        InMemoryChunkStore(),
        InMemorySessionMemory(max_messages=12),
        settings(),
        retriever=retriever,
        mcp=mcp,
    )


async def test_rules_route_greeting_weather_and_clarify():
    built = nodes(MockChatModel(), mcp=FakeMcp())

    assert await built.classify({"query": "你好", "history": []}) == {"intent": "chit_chat"}
    assert await built.classify({"query": "北京天气怎么样", "history": []}) == {
        "intent": "tool_use"
    }
    assert await built.classify({"query": "怎么办", "history": []}) == {"intent": "clarify"}


async def test_unparseable_model_output_falls_back_to_kb():
    built = nodes(MockChatModel(), mcp=FakeMcp())

    assert await built.classify({"query": "Spring 事务传播行为", "history": []}) == {
        "intent": "kb_question"
    }


async def test_model_json_intent_is_used():
    built = nodes(FakeIntentChat())

    assert await built.classify({"query": "今天股票怎么样", "history": []}) == {
        "intent": "out_of_scope"
    }


async def test_classifier_prompt_includes_tool_catalog():
    chat = FakeIntentChat()
    built = nodes(chat, mcp=FakeMcp())

    await built.classify({"query": "帮我看看明天出门要不要带伞", "history": []})

    assert any("get_weather" in prompt for prompt in chat.seen_prompts)


async def test_graph_skips_retrieval_for_chitchat():
    retriever = SpyRetriever()
    graph = build_graph(nodes(MockChatModel(), retriever=retriever))

    async for _ in graph.astream(
        {"query": "你好", "session_id": "session-1234"}, stream_mode=["updates"]
    ):
        pass

    assert retriever.calls == []


async def test_graph_skips_retrieval_for_tool_intent():
    retriever = SpyRetriever()
    graph = build_graph(nodes(MockChatModel(), mcp=FakeMcp(), retriever=retriever))

    async for _ in graph.astream(
        {"query": "北京天气怎么样", "session_id": "session-1234"},
        stream_mode=["updates"],
    ):
        pass

    assert retriever.calls == []


async def test_graph_retrieves_for_kb_question():
    retriever = SpyRetriever()
    graph = build_graph(nodes(MockChatModel(), retriever=retriever))

    async for _ in graph.astream(
        {"query": "Spring 事务传播行为", "session_id": "session-1234"},
        stream_mode=["updates"],
    ):
        pass

    assert retriever.calls == ["Spring 事务传播行为"]


async def test_chat_emits_intent_event():
    settings_value = settings(intent_routing_enabled=True, mcp_chat_enabled=False)
    services = await build_services(settings_value)
    app = create_app(settings=settings_value, services=services)
    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as client:
            response = await client.post(
                "/api/chat",
                json={"session_id": "session-1234", "message": "你好"},
            )
        assert "event: intent" in response.text
        assert '"intent": "chit_chat"' in response.text
    finally:
        await services.close()
