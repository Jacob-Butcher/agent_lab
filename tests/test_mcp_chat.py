"""问答节点调用 MCP 工具：工具轮次、参数与回退行为。"""

from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessageChunk, BaseMessage
from langchain_core.outputs import ChatGenerationChunk, ChatResult
from pydantic import Field

from agentlab.core.config import Settings
from agentlab.core.llm import HashEmbeddings, MockChatModel
from agentlab.core.memory import InMemorySessionMemory
from agentlab.graph.nodes import make_nodes
from agentlab.mcp import McpError
from agentlab.rag.store import InMemoryChunkStore


class FakeToolChat(BaseChatModel):
    calls: int = 0
    bound_tools: list = Field(default_factory=list)

    @property
    def _llm_type(self) -> str:
        return "fake-tool"

    def bind_tools(self, tools, **kwargs):
        self.bound_tools = tools
        return self

    def _generate(self, messages: list[BaseMessage], **kwargs) -> ChatResult:
        raise NotImplementedError

    async def _astream(self, messages: list[BaseMessage], **kwargs):
        self.calls += 1
        if self.calls == 1:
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
        for char in "北京今天大雨。":
            yield ChatGenerationChunk(message=AIMessageChunk(content=char))


class FakeMcp:
    def __init__(self, *, fail: bool = False):
        self.fail = fail
        self.calls: list[tuple[str, str, dict[str, Any]]] = []

    async def list_tools(self, token: str):
        if self.fail:
            raise McpError("gateway down")
        return [
            {
                "name": "get_weather",
                "description": "查询天气",
                "inputSchema": {
                    "type": "object",
                    "properties": {"city": {"type": "string"}},
                },
            }
        ]

    async def call_tool(self, token: str, name: str, arguments: dict[str, Any]):
        self.calls.append((token, name, arguments))
        return {"content": [{"type": "text", "text": "北京大雨"}], "isError": False}


def settings(**overrides):
    values = {
        "_env_file": None,
        "model_provider": "mock",
        "mcp_chat_enabled": True,
        "mcp_chat_tools": "get_weather",
        "mcp_max_tool_rounds": 3,
    }
    values.update(overrides)
    return Settings(**values)


def nodes(chat, mcp):
    return make_nodes(
        chat,
        HashEmbeddings(dim=16),
        InMemoryChunkStore(),
        InMemorySessionMemory(max_messages=12),
        settings(),
        mcp=mcp,
    )


async def test_respond_calls_mcp_tool_then_answers():
    chat = FakeToolChat()
    mcp = FakeMcp()
    result = await nodes(chat, mcp).respond(
        {
            "query": "北京天气",
            "session_id": "session-1234",
            "history": [],
            "context": "",
            "mcp_token": "user-token",
        }
    )

    assert "北京今天大雨" in result["answer"]
    assert chat.bound_tools[0]["function"]["name"] == "get_weather"
    assert mcp.calls == [("user-token", "get_weather", {"city": "北京"})]


async def test_respond_falls_back_when_mcp_unavailable():
    result = await nodes(MockChatModel(), FakeMcp(fail=True)).respond(
        {
            "query": "北京天气",
            "session_id": "session-1234",
            "history": [],
            "context": "",
            "mcp_token": "user-token",
        }
    )

    assert "模拟回答" in result["answer"]
