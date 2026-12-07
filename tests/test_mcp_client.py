"""MCP 客户端：JSON/SSE、session 头、token 透传与失效重试。"""

import json

import httpx
import pytest

from agentlab.mcp import McpClient, McpError


class FakeMcpServer:
    def __init__(self, *, sse_tool_call=False, expire_list_once=False):
        self.sse_tool_call = sse_tool_call
        self.expire_list_once = expire_list_once
        self.initialize_count = 0
        self.expired = False
        self.requests: list[dict] = []

    def handler(self, request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content)
        self.requests.append(
            {"payload": payload, "headers": dict(request.headers)}
        )
        method = payload.get("method")
        if method == "initialize":
            self.initialize_count += 1
            return httpx.Response(
                200,
                json={
                    "jsonrpc": "2.0",
                    "id": payload["id"],
                    "result": {"protocolVersion": "2025-11-25", "capabilities": {}},
                },
                headers={"Mcp-Session-Id": f"s{self.initialize_count}"},
            )
        if method == "notifications/initialized":
            return httpx.Response(202)
        if method == "tools/list":
            if self.expire_list_once and not self.expired:
                self.expired = True
                return httpx.Response(404)
            return httpx.Response(
                200,
                json={
                    "jsonrpc": "2.0",
                    "id": payload["id"],
                    "result": {"tools": [{"name": "get_weather"}]},
                },
            )
        if method == "tools/call":
            result = {
                "content": [{"type": "text", "text": "北京大雨"}],
                "isError": False,
            }
            if self.sse_tool_call:
                data = json.dumps({"jsonrpc": "2.0", "id": payload["id"], "result": result})
                body = f"event: message\ndata: {data}\n\n"
                return httpx.Response(
                    200,
                    content=body.encode(),
                    headers={"content-type": "text/event-stream"},
                )
            return httpx.Response(
                200,
                json={"jsonrpc": "2.0", "id": payload["id"], "result": result},
            )
        return httpx.Response(400)


def client(server: FakeMcpServer) -> McpClient:
    return McpClient(
        "http://mcp.test/mcp",
        transport=httpx.MockTransport(server.handler),
    )


async def test_initializes_once_and_lists_tools():
    server = FakeMcpServer()
    mcp = client(server)

    tools = await mcp.list_tools("user-token")
    await mcp.list_tools("user-token")

    assert tools == [{"name": "get_weather"}]
    assert server.initialize_count == 1
    first = server.requests[0]
    assert first["headers"]["authorization"] == "Bearer user-token"
    # tools/list 请求必须携带 initialize 返回的 session
    list_request = [r for r in server.requests if r["payload"]["method"] == "tools/list"][0]
    assert list_request["headers"]["mcp-session-id"] == "s1"


async def test_calls_tool_with_json_response():
    mcp = client(FakeMcpServer())

    result = await mcp.call_tool("token", "get_weather", {"city": "北京"})

    assert result["isError"] is False
    assert result["content"][0]["text"] == "北京大雨"


async def test_calls_tool_with_sse_response():
    mcp = client(FakeMcpServer(sse_tool_call=True))

    result = await mcp.call_tool("token", "get_weather", {"city": "北京"})

    assert result["content"][0]["text"] == "北京大雨"


async def test_reinitializes_when_session_expires():
    server = FakeMcpServer(expire_list_once=True)
    mcp = client(server)

    tools = await mcp.list_tools("token")

    assert tools == [{"name": "get_weather"}]
    assert server.initialize_count == 2


async def test_json_rpc_error_becomes_mcp_error():
    def handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content)
        if payload["method"] == "initialize":
            return httpx.Response(
                200,
                json={"jsonrpc": "2.0", "id": payload["id"], "result": {}},
                headers={"Mcp-Session-Id": "s1"},
            )
        if payload["method"] == "notifications/initialized":
            return httpx.Response(202)
        return httpx.Response(
            200,
            json={
                "jsonrpc": "2.0",
                "id": payload["id"],
                "error": {"code": -32601, "message": "method not found"},
            },
        )

    mcp = McpClient("http://mcp.test/mcp", transport=httpx.MockTransport(handler))

    with pytest.raises(McpError, match="method not found"):
        await mcp.list_tools("token")
