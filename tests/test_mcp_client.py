"""MCP 客户端：JSON/SSE、session 头、token 透传与失效重试。"""

import json

import httpx
import pytest

from agentlab.mcp import McpClient, McpError


class FakeMcpServer:
    def __init__(
        self,
        *,
        sse_tool_call=False,
        expire_list_once=False,
        ttl_ms: int | None = 60000,
        cache_scope: str = "private",
    ):
        self.sse_tool_call = sse_tool_call
        self.expire_list_once = expire_list_once
        self.ttl_ms = ttl_ms
        self.cache_scope = cache_scope
        self.initialize_count = 0
        self.tool_list_calls = 0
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
            self.tool_list_calls += 1
            if self.expire_list_once and not self.expired:
                self.expired = True
                return httpx.Response(404)
            result = {"tools": [{"name": "get_weather"}]}
            if self.ttl_ms is not None:
                result["ttlMs"] = self.ttl_ms
            if self.cache_scope is not None:
                result["cacheScope"] = self.cache_scope
            return httpx.Response(
                200,
                json={"jsonrpc": "2.0", "id": payload["id"], "result": result},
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


def client(server: FakeMcpServer, **kwargs) -> McpClient:
    return McpClient(
        "http://mcp.test/mcp",
        transport=httpx.MockTransport(server.handler),
        **kwargs,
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


async def test_caches_tools_until_ttl_expires():
    server = FakeMcpServer(ttl_ms=1000)
    now = [0.0]
    mcp = client(server, clock=lambda: now[0])

    await mcp.list_tools("token")
    now[0] = 0.5
    await mcp.list_tools("token")
    assert server.tool_list_calls == 1

    now[0] = 1.1
    await mcp.list_tools("token")
    assert server.tool_list_calls == 2


async def test_ttl_zero_disables_cache():
    server = FakeMcpServer(ttl_ms=0)
    mcp = client(server)

    await mcp.list_tools("token")
    await mcp.list_tools("token")

    assert server.tool_list_calls == 2


async def test_fallback_ttl_when_server_omits_ttl():
    server = FakeMcpServer(ttl_ms=None)
    mcp = client(server, tools_cache_ttl_seconds=60)

    await mcp.list_tools("token")
    await mcp.list_tools("token")

    assert server.tool_list_calls == 1


async def test_private_cache_is_isolated_by_token():
    server = FakeMcpServer(cache_scope="private")
    mcp = client(server)

    await mcp.list_tools("token-a")
    await mcp.list_tools("token-b")

    assert server.tool_list_calls == 2


async def test_public_cache_is_shared_between_tokens():
    server = FakeMcpServer(cache_scope="public")
    mcp = client(server)

    await mcp.list_tools("token-a")
    await mcp.list_tools("token-b")

    assert server.tool_list_calls == 1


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
