"""MCP API：工具列表、调用、参数校验与认证保护。"""

import httpx

from agentlab.app.main import create_app
from agentlab.core.config import Settings
from agentlab.mcp import McpError


class FakeMcp:
    def __init__(self, *, error: str | None = None):
        self.error = error
        self.tokens: list[str] = []

    async def list_tools(self, token):
        self.tokens.append(token)
        if self.error:
            raise McpError(self.error)
        return [{"name": "get_weather", "description": "天气"}]

    async def call_tool(self, token, name, arguments):
        self.tokens.append(token)
        if self.error:
            raise McpError(self.error)
        return {
            "content": [{"type": "text", "text": f"{arguments.get('city', '?')} 大雨"}],
            "isError": False,
        }


def settings(**overrides):
    values = {
        "_env_file": None,
        "model_provider": "mock",
        "auth_enabled": False,
        "mcp_send_auth": False,
    }
    values.update(overrides)
    return Settings(**values)


async def request(app, method, path, **kwargs):
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as client:
        return await client.request(method, path, **kwargs)


async def test_lists_mcp_tools():
    app = create_app(settings=settings(), mcp=FakeMcp())

    response = await request(app, "GET", "/api/mcp/tools")

    assert response.status_code == 200
    assert response.json()["tools"][0]["name"] == "get_weather"
    assert response.json()["token_source"] == "none"


async def test_calls_mcp_tool():
    app = create_app(settings=settings(), mcp=FakeMcp())

    response = await request(
        app,
        "POST",
        "/api/mcp/tools/get_weather/call",
        json={"arguments": {"city": "北京"}},
    )

    assert response.status_code == 200
    assert response.json()["content"][0]["text"] == "北京 大雨"
    assert response.json()["isError"] is False


async def test_rejects_invalid_tool_name():
    app = create_app(settings=settings(), mcp=FakeMcp())

    response = await request(
        app, "POST", "/api/mcp/tools/bad.name/call", json={"arguments": {}}
    )

    assert response.status_code == 400


async def test_maps_mcp_error_to_bad_gateway():
    app = create_app(settings=settings(), mcp=FakeMcp(error="gateway down"))

    response = await request(app, "GET", "/api/mcp/tools")

    assert response.status_code == 502
    assert response.json()["detail"] == "gateway down"


async def test_requires_authentication_when_enabled():
    settings_with_auth = settings(
        auth_enabled=True,
        auth_issuer="http://issuer.test",
        auth_service_client_secret="secret",
    )
    app = create_app(settings=settings_with_auth, mcp=FakeMcp())

    response = await request(app, "GET", "/api/mcp/tools")

    assert response.status_code == 401
    assert response.headers["www-authenticate"] == "Bearer"
