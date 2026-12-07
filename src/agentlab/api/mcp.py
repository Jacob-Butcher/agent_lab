"""MCP 工具调用路由：列工具与调用单个工具。"""

import re
from typing import Any

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, Field

from agentlab.mcp import McpClient, McpError
from agentlab.security.principal import AuthError
from agentlab.security.service import get_principal

_TOOL_NAME = re.compile(r"^[A-Za-z0-9_-]{1,64}$")


class CallToolBody(BaseModel):
    """工具调用参数。"""

    arguments: dict[str, Any] = Field(default_factory=dict)


def _client(request: Request) -> McpClient:
    return request.app.state.mcp


async def _outbound_token(request: Request) -> tuple[str, str]:
    """优先透传用户 token；无用户时用 service token。"""
    settings = request.app.state.settings
    if not settings.mcp_send_auth:
        return "", "none"
    return await request.app.state.auth.outbound_token(get_principal(request))


def create_mcp_router() -> APIRouter:
    """构建 /api/mcp 路由；由认证中间件保护。"""
    router = APIRouter(prefix="/api/mcp")

    @router.get("/tools")
    async def list_tools(request: Request):
        try:
            token, source = await _outbound_token(request)
            tools = await _client(request).list_tools(token)
        except AuthError as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from exc
        except McpError as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from exc
        return {
            "gateway": request.app.state.settings.tool_gateway_url,
            "token_source": source,
            "tools": tools,
        }

    @router.post("/tools/{name}/call")
    async def call_tool(
        name: str,
        body: CallToolBody,
        request: Request,
    ):
        if not _TOOL_NAME.fullmatch(name):
            raise HTTPException(status_code=400, detail="invalid tool name")
        try:
            token, source = await _outbound_token(request)
            result = await _client(request).call_tool(token, name, body.arguments)
        except AuthError as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from exc
        except McpError as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from exc
        return {
            "tool": name,
            "token_source": source,
            "content": result.get("content", []),
            "isError": bool(result.get("isError")),
        }

    return router
