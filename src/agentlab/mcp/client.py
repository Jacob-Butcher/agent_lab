"""最小 MCP Streamable HTTP 客户端：initialize / list / call。

只依赖 httpx，不引入额外 MCP SDK；响应同时兼容 JSON 与 text/event-stream。
"""

import asyncio
import json
import logging
from typing import Any

import httpx

logger = logging.getLogger(__name__)


class McpError(Exception):
    """MCP 调用失败；消息可直接返回给 API 调用方。"""


class McpSessionExpired(McpError):
    """服务端不再认识当前 Mcp-Session-Id。"""


class McpClient:
    """持有一个 MCP session；token 由调用方按请求传入。"""

    def __init__(
        self,
        url: str,
        *,
        timeout: float = 30.0,
        protocol_version: str = "2025-11-25",
        client_name: str = "agentlab-python",
        client_version: str = "0.1.0",
        transport: httpx.AsyncBaseTransport | None = None,
    ):
        self._url = url
        self._timeout = timeout
        self._protocol_version = protocol_version
        self._client_name = client_name
        self._client_version = client_version
        self._transport = transport
        self._session_id: str | None = None
        self._lock = asyncio.Lock()
        self._request_id = 0

    async def list_tools(self, token: str = "") -> list[dict]:
        payload = {
            "jsonrpc": "2.0",
            "id": self._next_id(),
            "method": "tools/list",
        }
        result = await self._request_with_session(payload, token)
        tools = result.get("tools") if isinstance(result, dict) else None
        return tools if isinstance(tools, list) else []

    async def call_tool(self, token: str, name: str, arguments: dict[str, Any]) -> dict:
        payload = {
            "jsonrpc": "2.0",
            "id": self._next_id(),
            "method": "tools/call",
            "params": {"name": name, "arguments": arguments},
        }
        result = await self._request_with_session(payload, token)
        return result if isinstance(result, dict) else {"content": [], "isError": False}

    async def _request_with_session(self, payload: dict, token: str) -> Any:
        await self._ensure_session(token)
        try:
            data, _ = await self._post(payload, token, session_id=self._session_id)
            return data
        except McpSessionExpired:
            # session 可能因 Gateway 重启/超时失效；重建一次即可继续。
            async with self._lock:
                self._session_id = None
                await self._initialize_locked(token)
            data, _ = await self._post(payload, token, session_id=self._session_id)
            return data

    async def _ensure_session(self, token: str) -> None:
        if self._session_id:
            return
        async with self._lock:
            if self._session_id:
                return
            await self._initialize_locked(token)

    async def _initialize_locked(self, token: str) -> None:
        payload = {
            "jsonrpc": "2.0",
            "id": self._next_id(),
            "method": "initialize",
            "params": {
                "protocolVersion": self._protocol_version,
                "capabilities": {},
                "clientInfo": {"name": self._client_name, "version": self._client_version},
            },
        }
        _, headers = await self._post(payload, token, session_id=None)
        session_id = headers.get("mcp-session-id")
        if not session_id:
            raise McpError("MCP server did not return Mcp-Session-Id")
        self._session_id = session_id
        notification = {"jsonrpc": "2.0", "method": "notifications/initialized"}
        try:
            await self._post(notification, token, session_id=session_id)
        except McpError:
            self._session_id = None
            raise
        logger.info("MCP session initialized: %s", self._url)

    async def _post(
        self, payload: dict, token: str, *, session_id: str | None
    ) -> tuple[Any, httpx.Headers]:
        request_id = payload.get("id")
        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json, text/event-stream",
        }
        if token:
            headers["Authorization"] = f"Bearer {token}"
        if session_id:
            headers["Mcp-Session-Id"] = session_id
        try:
            async with httpx.AsyncClient(
                timeout=self._timeout, transport=self._transport
            ) as client:
                async with client.stream(
                    "POST", self._url, json=payload, headers=headers
                ) as response:
                    if response.status_code in (400, 404) and session_id:
                        raise McpSessionExpired(
                            f"MCP session expired (HTTP {response.status_code})"
                        )
                    if response.status_code >= 400:
                        raise McpError(f"MCP request failed: HTTP {response.status_code}")
                    content_type = response.headers.get("content-type", "")
                    if "text/event-stream" in content_type:
                        data = await self._read_sse(response, request_id)
                    else:
                        body = await response.aread()
                        data = _decode_json(body) if body.strip() else None
                    return self._unwrap(data), response.headers
        except httpx.TimeoutException as exc:
            raise McpError("MCP request timed out") from exc
        except httpx.HTTPError as exc:
            logger.warning("MCP request failed: %s", type(exc).__name__)
            raise McpError("MCP server is unreachable") from exc

    @staticmethod
    async def _read_sse(response: httpx.Response, target_id: Any) -> dict | None:
        if target_id is None:
            # 通知不需要解析响应体；读掉响应即可释放连接。
            async for _ in response.aiter_lines():
                pass
            return None
        data_lines: list[str] = []
        async for line in response.aiter_lines():
            if line == "":
                message = _decode_sse(data_lines)
                data_lines = []
                if message is not None and message.get("id") == target_id:
                    return message
            elif line.startswith("data:"):
                data_lines.append(line[5:].lstrip())
        message = _decode_sse(data_lines)
        if message is not None and message.get("id") == target_id:
            return message
        return None

    @staticmethod
    def _unwrap(data: Any) -> Any:
        if data is None:
            return None
        if not isinstance(data, dict):
            raise McpError("MCP response is not a JSON-RPC object")
        error = data.get("error")
        if isinstance(error, dict):
            message = str(error.get("message") or "MCP JSON-RPC error")
            raise McpError(message)
        return data.get("result")

    def _next_id(self) -> int:
        self._request_id += 1
        return self._request_id


def _decode_json(body: bytes) -> Any:
    try:
        return json.loads(body)
    except (ValueError, UnicodeDecodeError) as exc:
        raise McpError("MCP response is not valid JSON") from exc


def _decode_sse(lines: list[str]) -> dict | None:
    if not lines:
        return None
    raw = "\n".join(lines)
    try:
        value = json.loads(raw)
    except ValueError:
        return None
    return value if isinstance(value, dict) else None
