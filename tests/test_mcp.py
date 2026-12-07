"""MCP 服务：工具注册、ADMIN_TOKEN 鉴权与 HTTP 协议端到端测试。"""

import httpx
import httpx2
import pytest
from fastmcp import Client
from fastmcp.client.transports import StreamableHttpTransport
from fastmcp.exceptions import ToolError
from fastmcp.utilities.asgi_transport import (
    StreamingASGITransport,
    run_asgi_lifespan,
)

from agentlab.app.mcp_server import McpState, build_mcp, create_mcp_app
from agentlab.app.services import build_services
from agentlab.core.config import Settings

DOC = """---
doc_id: refund
title: 退款规则
---
# 退款

退款 3 到 7 个工作日到账。
"""

TOOLS = {
    "search_knowledge_base",
    "ask_knowledge_base",
    "list_documents",
    "get_document",
}


def _settings(tmp_path, admin_token: str = "test-token") -> Settings:
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    (corpus / "refund.md").write_text(DOC, encoding="utf-8")
    return Settings(
        _env_file=None,
        model_provider="mock",
        memory_backend="memory",
        store_backend="memory",
        corpus_dir=str(corpus),
        upload_dir=str(tmp_path / "uploads"),
        admin_token=admin_token,
    )


async def _mcp(tmp_path, admin_token: str = "test-token"):
    """构建注入 services 的 FastMCP 实例，返回 (settings, services, mcp)。"""
    settings = _settings(tmp_path, admin_token)
    services = await build_services(settings)
    state = McpState(settings, services)
    await state.mark_ready()
    return settings, services, build_mcp(settings, state)


async def test_tools_search_list_and_get(tmp_path):
    _, services, mcp = await _mcp(tmp_path)
    try:
        async with Client(mcp) as client:
            assert {tool.name for tool in await client.list_tools()} == TOOLS

            search = await client.call_tool(
                "search_knowledge_base", {"query": "退款"}
            )
            assert search.data["results"][0]["doc_id"] == "refund"
            assert "3 到 7" in search.data["results"][0]["content"]

            docs = await client.call_tool("list_documents", {})
            assert docs.data["documents"][0]["doc_id"] == "refund"

            doc = await client.call_tool("get_document", {"doc_id": "refund"})
            assert doc.data["title"] == "退款规则"
            assert "退款 3 到 7 个工作日到账" in doc.data["body"]

            clipped = await client.call_tool(
                "get_document", {"doc_id": "refund", "max_chars": 4}
            )
            assert clipped.data["body"] == doc.data["body"][:4]
            assert clipped.data["truncated"] is True
            assert clipped.data["total_chars"] == len(doc.data["body"])
    finally:
        await services.close()


async def test_tools_are_marked_read_only(tmp_path):
    _, services, mcp = await _mcp(tmp_path)
    try:
        async with Client(mcp) as client:
            tools = await client.list_tools()
        assert all(tool.annotations and tool.annotations.read_only_hint for tool in tools)
    finally:
        await services.close()


async def test_ask_returns_answer_and_citations(tmp_path):
    _, services, mcp = await _mcp(tmp_path)
    try:
        async with Client(mcp) as client:
            result = await client.call_tool(
                "ask_knowledge_base", {"question": "退款多久到账"}
            )
        assert result.data["answer"]
        assert result.data["citations"][0]["doc_id"] == "refund"
        assert result.data["expanded_queries"]
    finally:
        await services.close()


async def test_unknown_document_raises_tool_error(tmp_path):
    _, services, mcp = await _mcp(tmp_path)
    try:
        async with Client(mcp) as client:
            with pytest.raises(ToolError):
                await client.call_tool("get_document", {"doc_id": "missing"})
    finally:
        await services.close()


async def test_auth_accepts_bearer_and_admin_header(tmp_path):
    settings, services, _ = await _mcp(tmp_path)
    try:
        app = create_mcp_app(settings, services)
        async with run_asgi_lifespan(app):
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(
                transport=transport, base_url="http://test"
            ) as client:
                assert (await client.get("/health")).status_code == 200
                assert (await client.get("/mcp")).status_code == 401
                wrong = await client.get(
                    "/mcp", headers={"Authorization": "Bearer wrong"}
                )
                assert wrong.status_code == 401
                bearer = await client.get(
                    "/mcp", headers={"Authorization": "Bearer test-token"}
                )
                assert bearer.status_code == 400  # 鉴权通过，但 GET 不是有效 MCP 请求
                legacy = await client.get(
                    "/mcp", headers={"X-Admin-Token": "test-token"}
                )
                assert legacy.status_code == 400
    finally:
        await services.close()


async def test_empty_admin_token_disables_endpoint(tmp_path):
    settings, services, _ = await _mcp(tmp_path, admin_token="")
    try:
        app = create_mcp_app(settings, services)
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(
            transport=transport, base_url="http://test"
        ) as client:
            assert (await client.get("/health")).status_code == 200
            response = await client.get("/mcp")
        assert response.status_code == 503
    finally:
        await services.close()


async def test_mcp_http_roundtrip(tmp_path):
    settings, services, _ = await _mcp(tmp_path)
    try:
        app = create_mcp_app(settings, services)

        def factory(**kwargs):
            return httpx2.AsyncClient(
                transport=StreamingASGITransport(app), **kwargs
            )

        transport = StreamableHttpTransport(
            url="http://testserver/mcp",
            auth="test-token",
            httpx_client_factory=factory,
        )
        async with run_asgi_lifespan(app):
            async with Client(transport) as client:
                tools = {tool.name for tool in await client.list_tools()}
                assert tools == TOOLS
                result = await client.call_tool("list_documents", {})
                assert result.data["documents"][0]["doc_id"] == "refund"
    finally:
        await services.close()
