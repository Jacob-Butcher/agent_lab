"""独立 MCP 服务：把知识库检索、RAG 问答与文档查询暴露给外部 AI 客户端。

与主应用复用同一套 ``Services`` 装配和 ``ADMIN_TOKEN`` 鉴权，但以独立 HTTP
进程运行，避免 MCP 客户端流量影响 Web 聊天。所有工具均为只读操作。
"""

import asyncio
import logging
import secrets
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI
from fastmcp import FastMCP
from fastmcp.exceptions import ToolError
from fastmcp.utilities.lifespan import combine_lifespans
from starlette.datastructures import Headers
from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Receive, Scope, Send

from agentlab.app.services import Services, build_services
from agentlab.core.config import Settings, get_settings
from agentlab.core.logging_setup import configure_logging
from agentlab.eval.answers import answer_question
from agentlab.kb import KbError
from agentlab.observability import (
    observation,
    setup_observability,
    shutdown_observability,
    trace_attributes,
)

logger = logging.getLogger(__name__)

EMPTY_ANSWER = "知识库暂未收录相关内容"
FAILED_ANSWER = "本次未能生成有效回答，请稍后重试"
READ_ONLY = {"readOnlyHint": True}


def _token_from_headers(headers: Headers) -> str:
    """按 X-Admin-Token → Authorization: Bearer 的顺序提取客户端令牌。"""
    token = headers.get("x-admin-token", "").strip()
    if token:
        return token
    scheme, _, value = headers.get("authorization", "").partition(" ")
    if scheme.lower() == "bearer":
        return value.strip()
    return ""


class AdminTokenMiddleware:
    """HTTP 层的 ADMIN_TOKEN 校验：/health 放行，其余请求必须携带正确令牌。"""

    def __init__(self, app: ASGIApp, token: str) -> None:
        self.app = app
        self.token = token

    async def __call__(
        self, scope: Scope, receive: Receive, send: Send
    ) -> None:
        if scope["type"] != "http" or scope.get("path", "").rstrip("/") == "/health":
            await self.app(scope, receive, send)
            return

        supplied = _token_from_headers(Headers(scope=scope))
        if not self.token:
            # 与现有管理接口一致：未配置令牌视为功能未启用。
            response = JSONResponse(
                {"detail": "MCP 服务未启用，请配置 ADMIN_TOKEN"}, status_code=503
            )
        elif not secrets.compare_digest(
            supplied.encode("utf-8"), self.token.encode("utf-8")
        ):
            response = JSONResponse(
                {"detail": "无效的管理令牌"},
                status_code=401,
                headers={"WWW-Authenticate": "Bearer"},
            )
        else:
            await self.app(scope, receive, send)
            return
        await response(scope, receive, send)


class McpState:
    """MCP 进程内的服务持有者与 BM25 索引刷新状态。"""

    def __init__(self, settings: Settings, services: Services | None = None) -> None:
        self.settings = settings
        self.services = services
        self.owned = False
        self._hashes: dict[str, str] | None = None
        self._rebuild_lock = asyncio.Lock()

    def require_services(self) -> Services:
        """获取已装配的服务；尚未就绪时返回可读的 tool error。"""
        if self.services is None:
            raise ToolError("服务尚未就绪，请稍后重试")
        return self.services

    async def mark_ready(self) -> None:
        """记录启动时的文档哈希快照，作为后续增量重建 BM25 的基线。"""
        try:
            self._hashes = await self.require_services().store.get_doc_hashes()
        except Exception:
            logger.warning("initial doc hash snapshot failed", exc_info=True)

    async def refresh_index(self) -> Services:
        """文档集合变化时重建 BM25；失败时保留旧索引并继续服务。

        独立进程不会收到主应用的上传通知：PostgreSQL 中的向量是实时的，
        但内存 BM25 需要按哈希快照检测后重建。
        """
        services = self.require_services()
        try:
            hashes = await services.store.get_doc_hashes()
        except Exception:
            logger.warning("doc hash snapshot failed, keeping old index", exc_info=True)
            return services
        if hashes == self._hashes:
            return services
        async with self._rebuild_lock:
            # 双重检查：并发请求只让一个执行重建。
            if hashes != self._hashes:
                await services.retriever.rebuild()
                self._hashes = hashes
        return services


def build_mcp(settings: Settings, state: McpState) -> FastMCP:
    """注册只读知识库工具，返回 FastMCP 实例。"""
    mcp = FastMCP(
        name="agentlab-kb",
        instructions=(
            "Agent Lab 知识库只读服务。search_knowledge_base 检索原文片段；"
            "ask_knowledge_base 基于资料生成回答；"
            "list_documents / get_document 查看文档列表与正文。"
        ),
        # 未预期的异常统一屏蔽细节，业务错误用 ToolError 显式返回。
        mask_error_details=True,
    )

    def tool(fn: Any) -> Any:
        """统一附加只读标记与超时，避免每个工具重复声明。"""
        return mcp.tool(
            fn,
            annotations=READ_ONLY,
            timeout=settings.mcp_tool_timeout_seconds,
        )

    @tool
    async def search_knowledge_base(
        query: str,
        top_k: int | None = None,
        threshold: float | None = None,
    ) -> dict[str, Any]:
        """在知识库中检索与问题相关的片段（混合检索：向量 + BM25 + 重排）。

        Args:
            query: 检索问题或关键词，中英文均可。
            top_k: 返回条数，默认使用服务端 RAG_TOP_K，服务端会限制在 1-20。
            threshold: 向量相似度阈值，默认使用服务端 RAG_SCORE_THRESHOLD。
        """
        services = await state.refresh_index()
        try:
            result = await services.kb.retrieve_full(query, top_k, threshold)
        except KbError as exc:
            raise ToolError(exc.detail) from exc
        return {
            "query": query,
            "mode": result.mode,
            "expanded_queries": result.expanded_queries,
            "results": [
                {
                    "doc_id": row.doc_id,
                    "chunk_index": row.chunk_index,
                    "title": row.title,
                    "heading": row.heading,
                    "score": round(row.score, 4),
                    "content": row.content,
                }
                for row in result.chunks
            ],
        }

    @tool
    async def ask_knowledge_base(
        question: str,
        top_k: int | None = None,
        threshold: float | None = None,
    ) -> dict[str, Any]:
        """基于知识库资料回答问题，返回答案与引用（无会话记忆，单轮问答）。

        Args:
            question: 需要回答的问题。
            top_k: 检索条数，默认使用服务端 RAG_TOP_K，服务端会限制在 1-20。
            threshold: 向量相似度阈值，默认使用服务端 RAG_SCORE_THRESHOLD。
        """
        services = await state.refresh_index()
        try:
            result = await services.kb.retrieve_full(
                question, top_k, threshold, expand_neighbors=True
            )
        except KbError as exc:
            raise ToolError(exc.detail) from exc
        if not result.chunks:
            return {
                "answer": EMPTY_ANSWER,
                "citations": [],
                "mode": result.mode,
                "expanded_queries": result.expanded_queries,
            }
        try:
            with trace_attributes(
                trace_name="mcp-answer", tags=["mcp"]
            ), observation(
                "mcp-answer",
                model=getattr(services.chat, "model_name", None),
                input=[{"role": "user", "content": question}],
            ) as span:
                answer = await answer_question(
                    services.chat, question, result.chunks, context=result.context
                )
                if span is not None:
                    span.update(
                        output=[
                            {"role": "assistant", "content": answer or FAILED_ANSWER}
                        ]
                    )
        except Exception as exc:
            logger.warning("MCP answer generation failed", exc_info=True)
            raise ToolError("问答失败，请稍后重试") from exc
        return {
            "answer": answer or FAILED_ANSWER,
            "citations": result.citations,
            "mode": result.mode,
            "expanded_queries": result.expanded_queries,
        }

    @tool
    async def list_documents() -> dict[str, Any]:
        """列出知识库中的全部文档（doc_id、标题、片段数、来源与更新时间）。"""
        services = state.require_services()
        try:
            documents = await services.kb.list_docs()
        except KbError as exc:
            raise ToolError(exc.detail) from exc
        return {"documents": documents}

    @tool
    async def get_document(
        doc_id: str, max_chars: int | None = None
    ) -> dict[str, Any]:
        """按 doc_id 获取文档标题、来源和 Markdown 正文。

        Args:
            doc_id: 文档标识，可先用 list_documents 查询。
            max_chars: 可选正文截断长度（字符）；超大文档建议传入以避免
                超出 MCP 客户端消息上限，截断时会返回 truncated/total_chars。
        """
        services = state.require_services()
        try:
            doc = await services.kb.get_doc(doc_id)
        except KbError as exc:
            raise ToolError(exc.detail) from exc
        if max_chars is not None:
            if max_chars <= 0:
                raise ToolError("max_chars 必须为正整数")
            body = str(doc.get("body") or "")
            if len(body) > max_chars:
                doc = {
                    **doc,
                    "body": body[:max_chars],
                    "truncated": True,
                    "total_chars": len(body),
                }
        return doc

    return mcp


def create_mcp_app(
    settings: Settings | None = None, services: Services | None = None
) -> FastAPI:
    """构建 MCP FastAPI 应用；可注入 settings/services 便于测试。"""
    settings = settings or get_settings()
    configure_logging(settings)
    state = McpState(settings, services)
    mcp = build_mcp(settings, state)
    mcp_app = mcp.http_app(path="/mcp")

    @asynccontextmanager
    async def app_lifespan(app: FastAPI):
        setup_observability(settings)
        if state.services is None:
            state.services = await build_services(settings)
            state.owned = True
        await state.mark_ready()
        try:
            yield
        finally:
            if state.owned and state.services is not None:
                await state.services.close()
            shutdown_observability()

    combined = combine_lifespans(app_lifespan, mcp_app.lifespan)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        # FastMCP 的 lifespan 会 yield dict，而 FastAPI 的 lifespan 只接受 None；
        # 这里丢弃返回值，只负责按正确顺序进入/退出两个生命周期。
        async with combined(app):
            yield

    # MCP 路由直接并入应用（官方 combined app 模式），对外路径固定为 /mcp。
    app = FastAPI(
        title="Agent Lab MCP",
        lifespan=lifespan,
        routes=[*mcp_app.routes],
        # 导出器由 agentlab.observability 统一装配，避免重复注册 OTLP processor。
        telemetry={"auto_configure": False},
    )
    app.add_middleware(AdminTokenMiddleware, token=settings.admin_token)

    @app.get("/health")
    async def health() -> dict[str, str]:
        return {"status": "ok"}

    return app


app = create_mcp_app()
