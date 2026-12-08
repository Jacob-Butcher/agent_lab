"""聊天路由：以 SSE 流式返回模型 token、引用与最终答案。"""

import asyncio
import json
import logging
import secrets
from typing import Annotated, Any

from fastapi import APIRouter, Depends, HTTPException, Request
from opentelemetry import trace
from opentelemetry.trace import Status, StatusCode
from pydantic import BaseModel, Field
from sse_starlette.sse import EventSourceResponse

from agentlab.api.chat_runs import ChatRunRegistry
from agentlab.app.services import Services
from agentlab.core.memory import ANONYMOUS_OWNER
from agentlab.observability import langfuse_callback, observation, trace_attributes
from agentlab.security.principal import AuthError
from agentlab.security.service import get_principal

logger = logging.getLogger(__name__)


class ChatRequest(BaseModel):
    """聊天请求体：session_id 受字符集与长度约束，message 非空。"""

    session_id: str = Field(pattern=r"^[A-Za-z0-9_-]{8,64}$")
    message: str = Field(min_length=1)
    request_id: str | None = Field(default=None, pattern=r"^[A-Za-z0-9_-]{8,64}$")


class CancelRequest(BaseModel):
    """停止生成请求体。"""

    request_id: str = Field(pattern=r"^[A-Za-z0-9_-]{8,64}$")


def get_services(request: Request) -> Services:
    """从应用状态取服务；未就绪时返回 503。"""
    services = request.app.state.services
    if services is None:
        raise HTTPException(status_code=503, detail="services not ready")
    return services


def _sse(event: str, data: dict[str, Any]) -> dict[str, str]:
    return {"event": event, "data": json.dumps(data, ensure_ascii=False)}


def _chunk_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(
            part.get("text", "")
            for part in content
            if isinstance(part, dict) and part.get("type") == "text"
        )
    return ""


def _reasoning_text(chunk: Any) -> str:
    """兼容不同模型的 reasoning_content 位置。"""
    additional = getattr(chunk, "additional_kwargs", None) or {}
    if isinstance(additional, dict):
        reasoning = additional.get("reasoning_content") or additional.get("reasoning")
        if reasoning:
            return str(reasoning)
    metadata = getattr(chunk, "response_metadata", None) or {}
    if isinstance(metadata, dict):
        reasoning = metadata.get("reasoning_content") or metadata.get("reasoning")
        if reasoning:
            return str(reasoning)
    content = getattr(chunk, "content", None)
    if isinstance(content, list):
        parts = [
            str(part.get("text") or part.get("reasoning") or "")
            for part in content
            if isinstance(part, dict) and part.get("type") in {"reasoning", "thinking"}
        ]
        return "".join(parts)
    return ""


def create_router(chat_runs: ChatRunRegistry | None = None) -> APIRouter:
    """构建聊天与历史消息路由。"""
    router = APIRouter()
    # 锁按 owner + session 隔离，避免不同用户使用相同 session_id 时互相排队。
    locks: dict[tuple[str, str], asyncio.Lock] = {}
    runs = chat_runs or ChatRunRegistry()

    @router.post("/api/chat")
    async def chat(
        body: ChatRequest,
        request: Request,
        services: Annotated[Services, Depends(get_services)],
    ):
        if len(body.message) > services.settings.max_message_chars:
            raise HTTPException(
                status_code=400,
                detail=f"message exceeds {services.settings.max_message_chars} characters",
            )

        principal = get_principal(request)
        subject = principal.subject if principal is not None else None
        owner = subject or ANONYMOUS_OWNER
        lock = locks.setdefault((owner, body.session_id), asyncio.Lock())
        request_id = body.request_id or secrets.token_urlsafe(18)

        queue: asyncio.Queue[tuple[str, dict] | None] = asyncio.Queue()

        async def produce() -> None:
            citations: list[dict] = []
            answer = ""
            mcp_token = ""
            try:
                if services.settings.mcp_chat_enabled and services.settings.mcp_send_auth:
                    try:
                        mcp_token, _ = await request.app.state.auth.outbound_token(principal)
                    except AuthError as exc:
                        # 工具不可用不应阻断聊天；没有 token 时模型回退到纯 RAG。
                        logger.warning("MCP chat token unavailable: %s", exc)
                async with lock:
                    with trace_attributes(
                        trace_name="chat-response",
                        session_id=body.session_id,
                        tags=["chat"],
                    ):
                        handler = langfuse_callback()
                        config = (
                            {
                                "callbacks": [handler],
                                "run_name": "handle-chat-message",
                            }
                            if handler is not None
                            else None
                        )
                        with observation(
                            "chat-response",
                            as_type="span",
                            input=[{"role": "user", "content": body.message}],
                        ) as root:
                            async for mode, payload in services.graph.astream(
                                {
                                    "query": body.message,
                                    "session_id": body.session_id,
                                    "owner": owner,
                                    "mcp_token": mcp_token,
                                },
                                stream_mode=["messages", "updates", "custom"],
                                config=config,
                            ):
                                if mode == "messages":
                                    chunk, metadata = payload
                                    if metadata.get("langgraph_node") == "respond":
                                        if services.settings.show_model_reasoning:
                                            reasoning = _reasoning_text(chunk)
                                            if reasoning:
                                                reasoning = reasoning[
                                                    : services.settings.thinking_max_chars
                                                ]
                                                queue.put_nowait(
                                                    ("reasoning", {"text": reasoning})
                                                )
                                        text = _chunk_text(chunk.content)
                                        if text:
                                            queue.put_nowait(("token", {"text": text}))
                                elif mode == "custom":
                                    if services.settings.show_thinking:
                                        payload_dict = (
                                            payload
                                            if isinstance(payload, dict)
                                            else {"message": str(payload)}
                                        )
                                        queue.put_nowait(("thinking", payload_dict))
                                elif mode == "updates":
                                    for node, update in payload.items():
                                        if node == "classify":
                                            intent = update.get("intent")
                                            if intent:
                                                span = trace.get_current_span()
                                                if span.is_recording():
                                                    span.set_attribute("chat.intent", intent)
                                                queue.put_nowait(("intent", {"intent": intent}))
                                        if node == "retrieve":
                                            citations = update.get("citations", [])
                                            for citation in citations:
                                                queue.put_nowait(("citation", citation))
                                        if node == "respond":
                                            answer = update.get("answer", "")
                            if root is not None:
                                root.update(output=[{"role": "assistant", "content": answer}])
                queue.put_nowait(("done", {"answer": answer, "citations": citations}))
            except asyncio.CancelledError:
                span = trace.get_current_span()
                if span.is_recording():
                    span.set_attribute("chat.cancelled", True)
                queue.put_nowait(("stopped", {}))
                raise
            except Exception as exc:
                # SSE 兜底保持 HTTP 200，但要把失败写入当前请求 span，
                # 否则基础设施侧无法按错误过滤本轮对话。
                span = trace.get_current_span()
                if span.is_recording():
                    summary = str(exc)[:200]
                    span.set_attribute("error.type", type(exc).__name__)
                    span.set_attribute("error.message", summary)
                    span.set_status(Status(StatusCode.ERROR, summary))
                queue.put_nowait(
                    (
                        "error",
                        {"code": "internal_error", "message": "服务暂时不可用，请稍后重试。"},
                    )
                )
            finally:
                queue.put_nowait(None)

        async def events():
            producer = asyncio.create_task(produce())
            runs.register(request_id, producer, subject)
            try:
                # SSE 事件：meta 建会话 → token 增量 → citation 引用 → done 收尾 / error 兜底。
                yield _sse(
                    "meta",
                    {"session_id": body.session_id, "request_id": request_id},
                )
                while True:
                    item = await queue.get()
                    if item is None:
                        break
                    event, data = item
                    yield _sse(event, data)
            finally:
                runs.unregister(request_id, producer)
                if not producer.done():
                    producer.cancel()
                    await asyncio.gather(producer, return_exceptions=True)

        # X-Accel-Buffering: no 让 Nginx 反代不缓冲，保证流式输出实时到达浏览器。
        return EventSourceResponse(
            events(),
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    @router.post("/api/chat/cancel")
    async def cancel(body: CancelRequest, request: Request):
        principal = get_principal(request)
        subject = principal.subject if principal is not None else None
        cancelled = await runs.cancel(body.request_id, subject)
        return {"status": "cancelled" if cancelled else "not_found"}

    @router.get("/api/sessions/{session_id}/messages")
    async def history(
        session_id: str,
        request: Request,
        services: Annotated[Services, Depends(get_services)],
    ):
        principal = get_principal(request)
        owner = principal.subject if principal is not None else ANONYMOUS_OWNER
        messages = await services.memory.load(session_id, 50, owner=owner)
        return {"messages": [{"role": m.role, "content": m.content, "ts": m.ts} for m in messages]}

    return router
