"""ASGI 认证中间件：保护 /api 与 /admin，SSE 响应不被包装。"""

import logging
from urllib.parse import quote

from fastapi import Request
from starlette.responses import JSONResponse, RedirectResponse

from agentlab.security.principal import AuthError
from agentlab.security.service import AuthService

logger = logging.getLogger(__name__)


class AuthMiddleware:
    """纯 ASGI 中间件：通过后直接调用下游 app，避免干扰 SSE 流式响应。"""

    def __init__(self, app, auth: AuthService):
        self.app = app
        self.auth = auth

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or not self.auth.enabled:
            await self.app(scope, receive, send)
            return

        path: str = scope.get("path", "")
        if not self._protected(path):
            await self.app(scope, receive, send)
            return

        request = Request(scope, receive)
        try:
            principal = await self.auth.resolve(request)
        except AuthError as exc:
            await self._unauthorized(scope, receive, send, path, str(exc))
            return
        if principal is None:
            await self._unauthorized(scope, receive, send, path, "authentication required")
            return
        if not self.auth.permitted(path, principal):
            await self._forbidden(scope, receive, send)
            return

        scope.setdefault("state", {})["principal"] = principal
        await self.app(scope, receive, send)

    @staticmethod
    def _protected(path: str) -> bool:
        return (
            path == "/api"
            or path.startswith("/api/")
            or path == "/admin"
            or path.startswith("/admin/")
        )

    async def _unauthorized(self, scope, receive, send, path: str, detail: str) -> None:
        # 浏览器打开管理页时跳转登录；API 调用返回 401 JSON。
        if scope.get("method") == "GET" and (path == "/admin" or path.startswith("/admin/")):
            target = path
            query = scope.get("query_string", b"").decode("latin-1")
            if query:
                target = f"{target}?{query}"
            response = RedirectResponse(
                f"/auth/login?next={quote(target, safe='')}", status_code=302
            )
        else:
            response = JSONResponse(
                {"detail": detail},
                status_code=401,
                headers={"WWW-Authenticate": "Bearer"},
            )
        await response(scope, receive, send)

    async def _forbidden(self, scope, receive, send) -> None:
        response = JSONResponse({"detail": "insufficient permissions"}, status_code=403)
        await response(scope, receive, send)
