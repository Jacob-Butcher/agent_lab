"""OAuth 登录、会话状态与出站诊断路由。"""

from typing import Annotated

from fastapi import APIRouter, HTTPException, Query, Request
from fastapi.responses import JSONResponse, RedirectResponse

from agentlab.security.principal import AuthError
from agentlab.security.service import AuthService, get_principal


def _auth(request: Request) -> AuthService:
    return request.app.state.auth


def create_security_router() -> APIRouter:
    """构建 /auth/* 与 /api/auth/diagnostics 路由。"""
    router = APIRouter()

    @router.get("/auth/login")
    async def login(
        request: Request,
        next_path: Annotated[str, Query(alias="next")] = "/",
    ):
        auth = _auth(request)
        if not auth.enabled:
            raise HTTPException(status_code=404, detail="authentication is disabled")
        return RedirectResponse(auth.begin_login(next_path), status_code=302)

    @router.get("/callback")
    async def callback(
        request: Request,
        code: Annotated[str, Query()] = "",
        state: Annotated[str, Query()] = "",
    ):
        auth = _auth(request)
        if not auth.enabled:
            raise HTTPException(status_code=404, detail="authentication is disabled")
        if not code or not state:
            return RedirectResponse("/?auth_error=1", status_code=302)
        try:
            session_id, next_path = await auth.complete_login(code=code, state=state)
        except AuthError:
            return RedirectResponse("/?auth_error=1", status_code=302)
        response = RedirectResponse(next_path, status_code=302)
        response.set_cookie(
            auth.settings.auth_cookie_name,
            session_id,
            max_age=auth.settings.auth_session_ttl_seconds,
            httponly=True,
            samesite="lax",
            secure=auth.settings.auth_cookie_secure,
            path="/",
        )
        return response

    @router.get("/auth/logout")
    async def logout(request: Request):
        auth = _auth(request)
        auth.logout(request.cookies.get(auth.settings.auth_cookie_name))
        # 只清 Python 会话不够：token-service 的 JSESSIONID 仍是登录态，
        # 下一次 /oauth2/authorize 会自动签发 code。这里一并退出授权服务器。
        target = "/"
        if auth.enabled:
            target = f"{auth.settings.auth_issuer.rstrip('/')}/logout"
        response = RedirectResponse(target, status_code=302)
        response.delete_cookie(auth.settings.auth_cookie_name, path="/")
        return response

    @router.get("/auth/me")
    async def me(request: Request):
        auth = _auth(request)
        if not auth.enabled:
            return {"enabled": False}
        try:
            principal = await auth.resolve(request)
        except AuthError:
            principal = None
        if principal is None:
            return JSONResponse(
                {"detail": "authentication required"},
                status_code=401,
                headers={"WWW-Authenticate": "Bearer"},
            )
        return {"enabled": True, "user": principal.public()}

    @router.get("/api/auth/diagnostics")
    async def diagnostics(request: Request):
        auth = _auth(request)
        if not auth.enabled:
            raise HTTPException(status_code=404, detail="authentication is disabled")
        # 中间件已要求管理员角色；这里再取一次用于透传调用方 token。
        return await auth.diagnostics(get_principal(request))

    return router
