"""认证服务：登录 flow、服务端会话、权限矩阵与出站 token。"""

import base64
import hashlib
import logging
import secrets
import time
from dataclasses import dataclass

import httpx
from fastapi import Request

from agentlab.core.config import Settings
from agentlab.security.jwt import JwtVerifier
from agentlab.security.oauth import OAuthClient, ServiceTokenClient, TokenSet
from agentlab.security.principal import AuthError, Principal

logger = logging.getLogger(__name__)

_FLOW_TTL_SECONDS = 300
_ADMIN_PREFIXES = ("/api/kb", "/api/eval", "/api/stats")


@dataclass
class _Flow:
    code_verifier: str
    redirect_uri: str
    next_path: str
    expires_at: float


@dataclass
class _Session:
    principal: Principal
    refresh_token: str | None
    access_expires_at: float
    session_expires_at: float


class AuthService:
    """持有 token-service 客户端与进程内会话；多副本部署需外置会话存储。"""

    def __init__(
        self,
        settings: Settings,
        *,
        verifier: JwtVerifier | None = None,
        oauth: OAuthClient | None = None,
        service_tokens: ServiceTokenClient | None = None,
    ):
        self.settings = settings
        self.enabled = settings.auth_enabled
        self.verifier = verifier or JwtVerifier(settings)
        self.oauth = oauth or OAuthClient(settings)
        self.service_tokens = service_tokens or ServiceTokenClient(settings)
        self._flows: dict[str, _Flow] = {}
        self._sessions: dict[str, _Session] = {}

    # ---- 浏览器登录 ----

    def begin_login(self, next_path: str) -> str:
        self._prune_flows()
        state = secrets.token_urlsafe(32)
        verifier = secrets.token_urlsafe(64)
        challenge = (
            base64.urlsafe_b64encode(hashlib.sha256(verifier.encode("utf-8")).digest())
            .rstrip(b"=")
            .decode("ascii")
        )
        self._flows[state] = _Flow(
            code_verifier=verifier,
            redirect_uri=self.settings.auth_redirect_uri,
            next_path=safe_next_path(next_path),
            expires_at=time.time() + _FLOW_TTL_SECONDS,
        )
        return self.oauth.authorize_url(
            state=state,
            code_challenge=challenge,
            redirect_uri=self.settings.auth_redirect_uri,
        )

    async def complete_login(self, *, code: str, state: str) -> tuple[str, str]:
        flow = self._flows.pop(state, None)
        if flow is None or flow.expires_at < time.time():
            raise AuthError("login state is invalid or expired")
        tokens = await self.oauth.exchange_code(
            code=code,
            code_verifier=flow.code_verifier,
            redirect_uri=flow.redirect_uri,
        )
        # 先校验 access token，确保 claims/audience/issuer 符合本服务要求，
        # 再创建会话；不能只信任 token 端点的返回。
        principal = await self.verifier.verify(tokens.access_token)
        session_id = self._create_session(principal, tokens)
        return session_id, flow.next_path

    def logout(self, session_id: str | None) -> None:
        if session_id:
            self._sessions.pop(session_id, None)

    # ---- 入站解析 ----

    async def resolve(self, request: Request) -> Principal | None:
        if not self.enabled:
            return None
        authorization = request.headers.get("authorization", "")
        if authorization.lower().startswith("bearer "):
            return await self.verifier.verify(authorization[7:].strip())
        session_id = request.cookies.get(self.settings.auth_cookie_name)
        if not session_id:
            return None
        return await self._resolve_session(session_id)

    async def _resolve_session(self, session_id: str) -> Principal | None:
        session = self._sessions.get(session_id)
        if session is None:
            return None
        now = time.time()
        if session.session_expires_at <= now:
            self._sessions.pop(session_id, None)
            return None
        if session.access_expires_at - 30 > now:
            return session.principal
        if not session.refresh_token:
            self._sessions.pop(session_id, None)
            return None
        try:
            tokens = await self.oauth.refresh(session.refresh_token)
            principal = await self.verifier.verify(tokens.access_token)
        except AuthError:
            self._sessions.pop(session_id, None)
            return None
        self._sessions[session_id] = _Session(
            principal=principal,
            refresh_token=tokens.refresh_token or session.refresh_token,
            access_expires_at=_access_deadline(principal, tokens),
            session_expires_at=session.session_expires_at,
        )
        return principal

    # ---- 权限 ----

    def is_admin(self, principal: Principal) -> bool:
        return principal.has_role(*self.settings.auth_admin_role_set)

    def permitted(self, path: str, principal: Principal) -> bool:
        if path == "/api/auth/diagnostics" or path.startswith(_ADMIN_PREFIXES) or _is_admin_page(
            path
        ):
            return self.is_admin(principal)
        if path in {"/api/chat", "/api/chat/feedback"} or path.startswith("/api/sessions/"):
            required = self.settings.auth_chat_scope_set
            return not required or principal.scopes.issuperset(required)
        return True

    # ---- 出站 ----

    async def outbound_token(self, principal: Principal | None) -> tuple[str, str]:
        """返回 (token, 来源)；优先透传调用方 token。"""
        if principal is not None and principal.token:
            return principal.token, "caller"
        return await self.service_tokens.get_token(), "service"

    async def diagnostics(self, principal: Principal | None) -> dict:
        try:
            token, source = await self.outbound_token(principal)
        except AuthError as exc:
            return {"token_ok": False, "error": str(exc)}
        body = {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {
                "protocolVersion": "2025-11-25",
                "capabilities": {},
                "clientInfo": {"name": "agentlab-diagnostics", "version": "0.1.0"},
            },
        }
        headers = {
            "Authorization": f"Bearer {token}",
            "Content-Type": "application/json",
            "Accept": "application/json, text/event-stream",
        }
        try:
            async with httpx.AsyncClient(
                timeout=self.settings.auth_http_timeout_seconds
            ) as client:
                response = await client.post(
                    self.settings.tool_gateway_url, json=body, headers=headers
                )
        except httpx.HTTPError as exc:
            logger.warning("gateway probe failed: %s", type(exc).__name__)
            return {
                "token_ok": True,
                "token_source": source,
                "gateway_ok": False,
                "error": type(exc).__name__,
            }
        return {
            "token_ok": True,
            "token_source": source,
            "gateway_ok": 200 <= response.status_code < 300,
            "gateway_status": response.status_code,
        }

    # ---- 内部 ----

    def _create_session(self, principal: Principal, tokens: TokenSet) -> str:
        self._prune_sessions()
        session_id = secrets.token_urlsafe(32)
        now = time.time()
        self._sessions[session_id] = _Session(
            principal=principal,
            refresh_token=tokens.refresh_token,
            access_expires_at=_access_deadline(principal, tokens),
            session_expires_at=now + self.settings.auth_session_ttl_seconds,
        )
        return session_id

    def _prune_flows(self) -> None:
        now = time.time()
        expired = [state for state, flow in self._flows.items() if flow.expires_at <= now]
        for state in expired:
            self._flows.pop(state, None)
        # 限制异常流量造成的内存增长。
        while len(self._flows) > 1000:
            self._flows.pop(next(iter(self._flows)), None)

    def _prune_sessions(self) -> None:
        now = time.time()
        expired = [
            sid for sid, session in self._sessions.items() if session.session_expires_at <= now
        ]
        for session_id in expired:
            self._sessions.pop(session_id, None)


def _access_deadline(principal: Principal, tokens: TokenSet) -> float:
    if principal.expires_at is not None:
        return float(principal.expires_at)
    return time.time() + tokens.expires_in


def safe_next_path(value: str | None) -> str:
    """只允许站内相对路径，避免登录回调成为开放重定向。"""
    if not value or not value.startswith("/") or value.startswith("//") or "\\" in value:
        return "/"
    return value


def get_principal(request: Request) -> Principal | None:
    return getattr(request.state, "principal", None)


def _is_admin_page(path: str) -> bool:
    return path == "/admin" or path.startswith("/admin/")
