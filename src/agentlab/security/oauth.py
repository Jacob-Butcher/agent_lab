"""OAuth2 客户端：浏览器授权码交换与服务间 client_credentials。"""

import asyncio
import logging
import time
from dataclasses import dataclass
from urllib.parse import urlencode

import httpx

from agentlab.core.config import Settings
from agentlab.security.principal import AuthError

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class TokenSet:
    access_token: str
    refresh_token: str | None
    expires_in: int
    id_token: str | None = None


class OAuthClient:
    """public client（PKCE）：只做授权码交换与 refresh，不持有 client_secret。"""

    def __init__(self, settings: Settings, *, transport: httpx.AsyncBaseTransport | None = None):
        self._token_uri = settings.resolved_auth_token_uri
        self._authorize_uri = settings.resolved_auth_authorize_uri
        self._client_id = settings.auth_client_id
        self._scopes = settings.auth_scopes
        self._timeout = settings.auth_http_timeout_seconds
        self._transport = transport

    def authorize_url(self, *, state: str, code_challenge: str, redirect_uri: str) -> str:
        query = urlencode(
            {
                "response_type": "code",
                "client_id": self._client_id,
                "redirect_uri": redirect_uri,
                "scope": self._scopes,
                "state": state,
                "code_challenge": code_challenge,
                "code_challenge_method": "S256",
            }
        )
        return f"{self._authorize_uri}?{query}"

    async def exchange_code(
        self, *, code: str, code_verifier: str, redirect_uri: str
    ) -> TokenSet:
        return await self._request_token(
            {
                "grant_type": "authorization_code",
                "code": code,
                "redirect_uri": redirect_uri,
                "client_id": self._client_id,
                "code_verifier": code_verifier,
            }
        )

    async def refresh(self, refresh_token: str) -> TokenSet:
        return await self._request_token(
            {
                "grant_type": "refresh_token",
                "refresh_token": refresh_token,
                "client_id": self._client_id,
            }
        )

    async def _request_token(self, data: dict[str, str]) -> TokenSet:
        try:
            async with httpx.AsyncClient(
                transport=self._transport, timeout=self._timeout
            ) as client:
                response = await client.post(self._token_uri, data=data)
        except httpx.HTTPError as exc:
            logger.warning("token endpoint unavailable: %s", type(exc).__name__)
            raise AuthError("authorization server unavailable") from exc
        if response.status_code != 200:
            logger.warning("token endpoint rejected request: HTTP %s", response.status_code)
            raise AuthError("token request failed")
        try:
            payload = response.json()
            access_token = str(payload.get("access_token") or "")
            expires_in = int(payload.get("expires_in") or 300)
        except (ValueError, TypeError) as exc:
            raise AuthError("token response is invalid") from exc
        if not access_token:
            raise AuthError("token response has no access_token")
        return TokenSet(
            access_token=access_token,
            refresh_token=payload.get("refresh_token"),
            expires_in=expires_in,
            id_token=payload.get("id_token"),
        )


class ServiceTokenClient:
    """client_credentials token 缓存；在过期前 30 秒刷新。"""

    def __init__(self, settings: Settings, *, transport: httpx.AsyncBaseTransport | None = None):
        self._token_uri = settings.resolved_auth_token_uri
        self._client_id = settings.auth_service_client_id
        self._client_secret = settings.auth_service_client_secret
        self._scope = settings.auth_service_scope
        self._timeout = settings.auth_http_timeout_seconds
        self._transport = transport
        self._token = ""
        self._expires_at = 0.0
        self._lock = asyncio.Lock()

    async def get_token(self) -> str:
        if self._token and time.monotonic() < self._expires_at:
            return self._token
        async with self._lock:
            if self._token and time.monotonic() < self._expires_at:
                return self._token
            token, expires_in = await self._request_token()
            self._token = token
            # 提前 30 秒失效，避免请求在途中过期。
            self._expires_at = time.monotonic() + max(0, expires_in - 30)
            logger.info("obtained service token (expiresIn=%ss)", expires_in)
            return token

    async def _request_token(self) -> tuple[str, int]:
        try:
            async with httpx.AsyncClient(
                transport=self._transport, timeout=self._timeout
            ) as client:
                response = await client.post(
                    self._token_uri,
                    data={"grant_type": "client_credentials", "scope": self._scope},
                    auth=(self._client_id, self._client_secret),
                )
        except httpx.HTTPError as exc:
            logger.warning("service token endpoint unavailable: %s", type(exc).__name__)
            raise AuthError("authorization server unavailable") from exc
        if response.status_code != 200:
            logger.warning("service token rejected: HTTP %s", response.status_code)
            raise AuthError("service token request failed")
        try:
            payload = response.json()
            token = str(payload.get("access_token") or "")
            expires_in = int(payload.get("expires_in") or 300)
        except (ValueError, TypeError) as exc:
            raise AuthError("service token response is invalid") from exc
        if not token:
            raise AuthError("service token response has no access_token")
        return token, expires_in
