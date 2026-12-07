"""JWKS + RS256 JWT 校验。"""

import asyncio
import logging
import time

import httpx
import jwt

from agentlab.core.config import Settings
from agentlab.security.principal import AuthError, Principal

logger = logging.getLogger(__name__)


class JwtVerifier:
    """缓存 token-service 的 JWKS，并按 kid 校验 access token。"""

    def __init__(self, settings: Settings, *, transport: httpx.AsyncBaseTransport | None = None):
        self._jwks_uri = settings.resolved_auth_jwks_uri
        self._issuer = settings.auth_issuer
        self._audience = settings.auth_audience
        self._timeout = settings.auth_http_timeout_seconds
        self._cache_seconds = settings.auth_jwks_cache_seconds
        self._transport = transport
        self._keys: dict[str, jwt.PyJWK] = {}
        self._fetched_at = 0.0
        self._lock = asyncio.Lock()

    async def verify(self, token: str) -> Principal:
        if not token:
            raise AuthError("missing access token")
        try:
            header = jwt.get_unverified_header(token)
        except jwt.PyJWTError as exc:
            raise AuthError("invalid access token") from exc
        if header.get("alg") != "RS256":
            raise AuthError("unsupported signing algorithm")
        kid = header.get("kid")
        if not kid:
            raise AuthError("token key id is missing")

        key = await self._key(kid, refresh=False)
        if key is None:
            key = await self._key(kid, refresh=True)
        if key is None:
            raise AuthError("unknown signing key")

        try:
            claims = jwt.decode(
                token,
                key.key,
                algorithms=["RS256"],
                audience=self._audience,
                issuer=self._issuer,
                leeway=30,
                options={"require": ["exp", "iss", "aud", "sub"]},
            )
        except jwt.ExpiredSignatureError as exc:
            raise AuthError("access token expired") from exc
        except jwt.InvalidTokenError as exc:
            # 不把 PyJWT 的细节回给客户端，避免泄露校验策略。
            raise AuthError("invalid access token") from exc
        return Principal.from_claims(claims, token=token)

    async def _key(self, kid: str, *, refresh: bool) -> jwt.PyJWK | None:
        if not refresh and self._is_fresh():
            return self._keys.get(kid)
        await self._load_keys(force=refresh)
        return self._keys.get(kid)

    def _is_fresh(self) -> bool:
        return bool(self._keys) and time.monotonic() - self._fetched_at < self._cache_seconds

    async def _load_keys(self, *, force: bool) -> None:
        async with self._lock:
            # 并发请求只让一个真正刷新；其他请求复用刚加载的结果。
            if not force and self._is_fresh():
                return
            if force and time.monotonic() - self._fetched_at < 5:
                return
            try:
                async with httpx.AsyncClient(
                    transport=self._transport, timeout=self._timeout
                ) as client:
                    response = await client.get(self._jwks_uri)
                response.raise_for_status()
                payload = response.json()
            except (httpx.HTTPError, ValueError) as exc:
                logger.warning("JWKS fetch failed: %s", type(exc).__name__)
                raise AuthError("unable to load signing keys") from exc

            keys: dict[str, jwt.PyJWK] = {}
            for item in payload.get("keys", []):
                kid = item.get("kid")
                if not kid or item.get("kty") != "RSA":
                    continue
                try:
                    keys[str(kid)] = jwt.PyJWK(item)
                except jwt.PyJWTError:
                    continue
            if not keys:
                raise AuthError("signing keys are empty")
            self._keys = keys
            self._fetched_at = time.monotonic()
