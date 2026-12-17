"""认证服务：登录 flow、会话刷新、权限矩阵与出站 token。"""

import time
from urllib.parse import parse_qs, urlparse

import httpx
import pytest

from agentlab.core.config import Settings
from agentlab.security.oauth import ServiceTokenClient, TokenSet
from agentlab.security.principal import AuthError, Principal
from agentlab.security.service import AuthService, safe_next_path


def _settings(**overrides):
    values = {
        "_env_file": None,
        "auth_enabled": True,
        "auth_issuer": "http://issuer.test",
        "auth_audience": "agentlab-mcp",
        "auth_redirect_uri": "http://localhost:8080/callback",
        "auth_admin_roles": "SUPPORT",
        "auth_chat_scopes": "tools:read",
        "auth_service_client_secret": "secret",
    }
    values.update(overrides)
    return Settings(**values)


class FakeOAuth:
    def __init__(self):
        self.refreshes = 0

    def authorize_url(self, *, state, code_challenge, redirect_uri):
        return (
            f"http://issuer.test/oauth2/authorize?state={state}"
            f"&code_challenge={code_challenge}&redirect_uri={redirect_uri}"
        )

    async def exchange_code(self, *, code, code_verifier, redirect_uri):
        return TokenSet(access_token="access-1", refresh_token="refresh-1", expires_in=900)

    async def refresh(self, refresh_token):
        self.refreshes += 1
        return TokenSet(access_token="access-2", refresh_token="refresh-2", expires_in=900)


class FakeVerifier:
    def __init__(self, *, expired=False):
        self.expired = expired

    async def verify(self, token):
        return Principal(
            subject="alice",
            roles=frozenset({"SUPPORT"}),
            scopes=frozenset({"tools:read"}),
            token=token,
            expires_at=time.time() + (-60 if self.expired else 900),
        )


class FakeServiceTokens:
    async def get_token(self):
        return "service-token"


def _service(verifier=None, oauth=None):
    return AuthService(
        _settings(),
        verifier=verifier or FakeVerifier(),
        oauth=oauth or FakeOAuth(),
        service_tokens=FakeServiceTokens(),
    )


async def test_login_flow_creates_session_and_returns_next_path():
    oauth = FakeOAuth()
    service = _service(oauth=oauth)

    url = service.begin_login("/admin/kb")
    state = parse_qs(urlparse(url).query)["state"][0]
    session_id, next_path = await service.complete_login(code="code", state=state)

    assert next_path == "/admin/kb"
    principal = await service._resolve_session(session_id)
    assert principal is not None
    assert principal.subject == "alice"


async def test_login_rejects_reused_state():
    service = _service()
    url = service.begin_login("/")
    state = parse_qs(urlparse(url).query)["state"][0]
    await service.complete_login(code="code", state=state)

    with pytest.raises(AuthError, match="state"):
        await service.complete_login(code="code", state=state)


async def test_expired_session_refreshes_access_token():
    oauth = FakeOAuth()
    service = _service(oauth=oauth, verifier=FakeVerifier(expired=True))

    url = service.begin_login("/")
    state = parse_qs(urlparse(url).query)["state"][0]
    session_id, _ = await service.complete_login(code="code", state=state)
    principal = await service._resolve_session(session_id)

    assert principal is not None
    assert oauth.refreshes == 1
    assert service._sessions[session_id].refresh_token == "refresh-2"


async def test_permission_matrix_uses_roles_and_scopes():
    service = _service()
    admin = Principal("alice", roles=frozenset({"SUPPORT"}), scopes=frozenset({"tools:read"}))
    user = Principal("bob", roles=frozenset(), scopes=frozenset({"tools:read"}))

    assert service.permitted("/api/chat", user)
    assert service.permitted("/api/chat/feedback", user)
    assert service.permitted("/api/sessions/s1/messages", user)
    assert not service.permitted("/api/kb/docs", user)
    assert service.permitted("/api/kb/docs", admin)
    assert service.permitted("/admin/kb", admin)
    assert service.permitted("/", user)


async def test_chat_scope_is_required_when_configured():
    service = AuthService(
        _settings(auth_chat_scopes="tickets:write"),
        verifier=FakeVerifier(),
        oauth=FakeOAuth(),
        service_tokens=FakeServiceTokens(),
    )
    user = Principal("bob", scopes=frozenset({"tools:read"}))

    assert not service.permitted("/api/chat", user)
    assert not service.permitted("/api/chat/feedback", user)


def test_safe_next_path_blocks_open_redirects():
    assert safe_next_path("/admin/kb") == "/admin/kb"
    assert safe_next_path("//evil.example") == "/"
    assert safe_next_path("https://evil.example") == "/"
    assert safe_next_path("/\\evil") == "/"
    assert safe_next_path(None) == "/"


async def test_outbound_token_prefers_caller_token():
    service = _service()
    caller = Principal("alice", token="user-token")

    assert await service.outbound_token(caller) == ("user-token", "caller")
    assert await service.outbound_token(None) == ("service-token", "service")


class TestServiceTokenClient:
    def _client(self, expires_in=3600):
        calls = []

        def handler(request: httpx.Request) -> httpx.Response:
            calls.append(request)
            return httpx.Response(
                200,
                json={
                    "access_token": f"service-{len(calls)}",
                    "expires_in": expires_in,
                    "token_type": "Bearer",
                },
            )

        client = ServiceTokenClient(
            _settings(), transport=httpx.MockTransport(handler)
        )
        return client, calls

    async def test_caches_until_expiry(self):
        client, calls = self._client()

        assert await client.get_token() == "service-1"
        assert await client.get_token() == "service-1"
        assert len(calls) == 1
        assert calls[0].headers["authorization"].startswith("Basic ")

    async def test_refreshes_when_within_skew(self):
        client, calls = self._client(expires_in=10)

        assert await client.get_token() == "service-1"
        assert await client.get_token() == "service-2"
        assert len(calls) == 2
