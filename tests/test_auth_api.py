"""FastAPI 认证接入：401/403、权限矩阵、登录回调和 Cookie。"""

import httpx
import pytest

from agentlab.app.main import create_app
from agentlab.app.services import build_services
from agentlab.core.config import Settings
from agentlab.security.principal import Principal


def _settings(**overrides):
    values = {
        "_env_file": None,
        "model_provider": "mock",
        "memory_backend": "memory",
        "store_backend": "memory",
        "ingest_on_startup": False,
        "auth_enabled": True,
        "auth_issuer": "http://issuer.test",
        "auth_audience": "agentlab-mcp",
        "auth_admin_roles": "SUPPORT",
    }
    values.update(overrides)
    return Settings(**values)


class FakeAuth:
    enabled = True

    def __init__(self, settings: Settings):
        self.settings = settings

    async def resolve(self, request):
        header = request.headers.get("authorization", "")
        if not header.lower().startswith("bearer "):
            return None
        token = header[7:].strip()
        if token == "admin":
            return Principal(
                "alice",
                roles=frozenset({"SUPPORT"}),
                scopes=frozenset({"tools:read", "tickets:write"}),
                token=token,
            )
        if token == "user":
            return Principal(
                "bob", roles=frozenset(), scopes=frozenset({"tools:read"}), token=token
            )
        return None

    def permitted(self, path, principal):
        admin_path = (
            path == "/api/auth/diagnostics"
            or path.startswith(("/api/kb", "/api/eval", "/api/stats"))
            or path == "/admin"
            or path.startswith("/admin/")
        )
        return not admin_path or "SUPPORT" in principal.roles

    def is_admin(self, principal):
        return "SUPPORT" in principal.roles

    def begin_login(self, next_path):
        return f"http://issuer.test/oauth2/authorize?state=state-1&next={next_path}"

    async def complete_login(self, *, code, state):
        return "session-1", "/"

    def logout(self, session_id):
        return None

    async def diagnostics(self, principal):
        return {"token_source": "caller", "gateway_ok": True, "gateway_status": 200}


@pytest.fixture
async def app():
    settings = _settings()
    services = await build_services(settings)
    application = create_app(settings=settings, services=services, auth=FakeAuth(settings))
    yield application
    await services.close()


async def _client(app):
    return httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app),
        base_url="http://test",
        follow_redirects=False,
    )


async def test_root_redirects_anonymous_to_login(app):
    async with await _client(app) as client:
        root = await client.get("/")
        login = await client.get("/login")
    assert root.status_code == 302
    assert root.headers["location"] == "/login"
    assert login.status_code == 200
    assert "统一认证登录" in login.text


async def test_root_serves_demo_after_login(app):
    async with await _client(app) as client:
        root = await client.get("/", headers={"Authorization": "Bearer admin"})
        login = await client.get("/login", headers={"Authorization": "Bearer admin"})
    assert root.status_code == 200
    assert "Java 专家" in root.text
    assert login.status_code == 302
    assert login.headers["location"] == "/"


async def test_chat_requires_authentication(app):
    async with await _client(app) as client:
        response = await client.post(
            "/api/chat", json={"session_id": "session-1234", "message": "hi"}
        )
    assert response.status_code == 401
    assert response.headers["www-authenticate"] == "Bearer"


async def test_chat_accepts_authenticated_user(app):
    async with await _client(app) as client:
        response = await client.post(
            "/api/chat",
            json={"session_id": "session-1234", "message": "退款"},
            headers={"Authorization": "Bearer user"},
        )
    assert response.status_code == 200
    assert "event: done" in response.text


async def test_session_history_is_scoped_to_principal(app):
    body = {"session_id": "session-1234", "message": "退款"}
    async with await _client(app) as client:
        await client.post("/api/chat", json=body, headers={"Authorization": "Bearer admin"})
        mine = await client.get(
            "/api/sessions/session-1234/messages",
            headers={"Authorization": "Bearer admin"},
        )
        other = await client.get(
            "/api/sessions/session-1234/messages",
            headers={"Authorization": "Bearer user"},
        )
    assert len(mine.json()["messages"]) == 2
    assert other.json()["messages"] == []


async def test_admin_api_requires_admin_role(app):
    async with await _client(app) as client:
        forbidden = await client.get(
            "/api/kb/docs", headers={"Authorization": "Bearer user"}
        )
        allowed = await client.get(
            "/api/kb/docs", headers={"Authorization": "Bearer admin"}
        )
    assert forbidden.status_code == 403
    assert allowed.status_code == 200


async def test_admin_page_redirects_to_login(app):
    async with await _client(app) as client:
        response = await client.get("/admin/kb")
        forbidden = await client.get("/admin/kb", headers={"Authorization": "Bearer user"})
    assert response.status_code == 302
    assert response.headers["location"].startswith("/auth/login?next=")
    assert forbidden.status_code == 403


async def test_auth_me_reports_identity(app):
    async with await _client(app) as client:
        missing = await client.get("/auth/me")
        current = await client.get("/auth/me", headers={"Authorization": "Bearer admin"})
    assert missing.status_code == 401
    assert current.status_code == 200
    assert current.json()["enabled"] is True
    assert current.json()["user"]["subject"] == "alice"


async def test_login_redirects_to_authorization_server(app):
    async with await _client(app) as client:
        response = await client.get("/auth/login?next=/admin/kb")
    assert response.status_code == 302
    assert response.headers["location"].startswith("http://issuer.test/oauth2/authorize")


async def test_callback_sets_http_only_cookie(app):
    async with await _client(app) as client:
        response = await client.get("/callback?code=code-1&state=state-1")
    assert response.status_code == 302
    cookie = response.headers["set-cookie"].lower()
    assert "agentlab_session=session-1" in cookie
    assert "httponly" in cookie
    assert "samesite=lax" in cookie


async def test_logout_also_leaves_authorization_server(app):
    async with await _client(app) as client:
        response = await client.get("/auth/logout")
    assert response.status_code == 302
    assert response.headers["location"] == "http://issuer.test/logout"
    assert "agentlab_session=" in response.headers["set-cookie"]


async def test_diagnostics_is_admin_only(app):
    async with await _client(app) as client:
        forbidden = await client.get(
            "/api/auth/diagnostics", headers={"Authorization": "Bearer user"}
        )
        allowed = await client.get(
            "/api/auth/diagnostics", headers={"Authorization": "Bearer admin"}
        )
    assert forbidden.status_code == 403
    assert allowed.status_code == 200
    assert allowed.json()["gateway_ok"] is True


async def test_disabled_auth_reports_disabled_and_stays_open():
    settings = _settings(auth_enabled=False)
    app = create_app(settings=settings, auth=None)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as client:
        me = await client.get("/auth/me")
        root = await client.get("/")
        login = await client.get("/login")
        chat = await client.post(
            "/api/chat", json={"session_id": "session-1234", "message": "hi"}
        )
    assert me.status_code == 200
    assert me.json() == {"enabled": False}
    assert root.status_code == 200
    assert "Java 专家" in root.text
    assert login.status_code == 302
    assert login.headers["location"] == "/"
    assert chat.status_code in (200, 503)
