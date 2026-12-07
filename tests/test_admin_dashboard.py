import httpx

from agentlab.app.main import create_app
from agentlab.app.services import build_services
from agentlab.core.config import Settings


async def _make_app(tmp_path, admin_token="test-token"):
    settings = Settings(
        _env_file=None,
        model_provider="mock",
        memory_backend="memory",
        corpus_dir="data/corpus",
        upload_dir=str(tmp_path / "uploads"),
        eval_dir=str(tmp_path / "eval"),
        admin_token=admin_token,
    )
    services = await build_services(settings)
    return create_app(settings=settings, services=services), services


def _client(app):
    return httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    )


async def test_dashboard_page_served(tmp_path):
    app, services = await _make_app(tmp_path)
    try:
        async with _client(app) as client:
            page = await client.get("/admin")
            assert page.status_code == 200
            assert "运营总览" in page.text
            slash = await client.get("/admin/")
            assert slash.status_code == 200
            assert "运营总览" in slash.text
            assert 'href="/admin/kb"' in page.text
            assert 'href="/admin/eval"' in page.text
            assert "innerHTML" not in page.text
            assert "/api/stats/overview" in page.text
            assert "?doc=" in page.text
            assert "?set=" in page.text
            assert "?report=" in page.text
            kb = await client.get("/admin/kb")
            ev = await client.get("/admin/eval")
            assert 'href="/admin"' in kb.text
            assert 'href="/admin"' in ev.text
            missing = await client.get("/admin/nope")
            assert missing.status_code == 404
    finally:
        await services.close()


async def test_admin_pages_handle_deep_links(tmp_path):
    app, services = await _make_app(tmp_path)
    try:
        async with _client(app) as client:
            kb = await client.get("/admin/kb")
            ev = await client.get("/admin/eval")
        assert "URLSearchParams" in kb.text
        assert 'get("doc")' in kb.text
        assert "URLSearchParams" in ev.text
        assert 'get("set")' in ev.text
        assert 'get("report")' in ev.text
        assert "loadReport" in ev.text
        assert "innerHTML" not in kb.text
        assert "innerHTML" not in ev.text
    finally:
        await services.close()
