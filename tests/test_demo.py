import httpx

from agentlab.app.main import create_app
from agentlab.app.services import build_services
from agentlab.core.config import Settings


async def test_index_page_is_served():
    settings = Settings(
        _env_file=None, model_provider="mock", memory_backend="memory", demo_dir="demo"
    )
    services = await build_services(settings)
    app = create_app(settings=settings, services=services)
    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as client:
            response = await client.get("/")
        assert response.status_code == 200
        assert "Java 专家" in response.text
        assert 'href="/admin"' in response.text
        assert "参考来源" in response.text
        assert 'id="source-modal"' in response.text
        assert "openSource" in response.text
        assert "renderMarkdown" in response.text
        assert "loadHistory" in response.text
        assert "/api/sessions/" in response.text
        assert "innerHTML" not in response.text
    finally:
        await services.close()
