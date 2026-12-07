import httpx

from agentlab.app.main import create_app
from agentlab.app.services import build_services
from agentlab.core.config import Settings
from agentlab.eval import storage

HEADERS = {"X-Admin-Token": "test-token"}


async def _make_app(tmp_path):
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    (corpus / "a.md").write_text(
        "---\ndoc_id: a\ntitle: 文档A\n---\n# A\n\n内容 A。\n", encoding="utf-8"
    )
    (corpus / "b.md").write_text(
        "---\ndoc_id: b\ntitle: 文档B\n---\n# B\n\n内容 B。\n", encoding="utf-8"
    )
    settings = Settings(
        _env_file=None,
        model_provider="mock",
        memory_backend="memory",
        corpus_dir=str(corpus),
        upload_dir=str(tmp_path / "uploads"),
        eval_dir=str(tmp_path / "eval"),
        admin_token="test-token",
    )
    services = await build_services(settings)
    return create_app(settings=settings, services=services), services, settings


def _client(app):
    return httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    )


def _question(qid, qtype):
    return {
        "id": qid,
        "question": "问题？",
        "type": qtype,
        "relevant": [{"doc_id": "a", "page": 0}],
        "reference_answer": "答案",
        "notes": "",
    }


async def test_stats_requires_admin_token(tmp_path):
    app, services, _ = await _make_app(tmp_path)
    try:
        async with _client(app) as client:
            assert (await client.get("/api/stats/overview")).status_code == 401
            bad = await client.get(
                "/api/stats/overview", headers={"X-Admin-Token": "nope"}
            )
            assert bad.status_code == 401
    finally:
        await services.close()


async def test_stats_overview_counts(tmp_path):
    app, services, settings = await _make_app(tmp_path)
    try:
        storage.save_set(
            settings,
            "golden",
            [
                _question("q1", "factual"),
                _question("q2", "semantic"),
                _question("q3", "negative"),
            ],
        )
        storage.save_report(
            settings,
            "report-1",
            {
                "created_at": "2026-11-29T00:00:00+00:00",
                "retrieval": {"recall@1": 0.5},
                "answer": {"faithfulness": 0.9},
                "aggregate": {
                    "retrieval": {"recall@1": 0.5},
                    "answer": {"faithfulness": 0.9},
                    "by_type": {},
                },
            },
        )
        async with _client(app) as client:
            response = await client.get("/api/stats/overview", headers=HEADERS)
        assert response.status_code == 200
        payload = response.json()
        assert payload["kb"]["documents"] == 2
        assert payload["kb"]["chunks"] >= 2
        assert payload["eval"]["set_count"] == 1
        assert payload["eval"]["question_count"] == 3
        assert payload["eval"]["by_type"]["single_hop"] == 1
        assert payload["eval"]["by_type"]["multi_hop"] == 1
        assert payload["eval"]["by_type"]["negative"] == 1
        assert payload["eval"]["report_count"] == 1
        assert payload["eval"]["latest"]["name"] == "report-1"
        assert payload["services"]["hybrid"] is True
    finally:
        await services.close()


async def test_stats_degrades_when_eval_dir_broken(tmp_path, monkeypatch):
    app, services, _ = await _make_app(tmp_path)
    try:
        def boom(settings):
            raise PermissionError("Permission denied: 'data/eval/source'")

        monkeypatch.setattr("agentlab.api.stats.storage.list_sets", boom)
        async with _client(app) as client:
            response = await client.get("/api/stats/overview", headers=HEADERS)
        assert response.status_code == 200
        payload = response.json()
        assert payload["kb"]["documents"] == 2
        assert "Permission denied" in payload["eval"]["error"]
    finally:
        await services.close()
