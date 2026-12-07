import asyncio

import httpx

from agentlab.app.main import create_app
from agentlab.app.services import build_services
from agentlab.core.config import Settings

HEADERS = {"X-Admin-Token": "test-token"}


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


async def _wait_job(client, job_id, timeout=5.0):
    deadline = asyncio.get_running_loop().time() + timeout
    while asyncio.get_running_loop().time() < deadline:
        response = await client.get(f"/api/eval/jobs/{job_id}", headers=HEADERS)
        data = response.json()
        if data["status"] in {"done", "error"}:
            return data
        await asyncio.sleep(0.02)
    raise AssertionError("job did not finish")


async def test_eval_status_and_auth(tmp_path):
    app, services = await _make_app(tmp_path)
    try:
        async with _client(app) as client:
            assert (await client.get("/api/eval/status")).status_code == 401
            response = await client.get("/api/eval/status", headers=HEADERS)
        assert response.status_code == 200
        payload = response.json()
        assert "evalseed" in payload and "ragas" in payload
        assert payload["busy"] is False
    finally:
        await services.close()


async def test_eval_sets_crud(tmp_path):
    app, services = await _make_app(tmp_path)
    question = {
        "id": "q001",
        "question": "Q",
        "type": "factual",
        "relevant": [{"doc_id": "pdf-a", "page": 1}],
        "reference_answer": "A",
        "notes": "",
    }
    try:
        async with _client(app) as client:
            created = await client.put(
                "/api/eval/sets/golden", headers=HEADERS, json={"questions": [question]}
            )
            assert created.status_code == 200
            listed = await client.get("/api/eval/sets", headers=HEADERS)
            assert listed.json()["sets"][0]["name"] == "golden"
            fetched = await client.get("/api/eval/sets/golden", headers=HEADERS)
            assert fetched.json()["questions"][0]["id"] == "q001"
            deleted = await client.delete("/api/eval/sets/golden", headers=HEADERS)
            assert deleted.status_code == 200
            missing = await client.get("/api/eval/sets/golden", headers=HEADERS)
            assert missing.status_code == 404
    finally:
        await services.close()


async def test_put_set_preserves_created_at(tmp_path):
    app, services = await _make_app(tmp_path)
    question = {
        "id": "q001",
        "question": "Q",
        "type": "factual",
        "relevant": [{"doc_id": "pdf-a", "page": 1}],
        "reference_answer": "A",
        "notes": "",
    }
    try:
        async with _client(app) as client:
            first = await client.put(
                "/api/eval/sets/golden", headers=HEADERS, json={"questions": [question]}
            )
            created = first.json()["created_at"]
            edited = {**question, "question": "新问题"}
            second = await client.put(
                "/api/eval/sets/golden", headers=HEADERS, json={"questions": [edited]}
            )
            assert second.json()["created_at"] == created
            loaded = await client.get("/api/eval/sets/golden", headers=HEADERS)
            assert loaded.json()["questions"][0]["question"] == "新问题"
    finally:
        await services.close()


async def test_eval_generate_requires_dependencies(tmp_path, monkeypatch):
    app, services = await _make_app(tmp_path)
    try:
        async with _client(app) as client:
            monkeypatch.setattr(
                "agentlab.api.eval.evalseed_available", lambda: False
            )
            response = await client.post(
                "/api/eval/generate", headers=HEADERS, json={"n_pairs": 10}
            )
        assert response.status_code == 503
    finally:
        await services.close()


async def test_eval_auth_503_without_token(tmp_path):
    app, services = await _make_app(tmp_path, admin_token="")
    try:
        async with _client(app) as client:
            response = await client.get("/api/eval/status", headers=HEADERS)
        assert response.status_code == 503
    finally:
        await services.close()


async def test_eval_busy_returns_409(tmp_path):
    app, services = await _make_app(tmp_path)
    services.eval_jobs._busy = "existing"
    try:
        async with _client(app) as client:
            response = await client.post("/api/eval/fetch", headers=HEADERS)
        assert response.status_code == 409
    finally:
        services.eval_jobs._busy = None
        await services.close()


async def test_eval_job_404(tmp_path):
    app, services = await _make_app(tmp_path)
    try:
        async with _client(app) as client:
            response = await client.get("/api/eval/jobs/nope", headers=HEADERS)
        assert response.status_code == 404
    finally:
        await services.close()


async def test_eval_fetch_and_run_mock(tmp_path):
    app, services = await _make_app(tmp_path)
    document = """---
doc_id: policy
title: 政策
---
# 政策

## 第 1 页

退款政策内容。
"""
    try:
        await services.kb.upload("policy.md", document.encode())
        async with _client(app) as client:
            fetched = await client.post("/api/eval/fetch", headers=HEADERS)
            assert fetched.status_code == 202
            done = await _wait_job(client, fetched.json()["id"])
            assert done["status"] == "done"
            assert done["result"]["docs"][0]["doc_id"] == "policy"

            question = {
                "id": "q001",
                "question": "退款",
                "type": "factual",
                "relevant": [{"doc_id": "policy", "page": 1}],
                "reference_answer": "退款政策内容",
                "notes": "",
            }
            await client.put(
                "/api/eval/sets/golden", headers=HEADERS, json={"questions": [question]}
            )
            run = await client.post(
                "/api/eval/run",
                headers=HEADERS,
                json={
                    "set": "golden",
                    "top_k": 5,
                    "threshold": 0.0,
                    "judge": False,
                    "expand_neighbors": True,
                },
            )
            assert run.status_code == 202
            report = await _wait_job(client, run.json()["id"])
            assert report["status"] == "done"
            assert report["result"]["config"]["judge"] is False
            assert report["result"]["config"]["expand_neighbors"] is True
            assert report["result"]["per_question"]

            reports = await client.get("/api/eval/reports", headers=HEADERS)
            assert reports.json()["reports"]
            detail = await client.get(
                f"/api/eval/reports/{run.json()['id']}", headers=HEADERS
            )
            assert detail.status_code == 200
    finally:
        await services.close()


async def test_eval_run_judge_requires_key(tmp_path):
    app, services = await _make_app(tmp_path)
    question = {
        "id": "q001",
        "question": "Q",
        "type": "factual",
        "relevant": [],
        "reference_answer": "A",
        "notes": "",
    }
    try:
        async with _client(app) as client:
            await client.put(
                "/api/eval/sets/golden", headers=HEADERS, json={"questions": [question]}
            )
            response = await client.post(
                "/api/eval/run", headers=HEADERS, json={"set": "golden", "judge": True}
            )
        assert response.status_code == 400
    finally:
        await services.close()


async def test_eval_page_served(tmp_path):
    app, services = await _make_app(tmp_path)
    try:
        async with _client(app) as client:
            page = await client.get("/admin/eval")
            kb = await client.get("/admin/kb")
        assert page.status_code == 200
        assert "RAG 评测" in page.text
        assert 'id="gen-btn"' in page.text
        assert 'id="neighbor-expand"' in page.text
        for element_id in (
            "edit-set",
            "edit-set-select",
            "load-set-btn",
            "add-question-btn",
            "save-edits-btn",
            "delete-set-btn",
            "edit-questions",
        ):
            assert f'id="{element_id}"' in page.text
        for function_name in (
            "loadSetForEdit",
            "saveEditedSet",
            "deleteEditedSet",
            "collectEditedQuestions",
            "parseRelevant",
        ):
            assert function_name in page.text
        assert "innerHTML" not in page.text
        assert 'href="/admin/eval"' in kb.text
    finally:
        await services.close()
