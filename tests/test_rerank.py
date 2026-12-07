import json

import httpx
import pytest

from agentlab.core.config import Settings
from agentlab.core.models import Retrieved
from agentlab.rag.rerank import DashScopeReranker, build_reranker


def _row(idx: int) -> Retrieved:
    return Retrieved("d1", idx, "标题", "章节", f"内容 {idx}", 0.5)


def _client(handler) -> httpx.AsyncClient:
    return httpx.AsyncClient(transport=httpx.MockTransport(handler))


async def test_rerank_reorders_by_relevance():
    def handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content)
        assert payload["model"] == "gte-rerank-v2"
        assert payload["parameters"]["top_n"] == 2
        assert request.headers["Authorization"] == "Bearer key"
        return httpx.Response(
            200,
            json={
                "output": {
                    "results": [
                        {"index": 2, "relevance_score": 0.9},
                        {"index": 0, "relevance_score": 0.4},
                        {"index": 1, "relevance_score": 0.1},
                    ]
                }
            },
        )

    settings = Settings(
        _env_file=None,
        model_provider="dashscope",
        dashscope_api_key="key",
        rerank_candidates=3,
    )
    reranker = DashScopeReranker(settings, client=_client(handler))
    rows = await reranker.rerank("问题", [_row(0), _row(1), _row(2)], top_k=2)
    assert [r.chunk_index for r in rows] == [2, 0]
    assert rows[0].score == pytest.approx(0.9)


async def test_rerank_failure_keeps_order():
    def handler(request):
        raise httpx.ConnectError("boom", request=request)

    settings = Settings(
        _env_file=None, model_provider="dashscope", dashscope_api_key="key"
    )
    reranker = DashScopeReranker(settings, client=_client(handler))
    rows = await reranker.rerank("问题", [_row(0), _row(1)], top_k=1)
    assert [r.chunk_index for r in rows] == [0]


async def test_build_reranker_disabled_in_mock():
    settings = Settings(_env_file=None, model_provider="mock")
    assert build_reranker(settings) is None
