"""检索重排：支持 DashScope 与 SiliconFlow 重排接口，按相关性重排候选并可失败降级。"""

import logging
from dataclasses import replace
from typing import Protocol

import httpx

from agentlab.core.config import Settings
from agentlab.core.models import Retrieved

logger = logging.getLogger(__name__)


class Reranker(Protocol):
    """重排协议：对候选切块重新打分排序。"""

    async def rerank(self, query: str, chunks: list[Retrieved], top_k: int) -> list[Retrieved]: ...


def _document(row: Retrieved) -> str:
    return f"{row.title} / {row.heading}\n{row.content}"


async def _post_json(
    settings: Settings,
    client: httpx.AsyncClient | None,
    payload: dict,
    headers: dict[str, str],
) -> httpx.Response:
    if client is not None:
        return await client.post(settings.rerank_base_url, json=payload, headers=headers)
    async with httpx.AsyncClient(timeout=settings.rerank_timeout_seconds) as new_client:
        return await new_client.post(
            settings.rerank_base_url, json=payload, headers=headers
        )


def _ordered_by_score(
    results: list[dict],
    chunks: list[Retrieved],
    score_key: str,
    *,
    top_k: int,
) -> list[Retrieved]:
    ordered: list[Retrieved] = []
    for item in sorted(
        results, key=lambda row: float(row.get(score_key, 0.0)), reverse=True
    ):
        index = int(item.get("index", -1))
        if 0 <= index < len(chunks):
            score = float(item.get(score_key, 0.0))
            ordered.append(replace(chunks[index], score=score))
    return ordered[:top_k] if ordered else chunks[:top_k]


class DashScopeReranker:
    """DashScope gte-rerank 客户端，任何失败都退回传入顺序。"""

    def __init__(self, settings: Settings, client: httpx.AsyncClient | None = None):
        self.settings = settings
        self._client = client

    async def rerank(self, query: str, chunks: list[Retrieved], top_k: int) -> list[Retrieved]:
        """重排候选并返回前 top_k；失败时返回原始顺序。"""
        if not chunks:
            return []
        # DashScope 原生重排接口的请求结构：input.query + input.documents，top_n 截断。
        payload = {
            "model": self.settings.rerank_model,
            "input": {
                "query": query,
                "documents": [_document(row) for row in chunks],
            },
            "parameters": {
                "return_documents": False,
                # top_n 至少为 1 且不超过候选数，避免请求空结果或越界。
                "top_n": max(1, min(top_k, len(chunks))),
            },
        }
        headers = {"Authorization": f"Bearer {self.settings.resolved_rerank_api_key}"}
        try:
            response = await _post_json(self.settings, self._client, payload, headers)
            response.raise_for_status()
            results = response.json()["output"]["results"]
            return _ordered_by_score(results, chunks, "relevance_score", top_k=top_k)
        except Exception as exc:
            # 重排失败不致命：保留上游 RRF 顺序，保证检索仍可用。
            logger.warning("rerank failed, keeping fused order: %s", exc)
            return chunks[:top_k]


class SiliconFlowReranker:
    """SiliconFlow /v1/rerank 客户端（BGE CrossEncoder 等），失败退回传入顺序。"""

    def __init__(self, settings: Settings, client: httpx.AsyncClient | None = None):
        self.settings = settings
        self._client = client

    async def rerank(self, query: str, chunks: list[Retrieved], top_k: int) -> list[Retrieved]:
        """重排候选并返回前 top_k；失败时返回原始顺序。"""
        if not chunks:
            return []
        # SiliconFlow 重排接口的请求结构：model + query + documents，平铺参数。
        payload = {
            "model": self.settings.rerank_model,
            "query": query,
            "documents": [_document(row) for row in chunks],
            "top_n": max(1, min(top_k, len(chunks))),
            "return_documents": False,
        }
        headers = {"Authorization": f"Bearer {self.settings.resolved_rerank_api_key}"}
        try:
            response = await _post_json(self.settings, self._client, payload, headers)
            response.raise_for_status()
            results = response.json().get("results") or []
            return _ordered_by_score(results, chunks, "relevance_score", top_k=top_k)
        except Exception as exc:
            logger.warning("rerank failed, keeping fused order: %s", exc)
            return chunks[:top_k]


def build_reranker(settings: Settings) -> Reranker | None:
    """按配置构建重排器；mock、关闭或无 Key 时返回 None。"""
    if (
        settings.is_mock
        or not settings.rerank_enabled
        or not settings.resolved_rerank_api_key
    ):
        return None
    if settings.rerank_provider == "siliconflow":
        return SiliconFlowReranker(settings)
    return DashScopeReranker(settings)
