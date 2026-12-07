"""检索重排：调用 DashScope text-rerank，按相关性重排候选并可失败降级。"""

import logging
from dataclasses import replace
from typing import Protocol

import httpx

from agentlab.core.config import Settings
from agentlab.core.models import Retrieved

logger = logging.getLogger(__name__)


class Reranker(Protocol):
    """重排协议：对候选切块重新打分排序。"""

    async def rerank(
        self, query: str, chunks: list[Retrieved], top_k: int
    ) -> list[Retrieved]: ...


class DashScopeReranker:
    """DashScope gte-rerank 客户端，任何失败都退回传入顺序。"""

    def __init__(self, settings: Settings, client: httpx.AsyncClient | None = None):
        self.settings = settings
        self._client = client

    def _document(self, row: Retrieved) -> str:
        return f"{row.title} / {row.heading}\n{row.content}"

    async def rerank(
        self, query: str, chunks: list[Retrieved], top_k: int
    ) -> list[Retrieved]:
        """重排候选并返回前 top_k；失败时返回原始顺序。"""
        if not chunks:
            return []
        # DashScope 原生重排接口的请求结构：input.query + input.documents，top_n 截断。
        payload = {
            "model": self.settings.rerank_model,
            "input": {
                "query": query,
                "documents": [self._document(row) for row in chunks],
            },
            "parameters": {
                "return_documents": False,
                # top_n 至少为 1 且不超过候选数，避免请求空结果或越界。
                "top_n": max(1, min(top_k, len(chunks))),
            },
        }
        headers = {"Authorization": f"Bearer {self.settings.dashscope_api_key}"}
        try:
            if self._client is not None:
                response = await self._client.post(
                    self.settings.rerank_base_url, json=payload, headers=headers
                )
            else:
                async with httpx.AsyncClient(
                    timeout=self.settings.rerank_timeout_seconds
                ) as client:
                    response = await client.post(
                        self.settings.rerank_base_url,
                        json=payload,
                        headers=headers,
                    )
            response.raise_for_status()
            results = response.json()["output"]["results"]
            ordered: list[Retrieved] = []
            for item in sorted(
                results, key=lambda r: float(r["relevance_score"]), reverse=True
            ):
                index = int(item["index"])
                if 0 <= index < len(chunks):
                    ordered.append(
                        replace(chunks[index], score=float(item["relevance_score"]))
                    )
            if not ordered:
                return chunks[:top_k]
            return ordered[:top_k]
        except Exception as exc:
            # 重排失败不致命：保留上游 RRF 顺序，保证检索仍可用。
            logger.warning("rerank failed, keeping fused order: %s", exc)
            return chunks[:top_k]


def build_reranker(settings: Settings) -> Reranker | None:
    """按配置构建重排器；mock、关闭或无 Key 时返回 None。"""
    if (
        settings.is_mock
        or not settings.rerank_enabled
        or not settings.dashscope_api_key
    ):
        return None
    return DashScopeReranker(settings)
