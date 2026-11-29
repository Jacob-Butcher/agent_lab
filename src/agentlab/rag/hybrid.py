import asyncio
import logging
import re

import jieba
from langchain_core.embeddings import Embeddings
from rank_bm25 import BM25Okapi

from agentlab.config import Settings
from agentlab.models import Chunk, Retrieved
from agentlab.rag.expansion import QueryExpander
from agentlab.rag.rerank import Reranker
from agentlab.rag.retriever import RetrievalResult, retrieve
from agentlab.rag.store import ChunkStore

logger = logging.getLogger(__name__)

RRF_K = 60
_IDENTIFIER = re.compile(r"[a-z0-9_.#$/\-]+")
# 停用词不参与 BM25：否则「你是」这类短查询会命中所有含「你/是」的片段。
STOPWORDS = frozenset(
    """
    的 了 是 在 我 你 他 她 它 我们 你们 他们 和 与 或 也 都 就 而 及 等
    这 那 有 无 不 很 会 要 可以 怎么 什么 如何 为什么 哪 哪些 吗 呢 吧
    啊 呀 嘛 请 问 一下 一个 关于 对于 以及 是否 能否
    """.split()
)


def tokenize(text: str) -> list[str]:
    lowered = text.lower()
    tokens = [t.strip() for t in jieba.lcut_for_search(lowered) if t.strip()]
    tokens += _IDENTIFIER.findall(lowered)
    return [
        t
        for t in tokens
        if any(ch.isalnum() for ch in t) and t not in STOPWORDS
    ]


def _result(rows, expanded, mode) -> RetrievalResult:
    citations = [row.to_citation() for row in rows]
    context = "\n\n".join(
        f"[{row.doc_id}#{row.chunk_index}] {row.title} / {row.heading}\n{row.content}"
        for row in rows
    )
    return RetrievalResult(
        chunks=rows,
        citations=citations,
        context=context,
        expanded_queries=expanded,
        mode=mode,
    )


class HybridRetriever:
    def __init__(
        self,
        settings: Settings,
        embeddings: Embeddings,
        store: ChunkStore,
        expander: QueryExpander | None = None,
        reranker: Reranker | None = None,
    ) -> None:
        self.settings = settings
        self.embeddings = embeddings
        self.store = store
        self.expander = expander
        self.reranker = reranker
        self._index: tuple[list[Chunk], list[set[str]], BM25Okapi] | None = None
        self._lock = asyncio.Lock()

    async def rebuild(self) -> None:
        async with self._lock:
            try:
                chunks = await self.store.all_chunks()
                if not chunks:
                    self._index = None
                    return
                def _build() -> tuple[list[list[str]], list[set[str]]]:
                    corpus = [
                        tokenize(f"{c.title} {c.heading} {c.content}") for c in chunks
                    ]
                    return corpus, [set(tokens) for tokens in corpus]

                corpus, token_sets = await asyncio.to_thread(_build)
                bm25 = await asyncio.to_thread(BM25Okapi, corpus)
            except Exception:
                logger.warning(
                    "BM25 index rebuild failed, keeping old index", exc_info=True
                )
                return
            self._index = (chunks, token_sets, bm25)

    async def _expand(self, query: str) -> list[str]:
        if self.expander is None:
            return [query]
        try:
            expanded = await self.expander.expand(query)
        except Exception as exc:
            logger.warning("query expansion failed: %s", exc)
            return [query]
        deduped = [query]
        for item in expanded:
            if item.strip().lower() != query.strip().lower() and item not in deduped:
                deduped.append(item)
        return deduped

    def _bm25_rows(self, query: str, limit: int) -> list[Retrieved]:
        if self._index is None:
            return []
        chunks, token_sets, bm25 = self._index
        tokens = tokenize(query)
        if not tokens:
            return []
        query_terms = set(tokens)
        scores = bm25.get_scores(tokens)
        # 保留与查询至少共享一个 token 的 chunk：小语料下 BM25 IDF 可能为 0 或负，
        # 单看 score > 0 会漏掉精确命中。
        ranked = sorted(
            (
                (float(score), len(query_terms & token_set), chunk)
                for score, token_set, chunk in zip(
                    scores, token_sets, chunks, strict=True
                )
                if query_terms & token_set
            ),
            key=lambda item: (item[0], item[1]),
            reverse=True,
        )
        return [
            Retrieved(
                doc_id=chunk.doc_id,
                chunk_index=chunk.chunk_index,
                title=chunk.title,
                heading=chunk.heading,
                content=chunk.content,
                score=score,
            )
            for score, _overlap, chunk in ranked[:limit]
        ]

    async def retrieve(
        self, query: str, top_k: int, threshold: float
    ) -> RetrievalResult:
        expanded = await self._expand(query)
        hybrid = self.settings.hybrid_search_enabled
        if not hybrid and len(expanded) == 1:
            return await retrieve(
                query,
                self.embeddings,
                store=self.store,
                top_k=top_k,
                threshold=threshold,
            )

        weight = self.settings.rag_bm25_weight
        candidates = max(top_k, self.settings.rag_hybrid_candidates)
        fused: dict[tuple[str, int], dict] = {}
        used_bm25 = False

        for item in expanded:
            vector = await self.embeddings.aembed_query(item)
            dense_rows = await self.store.search(
                vector, k=candidates, threshold=threshold
            )
            for rank, row in enumerate(dense_rows, 1):
                entry = fused.setdefault(
                    (row.doc_id, row.chunk_index), {"row": row, "score": 0.0}
                )
                entry["score"] += (1.0 - weight) / (RRF_K + rank)
            if hybrid:
                try:
                    bm25_rows = await asyncio.to_thread(
                        self._bm25_rows, item, candidates
                    )
                except Exception:
                    logger.warning(
                        "BM25 search failed, using vector only", exc_info=True
                    )
                    bm25_rows = []
                if bm25_rows:
                    used_bm25 = True
                for rank, row in enumerate(bm25_rows, 1):
                    entry = fused.setdefault(
                        (row.doc_id, row.chunk_index), {"row": row, "score": 0.0}
                    )
                    entry["score"] += weight / (RRF_K + rank)

        ranked = sorted(fused.values(), key=lambda item: item["score"], reverse=True)
        rows = [
            Retrieved(
                doc_id=item["row"].doc_id,
                chunk_index=item["row"].chunk_index,
                title=item["row"].title,
                heading=item["row"].heading,
                content=item["row"].content,
                score=item["score"],
            )
            for item in ranked
        ]
        mode = "hybrid" if used_bm25 else "vector"
        if len(expanded) > 1:
            mode += "+expand"
        if self.reranker is not None and rows:
            limit = max(top_k, self.settings.rerank_candidates)
            try:
                rows = await self.reranker.rerank(query, rows[:limit], top_k=top_k)
            except Exception:
                logger.warning("rerank failed, keeping fused order", exc_info=True)
                rows = rows[:top_k]
            else:
                mode += "+rerank"
        else:
            rows = rows[:top_k]
        return _result(rows, expanded, mode)
