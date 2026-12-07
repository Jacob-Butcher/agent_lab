"""基础向量检索与结果封装：定义检索协议、RetrievalResult 与单路向量检索。"""

from dataclasses import dataclass, field
from typing import Protocol

from langchain_core.embeddings import Embeddings

from agentlab.core.models import Retrieved
from agentlab.rag.store import ChunkStore


@dataclass(frozen=True)
class RetrievalResult:
    """检索结果的统一封装：切块、引用、拼接上下文与命中的查询模式。"""

    chunks: list[Retrieved]
    citations: list[dict]
    context: str
    expanded_queries: list[str] = field(default_factory=list)
    mode: str = "vector"
    # 实际送入 LLM 的块；开启邻页扩展时包含补充页，chunks 仍只保留主命中。
    context_chunks: list[Retrieved] = field(default_factory=list)

    @classmethod
    def from_chunks(
        cls,
        chunks: list[Retrieved],
        mode: str = "vector",
        expanded_queries: list[str] | None = None,
    ) -> "RetrievalResult":
        """由检索结果统一生成引用与上下文，避免多处重复拼接。"""
        citations = [row.to_citation() for row in chunks]
        context = "\n\n".join(
            f"[{row.doc_id}#{row.chunk_index}] {row.title} / {row.heading}\n{row.content}"
            for row in chunks
        )
        return cls(
            chunks=chunks,
            citations=citations,
            context=context,
            expanded_queries=list(expanded_queries or []),
            mode=mode,
            context_chunks=list(chunks),
        )


class QueryRetriever(Protocol):
    """只读检索协议，图节点与门面依赖它而非具体实现。"""

    async def retrieve(
        self,
        query: str,
        top_k: int,
        threshold: float,
        *,
        expand_neighbors: bool = False,
    ) -> RetrievalResult:
        """聊天节点默认开启；管理页预览不扩展，评测按页面 A/B 开关决定。"""
        ...


class IndexableRetriever(QueryRetriever, Protocol):
    """可重建内存索引的检索协议（如 BM25）。"""

    async def rebuild(self) -> None: ...


async def retrieve(
    query: str,
    embeddings: Embeddings,
    store: ChunkStore,
    top_k: int,
    threshold: float,
) -> RetrievalResult:
    """纯向量检索入口，按 (doc_id, chunk_index) 去重后封装结果。"""
    vector = await embeddings.aembed_query(query)
    rows = await store.search(vector, k=top_k, threshold=threshold)

    seen: set[tuple[str, int]] = set()
    unique: list[Retrieved] = []
    for row in rows:
        key = (row.doc_id, row.chunk_index)
        if key in seen:
            continue
        seen.add(key)
        unique.append(row)

    return RetrievalResult.from_chunks(unique)
