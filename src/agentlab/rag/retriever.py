from dataclasses import dataclass, field
from typing import Protocol

from langchain_core.embeddings import Embeddings

from agentlab.models import Retrieved
from agentlab.rag.store import ChunkStore


@dataclass(frozen=True)
class RetrievalResult:
    chunks: list[Retrieved]
    citations: list[dict]
    context: str
    expanded_queries: list[str] = field(default_factory=list)
    mode: str = "vector"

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
        )


class QueryRetriever(Protocol):
    async def retrieve(
        self, query: str, top_k: int, threshold: float
    ) -> RetrievalResult: ...


class IndexableRetriever(QueryRetriever, Protocol):
    async def rebuild(self) -> None: ...


async def retrieve(
    query: str,
    embeddings: Embeddings,
    store: ChunkStore,
    top_k: int,
    threshold: float,
) -> RetrievalResult:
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
