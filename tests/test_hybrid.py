from agentlab.config import Settings
from agentlab.llm import HashEmbeddings
from agentlab.models import Chunk
from agentlab.rag.hybrid import HybridRetriever, tokenize
from agentlab.rag.store import InMemoryChunkStore


def _settings(**kwargs) -> Settings:
    base = dict(
        _env_file=None,
        model_provider="mock",
        rag_bm25_weight=0.4,
        rag_hybrid_candidates=10,
        rerank_candidates=10,
    )
    base.update(kwargs)
    return Settings(**base)


async def _store(texts: dict[str, str]) -> InMemoryChunkStore:
    store = InMemoryChunkStore()
    embeddings = HashEmbeddings(16)
    for doc_id, text in texts.items():
        chunk = Chunk(doc_id, 0, doc_id, "章节", text)
        vector = embeddings.embed_query(text)
        await store.replace_doc(doc_id, doc_id, [chunk], [vector])
    return store


def test_tokenize_keeps_identifiers_and_chinese():
    tokens = tokenize("ThreadLocal 内存泄漏 spring.transaction")
    assert "threadlocal" in tokens
    assert "spring.transaction" in tokens
    assert "内存" in tokens


async def test_bm25_hits_exact_identifier():
    store = await _store(
        {
            "a": "讨论垃圾回收与堆内存调优",
            "b": "ThreadLocal 使用后必须 remove，否则内存泄漏",
        }
    )
    retriever = HybridRetriever(
        _settings(), HashEmbeddings(16), store, expander=None, reranker=None
    )
    await retriever.rebuild()
    result = await retriever.retrieve("ThreadLocal 内存泄漏", top_k=2, threshold=0.0)
    assert result.chunks[0].doc_id == "b"
    assert result.mode == "hybrid"


async def test_hybrid_disabled_matches_plain_retrieval():
    from agentlab.rag.retriever import retrieve

    embeddings = HashEmbeddings(16)
    store = await _store({"a": "退款 3 到 7 个工作日", "b": "发票规则"})
    retriever = HybridRetriever(
        _settings(hybrid_search_enabled=False),
        embeddings,
        store,
        expander=None,
        reranker=None,
    )
    await retriever.rebuild()
    result = await retriever.retrieve("退款", top_k=2, threshold=0.0)
    plain = await retrieve("退款", embeddings, store, top_k=2, threshold=0.0)
    assert [r.doc_id for r in result.chunks] == [r.doc_id for r in plain.chunks]
    assert result.mode == "vector"


async def test_rebuild_sees_new_chunks():
    store = await _store({"a": "旧内容"})
    embeddings = HashEmbeddings(16)
    retriever = HybridRetriever(
        _settings(), embeddings, store, expander=None, reranker=None
    )
    await retriever.rebuild()
    chunk = Chunk("new", 0, "新", "章节", "ThreadLocal 专用文档")
    await store.replace_doc(
        "new", "h", [chunk], [embeddings.embed_query(chunk.content)]
    )
    await retriever.rebuild()
    result = await retriever.retrieve("ThreadLocal", top_k=5, threshold=0.0)
    assert any(row.doc_id == "new" for row in result.chunks)


class FakeExpander:
    async def expand(self, query: str) -> list[str]:
        return [query, "第二查询"]


class FakeReranker:
    def __init__(self) -> None:
        self.calls = 0

    async def rerank(self, query, chunks, top_k):
        self.calls += 1
        return list(reversed(chunks))[:top_k]


async def test_expansion_and_rerank_are_used_and_reported():
    store = await _store({"a": "退款 3 到 7 个工作日", "b": "发票规则"})
    reranker = FakeReranker()
    retriever = HybridRetriever(
        _settings(),
        HashEmbeddings(16),
        store,
        expander=FakeExpander(),
        reranker=reranker,
    )
    await retriever.rebuild()
    result = await retriever.retrieve("退款", top_k=2, threshold=0.0)
    assert result.expanded_queries == ["退款", "第二查询"]
    assert "expand" in result.mode and "rerank" in result.mode
    assert reranker.calls == 1
