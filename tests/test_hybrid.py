from agentlab.core.config import Settings
from agentlab.core.llm import HashEmbeddings
from agentlab.core.models import Chunk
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


def test_tokenize_drops_stopwords():
    assert tokenize("你是") == []
    assert tokenize("怎么退款") == ["退款"]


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


class ExplodingReranker:
    async def rerank(self, query, chunks, top_k):
        raise RuntimeError("boom")


async def test_rerank_exception_keeps_fused_order():
    store = await _store(
        {"a": "退款 3 到 7 个工作日", "b": "发票规则"}
    )
    embeddings = HashEmbeddings(16)
    baseline = HybridRetriever(_settings(), embeddings, store)
    await baseline.rebuild()
    expected = await baseline.retrieve("退款", top_k=2, threshold=0.0)

    retriever = HybridRetriever(
        _settings(), embeddings, store, reranker=ExplodingReranker()
    )
    await retriever.rebuild()
    result = await retriever.retrieve("退款", top_k=2, threshold=0.0)
    assert [r.doc_id for r in result.chunks] == [
        r.doc_id for r in expected.chunks
    ]
    assert "+rerank" not in result.mode


async def test_bm25_failure_falls_back_to_dense():
    store = await _store({"a": "退款 3 到 7 个工作日"})
    retriever = HybridRetriever(_settings(), HashEmbeddings(16), store)
    await retriever.rebuild()

    def boom(query, limit):
        raise RuntimeError("bm25 exploded")

    retriever._bm25_rows = boom  # type: ignore[method-assign]
    result = await retriever.retrieve("退款", top_k=2, threshold=0.0)
    assert result.chunks
    assert result.mode == "vector"


async def test_rebuild_failure_keeps_old_index():
    store = await _store({"a": "ThreadLocal 内存泄漏"})
    retriever = HybridRetriever(_settings(), HashEmbeddings(16), store)
    await retriever.rebuild()
    before = retriever._index

    async def boom():
        raise RuntimeError("store down")

    original = store.all_chunks
    store.all_chunks = boom  # type: ignore[method-assign]
    await retriever.rebuild()
    store.all_chunks = original  # type: ignore[method-assign]
    assert retriever._index is before
    result = await retriever.retrieve("ThreadLocal", top_k=2, threshold=0.0)
    assert any(row.doc_id == "a" for row in result.chunks)


class FixedDenseStore(InMemoryChunkStore):
    def __init__(self, dense):
        super().__init__()
        self.dense = dense

    async def search(self, query_embedding, k, threshold):
        return list(self.dense)


async def test_both_routes_outrank_single_route():
    from agentlab.core.models import Retrieved

    store = FixedDenseStore(
        [
            Retrieved("a", 0, "a", "章节", "发票规则", 0.9),
            Retrieved("b", 0, "b", "章节", "ThreadLocal 内存泄漏", 0.8),
        ]
    )
    embeddings = HashEmbeddings(16)
    for doc_id, text in (("a", "发票规则"), ("b", "ThreadLocal 内存泄漏")):
        chunk = Chunk(doc_id, 0, doc_id, "章节", text)
        await store.replace_doc(
            doc_id, doc_id, [chunk], [embeddings.embed_query(text)]
        )
    hybrid = HybridRetriever(_settings(rag_bm25_weight=0.4), embeddings, store)
    await hybrid.rebuild()
    result = await hybrid.retrieve("ThreadLocal", top_k=2, threshold=0.0)
    assert result.chunks[0].doc_id == "b"

    dense_only = HybridRetriever(
        _settings(rag_bm25_weight=0.0), embeddings, store
    )
    await dense_only.rebuild()
    result = await dense_only.retrieve("ThreadLocal", top_k=2, threshold=0.0)
    assert result.chunks[0].doc_id == "a"


async def test_adjacent_primary_pages_are_not_duplicated_as_neighbors():
    from agentlab.core.models import Retrieved

    chunks = [
        Chunk("d", index, "D", f"幻灯片 {index + 1}", f"第 {index + 1} 页内容")
        for index in range(5)
    ]
    primaries = [chunks[1], chunks[2], chunks[3]]
    store = FixedDenseStore(
        [
            Retrieved(
                row.doc_id,
                row.chunk_index,
                row.title,
                row.heading,
                row.content,
                0.9,
            )
            for row in primaries
        ]
    )
    embeddings = HashEmbeddings(16)
    await store.replace_doc(
        "d", "h", chunks, [embeddings.embed_query(c.content) for c in chunks]
    )
    retriever = HybridRetriever(_settings(), embeddings, store)
    await retriever.rebuild()
    result = await retriever.retrieve(
        "第 2 页内容", top_k=3, threshold=0.0, expand_neighbors=True
    )
    assert len(result.chunks) == 3
    related = [item for item in result.citations if item.get("related")]
    assert {item["heading"] for item in related} == {"幻灯片 1", "幻灯片 5"}
    for page in (2, 3, 4):
        assert result.context.count(f"第 {page} 页内容") == 1


async def test_unrelated_neighbor_page_is_gated_out():
    from agentlab.core.models import Retrieved

    chunks = [
        Chunk("d", 0, "D", "幻灯片 1", "完全无关的封面设计"),
        Chunk("d", 1, "D", "幻灯片 2", "ThreadLocal 内存泄漏"),
        Chunk("d", 2, "D", "幻灯片 3", "完全无关的财务内容"),
    ]
    primary = Retrieved("d", 1, "D", "幻灯片 2", "ThreadLocal 内存泄漏", 0.9)
    store = FixedDenseStore([primary])
    embeddings = HashEmbeddings(16)
    await store.replace_doc(
        "d", "h", chunks, [embeddings.embed_query(c.content) for c in chunks]
    )
    retriever = HybridRetriever(_settings(), embeddings, store)
    await retriever.rebuild()
    result = await retriever.retrieve(
        "ThreadLocal", top_k=1, threshold=0.0, expand_neighbors=True
    )
    assert len(result.citations) == 1
    assert "neighbors" not in result.mode


async def test_noise_filter_does_not_match_technical_titles():
    from agentlab.core.models import Retrieved

    chunks = [
        Chunk("d", 0, "D", "幻灯片 1 / Reference Types", "ThreadLocal 引用"),
        Chunk("d", 1, "D", "幻灯片 2", "ThreadLocal 内存泄漏"),
        Chunk("d", 2, "D", "幻灯片 3 / 目录服务设计", "ThreadLocal 目录服务"),
    ]
    primary = Retrieved("d", 1, "D", "幻灯片 2", "ThreadLocal 内存泄漏", 0.9)
    store = FixedDenseStore([primary])
    embeddings = HashEmbeddings(16)
    await store.replace_doc(
        "d", "h", chunks, [embeddings.embed_query(c.content) for c in chunks]
    )
    retriever = HybridRetriever(_settings(), embeddings, store)
    await retriever.rebuild()
    result = await retriever.retrieve(
        "ThreadLocal", top_k=1, threshold=0.0, expand_neighbors=True
    )
    related = {item["heading"] for item in result.citations if item.get("related")}
    assert "幻灯片 1 / Reference Types" in related
    assert "幻灯片 3 / 目录服务设计" in related


async def test_zero_min_overlap_disables_lexical_gate():
    from agentlab.core.models import Retrieved

    chunks = [
        Chunk("d", 0, "D", "幻灯片 1", "完全无关内容"),
        Chunk("d", 1, "D", "幻灯片 2", "ThreadLocal 内存泄漏"),
    ]
    primary = Retrieved("d", 1, "D", "幻灯片 2", "ThreadLocal 内存泄漏", 0.9)
    store = FixedDenseStore([primary])
    embeddings = HashEmbeddings(16)
    await store.replace_doc(
        "d", "h", chunks, [embeddings.embed_query(c.content) for c in chunks]
    )
    retriever = HybridRetriever(
        _settings(rag_neighbor_min_overlap=0.0), embeddings, store
    )
    await retriever.rebuild()
    result = await retriever.retrieve(
        "ThreadLocal", top_k=1, threshold=0.0, expand_neighbors=True
    )
    assert any(item.get("related") for item in result.citations)


async def test_noise_page_is_gated_out():
    from agentlab.core.models import Retrieved

    chunks = [
        Chunk("d", 0, "D", "幻灯片 1 / 目录：", "ThreadLocal 目录"),
        Chunk("d", 1, "D", "幻灯片 2", "ThreadLocal 内存泄漏"),
    ]
    primary = Retrieved("d", 1, "D", "幻灯片 2", "ThreadLocal 内存泄漏", 0.9)
    store = FixedDenseStore([primary])
    embeddings = HashEmbeddings(16)
    await store.replace_doc(
        "d", "h", chunks, [embeddings.embed_query(c.content) for c in chunks]
    )
    retriever = HybridRetriever(_settings(), embeddings, store)
    await retriever.rebuild()
    result = await retriever.retrieve(
        "ThreadLocal", top_k=1, threshold=0.0, expand_neighbors=True
    )
    assert len(result.citations) == 1


async def test_neighbor_page_chunks_are_merged_without_overlap():
    from agentlab.core.models import Retrieved

    marker = "这是切块重叠产生的重复文本" * 3
    chunks = [
        Chunk("d", 0, "D", "幻灯片 1", "第一页前文。" + marker),
        Chunk("d", 1, "D", "幻灯片 1", marker + "第一页后文。"),
        Chunk("d", 2, "D", "幻灯片 2", "主命中内容"),
    ]
    primary = Retrieved("d", 2, "D", "幻灯片 2", "主命中内容", 0.9)
    store = FixedDenseStore([primary])
    embeddings = HashEmbeddings(16)
    await store.replace_doc(
        "d", "h", chunks, [embeddings.embed_query(c.content) for c in chunks]
    )
    retriever = HybridRetriever(_settings(), embeddings, store)
    await retriever.rebuild()
    result = await retriever.retrieve(
        "第一页前文 主命中内容", top_k=1, threshold=0.0, expand_neighbors=True
    )
    assert len(result.chunks) == 1
    related = [item for item in result.citations if item.get("related")]
    assert len(related) == 1
    assert related[0]["content"].count(marker) == 1


async def test_neighbor_expansion_adds_adjacent_pages():
    from agentlab.core.models import Retrieved

    chunks = [
        Chunk("d", 0, "D", "幻灯片 1", "第 1 页内容"),
        Chunk("d", 1, "D", "幻灯片 2", "第 2 页内容"),
        Chunk("d", 2, "D", "幻灯片 3", "第 3 页内容"),
    ]
    primary = Retrieved("d", 1, "D", "幻灯片 2", "第 2 页内容", 0.9)
    store = FixedDenseStore([primary])
    embeddings = HashEmbeddings(16)
    await store.replace_doc(
        "d", "h", chunks, [embeddings.embed_query(c.content) for c in chunks]
    )
    retriever = HybridRetriever(_settings(), embeddings, store)
    await retriever.rebuild()

    # 默认不扩展：主命中与指标保持不变。
    plain = await retriever.retrieve("问题", top_k=1, threshold=0.0)
    assert len(plain.chunks) == 1
    assert plain.chunks[0].chunk_index == 1
    assert "neighbors" not in plain.mode

    expanded = await retriever.retrieve(
        "第 2 页内容", top_k=1, threshold=0.0, expand_neighbors=True
    )
    # 检索单元仍是 top_k；邻页只扩充 context/引用。
    assert len(expanded.chunks) == 1
    assert expanded.chunks[0].chunk_index == 1
    assert "幻灯片 1" in expanded.context
    assert "幻灯片 3" in expanded.context
    assert len(expanded.citations) == 3
    related = [item for item in expanded.citations if item.get("related")]
    assert len(related) == 2
    assert {item["heading"] for item in related} == {"幻灯片 1", "幻灯片 3"}
    assert "+neighbors" in expanded.mode

    # 页块数量上限生效（主命中 + 1 个邻页引用）。
    limited = HybridRetriever(
        _settings(rag_neighbor_max_chunks=1), embeddings, store
    )
    await limited.rebuild()
    capped = await limited.retrieve(
        "第 2 页内容", top_k=1, threshold=0.0, expand_neighbors=True
    )
    assert len(capped.chunks) == 1
    assert len(capped.citations) == 2

    # token 预算为 0 时整页跳过。
    tiny = HybridRetriever(
        _settings(rag_neighbor_max_tokens=1), embeddings, store
    )
    await tiny.rebuild()
    no_budget = await tiny.retrieve(
        "第 2 页内容", top_k=1, threshold=0.0, expand_neighbors=True
    )
    assert len(no_budget.chunks) == 1
    assert len(no_budget.citations) == 1
    assert "neighbors" not in no_budget.mode

    # 全局开关关闭时不扩展。
    disabled = HybridRetriever(
        _settings(rag_neighbor_expansion_enabled=False), embeddings, store
    )
    await disabled.rebuild()
    off = await disabled.retrieve(
        "第 2 页内容", top_k=1, threshold=0.0, expand_neighbors=True
    )
    assert len(off.chunks) == 1
    assert len(off.citations) == 1

    # 没有页码标记的块不触发扩展。
    no_page_chunks = [Chunk("n", 0, "N", "章节", "无页码内容")]
    no_page_primary = Retrieved("n", 0, "N", "章节", "无页码内容", 0.9)
    no_page_store = FixedDenseStore([no_page_primary])
    await no_page_store.replace_doc(
        "n",
        "h2",
        no_page_chunks,
        [embeddings.embed_query(c.content) for c in no_page_chunks],
    )
    no_page = HybridRetriever(_settings(), embeddings, no_page_store)
    await no_page.rebuild()
    result = await no_page.retrieve(
        "无页码内容", top_k=1, threshold=0.0, expand_neighbors=True
    )
    assert len(result.chunks) == 1
    assert "neighbors" not in result.mode
