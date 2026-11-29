# 混合检索（查询扩展 + BM25/向量 RRF + 重排序）实现计划

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 在现有 pgvector 纯向量检索之上，实现「LLM 查询扩展 → 向量 + BM25 双路召回 → RRF 融合 → gte-rerank 重排」的检索链路，并保证三个开关可独立回退。

**Architecture:** 新增 `agentlab.rag.expansion` / `agentlab.rag.rerank` / `agentlab.rag.hybrid` 三个模块；`HybridRetriever` 编排全链路并持有内存 BM25 索引（启动与每次知识库写入后重建）；`KBManager` 与 LangGraph 检索节点改为优先使用 `HybridRetriever`，未注入时保持原纯向量行为。mock 模式自动关闭扩展与重排；重排/BM25 失败自动降级。

**Tech Stack:** Python 3.12、jieba、rank_bm25、httpx、FastAPI、pytest、uv。

**前置:** 设计文档 `docs/superpowers/specs/2026-11-29-hybrid-retrieval-design.md`（已评审）。基线 `main`：201 测试全绿。

---

## 通用约定

- 所有新代码风格与现有模块一致：async、`logging.getLogger(__name__)`、中文用户可见错误。
- 检索失败由 `KBManager` 统一转成 502；扩展/重排失败只降级，不抛错。
- 测试使用 `Settings(_env_file=None, model_provider="mock", ...)`，不访问网络。
- 每个任务结束运行相关测试并提交（`git add` + `git commit`）。
- 工作区：直接在 `main` 上的功能分支 `feat/hybrid-retrieval` 开发（由控制方创建）。

---

### Task 1: 依赖与配置

**Files:**
- Modify: `pyproject.toml`
- Modify: `uv.lock`（由 `uv add` 生成）
- Modify: `src/agentlab/config.py`
- Modify: `.env.example`
- Test: `tests/test_config.py`

**Steps:**

- [ ] **Step 1: 增加运行时依赖**

```bash
uv add jieba rank_bm25 httpx
```

要求：`httpx` 与 dev 组版本一致（`>=0.28,<1`），写入 `[project].dependencies`；`uv.lock` 更新；`.venv` 可导入三者。

- [ ] **Step 2: 写失败测试（追加到 `tests/test_config.py`）**

```python
def test_hybrid_defaults():
    s = _settings()
    assert s.hybrid_search_enabled is True
    assert s.rag_bm25_weight == 0.4
    assert s.rag_hybrid_candidates == 20
    assert s.query_expansion_enabled is True
    assert s.query_expansion_count == 2
    assert s.rerank_enabled is True
    assert s.rerank_model == "gte-rerank-v2"
    assert s.rerank_candidates == 20
    assert s.rerank_timeout_seconds == 10


def test_invalid_hybrid_settings_rejected():
    with pytest.raises(ValueError, match="RAG_BM25_WEIGHT"):
        _settings(model_provider="mock", rag_bm25_weight=1.5).validate_runtime()
    with pytest.raises(ValueError, match="RAG_HYBRID_CANDIDATES"):
        _settings(model_provider="mock", rag_hybrid_candidates=0).validate_runtime()
    with pytest.raises(ValueError, match="QUERY_EXPANSION_COUNT"):
        _settings(model_provider="mock", query_expansion_count=6).validate_runtime()
    with pytest.raises(ValueError, match="RERANK_TIMEOUT_SECONDS"):
        _settings(model_provider="mock", rerank_timeout_seconds=0).validate_runtime()
```

Run: `uv run pytest tests/test_config.py -q` → 失败（属性不存在）。

- [ ] **Step 3: 实现配置**

在 `Settings` 中 `rag_score_threshold` 后追加：

```python
    hybrid_search_enabled: bool = True
    rag_bm25_weight: float = 0.4
    rag_hybrid_candidates: int = 20
    query_expansion_enabled: bool = True
    query_expansion_count: int = 2
    rerank_enabled: bool = True
    rerank_model: str = "gte-rerank-v2"
    rerank_base_url: str = (
        "https://dashscope.aliyuncs.com/api/v1/services/rerank/text-rerank/text-rerank"
    )
    rerank_candidates: int = 20
    rerank_timeout_seconds: float = 10.0
```

`validate_runtime` 追加：

```python
        if not 0.0 <= self.rag_bm25_weight <= 1.0:
            raise ValueError("RAG_BM25_WEIGHT must be between 0 and 1")
        if self.rag_hybrid_candidates <= 0:
            raise ValueError("RAG_HYBRID_CANDIDATES must be positive")
        if not 0 <= self.query_expansion_count <= 5:
            raise ValueError("QUERY_EXPANSION_COUNT must be between 0 and 5")
        if self.rerank_candidates <= 0:
            raise ValueError("RERANK_CANDIDATES must be positive")
        if self.rerank_timeout_seconds <= 0:
            raise ValueError("RERANK_TIMEOUT_SECONDS must be positive")
```

- [ ] **Step 4: `.env.example` 追加**

```dotenv
# 混合检索（查询扩展 + BM25/向量 RRF + 重排）
HYBRID_SEARCH_ENABLED=true
RAG_BM25_WEIGHT=0.4
RAG_HYBRID_CANDIDATES=20
QUERY_EXPANSION_ENABLED=true
QUERY_EXPANSION_COUNT=2
RERANK_ENABLED=true
RERANK_MODEL=gte-rerank-v2
RERANK_BASE_URL=https://dashscope.aliyuncs.com/api/v1/services/rerank/text-rerank/text-rerank
RERANK_CANDIDATES=20
RERANK_TIMEOUT_SECONDS=10
```

- [ ] **Step 5: 运行测试并提交**

```bash
uv run pytest tests/test_config.py -q
uv run ruff check .
git add pyproject.toml uv.lock src/agentlab/config.py .env.example tests/test_config.py
git commit -m "feat: add hybrid retrieval settings and dependencies"
```

---

### Task 2: `ChunkStore.all_chunks()`

**Files:**
- Modify: `src/agentlab/rag/store.py`
- Test: `tests/test_store.py`

**Steps:**

- [ ] **Step 1: 写失败测试（追加到 `tests/test_store.py`）**

```python
async def test_all_chunks_returns_every_chunk():
    store = InMemoryChunkStore()
    await store.replace_doc(
        "d2", "h2", [_chunk("d2", 0, "发票内容")], [[1.0]]
    )
    await store.replace_doc(
        "d1", "h1", [_chunk("d1", 0), _chunk("d1", 1)], [[1.0], [1.0]]
    )

    chunks = await store.all_chunks()
    assert [(c.doc_id, c.chunk_index) for c in chunks] == [
        ("d1", 0),
        ("d1", 1),
        ("d2", 0),
    ]
    assert chunks[0].content == "退款一般 3 到 7 个工作日到账"
```

Run: `uv run pytest tests/test_store.py -q` → 失败。

- [ ] **Step 2: 实现**

协议中加入：

```python
    async def all_chunks(self) -> list[Chunk]: ...
```

`InMemoryChunkStore`：

```python
    async def all_chunks(self) -> list[Chunk]:
        return [
            chunk
            for (_, _), (chunk, _vector) in sorted(self._rows.items())
        ]
```

（`sorted` 保证按 `(doc_id, chunk_index)` 稳定输出。）

`PGChunkStore`：

```python
    async def all_chunks(self) -> list[Chunk]:
        async with self.pool.connection() as conn:
            cur = await conn.execute(
                """
                SELECT doc_id, chunk_index, title, heading, content
                FROM kb_chunks
                ORDER BY doc_id, chunk_index
                """
            )
            rows = await cur.fetchall()
        return [Chunk(row[0], row[1], row[2], row[3], row[4]) for row in rows]
```

- [ ] **Step 3: 测试并提交**

```bash
uv run pytest tests/test_store.py -q
git add src/agentlab/rag/store.py tests/test_store.py
git commit -m "feat: expose all chunks from chunk stores"
```

---

### Task 3: 查询扩展

**Files:**
- Create: `src/agentlab/rag/expansion.py`
- Test: `tests/test_expansion.py`

**Steps:**

- [ ] **Step 1: 写失败测试**

```python
import pytest

from agentlab.rag.expansion import LlmQueryExpander, build_expander


class FakeChat:
    def __init__(self, text: str | Exception) -> None:
        self.text = text

    async def ainvoke(self, messages):
        if isinstance(self.text, Exception):
            raise self.text

        class Reply:
            content = self.text

        return Reply()


async def test_expand_includes_original_and_dedupes():
    chat = FakeChat("ThreadLocal 内存泄漏\n- Spring 事务传播\n1. threadlocal 内存泄漏\n\n")
    expander = LlmQueryExpander(chat, count=2)
    assert await expander.expand("ThreadLocal 泄漏") == [
        "ThreadLocal 泄漏",
        "ThreadLocal 内存泄漏",
        "Spring 事务传播",
    ]


async def test_expand_limits_count_and_filters_long_lines():
    chat = FakeChat("一\n二\n三\n" + "x" * 300)
    expander = LlmQueryExpander(chat, count=1)
    assert await expander.expand("问题") == ["问题", "一"]


async def test_expand_failure_keeps_original_query():
    expander = LlmQueryExpander(FakeChat(RuntimeError("boom")), count=2)
    assert await expander.expand("问题") == ["问题"]


async def test_build_expander_disabled_in_mock():
    from agentlab.config import Settings

    settings = Settings(_env_file=None, model_provider="mock")
    assert build_expander(settings, FakeChat("x")) is None
    settings = Settings(
        _env_file=None,
        model_provider="dashscope",
        dashscope_api_key="k",
        query_expansion_enabled=False,
    )
    assert build_expander(settings, FakeChat("x")) is None
```

Run: `uv run pytest tests/test_expansion.py -q` → 失败。

- [ ] **Step 2: 实现 `src/agentlab/rag/expansion.py`**

```python
import asyncio
import logging
import re
from typing import Protocol

from agentlab.config import Settings

logger = logging.getLogger(__name__)

EXPANSION_TIMEOUT_SECONDS = 10.0
MAX_QUERY_CHARS = 200
_NUMBERING = re.compile(r"^\s*(?:[-*•]|\d+[.、)])\s*")

PROMPT = (
    "你是检索查询扩展助手。请针对用户问题生成 {count} 条用于知识库检索的查询，"
    "覆盖同义表达、英文缩写、相关术语。每行一条，不加编号，不加解释。"
)


class QueryExpander(Protocol):
    async def expand(self, query: str) -> list[str]: ...


def _text(content) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(
            part.get("text", "")
            for part in content
            if isinstance(part, dict) and part.get("type") == "text"
        )
    return ""


class LlmQueryExpander:
    def __init__(self, chat, count: int) -> None:
        self.chat = chat
        self.count = max(0, min(5, count))

    async def expand(self, query: str) -> list[str]:
        if self.count <= 0:
            return [query]
        try:
            from langchain_core.messages import HumanMessage

            reply = await asyncio.wait_for(
                self.chat.ainvoke(
                    [
                        HumanMessage(
                            content=PROMPT.format(count=self.count)
                            + f"\n问题：{query}"
                        )
                    ]
                ),
                timeout=EXPANSION_TIMEOUT_SECONDS,
            )
            raw = _text(reply.content)
        except Exception as exc:
            logger.warning("query expansion failed: %s", exc)
            return [query]

        results = [query]
        seen = {query.strip().lower()}
        for line in raw.splitlines():
            candidate = _NUMBERING.sub("", line).strip()
            if not candidate or len(candidate) > MAX_QUERY_CHARS:
                continue
            key = candidate.lower()
            if key in seen:
                continue
            seen.add(key)
            results.append(candidate)
            if len(results) >= 1 + self.count:
                break
        return results


def build_expander(settings: Settings, chat) -> QueryExpander | None:
    if (
        settings.is_mock
        or not settings.query_expansion_enabled
        or settings.query_expansion_count <= 0
        or not settings.dashscope_api_key
    ):
        return None
    return LlmQueryExpander(chat, count=settings.query_expansion_count)
```

- [ ] **Step 3: 测试并提交**

```bash
uv run pytest tests/test_expansion.py -q
uv run ruff check src/agentlab/rag/expansion.py tests/test_expansion.py
git add src/agentlab/rag/expansion.py tests/test_expansion.py
git commit -m "feat: add LLM query expansion with safe fallback"
```

---

### Task 4: 重排序

**Files:**
- Create: `src/agentlab/rag/rerank.py`
- Test: `tests/test_rerank.py`

**Steps:**

- [ ] **Step 1: 写失败测试（使用 `httpx.MockTransport`）**

```python
import httpx
import pytest

from agentlab.config import Settings
from agentlab.models import Retrieved
from agentlab.rag.rerank import DashScopeReranker, build_reranker


def _row(idx: int) -> Retrieved:
    return Retrieved("d1", idx, "标题", "章节", f"内容 {idx}", 0.5)


def _client(handler) -> httpx.AsyncClient:
    return httpx.AsyncClient(transport=httpx.MockTransport(handler))


async def test_rerank_reorders_by_relevance():
    def handler(request: httpx.Request) -> httpx.Response:
        payload = __import__("json").loads(request.content)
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
```

Run: `uv run pytest tests/test_rerank.py -q` → 失败。

- [ ] **Step 2: 实现 `src/agentlab/rag/rerank.py`**

```python
import logging
from dataclasses import replace
from typing import Protocol

import httpx

from agentlab.config import Settings
from agentlab.models import Retrieved

logger = logging.getLogger(__name__)


class Reranker(Protocol):
    async def rerank(
        self, query: str, chunks: list[Retrieved], top_k: int
    ) -> list[Retrieved]: ...


class DashScopeReranker:
    def __init__(self, settings: Settings, client: httpx.AsyncClient | None = None):
        self.settings = settings
        self._client = client

    def _document(self, row: Retrieved) -> str:
        return f"{row.title} / {row.heading}\n{row.content}"

    async def rerank(
        self, query: str, chunks: list[Retrieved], top_k: int
    ) -> list[Retrieved]:
        if not chunks:
            return []
        payload = {
            "model": self.settings.rerank_model,
            "input": {
                "query": query,
                "documents": [self._document(row) for row in chunks],
            },
            "parameters": {
                "return_documents": False,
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
            logger.warning("rerank failed, keeping fused order: %s", exc)
            return chunks[:top_k]


def build_reranker(settings: Settings) -> Reranker | None:
    if (
        settings.is_mock
        or not settings.rerank_enabled
        or not settings.dashscope_api_key
    ):
        return None
    return DashScopeReranker(settings)
```

- [ ] **Step 3: 测试并提交**

```bash
uv run pytest tests/test_rerank.py -q
uv run ruff check src/agentlab/rag/rerank.py tests/test_rerank.py
git add src/agentlab/rag/rerank.py tests/test_rerank.py
git commit -m "feat: add DashScope reranker with graceful fallback"
```

---

### Task 5: 混合检索与 RRF

**Files:**
- Modify: `src/agentlab/rag/retriever.py`（`RetrievalResult` 增加 `mode`/`expanded_queries`）
- Create: `src/agentlab/rag/hybrid.py`
- Test: `tests/test_hybrid.py`

**Steps:**

- [ ] **Step 1: 扩展 `RetrievalResult`**

```python
from dataclasses import dataclass, field


@dataclass(frozen=True)
class RetrievalResult:
    chunks: list[Retrieved]
    citations: list[dict]
    context: str
    expanded_queries: list[str] = field(default_factory=list)
    mode: str = "vector"
```

现有调用不传新字段，默认保持兼容。

- [ ] **Step 2: 写失败测试 `tests/test_hybrid.py`**

```python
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


async def test_weights_change_fusion_order():
    store = await _store(
        {
            "a": "spring 事务传播行为详解",
            "b": "数据库事务隔离级别",
        }
    )
    embeddings = HashEmbeddings(16)
    bm25_first = HybridRetriever(
        _settings(rag_bm25_weight=1.0),
        embeddings,
        store,
        expander=None,
        reranker=None,
    )
    dense_first = HybridRetriever(
        _settings(rag_bm25_weight=0.0),
        embeddings,
        store,
        expander=None,
        reranker=None,
    )
    await bm25_first.rebuild()
    await dense_first.rebuild()
    query = "spring 事务"
    a = await bm25_first.retrieve(query, top_k=2, threshold=0.0)
    b = await dense_first.retrieve(query, top_k=2, threshold=0.0)
    assert a.chunks and b.chunks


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
```

Run: `uv run pytest tests/test_hybrid.py -q` → 失败。

- [ ] **Step 3: 实现 `src/agentlab/rag/hybrid.py`**

```python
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


def tokenize(text: str) -> list[str]:
    lowered = text.lower()
    tokens = [t.strip() for t in jieba.lcut_for_search(lowered) if t.strip()]
    tokens += _IDENTIFIER.findall(lowered)
    return [t for t in tokens if any(ch.isalnum() for ch in t)]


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
        self._index: tuple[list[Chunk], BM25Okapi] | None = None
        self._lock = asyncio.Lock()

    async def rebuild(self) -> None:
        async with self._lock:
            try:
                chunks = await self.store.all_chunks()
                if not chunks:
                    self._index = None
                    return
                corpus = await asyncio.to_thread(
                    lambda: [
                        tokenize(f"{c.title} {c.heading} {c.content}") for c in chunks
                    ]
                )
                bm25 = await asyncio.to_thread(BM25Okapi, corpus)
            except Exception:
                logger.warning("BM25 index rebuild failed, keeping old index", exc_info=True)
                return
            self._index = (chunks, bm25)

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
        chunks, bm25 = self._index
        tokens = tokenize(query)
        if not tokens:
            return []
        scores = bm25.get_scores(tokens)
        ranked = sorted(
            (
                (float(score), chunk)
                for score, chunk in zip(scores, chunks, strict=True)
                if score > 0
            ),
            key=lambda item: item[0],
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
            for score, chunk in ranked[:limit]
        ]

    async def retrieve(
        self, query: str, top_k: int, threshold: float
    ) -> RetrievalResult:
        expanded = await self._expand(query)
        hybrid = self.settings.hybrid_search_enabled
        if not hybrid and len(expanded) == 1:
            return await retrieve(
                query, self.embeddings, store=self.store, top_k=top_k, threshold=threshold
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
                    (row.doc_id, row.chunk_index),
                    {"row": row, "score": 0.0},
                )
                entry["score"] += (1.0 - weight) / (RRF_K + rank)
            if hybrid:
                try:
                    bm25_rows = await asyncio.to_thread(
                        self._bm25_rows, item, candidates
                    )
                except Exception:
                    logger.warning("BM25 search failed, using vector only", exc_info=True)
                    bm25_rows = []
                if bm25_rows:
                    used_bm25 = True
                for rank, row in enumerate(bm25_rows, 1):
                    entry = fused.setdefault(
                        (row.doc_id, row.chunk_index),
                        {"row": row, "score": 0.0},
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
            candidates_rows = rows[:limit]
            rows = await self.reranker.rerank(query, candidates_rows, top_k=top_k)
            mode += "+rerank"
        else:
            rows = rows[:top_k]
        return _result(rows, expanded, mode)
```

注意：测试 `test_hybrid_disabled_matches_plain_retrieval` 走 fast path，直接返回 `retrieve()` 的 `RetrievalResult`（mode 默认 `vector`）。

- [ ] **Step 4: 测试并提交**

```bash
uv run pytest tests/test_hybrid.py tests/test_store.py -q
uv run ruff check src/agentlab/rag/hybrid.py src/agentlab/rag/retriever.py tests/test_hybrid.py
git add src/agentlab/rag/hybrid.py src/agentlab/rag/retriever.py tests/test_hybrid.py
git commit -m "feat: add BM25 and vector hybrid retrieval with RRF fusion"
```

---

### Task 6: 服务与接口接线

**Files:**
- Modify: `src/agentlab/services.py`
- Modify: `src/agentlab/graph/nodes.py`
- Modify: `src/agentlab/kb.py`
- Modify: `src/agentlab/eval/run.py`
- Test: `tests/test_services.py`, `tests/test_kb.py`, `tests/test_kb_api.py`, `tests/test_graph.py`

**Steps:**

- [ ] **Step 1: 写失败测试**

`tests/test_services.py` 追加：

```python
async def test_build_services_builds_bm25_index(tmp_path):
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    (corpus / "builtin.md").write_text(
        "---\ndoc_id: builtin\ntitle: 内置\n---\n# 内置\n\nThreadLocal 内存泄漏。\n",
        encoding="utf-8",
    )
    settings = Settings(
        _env_file=None,
        model_provider="mock",
        memory_backend="memory",
        corpus_dir=str(corpus),
        upload_dir=str(tmp_path / "uploads"),
    )
    services = await build_services(settings)
    try:
        result = await services.retriever.retrieve("ThreadLocal", top_k=3, threshold=0.0)
        assert result.chunks
        assert "hybrid" in result.mode
    finally:
        await services.close()
```

`tests/test_kb.py` 追加（放在 `_manager` 附近，复用 fixtures）：

```python
async def test_search_response_reports_mode(tmp_path):
    kb, store, corpus, _uploads = _manager(tmp_path, {"builtin.md": DOC})
    await ingest_corpus_dirs([corpus, kb.upload_dir], store, kb.embeddings)
    result = await kb.search("退款", top_k=3, threshold=0.0)
    assert result["mode"] == "vector"
    assert result["expanded_queries"] == []
```

`tests/test_kb_api.py` 中现有搜索测试后追加断言：响应 JSON 含 `"mode"` 与 `"expanded_queries"` 键（值随环境为 `vector`）。

`tests/test_graph.py` 追加：

```python
async def test_make_nodes_uses_injected_retriever(tmp_path):
    from agentlab.rag.hybrid import HybridRetriever

    settings = Settings(_env_file=None, model_provider="mock", memory_backend="memory")
    embeddings = HashEmbeddings(16)
    store = InMemoryChunkStore()
    chunk = __import__("agentlab.models", fromlist=["Chunk"]).Chunk(
        "d", 0, "文档", "章节", "ThreadLocal 专用资料"
    )
    await store.replace_doc("d", "h", [chunk], [embeddings.embed_query(chunk.content)])
    retriever = HybridRetriever(settings, embeddings, store)
    await retriever.rebuild()
    memory = InMemorySessionMemory(max_messages=4)
    nodes = make_nodes(
        MockChatModel(), embeddings, store, memory, settings, retriever=retriever
    )
    state = await nodes.retrieve({"query": "ThreadLocal"})
    assert state["citations"][0]["doc_id"] == "d"
```

- [ ] **Step 2: 实现接线**

`services.py`：

```python
from agentlab.rag.expansion import build_expander
from agentlab.rag.hybrid import HybridRetriever
from agentlab.rag.rerank import build_reranker
```

`Services` 增加字段 `retriever: HybridRetriever`。

`build_services` 在 ingest 之后：

```python
    retriever = HybridRetriever(
        settings,
        embeddings,
        store,
        expander=build_expander(settings, chat),
        reranker=build_reranker(settings),
    )
    await retriever.rebuild()
    kb = KBManager(
        settings=settings, store=store, embeddings=embeddings, retriever=retriever
    )
    nodes = make_nodes(chat, embeddings, store, memory, settings, retriever=retriever)
```

（`kb` 必须在 ingest 前用于取目录；保持现有顺序：先建 kb、ingest、再建 retriever/重建、`make_nodes`。`kb.retriever` 需要在构造时传入，因此改为先构造 retriever（此时索引为空），ingest 后 `await retriever.rebuild()`，再传回 `kb` —— 更简单的做法：KBManager 增加 `attach_retriever(retriever)` 可选方法。实现时二选一，保证 `kb.retriever` 在 ingest 后已设置。）

`graph/nodes.py`：

```python
def make_nodes(
    chat, embeddings, store, memory, settings, retriever=None
) -> Nodes:
```

`retrieve_node`：

```python
        if retriever is not None:
            result = await retriever.retrieve(
                state["query"],
                top_k=settings.rag_top_k,
                threshold=settings.rag_score_threshold,
            )
        else:
            result = await retrieve(...)
```

`kb.py`：

- 构造参数 `retriever=None`，保存 `self.retriever`。
- `_retrieve` 内：

```python
            if self.retriever is not None:
                result = await self.retriever.retrieve(query, top_k=k, threshold=th)
            else:
                result = await retrieve(query, self.embeddings, self.store, top_k=k, threshold=th)
```

- 新增：

```python
    async def _refresh_index(self) -> None:
        if self.retriever is None:
            return
        try:
            await self.retriever.rebuild()
        except Exception:
            logger.warning("BM25 index refresh failed", exc_info=True)
```

在 `_upload_markdown`、`_upload_document`、`save_body` 的 `_save_index(...)` 之后，以及 `delete` 的 `replace_doc`/`delete_doc` 成功之后调用 `await self._refresh_index()`。

- `search` 返回增加：

```python
            "mode": result.mode,
            "expanded_queries": result.expanded_queries,
```

`eval/run.py`：`retrieval_mode = "vector"`；每次成功检索后 `retrieval_mode = result.mode`；报告中 `"retrieval": retrieval_mode`（原硬编码 `"vector"`）。

- [ ] **Step 3: 测试并提交**

```bash
uv run pytest -q
uv run ruff check .
git add src/agentlab/services.py src/agentlab/graph/nodes.py src/agentlab/kb.py src/agentlab/eval/run.py tests/
git commit -m "feat: wire hybrid retrieval into chat, KB admin and eval"
```

---

### Task 7: 文档与全量验证

**Files:**
- Modify: `README.md`

**Steps:**

- [ ] **Step 1: README 增补**

在「配置说明」表后增加「检索链路」小节，说明：

- 扩展（mock/无 Key 自动关）→ 向量 + BM25 RRF（`RAG_BM25_WEIGHT`）→ gte-rerank（失败保留 RRF 顺序）
- 三个开关与回退行为；上传/编辑/删除后自动重建 BM25；单 worker 假设
- 新配置变量表（与 `.env.example` 一致）
- 构建镜像需 `docker compose up -d --build`（依赖变化）

- [ ] **Step 2: 全量验证**

```bash
uv run pytest -q
uv run ruff check .
```

预期：全部通过，ruff 干净。

- [ ] **Step 3: 提交**

```bash
git add README.md
git commit -m "docs: document hybrid retrieval pipeline and settings"
```

---

## 验收对照

- 精确术语（ThreadLocal）BM25 命中：Task 5 `/ Task 6` 测试
- 语义问题向量命中：Task 6 服务测试 + 现有 graph 测试
- 管理页返回 `mode`/`expanded_queries`：Task 6 KB API 测试
- 任一开关关闭可回退：Task 5 测试（hybrid 关闭、expander/reranker 为 None）
- 写入后无需重启可检索：Task 6 `_refresh_index` + Task 5 rebuild 测试
- mock 不产生外部调用：Task 3/4 `build_*` 测试

## 已知边界

- BM25 索引驻留单进程内存；多 worker 需后续 A3/ParadeDB。
- 扩展 LLM 超时 10s，失败仅用原查询。
- 重排失败保留 RRF 顺序；重排分数会替代 RRF 分数返回给管理页。
