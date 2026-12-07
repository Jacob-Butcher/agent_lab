"""混合检索：向量与 BM25 双路召回，加权 RRF 融合后可选重排。"""

import asyncio
import logging
import re

import jieba
from langchain_core.embeddings import Embeddings
from rank_bm25 import BM25Okapi

from agentlab.core.config import Settings
from agentlab.core.models import Chunk, Retrieved
from agentlab.rag.expansion import QueryExpander
from agentlab.rag.pages import page_from_heading
from agentlab.rag.rerank import Reranker
from agentlab.rag.retriever import RetrievalResult, retrieve
from agentlab.rag.splitter import count_tokens
from agentlab.rag.store import ChunkStore

logger = logging.getLogger(__name__)

# RRF 常数 k=60：抑制高排名差异带来的分数抖动，是常见经验取值。
RRF_K = 60
_IDENTIFIER = re.compile(r"[a-z0-9_.#$/\-]+")
# 结构性页面标题（精确匹配标题段，避免误伤 "Reference Types"/"目录服务"）。
_NOISE_TITLES = frozenset(
    {
        "目录",
        "封面",
        "致谢",
        "谢谢",
        "参考文献",
        "参考资料",
        "agenda",
        "table of contents",
        "contents",
        "cover",
        "thank you",
        "thanks",
        "q&a",
        "q & a",
        "references",
        "bibliography",
        "acknowledgements",
        "acknowledgments",
    }
)
_NOISE_APPENDIX_RE = re.compile(
    r"^附录(?:\s*[A-Za-z0-9一二三四五六七八九十]+)?(?:[：:].*)?$"
)
# 停用词不参与 BM25：否则「你是」这类短查询会命中所有含「你/是」的片段。
STOPWORDS = frozenset(
    """
    的 了 是 在 我 你 他 她 它 我们 你们 他们 和 与 或 也 都 就 而 及 等
    这 那 有 无 不 很 会 要 可以 怎么 什么 如何 为什么 哪 哪些 吗 呢 吧
    啊 呀 嘛 请 问 一下 一个 关于 对于 以及 是否 能否
    """.split()
)


def tokenize(text: str) -> list[str]:
    """jieba 搜索模式分词 + 标识符提取，并过滤停用词与纯符号。"""
    lowered = text.lower()
    tokens = [t.strip() for t in jieba.lcut_for_search(lowered) if t.strip()]
    tokens += _IDENTIFIER.findall(lowered)
    return [
        t
        for t in tokens
        if any(ch.isalnum() for ch in t) and t not in STOPWORDS
    ]


def _is_noise_title(text: str) -> bool:
    """标题段是否恰好是目录/封面/致谢等结构页标题。"""
    cleaned = text.strip().lstrip("#").strip().strip("*_ ").rstrip("：:").lower()
    return cleaned in _NOISE_TITLES or bool(_NOISE_APPENDIX_RE.match(cleaned))


def _is_noise_page(heading: str, merged: str) -> bool:
    """按标题段和正文首个有效行判断结构页，避免子串误伤正常内容。"""
    for part in (heading or "").split(" / "):
        if _is_noise_title(part):
            return True
    for line in merged.splitlines():
        stripped = line.strip()
        if stripped:
            return _is_noise_title(stripped)
    return False


class HybridRetriever:
    """混合检索器：维护内存 BM25 索引，融合向量与 BM25 结果。"""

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
        self._index: tuple[
            list[Chunk], list[set[str]], BM25Okapi, dict[tuple[str, int], list[Chunk]]
        ] | None = None
        self._lock = asyncio.Lock()

    async def rebuild(self) -> None:
        """从存储拉取全部切块重建内存 BM25 索引，失败时保留旧索引。"""
        async with self._lock:
            try:
                chunks = await self.store.all_chunks()
                if not chunks:
                    self._index = None
                    return
                def _build() -> tuple[
                    list[list[str]], list[set[str]], dict[tuple[str, int], list[Chunk]]
                ]:
                    corpus = [
                        tokenize(f"{c.title} {c.heading} {c.content}") for c in chunks
                    ]
                    # 按 (doc_id, 页码) 归集带页码的块，供聊天时查找相邻页内容。
                    pages: dict[tuple[str, int], list[Chunk]] = {}
                    for chunk in chunks:
                        page = page_from_heading(chunk.heading)
                        if page is not None:
                            pages.setdefault((chunk.doc_id, page), []).append(chunk)
                    return corpus, [set(tokens) for tokens in corpus], pages

                corpus, token_sets, pages = await asyncio.to_thread(_build)
                bm25 = await asyncio.to_thread(BM25Okapi, corpus)
            except Exception:
                logger.warning(
                    "BM25 index rebuild failed, keeping old index", exc_info=True
                )
                return
            # 构建完成后一次性替换索引引用：读取方要么看到旧索引，要么看到新索引。
            self._index = (chunks, token_sets, bm25, pages)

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
        chunks, token_sets, bm25, _pages = self._index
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

    @staticmethod
    def _suffix_prefix_overlap(left: str, right: str) -> int:
        """求两段文本的最长「后缀=前缀」重叠长度（限制在 400 字符内）。

        切块器本身有 80 token 重叠；同页块合并时去掉重复尾部，避免把同一句
        在 context 里喂给模型两遍。至少 20 字符才视为重叠，防止误删标点。
        """
        limit = min(len(left), len(right), 400)
        for size in range(limit, 19, -1):
            if left.endswith(right[:size]):
                return size
        return 0

    def _merge_page_chunks(self, chunks: list[Chunk]) -> str:
        """把同一页的多个块按序合并，并去掉切块重叠产生的重复文本。"""
        merged = ""
        for chunk in sorted(chunks, key=lambda item: item.chunk_index):
            text = chunk.content.strip()
            if not text or text in merged:
                continue
            if merged:
                overlap = self._suffix_prefix_overlap(merged, text)
                if overlap:
                    text = text[overlap:].lstrip()
                if not text:
                    continue
                merged = f"{merged}\n{text}"
            else:
                merged = text
        return merged

    def _neighbor_blocks(
        self, rows: list[Retrieved], query: str
    ) -> list[Retrieved]:
        """为带页码的命中补充前/后各一页，按页合并并做相关性/预算过滤。

        邻页只用于组装聊天 context：不进入 ``chunks``/检索指标，不重复主命中
        所在页；结构性噪声页、与 query 无词项重叠的页会被丢弃，最后受
        ``RAG_NEIGHBOR_MAX_TOKENS`` 截断。
        """
        if self._index is None:
            return []
        query_terms = set(tokenize(query))
        if not query_terms:
            return []
        pages = self._index[3]
        primary_pages = set()
        for row in rows:
            page = page_from_heading(row.heading)
            if page is not None:
                primary_pages.add((row.doc_id, page))

        # 候选页 -> (最近距离, 首个来源主命中的顺序)，用于稳定排序。
        candidates: dict[tuple[str, int], tuple[int, int]] = {}
        for order, row in enumerate(rows):
            page = page_from_heading(row.heading)
            if page is None:
                continue
            for delta in (-1, 1):
                key = (row.doc_id, page + delta)
                if key in primary_pages or key not in pages:
                    continue
                previous = candidates.get(key)
                if previous is None or abs(delta) < previous[0]:
                    candidates[key] = (abs(delta), order)
        ordered = sorted(
            candidates.items(),
            key=lambda item: (item[1][0], item[1][1], item[0][0], item[0][1]),
        )

        blocks: list[Retrieved] = []
        used_tokens = 0
        for (doc_id, _page), _rank in ordered:
            if len(blocks) >= self.settings.rag_neighbor_max_chunks:
                break
            page_chunks = pages[(doc_id, _page)]
            first = min(page_chunks, key=lambda item: item.chunk_index)
            merged = self._merge_page_chunks(page_chunks)
            if not merged:
                continue
            if self.settings.rag_neighbor_skip_noise and _is_noise_page(
                first.heading or "", merged
            ):
                continue
            page_terms = set(tokenize(merged))
            overlap = len(query_terms & page_terms)
            if self.settings.rag_neighbor_min_overlap > 0:
                if overlap == 0:
                    continue
                if (
                    overlap / len(query_terms)
                    < self.settings.rag_neighbor_min_overlap
                ):
                    continue
            tokens = count_tokens(merged)
            # 超预算的页整页跳过，避免截出半页；后续更小的页仍可补充。
            if used_tokens + tokens > self.settings.rag_neighbor_max_tokens:
                continue
            blocks.append(
                Retrieved(
                    doc_id=doc_id,
                    chunk_index=first.chunk_index,
                    title=first.title,
                    heading=first.heading,
                    content=merged,
                    score=0.0,
                )
            )
            used_tokens += tokens
        return blocks

    def _with_neighbors(
        self,
        result: RetrievalResult,
        expand_neighbors: bool,
        query: str,
    ) -> RetrievalResult:
        """主命中与顺序保持不变；邻页只扩充 context 与引用，不扩充 chunks。

        这样检索单元仍是 top_k 条，评测/管理页看到的返回条数不变；邻页内容
        经过相关性过滤、按页合并、去重与 token 预算后再送入 LLM。
        """
        if (
            not expand_neighbors
            or not self.settings.rag_neighbor_expansion_enabled
            or not result.chunks
        ):
            return result
        blocks = self._neighbor_blocks(result.chunks, query)
        if not blocks:
            return result
        context = "\n\n".join(
            f"[{row.doc_id}#{row.chunk_index}] {row.title} / {row.heading}\n{row.content}"
            for row in [*result.chunks, *blocks]
        )
        citations = list(result.citations)
        for block in blocks:
            citation = block.to_citation()
            citation["related"] = True
            citations.append(citation)
        return RetrievalResult(
            chunks=list(result.chunks),
            citations=citations,
            context=context,
            expanded_queries=result.expanded_queries,
            mode=result.mode + "+neighbors",
            context_chunks=[*result.chunks, *blocks],
        )

    async def retrieve(
        self,
        query: str,
        top_k: int,
        threshold: float,
        *,
        expand_neighbors: bool = False,
    ) -> RetrievalResult:
        """执行检索：扩展查询、双路召回、加权 RRF 融合，并按需重排。"""
        expanded = await self._expand(query)
        hybrid = self.settings.hybrid_search_enabled
        if not hybrid and len(expanded) == 1:
            result = await retrieve(
                query,
                self.embeddings,
                store=self.store,
                top_k=top_k,
                threshold=threshold,
            )
            return self._with_neighbors(result, expand_neighbors, query)

        # 加权 RRF：向量路权重 (1-w)、BM25 路权重 w，每路按 weight/(k+rank) 累加。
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
        # 邻居扩展放在重排与 top_k 截断之后：只补充上下文，绝不改变主命中和指标。
        return self._with_neighbors(
            RetrievalResult.from_chunks(rows, mode=mode, expanded_queries=expanded),
            expand_neighbors,
            query,
        )
