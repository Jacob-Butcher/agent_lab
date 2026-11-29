"""知识库门面。

对外暴露稳定的 ``KBManager``：列表、详情、检索等读操作在此实现，
上传/保存/删除等写操作委托给 ``DocumentService``，磁盘细节由 ``KbFiles`` 承担。
读操作不加锁、写操作串行化，依靠单事件循环获得最终一致的读取视图。
"""

import asyncio
import logging
import sys
from pathlib import Path

from langchain_core.embeddings import Embeddings

from agentlab.config import Settings
from agentlab.kb.documents import DocumentService
from agentlab.kb.errors import KbError
from agentlab.kb.files import KbFiles
from agentlab.models import DocInfo
from agentlab.parsing.images import ImageOcr, build_ocr
from agentlab.rag.retriever import IndexableRetriever, RetrievalResult, retrieve
from agentlab.rag.store import ChunkStore

PREVIEW_CHARS = 200

logger = logging.getLogger(__name__)

# 兼容旧用法：历史上向量检索函数是 ``agentlab.kb.retrieve`` 模块级名字，
# 测试会在运行时 monkeypatch 它。包化后在此把引用挂回包命名空间，
# 并在 ``_retrieve`` 调用时动态读取，保证旧的替换钩子继续生效。
sys.modules[__package__].retrieve = retrieve


def _active_retrieve():
    """返回当前生效的向量检索函数，优先读取包命名空间中的（可能被替换的）版本。"""
    package = sys.modules.get(__package__)
    return getattr(package, "retrieve", retrieve) if package is not None else retrieve


class KBManager:
    """知识库门面：协调文件层与文档写服务，提供列表、详情与检索能力。

    写操作由 ``asyncio.Lock`` 串行化，读操作不加锁；所有协程运行在同一事件循环，
    因此无锁读取磁盘是安全的，代价只是读取视图的最终一致性。
    """

    def __init__(
        self,
        settings: Settings,
        store: ChunkStore,
        embeddings: Embeddings,
        ocr: ImageOcr | None = None,
        retriever: IndexableRetriever | None = None,
    ) -> None:
        self.settings = settings
        self.store = store
        self.embeddings = embeddings
        self.retriever = retriever
        self.ocr = build_ocr(settings) if ocr is None else ocr
        self.files = KbFiles(settings)
        self._lock = asyncio.Lock()
        self.documents = DocumentService(
            settings,
            store,
            embeddings,
            self.files,
            self.ocr,
            self._lock,
            self._refresh_index,
        )

    @property
    def corpus_dir(self) -> Path:
        """内置语料目录（只读）。"""
        return self.files.corpus_dir

    @property
    def upload_dir(self) -> Path:
        """上传文档目录（只读）。"""
        return self.files.upload_dir

    async def list_docs(self) -> list[dict]:
        """列出索引中的文档，并用磁盘文件补充来源与更新时间。"""
        infos: list[DocInfo] = await self.store.list_docs()
        files = self.files.file_index()
        docs: list[dict] = []
        for info in infos:
            entry = files.get(info.doc_id)
            docs.append(
                {
                    "doc_id": info.doc_id,
                    "title": info.title,
                    "chunks": info.chunks,
                    "source": entry[1] if entry else "uploads",
                    "updated_at": self.files.iso(entry[0].stat().st_mtime)
                    if entry
                    else None,
                }
            )
        return docs

    async def get_doc(self, doc_id: str) -> dict:
        """读取单篇文档的元数据与正文；不存在时抛 404。"""
        entry = self.files.file_index().get(doc_id)
        if entry is None:
            raise KbError(404, f"文档不存在：{doc_id}")
        path, source = entry
        metadata, body = self.files.read(path)
        return {
            "doc_id": doc_id,
            "title": str(metadata.get("title") or doc_id),
            "body": body,
            "source": source,
        }

    async def upload(
        self,
        filename: str,
        data: bytes,
        overwrite: bool = False,
        doc_id: str | None = None,
    ) -> dict:
        """上传文档（Markdown 或其它格式），委托给文档写服务。"""
        return await self.documents.upload(
            filename, data, overwrite=overwrite, doc_id=doc_id
        )

    async def save_body(self, doc_id: str, body: str) -> dict:
        """保存文档正文，委托给文档写服务。"""
        return await self.documents.save_body(doc_id, body)

    async def delete(self, doc_id: str) -> dict:
        """删除上传文档（必要时回退到内置版本），委托给文档写服务。"""
        return await self.documents.delete(doc_id)

    async def _retrieve(
        self,
        query: str,
        top_k: int | None,
        threshold: float | None,
    ) -> tuple[RetrievalResult, int, float]:
        """执行检索：清洗空查询、钳制参数，并把失败统一映射为 502。"""
        query = query.strip()
        if not query:
            raise KbError(400, "检索问题不能为空")
        k = max(1, min(20, top_k if top_k is not None else self.settings.rag_top_k))
        th = threshold if threshold is not None else self.settings.rag_score_threshold
        th = max(0.0, min(1.0, th))
        try:
            if self.retriever is not None:
                result = await self.retriever.retrieve(query, top_k=k, threshold=th)
            else:
                retrieve_fn = _active_retrieve()
                result = await retrieve_fn(
                    query, self.embeddings, self.store, top_k=k, threshold=th
                )
            return result, k, th
        except Exception as exc:
            logger.warning("retrieval failed", exc_info=True)
            raise KbError(502, "检索失败，请检查 embedding 配置或稍后重试") from exc

    async def _refresh_index(self) -> None:
        """重建检索索引；在调用时读取 ``retriever``，以兼容构造后再注入的用法。"""
        if self.retriever is None:
            return
        try:
            await self.retriever.rebuild()
        except Exception:
            logger.warning("BM25 index refresh failed", exc_info=True)

    async def retrieve_full(
        self,
        query: str,
        top_k: int | None = None,
        threshold: float | None = None,
    ) -> RetrievalResult:
        """返回完整切块（不截断），用于评测。"""
        result, _k, _th = await self._retrieve(query, top_k, threshold)
        return result

    async def search(
        self, query: str, top_k: int | None = None, threshold: float | None = None
    ) -> dict:
        """检索并按接口约定返回截断预览、生效参数与检索模式。"""
        result, k, th = await self._retrieve(query, top_k, threshold)
        return {
            "results": [
                {
                    "doc_id": row.doc_id,
                    "chunk_index": row.chunk_index,
                    "title": row.title,
                    "heading": row.heading,
                    "score": round(row.score, 4),
                    "content": row.content[:PREVIEW_CHARS],
                }
                for row in result.chunks
            ],
            "effective": {"top_k": k, "threshold": th},
            "mode": result.mode,
            "expanded_queries": result.expanded_queries,
        }
