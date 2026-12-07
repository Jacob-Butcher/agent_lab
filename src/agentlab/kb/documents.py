"""知识库文档写入服务。

职责：上传解析、正文保存、删除回退等会改变磁盘与索引的写操作。
所有写操作由外部传入的 ``asyncio.Lock`` 串行化，磁盘细节委托给 ``KbFiles``；
索引写成功后通过 ``on_change`` 回调让门面重建检索器，保证检索结果与磁盘一致。
"""

import asyncio
import logging
from collections.abc import Awaitable, Callable, Mapping
from pathlib import Path

import frontmatter
from langchain_core.embeddings import Embeddings

from agentlab.core.config import Settings
from agentlab.core.models import Chunk
from agentlab.kb.errors import (
    DOC_ID_HINT,
    DOC_ID_PATTERN,
    KbError,
    is_unsafe_doc_id,
    normalize_doc_id,
)
from agentlab.kb.files import KbFiles
from agentlab.parsing import ParseError, parse_document
from agentlab.parsing.assemble import assemble
from agentlab.parsing.base import sha256_bytes
from agentlab.parsing.images import ImageOcr
from agentlab.rag.corpus import load_doc
from agentlab.rag.splitter import chunker_hash, split_markdown
from agentlab.rag.store import ChunkStore

logger = logging.getLogger(__name__)


class DocumentService:
    """文档上传/保存/删除的写服务。

    构造函数注入依赖，方便门面复用同一个锁、文件层与检索刷新回调。
    """

    def __init__(
        self,
        settings: Settings,
        store: ChunkStore,
        embeddings: Embeddings,
        files: KbFiles,
        ocr: ImageOcr | None,
        lock: asyncio.Lock,
        on_change: Callable[[], Awaitable[None]],
    ) -> None:
        self.settings = settings
        self.store = store
        self.embeddings = embeddings
        self.files = files
        self.ocr = ocr
        self.lock = lock
        self.on_change = on_change

    async def upload(
        self,
        filename: str,
        data: bytes,
        overwrite: bool = False,
        doc_id: str | None = None,
    ) -> dict:
        """上传 Markdown 或其它文档，解析、切块、向量化后写入索引。"""
        if len(data) > self.settings.max_upload_bytes:
            raise KbError(413, f"文件超过 {self.settings.max_upload_bytes} 字节限制")
        if filename.lower().endswith(".md"):
            return await self._upload_markdown(filename, data, overwrite)
        return await self._upload_document(filename, data, overwrite, doc_id)

    async def _upload_markdown(
        self, filename: str, data: bytes, overwrite: bool
    ) -> dict:
        try:
            text = data.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise KbError(400, "文件必须是 UTF-8 编码") from exc

        try:
            post = frontmatter.loads(text)
        except Exception as exc:
            raise KbError(400, "frontmatter 解析失败，请检查 YAML 格式") from exc
        doc_id = self._resolve_markdown_doc_id(filename, data, post.metadata)
        if not DOC_ID_PATTERN.match(doc_id):
            raise KbError(400, DOC_ID_HINT)
        title = str(
            post.metadata.get("title") or Path(filename).stem or doc_id
        )
        body = post.content.strip()
        if not body:
            raise KbError(400, "文档正文为空")

        async with self.lock:
            existing = self.files.file_index().get(doc_id)
            if existing and not overwrite:
                raise KbError(409, f"doc_id 已存在：{doc_id}，是否覆盖？")
            chunks = list(
                split_markdown(
                    body,
                    doc_id,
                    title,
                    chunk_size=self.settings.rag_chunk_size_tokens,
                    chunk_overlap=self.settings.rag_chunk_overlap_tokens,
                )
            )
            if not chunks:
                raise KbError(400, "文档切块后为空")

            post.content = body
            post.metadata["doc_id"] = doc_id
            post.metadata.setdefault("title", title)
            vectors = await self._embed(chunks)
            self.files.write_atomic(
                self.files.upload_path(doc_id), frontmatter.dumps(post)
            )
            self.files.remove_stale_upload(doc_id)
            self.files.remove_source_files(doc_id)
            await self._save_index(doc_id, body, chunks, vectors)
            await self._refresh_index()
            return {
                "doc_id": doc_id,
                "title": title,
                "chunks": len(chunks),
                "source": "uploads",
                "format": "md",
            }

    @staticmethod
    def _resolve_markdown_doc_id(
        filename: str, data: bytes, metadata: Mapping[str, object]
    ) -> str:
        """解析 Markdown 的 doc_id：frontmatter 优先，否则用文件名规范化。

        frontmatter 显式写了 doc_id 时只做字符规范化（大写转小写、空格转
        短横线），路径穿越等危险值直接拒绝；未写时用文件名，中文文件名会
        保留汉字，纯符号文件名回退为内容哈希，避免上传被无谓拦截。
        """
        raw = str(metadata.get("doc_id") or "").strip()
        if raw:
            if is_unsafe_doc_id(raw):
                raise KbError(400, DOC_ID_HINT)
            doc_id = normalize_doc_id(raw)
            if not doc_id:
                raise KbError(400, DOC_ID_HINT)
            return doc_id
        return normalize_doc_id(Path(filename).stem) or f"md-{sha256_bytes(data)[:10]}"

    async def _upload_document(
        self,
        filename: str,
        data: bytes,
        overwrite: bool,
        doc_id_override: str | None,
    ) -> dict:
        if doc_id_override:
            if is_unsafe_doc_id(doc_id_override):
                raise KbError(400, DOC_ID_HINT)
            doc_id_override = normalize_doc_id(doc_id_override)
            if not doc_id_override:
                raise KbError(400, DOC_ID_HINT)
        try:
            kind, parsed = await asyncio.to_thread(
                parse_document, filename, data, self.settings
            )
            assembled = await assemble(parsed, self.ocr, self.settings)
        except ParseError as exc:
            logger.warning("document parse failed: %s: %s", filename, exc.detail)
            raise KbError(exc.status, exc.detail) from exc
        except Exception as exc:
            logger.warning("document parse failed: %s", filename, exc_info=True)
            raise KbError(400, "文档解析失败") from exc

        doc_id = doc_id_override or f"{kind}-{sha256_bytes(data)[:10]}"
        if not DOC_ID_PATTERN.match(doc_id):
            raise KbError(400, DOC_ID_HINT)
        title = parsed.title or Path(filename).stem
        body = assembled.markdown
        chunks = list(
            split_markdown(
                body,
                doc_id,
                title,
                chunk_size=self.settings.rag_chunk_size_tokens,
                chunk_overlap=self.settings.rag_chunk_overlap_tokens,
            )
        )
        if not chunks:
            raise KbError(400, "文档切块后为空")

        post = frontmatter.Post(body)
        post.metadata = {
            "doc_id": doc_id,
            "title": title,
            "source_format": kind,
            "source_file": Path(filename).name,
        }
        text = frontmatter.dumps(post)

        async with self.lock:
            existing = self.files.file_index().get(doc_id)
            if existing and not overwrite:
                raise KbError(409, f"doc_id 已存在：{doc_id}，是否覆盖？")
            vectors = await self._embed(chunks)
            self.files.write_atomic(self.files.upload_path(doc_id), text)
            self.files.write_source(
                doc_id, Path(filename).suffix.lower(), data, assembled.assets
            )
            self.files.remove_stale_upload(doc_id)
            await self._save_index(doc_id, body, chunks, vectors)
            await self._refresh_index()
            return {
                "doc_id": doc_id,
                "title": title,
                "chunks": len(chunks),
                "source": "uploads",
                "format": kind,
            }

    async def save_body(self, doc_id: str, body: str) -> dict:
        """覆盖已有文档正文：保留原有 frontmatter，重新切块、向量化并刷新索引。"""
        if not DOC_ID_PATTERN.match(doc_id):
            raise KbError(400, DOC_ID_HINT)
        body = body.strip()
        if not body:
            raise KbError(400, "正文不能为空")
        if len(body.encode("utf-8")) > self.settings.max_upload_bytes:
            raise KbError(413, f"文件超过 {self.settings.max_upload_bytes} 字节限制")

        async with self.lock:
            entry = self.files.file_index().get(doc_id)
            if entry is None:
                raise KbError(404, f"文档不存在：{doc_id}")
            metadata, _ = self.files.read(entry[0])
            title = str(metadata.get("title") or doc_id)
            chunks = list(
                split_markdown(
                    body,
                    doc_id,
                    title,
                    chunk_size=self.settings.rag_chunk_size_tokens,
                    chunk_overlap=self.settings.rag_chunk_overlap_tokens,
                )
            )
            if not chunks:
                raise KbError(400, "正文切块后为空")

            metadata["doc_id"] = doc_id
            metadata.setdefault("title", title)
            post = frontmatter.Post(body)
            post.metadata = metadata
            vectors = await self._embed(chunks)
            self.files.write_atomic(
                self.files.upload_path(doc_id), frontmatter.dumps(post)
            )
            self.files.remove_stale_upload(doc_id)
            await self._save_index(doc_id, body, chunks, vectors)
            await self._refresh_index()
            return {"doc_id": doc_id, "chunks": len(chunks), "source": "uploads"}

    async def delete(self, doc_id: str) -> dict:
        """删除上传覆盖或整篇上传文档。

        若 corpus 中存在同名内置文档，删除覆盖后回退到内置版本；否则连同索引一起删除。
        先删磁盘再写索引，索引失败时提示重启重建，避免留下半更新状态。
        """
        async with self.lock:
            uploads = self.files.scan_dir(self.files.upload_dir)
            corpus = self.files.scan_dir(self.files.corpus_dir)
            upload_path = uploads.get(doc_id)
            if upload_path is not None:
                if doc_id in corpus:
                    doc = load_doc(
                        corpus[doc_id],
                        chunk_size=self.settings.rag_chunk_size_tokens,
                        chunk_overlap=self.settings.rag_chunk_overlap_tokens,
                    )
                    chunks = list(doc.chunks)
                    vectors = await self._embed(chunks)
                    upload_path.unlink()
                    self.files.remove_source_files(doc_id)
                    try:
                        await self.store.replace_doc(
                            doc.doc_id, doc.doc_hash, chunks, vectors
                        )
                    except Exception as exc:
                        raise KbError(
                            502, "源文件已删除，索引回退失败，重启后会自动重建"
                        ) from exc
                    await self._refresh_index()
                    return {"doc_id": doc_id, "result": "reverted_to_builtin"}
                upload_path.unlink()
                self.files.remove_source_files(doc_id)
                try:
                    await self.store.delete_doc(doc_id)
                except Exception as exc:
                    raise KbError(502, "索引删除失败，请稍后重试") from exc
                await self._refresh_index()
                return {"doc_id": doc_id, "result": "deleted_override"}
            if doc_id in corpus:
                raise KbError(403, "内置文档由 git 管理；如需修改请先编辑生成覆盖版本")
            raise KbError(404, f"文档不存在：{doc_id}")

    async def _embed(self, chunks: list[Chunk]) -> list[list[float]]:
        """按批向量化切块，失败统一映射为 502。"""
        texts = [chunk.content for chunk in chunks]
        vectors: list[list[float]] = []
        batch = self.settings.embed_batch_size
        try:
            for start in range(0, len(texts), batch):
                vectors.extend(
                    await self.embeddings.aembed_documents(texts[start : start + batch])
                )
        except Exception as exc:
            raise KbError(502, "向量化失败，请检查 embedding 配置或稍后重试") from exc
        return vectors

    async def _save_index(
        self, doc_id: str, body: str, chunks: list[Chunk], vectors: list[list[float]]
    ) -> None:
        """写入索引；此时源文件已落盘，失败提示重启后自动重建。"""
        try:
            await self.store.replace_doc(
                doc_id,
                chunker_hash(
                    body,
                    self.settings.rag_chunk_size_tokens,
                    self.settings.rag_chunk_overlap_tokens,
                ),
                chunks,
                vectors,
            )
        except Exception as exc:
            raise KbError(502, "源文件已保存，索引写入失败，重启后会自动重建") from exc

    async def _refresh_index(self) -> None:
        """通知门面重建检索索引，失败仅记录日志、不影响已完成的写入。"""
        try:
            await self.on_change()
        except Exception:
            logger.warning("BM25 index refresh failed", exc_info=True)
