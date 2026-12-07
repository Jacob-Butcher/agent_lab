"""增量入库：按内容哈希跳过未变文档，只重建变化或新增的切块。"""

from dataclasses import dataclass
from pathlib import Path

from langchain_core.embeddings import Embeddings

from agentlab.core.models import CorpusDoc
from agentlab.rag.corpus import load_corpus, load_corpus_dirs
from agentlab.rag.splitter import DEFAULT_CHUNK_OVERLAP, DEFAULT_CHUNK_SIZE
from agentlab.rag.store import ChunkStore


@dataclass
class IngestStats:
    """单次入库统计：新增/变更/跳过/删除的文档数与切块数。"""

    added: int = 0
    changed: int = 0
    skipped: int = 0
    deleted: int = 0
    chunks: int = 0


async def ingest_docs(
    docs: list[CorpusDoc],
    store: ChunkStore,
    embeddings: Embeddings,
    batch_size: int = 10,
    reset: bool = False,
) -> IngestStats:
    """入库文档列表：跳过哈希未变的，写入变化/新增的，删除已消失的。"""
    existing = {} if reset else await store.get_doc_hashes()
    stats = IngestStats()

    for doc in docs:
        # 内容哈希未变则整篇跳过：避免重复 embedding，重启时只处理增量。
        if not reset and existing.get(doc.doc_id) == doc.doc_hash:
            stats.skipped += 1
            continue
        if not doc.chunks:
            continue
        if doc.doc_id in existing:
            stats.changed += 1
        else:
            stats.added += 1

        texts = [chunk.content for chunk in doc.chunks]
        vectors: list[list[float]] = []
        for start in range(0, len(texts), batch_size):
            vectors.extend(
                await embeddings.aembed_documents(texts[start : start + batch_size])
            )

        await store.replace_doc(doc.doc_id, doc.doc_hash, list(doc.chunks), vectors)
        stats.chunks += len(doc.chunks)

    # 语料中已消失的文档同步删除，保持索引与磁盘一致。
    current_ids = {doc.doc_id for doc in docs}
    for doc_id in set(existing) - current_ids:
        await store.delete_doc(doc_id)
        stats.deleted += 1

    return stats


async def ingest_corpus(
    corpus_dir: Path,
    store: ChunkStore,
    embeddings: Embeddings,
    batch_size: int = 10,
    reset: bool = False,
    *,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> IngestStats:
    """从单个目录加载语料并入库，切块参数透传给加载器。"""
    return await ingest_docs(
        load_corpus(
            corpus_dir, chunk_size=chunk_size, chunk_overlap=chunk_overlap
        ),
        store,
        embeddings,
        batch_size=batch_size,
        reset=reset,
    )


async def ingest_corpus_dirs(
    directories: list[Path],
    store: ChunkStore,
    embeddings: Embeddings,
    batch_size: int = 10,
    reset: bool = False,
    *,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> IngestStats:
    """从多个目录合并加载语料并入库（后者覆盖同名 doc_id）。"""
    return await ingest_docs(
        load_corpus_dirs(
            directories, chunk_size=chunk_size, chunk_overlap=chunk_overlap
        ),
        store,
        embeddings,
        batch_size=batch_size,
        reset=reset,
    )
