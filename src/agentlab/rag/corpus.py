"""语料加载：从 Markdown（含 frontmatter）读取文档并按 doc_id 去重合并。"""

import hashlib
from pathlib import Path

import frontmatter

from agentlab.core.models import CorpusDoc
from agentlab.rag.splitter import (
    DEFAULT_CHUNK_OVERLAP,
    DEFAULT_CHUNK_SIZE,
    chunker_hash,
    split_markdown,
)


def sha256_text(text: str) -> str:
    """计算 UTF-8 文本的 SHA-256，用于内容哈希与去重。"""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def load_doc(
    path: Path,
    *,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> CorpusDoc:
    """读取单个 Markdown 文件，解析 frontmatter 并按给定参数切块。

    切块参数与切块器版本一起进入 ``doc_hash``：修改 ``chunk_size`` /
    ``chunk_overlap``（或升级切块算法）都会改变哈希，使增量入库把旧切块视为
    过期并重新嵌入，避免新旧粒度混在同一索引里。
    """
    post = frontmatter.load(path)
    doc_id = str(post.metadata.get("doc_id") or path.stem)
    title = str(post.metadata.get("title") or path.stem)
    return CorpusDoc(
        doc_id=doc_id,
        title=title,
        doc_hash=chunker_hash(post.content, chunk_size, chunk_overlap),
        chunks=split_markdown(
            post.content,
            doc_id,
            title,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        ),
    )


def load_corpus(
    directory: Path,
    *,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> list[CorpusDoc]:
    """加载目录下全部 *.md，doc_id 重复时报错。"""
    if not directory.is_dir():
        raise FileNotFoundError(f"corpus directory not found: {directory}")
    docs = [
        load_doc(p, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
        for p in sorted(directory.glob("*.md"))
    ]
    seen: set[str] = set()
    for doc in docs:
        if doc.doc_id in seen:
            raise ValueError(f"duplicate doc_id: {doc.doc_id}")
        seen.add(doc.doc_id)
    return docs


def load_corpus_dirs(
    directories: list[Path],
    *,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> list[CorpusDoc]:
    """加载多个语料目录；同名 doc_id 以后者覆盖前者。

    缺失的路径直接跳过；存在但不是目录的路径报 ValueError。顺序按 doc_id
    首次出现的先后排列，覆盖版本沿用首次出现的位置。切块参数原样透传，
    保证同一批文档使用一致的切块粒度与哈希。
    """
    merged: dict[str, CorpusDoc] = {}
    for directory in directories:
        if not directory.exists():
            continue
        if not directory.is_dir():
            raise ValueError(f"corpus path is not a directory: {directory}")
        for doc in load_corpus(
            directory, chunk_size=chunk_size, chunk_overlap=chunk_overlap
        ):
            merged[doc.doc_id] = doc
    return list(merged.values())
