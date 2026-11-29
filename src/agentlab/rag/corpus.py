"""语料加载：从 Markdown（含 frontmatter）读取文档并按 doc_id 去重合并。"""

import hashlib
from pathlib import Path

import frontmatter

from agentlab.models import CorpusDoc
from agentlab.rag.splitter import split_markdown


def sha256_text(text: str) -> str:
    """计算 UTF-8 文本的 SHA-256，用于内容哈希与去重。"""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def load_doc(path: Path) -> CorpusDoc:
    """读取单个 Markdown 文件，解析 frontmatter 并切块。"""
    post = frontmatter.load(path)
    doc_id = str(post.metadata.get("doc_id") or path.stem)
    title = str(post.metadata.get("title") or path.stem)
    return CorpusDoc(
        doc_id=doc_id,
        title=title,
        doc_hash=sha256_text(post.content),
        chunks=split_markdown(post.content, doc_id, title),
    )


def load_corpus(directory: Path) -> list[CorpusDoc]:
    """加载目录下全部 *.md，doc_id 重复时报错。"""
    if not directory.is_dir():
        raise FileNotFoundError(f"corpus directory not found: {directory}")
    docs = [load_doc(p) for p in sorted(directory.glob("*.md"))]
    seen: set[str] = set()
    for doc in docs:
        if doc.doc_id in seen:
            raise ValueError(f"duplicate doc_id: {doc.doc_id}")
        seen.add(doc.doc_id)
    return docs


def load_corpus_dirs(directories: list[Path]) -> list[CorpusDoc]:
    """加载多个语料目录；同名 doc_id 以后者覆盖前者。

    缺失的路径直接跳过；存在但不是目录的路径报 ValueError。顺序按 doc_id
    首次出现的先后排列，覆盖版本沿用首次出现的位置。
    """
    merged: dict[str, CorpusDoc] = {}
    for directory in directories:
        if not directory.exists():
            continue
        if not directory.is_dir():
            raise ValueError(f"corpus path is not a directory: {directory}")
        for doc in load_corpus(directory):
            merged[doc.doc_id] = doc
    return list(merged.values())
