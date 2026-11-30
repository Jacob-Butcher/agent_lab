"""领域数据模型：会话消息、切块、语料文档与检索结果的不可变数据类。"""

from dataclasses import dataclass
from typing import Literal


@dataclass(frozen=True)
class Message:
    """一条会话消息，role 仅区分 user / assistant。"""

    role: Literal["user", "assistant"]
    content: str
    ts: float


@dataclass(frozen=True)
class Chunk:
    """知识库切块，携带 doc_id、序号与用于引用的标题/小节。"""

    doc_id: str
    chunk_index: int
    title: str
    heading: str
    content: str


@dataclass(frozen=True)
class CorpusDoc:
    """一篇语料文档及其全部切块，doc_hash 用于增量入库判断。"""

    doc_id: str
    title: str
    doc_hash: str
    chunks: tuple[Chunk, ...]


@dataclass(frozen=True)
class DocInfo:
    """文档列表项的轻量摘要：doc_id、标题与切块数。"""

    doc_id: str
    title: str
    chunks: int


@dataclass(frozen=True)
class Retrieved:
    """带相似度分数的检索结果切块。"""

    doc_id: str
    chunk_index: int
    title: str
    heading: str
    content: str
    score: float

    def to_citation(self) -> dict:
        """转换为接口返回的引用结构；snippet 供预览，content 供前端展开详情。"""
        return {
            "doc_id": self.doc_id,
            "chunk_index": self.chunk_index,
            "title": self.title,
            "heading": self.heading,
            "snippet": self.content[:200],
            "content": self.content,
        }
