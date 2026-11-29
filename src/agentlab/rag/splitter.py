"""Markdown 切块：先按标题分层，再用递归切分器控制块大小与重叠。"""

from langchain_text_splitters import MarkdownHeaderTextSplitter, RecursiveCharacterTextSplitter

from agentlab.models import Chunk


def split_markdown(text: str, doc_id: str, title: str) -> tuple[Chunk, ...]:
    """按 Markdown 标题分层切块，保留 h2/h1 作为切块 heading 元数据。"""
    header_splitter = MarkdownHeaderTextSplitter(
        headers_to_split_on=[("#", "h1"), ("##", "h2")]
    )
    header_docs = header_splitter.split_text(text)

    # 先按 # / ## 切成小节，再在节内递归切分，让每个 chunk 都能带上所属标题。
    text_splitter = RecursiveCharacterTextSplitter(
        # 500 字块 + 50 字重叠：兼顾检索粒度与跨块句子的语义连续性。
        chunk_size=500,
        chunk_overlap=50,
        separators=["\n\n", "\n", "。", "！", "？", " ", ""],
    )

    chunks: list[Chunk] = []
    for piece in text_splitter.split_documents(header_docs):
        content = piece.page_content.strip()
        if not content:
            continue
        heading = str(piece.metadata.get("h2") or piece.metadata.get("h1") or "")
        chunks.append(
            Chunk(
                doc_id=doc_id,
                chunk_index=len(chunks),
                title=title,
                heading=heading,
                content=content,
            )
        )
    return tuple(chunks)
