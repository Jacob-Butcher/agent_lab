"""纯文本解析：识别编码、清洗控制字符后产出单个文本块。"""

import logging
from pathlib import Path

from charset_normalizer import from_bytes

from agentlab.core.config import Settings
from agentlab.parsing.base import Block, ParsedDocument, ParseError, clean_text

logger = logging.getLogger(__name__)


def _decode_text(data: bytes) -> str:
    """优先按 UTF-8 解码；中文 GBK 常被误判为 cp949，故仅此时回退到 gb18030。

    代价：真正的 cp949/euc-kr 文档会被按 GB18030 解码成乱码，这是有意的中文优先取舍。
    """
    try:
        return data.decode("utf-8-sig")
    except UnicodeDecodeError:
        pass
    best = from_bytes(data).best()
    if best is not None and best.encoding.lower() in {"cp949", "euc_kr", "uhc"}:
        logger.warning(
            "text decode: detector picked %s, falling back to gb18030",
            best.encoding,
        )
        try:
            return data.decode("gb18030")
        except UnicodeDecodeError:
            pass
    if best is not None:
        return str(best)
    logger.warning("text decode: no encoding detected, using replacement decode")
    try:
        return data.decode("gb18030")
    except UnicodeDecodeError:
        return data.decode("utf-8", errors="replace")


def parse_txt(filename: str, data: bytes, settings: Settings) -> ParsedDocument:
    """把纯文本解析为单个文本块（大小上限在 assemble 阶段校验）。"""
    if b"\x00" in data:
        raise ParseError("不是有效的文本文件")
    text = _decode_text(data)
    body = clean_text(text)
    if not body:
        raise ParseError("文本内容为空")
    return ParsedDocument(
        title=Path(filename).stem,
        blocks=[Block("text", text=body)],
    )
