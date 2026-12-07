"""解析公共设施：解析结果类型、格式检测、文本清洗、表格转 Markdown 与 zip 限制。"""

import hashlib
import io
import re
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import filetype

from agentlab.core.config import Settings

FORMAT_EXTENSIONS = {
    ".txt": "txt",
    ".pdf": "pdf",
    ".docx": "docx",
    ".pptx": "pptx",
}


class ParseError(Exception):
    """解析失败；构造参数顺序为 (detail, status)。

    注意与 KbError(status, detail) 顺序相反，门面转换时须用 KbError(exc.status, exc.detail)。
    """

    def __init__(self, detail: str, status: int = 400) -> None:
        super().__init__(detail)
        self.detail = detail
        self.status = status


@dataclass(frozen=True)
class Block:
    """解析产出的原子块：文本、表格、页码标记或图片。"""

    kind: Literal["text", "table", "page", "image"]
    text: str = ""
    image: bytes | None = None
    image_ext: str = "png"


@dataclass
class ParsedDocument:
    """单篇文档的解析结果：标题与有序块列表。"""

    title: str
    blocks: list[Block] = field(default_factory=list)


def clean_text(text: str) -> str:
    """统一换行、去掉控制字符与多余空行。"""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    cleaned = "".join(
        ch if ch in "\n\t" else (" " if ord(ch) < 32 else ch) for ch in text
    )
    cleaned = "\n".join(line.rstrip() for line in cleaned.split("\n"))
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()


def table_to_markdown(rows: list[list[str | None]]) -> str:
    """把表格行转为 Markdown 表格；不足两行或全空时返回空串。"""
    cleaned: list[list[str]] = []
    for row in rows:
        cells = []
        for cell in row:
            raw = ("" if cell is None else str(cell)).strip()
            cells.append(
                raw.replace("\\", "\\\\")
                .replace("|", "\\|")
                .replace("\n", "<br>")
            )
        if any(cells):
            cleaned.append(cells)
    if len(cleaned) < 2:
        return ""
    width = max(len(row) for row in cleaned)
    cleaned = [row + [""] * (width - len(row)) for row in cleaned]
    lines = [
        "| " + " | ".join(cleaned[0]) + " |",
        "| " + " | ".join(["---"] * width) + " |",
    ]
    for row in cleaned[1:]:
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)


def sha256_bytes(data: bytes) -> str:
    """计算字节内容的 SHA-256，用于 doc_id 与图片去重。"""
    return hashlib.sha256(data).hexdigest()


def _open_zip(data: bytes, settings: Settings) -> zipfile.ZipFile:
    try:
        archive = zipfile.ZipFile(io.BytesIO(data))
    except zipfile.BadZipFile as exc:
        raise ParseError("文件损坏或不是有效的 Office 文档") from exc
    try:
        # 解压前先按条目数与解压后总量兜底，防止 zip bomb 把内存撑爆。
        infos = archive.infolist()
        if len(infos) > settings.max_zip_entries:
            raise ParseError("文档解压条目过多，已拒绝", 413)
        if sum(info.file_size for info in infos) > settings.max_zip_uncompressed:
            raise ParseError("文档解压后体积过大，已拒绝", 413)
    except ParseError:
        archive.close()
        raise
    return archive


def detect_format(filename: str, data: bytes, settings: Settings) -> str:
    """结合扩展名与文件魔数校验格式，拒绝伪装扩展名的文件。"""
    kind = FORMAT_EXTENSIONS.get(Path(filename).suffix.lower())
    if kind is None:
        raise ParseError(
            "不支持的文件类型，仅支持 .txt/.pdf/.docx/.pptx（Markdown 走原有上传流程）"
        )
    guessed = filetype.guess(data)
    if kind == "pdf":
        if not (
            (guessed is not None and guessed.extension == "pdf")
            or b"%PDF-" in data[:1024]
        ):
            raise ParseError("文件内容与扩展名不符")
    elif kind in {"docx", "pptx"}:
        with _open_zip(data, settings) as archive:
            prefix = "word/" if kind == "docx" else "ppt/"
            if not any(name.startswith(prefix) for name in archive.namelist()):
                raise ParseError("文件内容与扩展名不符")
    return kind
