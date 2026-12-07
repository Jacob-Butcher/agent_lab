"""PPTX 解析：逐张幻灯片抽取文本、表格与图片，并写入幻灯片标记。"""

import io
import logging
from pathlib import Path

from pptx import Presentation

from agentlab.core.config import Settings
from agentlab.parsing.base import (
    Block,
    ParsedDocument,
    ParseError,
    clean_text,
    table_to_markdown,
)

logger = logging.getLogger(__name__)


def parse_pptx(filename: str, data: bytes, settings: Settings) -> ParsedDocument:
    """解析 PPTX；幻灯片数超限或失败时抛 ParseError。"""
    try:
        presentation = Presentation(io.BytesIO(data))
        slides = list(presentation.slides)
        if len(slides) > settings.max_doc_pages:
            raise ParseError(f"幻灯片数量超过 {settings.max_doc_pages} 页限制", 413)
        blocks: list[Block] = []
        for number, slide in enumerate(slides, 1):
            # 先取幻灯片标题：标题既是层级标题，也仍作为正文内容保留在 slide_blocks 里。
            title_shape = slide.shapes.title
            slide_title = ""
            if title_shape is not None and title_shape.has_text_frame:
                # 去掉标题自带的 Markdown 井号，避免生成 `### ## 标题` 这类嵌套标题。
                slide_title = (
                    clean_text(title_shape.text_frame.text)
                    .split("\n", 1)[0]
                    .strip()
                    .lstrip("#")
                    .strip()[:120]
                )
            slide_blocks: list[Block] = []
            # Top-level shapes only; grouped shapes (GROUP) are a known P1 limitation.
            for shape in slide.shapes:
                if shape.has_text_frame:
                    text = clean_text(
                        "\n".join(
                            paragraph.text
                            for paragraph in shape.text_frame.paragraphs
                            if paragraph.text.strip()
                        )
                    )
                    if text:
                        slide_blocks.append(Block("text", text=text))
                elif shape.has_table:
                    markdown = table_to_markdown(
                        [[cell.text for cell in row.cells] for row in shape.table.rows]
                    )
                    if markdown:
                        slide_blocks.append(Block("table", text=markdown))
                else:
                    try:
                        image = shape.image
                    except AttributeError:
                        image = None
                    except Exception:
                        logger.warning("image extraction failed", exc_info=True)
                        image = None
                    if image is not None:
                        slide_blocks.append(
                            Block("image", image=image.blob, image_ext=image.ext)
                        )
            if slide_blocks:
                # 页码行保持纯「幻灯片 N」：评测存储用正则按该行切分页面，
                # 要求行尾紧跟页码。标题另起一行用 `###` 表示层级，供切块器
                # 拼进 heading（如「幻灯片 3 / GC 调优」），二者互不干扰。
                blocks.append(Block("page", text=f"幻灯片 {number}"))
                if slide_title:
                    blocks.append(Block("text", text=f"### {slide_title}"))
                # 标题形状的正文块仍保留在 slide_blocks 中，重复出现是有意为之：
                # 标题需要同时作为层级标记与可检索正文。
                blocks.extend(slide_blocks)
        if not blocks:
            raise ParseError("未提取到内容")
        title = (
            clean_text(str(presentation.core_properties.title or ""))[:200]
            or Path(filename).stem
        )
        return ParsedDocument(title=title, blocks=blocks)
    except ParseError:
        raise
    except Exception as exc:
        logger.warning("PPTX parse failed: %s", filename, exc_info=True)
        raise ParseError("PPTX 解析失败") from exc
