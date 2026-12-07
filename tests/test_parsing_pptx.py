import pytest

from agentlab.core.config import Settings
from agentlab.parsing.base import ParseError
from agentlab.parsing.pptx import parse_pptx
from tests.docgen import make_empty_pptx, make_pptx


def _settings(**overrides):
    return Settings(_env_file=None, **overrides)


def test_parse_pptx_slides_table_and_image():
    doc = parse_pptx("training.pptx", make_pptx(), _settings())
    pages = [block.text for block in doc.blocks if block.kind == "page"]
    assert pages == ["幻灯片 1"]
    assert any("退款 3 到 7" in block.text for block in doc.blocks)
    assert any(
        block.kind == "table" and "| 类型 | 时效 |" in block.text
        for block in doc.blocks
    )
    images = [block for block in doc.blocks if block.kind == "image"]
    assert images and images[0].image
    assert images[0].image_ext == "png"
    assert [block.kind for block in doc.blocks] == [
        "page",
        "text",
        "text",
        "text",
        "table",
        "image",
    ]
    assert any(block.text == "### 售后培训" for block in doc.blocks)


def test_parse_pptx_rejects_page_limit():
    settings = _settings(max_doc_pages=1)
    with pytest.raises(ParseError) as exc:
        parse_pptx("training.pptx", make_pptx(slide_count=2), settings)
    assert exc.value.status == 413


def test_parse_pptx_multi_slide_pages():
    doc = parse_pptx("training.pptx", make_pptx(slide_count=2), _settings())
    pages = [block.text for block in doc.blocks if block.kind == "page"]
    assert pages == ["幻灯片 1", "幻灯片 2"]
    assert any("第 2 页内容" in block.text for block in doc.blocks)
    title_texts = [block.text for block in doc.blocks if block.kind == "text"]
    assert "### 售后培训 1" in title_texts
    assert "### 售后培训 2" in title_texts


def test_pptx_title_markdown_marks_are_stripped():
    import io

    from pptx import Presentation

    presentation = Presentation()
    slide = presentation.slides.add_slide(presentation.slide_layouts[5])
    slide.shapes.title.text = "## 退款政策"
    slide.shapes.add_textbox(0, 0, 1000000, 500000).text_frame.text = "内容。"
    buffer = io.BytesIO()
    presentation.save(buffer)

    doc = parse_pptx("x.pptx", buffer.getvalue(), _settings())
    assert "### 退款政策" in [block.text for block in doc.blocks]


async def test_pptx_title_becomes_heading():
    from agentlab.parsing.assemble import assemble
    from agentlab.rag.splitter import split_markdown

    settings = _settings()
    doc = parse_pptx("training.pptx", make_pptx(), settings)
    assembled = await assemble(doc, None, settings)
    chunks = split_markdown(assembled.markdown, "deck", "培训")
    assert chunks
    assert any("售后培训" in chunk.heading for chunk in chunks)
    assert all("幻灯片 1" in chunk.heading for chunk in chunks)


def test_parse_pptx_prefers_core_title():
    doc = parse_pptx("x.pptx", make_pptx(title="培训手册"), _settings())
    assert doc.title == "培训手册"


def test_parse_pptx_rejects_empty_and_corrupt():
    with pytest.raises(ParseError) as empty:
        parse_pptx("empty.pptx", make_empty_pptx(), _settings())
    assert empty.value.status == 400
    with pytest.raises(ParseError) as corrupt:
        parse_pptx("bad.pptx", b"not a pptx", _settings())
    assert corrupt.value.status == 400


def test_parse_pptx_placeholder_picture():
    from tests.docgen import make_pptx_with_placeholder_picture

    doc = parse_pptx(
        "template.pptx", make_pptx_with_placeholder_picture(), _settings()
    )
    images = [block for block in doc.blocks if block.kind == "image"]
    assert images and images[0].image_ext == "png"


def test_parse_pptx_skips_blank_slide_but_keeps_numbering():
    from tests.docgen import make_pptx_with_blank_slide

    doc = parse_pptx("blank.pptx", make_pptx_with_blank_slide(), _settings())
    pages = [block.text for block in doc.blocks if block.kind == "page"]
    assert pages == ["幻灯片 2"]


def test_parse_pptx_title_falls_back_to_filename():
    doc = parse_pptx("training.pptx", make_pptx(), _settings())
    assert doc.title == "training"
