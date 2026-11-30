import re
from pathlib import Path

import pytest

from agentlab.rag.corpus import load_corpus, load_doc
from agentlab.rag.splitter import (
    chunker_hash,
    count_tokens,
    split_markdown,
)

SAMPLE = """---
doc_id: returns
title: 退换货政策
access_level: public
---
# 退换货政策

本政策适用于星选商城自营商品。

## 适用范围

签收后 7 天内可申请无理由退货，商品需保持完好。

## 时效

质量问题请在签收后 15 天内提交申请，并附图片或视频。
"""


def test_split_keeps_metadata_and_content(tmp_path: Path):
    path = tmp_path / "returns.md"
    path.write_text(SAMPLE, encoding="utf-8")
    doc = load_doc(path)
    assert doc.doc_id == "returns"
    assert doc.title == "退换货政策"
    assert len(doc.chunks) >= 2
    assert all(c.doc_id == "returns" for c in doc.chunks)
    assert any("7 天" in c.content for c in doc.chunks)
    assert all(len(c.content) <= 600 for c in doc.chunks)


def test_doc_hash_changes_when_content_changes(tmp_path: Path):
    p1 = tmp_path / "a.md"
    p1.write_text(SAMPLE, encoding="utf-8")
    h1 = load_doc(p1).doc_hash
    p1.write_text(SAMPLE.replace("7 天", "3 天"), encoding="utf-8")
    assert load_doc(p1).doc_hash != h1


def test_load_corpus_rejects_duplicate_doc_ids(tmp_path: Path):
    (tmp_path / "a.md").write_text(SAMPLE, encoding="utf-8")
    (tmp_path / "b.md").write_text(SAMPLE, encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate doc_id"):
        load_corpus(tmp_path)


def test_split_markdown_without_frontmatter():
    chunks = split_markdown("# 标题\n\n## 小节\n\n内容", "doc", "标题")
    assert chunks
    assert chunks[0].doc_id == "doc"


def test_long_chinese_sentences_keep_sentence_boundaries():
    lines = [
        f"第{i}个语义单元说明ThreadLocal与内存泄漏的边界。"
        for i in range(60)
    ]
    text = "# 标题\n\n" + "\n".join(lines)
    chunks = split_markdown(text, "doc", "标题")
    assert len(chunks) >= 2
    for chunk in chunks:
        assert any(ch.isalnum() for ch in chunk.content)
        assert count_tokens(chunk.content) <= 512 + 8
        assert chunk.content.strip()[-1] in "。！？；;"
        assert len(chunk.content.strip()) > 1


def test_english_chunks_do_not_split_words():
    words = " ".join(f"alpha{index:03d}" for index in range(300))
    text = f"# 标题\n\n{words}"
    chunks = split_markdown(text, "doc", "标题")
    assert len(chunks) >= 2
    for chunk in chunks:
        for token in chunk.content.split():
            assert re.fullmatch(r"alpha\d+", token)


def test_code_block_is_isolated_from_prose():
    text = (
        "# 标题\n\n"
        "这是一句正文。\n\n"
        "```python\n"
        "def answer():\n"
        "    return 42\n"
        "```\n\n"
        "这是另一句正文。"
    )
    chunks = split_markdown(text, "doc", "标题")
    code_chunks = [c for c in chunks if "```" in c.content]
    assert len(code_chunks) == 1
    assert "这是一句正文。" not in code_chunks[0].content
    assert "这是另一句正文。" not in code_chunks[0].content
    assert any(c.content == "这是一句正文。" for c in chunks)
    assert any(c.content == "这是另一句正文。" for c in chunks)
    assert all(not c.content.strip().isdigit() for c in chunks)


def test_large_code_block_splits_with_fences():
    body = "\n".join("x = 1" for _ in range(400))
    text = f"# 标题\n\n```python\n{body}\n```"
    chunks = split_markdown(text, "doc", "标题")
    code_chunks = [c for c in chunks if "```" in c.content]
    assert len(code_chunks) >= 2
    for chunk in code_chunks:
        assert chunk.content.startswith("```")
        assert chunk.content.endswith("```")
        assert count_tokens(chunk.content) <= 512 + 20


def test_table_is_isolated_and_repeats_header():
    rows = "\n".join(f"| 项目{i} | {i} |" for i in range(150))
    table = "| 名称 | 数量 |\n| --- | --- |\n" + rows
    text = f"# 标题\n\n表格前的说明。\n\n{table}\n\n表格后的说明。"
    chunks = split_markdown(text, "doc", "标题")
    table_chunks = [c for c in chunks if "|---" in c.content.replace(" ", "")]
    assert len(table_chunks) >= 2
    for chunk in table_chunks:
        assert chunk.content.splitlines()[0].strip() == "| 名称 | 数量 |"
        assert "|---" in chunk.content.replace(" ", "")
        assert "表格前的说明。" not in chunk.content
        assert "表格后的说明。" not in chunk.content
    assert all(not chunk.content.strip().isdigit() for chunk in chunks)


def test_heading_hierarchy_preserved():
    chunks = split_markdown("# 总\n\n## 第 1 页\n\n### 小节\n\n内容。", "doc", "总")
    assert chunks
    assert "第 1 页" in chunks[0].heading
    assert "小节" in chunks[0].heading


def test_chunker_hash_changes_with_params():
    assert chunker_hash("x", 512, 80) != chunker_hash("x", 256, 80)
    assert chunker_hash("x", 512, 80) != chunker_hash("y", 512, 80)


def test_english_periods_split_sentences_and_keep_identifiers():
    sentences = " ".join(f"This is sentence number {index}." for index in range(300))
    chunks = split_markdown(f"# 标题\n\n{sentences}", "doc", "标题")
    assert len(chunks) >= 2
    assert all(chunk.content.endswith(".") for chunk in chunks)

    short = split_markdown("# 标题\n\nspring.transaction 是事务边界。", "doc", "标题")
    assert "spring.transaction" in short[0].content


def test_cross_page_sentence_is_moved_to_next_page():
    text = (
        "# 文档\n\n"
        "## 第 1 页\n\n"
        "第一页完整句子。\n"
        "这是跨页句子的前半\n\n"
        "## 第 2 页\n\n"
        "后半句话在第二页继续。\n\n"
        "第二页其他内容。"
    )
    chunks = split_markdown(text, "doc", "文档")
    assert not any(chunk.content.rstrip().endswith("前半") for chunk in chunks)
    combined = "\n".join(chunk.content for chunk in chunks)
    assert "这是跨页句子的前半 后半句话在第二页继续。" in combined
    matching = [
        chunk for chunk in chunks if "跨页句子的前半" in chunk.content
    ]
    assert matching and "第 2 页" in matching[0].heading


def test_cross_page_sentence_joins_after_leading_table():
    text = (
        "# 文档\n\n"
        "## 幻灯片 1\n\n### 第一张\n\n第一页。跨页前半\n\n"
        "## 幻灯片 2\n\n### 第二张\n\n"
        "| a | b |\n| --- | --- |\n| 1 | 2 |\n\n"
        "后半句继续。"
    )
    chunks = split_markdown(text, "doc", "文档")
    assert not any(chunk.content.strip() == "跨页前半" for chunk in chunks)
    assert any(
        "跨页前半" in chunk.content and "后半句继续。" in chunk.content
        for chunk in chunks
    )
    table_chunks = [chunk for chunk in chunks if "| a | b |" in chunk.content]
    assert table_chunks
    assert all("跨页前半" not in chunk.content for chunk in table_chunks)


def test_cross_page_sentence_chain_across_three_pages():
    text = (
        "# 文档\n\n"
        "## 第 1 页\n\n第一张幻灯片内容未完\n\n"
        "## 第 2 页\n\n第二张幻灯片继续未完\n\n"
        "## 第 3 页\n\n结束。"
    )
    chunks = split_markdown(text, "doc", "文档")
    assert not any(chunk.content.rstrip().endswith("未完") for chunk in chunks)
    combined = "\n".join(chunk.content for chunk in chunks)
    assert "第一张幻灯片内容未完 第二张幻灯片继续未完 结束。" in combined


def test_cross_page_sentence_skips_empty_page():
    text = (
        "# 文档\n\n"
        "## 第 1 页\n\n第一页结束。跨页前半\n\n"
        "## 第 2 页\n\n"
        "## 第 3 页\n\n后半句话在第三页继续。"
    )
    chunks = split_markdown(text, "doc", "文档")
    assert not any(chunk.content.rstrip().endswith("前半") for chunk in chunks)
    matching = [chunk for chunk in chunks if "跨页前半" in chunk.content]
    assert matching
    assert "后半句话在第三页继续。" in matching[0].content
    assert "第 3 页" in matching[0].heading


def test_self_contained_bullet_slides_are_not_moved():
    text = (
        "# 文档\n\n"
        "## 幻灯片 1\n\n### 目录\n\n- 第一章 基础\n- 第二章 进阶\n\n"
        "## 幻灯片 2\n\n### 结语\n\n本节到此结束。"
    )
    chunks = split_markdown(text, "doc", "文档")
    page1 = [chunk for chunk in chunks if "幻灯片 1" in chunk.heading]
    page2 = [chunk for chunk in chunks if "幻灯片 2" in chunk.heading]
    assert page1 and page2
    assert "第一章 基础" in page1[0].content
    assert "第二章 进阶" in page1[0].content
    assert "本节到此结束。" not in page1[0].content
    assert "第一章 基础" not in page2[0].content


def test_self_contained_phrase_slide_is_not_moved():
    text = (
        "# 文档\n\n"
        "## 幻灯片 1\n\n### 概述\n\n这是一个没有句号的短语\n\n"
        "## 幻灯片 2\n\n### 详情\n\n第二页内容。"
    )
    chunks = split_markdown(text, "doc", "文档")
    assert any(
        "这是一个没有句号的短语" in chunk.content and "幻灯片 1" in chunk.heading
        for chunk in chunks
    )
    assert not any(
        "这是一个没有句号的短语" in chunk.content and "幻灯片 2" in chunk.heading
        for chunk in chunks
    )


def test_numbered_list_is_not_split_across_pages():
    text = (
        "# 文档\n\n"
        "## 第 1 页\n\n1. 项目一\n2. 项目二\n3. 项目三\n\n"
        "## 第 2 页\n\n正文。"
    )
    chunks = split_markdown(text, "doc", "文档")
    page1 = [chunk for chunk in chunks if "第 1 页" in chunk.heading]
    page2 = [chunk for chunk in chunks if "第 2 页" in chunk.heading]
    assert page1 and page2
    assert "项目三" in page1[0].content
    assert "项目三" not in page2[0].content


def test_glyph_bullet_list_is_not_moved_across_pages():
    text = (
        "# 文档\n\n"
        "## 第 1 页\n\n• 项目一\n• 项目二\n\n"
        "## 第 2 页\n\n正文。"
    )
    chunks = split_markdown(text, "doc", "文档")
    page1 = [chunk for chunk in chunks if "第 1 页" in chunk.heading]
    page2 = [chunk for chunk in chunks if "第 2 页" in chunk.heading]
    assert page1 and page2
    assert "项目一" in page1[0].content and "项目二" in page1[0].content
    assert "项目一" not in page2[0].content


def test_titleless_multiline_pages_are_not_collapsed():
    text = (
        "# 文档\n\n"
        "## 幻灯片 1\n\n背景介绍一\n背景介绍二\n\n"
        "## 幻灯片 2\n\n步骤一\n步骤二"
    )
    chunks = split_markdown(text, "doc", "文档")
    page1 = [chunk for chunk in chunks if "幻灯片 1" in chunk.heading]
    page2 = [chunk for chunk in chunks if "幻灯片 2" in chunk.heading]
    assert page1 and page2
    assert "背景介绍一" in page1[0].content
    assert "背景介绍一" not in page2[0].content


def test_trailing_list_is_not_moved_across_pages():
    text = (
        "# 文档\n\n"
        "## 第 1 页\n\n这段话完整。\n\n- 项目一\n- 项目二\n\n"
        "## 第 2 页\n\n第二页内容。"
    )
    chunks = split_markdown(text, "doc", "文档")
    page1 = [chunk for chunk in chunks if "第 1 页" in chunk.heading]
    assert page1
    assert "项目一" in page1[0].content and "项目二" in page1[0].content


def test_closing_quote_stays_with_sentence():
    chunks = split_markdown(
        "# 标题\n\n他说：“完成。”然后下一句。", "doc", "标题"
    )
    assert any("完成。”" in chunk.content for chunk in chunks)
    assert all(chunk.content.strip() != "”" for chunk in chunks)


def test_complete_pages_are_not_merged():
    text = (
        "# 文档\n\n"
        "## 第 1 页\n\n第一页完整内容。\n\n"
        "## 第 2 页\n\n第二页完整内容。"
    )
    chunks = split_markdown(text, "doc", "文档")
    page1 = [c for c in chunks if "第 1 页" in c.heading]
    page2 = [c for c in chunks if "第 2 页" in c.heading]
    assert page1 and page2
    assert all("第二页" not in c.content for c in page1)
    assert all("第一页" not in c.content for c in page2)


def test_pdf_style_soft_wraps_are_merged_before_splitting():
    text = (
        "# 标题\n\n## 第 1 页\n\n"
        "这是一段被 PDF 硬换行切开的\n"
        "完整句子，仍然属于同一段。\n"
        "第三行继续说明同一件事。"
    )
    chunks = split_markdown(text, "doc", "标题")
    assert len(chunks) == 1
    assert "硬换行切开的 完整句子" in chunks[0].content
    assert chunks[0].content.endswith("。")


def test_early_clause_does_not_create_tiny_fragments():
    text = "# 标题\n\n" + "开始，" + "很长句子" * 400 + "。"
    chunks = split_markdown(text, "doc", "标题")
    assert len(chunks) >= 2
    assert all(count_tokens(chunk.content) > 100 for chunk in chunks[:-1])


def test_indented_fence_inside_list_is_isolated():
    text = (
        "# 安装\n\n"
        "1. 写入配置：\n\n"
        "   ```python\n"
        "   def hello():\n"
        "       print('hi')\n"
        "   ```\n\n"
        "2. 保存文件。"
    )
    chunks = split_markdown(text, "doc", "标题")
    code_chunks = [c for c in chunks if "```" in c.content]
    assert len(code_chunks) == 1
    assert "def hello" in code_chunks[0].content
    assert "保存文件" not in code_chunks[0].content
    for chunk in chunks:
        if "```" not in chunk.content:
            assert "def hello" not in chunk.content


def test_tilde_fence_is_isolated():
    text = "# 标题\n\n说明。\n\n~~~python\nprint(1)\n~~~\n\n后续。"
    chunks = split_markdown(text, "doc", "标题")
    code_chunks = [c for c in chunks if "~~~" in c.content]
    assert len(code_chunks) == 1
    assert "print(1)" in code_chunks[0].content
    assert "说明。" not in code_chunks[0].content


def test_placeholder_like_text_is_preserved():
    text = "# 标题\n\n正文 @@CHUNK_BLOCK_0@@ 结束。"
    chunks = split_markdown(text, "doc", "标题")
    assert any("@@CHUNK_BLOCK_0@@" in chunk.content for chunk in chunks)

    with_code = text + "\n\n```python\nprint(1)\n```"
    chunks = split_markdown(with_code, "doc", "标题")
    assert any("@@CHUNK_BLOCK_0@@" in chunk.content for chunk in chunks)
    assert sum("print(1)" in chunk.content for chunk in chunks) == 1
    assert all(not chunk.content.strip().isdigit() for chunk in chunks)


def test_document_ending_with_block_has_no_index_junk():
    text = "# 标题\n\n前言。\n\n```python\nprint(1)\n```"
    chunks = split_markdown(text, "doc", "标题")
    assert any(chunk.content == "前言。" for chunk in chunks)
    assert all(not chunk.content.strip().isdigit() for chunk in chunks)


def test_crlf_and_lf_produce_identical_chunks():
    lf = "# 标题\n\n第一句。\n\n第二句。"
    crlf = lf.replace("\n", "\r\n")
    assert [c.content for c in split_markdown(lf, "d", "T")] == [
        c.content for c in split_markdown(crlf, "d", "T")
    ]
    assert chunker_hash(crlf, 512, 80) == chunker_hash(lf, 512, 80)


def test_large_unpunctuated_text_is_chunked_linearly():
    text = "# 标题\n\n" + "中" * 100_000
    chunks = split_markdown(text, "doc", "标题")
    assert len(chunks) >= 150
    assert all(count_tokens(c.content) <= 512 + 8 for c in chunks)
