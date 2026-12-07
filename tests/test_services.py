from agentlab.app.services import build_services
from agentlab.core.config import Settings

UPLOAD = """---
doc_id: uploaded-faq
title: 上传文档
---
# 上传文档

只存在于 uploads 目录。
"""


async def test_build_services_ingests_upload_dir(tmp_path):
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    (corpus / "builtin.md").write_text(
        "---\ndoc_id: builtin\ntitle: 内置\n---\n# 内置\n\n内置内容。\n",
        encoding="utf-8",
    )
    uploads = tmp_path / "uploads"
    uploads.mkdir()
    (uploads / "uploaded-faq.md").write_text(UPLOAD, encoding="utf-8")
    settings = Settings(
        _env_file=None,
        model_provider="mock",
        memory_backend="memory",
        corpus_dir=str(corpus),
        upload_dir=str(uploads),
    )

    services = await build_services(settings)
    try:
        hashes = await services.store.get_doc_hashes()
        assert "uploaded-faq" in hashes
        assert "builtin" in hashes
        assert len(hashes) == 2
    finally:
        await services.close()


async def test_build_services_builds_bm25_index(tmp_path):
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    (corpus / "builtin.md").write_text(
        "---\ndoc_id: builtin\ntitle: 内置\n---\n# 内置\n\nThreadLocal 内存泄漏。\n",
        encoding="utf-8",
    )
    settings = Settings(
        _env_file=None,
        model_provider="mock",
        memory_backend="memory",
        corpus_dir=str(corpus),
        upload_dir=str(tmp_path / "uploads"),
    )
    services = await build_services(settings)
    try:
        result = await services.retriever.retrieve(
            "ThreadLocal", top_k=3, threshold=0.0
        )
        assert result.chunks
        assert "hybrid" in result.mode
    finally:
        await services.close()
