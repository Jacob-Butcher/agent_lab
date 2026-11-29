from agentlab.config import Settings
from agentlab.services import build_services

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
