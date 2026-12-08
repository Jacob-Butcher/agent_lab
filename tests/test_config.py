import pytest
from pydantic import ValidationError

from agentlab.core.config import Settings


def _settings(**kwargs):
    return Settings(_env_file=None, **kwargs)


def test_mock_provider_needs_no_api_key():
    s = _settings(model_provider="mock")
    s.validate_runtime()
    assert s.is_mock is True


def test_dashscope_requires_api_key():
    s = _settings(model_provider="dashscope", dashscope_api_key="")
    with pytest.raises(ValueError, match="DASHSCOPE_API_KEY"):
        s.validate_runtime()


def test_invalid_provider_rejected():
    with pytest.raises(ValidationError):
        _settings(model_provider="nope")


def test_defaults():
    s = _settings()
    assert s.embedding_dim == 1024
    assert s.rag_top_k == 5
    assert s.max_history_messages == 12
    assert s.memory_retain_messages == 48
    assert s.summary_enabled is True
    assert s.summary_trigger_messages == 24
    assert s.summary_max_chars == 1200
    assert s.summary_timeout_seconds == 10


def test_invalid_memory_settings_rejected():
    with pytest.raises(ValueError, match="MEMORY_RETAIN_MESSAGES"):
        _settings(
            model_provider="mock", max_history_messages=12, memory_retain_messages=8
        ).validate_runtime()
    with pytest.raises(ValueError, match="SUMMARY_TRIGGER_MESSAGES"):
        _settings(
            model_provider="mock", max_history_messages=12, summary_trigger_messages=12
        ).validate_runtime()
    with pytest.raises(ValueError, match="MEMORY_RETAIN_MESSAGES"):
        _settings(
            model_provider="mock",
            max_history_messages=12,
            memory_retain_messages=20,
            summary_trigger_messages=24,
        ).validate_runtime()
    with pytest.raises(ValueError, match="SUMMARY_MAX_CHARS"):
        _settings(model_provider="mock", summary_max_chars=0).validate_runtime()
    with pytest.raises(ValueError, match="SUMMARY_TIMEOUT_SECONDS"):
        _settings(model_provider="mock", summary_timeout_seconds=0).validate_runtime()


def test_kb_defaults():
    s = _settings()
    assert s.upload_dir == "data/uploads"
    assert s.admin_token == ""
    assert s.max_upload_bytes == 50 * 1024 * 1024


def test_document_parsing_defaults():
    s = _settings()
    assert s.max_doc_pages == 100
    assert s.max_doc_chars == 2_000_000
    assert s.image_ocr_enabled is True
    assert s.ocr_model == "qwen-vl-ocr"
    assert s.max_zip_uncompressed == 200 * 1024 * 1024
    assert s.max_zip_entries == 5000


def test_settings_env_override(monkeypatch):
    monkeypatch.setenv("MAX_DOC_PAGES", "7")
    s = Settings(_env_file=None)
    assert s.max_doc_pages == 7


def test_invalid_parsing_limits_rejected():
    with pytest.raises(ValueError, match="MAX_DOC_PAGES"):
        _settings(model_provider="mock", max_doc_pages=0).validate_runtime()


def test_eval_defaults():
    s = _settings()
    assert s.eval_dir == "data/eval"
    assert s.eval_max_questions == 500
    assert s.eval_max_generate_pairs == 100


def test_invalid_eval_limits_rejected():
    with pytest.raises(ValueError, match="EVAL_MAX_QUESTIONS"):
        _settings(model_provider="mock", eval_max_questions=0).validate_runtime()
    with pytest.raises(ValueError, match="EVAL_MAX_GENERATE_PAIRS"):
        _settings(model_provider="mock", eval_max_generate_pairs=4).validate_runtime()


def test_hybrid_defaults():
    s = _settings()
    assert s.hybrid_search_enabled is True
    assert s.rag_bm25_weight == 0.4
    assert s.rag_hybrid_candidates == 20
    assert s.query_expansion_enabled is True
    assert s.query_expansion_count == 2
    assert s.rerank_enabled is True
    assert s.rerank_model == "gte-rerank-v2"
    assert s.rerank_candidates == 20
    assert s.rerank_timeout_seconds == 10
    assert s.rag_neighbor_expansion_enabled is True
    assert s.rag_neighbor_max_chunks == 2
    assert s.rag_neighbor_max_tokens == 800
    assert s.rag_neighbor_min_overlap == 0.2
    assert s.rag_neighbor_skip_noise is True


def test_invalid_hybrid_settings_rejected():
    with pytest.raises(ValueError, match="RAG_BM25_WEIGHT"):
        _settings(model_provider="mock", rag_bm25_weight=1.5).validate_runtime()
    with pytest.raises(ValueError, match="RAG_HYBRID_CANDIDATES"):
        _settings(model_provider="mock", rag_hybrid_candidates=0).validate_runtime()
    with pytest.raises(ValueError, match="QUERY_EXPANSION_COUNT"):
        _settings(model_provider="mock", query_expansion_count=6).validate_runtime()
    with pytest.raises(ValueError, match="RERANK_TIMEOUT_SECONDS"):
        _settings(model_provider="mock", rerank_timeout_seconds=0).validate_runtime()
    with pytest.raises(ValueError, match="RAG_NEIGHBOR_MAX_CHUNKS"):
        _settings(model_provider="mock", rag_neighbor_max_chunks=0).validate_runtime()
    with pytest.raises(ValueError, match="RAG_NEIGHBOR_MAX_TOKENS"):
        _settings(model_provider="mock", rag_neighbor_max_tokens=0).validate_runtime()
    with pytest.raises(ValueError, match="RAG_NEIGHBOR_MIN_OVERLAP"):
        _settings(model_provider="mock", rag_neighbor_min_overlap=1.5).validate_runtime()


def test_chunk_defaults():
    s = _settings()
    assert s.rag_chunk_size_tokens == 512
    assert s.rag_chunk_overlap_tokens == 80


def test_invalid_chunk_settings_rejected():
    with pytest.raises(ValueError, match="RAG_CHUNK_SIZE_TOKENS"):
        _settings(model_provider="mock", rag_chunk_size_tokens=63).validate_runtime()
    with pytest.raises(ValueError, match="RAG_CHUNK_OVERLAP_TOKENS"):
        _settings(model_provider="mock", rag_chunk_overlap_tokens=512).validate_runtime()
    with pytest.raises(ValueError, match="RAG_CHUNK_OVERLAP_TOKENS"):
        _settings(model_provider="mock", rag_chunk_overlap_tokens=-1).validate_runtime()
