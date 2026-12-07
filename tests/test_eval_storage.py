import json
from pathlib import Path

import pytest

from agentlab.core.config import Settings
from agentlab.eval import storage


def _settings(tmp_path):
    return Settings(_env_file=None, eval_dir=str(tmp_path / "eval"))


def test_split_pages_pdf_slides_and_no_headings():
    body = "# 标题\n\n## 第 1 页\n\n甲\n\n## 第 2 页\n\n乙"
    assert storage.split_pages(body) == [(1, "甲"), (2, "乙")]
    slides = "# T\n\n## 幻灯片 1\n\n丙"
    assert storage.split_pages(slides) == [(1, "丙")]
    assert storage.split_pages("无页码正文") == [(0, "无页码正文")]


def test_write_source_documents_creates_pages(tmp_path):
    settings = _settings(tmp_path)
    manifest = storage.write_source_documents(
        settings,
        [
            {
                "doc_id": "pdf-a",
                "title": "A",
                "body": "## 第 1 页\n\n甲\n\n## 第 2 页\n\n乙",
            }
        ],
    )
    assert manifest == [{"doc_id": "pdf-a", "title": "A", "pages": 2}]
    root = Path(settings.eval_dir)
    assert (root / "source" / "pdf-a.md").is_file()
    assert (root / "pages" / "pdf-a__page-001.md").is_file()
    assert "甲" in (root / "pages" / "pdf-a__page-001.md").read_text(encoding="utf-8")


def test_candidate_from_pair_maps_page_and_type():
    pair = {
        "question": "Q",
        "answer": "A",
        "context": "ctx",
        "qa_type": "single_hop",
        "difficulty": "easy",
        "source": "pdf-a__page-003.md",
    }
    candidate = storage.candidate_from_pair(pair, 1)
    assert candidate["id"] == "c001"
    assert candidate["doc_id"] == "pdf-a"
    assert candidate["page"] == 3
    assert candidate["type"] == "factual"
    assert candidate["relevant"] == [{"doc_id": "pdf-a", "page": 3}]
    distractor = storage.candidate_from_pair({**pair, "qa_type": "distractor"}, 2)
    assert distractor["type"] == "distractor"
    assert distractor["relevant"] == []


def test_set_validation_and_crud(tmp_path):
    settings = _settings(tmp_path)
    questions = [
        {
            "id": "q001",
            "question": "Q",
            "type": "factual",
            "relevant": [{"doc_id": "pdf-a", "page": 1}],
            "reference_answer": "A",
            "notes": "",
        }
    ]
    storage.save_set(settings, "golden", questions)
    loaded = storage.load_set(settings, "golden")
    assert loaded["name"] == "golden"
    assert loaded["questions"] == questions
    assert [s["name"] for s in storage.list_sets(settings)] == ["golden"]

    with pytest.raises(storage.EvalStorageError):
        storage.save_set(settings, "Bad Name", questions)
    with pytest.raises(storage.EvalStorageError):
        storage.validate_questions(
            [{**questions[0], "type": "unknown"}], settings.eval_max_questions
        )
    with pytest.raises(storage.EvalStorageError):
        storage.load_set(settings, "missing")
    storage.delete_set(settings, "golden")
    assert storage.list_sets(settings) == []


def test_save_set_preserves_created_at_on_update(tmp_path):
    settings = _settings(tmp_path)
    questions = [
        {
            "id": "q001",
            "question": "Q",
            "type": "factual",
            "relevant": [{"doc_id": "pdf-a", "page": 1}],
            "reference_answer": "A",
            "notes": "",
        }
    ]
    first = storage.save_set(settings, "golden", questions)
    updated = storage.save_set(
        settings, "golden", [{**questions[0], "question": "Q2"}]
    )
    assert updated["created_at"] == first["created_at"]
    assert storage.load_set(settings, "golden")["questions"][0]["question"] == "Q2"


def test_save_set_tolerates_malformed_existing_metadata(tmp_path):
    settings = _settings(tmp_path)
    path = Path(settings.eval_dir) / "sets" / "golden.json"
    path.parent.mkdir(parents=True)
    path.write_text("[]", encoding="utf-8")
    questions = [
        {
            "id": "q001",
            "question": "Q",
            "type": "factual",
            "relevant": [],
            "reference_answer": "A",
            "notes": "",
        }
    ]
    saved = storage.save_set(settings, "golden", questions)
    assert saved["questions"][0]["question"] == "Q"


def test_candidates_and_reports_roundtrip(tmp_path):
    settings = _settings(tmp_path)
    storage.save_candidates(settings, "job1", [{"id": "c001"}])
    assert storage.load_candidates(settings, "job1") == [{"id": "c001"}]
    storage.save_report(settings, "job1", {"metrics": {"recall@1": 0.5}})
    assert storage.load_report(settings, "job1")["metrics"]["recall@1"] == 0.5
    assert [r["name"] for r in storage.list_reports(settings)] == ["job1"]
    assert json.loads((Path(settings.eval_dir) / "reports" / "job1.json").read_text())["metrics"]


def test_write_source_documents_incremental_clears_stale_pages(tmp_path):
    settings = _settings(tmp_path)
    storage.write_source_documents(
        settings,
        [
            {"doc_id": "doc-a", "title": "A", "body": "## 第 1 页\n\n甲\n\n## 第 2 页\n\n乙"},
            {"doc_id": "doc-b", "title": "B", "body": "## 第 1 页\n\n丙\n\n## 第 2 页\n\n丁"},
        ],
    )
    root = Path(settings.eval_dir)
    storage.write_source_documents(
        settings,
        [{"doc_id": "doc-a", "title": "A", "body": "## 第 1 页\n\n甲改"}],
        replace_all=False,
    )
    assert (root / "pages" / "doc-a__page-001.md").is_file()
    assert not (root / "pages" / "doc-a__page-002.md").exists()
    assert "甲改" in (root / "pages" / "doc-a__page-001.md").read_text(encoding="utf-8")
    assert (root / "pages" / "doc-b__page-001.md").is_file()
    assert (root / "pages" / "doc-b__page-002.md").is_file()
    assert (root / "source" / "doc-b.md").is_file()


def test_write_source_documents_validates_before_destructive_clear(tmp_path):
    settings = _settings(tmp_path)
    storage.write_source_documents(
        settings, [{"doc_id": "keep", "title": "K", "body": "## 第 1 页\n\n保留"}]
    )
    root = Path(settings.eval_dir)
    with pytest.raises(storage.EvalStorageError):
        storage.write_source_documents(
            settings, [{"doc_id": "Bad Id", "title": "X", "body": "## 第 1 页\n\n新"}]
        )
    assert (root / "source" / "keep.md").is_file()
    assert (root / "pages" / "keep__page-001.md").is_file()


def test_split_pages_rejects_duplicate_page_numbers():
    body = "## 第 1 页\n\n甲\n\n## 第 1 页\n\n乙"
    with pytest.raises(storage.EvalStorageError):
        storage.split_pages(body)


def test_candidate_from_pair_rejects_unknown_type_and_negative():
    pair = {
        "question": "Q",
        "answer": "A",
        "context": "ctx",
        "qa_type": "single_hop",
        "difficulty": "easy",
        "source": "pdf-a__page-001.md",
    }
    with pytest.raises(storage.EvalStorageError):
        storage.candidate_from_pair({**pair, "qa_type": "weird"}, 1)
    negative = storage.candidate_from_pair({**pair, "qa_type": "negative"}, 2)
    assert negative["type"] == "negative"
    assert negative["relevant"] == []


def test_list_reports_summary_and_ordering(tmp_path):
    settings = _settings(tmp_path)
    storage.save_report(
        settings,
        "older",
        {
            "created_at": "2024-01-01T00:00:00+00:00",
            "retrieval": {"recall@1": 0.4},
            "answer": {"score": 0.5},
        },
    )
    storage.save_report(
        settings,
        "newer",
        {
            "created_at": "2024-02-01T00:00:00+00:00",
            "aggregate": {"score": 0.9},
        },
    )
    reports = storage.list_reports(settings)
    assert [r["name"] for r in reports] == ["newer", "older"]
    assert reports[0]["summary"] == {"score": 0.9}
    assert reports[1]["summary"] == {"retrieval": {"recall@1": 0.4}, "answer": {"score": 0.5}}
