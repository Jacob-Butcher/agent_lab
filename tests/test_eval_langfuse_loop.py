"""Langfuse 坏例闭环：数据映射、导入/提升、实验 task 与 evaluator。"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

import agentlab.eval.langfuse_loop as loop
from agentlab.core.config import Settings
from agentlab.core.models import Retrieved
from agentlab.eval import storage
from agentlab.rag.retriever import RetrievalResult


def _settings(**overrides) -> Settings:
    values = {
        "_env_file": None,
        "model_provider": "mock",
        "memory_backend": "memory",
        "store_backend": "memory",
        "ingest_on_startup": False,
    }
    values.update(overrides)
    return Settings(**values)


class _FakeLangfuse:
    def __init__(self) -> None:
        self.datasets: list[dict] = []
        self.items: list[dict] = []

    def create_dataset(self, **kwargs):
        self.datasets.append(kwargs)

    def create_dataset_item(self, **kwargs):
        self.items.append(kwargs)


def test_dataset_item_from_question_maps_eval_set_schema():
    payload = loop.dataset_item_from_question(
        "smoke",
        {
            "id": "q001",
            "question": "退款多久到账？",
            "type": "factual",
            "relevant": [{"doc_id": "refund", "page": 2}],
            "reference_answer": "一般 3 到 7 个工作日。",
            "notes": "来自退款页",
        },
    )
    assert payload["id"] == "smoke-q001"
    assert payload["input"] == {"question": "退款多久到账？"}
    assert payload["expected_output"] == {
        "answer": "一般 3 到 7 个工作日。",
        "relevant_pages": [{"doc_id": "refund", "page": 2}],
        "type": "factual",
    }
    assert payload["metadata"]["source"] == "eval_import"
    assert payload["metadata"]["set"] == "smoke"
    assert payload["metadata"]["question_id"] == "q001"
    assert payload["metadata"]["status"] == "open"


def test_dataset_item_from_trace_includes_source_trace_and_metadata():
    payload = loop.dataset_item_from_trace(
        trace_id="trace-abc",
        question="问题",
        expected_answer="参考答案",
        relevant=[{"doc_id": "gc", "page": 3}],
        failure_category="retrieval_miss",
        severity="P1",
        comment="未召回正确页",
        observation_id="obs-1",
    )
    assert payload["id"] == "badcase-trace-abc"
    assert payload["source_trace_id"] == "trace-abc"
    assert payload["source_observation_id"] == "obs-1"
    assert payload["expected_output"]["answer"] == "参考答案"
    assert payload["metadata"]["failure_category"] == "retrieval_miss"
    assert payload["metadata"]["severity"] == "P1"
    assert payload["metadata"]["source"] == "trace_promotion"


def test_import_eval_sets_creates_dataset_and_items(tmp_path):
    settings = _settings(eval_dir=str(tmp_path / "eval"))
    storage.save_set(
        settings,
        "smoke",
        [
            {
                "id": "q1",
                "question": "Q1",
                "type": "factual",
                "relevant": [{"doc_id": "d1", "page": 1}],
                "reference_answer": "A1",
            },
            {
                "id": "q2",
                "question": "Q2",
                "type": "negative",
                "relevant": [],
                "reference_answer": "A2",
            },
        ],
    )
    client = _FakeLangfuse()
    summary = loop.import_eval_sets(client, settings, dataset="badcases")
    assert summary["dataset"] == "badcases"
    assert summary["sets"] == ["smoke"]
    assert summary["items"] == 2
    assert len(client.datasets) == 1
    assert client.datasets[0]["name"] == "badcases"
    assert [item["id"] for item in client.items] == ["smoke-q1", "smoke-q2"]
    assert client.items[1]["expected_output"]["type"] == "negative"


def test_import_eval_sets_rejects_empty_store(tmp_path):
    settings = _settings(eval_dir=str(tmp_path / "eval"))
    with pytest.raises(ValueError, match="没有可导入"):
        loop.import_eval_sets(_FakeLangfuse(), settings)


def test_promote_trace_creates_dataset_item():
    client = _FakeLangfuse()
    result = loop.promote_trace(
        client,
        dataset="badcases",
        trace_id="t-1",
        question="Q",
        expected_answer="A",
        relevant=[{"doc_id": "d", "page": 0}],
        failure_category="hallucination",
        severity="P0",
    )
    assert result["dataset"] == "badcases"
    assert client.items[0]["source_trace_id"] == "t-1"
    assert client.items[0]["metadata"]["failure_category"] == "hallucination"


def test_config_snapshot_is_string_valued_and_includes_retrieval_config():
    settings = _settings(app_version="v9")
    snapshot = loop.config_snapshot(
        settings, top_k=5, threshold=0.3, expand_neighbors=True, judge=False
    )
    assert all(isinstance(value, str) for value in snapshot.values())
    assert snapshot["top_k"] == "5"
    assert snapshot["threshold"] == "0.3"
    assert snapshot["expand_neighbors"] == "true"
    assert snapshot["judge"] == "false"
    assert snapshot["app_version"] == "v9"
    assert "chunker_version" in snapshot


def test_build_client_requires_credentials():
    with pytest.raises(ValueError, match="LANGFUSE_PUBLIC_KEY"):
        loop.build_client(_settings())
    with pytest.raises(ValueError, match="非 mock"):
        loop.build_client(_settings(langfuse_public_key="pk", langfuse_secret_key="sk"))


def test_retrieval_evaluator_positive_and_negative():
    output = {
        "retrieved": [
            {"doc_id": "d1", "chunk_index": 0, "heading": "第 1 页", "score": 0.9},
            {"doc_id": "d1", "chunk_index": 1, "heading": "第 2 页", "score": 0.8},
        ]
    }
    expected = {"relevant_pages": [{"doc_id": "d1", "page": 2}], "type": "factual"}
    evaluations = loop.retrieval_evaluator(
        input={"question": "Q"}, output=output, expected_output=expected, metadata={}
    )
    values = {item["name"]: item["value"] for item in evaluations}
    assert values["recall@1"] == 0.0
    assert values["recall@3"] == 1.0
    assert values["mrr"] == 0.5
    assert 0.0 < values["ndcg"] < 1.0

    negative = loop.retrieval_evaluator(
        input={"question": "Q"},
        output={"retrieved": []},
        expected_output={"relevant_pages": [], "type": "negative"},
        metadata={"type": "negative"},
    )
    assert negative == [{"name": "negative_fp", "value": 0.0}]

    skipped = loop.retrieval_evaluator(
        input={"question": "Q"},
        output=output,
        expected_output={"relevant_pages": []},
        metadata={},
    )
    assert skipped == []


def test_rule_evaluator_checks_keywords_and_citation():
    evaluations = loop.rule_evaluator(
        input={"question": "Q"},
        output={"answer": "结论见 [d1#0]，包含 G1。"},
        expected_output={
            "relevant_pages": [{"doc_id": "d1", "page": 0}],
            "must_include": ["G1", "G2"],
            "must_not_include": ["错误术语"],
        },
        metadata={},
    )
    values = {item["name"]: item["value"] for item in evaluations}
    assert values["must_include_coverage"] == 0.5
    assert values["must_not_include_hit"] == 0.0
    assert values["citation_present"] == 1.0


async def test_build_task_returns_structured_output():
    row = Retrieved("d1", 0, "标题", "第 1 页", "正文内容", 0.9)

    class FakeKB:
        async def retrieve_full(self, query, top_k=None, threshold=None, *, expand_neighbors=False):
            return RetrievalResult.from_chunks([row])

    class FakeMessage:
        content = "回答内容 [d1#0]"

    class FakeChat:
        async def ainvoke(self, messages):
            return FakeMessage()

    services = SimpleNamespace(kb=FakeKB(), chat=FakeChat())
    settings = _settings(rag_top_k=3, rag_score_threshold=0.2)
    task = loop.build_task(services, settings, expand_neighbors=True)
    result = await task(item={"input": {"question": "Q"}})
    assert result["answer"] == "回答内容 [d1#0]"
    assert result["retrieved"][0]["doc_id"] == "d1"
    assert result["retrieved"][0]["heading"] == "第 1 页"
    assert result["contexts"] == ["正文内容"]
    assert result["mode"] == "vector"


async def test_make_judge_evaluator_maps_scores(monkeypatch):
    async def fake_judge(settings, samples):
        assert samples[0]["question"] == "Q"
        assert samples[0]["reference"] == "A"
        return [{"faithfulness": 0.8, "correctness": None}], "fallback"

    monkeypatch.setattr(loop, "judge_samples", fake_judge)
    evaluator = loop.make_judge_evaluator(_settings())
    evaluations = await evaluator(
        input={"question": "Q"},
        output={"answer": "A", "contexts": ["ctx"]},
        expected_output={"answer": "A"},
        metadata={},
    )
    assert evaluations == [{"name": "faithfulness", "value": 0.8}]


def test_aggregate_evaluator_means_numeric_scores():
    results = [
        SimpleNamespace(
            evaluations=[SimpleNamespace(name="recall@5", value=1.0)]
        ),
        SimpleNamespace(
            evaluations=[
                SimpleNamespace(name="recall@5", value=0.0),
                SimpleNamespace(name="citation_present", value=1.0),
            ]
        ),
    ]
    aggregate = loop.aggregate_evaluator(item_results=results)
    assert aggregate == [
        {"name": "avg_citation_present", "value": 1.0},
        {"name": "avg_recall@5", "value": 0.5},
    ]


def test_parse_score_condition_infers_data_type():
    assert loop.parse_score_condition("user_feedback=0") == {
        "name": "user_feedback",
        "data_type": "BOOLEAN",
        "value": "false",
    }
    assert loop.parse_score_condition("answer_empty=1") == {
        "name": "answer_empty",
        "data_type": "BOOLEAN",
        "value": "true",
    }
    assert loop.parse_score_condition("flag=true")["value"] == "true"
    assert loop.parse_score_condition("user_feedback_reason=wrong_answer") == {
        "name": "user_feedback_reason",
        "data_type": "CATEGORICAL",
        "value": "wrong_answer",
    }
    assert loop.parse_score_condition("score=0.75") == {
        "name": "score",
        "data_type": "NUMERIC",
        "value": "0.75",
    }
    with pytest.raises(ValueError):
        loop.parse_score_condition("missing-separator")


class _FakeQueuesApi:
    def __init__(self, existing: set[str] | None = None) -> None:
        self.existing = set(existing or ())
        self.created: list[tuple[str, str, str]] = []

    def list_queues(self, *, page=1, limit=100):
        return SimpleNamespace(
            data=[SimpleNamespace(id="queue-1", name="badcase-triage")],
            meta=SimpleNamespace(total_pages=1),
        )

    def list_queue_items(self, queue_id, *, page=1, limit=100):
        items = [SimpleNamespace(object_id=item) for item in sorted(self.existing)]
        return SimpleNamespace(data=items, meta=SimpleNamespace(total_pages=1))

    def create_queue_item(self, queue_id, *, object_id, object_type):
        self.created.append((queue_id, object_id, object_type))
        self.existing.add(object_id)


class _FakeScoresApi:
    def __init__(self, mapping: dict[tuple[str, str], list[str]]) -> None:
        self.mapping = mapping
        self.calls: list[dict] = []

    def get_many(self, **kwargs):
        self.calls.append(kwargs)
        rows = self.mapping.get((kwargs["name"], kwargs["value"]), [])
        data = [
            SimpleNamespace(subject=SimpleNamespace(kind="trace", id=trace_id))
            for trace_id in rows
        ]
        return SimpleNamespace(data=data, meta=SimpleNamespace(cursor=None))


def test_enqueue_triage_traces_filters_and_dedupes():
    queues = _FakeQueuesApi(existing={"t-2"})
    scores = _FakeScoresApi(
        {
            ("user_feedback", "false"): ["t-1", "t-2"],
            ("error", "true"): ["t-2", "t-3"],
        }
    )
    client = SimpleNamespace(
        api=SimpleNamespace(annotation_queues=queues, scores=scores)
    )
    result = loop.enqueue_triage_traces(
        client,
        conditions=["user_feedback=0", "error=1"],
        hours=48,
        limit=10,
        environment="production",
        delay_seconds=0,
    )
    assert result["found"] == 3
    assert result["added"] == ["t-1", "t-3"]
    assert result["skipped_existing"] == ["t-2"]
    assert result["errors"] == []
    assert queues.created == [
        ("queue-1", "t-1", "TRACE"),
        ("queue-1", "t-3", "TRACE"),
    ]
    assert scores.calls[0]["name"] == "user_feedback"
    assert scores.calls[0]["data_type"] == "BOOLEAN"
    assert scores.calls[0]["value"] == "false"
    assert scores.calls[0]["fields"] == "subject"
    assert scores.calls[0]["environment"] == "production"


def test_enqueue_triage_traces_dry_run_does_not_write():
    queues = _FakeQueuesApi()
    scores = _FakeScoresApi({("answer_empty", "true"): ["t-9"]})
    client = SimpleNamespace(
        api=SimpleNamespace(annotation_queues=queues, scores=scores)
    )
    result = loop.enqueue_triage_traces(
        client, conditions=["answer_empty=1"], dry_run=True, delay_seconds=0
    )
    assert result["dry_run"] is True
    assert result["added"] == ["t-9"]
    assert queues.created == []

