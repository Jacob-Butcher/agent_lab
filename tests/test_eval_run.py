import json

import pytest

from agentlab.core.config import Settings
from agentlab.core.models import Retrieved
from agentlab.eval.run import run_evaluation
from agentlab.rag.retriever import RetrievalResult


class FakeKB:
    def __init__(self, rows):
        self._rows = rows

    async def retrieve_full(
        self, query, top_k=None, threshold=None, *, expand_neighbors=False
    ):
        rows = self._rows.get(query, [])
        context = "\n\n".join(
            f"[{r.doc_id}#{r.chunk_index}] {r.title} / {r.heading}\n{r.content}"
            for r in rows
        )
        return RetrievalResult(chunks=rows, citations=[], context=context)


class FailingKB(FakeKB):
    def __init__(self, rows, fail_query):
        super().__init__(rows)
        self._fail_query = fail_query

    async def retrieve_full(
        self, query, top_k=None, threshold=None, *, expand_neighbors=False
    ):
        if query == self._fail_query:
            raise RuntimeError("retrieval exploded")
        return await super().retrieve_full(
            query, top_k, threshold, expand_neighbors=expand_neighbors
        )


class FakeChat:
    async def ainvoke(self, messages):
        class Result:
            content = "回答"

        return Result()


class CaptureChat(FakeChat):
    def __init__(self):
        self.messages = None

    async def ainvoke(self, messages):
        self.messages = messages
        return await super().ainvoke(messages)


class NeighborKB(FakeKB):
    """模拟开启邻页扩展：context/context_chunks 比主命中多一页。"""

    async def retrieve_full(
        self, query, top_k=None, threshold=None, *, expand_neighbors=False
    ):
        result = await super().retrieve_full(
            query, top_k, threshold, expand_neighbors=expand_neighbors
        )
        if not expand_neighbors:
            return result
        neighbor = Retrieved("pdf-a", 99, "A", "第 2 页", "邻居补充内容", 0.0)
        context = result.context + "\n\n邻居补充内容"
        return RetrievalResult(
            chunks=result.chunks,
            citations=[],
            context=context,
            context_chunks=[*result.chunks, neighbor],
        )


class FakeServices:
    def __init__(self, rows):
        self.settings = Settings(_env_file=None, model_provider="mock")
        self.kb = FakeKB(rows)
        self.chat = FakeChat()


async def test_eval_uses_expanded_context_when_enabled():
    row = Retrieved("pdf-a", 0, "A", "第 1 页", "正文", 0.9)
    services = FakeServices({})
    services.kb = NeighborKB({"Q": [row]})
    services.chat = CaptureChat()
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
    captured = {}

    async def judge(samples):
        captured["samples"] = samples
        return [{"faithfulness": 1.0} for _ in samples], "custom"

    report = await run_evaluation(
        services,
        questions,
        use_judge=True,
        judge_fn=judge,
        expand_neighbors=True,
    )
    prompt = "\n".join(str(message.content) for message in services.chat.messages)
    assert "邻居补充内容" in prompt
    assert any(
        "邻居补充内容" in context
        for sample in captured["samples"]
        for context in sample["contexts"]
    )
    assert report["config"]["expand_neighbors"] is True


async def test_run_evaluation_with_fake_judge():
    row = Retrieved("pdf-a", 0, "A", "第 1 页", "正文", 0.9)
    services = FakeServices({"Q": [row]})
    questions = [
        {
            "id": "q001",
            "question": "Q",
            "type": "factual",
            "relevant": [{"doc_id": "pdf-a", "page": 1}],
            "reference_answer": "A",
            "notes": "",
        },
        {
            "id": "q002",
            "question": "N",
            "type": "negative",
            "relevant": [],
            "reference_answer": "知识库中未找到明确依据",
            "notes": "",
        },
        {
            "id": "q003",
            "question": "M",
            "type": "factual",
            "relevant": [{"doc_id": "pdf-b", "page": 1}],
            "reference_answer": "B",
            "notes": "",
        },
    ]

    async def judge(samples):
        return [
            {"faithfulness": 1.0, "answer_relevancy": 0.8}
            for _ in samples
        ], "fallback"

    report = await run_evaluation(
        services,
        questions,
        top_k=5,
        threshold=0.0,
        use_judge=True,
        judge_fn=judge,
        expand_neighbors=True,
    )

    assert report["config"]["expand_neighbors"] is True
    assert report["retrieval"]["recall@1"] == 0.5
    assert report["retrieval"]["mrr"] == 0.5
    assert report["retrieval"]["negative_fp_rate"] == 0.0
    assert report["answer_judge"] == "fallback"
    assert report["answer"]["faithfulness"] == pytest.approx(1.0)
    assert len(report["per_question"]) == 3
    assert report["aggregate"]["answer"]["faithfulness"] == pytest.approx(1.0)
    by_type = report["aggregate"]["by_type"]
    assert "factual" in by_type
    assert "recall@1" in by_type["factual"]
    assert "negative_fp" not in by_type["factual"]
    assert by_type["negative"] == {"negative_fp": 0.0}


async def test_run_evaluation_reports_ragas_metric_keys():
    row = Retrieved("pdf-a", 0, "A", "第 1 页", "正文", 0.9)
    services = FakeServices({"Q": [row]})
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

    async def judge(samples):
        return [
            {
                "faithfulness": 0.9,
                "answer_relevancy": 0.8,
                "llm_context_precision_with_reference": 0.7,
                "context_recall": 0.6,
            }
            for _ in samples
        ], "ragas"

    report = await run_evaluation(
        services, questions, top_k=5, threshold=0.0, use_judge=True, judge_fn=judge
    )

    assert report["answer_judge"] == "ragas"
    assert report["answer"]["faithfulness"] == pytest.approx(0.9)
    assert report["answer"]["answer_relevancy"] == pytest.approx(0.8)
    assert report["answer"]["llm_context_precision_with_reference"] == pytest.approx(0.7)
    assert report["answer"]["context_recall"] == pytest.approx(0.6)
    assert report["aggregate"]["answer"]["context_recall"] == pytest.approx(0.6)


def _factual(qid="q001", question="Q", doc_id="pdf-a", page=1):
    return {
        "id": qid,
        "question": question,
        "type": "factual",
        "relevant": [{"doc_id": doc_id, "page": page}],
        "reference_answer": "A",
        "notes": "",
    }


def _negative(qid="q002", question="N"):
    return {
        "id": qid,
        "question": question,
        "type": "negative",
        "relevant": [],
        "reference_answer": "知识库中未找到明确依据",
        "notes": "",
    }


async def test_run_evaluation_sanitizes_nan():
    row = Retrieved("pdf-a", 0, "A", "第 1 页", "正文", 0.9)
    services = FakeServices({"Q": [row]})
    questions = [_factual()]

    async def judge(samples):
        return [
            {"faithfulness": float("nan"), "answer_relevancy": 0.8}
            for _ in samples
        ], "ragas"

    report = await run_evaluation(
        services, questions, top_k=5, threshold=0.0, use_judge=True, judge_fn=judge
    )

    entry = report["per_question"][0]
    assert entry["scores"]["faithfulness"] is None
    assert entry["scores"]["answer_relevancy"] == pytest.approx(0.8)
    assert report["answer"]["faithfulness"] is None
    # Must be JSON-serializable with strict NaN handling.
    json.dumps(report, allow_nan=False)


async def test_run_evaluation_continues_after_question_error():
    row = Retrieved("pdf-a", 0, "A", "第 1 页", "正文", 0.9)
    services = FakeServices({"Q": [row]})
    services.kb = FailingKB({"Q": [row]}, fail_query="ERR")
    questions = [_factual(question="Q"), _factual(qid="q002", question="ERR")]

    async def judge(samples):
        return [{"faithfulness": 1.0} for _ in samples], "fallback"

    report = await run_evaluation(
        services, questions, top_k=5, threshold=0.0, use_judge=True, judge_fn=judge
    )

    assert report["errors"] == 1
    assert len(report["per_question"]) == 2
    errored = next(q for q in report["per_question"] if q.get("error"))
    assert errored["id"] == "q002"
    assert errored["retrieved"] == []
    assert errored["answer"] == ""
    assert "retrieval exploded" in errored["error"]
    ok_entry = report["per_question"][0]
    assert ok_entry["scores"] is not None


async def test_run_evaluation_scores_success_after_error():
    row = Retrieved("pdf-a", 0, "A", "第 1 页", "正文", 0.9)
    services = FakeServices({"OK": [row]})
    services.kb = FailingKB({"OK": [row]}, fail_query="ERR")
    questions = [
        _factual(qid="q001", question="ERR"),
        _factual(qid="q002", question="OK"),
    ]

    async def judge(samples):
        return [{"faithfulness": 0.7} for _ in samples], "fallback"

    report = await run_evaluation(
        services, questions, top_k=5, threshold=0.0, use_judge=True, judge_fn=judge
    )

    error_entry = next(q for q in report["per_question"] if q.get("error"))
    ok_entry = next(q for q in report["per_question"] if not q.get("error"))
    assert error_entry["id"] == "q001"
    assert error_entry["scores"] is None
    assert ok_entry["id"] == "q002"
    assert ok_entry["scores"]["faithfulness"] == pytest.approx(0.7)


async def test_run_evaluation_reports_progress():
    row = Retrieved("pdf-a", 0, "A", "第 1 页", "正文", 0.9)
    services = FakeServices({"Q": [row]})
    questions = [
        _factual(question="Q"),
        _factual(qid="q002", question="M", doc_id="pdf-b"),
        _negative(qid="q003"),
    ]
    calls = []

    def progress(index, total, qid):
        calls.append((index, total, qid))

    async def judge(samples):
        return [{"faithfulness": 1.0} for _ in samples], "fallback"

    await run_evaluation(
        services,
        questions,
        top_k=5,
        threshold=0.0,
        use_judge=True,
        judge_fn=judge,
        progress=progress,
    )

    assert len(calls) == 3
    assert [call[2] for call in calls] == ["q001", "q002", "q003"]
    assert all(call[1] == 3 for call in calls)
    assert [call[0] for call in calls] == [1, 2, 3]
