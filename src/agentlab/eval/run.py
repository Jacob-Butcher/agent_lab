"""评测编排：逐题完成检索、作答与打分，并汇总生成报告。"""

from collections.abc import Callable
from datetime import UTC, datetime
from typing import Any

from agentlab.eval.answers import answer_question
from agentlab.eval.judge import judge_samples
from agentlab.eval.metrics import (
    NEGATIVE_TYPES,
    finite,
    is_relevant,
    mean,
    mrr_at,
    ndcg_at,
    page_from_heading,
    recall_at,
)
from agentlab.observability import observation, trace_attributes

__all__ = [
    "is_relevant",
    "mrr_at",
    "ndcg_at",
    "page_from_heading",
    "recall_at",
    "run_evaluation",
]


async def run_evaluation(
    services,
    questions: list[dict],
    top_k: int = 10,
    threshold: float | None = None,
    use_judge: bool = True,
    judge_fn=None,
    progress: Callable[[int, int, str], None] | None = None,
    expand_neighbors: bool = False,
) -> dict[str, Any]:
    settings = services.settings
    effective_top_k = max(1, min(20, top_k))
    effective_threshold = (
        threshold if threshold is not None else settings.rag_score_threshold
    )
    effective_threshold = max(0.0, min(1.0, effective_threshold))

    total = len(questions)
    per_question: list[dict] = []
    samples: list[dict] = []
    grouped: dict[str, dict[str, list[float]]] = {}
    negatives = 0
    false_positives = 0
    retrieval_mode = "vector"

    for index, item in enumerate(questions, 1):
        is_negative = item["type"] in NEGATIVE_TYPES
        try:
            result = await services.kb.retrieve_full(
                item["question"],
                top_k=effective_top_k,
                threshold=effective_threshold,
                expand_neighbors=expand_neighbors,
            )
            retrieval_mode = result.mode or "vector"
            rows = result.chunks
            hits = [is_relevant(row, item["relevant"]) for row in rows]
            if is_negative:
                metrics = {"negative_fp": 1.0 if rows else 0.0}
            else:
                ideal_count = max(1, len(item["relevant"]))
                metrics = {
                    "recall@1": recall_at(hits, 1),
                    "recall@3": recall_at(hits, 3),
                    "recall@5": recall_at(hits, 5),
                    "mrr": mrr_at(hits, 10),
                    "ndcg": ndcg_at(hits, 10, ideal_count=ideal_count),
                }
            context_rows = result.context_chunks or rows
            with trace_attributes(
                trace_name="eval-answer", tags=["eval"]
            ), observation(
                "eval-answer",
                model=getattr(services.chat, "model_name", None),
                input=[{"role": "user", "content": item["question"]}],
                metadata={"retrieved_chunks": len(rows)},
            ) as span:
                answer = await answer_question(
                    services.chat, item["question"], rows, context=result.context
                )
                if span is not None:
                    span.update(
                        output=[{"role": "assistant", "content": answer}]
                    )
        except Exception as exc:
            per_question.append(
                {
                    "id": item["id"],
                    "question": item["question"],
                    "type": item["type"],
                    "reference_answer": item["reference_answer"],
                    "answer": "",
                    "retrieved": [],
                    "retrieval_metrics": {},
                    "scores": None,
                    "error": str(exc)[:300],
                }
            )
            if progress is not None:
                progress(index, total, item["id"])
            continue

        bucket = grouped.setdefault(item["type"], {})
        for key, value in metrics.items():
            bucket.setdefault(key, []).append(value)
        if is_negative:
            negatives += 1
            if rows:
                false_positives += 1

        per_question.append(
            {
                "id": item["id"],
                "question": item["question"],
                "type": item["type"],
                "reference_answer": item["reference_answer"],
                "answer": answer,
                "retrieved": [
                    {
                        "doc_id": row.doc_id,
                        "chunk_index": row.chunk_index,
                        "heading": row.heading,
                        "score": finite(row.score),
                        "relevant": hit,
                    }
                    for row, hit in zip(rows, hits, strict=True)
                ],
                "retrieval_metrics": dict(metrics),
                "scores": None,
            }
        )
        samples.append(
            {
                "question": item["question"],
                "answer": answer,
                "reference": item["reference_answer"],
                "contexts": [row.content for row in context_rows],
            }
        )
        if progress is not None:
            progress(index, total, item["id"])

    answer_metrics: dict[str, float | None] = {
        "correctness": None,
        "faithfulness": None,
        "answer_relevancy": None,
        "llm_context_precision_with_reference": None,
        "context_recall": None,
    }
    answer_judge = "disabled"
    if use_judge:
        scores, answer_judge = await judge_samples(
            settings, samples, judge_fn
        )
        ok_entries = [entry for entry in per_question if not entry.get("error")]
        for entry, score in zip(ok_entries, scores, strict=False):
            entry["scores"] = {key: finite(value) for key, value in score.items()}
        for key in answer_metrics:
            values = [finite(score.get(key)) for score in scores]
            answer_metrics[key] = mean(
                [value for value in values if value is not None]
            )

    def aggregate_bucket(bucket: dict[str, list[float]]) -> dict[str, float | None]:
        return {key: mean(values) for key, values in bucket.items()}

    non_negative = {
        qtype: bucket
        for qtype, bucket in grouped.items()
        if qtype not in NEGATIVE_TYPES
    }
    retrieval = aggregate_bucket(
        {
            "recall@1": [
                m for bucket in non_negative.values() for m in bucket.get("recall@1", [])
            ],
            "recall@3": [
                m for bucket in non_negative.values() for m in bucket.get("recall@3", [])
            ],
            "recall@5": [
                m for bucket in non_negative.values() for m in bucket.get("recall@5", [])
            ],
            "mrr": [
                m for bucket in non_negative.values() for m in bucket.get("mrr", [])
            ],
            "ndcg": [
                m for bucket in non_negative.values() for m in bucket.get("ndcg", [])
            ],
            "negative_fp_rate": (
                [round(false_positives / negatives, 4)] if negatives else []
            ),
        }
    )

    by_type = {
        qtype: aggregate_bucket(bucket) for qtype, bucket in grouped.items()
    }

    return {
        "created_at": datetime.now(UTC).isoformat(),
        "config": {
            "top_k": effective_top_k,
            "threshold": effective_threshold,
            "judge": use_judge,
            "chat_model": settings.chat_model,
            "embedding_model": settings.embedding_model,
            "retrieval": retrieval_mode,
            "expand_neighbors": expand_neighbors,
        },
        "retrieval": retrieval,
        "answer_judge": answer_judge,
        "answer": answer_metrics,
        "aggregate": {"retrieval": retrieval, "answer": answer_metrics, "by_type": by_type},
        "errors": sum(1 for q in per_question if q.get("error")),
        "per_question": per_question,
    }
