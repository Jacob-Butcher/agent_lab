"""Langfuse 坏例闭环：评测集导入、trace 提升为坏例与离线实验回归。

脚本入口见 ``scripts/langfuse_badcase.py`` 与 ``scripts/run_langfuse_experiment.py``；
本模块集中实现可复用的数据映射、实验 task 与 evaluator，便于单元测试。
"""

from __future__ import annotations

import asyncio
import logging
import re
import subprocess
import time
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from typing import Any

from agentlab.core.config import Settings
from agentlab.core.models import Retrieved
from agentlab.eval import storage
from agentlab.eval.answers import answer_question
from agentlab.eval.judge import judge_samples
from agentlab.eval.metrics import (
    NEGATIVE_TYPES,
    finite,
    is_relevant,
    mrr_at,
    ndcg_at,
    recall_at,
)
from agentlab.rag.splitter import CHUNKER_VERSION

logger = logging.getLogger(__name__)

DEFAULT_DATASET = "agentlab-badcases"
EXPERIMENT_NAME = "badcase-regression"
_CITATION_RE = re.compile(r"\[[a-z0-9][a-z0-9._-]{0,63}#\d+\]")


def build_client(settings: Settings) -> Any:
    """按应用配置构建 Langfuse SDK client；凭据缺失时给出明确错误。"""
    if settings.is_mock or not settings.langfuse_public_key or not settings.langfuse_secret_key:
        raise ValueError(
            "需要配置 LANGFUSE_PUBLIC_KEY / LANGFUSE_SECRET_KEY 且 MODEL_PROVIDER 非 mock"
        )
    from langfuse import Langfuse

    return Langfuse(
        public_key=settings.langfuse_public_key,
        secret_key=settings.langfuse_secret_key,
        base_url=settings.langfuse_base_url,
        environment=settings.langfuse_tracing_environment,
    )


def dataset_item_from_question(
    set_name: str, question: dict, *, source: str = "eval_import"
) -> dict[str, Any]:
    """把本地评测集题目映射为 Langfuse Dataset item 创建参数。"""
    qid = str(question["id"])
    return {
        "id": f"{set_name}-{qid}",
        "input": {"question": str(question["question"])},
        "expected_output": {
            "answer": str(question["reference_answer"]),
            "relevant_pages": list(question.get("relevant") or []),
            "type": str(question["type"]),
        },
        "metadata": {
            "source": source,
            "set": set_name,
            "question_id": qid,
            "type": str(question["type"]),
            "notes": str(question.get("notes") or ""),
            "status": "open",
        },
    }


def dataset_item_from_trace(
    *,
    trace_id: str,
    question: str,
    expected_answer: str,
    relevant: list[dict[str, int]] | None = None,
    failure_category: str | None = None,
    severity: str | None = None,
    comment: str | None = None,
    observation_id: str | None = None,
    item_id: str | None = None,
) -> dict[str, Any]:
    """把人工确认过的 trace 映射为坏例 dataset item 创建参数。"""
    metadata: dict[str, Any] = {
        "source": "trace_promotion",
        "source_trace_id": trace_id,
        "status": "open",
        "created_at": datetime.now(UTC).isoformat(),
    }
    if failure_category:
        metadata["failure_category"] = failure_category
    if severity:
        metadata["severity"] = severity
    if comment:
        metadata["comment"] = comment
    payload: dict[str, Any] = {
        "id": item_id or f"badcase-{trace_id}",
        "input": {"question": question},
        "expected_output": {
            "answer": expected_answer,
            "relevant_pages": list(relevant or []),
        },
        "metadata": metadata,
        "source_trace_id": trace_id,
    }
    if observation_id:
        payload["source_observation_id"] = observation_id
    return payload


def _ensure_dataset(client: Any, dataset: str) -> None:
    """确保数据集存在；Langfuse create_dataset 对已存在名称幂等更新。"""
    client.create_dataset(
        name=dataset,
        description="Agent Lab 坏例与回归评测数据集",
        metadata={"managed_by": "agentlab"},
    )


def import_eval_sets(
    client: Any,
    settings: Settings,
    *,
    dataset: str = DEFAULT_DATASET,
    set_names: list[str] | None = None,
) -> dict[str, Any]:
    """把 ``data/eval/sets/*.json`` 导入 Langfuse Dataset，返回导入摘要。"""
    names = set_names or [item["name"] for item in storage.list_sets(settings)]
    if not names:
        raise ValueError("没有可导入的评测集，请先在评测页面保存评测集")
    _ensure_dataset(client, dataset)
    imported: list[str] = []
    items = 0
    for name in names:
        data = storage.load_set(settings, name)
        for question in data.get("questions", []):
            payload = dataset_item_from_question(name, question)
            client.create_dataset_item(dataset_name=dataset, **payload)
            imported.append(payload["id"])
            items += 1
    return {"dataset": dataset, "sets": names, "items": items, "ids": imported}


def promote_trace(
    client: Any,
    *,
    dataset: str,
    trace_id: str,
    question: str,
    expected_answer: str,
    relevant: list[dict[str, int]] | None = None,
    failure_category: str | None = None,
    severity: str | None = None,
    comment: str | None = None,
    observation_id: str | None = None,
    item_id: str | None = None,
) -> dict[str, Any]:
    """把单条 trace 提升为坏例 dataset item（expected_output 由人工确认）。"""
    payload = dataset_item_from_trace(
        trace_id=trace_id,
        question=question,
        expected_answer=expected_answer,
        relevant=relevant,
        failure_category=failure_category,
        severity=severity,
        comment=comment,
        observation_id=observation_id,
        item_id=item_id,
    )
    _ensure_dataset(client, dataset)
    client.create_dataset_item(dataset_name=dataset, **payload)
    return {"dataset": dataset, **payload}


DEFAULT_TRIAGE_SCORES = (
    "user_feedback=0",
    "answer_empty=1",
    "retrieval_empty=1",
    "error=1",
    "tool_error=1",
    "cancelled=1",
)


def parse_score_condition(raw: str) -> dict[str, str]:
    """解析 ``name=value`` 形式的分数筛选条件，并按值推断 dataType。"""
    name, sep, value = raw.partition("=")
    name = name.strip()
    value = value.strip()
    if not sep or not name or not value:
        raise ValueError(f"分数条件格式应为 name=value：{raw}")
    lowered = value.lower()
    if lowered in {"true", "false"}:
        data_type, value = "BOOLEAN", lowered
    elif lowered in {"0", "1"}:
        # 应用里的 BOOLEAN score 以 0/1 或 true/false 写入，这里统一转成 API 的 true/false。
        data_type, value = "BOOLEAN", "true" if lowered == "1" else "false"
    else:
        try:
            float(value)
        except ValueError:
            data_type = "CATEGORICAL"
        else:
            data_type = "NUMERIC"
    return {"name": name, "data_type": data_type, "value": value}


def _score_trace_id(score: Any) -> str | None:
    subject = getattr(score, "subject", None)
    if subject is None:
        return None
    kind = getattr(subject, "kind", None)
    kind = getattr(kind, "value", kind)
    if str(kind).lower() == "trace":
        return getattr(subject, "id", None)
    return getattr(subject, "trace_id", None)


def _find_queue(client: Any, queue_name: str) -> Any:
    page = 1
    while True:
        response = client.api.annotation_queues.list_queues(page=page, limit=100)
        for queue in response.data:
            if queue.name == queue_name:
                return queue
        total_pages = getattr(getattr(response, "meta", None), "total_pages", 1) or 1
        if page >= total_pages:
            break
        page += 1
    raise ValueError(f"Langfuse 标注队列不存在：{queue_name}")


def _existing_queue_trace_ids(client: Any, queue_id: str) -> set[str]:
    existing: set[str] = set()
    page = 1
    while True:
        response = client.api.annotation_queues.list_queue_items(
            queue_id, page=page, limit=100
        )
        items = getattr(response, "data", []) or []
        for item in items:
            object_id = getattr(item, "object_id", None)
            if object_id:
                existing.add(str(object_id))
        total_pages = getattr(getattr(response, "meta", None), "total_pages", 1) or 1
        if not items or page >= total_pages:
            break
        page += 1
    return existing


def enqueue_triage_traces(
    client: Any,
    *,
    queue_name: str = "badcase-triage",
    conditions: list[str] | None = None,
    hours: float = 24.0,
    limit: int = 50,
    environment: str | None = None,
    dry_run: bool = False,
    delay_seconds: float = 0.2,
) -> dict[str, Any]:
    """按 BOOLEAN/CATEGORICAL/NUMERIC score 条件筛选 trace 并加入标注队列。"""
    if hours <= 0:
        raise ValueError("hours 必须为正数")
    if limit <= 0:
        raise ValueError("limit 必须为正数")
    parsed_conditions = [
        parse_score_condition(item) for item in (conditions or list(DEFAULT_TRIAGE_SCORES))
    ]
    queue = _find_queue(client, queue_name)
    existing = set() if dry_run else _existing_queue_trace_ids(client, queue.id)
    now = datetime.now(UTC)
    start = now - timedelta(hours=hours)

    matches: list[dict[str, str]] = []
    seen: set[str] = set()
    for condition in parsed_conditions:
        cursor: str | None = None
        while len(matches) < limit:
            kwargs: dict[str, Any] = {
                "limit": min(100, limit - len(matches)),
                "name": condition["name"],
                "data_type": condition["data_type"],
                "value": condition["value"],
                "fields": "subject",
                "from_timestamp": start,
                "to_timestamp": now,
            }
            if environment:
                kwargs["environment"] = environment
            if cursor:
                kwargs["cursor"] = cursor
            response = client.api.scores.get_many(**kwargs)
            scores = getattr(response, "data", []) or []
            for score in scores:
                trace_id = _score_trace_id(score)
                if trace_id and trace_id not in seen:
                    seen.add(trace_id)
                    matches.append(
                        {"trace_id": trace_id, "matched_score": condition["name"]}
                    )
            cursor = getattr(getattr(response, "meta", None), "cursor", None)
            if not cursor or not scores or len(matches) >= limit:
                break

    added: list[str] = []
    skipped: list[str] = []
    errors: list[dict[str, str]] = []
    for match in matches:
        trace_id = match["trace_id"]
        if trace_id in existing:
            skipped.append(trace_id)
            continue
        if dry_run:
            added.append(trace_id)
            continue
        try:
            client.api.annotation_queues.create_queue_item(
                queue.id,
                object_id=trace_id,
                object_type="TRACE",
            )
            added.append(trace_id)
            if delay_seconds > 0:
                time.sleep(delay_seconds)
        except Exception as exc:
            errors.append(
                {"trace_id": trace_id, "error": f"{type(exc).__name__}: {str(exc)[:200]}"}
            )
    return {
        "queue": queue_name,
        "queue_id": queue.id,
        "conditions": parsed_conditions,
        "found": len(matches),
        "added": added,
        "skipped_existing": skipped,
        "errors": errors,
        "dry_run": dry_run,
    }


def _git_sha() -> str:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            check=False,
            timeout=5,
        )
        return result.stdout.strip() if result.returncode == 0 else ""
    except Exception:
        return ""


def config_snapshot(
    settings: Settings,
    *,
    top_k: int,
    threshold: float,
    expand_neighbors: bool,
    judge: bool,
) -> dict[str, str]:
    """实验配置快照；Langfuse experiment metadata 只接受字符串值。"""
    return {
        "chat_model": str(settings.chat_model),
        "embedding_model": str(settings.embedding_model),
        "embedding_dim": str(settings.embedding_dim),
        "rag_top_k": str(settings.rag_top_k),
        "rag_score_threshold": str(settings.rag_score_threshold),
        "hybrid_search_enabled": str(settings.hybrid_search_enabled).lower(),
        "rag_bm25_weight": str(settings.rag_bm25_weight),
        "rag_hybrid_candidates": str(settings.rag_hybrid_candidates),
        "query_expansion_enabled": str(settings.query_expansion_enabled).lower(),
        "query_expansion_count": str(settings.query_expansion_count),
        "rerank_enabled": str(settings.rerank_enabled).lower(),
        "rerank_model": str(settings.rerank_model),
        "rag_neighbor_expansion_enabled": str(settings.rag_neighbor_expansion_enabled).lower(),
        "rag_chunk_size_tokens": str(settings.rag_chunk_size_tokens),
        "rag_chunk_overlap_tokens": str(settings.rag_chunk_overlap_tokens),
        "chunker_version": CHUNKER_VERSION,
        "app_version": str(settings.app_version),
        "git_sha": _git_sha(),
        "top_k": str(top_k),
        "threshold": str(threshold),
        "expand_neighbors": str(expand_neighbors).lower(),
        "judge": str(judge).lower(),
    }


def _item_fields(item: Any) -> dict[str, Any]:
    if isinstance(item, dict):
        return item
    return {
        "input": getattr(item, "input", None),
        "expected_output": getattr(item, "expected_output", None),
        "metadata": getattr(item, "metadata", None),
        "id": getattr(item, "id", None),
    }


def build_task(
    services: Any,
    settings: Settings,
    *,
    top_k: int | None = None,
    threshold: float | None = None,
    expand_neighbors: bool = False,
):
    """构建实验 task：对每条坏例执行检索 + 回答，返回可评估的结构化输出。"""
    effective_top_k = max(1, min(20, top_k if top_k is not None else settings.rag_top_k))
    effective_threshold = (
        threshold if threshold is not None else settings.rag_score_threshold
    )

    async def task(*, item: Any, **kwargs: Any) -> dict[str, Any]:
        fields = _item_fields(item)
        input_data = fields.get("input") or {}
        if isinstance(input_data, dict):
            question = str(input_data.get("question") or input_data.get("query") or "")
        else:
            question = str(input_data)
        result = await services.kb.retrieve_full(
            question,
            top_k=effective_top_k,
            threshold=effective_threshold,
            expand_neighbors=expand_neighbors,
        )
        answer = await answer_question(
            services.chat, question, result.chunks, context=result.context
        )
        context_rows = result.context_chunks or result.chunks
        return {
            "answer": answer,
            "retrieved": [
                {
                    "doc_id": row.doc_id,
                    "chunk_index": row.chunk_index,
                    "title": row.title,
                    "heading": row.heading,
                    "content": row.content,
                    "score": finite(row.score),
                }
                for row in result.chunks
            ],
            "citations": result.citations,
            "context": result.context,
            "contexts": [row.content for row in context_rows],
            "mode": result.mode,
        }

    return task


def retrieval_evaluator(
    *, input: Any, output: Any, expected_output: Any, metadata: Any, **kwargs: Any
) -> list[dict[str, Any]]:
    """复用本地评测指标：recall@k / MRR / nDCG；负例题只算 negative_fp。"""
    expected = expected_output if isinstance(expected_output, dict) else {}
    meta = metadata if isinstance(metadata, dict) else {}
    qtype = meta.get("type") or expected.get("type")
    relevant = expected.get("relevant_pages") or []
    rows_data = (output or {}).get("retrieved", []) if isinstance(output, dict) else []
    rows = [
        Retrieved(
            doc_id=str(row.get("doc_id") or ""),
            chunk_index=int(row.get("chunk_index") or 0),
            title=str(row.get("title") or ""),
            heading=str(row.get("heading") or ""),
            content=str(row.get("content") or ""),
            score=float(finite(row.get("score")) or 0.0),
        )
        for row in rows_data
        if isinstance(row, dict)
    ]
    if qtype in NEGATIVE_TYPES:
        return [{"name": "negative_fp", "value": 1.0 if rows else 0.0}]
    if not relevant:
        return []
    hits = [is_relevant(row, relevant) for row in rows]
    ideal_count = max(1, len(relevant))
    return [
        {"name": "recall@1", "value": recall_at(hits, 1)},
        {"name": "recall@3", "value": recall_at(hits, 3)},
        {"name": "recall@5", "value": recall_at(hits, 5)},
        {"name": "mrr", "value": mrr_at(hits, 10)},
        {"name": "ndcg", "value": ndcg_at(hits, 10, ideal_count=ideal_count)},
    ]


def rule_evaluator(
    *, input: Any, output: Any, expected_output: Any, metadata: Any, **kwargs: Any
) -> list[dict[str, Any]]:
    """规则检查：must_include 覆盖、must_not_include 命中与引用格式存在性。"""
    expected = expected_output if isinstance(expected_output, dict) else {}
    answer = ""
    if isinstance(output, dict):
        answer = str(output.get("answer") or "")
    elif output is not None:
        answer = str(output)
    results: list[dict[str, Any]] = []
    must_include = expected.get("must_include") or []
    if must_include:
        matched = sum(1 for keyword in must_include if str(keyword) in answer)
        results.append(
            {"name": "must_include_coverage", "value": matched / len(must_include)}
        )
    must_not_include = expected.get("must_not_include") or []
    if must_not_include:
        hit = any(str(keyword) in answer for keyword in must_not_include)
        results.append({"name": "must_not_include_hit", "value": 1.0 if hit else 0.0})
    if expected.get("relevant_pages"):
        has_citation = bool(_CITATION_RE.search(answer))
        results.append({"name": "citation_present", "value": 1.0 if has_citation else 0.0})
    return results


def scores_to_evaluations(scores: dict[str, Any]) -> list[dict[str, Any]]:
    """把 judge 返回的指标字典转为 Langfuse evaluation 列表（过滤非有限值）。"""
    evaluations: list[dict[str, Any]] = []
    for name, value in scores.items():
        number = finite(value)
        if number is None:
            continue
        evaluations.append({"name": str(name), "value": number})
    return evaluations


def make_judge_evaluator(settings: Settings):
    """构造回答质量 evaluator；在 evaluator 内复用现有 RAGAS / fallback judge。"""

    async def judge_evaluator(
        *, input: Any, output: Any, expected_output: Any, metadata: Any, **kwargs: Any
    ) -> list[dict[str, Any]]:
        input_data = input if isinstance(input, dict) else {"question": str(input)}
        question = str(input_data.get("question") or input_data.get("query") or "")
        expected = expected_output if isinstance(expected_output, dict) else {}
        reference = str(expected.get("answer") or expected.get("reference_answer") or "")
        answer = str((output or {}).get("answer") or "") if isinstance(output, dict) else ""
        contexts: list[str] = []
        if isinstance(output, dict):
            contexts = [str(item) for item in (output.get("contexts") or [])]
        if not question or not reference:
            return []
        sample = {
            "question": question,
            "answer": answer,
            "reference": reference,
            "contexts": contexts,
        }
        scores, _mode = await judge_samples(settings, [sample])
        if not scores:
            return []
        return scores_to_evaluations(scores[0])

    return judge_evaluator


def aggregate_evaluator(*, item_results: list[Any], **kwargs: Any) -> list[dict[str, Any]]:
    """run-level evaluator：把每个指标在全部样本上求平均，便于跨实验对比。"""
    buckets: dict[str, list[float]] = {}
    for result in item_results:
        for evaluation in getattr(result, "evaluations", []) or []:
            name = getattr(evaluation, "name", "")
            value = finite(getattr(evaluation, "value", None))
            if not name or value is None:
                continue
            buckets.setdefault(name, []).append(value)
    return [
        {"name": f"avg_{name}", "value": round(sum(values) / len(values), 4)}
        for name, values in sorted(buckets.items())
        if values
    ]


async def _bind_langfuse_callbacks(chat: Any) -> Any:
    """若有 Langfuse handler，则把 LLM 调用挂到实验 trace 下。"""
    try:
        from agentlab.observability import langfuse_callback

        handler = langfuse_callback()
        if handler is None:
            return chat
        if hasattr(chat, "with_config"):
            return chat.with_config({"callbacks": [handler]})
    except Exception:
        logger.warning("bind langfuse callbacks failed", exc_info=True)
    return chat


def run_dataset_experiment(
    client: Any,
    settings: Settings,
    *,
    dataset: str = DEFAULT_DATASET,
    run_name: str | None = None,
    top_k: int | None = None,
    threshold: float | None = None,
    expand_neighbors: bool = False,
    judge: bool = False,
    max_concurrency: int = 2,
) -> Any:
    """从 Langfuse Dataset 构造并运行离线实验；返回 SDK ExperimentResult。

    注意：``Langfuse.run_experiment`` 在无运行中事件循环时用 ``asyncio.run`` 执行，
    task/evaluator 的异步代码共享该事件循环；``services`` 因此在 task 内惰性创建。
    该函数应在同步 CLIs 中调用（不要在已运行的 asyncio loop 内调用）。
    """
    effective_top_k = max(1, min(20, top_k if top_k is not None else settings.rag_top_k))
    effective_threshold = (
        threshold if threshold is not None else settings.rag_score_threshold
    )
    dataset_client = client.get_dataset(dataset)
    if not dataset_client.items:
        raise ValueError(f"Langfuse 数据集为空：{dataset}")
    experiment_settings = settings.model_copy(update={"ingest_on_startup": False})

    holder: dict[str, Any] = {"services": None, "lock": None, "loop": None}

    async def get_services():
        loop = asyncio.get_running_loop()
        if holder["loop"] is not loop:
            holder["loop"] = loop
            holder["services"] = None
            holder["lock"] = asyncio.Lock()
        if holder["services"] is None:
            async with holder["lock"]:
                if holder["services"] is None:
                    from agentlab.app.services import build_services

                    holder["services"] = await build_services(experiment_settings)
        return holder["services"]

    async def task(*, item: Any, **kwargs: Any) -> dict[str, Any]:
        services = await get_services()
        bounded_chat = await _bind_langfuse_callbacks(services.chat)
        # 每次调用构造轻量 shim，避免并发任务修改共享 services.chat。
        shim = SimpleNamespace(kb=services.kb, chat=bounded_chat)
        item_task = build_task(
            shim,
            experiment_settings,
            top_k=effective_top_k,
            threshold=effective_threshold,
            expand_neighbors=expand_neighbors,
        )
        return await item_task(item=item, **kwargs)

    evaluators: list[Callable[..., Awaitable[Any] | Any]] = [
        retrieval_evaluator,
        rule_evaluator,
    ]
    if judge:
        evaluators.append(make_judge_evaluator(experiment_settings))
    snapshot = config_snapshot(
        experiment_settings,
        top_k=effective_top_k,
        threshold=effective_threshold,
        expand_neighbors=expand_neighbors,
        judge=judge,
    )
    run_label = run_name or datetime.now(UTC).strftime("local-%Y%m%d-%H%M%S")
    return client.run_experiment(
        name=EXPERIMENT_NAME,
        run_name=run_label,
        description="Agent Lab 坏例回归实验（检索指标 + 规则检查 + 可选回答评审）",
        data=dataset_client.items,
        task=task,
        evaluators=evaluators,
        run_evaluators=[aggregate_evaluator],
        max_concurrency=max_concurrency,
        metadata=snapshot,
    )
