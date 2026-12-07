"""总览统计路由：聚合知识库、评测集与当前检索模式，供管理看板展示。"""

import importlib.util
from typing import Annotated

from fastapi import APIRouter, Depends

from agentlab.api.auth import require_admin_services
from agentlab.app.services import Services
from agentlab.core.config import Settings
from agentlab.eval import storage
from agentlab.eval.generate import evalseed_available

# 评测集存储的题型是 factual/semantic/distractor/negative，总览沿用生成侧口径展示。
_STORED_TO_SUMMARY_TYPE = {
    "factual": "single_hop",
    "semantic": "multi_hop",
    "distractor": "distractor",
    "negative": "negative",
}
_SUMMARY_TYPES = ("single_hop", "multi_hop", "distractor", "negative")


def _kb_block(docs: list[dict]) -> dict:
    by_source = {"corpus": 0, "uploads": 0}
    for doc in docs:
        source = str(doc.get("source") or "uploads")
        by_source[source] = by_source.get(source, 0) + 1
    recent = sorted(
        docs, key=lambda doc: doc.get("updated_at") or "", reverse=True
    )[:5]
    return {
        "documents": len(docs),
        "chunks": sum(int(doc.get("chunks") or 0) for doc in docs),
        "by_source": by_source,
        "recent": recent,
    }


def _eval_block(settings: Settings) -> dict:
    try:
        sets = storage.list_sets(settings)
        by_type = {name: 0 for name in _SUMMARY_TYPES}
        for item in sets:
            try:
                data = storage.load_set(settings, item["name"])
            except Exception:
                continue
            for question in data.get("questions", []):
                summary_type = _STORED_TO_SUMMARY_TYPE.get(str(question.get("type") or ""))
                if summary_type:
                    by_type[summary_type] += 1
        reports = storage.list_reports(settings)
        return {
            "set_count": len(sets),
            "question_count": sum(int(item.get("count") or 0) for item in sets),
            "by_type": by_type,
            "sets": sets,
            "report_count": len(reports),
            "reports": reports[:5],
            "latest": reports[0] if reports else None,
        }
    except Exception as exc:
        # 评测目录不可读时降级，避免向前端泄露堆栈。
        return {"error": str(exc)}


def _services_block(services: Services) -> dict:
    settings = services.settings
    llm_ready = not settings.is_mock and bool(settings.dashscope_api_key)
    hybrid = settings.hybrid_search_enabled
    expansion = settings.query_expansion_enabled and llm_ready
    rerank = settings.rerank_enabled and llm_ready
    retrieval_mode = "hybrid" if hybrid else "vector"
    if expansion:
        retrieval_mode += "+expand"
    if rerank:
        retrieval_mode += "+rerank"
    return {
        "llm_ready": llm_ready,
        "evalseed": evalseed_available(),
        "ragas": importlib.util.find_spec("ragas") is not None,
        "busy": services.eval_jobs.busy(),
        "active_job": services.eval_jobs.active_job(),
        "hybrid": hybrid,
        "expansion": expansion,
        "rerank": rerank,
        "retrieval_mode": retrieval_mode,
    }


def create_stats_router() -> APIRouter:
    """构建统计路由（前缀 /api/stats）。"""
    router = APIRouter(prefix="/api/stats")
    Admin = Annotated[Services, Depends(require_admin_services)]

    @router.get("/overview")
    async def overview(services: Admin):
        docs = await services.kb.list_docs()
        return {
            "kb": _kb_block(docs),
            "eval": _eval_block(services.settings),
            "services": _services_block(services),
        }

    return router
