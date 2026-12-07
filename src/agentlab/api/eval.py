"""评测路由：拉取文档、生成候选题、管理评测集、运行评测与读取报告。"""

import importlib.util
from typing import Annotated, Literal

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field

from agentlab.api.auth import require_admin_services
from agentlab.app.services import Services
from agentlab.eval import storage
from agentlab.eval.generate import evalseed_available, generate_candidates
from agentlab.eval.jobs import EvalBusy
from agentlab.eval.run import run_evaluation


class GenerateRequest(BaseModel):
    """生成候选题请求：题量、题型与可选文档范围。"""

    n_pairs: int = Field(default=30, ge=5, le=200)
    types: list[Literal["single_hop", "multi_hop", "distractor"]] = Field(
        default=["single_hop", "multi_hop"], min_length=1
    )
    docs: list[str] | None = None


class RunRequest(BaseModel):
    """运行评测请求：评测集、检索参数与是否做回答评审。"""

    set: str
    top_k: int = Field(default=10, ge=1, le=20)
    threshold: float | None = Field(default=None, ge=0.0, le=1.0)
    judge: bool = True
    expand_neighbors: bool = False


class SetPayload(BaseModel):
    """保存评测集请求体。"""

    questions: list[dict]


def create_eval_router() -> APIRouter:
    """构建评测路由（前缀 /api/eval）。"""
    router = APIRouter(prefix="/api/eval")
    Admin = Annotated[Services, Depends(require_admin_services)]

    @router.get("/status")
    async def status(services: Admin):
        listed = await services.kb.list_docs()
        return {
            "evalseed": evalseed_available(),
            "ragas": importlib.util.find_spec("ragas") is not None,
            "llm_ready": (
                not services.settings.is_mock
                and bool(services.settings.dashscope_api_key)
            ),
            "doc_count": len(listed),
            "busy": services.eval_jobs.busy(),
            "active_job": services.eval_jobs.active_job(),
        }

    @router.get("/docs")
    async def list_eval_docs(services: Admin):
        return {"docs": storage.list_source_docs(services.settings)}

    @router.post("/fetch", status_code=202)
    async def fetch(services: Admin):
        async def runner(job):
            documents = []
            listed = await services.kb.list_docs()
            for index, item in enumerate(listed, 1):
                doc = await services.kb.get_doc(item["doc_id"])
                documents.append(
                    {
                        "doc_id": item["doc_id"],
                        "title": item.get("title") or item["doc_id"],
                        "body": doc["body"],
                    }
                )
                job.progress = int(index * 100 / max(1, len(listed)))
                job.message = f"已拉取 {index}/{len(listed)}"
            manifest = storage.write_source_documents(services.settings, documents)
            return {"docs": manifest}

        try:
            return (await services.eval_jobs.start("fetch", runner)).to_dict()
        except EvalBusy as exc:
            raise HTTPException(status_code=409, detail="已有评测任务在运行") from exc

    @router.post("/generate", status_code=202)
    async def generate(payload: GenerateRequest, services: Admin):
        if not evalseed_available():
            raise HTTPException(
                status_code=503, detail="评测依赖未安装，请运行 uv sync --group eval"
            )
        if payload.docs:
            try:
                for doc_id in payload.docs:
                    storage.safe_name(doc_id)
            except storage.EvalStorageError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
        settings = services.settings
        if settings.is_mock or not settings.dashscope_api_key:
            raise HTTPException(
                status_code=400, detail="生成候选需要真实的 DashScope Key（非 mock）"
            )
        if payload.n_pairs > settings.eval_max_generate_pairs:
            raise HTTPException(status_code=400, detail="n_pairs 超出配置上限")

        async def runner(job):
            result = await generate_candidates(
                settings,
                payload.n_pairs,
                list(payload.types),
                payload.docs,
                job,
            )
            storage.save_candidates(settings, job.id, result["candidates"])
            return result

        try:
            return (await services.eval_jobs.start("generate", runner)).to_dict()
        except EvalBusy as exc:
            raise HTTPException(status_code=409, detail="已有评测任务在运行") from exc

    @router.get("/jobs/{job_id}")
    async def get_job(job_id: str, services: Admin):
        job = services.eval_jobs.get(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail="任务不存在")
        return job.to_dict()

    @router.get("/sets")
    async def sets(services: Admin):
        return {"sets": storage.list_sets(services.settings)}

    @router.get("/sets/{name}")
    async def get_set(name: str, services: Admin):
        try:
            return storage.load_set(services.settings, name)
        except storage.EvalStorageError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @router.put("/sets/{name}")
    async def put_set(name: str, payload: SetPayload, services: Admin):
        try:
            return storage.save_set(services.settings, name, payload.questions)
        except storage.EvalStorageError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @router.delete("/sets/{name}")
    async def delete_set(name: str, services: Admin):
        try:
            storage.delete_set(services.settings, name)
        except storage.EvalStorageError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        return {"deleted": name}

    @router.post("/run", status_code=202)
    async def run(payload: RunRequest, services: Admin):
        try:
            data = storage.load_set(services.settings, payload.set)
        except storage.EvalStorageError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        settings = services.settings
        if payload.judge and (settings.is_mock or not settings.dashscope_api_key):
            raise HTTPException(status_code=400, detail="回答质量评审需要 DashScope Key")

        async def runner(job):
            def progress(index: int, count: int, question_id: str) -> None:
                job.progress = int(index * 100 / max(1, count))
                job.message = f"评测 {index}/{count}（{question_id}）"

            report = await run_evaluation(
                services,
                data["questions"],
                top_k=payload.top_k,
                threshold=payload.threshold,
                use_judge=payload.judge,
                progress=progress,
                expand_neighbors=payload.expand_neighbors,
            )
            storage.save_report(settings, job.id, report)
            return report

        try:
            return (await services.eval_jobs.start("run", runner)).to_dict()
        except EvalBusy as exc:
            raise HTTPException(status_code=409, detail="已有评测任务在运行") from exc

    @router.get("/reports")
    async def reports(services: Admin):
        return {"reports": storage.list_reports(services.settings)}

    @router.get("/reports/{name}")
    async def get_report(name: str, services: Admin):
        try:
            return storage.load_report(services.settings, name)
        except storage.EvalStorageError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    return router
