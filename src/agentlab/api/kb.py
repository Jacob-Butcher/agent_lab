"""知识库管理路由：文档增删改查与检索预览，统一经管理令牌鉴权。"""

from typing import Annotated

from fastapi import (
    APIRouter,
    Depends,
    File,
    Form,
    Request,
    UploadFile,
)
from pydantic import BaseModel, Field

from agentlab.api.auth import require_admin_services
from agentlab.kb import KbError, KBManager


def require_admin(request: Request) -> KBManager:
    """解析并返回鉴权通过的知识库门面。"""
    return require_admin_services(request).kb


class SaveBody(BaseModel):
    """保存正文请求体。"""

    body: str = Field(min_length=1)


class SearchRequest(BaseModel):
    """检索预览请求体：query 必填，top_k/threshold 可覆盖默认。"""

    query: str = Field(min_length=1, max_length=2000)
    top_k: int | None = None
    threshold: float | None = None


def create_kb_router() -> APIRouter:
    """构建知识库管理路由（前缀 /api/kb）。"""
    router = APIRouter(prefix="/api/kb")
    Admin = Annotated[KBManager, Depends(require_admin)]

    @router.get("/docs")
    async def list_docs(kb: Admin):
        return {"docs": await kb.list_docs()}

    @router.get("/docs/{doc_id}")
    async def get_doc(doc_id: str, kb: Admin):
        return await kb.get_doc(doc_id)

    @router.post("/docs", status_code=201)
    async def upload_doc(
        kb: Admin,
        file: Annotated[UploadFile, File()],
        overwrite: bool = False,
        doc_id: Annotated[str | None, Form()] = None,
    ):
        if not file.filename:
            raise KbError(400, "缺少文件名")
        data = await file.read(kb.settings.max_upload_bytes + 1)
        return await kb.upload(
            file.filename, data, overwrite=overwrite, doc_id=doc_id
        )

    @router.put("/docs/{doc_id}")
    async def save_doc(doc_id: str, payload: SaveBody, kb: Admin):
        return await kb.save_body(doc_id, payload.body)

    @router.delete("/docs/{doc_id}")
    async def delete_doc(doc_id: str, kb: Admin):
        return await kb.delete(doc_id)

    @router.post("/search")
    async def search(payload: SearchRequest, kb: Admin):
        return await kb.search(
            payload.query, top_k=payload.top_k, threshold=payload.threshold
        )

    return router
