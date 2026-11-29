from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from agentlab.api.chat import create_router
from agentlab.api.eval import create_eval_router
from agentlab.api.kb import create_kb_router
from agentlab.api.stats import create_stats_router
from agentlab.config import Settings, get_settings
from agentlab.kb import KbError
from agentlab.services import Services, build_services


@asynccontextmanager
async def lifespan(app: FastAPI):
    owned = False
    if app.state.services is None:
        settings: Settings = app.state.settings
        app.state.services = await build_services(settings)
        owned = True
    try:
        yield
    finally:
        if owned:
            await app.state.services.close()


async def _kb_error_handler(request: Request, exc: KbError) -> JSONResponse:
    return JSONResponse({"detail": exc.detail}, status_code=exc.status)


def create_app(settings: Settings | None = None, services: Services | None = None) -> FastAPI:
    settings = settings or get_settings()
    app = FastAPI(title="Agent Lab 智能客服", lifespan=lifespan)
    app.state.settings = settings
    app.state.services = services
    app.include_router(create_router())
    app.include_router(create_kb_router())
    app.include_router(create_eval_router())
    app.include_router(create_stats_router())
    app.add_exception_handler(KbError, _kb_error_handler)

    @app.get("/health")
    async def health():
        return {"status": "ok"}

    @app.get("/ready")
    async def ready(request: Request):
        current: Services | None = request.app.state.services
        if current is None:
            return JSONResponse({"status": "not_ready"}, status_code=503)
        ok = await current.store.health() and await current.memory.health()
        return JSONResponse(
            {"status": "ready" if ok else "degraded"}, status_code=200 if ok else 503
        )

    admin_dir = Path(__file__).resolve().parents[2] / "static" / "admin"
    admin_page = admin_dir / "kb.html"
    if admin_page.is_file():

        @app.get("/admin/kb")
        async def kb_admin_page():
            return FileResponse(admin_page)

    admin_eval = admin_dir / "eval.html"
    if admin_eval.is_file():

        @app.get("/admin/eval")
        async def eval_admin_page():
            return FileResponse(admin_eval)

    admin_dashboard = admin_dir / "dashboard.html"
    if admin_dashboard.is_file():

        @app.get("/admin")
        async def admin_dashboard_page():
            return FileResponse(admin_dashboard)

        @app.get("/admin/")
        async def admin_dashboard_page_slash():
            return FileResponse(admin_dashboard)

    if admin_dir.is_dir():
        app.mount(
            "/admin", StaticFiles(directory=str(admin_dir), html=True), name="admin"
        )

    demo_dir = Path(settings.demo_dir)
    if demo_dir.is_dir():
        app.mount("/", StaticFiles(directory=str(demo_dir), html=True), name="demo")

    return app


app = create_app()
