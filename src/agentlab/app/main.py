"""应用入口：装配 FastAPI、lifespan、异常处理与静态资源挂载。"""

from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.responses import FileResponse, JSONResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles

from agentlab.api.chat import create_router
from agentlab.api.chat_runs import ChatRunRegistry
from agentlab.api.eval import create_eval_router
from agentlab.api.kb import create_kb_router
from agentlab.api.mcp import create_mcp_router
from agentlab.api.security import create_security_router
from agentlab.api.stats import create_stats_router
from agentlab.app.services import Services, build_services
from agentlab.core.config import Settings, get_settings
from agentlab.core.logging_setup import configure_logging
from agentlab.kb import KbError
from agentlab.mcp import McpClient
from agentlab.observability import setup_observability, shutdown_observability
from agentlab.security import AuthError, AuthMiddleware, AuthService


@asynccontextmanager
async def lifespan(app: FastAPI):
    """启动时装配观测与服务（若未注入），关闭时释放自身拥有的资源。"""
    settings: Settings = app.state.settings
    setup_observability(settings)
    owned = False
    if app.state.services is None:
        app.state.services = await build_services(settings, mcp=app.state.mcp)
        owned = True
    try:
        yield
    finally:
        if owned:
            await app.state.services.close()
        shutdown_observability()


async def _kb_error_handler(request: Request, exc: KbError) -> JSONResponse:
    return JSONResponse({"detail": exc.detail}, status_code=exc.status)


def create_app(
    settings: Settings | None = None,
    services: Services | None = None,
    auth: AuthService | None = None,
    mcp: McpClient | None = None,
) -> FastAPI:
    """构建 FastAPI 应用；可注入 settings/services/auth/mcp 便于测试。"""
    settings = settings or get_settings()
    configure_logging(settings)
    # 导出器由 agentlab.observability 统一装配；显式关闭 FastAPI 的
    # 环境变量自动配置，避免同一 provider 上重复注册 OTLP processor。
    app = FastAPI(
        title="Agent Lab 智能客服",
        lifespan=lifespan,
        telemetry={"auto_configure": False},
    )
    auth_service = auth or AuthService(settings)
    mcp_client = mcp or McpClient(
        settings.tool_gateway_url,
        timeout=settings.mcp_timeout_seconds,
        protocol_version=settings.mcp_protocol_version,
        client_name=settings.mcp_client_name,
        tools_cache_ttl_seconds=settings.mcp_tools_cache_ttl_seconds,
    )
    app.state.settings = settings
    app.state.services = services
    app.state.auth = auth_service
    app.state.mcp = mcp_client
    chat_runs = ChatRunRegistry()
    app.state.chat_runs = chat_runs
    app.add_middleware(AuthMiddleware, auth=auth_service)
    app.include_router(create_security_router())
    app.include_router(create_mcp_router())
    app.include_router(create_router(chat_runs))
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

    # 管理页路由必须先于 /admin 的 StaticFiles 挂载注册，否则会被静态目录接管。
    admin_dir = Path(__file__).resolve().parents[3] / "static" / "admin"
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
        app.mount("/admin", StaticFiles(directory=str(admin_dir), html=True), name="admin")

    demo_dir = Path(settings.demo_dir)
    index_file = demo_dir / "index.html"
    login_file = demo_dir / "login.html"

    async def current_principal(request: Request):
        auth = request.app.state.auth
        if not auth.enabled:
            return None
        try:
            return await auth.resolve(request)
        except AuthError:
            return None

    @app.get("/login")
    async def login_page(request: Request):
        auth = request.app.state.auth
        if not auth.enabled or await current_principal(request) is not None:
            return RedirectResponse("/", status_code=302)
        if login_file.is_file():
            return FileResponse(login_file)
        return RedirectResponse("/auth/login?next=/", status_code=302)

    @app.get("/")
    @app.get("/index.html")
    async def index_page(request: Request):
        if request.app.state.auth.enabled and await current_principal(request) is None:
            return RedirectResponse("/login", status_code=302)
        if index_file.is_file():
            return FileResponse(index_file)
        return JSONResponse({"detail": "demo not found"}, status_code=404)

    # 其余静态资源仍由根路径挂载；/ 与 /login 已在上方注册，优先生效。
    if demo_dir.is_dir():
        app.mount("/", StaticFiles(directory=str(demo_dir), html=True), name="demo")

    return app


app = create_app()
