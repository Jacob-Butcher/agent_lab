import secrets

from fastapi import HTTPException, Request

from agentlab.services import Services


def require_admin_services(request: Request) -> Services:
    services: Services | None = request.app.state.services
    if services is None:
        raise HTTPException(status_code=503, detail="services not ready")
    settings = services.settings
    if not settings.admin_token:
        raise HTTPException(
            status_code=503, detail="知识库管理未启用，请配置 ADMIN_TOKEN"
        )
    token = request.headers.get("X-Admin-Token", "")
    if not secrets.compare_digest(
        token.encode("utf-8"), settings.admin_token.encode("utf-8")
    ):
        raise HTTPException(status_code=401, detail="无效的管理令牌")
    return services
