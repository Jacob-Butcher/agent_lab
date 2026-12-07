"""管理接口鉴权：校验 ADMIN_TOKEN 并返回已就绪的服务。"""

import secrets

from fastapi import HTTPException, Request

from agentlab.app.services import Services


def require_admin_services(request: Request) -> Services:
    """校验管理令牌并返回服务；未启用返回 503，令牌错误返回 401。"""
    services: Services | None = request.app.state.services
    if services is None:
        raise HTTPException(status_code=503, detail="services not ready")
    settings = services.settings
    # 未配置令牌视为功能未启用（503）；配置了但校验失败才是鉴权错误（401）。
    if not settings.admin_token:
        raise HTTPException(
            status_code=503, detail="知识库管理未启用，请配置 ADMIN_TOKEN"
        )
    token = request.headers.get("X-Admin-Token", "")
    # compare_digest 对 UTF-8 字节做常量时间比较，避免按长度/前缀泄露令牌信息。
    if not secrets.compare_digest(
        token.encode("utf-8"), settings.admin_token.encode("utf-8")
    ):
        raise HTTPException(status_code=401, detail="无效的管理令牌")
    return services
