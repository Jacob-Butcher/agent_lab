"""JWT 身份模型与 claims 归一化。"""

from dataclasses import dataclass, field


class AuthError(Exception):
    """认证/授权失败；消息面向前端，不包含 token 或内部细节。"""


def string_values(value: object) -> frozenset[str]:
    """把 scope/roles 归一化为集合，兼容空格分隔字符串、逗号分隔与数组。"""
    if value is None:
        return frozenset()
    if isinstance(value, str):
        return frozenset(part for part in value.replace(",", " ").split() if part)
    if isinstance(value, (list, tuple, set, frozenset)):
        return frozenset(str(part) for part in value if str(part).strip())
    return frozenset()


@dataclass(frozen=True)
class Principal:
    """已认证调用方；token 只在服务端使用，不进入日志与响应。"""

    subject: str
    roles: frozenset[str] = frozenset()
    scopes: frozenset[str] = frozenset()
    tenant_id: str | None = None
    token: str = field(default="", repr=False)
    expires_at: int | None = None

    @classmethod
    def from_claims(cls, claims: dict, *, token: str = "") -> "Principal":
        subject = str(claims.get("sub") or "").strip()
        if not subject:
            raise AuthError("token subject is missing")
        roles = frozenset(role.upper() for role in string_values(claims.get("roles")))
        tenant = claims.get("tenant_id")
        return cls(
            subject=subject,
            roles=roles,
            scopes=string_values(claims.get("scope")),
            tenant_id=str(tenant) if tenant else None,
            token=token,
            expires_at=int(claims["exp"]) if claims.get("exp") is not None else None,
        )

    def has_role(self, *roles: str) -> bool:
        wanted = {role.upper() for role in roles}
        return bool(self.roles & wanted)

    def has_scope(self, *scopes: str) -> bool:
        return all(scope in self.scopes for scope in scopes)

    def public(self) -> dict:
        """返回可下发给前端的身份信息，不含 token。"""
        return {
            "subject": self.subject,
            "roles": sorted(self.roles),
            "scopes": sorted(self.scopes),
            "tenant_id": self.tenant_id,
        }
