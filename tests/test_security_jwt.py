"""JWT 校验：JWKS 缓存、签名、issuer/audience 与 claims 归一化。"""

import json
import time

import httpx
import jwt
import pytest
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import rsa
from jwt.algorithms import RSAAlgorithm

from agentlab.core.config import Settings
from agentlab.security.jwt import JwtVerifier
from agentlab.security.principal import AuthError

ISSUER = "http://issuer.test"
AUDIENCE = "agentlab-mcp"


def _keypair():
    private_key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    public_key = private_key.public_key()
    jwk = json.loads(RSAAlgorithm.to_jwk(public_key))
    jwk.update({"kid": "k1", "use": "sig", "alg": "RS256"})
    private_pem = private_key.private_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PrivateFormat.PKCS8,
        encryption_algorithm=serialization.NoEncryption(),
    )
    return private_pem, jwk


def _token(private_pem, *, kid="k1", **overrides):
    now = int(time.time())
    claims = {
        "iss": ISSUER,
        "aud": AUDIENCE,
        "sub": "alice",
        "exp": now + 300,
        "iat": now,
        "roles": ["SUPPORT"],
        "scope": ["tools:read"],
        "tenant_id": "t1",
    }
    claims.update(overrides)
    return jwt.encode(claims, private_pem, algorithm="RS256", headers={"kid": kid})


def _settings(**overrides):
    values = {
        "_env_file": None,
        "auth_enabled": True,
        "auth_issuer": ISSUER,
        "auth_jwks_uri": f"{ISSUER}/oauth2/jwks",
        "auth_audience": AUDIENCE,
        "auth_http_timeout_seconds": 5,
    }
    values.update(overrides)
    return Settings(**values)


class _Jwks:
    def __init__(self, jwk):
        self.jwk = jwk
        self.calls = 0

    def transport(self):
        def handler(request: httpx.Request) -> httpx.Response:
            self.calls += 1
            return httpx.Response(200, json={"keys": [self.jwk]})

        return httpx.MockTransport(handler)


async def test_verifies_token_and_normalizes_claims():
    private_pem, jwk = _keypair()
    jwks = _Jwks(jwk)
    verifier = JwtVerifier(_settings(), transport=jwks.transport())

    principal = await verifier.verify(_token(private_pem))

    assert principal.subject == "alice"
    assert principal.roles == frozenset({"SUPPORT"})
    assert principal.scopes == frozenset({"tools:read"})
    assert principal.tenant_id == "t1"
    assert principal.has_role("support")
    assert principal.token


async def test_caches_jwks_between_requests():
    private_pem, jwk = _keypair()
    jwks = _Jwks(jwk)
    verifier = JwtVerifier(_settings(), transport=jwks.transport())

    await verifier.verify(_token(private_pem))
    await verifier.verify(_token(private_pem))

    assert jwks.calls == 1


async def test_rejects_wrong_audience():
    private_pem, jwk = _keypair()
    verifier = JwtVerifier(_settings(), transport=_Jwks(jwk).transport())

    with pytest.raises(AuthError, match="invalid access token"):
        await verifier.verify(_token(private_pem, aud="another-service"))


async def test_rejects_expired_token():
    private_pem, jwk = _keypair()
    verifier = JwtVerifier(_settings(), transport=_Jwks(jwk).transport())

    with pytest.raises(AuthError, match="expired"):
        await verifier.verify(_token(private_pem, exp=int(time.time()) - 120))


async def test_rejects_unknown_kid():
    private_pem, jwk = _keypair()
    verifier = JwtVerifier(_settings(), transport=_Jwks(jwk).transport())

    with pytest.raises(AuthError, match="unknown signing key"):
        await verifier.verify(_token(private_pem, kid="unknown"))


async def test_jwks_failure_is_auth_error():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(503)

    verifier = JwtVerifier(_settings(), transport=httpx.MockTransport(handler))
    with pytest.raises(AuthError, match="signing keys"):
        await verifier.verify(_token(_keypair()[0]))


async def test_space_delimited_scope_is_accepted():
    private_pem, jwk = _keypair()
    verifier = JwtVerifier(_settings(), transport=_Jwks(jwk).transport())

    principal = await verifier.verify(_token(private_pem, scope="openid tools:read"))

    assert principal.scopes == frozenset({"openid", "tools:read"})
