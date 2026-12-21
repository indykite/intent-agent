import asyncio
import base64
import hashlib
import hmac
import json
import time
from dataclasses import replace
from http import HTTPStatus

import httpx2
import jwt
import pytest
from a2a.types import AgentCard
from cryptography.hazmat.primitives.asymmetric import rsa
from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat
from jwt.algorithms import RSAAlgorithm
from starlette.applications import Starlette
from starlette.middleware import Middleware
from starlette.responses import PlainTextResponse
from starlette.routing import Route
from starlette.testclient import TestClient

from indykite.intent_agent import auth
from indykite.intent_agent.config import Settings
from indykite.intent_agent.dependency_status import INTROSPECTION, SIGNING_KEYS, DependencyStatus

_INTROSPECT_CONFIG = auth.IntrospectionConfig(
    introspect_url="https://idp.example.com/introspect",
    client_id="client-id",
    client_secret="client-secret",  # noqa: S106 - test fixture value, not a real secret
    expected_audience="intent_agent",
)


def _mock_async_client(mocker, *, response=None, side_effect=None):
    """Patch httpx2.AsyncClient so `async with ... as client: await client.post(...)` yields/raises as given."""
    client = mocker.MagicMock()
    client.__aenter__ = mocker.AsyncMock(return_value=client)
    client.__aexit__ = mocker.AsyncMock(return_value=False)
    client.post = mocker.AsyncMock(return_value=response, side_effect=side_effect)
    mock_client_cls = mocker.patch("indykite.intent_agent.auth.httpx2.AsyncClient", return_value=client)
    return mock_client_cls, client


@pytest.mark.parametrize("token", ["", "   ", "\t\n"])
def test_rejects_blank_token(token):
    """A blank token is rejected as the caller's fault before any introspection call."""
    with pytest.raises(auth.TokenValidationError) as excinfo:
        asyncio.run(auth.validate_access_token(token, _INTROSPECT_CONFIG))

    assert excinfo.value.failure is auth.TokenFailure.CALLER


def test_returns_claims_for_active_token(mocker):
    """An active token's introspection response must be returned as-is."""
    claims = {"active": True, "sub": "user-1", "aud": "intent_agent"}
    _mock_async_client(mocker, response=httpx2.Response(200, json=claims))

    result = asyncio.run(auth.validate_access_token("token", _INTROSPECT_CONFIG))

    assert result == claims


def test_accepts_active_token_regardless_of_act_claim(mocker):
    """The act claim is ignored: delegation is validated upstream by the IAG."""
    claims = {"active": True, "sub": "user-1", "aud": "intent_agent", "act": {"sub": "unrelated-actor"}}
    _mock_async_client(mocker, response=httpx2.Response(200, json=claims))

    result = asyncio.run(auth.validate_access_token("token", _INTROSPECT_CONFIG))

    assert result == claims


def test_rejects_inactive_token(mocker):
    """active=False is the caller's fault."""
    _mock_async_client(mocker, response=httpx2.Response(200, json={"active": False}))

    with pytest.raises(auth.TokenValidationError, match="Token is not active") as excinfo:
        asyncio.run(auth.validate_access_token("token", _INTROSPECT_CONFIG))

    assert excinfo.value.failure is auth.TokenFailure.CALLER


@pytest.mark.parametrize("payload", [{"sub": "user-1"}, {"active": None}, {"active": "true"}, {"active": 1}])
def test_rejects_response_that_does_not_say_whether_active(mocker, payload):
    """A missing or non-boolean `active` is the IdP's fault, not an inactive token."""
    _mock_async_client(mocker, response=httpx2.Response(200, json=payload))

    with pytest.raises(auth.TokenValidationError, match="did not say whether") as excinfo:
        asyncio.run(auth.validate_access_token("token", _INTROSPECT_CONFIG))

    assert excinfo.value.failure is auth.TokenFailure.PROVIDER


def test_accepts_active_token_missing_sub(mocker):
    """No sub is fine: the token authenticates the calling client, the subject comes from message metadata."""
    claims = {"active": True, "aud": "intent_agent"}
    _mock_async_client(mocker, response=httpx2.Response(200, json=claims))

    result = asyncio.run(auth.validate_access_token("token", _INTROSPECT_CONFIG))

    assert result == claims


def test_rejects_token_with_wrong_audience(mocker):
    """An active token scoped to another audience is the caller's fault."""
    claims = {"active": True, "aud": "some-other-service"}
    _mock_async_client(mocker, response=httpx2.Response(200, json=claims))

    with pytest.raises(auth.TokenValidationError, match="not valid for this agent") as excinfo:
        asyncio.run(auth.validate_access_token("token", _INTROSPECT_CONFIG))

    assert excinfo.value.failure is auth.TokenFailure.CALLER


def test_logs_both_audiences_on_mismatch(mocker, caplog):
    """The log names both audiences, since the caller-facing message stays generic."""
    claims = {"active": True, "aud": "some-other-service"}
    _mock_async_client(mocker, response=httpx2.Response(200, json=claims))
    caplog.set_level("INFO")

    with pytest.raises(auth.TokenValidationError):
        asyncio.run(auth.validate_access_token("token", _INTROSPECT_CONFIG))

    assert "['some-other-service']" in caplog.text
    assert "'intent_agent'" in caplog.text


def test_rejects_token_missing_audience(mocker):
    """A missing `aud` is rejected like a wrong one, not treated as unconstrained."""
    claims = {"active": True}
    _mock_async_client(mocker, response=httpx2.Response(200, json=claims))

    with pytest.raises(auth.TokenValidationError, match="not valid for this agent") as excinfo:
        asyncio.run(auth.validate_access_token("token", _INTROSPECT_CONFIG))

    assert excinfo.value.failure is auth.TokenFailure.CALLER


def test_accepts_token_with_audience_as_array_containing_expected(mocker):
    """An `aud` array is accepted when it contains the expected audience."""
    claims = {"active": True, "aud": ["some-other-service", "intent_agent"]}
    _mock_async_client(mocker, response=httpx2.Response(200, json=claims))

    result = asyncio.run(auth.validate_access_token("token", _INTROSPECT_CONFIG))

    assert result == claims


def test_rejects_audience_using_the_configured_expected_value(mocker):
    """The configured expected_audience is used, not a hardcoded one."""
    claims = {"active": True, "aud": "custom-resource"}
    _mock_async_client(mocker, response=httpx2.Response(200, json=claims))
    config = replace(_INTROSPECT_CONFIG, expected_audience="custom-resource")

    result = asyncio.run(auth.validate_access_token("token", config))

    assert result == claims


@pytest.mark.parametrize("status", [500, 503, 400, 404])
def test_rejects_unexpected_status_as_provider_fault(mocker, status):
    """Any non-200 status, 4xx and 5xx alike, is the IdP's fault."""
    _mock_async_client(mocker, response=httpx2.Response(status))

    with pytest.raises(auth.TokenValidationError, match=f"status {status}") as excinfo:
        asyncio.run(auth.validate_access_token("token", _INTROSPECT_CONFIG))

    assert excinfo.value.failure is auth.TokenFailure.PROVIDER


def test_rejects_401_as_our_own_credentials_being_invalid(mocker):
    """A 401 means our own client credentials are invalid; still classified as PROVIDER."""
    _mock_async_client(mocker, response=httpx2.Response(401))

    with pytest.raises(auth.TokenValidationError, match="our own client credentials") as excinfo:
        asyncio.run(auth.validate_access_token("token", _INTROSPECT_CONFIG))

    assert excinfo.value.failure is auth.TokenFailure.PROVIDER


def test_rejects_non_json_response(mocker):
    """A non-JSON introspection response body must raise TokenValidationError as the IdP's fault."""
    _mock_async_client(mocker, response=httpx2.Response(200, content=b"not json"))

    with pytest.raises(auth.TokenValidationError) as excinfo:
        asyncio.run(auth.validate_access_token("token", _INTROSPECT_CONFIG))

    assert excinfo.value.failure is auth.TokenFailure.PROVIDER


def test_rejects_non_object_json_response(mocker):
    """A non-object JSON body is the IdP's fault, not an AttributeError."""
    _mock_async_client(mocker, response=httpx2.Response(200, json=["not", "an", "object"]))

    with pytest.raises(auth.TokenValidationError) as excinfo:
        asyncio.run(auth.validate_access_token("token", _INTROSPECT_CONFIG))

    assert excinfo.value.failure is auth.TokenFailure.PROVIDER


@pytest.mark.parametrize(
    "error",
    [httpx2.ConnectError("Connection refused"), httpx2.ReadTimeout("timed out")],
    ids=["connect-error", "timeout"],
)
def test_wraps_network_failure_as_service_fault(mocker, error):
    """A network failure is wrapped as this service's fault, not leaked as an httpx2 exception."""
    _mock_async_client(mocker, side_effect=error)

    with pytest.raises(auth.TokenValidationError, match="request failed") as excinfo:
        asyncio.run(auth.validate_access_token("token", _INTROSPECT_CONFIG))

    assert excinfo.value.failure is auth.TokenFailure.SERVICE


def test_bearer_token_extracts_bearer_token():
    """A Bearer Authorization header must have its token extracted."""
    assert auth.bearer_token({"authorization": "Bearer abc123"}) == "abc123"


def test_bearer_token_no_header():
    """No Authorization header must yield an empty token, not raise."""
    assert auth.bearer_token({}) == ""


def test_bearer_token_rejects_non_bearer_scheme():
    """A non-Bearer Authorization header must yield an empty token, not be passed through as-is."""
    assert auth.bearer_token({"authorization": "Basic dXNlcjpwYXNz"}) == ""


def test_bearer_token_uses_capitalized_header_fallback():
    """The capitalized 'Authorization' header key must be used when lowercase 'authorization' is absent."""
    assert auth.bearer_token({"Authorization": "Bearer abc123"}) == "abc123"


def test_bearer_token_scheme_match_is_case_insensitive():
    """The 'Bearer' scheme match must be case-insensitive, not just work by coincidence on the canonical case."""
    assert auth.bearer_token({"authorization": "BEARER abc123"}) == "abc123"


def _guarded_client(mocker, *, claims=None, failure=None):
    """A route behind BearerAuthMiddleware echoing the caller name, the (body, message) pairs the
    rejection hook saw, and the endpoint mock.
    """
    mocker.patch.object(auth, "validate_access_token", mocker.AsyncMock(return_value=claims, side_effect=failure))
    bodies = []

    async def _on_rejected(request, message):
        bodies.append((await request.body(), message))

    endpoint = mocker.AsyncMock()

    async def _echo_caller(request):
        await endpoint(request)
        return PlainTextResponse(request.user.display_name)

    app = Starlette(
        routes=[
            Route(
                "/",
                _echo_caller,
                methods=["POST"],
                middleware=[Middleware(auth.BearerAuthMiddleware, config=_INTROSPECT_CONFIG, on_rejected=_on_rejected)],
            ),
        ],
    )
    return TestClient(app), bodies, endpoint


@pytest.mark.parametrize(
    ("claims", "caller"),
    [
        ({"active": True, "sub": "user-1", "client_id": "iag"}, "user-1"),
        ({"active": True, "client_id": "iag"}, "iag"),
        ({"active": True, "sub": "  ", "client_id": "iag"}, "iag"),
    ],
    ids=["sub", "client-id-without-sub", "blank-sub"],
)
def test_middleware_makes_the_tokens_caller_the_request_user(mocker, claims, caller):
    """An accepted token's `sub`, else `client_id`, names `request.user`."""
    client, bodies, _endpoint = _guarded_client(mocker, claims=claims)

    response = client.post("/", headers={"Authorization": "Bearer good-token"})

    assert response.status_code == HTTPStatus.OK
    assert response.text == caller
    assert bodies == []


def test_middleware_refuses_a_missing_token_without_introspecting(mocker):
    """No Bearer token is a 401 with a bare `Bearer` challenge (RFC 6750 3), reported to the hook."""
    client, bodies, endpoint = _guarded_client(mocker)

    response = client.post("/", content=b"the body", headers={"Authorization": "Basic dXNlcjpwYXNz"})

    assert response.status_code == HTTPStatus.UNAUTHORIZED
    assert response.headers["WWW-Authenticate"] == "Bearer"
    assert response.text == "Authorization required"
    assert bodies == [(b"the body", "Authorization required")]
    endpoint.assert_not_awaited()
    auth.validate_access_token.assert_not_awaited()


@pytest.mark.parametrize(
    ("failure", "message", "status"),
    [
        (auth.TokenFailure.CALLER, "Token is not active", HTTPStatus.UNAUTHORIZED),
        (auth.TokenFailure.SERVICE, "Token introspection request failed", HTTPStatus.INTERNAL_SERVER_ERROR),
        (auth.TokenFailure.PROVIDER, "Introspection endpoint returned status 503", HTTPStatus.BAD_GATEWAY),
    ],
    ids=["caller-401", "service-500", "provider-502"],
)
def test_middleware_answers_token_failures_by_whose_fault_they_are(mocker, failure, message, status):
    """401/500/502 by TokenFailure, only the 401 with a challenge, each reported to the hook."""
    client, bodies, endpoint = _guarded_client(mocker, failure=auth.TokenValidationError(message, failure))

    response = client.post("/", content=b"{}", headers={"Authorization": "Bearer some-token"})

    assert response.status_code == status
    assert response.text == message
    assert response.headers.get("WWW-Authenticate") == (
        'Bearer error="invalid_token"' if status == HTTPStatus.UNAUTHORIZED else None
    )
    assert bodies == [(b"{}", message)]
    endpoint.assert_not_awaited()


def test_middleware_refuses_a_token_that_names_no_caller(mocker):
    """An active token with neither `sub` nor `client_id` is a 401."""
    client, bodies, endpoint = _guarded_client(mocker, claims={"active": True, "aud": "intent_agent"})

    response = client.post("/", headers={"Authorization": "Bearer good-token"})

    assert response.status_code == HTTPStatus.UNAUTHORIZED
    assert response.headers["WWW-Authenticate"] == 'Bearer error="invalid_token"'
    assert bodies == [(b"", "Token does not identify its caller")]
    endpoint.assert_not_awaited()


def test_add_bearer_security_declares_the_token_the_middleware_requires():
    """The card gets one HTTP Bearer scheme naming the audience, required with no scopes."""
    card = AgentCard(name="intent_agent")

    auth.add_bearer_security(card, "custom-agent")

    (name,) = card.security_schemes
    scheme = card.security_schemes[name]
    assert scheme.WhichOneof("scheme") == "http_auth_security_scheme"
    assert scheme.http_auth_security_scheme.scheme == "Bearer"
    assert not scheme.http_auth_security_scheme.bearer_format
    assert "'custom-agent'" in scheme.http_auth_security_scheme.description
    (requirement,) = card.security_requirements
    assert list(requirement.schemes) == [name]
    assert list(requirement.schemes[name].list) == []


@pytest.mark.parametrize(
    ("claims", "failure", "expected"),
    [
        pytest.param({"active": True, "sub": "iag"}, None, "ok", id="accepted"),
        pytest.param(None, auth.TokenValidationError("nope", auth.TokenFailure.CALLER), "ok", id="caller-fault"),
        pytest.param(None, auth.TokenValidationError("nope", auth.TokenFailure.SERVICE), "error", id="service-fault"),
        pytest.param(None, auth.TokenValidationError("nope", auth.TokenFailure.PROVIDER), "error", id="provider-fault"),
    ],
)
def test_middleware_records_introspection_state(mocker, claims, failure, expected):
    """An inactive token is the caller's fault - the IdP answered fine; any other refusal is the IdP's or ours."""
    status = DependencyStatus()
    mocker.patch.object(auth, "validate_access_token", mocker.AsyncMock(return_value=claims, side_effect=failure))

    async def _endpoint(_request):
        return PlainTextResponse("ok")

    async def _on_rejected(_request, _message):
        return None

    middleware = Middleware(
        auth.BearerAuthMiddleware,
        config=_INTROSPECT_CONFIG,
        on_rejected=_on_rejected,
        dependency_status=status,
    )
    client = TestClient(Starlette(routes=[Route("/", _endpoint, methods=["POST"], middleware=[middleware])]))

    client.post("/", headers={"Authorization": "Bearer t"})

    assert status.get(INTROSPECTION).status == expected


_ISSUER = "https://tenant.example.auth0.com/"
_DISCOVERY_URL = "https://tenant.example.auth0.com/.well-known/openid-configuration"
_JWKS_URI = "https://tenant.example.auth0.com/.well-known/jwks.json"
_SIGNING_KEY = rsa.generate_private_key(public_exponent=65537, key_size=2048)
_ROTATED_KEY = rsa.generate_private_key(public_exponent=65537, key_size=2048)
_TOO_MANY_KEYS = 33
_ONE_MIB = 1 << 20
_FETCHES_WITH_ONE_REFETCH = 2
_FETCHES_AFTER_THE_INTERVAL = 3


def _jwk(private_key=_SIGNING_KEY, kid="key-1"):
    """The public JWK of `private_key`, without `alg` like Auth0's, and without `kid` when it is None."""
    jwk = RSAAlgorithm.to_jwk(private_key.public_key(), as_dict=True)
    if kid is not None:
        jwk["kid"] = kid
    return jwk


def _claims(**overrides):
    """A valid client-credentials token's claims; an override of None drops the claim."""
    now = int(time.time())
    claims = {"iss": _ISSUER, "aud": "intent_agent", "sub": "iag@clients", "iat": now, "exp": now + 300}
    claims.update(overrides)
    return {name: value for name, value in claims.items() if value is not None}


def _token(*, key=_SIGNING_KEY, kid="key-1", **overrides):
    headers = {"kid": kid} if kid is not None else {}
    return jwt.encode(_claims(**overrides), key, algorithm="RS256", headers=headers)


def _b64(data):
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode()


def _hmac_token_signed_with_the_public_key():
    """An HS256 token whose secret is the provider's public key PEM - the classic algorithm-confusion attack."""
    pem = _SIGNING_KEY.public_key().public_bytes(Encoding.PEM, PublicFormat.SubjectPublicKeyInfo)
    header = _b64(json.dumps({"alg": "HS256", "typ": "JWT", "kid": "key-1"}).encode())
    signing_input = f"{header}.{_b64(json.dumps(_claims()).encode())}"
    signature = hmac.new(pem, signing_input.encode(), hashlib.sha256).digest()
    return f"{signing_input}.{_b64(signature)}"


def _tampered_token():
    header, payload, signature = _token().split(".")
    forged = _b64(json.dumps(_claims(sub="someone-else")).encode())
    assert forged != payload
    return f"{header}.{forged}.{signature}"


def _offline(*, keys=(), jwks_uri=None, introspection=None, issuer=_ISSUER, status=None):
    config = auth.OfflineConfig(
        issuer=issuer,
        expected_audience="intent_agent",
        jwks_uri=jwks_uri,
        keys=tuple(keys),
        introspection=introspection,
    )
    return auth.OfflineValidator(config, status)


def _serve_keys(mocker, handler):
    """Make every AsyncClient auth builds talk to `handler`; returns the list of URLs requested."""
    requested = []
    real = httpx2.AsyncClient

    def _handler(request):
        requested.append(str(request.url))
        return handler(request)

    mocker.patch(
        "indykite.intent_agent.auth.httpx2.AsyncClient",
        side_effect=lambda **kwargs: real(transport=httpx2.MockTransport(_handler), **kwargs),
    )
    return requested


def _provider(*key_sets):
    """A handler serving the discovery document and, per key set request, the next of `key_sets` (the last repeats)."""
    remaining = list(key_sets)

    def _handler(request):
        if str(request.url) == _DISCOVERY_URL:
            return httpx2.Response(200, json={"issuer": _ISSUER, "jwks_uri": _JWKS_URI})
        keys = remaining.pop(0) if len(remaining) > 1 else remaining[0]
        return httpx2.Response(200, json={"keys": keys})

    return _handler


def _validate(token, validator):
    return asyncio.run(auth.validate_access_token(token, validator))


@pytest.mark.parametrize(
    ("token", "expected_sub"),
    [
        pytest.param(_token, "iag@clients", id="valid"),
        pytest.param(lambda: _token(kid=None), "iag@clients", id="no-kid"),
        pytest.param(lambda: _token(aud=["other", "intent_agent"]), "iag@clients", id="audience-list"),
    ],
)
def test_offline_accepts_a_valid_jwt(token, expected_sub):
    claims = _validate(token(), _offline(keys=[_jwk()]))

    assert claims["sub"] == expected_sub
    assert claims["active"] is True


@pytest.mark.parametrize(
    "token",
    [
        pytest.param(_tampered_token, id="tampered-signature"),
        pytest.param(lambda: jwt.encode(_claims(), None, algorithm="none", headers={"kid": "key-1"}), id="alg-none"),
        pytest.param(_hmac_token_signed_with_the_public_key, id="hmac-with-public-key"),
        pytest.param(lambda: _token(key=_ROTATED_KEY), id="other-key-same-kid"),
        pytest.param(lambda: _token(iss="https://evil.example.com/"), id="wrong-issuer"),
        pytest.param(lambda: _token(iss=_ISSUER.rstrip("/")), id="issuer-without-trailing-slash"),
        pytest.param(lambda: _token(iss=None), id="no-issuer"),
        pytest.param(lambda: _token(exp=None), id="no-exp"),
        pytest.param(lambda: _token(exp=int(time.time()) - 10), id="expired"),
        pytest.param(lambda: _token(nbf=int(time.time()) + 60), id="nbf-in-future"),
        pytest.param(lambda: _token(iat=int(time.time()) + 60), id="iat-in-future"),
        pytest.param(lambda: _token(aud="some-other-service"), id="wrong-audience"),
        pytest.param(lambda: _token(aud=None), id="no-audience"),
    ],
)
def test_offline_refuses_an_invalid_jwt_as_the_callers_fault(token):
    with pytest.raises(auth.TokenValidationError, match="Token is not valid") as excinfo:
        _validate(token(), _offline(keys=[_jwk()]))

    assert excinfo.value.failure is auth.TokenFailure.CALLER


def test_offline_tries_every_key_sharing_a_kid():
    keys = [_jwk(_ROTATED_KEY, kid="shared"), _jwk(_SIGNING_KEY, kid="shared")]

    claims = _validate(_token(kid="shared"), _offline(keys=keys))

    assert claims["sub"] == "iag@clients"


def test_offline_configured_keys_make_no_network_call(mocker):
    requested = _serve_keys(mocker, _provider([_jwk()]))

    _validate(_token(), _offline(keys=[_jwk()]))

    assert requested == []


def test_offline_finds_the_keys_through_discovery_trimming_the_issuers_trailing_slash(mocker):
    requested = _serve_keys(mocker, _provider([_jwk()]))

    _validate(_token(), _offline())

    assert requested == [_DISCOVERY_URL, _JWKS_URI]


def test_offline_uses_an_explicit_jwks_uri_without_discovery(mocker):
    requested = _serve_keys(mocker, _provider([_jwk()]))

    _validate(_token(), _offline(jwks_uri="https://keys.example.com/jwks"))

    assert requested == ["https://keys.example.com/jwks"]


def test_offline_caches_the_discovery_document_and_key_set(mocker):
    requested = _serve_keys(mocker, _provider([_jwk()]))
    validator = _offline()

    _validate(_token(), validator)
    _validate(_token(), validator)

    assert requested == [_DISCOVERY_URL, _JWKS_URI]


def test_offline_refetches_the_key_set_for_an_unknown_kid(mocker):
    requested = _serve_keys(mocker, _provider([_jwk()], [_jwk(), _jwk(_ROTATED_KEY, kid="key-2")]))
    validator = _offline()
    _validate(_token(), validator)

    claims = _validate(_token(key=_ROTATED_KEY, kid="key-2"), validator)

    assert claims["sub"] == "iag@clients"
    assert requested == [_DISCOVERY_URL, _JWKS_URI, _JWKS_URI]


def test_offline_refetches_one_key_set_at_most_once_in_five_minutes(mocker):
    requested = _serve_keys(mocker, _provider([_jwk()]))
    clock = mocker.patch("indykite.intent_agent.auth.time.monotonic", return_value=1000.0)
    validator = _offline()

    for kid in ("unknown-1", "unknown-2"):
        with pytest.raises(auth.TokenValidationError):
            _validate(_token(key=_ROTATED_KEY, kid=kid), validator)
    assert requested.count(_JWKS_URI) == _FETCHES_WITH_ONE_REFETCH

    clock.return_value = 1000.0 + 5 * 60
    with pytest.raises(auth.TokenValidationError):
        _validate(_token(key=_ROTATED_KEY, kid="unknown-3"), validator)
    assert requested.count(_JWKS_URI) == _FETCHES_AFTER_THE_INTERVAL


def test_offline_never_refetches_configured_keys(mocker):
    requested = _serve_keys(mocker, _provider([_jwk(_ROTATED_KEY, kid="key-2")]))

    with pytest.raises(auth.TokenValidationError):
        _validate(_token(key=_ROTATED_KEY, kid="key-2"), _offline(keys=[_jwk()]))

    assert requested == []


@pytest.mark.parametrize(
    ("handler", "detail"),
    [
        pytest.param(
            _provider([_jwk(kid=f"key-{n}") for n in range(_TOO_MANY_KEYS)]), "more than the 32", id="too-many-keys"
        ),
        pytest.param(
            lambda _request: httpx2.Response(200, content=b"[" + b" " * _ONE_MIB + b"]"), "larger than", id="oversized"
        ),
        pytest.param(lambda _request: httpx2.Response(503), "status 503", id="provider-5xx"),
        pytest.param(lambda _request: httpx2.Response(200, text="<html/>"), "not JSON", id="not-json"),
        pytest.param(lambda _request: httpx2.Response(200, json={"issuer": _ISSUER}), "no jwks_uri", id="no-jwks-uri"),
        pytest.param(
            lambda request: (_ for _ in ()).throw(httpx2.ReadTimeout("timed out", request=request)),
            "ReadTimeout",
            id="fetch-timeout",
        ),
    ],
)
def test_offline_refuses_as_the_providers_fault_when_the_keys_cannot_be_read(mocker, handler, detail):
    _serve_keys(mocker, handler)
    status = DependencyStatus()

    with pytest.raises(auth.TokenValidationError, match="Signing keys could not be read") as excinfo:
        _validate(_token(), _offline(status=status))

    assert excinfo.value.failure is auth.TokenFailure.PROVIDER
    assert status.get(SIGNING_KEYS).status == "error"
    assert detail in status.get(SIGNING_KEYS).detail


def test_offline_bounds_each_key_fetch_with_a_deadline(mocker):
    async def _hang(*_args, **_kwargs):
        await asyncio.sleep(60)

    mocker.patch.object(auth, "_KEY_FETCH_TIMEOUT_SECONDS", 0.01)
    client = mocker.MagicMock()
    client.__aenter__ = mocker.AsyncMock(return_value=client)
    client.__aexit__ = mocker.AsyncMock(return_value=False)
    client.stream = mocker.MagicMock(return_value=mocker.MagicMock(__aenter__=_hang, __aexit__=mocker.AsyncMock()))
    mocker.patch("indykite.intent_agent.auth.httpx2.AsyncClient", return_value=client)

    with pytest.raises(auth.TokenValidationError) as excinfo:
        _validate(_token(), _offline())

    assert excinfo.value.failure is auth.TokenFailure.PROVIDER


def test_offline_records_readable_keys(mocker):
    _serve_keys(mocker, _provider([_jwk()]))
    status = DependencyStatus()

    _validate(_token(), _offline(status=status))

    assert status.get(SIGNING_KEYS).status == "ok"
    assert status.get(INTROSPECTION) is None


def test_offline_introspects_an_opaque_token_when_introspection_is_configured(mocker):
    claims = {"active": True, "sub": "user-1", "aud": "intent_agent"}
    _, client = _mock_async_client(mocker, response=httpx2.Response(200, json=claims))
    status = DependencyStatus()

    result = _validate("opaque-token", _offline(introspection=_INTROSPECT_CONFIG, status=status))

    assert result == claims
    client.post.assert_awaited_once()
    assert status.get(INTROSPECTION).status == "ok"


def test_offline_refuses_an_opaque_token_without_introspection(mocker):
    requested = _serve_keys(mocker, _provider([_jwk()]))

    with pytest.raises(auth.TokenValidationError, match="Token is not a JWT") as excinfo:
        _validate("opaque-token", _offline())

    assert excinfo.value.failure is auth.TokenFailure.CALLER
    assert requested == []


def _offline_client(validator):
    """A route behind BearerAuthMiddleware with a real OfflineValidator, echoing the caller name."""

    async def _echo_caller(request):
        return PlainTextResponse(request.user.display_name)

    async def _on_rejected(_request, _message):
        return None

    middleware = Middleware(auth.BearerAuthMiddleware, config=validator, on_rejected=_on_rejected)
    return TestClient(Starlette(routes=[Route("/", _echo_caller, methods=["POST"], middleware=[middleware])]))


@pytest.mark.parametrize(
    ("claims", "status", "body"),
    [
        pytest.param({}, HTTPStatus.OK, "iag@clients", id="sub"),
        pytest.param({"sub": None, "client_id": "iag"}, HTTPStatus.OK, "iag", id="client-id"),
        pytest.param({"sub": None}, HTTPStatus.UNAUTHORIZED, "Token does not identify its caller", id="no-caller"),
        pytest.param({"aud": "other"}, HTTPStatus.UNAUTHORIZED, "Token is not valid", id="refused"),
    ],
)
def test_middleware_with_offline_validation(claims, status, body):
    client = _offline_client(_offline(keys=[_jwk()]))

    response = client.post("/", headers={"Authorization": f"Bearer {_token(**claims)}"})

    assert (response.status_code, response.text) == (status, body)
    if status == HTTPStatus.UNAUTHORIZED:
        assert response.headers["WWW-Authenticate"] == 'Bearer error="invalid_token"'


def test_middleware_answers_unreadable_keys_with_502(mocker):
    _serve_keys(mocker, lambda _request: httpx2.Response(503))

    response = _offline_client(_offline()).post("/", headers={"Authorization": f"Bearer {_token()}"})

    assert response.status_code == HTTPStatus.BAD_GATEWAY
    assert "WWW-Authenticate" not in response.headers


def test_add_bearer_security_describes_offline_validation():
    card = AgentCard(name="intent_agent")

    auth.add_bearer_security(card, "intent_agent", offline=True)

    description = card.security_schemes["bearer"].http_auth_security_scheme.description
    assert "signing keys" in description
    assert "introspection" not in description


@pytest.mark.parametrize(
    ("env", "expected"),
    [
        pytest.param({}, auth.IntrospectionConfig, id="introspection-default"),
        pytest.param(
            {"TOKEN_VALIDATION_TYPE": "offline", "TOKEN_ISSUER": _ISSUER}, auth.OfflineValidator, id="offline"
        ),
    ],
)
def test_build_token_validator_follows_the_configured_type(baseline_env, monkeypatch, env, expected):
    baseline_env()
    for name, value in env.items():
        monkeypatch.setenv(name, value)

    assert isinstance(auth.build_token_validator(Settings(_env_file=None)), expected)
