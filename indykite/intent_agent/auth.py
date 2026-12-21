import asyncio
import json
import logging
import time
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass
from enum import Enum
from http import HTTPStatus
from typing import Any

import httpx2
import jwt
from a2a.server.context import ServerCallContext
from a2a.server.routes.common import DefaultServerCallContextBuilder
from a2a.types import AgentCard, HTTPAuthSecurityScheme, SecurityRequirement, SecurityScheme, StringList
from starlette.authentication import AuthCredentials, SimpleUser
from starlette.middleware.base import BaseHTTPMiddleware, RequestResponseEndpoint
from starlette.requests import Request
from starlette.responses import PlainTextResponse, Response
from starlette.status import (
    HTTP_401_UNAUTHORIZED,
    HTTP_500_INTERNAL_SERVER_ERROR,
    HTTP_502_BAD_GATEWAY,
)
from starlette.types import ASGIApp

from indykite.intent_agent.config import ASYMMETRIC_KEY_TYPES, MAX_SIGNING_KEYS, Settings, TokenValidation
from indykite.intent_agent.dependency_status import INTROSPECTION, SIGNING_KEYS, DependencyStatus

logger = logging.getLogger(__name__)

_AUTHORIZATION_REQUIRED_MESSAGE = "Authorization required"
# Request (and call context) state key: `time.perf_counter()` when BearerAuthMiddleware got the request.
REQUEST_STARTED_KEY = "request_started"
_NO_CALLER_MESSAGE = "Token does not identify its caller"
_AUTHORIZATION_HEADER = "Authorization"
_WWW_AUTHENTICATE_HEADER = "WWW-Authenticate"
# The scheme in the 401's WWW-Authenticate challenge and in the agent card (add_bearer_security).
_BEARER_AUTH_SCHEME = "Bearer"
# The agent card's name for that scheme, which its security requirement refers to.
_BEARER_SECURITY_SCHEME = "bearer"


class TokenFailure(Enum):
    """Whose fault a refused access token is; _TOKEN_FAILURE_STATUS maps each to the caller's HTTP status."""

    CALLER = "caller"
    """The caller's token: missing, or the IdP says it is not active. 401."""

    SERVICE = "service"
    """This service: its request to the IdP never got an answer. 500."""

    PROVIDER = "provider"
    """The IdP's answer: any HTTP status instead of an answer (4xx and 5xx alike, our own rejected
    client credentials included), or a body that can't be read as one. 502."""


class TokenValidationError(Exception):
    """Raised when an access token fails validation for any reason; `failure` says whose fault."""

    def __init__(self, message: str, failure: TokenFailure) -> None:
        """Keep the caller-facing message and the failure class it belongs to."""
        super().__init__(message)
        self.failure = failure


def bearer_token(headers: Mapping[str, str]) -> str:
    """Extract the Bearer token from the Authorization header; "" if absent or another scheme."""
    auth_header = headers.get(_AUTHORIZATION_HEADER.lower()) or headers.get(_AUTHORIZATION_HEADER) or ""
    bearer_str = "bearer "
    if auth_header.lower().startswith(bearer_str):
        return auth_header[len(bearer_str) :].strip()
    return ""


@dataclass(frozen=True, slots=True)
class IntrospectionConfig:
    """IdP endpoint, client credentials and expected audience for validate_access_token."""

    introspect_url: str
    client_id: str
    client_secret: str
    expected_audience: str
    timeout_seconds: float = 5.0


async def validate_access_token(token: str, config: "TokenValidator") -> dict[str, Any]:
    """Validate an access token the configured way and return its claims in the introspection shape.

    Raises TokenValidationError, classified by TokenFailure, if the token is blank or refused.
    """
    if not token.strip():
        message = "No token provided"
        raise TokenValidationError(message, TokenFailure.CALLER)
    if isinstance(config, OfflineValidator):
        return await config.validate(token)
    return await _introspect(token, config)


async def _introspect(token: str, config: IntrospectionConfig) -> dict[str, Any]:
    """Validate a non-blank token via RFC 7662 introspection, raising TokenValidationError on any failure."""
    try:
        async with httpx2.AsyncClient() as client:
            response = await client.post(
                config.introspect_url,
                auth=(config.client_id, config.client_secret),
                headers={"Accept": "application/json"},
                data={
                    "token": token,
                    "token_type_hint": "access_token",
                },
                timeout=config.timeout_seconds,
            )
    except httpx2.RequestError as exc:
        logger.exception("Token introspection request failed")
        message = "Token introspection request failed"
        raise TokenValidationError(message, TokenFailure.SERVICE) from exc

    # Any non-200 is the IdP's; 401 is singled out only to name our own client credentials.
    if response.status_code == HTTPStatus.UNAUTHORIZED:
        logger.error("Token introspection rejected our own client credentials (introspect_client_id/secret)")
        message = "Introspection endpoint rejected our own client credentials"
        raise TokenValidationError(message, TokenFailure.PROVIDER)

    if response.status_code != HTTPStatus.OK:
        logger.error("Token introspection returned unexpected status %s", response.status_code)
        message = f"Introspection endpoint returned status {response.status_code}"
        raise TokenValidationError(message, TokenFailure.PROVIDER)

    try:
        payload = response.json()
    except ValueError as exc:
        logger.exception("Token introspection returned non-JSON response")
        message = "Introspection endpoint returned invalid response"
        raise TokenValidationError(message, TokenFailure.PROVIDER) from exc

    return _validate_introspection_claims(payload, config.expected_audience)


def _validate_introspection_claims(payload: object, expected_audience: str) -> dict[str, Any]:
    """Validate a parsed introspection response body, raising TokenValidationError on any failure."""
    if not isinstance(payload, dict):
        logger.error("Token introspection returned a non-object JSON body")
        message = "Introspection endpoint returned an unexpected response shape"
        raise TokenValidationError(message, TokenFailure.PROVIDER)

    active = payload.get("active")
    if not isinstance(active, bool):
        logger.error("Token introspection response does not say whether the token is active")
        message = "Introspection endpoint did not say whether the token is active"
        raise TokenValidationError(message, TokenFailure.PROVIDER)
    if not active:
        logger.info("Token introspection: token is not active")
        message = "Token is not active"
        raise TokenValidationError(message, TokenFailure.CALLER)

    # `aud` may be a single string or an array of strings (RFC 7519 4.1.3).
    aud = payload.get("aud")
    audiences = aud if isinstance(aud, list) else [aud]
    if expected_audience not in audiences:
        logger.info(
            "Token introspection: token audience %r does not include expected audience %r",
            audiences,
            expected_audience,
        )
        message = "Token is not valid for this agent"
        raise TokenValidationError(message, TokenFailure.CALLER)

    logger.debug("Token introspection: token audience %r matches expected audience %r", audiences, expected_audience)
    return payload


class SigningKeysError(Exception):
    """The IdP's discovery document or key set could not be fetched or used.

    The message is secret-free, so /health can show it.
    """


@dataclass(frozen=True, slots=True)
class OfflineConfig:
    """What OfflineValidator checks a JWT against, and where it gets the IdP's signing keys.

    Keys: `keys` as given, else `jwks_uri`, else discovery; `introspection` handles non-JWTs.
    """

    issuer: str
    expected_audience: str
    jwks_uri: str | None = None
    keys: tuple[Mapping[str, Any], ...] = ()
    cache_ttl_seconds: float = 0.0
    introspection: IntrospectionConfig | None = None


@dataclass(frozen=True, slots=True)
class _SigningKey:
    """One usable public key of the IdP, with the algorithms its own JWK allows."""

    kid: str | None
    key: Any
    algorithms: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class _Cached:
    value: Any
    expires_at: float


_REFUSED_JWT_MESSAGE = "Token is not valid"
_NOT_A_JWT_MESSAGE = "Token is not a JWT"
_KEYS_UNREADABLE_MESSAGE = "Signing keys could not be read"
_DISCOVERY_PATH = "/.well-known/openid-configuration"
_DEFAULT_KEY_CACHE_TTL_SECONDS = 3600.0
_KEY_FETCH_TIMEOUT_SECONDS = 10.0
_MAX_RESPONSE_BYTES = 1 << 20
# Bounds how often tokens with made-up key IDs can make us refetch the provider's key set.
_KEY_REFETCH_INTERVAL_SECONDS = 5 * 60.0
_CLOCK_SKEW_SECONDS = 1
_RSA_ALGORITHMS = ("RS256", "RS384", "RS512", "PS256", "PS384", "PS512")
# Asymmetric only: a JWK naming an HMAC algorithm, or none, would let a public key act as a shared secret.
_ASYMMETRIC_ALGORITHMS = frozenset({*_RSA_ALGORITHMS, "ES256", "ES256K", "ES384", "ES512", "EdDSA"})


def _signing_key(jwk: object) -> _SigningKey | None:
    """The public key a JWK describes and the algorithms to verify with; None for a JWK that isn't one.

    The algorithms come from the JWK, never from a token.
    """
    if not isinstance(jwk, Mapping) or jwk.get("kty") not in ASYMMETRIC_KEY_TYPES or "d" in jwk:
        return None
    alg = jwk.get("alg")
    try:
        if alg is not None:
            algorithms: tuple[str, ...] = (alg,)
        elif jwk["kty"] == "RSA":
            algorithms = _RSA_ALGORITHMS
        else:
            algorithms = (jwt.PyJWK(dict(jwk)).algorithm_name,)
        if not set(algorithms) <= _ASYMMETRIC_ALGORITHMS:
            return None
        key = jwt.PyJWK(dict(jwk), algorithm=algorithms[0]).key
    except (jwt.PyJWKError, jwt.InvalidKeyError, TypeError, ValueError):
        return None
    kid = jwk.get("kid")
    return _SigningKey(kid if isinstance(kid, str) and kid else None, key, algorithms)


def _signing_keys(jwks: object, *, source: str) -> tuple[_SigningKey, ...]:
    """The usable keys of a JWK Set body (`{"keys": [...]}`); raises SigningKeysError for a body that isn't one."""
    if not isinstance(jwks, Mapping) or not isinstance(jwks.get("keys"), list):
        message = f"{source} is not a JWK Set"
        raise SigningKeysError(message)
    entries = jwks["keys"]
    if len(entries) > MAX_SIGNING_KEYS:
        message = f"{source} has {len(entries)} keys, more than the {MAX_SIGNING_KEYS} supported"
        raise SigningKeysError(message)
    keys = tuple(key for key in map(_signing_key, entries) if key is not None)
    if len(keys) < len(entries):
        logger.warning("%s: ignored %d key(s) that are not asymmetric public keys", source, len(entries) - len(keys))
    return keys


def _unverified_claims(token: str) -> dict[str, Any] | None:
    """The claims of a token that is a JWT, read without verifying it; None for any other token."""
    try:
        return jwt.decode(token, options={"verify_signature": False})
    except jwt.DecodeError:
        return None


def _token_key_id(token: str) -> str | None:
    kid = jwt.get_unverified_header(token).get("kid")
    return kid if isinstance(kid, str) and kid else None


class OfflineValidator:
    """Validates a JWT without asking the IdP about it, against the IdP's public signing keys.

    Revocation isn't seen: a revoked JWT stays valid until it expires.
    """

    def __init__(
        self,
        config: OfflineConfig,
        dependency_status: DependencyStatus | None = None,
    ) -> None:
        """Parse the configured keys, if any; nothing is fetched until the first token or load_signing_keys."""
        self._config = config
        self._status = dependency_status
        self._ttl = config.cache_ttl_seconds or _DEFAULT_KEY_CACHE_TTL_SECONDS
        self._configured_keys = (
            _signing_keys({"keys": list(config.keys)}, source="TOKEN_VALIDATION_KEYS") if config.keys else None
        )
        self._discovery: _Cached | None = None
        self._key_sets: dict[str, _Cached] = {}
        self._last_refetch: dict[str, float] = {}
        self._lock = asyncio.Lock()

    async def load_signing_keys(self) -> None:
        """Make sure the signing keys can be read (from the cache when fresh); raises SigningKeysError if not."""
        await self._keys()

    async def validate(self, token: str) -> dict[str, Any]:
        """Validate a non-blank token and return its claims with `active: true`; raises TokenValidationError."""
        unverified = _unverified_claims(token)
        if unverified is None:
            return await self._validate_opaque(token)
        try:
            keys = await self._keys()
        except SigningKeysError as exc:
            logger.exception("Offline token validation: the signing keys could not be read")
            raise TokenValidationError(_KEYS_UNREADABLE_MESSAGE, TokenFailure.PROVIDER) from exc

        try:
            try:
                claims = self._verify(token, keys)
            except jwt.InvalidSignatureError:
                refetched = await self._refetch_for_unknown_kid(token, keys)
                if refetched is None:
                    raise
                claims = self._verify(token, refetched)
        except jwt.InvalidTokenError as exc:
            logger.info(
                "Offline token validation refused a token (%s): iss %r, aud %r; expected issuer %r, audience %r",
                exc,
                unverified.get("iss"),
                unverified.get("aud"),
                self._config.issuer,
                self._config.expected_audience,
            )
            raise TokenValidationError(_REFUSED_JWT_MESSAGE, TokenFailure.CALLER) from exc
        return {**claims, "active": True}

    def _verify(self, token: str, keys: tuple[_SigningKey, ...]) -> dict[str, Any]:
        """Verify the token against every candidate key, then its claims; raises jwt.InvalidTokenError.

        A failed signature tries the next candidate; a failed claim on a verified signature is final.
        """
        kid = _token_key_id(token)
        candidates = [key for key in keys if kid is None or key.kid in {kid, None}]
        failure: jwt.InvalidTokenError = jwt.InvalidSignatureError("no signing key matches the token")
        for candidate in candidates:
            try:
                return jwt.decode(
                    token,
                    candidate.key,
                    algorithms=list(candidate.algorithms),
                    audience=self._config.expected_audience,
                    issuer=self._config.issuer,
                    leeway=_CLOCK_SKEW_SECONDS,
                    options={"require": ["exp", "iss", "aud"]},
                )
            except (jwt.InvalidSignatureError, jwt.InvalidAlgorithmError, jwt.InvalidKeyError) as exc:
                failure = exc
        if not isinstance(failure, jwt.InvalidSignatureError):
            failure = jwt.InvalidSignatureError(str(failure))
        raise failure

    async def _validate_opaque(self, token: str) -> dict[str, Any]:
        """Introspect a token that isn't a JWT when introspection is configured, else refuse it as the caller's."""
        introspection = self._config.introspection
        if introspection is None:
            logger.info("Offline token validation refused a token that is not a JWT: introspection is not configured")
            raise TokenValidationError(_NOT_A_JWT_MESSAGE, TokenFailure.CALLER)
        try:
            claims = await _introspect(token, introspection)
        except TokenValidationError as exc:
            _record_introspection(self._status, exc)
            raise
        _record_introspection(self._status, None)
        return claims

    async def _keys(self) -> tuple[_SigningKey, ...]:
        """The configured keys, else the fetched set (from the cache when fresh)."""
        if self._configured_keys is not None:
            self._record_keys(None)
            return self._configured_keys
        async with self._lock:
            try:
                jwks_uri = await self._jwks_uri()
                keys = await self._key_set(jwks_uri)
            except SigningKeysError as exc:
                self._record_keys(exc)
                raise
        self._record_keys(None)
        return keys

    async def _refetch_for_unknown_kid(
        self, token: str, cached: tuple[_SigningKey, ...]
    ) -> tuple[_SigningKey, ...] | None:
        """Refetch the key set when the token names a key ID it lacks - the provider may have rotated.

        None when there is nothing to refetch, it was refetched within 5 minutes, or it failed.
        """
        kid = _token_key_id(token)
        if self._configured_keys is not None or kid is None or any(key.kid == kid for key in cached):
            return None
        async with self._lock:
            try:
                jwks_uri = await self._jwks_uri()
            except SigningKeysError:
                return None
            now = time.monotonic()
            last = self._last_refetch.get(jwks_uri)
            if last is not None and now - last < _KEY_REFETCH_INTERVAL_SECONDS:
                logger.info("Offline token validation: unknown key ID %r, key set refetched recently", kid)
                return None
            self._last_refetch[jwks_uri] = now
            self._key_sets.pop(jwks_uri, None)
            try:
                keys = await self._key_set(jwks_uri)
            except SigningKeysError as exc:
                logger.warning("Offline token validation: refetching the key set for key ID %r failed: %s", kid, exc)
                self._record_keys(exc)
                return None
        self._record_keys(None)
        logger.info("Offline token validation: refetched the key set for unknown key ID %r", kid)
        return keys

    async def _jwks_uri(self) -> str:
        """The configured key set URI, else the `jwks_uri` of the issuer's discovery document (cached)."""
        if self._config.jwks_uri:
            return self._config.jwks_uri
        now = time.monotonic()
        if self._discovery is None or self._discovery.expires_at <= now:
            url = self._config.issuer.rstrip("/") + _DISCOVERY_PATH
            document = await self._fetch_json(url, "discovery document")
            jwks_uri = document.get("jwks_uri") if isinstance(document, Mapping) else None
            if not isinstance(jwks_uri, str) or not jwks_uri.strip():
                message = "discovery document has no jwks_uri"
                raise SigningKeysError(message)
            self._discovery = _Cached(jwks_uri, now + self._ttl)
        return self._discovery.value

    async def _key_set(self, jwks_uri: str) -> tuple[_SigningKey, ...]:
        """The key set at `jwks_uri`, from the cache while it is fresh."""
        now = time.monotonic()
        cached = self._key_sets.get(jwks_uri)
        if cached is not None and cached.expires_at > now:
            return cached.value
        keys = _signing_keys(await self._fetch_json(jwks_uri, "key set"), source="key set")
        self._key_sets[jwks_uri] = _Cached(keys, now + self._ttl)
        return keys

    async def _fetch_json(self, url: str, what: str) -> object:
        """GET a JSON body of at most 1 MiB within 10 seconds; raises SigningKeysError otherwise."""
        body = bytearray()
        try:
            async with (
                asyncio.timeout(_KEY_FETCH_TIMEOUT_SECONDS),
                httpx2.AsyncClient(timeout=_KEY_FETCH_TIMEOUT_SECONDS) as client,
                client.stream("GET", url, headers={"Accept": "application/json"}) as response,
            ):
                if response.status_code != HTTPStatus.OK:
                    message = f"{what} returned status {response.status_code}"
                    raise SigningKeysError(message)
                async for chunk in response.aiter_bytes():
                    body += chunk
                    if len(body) > _MAX_RESPONSE_BYTES:
                        message = f"{what} is larger than {_MAX_RESPONSE_BYTES} bytes"
                        raise SigningKeysError(message)
        except TimeoutError as exc:
            message = f"{what} request timed out"
            raise SigningKeysError(message) from exc
        except httpx2.RequestError as exc:
            message = f"{what} request failed: {type(exc).__name__}"
            raise SigningKeysError(message) from exc
        try:
            return json.loads(body)
        except ValueError as exc:
            message = f"{what} is not JSON"
            raise SigningKeysError(message) from exc

    def _record_keys(self, failure: SigningKeysError | None) -> None:
        if self._status is None:
            return
        if failure is None:
            self._status.record_ok(SIGNING_KEYS)
        else:
            self._status.record_error(SIGNING_KEYS, str(failure))


TokenValidator = IntrospectionConfig | OfflineValidator


def _record_introspection(status: DependencyStatus | None, failure: TokenValidationError | None) -> None:
    """An inactive token is the caller's problem - the IdP answered fine; any other refusal is the IdP's or ours."""
    if status is None:
        return
    if failure is None or failure.failure is TokenFailure.CALLER:
        status.record_ok(INTROSPECTION)
    else:
        status.record_error(INTROSPECTION, str(failure))


def build_token_validator(settings: Settings, dependency_status: DependencyStatus | None = None) -> TokenValidator:
    """The token validator TOKEN_VALIDATION_TYPE configures: introspection, or offline with optional introspection."""
    introspection = None
    if settings.introspection_configured:
        introspection = IntrospectionConfig(
            introspect_url=str(settings.introspect_url),
            client_id=settings.introspect_client_id or "",
            client_secret=settings.introspect_client_secret.get_secret_value()
            if settings.introspect_client_secret
            else "",
            expected_audience=settings.expected_token_audience,
            timeout_seconds=settings.introspect_timeout_seconds,
        )
    if settings.token_validation_type is TokenValidation.INTROSPECTION:
        if introspection is None:
            message = "INTROSPECT_URL is required when TOKEN_VALIDATION_TYPE is 'introspection'"
            raise ValueError(message)
        return introspection
    return OfflineValidator(
        OfflineConfig(
            issuer=settings.token_issuer or "",
            expected_audience=settings.expected_token_audience,
            jwks_uri=str(settings.token_validation_jwks_uri) if settings.token_validation_jwks_uri else None,
            keys=tuple(settings.token_validation_keys or ()),
            cache_ttl_seconds=settings.token_validation_cache_ttl_seconds,
            introspection=introspection,
        ),
        dependency_status,
    )


_TOKEN_FAILURE_STATUS = {
    TokenFailure.CALLER: HTTP_401_UNAUTHORIZED,
    TokenFailure.SERVICE: HTTP_500_INTERNAL_SERVER_ERROR,
    TokenFailure.PROVIDER: HTTP_502_BAD_GATEWAY,
}

RejectionHook = Callable[[Request, str], Awaitable[None]]


def _caller_name(claims: Mapping[str, Any]) -> str:
    """The token's `sub`, else its `client_id`; "" when it has neither, which BearerAuthMiddleware refuses."""
    for claim in ("sub", "client_id"):
        value = claims.get(claim)
        if isinstance(value, str) and value.strip():
            return value
    return ""


class BearerAuthMiddleware(BaseHTTPMiddleware):
    """Validate every request's Bearer token and set `request.user`, the owner the A2A SDK stores tasks under.

    Refusals are passed to `on_rejected` for auditing. `dependency_status` (when given) is told
    whether the IdP answered an introspection, which is what /health reports.
    """

    def __init__(
        self,
        app: ASGIApp,
        config: "TokenValidator",
        on_rejected: RejectionHook,
        dependency_status: DependencyStatus | None = None,
    ) -> None:
        """Wrap `app`."""
        super().__init__(app)
        self._config = config
        self._on_rejected = on_rejected
        self._status = dependency_status

    async def dispatch(self, request: Request, call_next: RequestResponseEndpoint) -> Response:
        """Authenticate the request, then pass it on or refuse it."""
        setattr(request.state, REQUEST_STARTED_KEY, time.perf_counter())
        token = bearer_token(request.headers)
        if not token:
            return await self._reject(request, _AUTHORIZATION_REQUIRED_MESSAGE, HTTP_401_UNAUTHORIZED, token_sent=False)
        try:
            claims = await validate_access_token(token, self._config)
        except TokenValidationError as exc:
            self._record_introspection(exc)
            return await self._reject(request, str(exc), _TOKEN_FAILURE_STATUS[exc.failure], token_sent=True)
        self._record_introspection(None)
        caller = _caller_name(claims)
        if not caller:
            logger.info("Accepted token carries neither sub nor client_id")
            return await self._reject(request, _NO_CALLER_MESSAGE, HTTP_401_UNAUTHORIZED, token_sent=True)

        # Starlette's usual scope for an authenticated caller; the A2A SDK only reads `request.user`.
        request.scope["auth"] = AuthCredentials(["authenticated"])
        request.scope["user"] = SimpleUser(caller)
        return await call_next(request)

    def _record_introspection(self, failure: TokenValidationError | None) -> None:
        """Record the introspection outcome; an OfflineValidator records what it called itself."""
        if isinstance(self._config, IntrospectionConfig):
            _record_introspection(self._status, failure)

    async def _reject(self, request: Request, message: str, status: int, *, token_sent: bool) -> Response:
        """Report the refusal first, while the body is still readable, then answer it (RFC 6750 3)."""
        await self._on_rejected(request, message)
        headers = {}
        if status == HTTP_401_UNAUTHORIZED:
            headers[_WWW_AUTHENTICATE_HEADER] = (
                f'{_BEARER_AUTH_SCHEME} error="invalid_token"' if token_sent else _BEARER_AUTH_SCHEME
            )
        return PlainTextResponse(message, status_code=status, headers=headers)


def add_bearer_security(card: AgentCard, expected_audience: str, *, offline: bool = False) -> None:
    """Declare on the agent card the Bearer token BearerAuthMiddleware requires, so a client can
    discover it before getting a 401. HTTP Bearer, not OAuth2/OpenID: those would advertise the
    IdP's endpoints, which the card doesn't need. No bearer_format (an opaque token is still
    accepted where introspection is configured) and no scopes (none are checked).
    """
    validation = (
        "verified offline against the identity provider's signing keys"
        if offline
        else "validated by RFC 7662 token introspection"
    )
    card.security_schemes[_BEARER_SECURITY_SCHEME].CopyFrom(
        SecurityScheme(
            http_auth_security_scheme=HTTPAuthSecurityScheme(
                scheme=_BEARER_AUTH_SCHEME,
                description=f"OAuth 2.0 access token, {validation}; its audience must include '{expected_audience}'.",
            ),
        ),
    )
    card.security_requirements.append(SecurityRequirement(schemes={_BEARER_SECURITY_SCHEME: StringList()}))


class CallContextBuilder(DefaultServerCallContextBuilder):
    """The SDK's builder, also carrying BearerAuthMiddleware's REQUEST_STARTED_KEY into the call context."""

    def build(self, request: Request) -> ServerCallContext:
        """Build the SDK's call context, plus REQUEST_STARTED_KEY when the middleware set it."""
        context = super().build(request)
        started = getattr(request.state, REQUEST_STARTED_KEY, None)
        if started is not None:
            context.state[REQUEST_STARTED_KEY] = started
        return context
