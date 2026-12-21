"""Runtime configuration for the Intent Agent, loaded from environment / .env."""

from enum import StrEnum
from ipaddress import IPv4Address
from pathlib import Path
from typing import Annotated, Any, Literal
from urllib.parse import urlsplit

import jwt
from pydantic import (
    Field,
    FilePath,
    HttpUrl,
    IPvAnyAddress,
    NonNegativeFloat,
    NonNegativeInt,
    PositiveFloat,
    PositiveInt,
    RedisDsn,
    SecretStr,
    field_validator,
    model_validator,
)
from pydantic_settings import BaseSettings, SettingsConfigDict

_Port = Annotated[int, Field(ge=1, le=65535)]
_LogLevel = Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"]
LlmProvider = Literal["gemini", "openai"]
# The name OpenAI requires on a JSON-schema response format. The model sees it: not a setting.
OPENAI_RESPONSE_FORMAT_NAME = "intent_extraction"


class TokenValidation(StrEnum):
    """TOKEN_VALIDATION_TYPE: how a caller's access token is validated."""

    INTROSPECTION = "introspection"
    OFFLINE = "offline"


# The most keys a signing key set may hold, configured or fetched: every key may be tried against a signature.
MAX_SIGNING_KEYS = 32
# Public-key JWK types; a symmetric (`oct`) key would let a public key act as a shared secret.
ASYMMETRIC_KEY_TYPES = frozenset({"RSA", "EC", "OKP"})
_AuditDelivery = Literal["file", "webhook"]
_AuditHttpMethod = Literal["POST", "PUT"]
_AuditHttpAuthType = Literal["mTLS", "no-auth", "api-key"]
_AuditFileFormat = Literal["csv", "json", "txt"]
_AuditFileRotationStrategy = Literal["time", "size", "size-and-time"]

_ONE_DAY_SECONDS = 24 * 60 * 60
_100_MIB = 100 * 1024 * 1024


class Settings(BaseSettings):
    """Startup config. Fails fast (pydantic ValidationError) if fields are missing."""

    model_config = SettingsConfigDict(env_file=".env", extra="ignore", env_ignore_empty=True, str_strip_whitespace=True)

    intent_port: _Port = 6003
    health_port: _Port = 8001
    # skipcq: BAN-B104  # noqa: ERA001 - looks like code, is a suppression directive
    bind_host: IPvAnyAddress = IPv4Address("0.0.0.0")  # noqa: S104 - reachable from outside container
    # JSON-RPC endpoint the agent card advertises, independent of the listening address: set it to
    # the public URL (scheme, host, port and path) when callers reach the agent through an
    # ingress/gateway - it must match the protocol, hostname and port callers actually use, as it is
    # only published, never checked. Unset falls back to http://intent:<intent_port>.
    advertised_url: HttpUrl | None = None
    intent_agent_name: str = "intent_agent"
    log_level: _LogLevel = "INFO"

    llm_provider: LlmProvider = "gemini"
    # Required when LLM_PROVIDER is `gemini`.
    gemini_api_key: SecretStr | None = Field(min_length=1, default=None)
    gemini_model: str = Field(min_length=1, default="gemini-3.5-flash-lite")
    # Both required when LLM_PROVIDER is `openai`; the model has no default.
    openai_api_key: SecretStr | None = Field(min_length=1, default=None)
    openai_model: str | None = Field(min_length=1, default=None)
    # An OpenAI-compatible endpoint (a proxy or gateway) to call instead of api.openai.com.
    openai_base_url: HttpUrl | None = None
    # Bounds concurrent schema/policy fetches, not request concurrency.
    fetch_executor_max_workers: PositiveInt = 8
    tool_call_max_iterations: PositiveInt = 5
    schema_preview_chars: PositiveInt = 12000
    # Per LLM call; sized so activation + answer + one retry fit inside request_timeout_seconds.
    llm_timeout_seconds: PositiveFloat = 3.0
    # Whole-extraction deadline: schema/policy fetch, every LLM call and retry (not introspection).
    request_timeout_seconds: PositiveFloat = 10.0
    # /health reports what the real calls recorded (see dependency_status.py); this only bounds
    # the one-off probe of each dependency at startup that seeds that state - sized to stay
    # inside the Docker HEALTHCHECK's start period.
    health_check_timeout_seconds: PositiveFloat = 3.0
    # Extra LLM attempts after a validation failure; 0 disables retry.
    validation_max_retries: NonNegativeInt = 1

    indykite_base_url: HttpUrl
    ik_app_agent_key: SecretStr = Field(min_length=1)
    # Per fetch; leaves the LLM calls a real share of request_timeout_seconds.
    schema_fetch_timeout_seconds: PositiveFloat = 3.0
    schema_refresh_ttl_minutes: PositiveFloat = 5.0

    # Per attempt; multiplied by policy_fetch_retry_attempts within the same request budget.
    policy_fetch_timeout_seconds: PositiveFloat = 2.0
    policy_refresh_ttl_minutes: PositiveFloat = 5.0
    policy_fetch_retry_attempts: PositiveInt = 2
    policy_preview_chars: PositiveInt = 12000

    cache_backend: Literal["memory", "redis"] = "memory"
    redis_url: RedisDsn | None = None

    # As the Agent Gateway's `validation.type`: `introspection` needs the INTROSPECT_* settings,
    # `offline` needs TOKEN_ISSUER and uses INTROSPECT_*, if set, for tokens that aren't JWTs.
    token_validation_type: TokenValidation = TokenValidation.INTROSPECTION
    introspect_url: HttpUrl | None = None
    introspect_client_id: str | None = Field(min_length=1, default=None)
    introspect_client_secret: SecretStr | None = Field(min_length=1, default=None)
    introspect_timeout_seconds: PositiveFloat = 5.0
    # Offline validation. TOKEN_ISSUER is compared with a token's `iss` exactly, so it is kept as
    # written (no HttpUrl normalisation): Auth0's ends with a slash, and so must the setting.
    token_issuer: str | None = Field(min_length=1, default=None)
    token_validation_jwks_uri: HttpUrl | None = None
    # The IdP's public keys, a JSON array of JWKs; with them, nothing is fetched.
    token_validation_keys: list[dict[str, Any]] | None = None
    # How long the fetched key set and discovery document are kept; 0 means the default.
    token_validation_cache_ttl_seconds: NonNegativeFloat = 3600.0
    # The `aud` value expected on an incoming access token.
    expected_token_audience: str = Field(min_length=1, default="intent_agent")

    # Audit delivery, mirroring the Agent Gateway's `audit.` config. No default: every request
    # must be audited, so a deployment can't silently run without a delivery configured.
    audit_delivery: _AuditDelivery
    # Bounded in-memory queue + background worker; records are dropped once it is full.
    audit_async: bool = False
    audit_async_buffer_size: PositiveInt = 512
    # Webhook delivery - all required when AUDIT_DELIVERY is `webhook`.
    audit_http_url: HttpUrl | None = None
    audit_http_method: _AuditHttpMethod | None = None
    audit_http_auth_type: _AuditHttpAuthType | None = None
    audit_http_mtls_certificate_file_path: FilePath | None = None
    audit_http_mtls_private_key_path: FilePath | None = None
    audit_http_api_key: SecretStr | None = None
    audit_http_api_key_header: str = Field(min_length=1, default="X-API-Key")
    audit_http_timeout_seconds: PositiveFloat = 5.0
    # File delivery - path/format/rotation required when AUDIT_DELIVERY is `file`.
    audit_file_storage_path: Path | None = None
    audit_file_format: _AuditFileFormat | None = None
    audit_file_rotation_strategy: _AuditFileRotationStrategy | None = None
    audit_file_rotation_interval_seconds: PositiveFloat = float(_ONE_DAY_SECONDS)
    audit_file_rotation_max_bytes: PositiveInt = _100_MIB

    @field_validator("audit_http_method", mode="before")
    @classmethod
    def _uppercase_http_method(cls, value: object) -> object:
        """Accept `post`/`put` in any case, like the IAG does, before the Literal check."""
        return value.upper() if isinstance(value, str) else value

    @field_validator("token_issuer")
    @classmethod
    def _check_token_issuer(cls, value: str | None) -> str | None:
        """Accept only an absolute http(s) URL without query or fragment, kept exactly as written."""
        if value is None:
            return value
        parts = urlsplit(value)
        if parts.scheme not in {"http", "https"} or not parts.netloc or parts.query or parts.fragment:
            message = "TOKEN_ISSUER must be an absolute http or https URL without query or fragment"
            raise ValueError(message)
        return value

    @field_validator("token_validation_keys")
    @classmethod
    def _check_token_validation_keys(cls, value: list[dict[str, Any]] | None) -> list[dict[str, Any]] | None:
        """Accept 1 to 32 asymmetric public JWKs; a private, symmetric or unreadable key fails startup."""
        if value is None:
            return value
        if not value or len(value) > MAX_SIGNING_KEYS:
            message = f"TOKEN_VALIDATION_KEYS must hold between 1 and {MAX_SIGNING_KEYS} keys"
            raise ValueError(message)
        for index, key in enumerate(value):
            if key.get("kty") not in ASYMMETRIC_KEY_TYPES or "d" in key:
                message = f"TOKEN_VALIDATION_KEYS[{index}] is not an RSA, EC or OKP public key"
                raise ValueError(message)
            try:
                jwt.PyJWK(key)
            except (jwt.PyJWKError, jwt.InvalidKeyError, TypeError, ValueError) as exc:
                message = f"TOKEN_VALIDATION_KEYS[{index}] is not a usable JWK"
                raise ValueError(message) from exc
        return value

    @property
    def llm_model(self) -> str:
        """The configured LLM_PROVIDER's model, read from that provider's own setting (GEMINI_MODEL, OPENAI_MODEL).

        Derived, not a setting: there is no LLM_MODEL variable.
        """
        models: dict[LlmProvider, str] = {"gemini": self.gemini_model, "openai": self.openai_model or ""}
        return models[self.llm_provider]

    @model_validator(mode="after")
    def _require_llm_provider_api_key(self) -> "Settings":
        """Reject an LLM_PROVIDER whose own API key is missing or blank."""
        api_keys: dict[LlmProvider, tuple[str, SecretStr | None]] = {
            "gemini": ("GEMINI_API_KEY", self.gemini_api_key),
            "openai": ("OPENAI_API_KEY", self.openai_api_key),
        }
        env_var, api_key = api_keys[self.llm_provider]
        # SecretStr isn't stripped by str_strip_whitespace, so catch a whitespace-only key here.
        if api_key is None or not api_key.get_secret_value().strip():
            message = f"{env_var} is required when LLM_PROVIDER is {self.llm_provider!r}"
            raise ValueError(message)
        return self

    @model_validator(mode="after")
    def _require_openai_model(self) -> "Settings":
        """Reject LLM_PROVIDER=openai with no OPENAI_MODEL - there is no default to fall back to."""
        if self.llm_provider == "openai" and self.openai_model is None:
            message = "OPENAI_MODEL is required when LLM_PROVIDER is 'openai'"
            raise ValueError(message)
        return self

    @model_validator(mode="after")
    def _require_token_validation_config(self) -> "Settings":
        """Reject a TOKEN_VALIDATION_TYPE without the settings it needs, or with conflicting ones."""
        # SecretStr isn't stripped by str_strip_whitespace, so a whitespace-only secret counts as missing.
        secret = self.introspect_client_secret
        introspection = {
            "INTROSPECT_URL": self.introspect_url is not None,
            "INTROSPECT_CLIENT_ID": self.introspect_client_id is not None,
            "INTROSPECT_CLIENT_SECRET": secret is not None and bool(secret.get_secret_value().strip()),
        }
        missing = [name for name, present in introspection.items() if not present]
        if self.token_validation_type is TokenValidation.INTROSPECTION:
            if missing:
                message = f"{missing[0]} is required when TOKEN_VALIDATION_TYPE is 'introspection'"
                raise ValueError(message)
            return self
        if self.token_issuer is None:
            message = "TOKEN_ISSUER is required when TOKEN_VALIDATION_TYPE is 'offline'"
            raise ValueError(message)
        if self.token_validation_jwks_uri is not None and self.token_validation_keys is not None:
            message = "TOKEN_VALIDATION_JWKS_URI and TOKEN_VALIDATION_KEYS cannot both be set"
            raise ValueError(message)
        if 0 < len(missing) < len(introspection):
            message = (
                f"{missing[0]} is required when TOKEN_VALIDATION_TYPE is 'offline' and any INTROSPECT_* setting is set"
            )
            raise ValueError(message)
        return self

    @property
    def introspection_configured(self) -> bool:
        """Whether INTROSPECT_URL and its client credentials are set - always so in introspection mode."""
        return self.introspect_url is not None

    @model_validator(mode="after")
    def _require_webhook_config(self) -> "Settings":
        """Reject AUDIT_DELIVERY=webhook without the HTTP settings the sender needs."""
        if self.audit_delivery != "webhook":
            return self
        if self.audit_http_url is None:
            message = "audit: AUDIT_HTTP_URL is required when AUDIT_DELIVERY is 'webhook'"
            raise ValueError(message)
        if self.audit_http_method is None:
            message = "audit: AUDIT_HTTP_METHOD must be POST or PUT when AUDIT_DELIVERY is 'webhook'"
            raise ValueError(message)
        if self.audit_http_auth_type is None:
            message = "audit: AUDIT_HTTP_AUTH_TYPE is required when AUDIT_DELIVERY is 'webhook'"
            raise ValueError(message)
        if self.audit_http_auth_type == "mTLS" and (
            self.audit_http_mtls_certificate_file_path is None or self.audit_http_mtls_private_key_path is None
        ):
            message = "audit: mTLS requires AUDIT_HTTP_MTLS_CERTIFICATE_FILE_PATH and AUDIT_HTTP_MTLS_PRIVATE_KEY_PATH"
            raise ValueError(message)
        # SecretStr isn't stripped by str_strip_whitespace, so catch a whitespace-only key here.
        if self.audit_http_auth_type == "api-key" and (
            self.audit_http_api_key is None or not self.audit_http_api_key.get_secret_value().strip()
        ):
            message = "audit: api-key auth requires AUDIT_HTTP_API_KEY"
            raise ValueError(message)
        return self

    @model_validator(mode="after")
    def _require_file_config(self) -> "Settings":
        """Reject AUDIT_DELIVERY=file without a storage path, format and rotation strategy."""
        if self.audit_delivery != "file":
            return self
        if self.audit_file_storage_path is None:
            message = "audit: AUDIT_FILE_STORAGE_PATH is required when AUDIT_DELIVERY is 'file'"
            raise ValueError(message)
        if self.audit_file_format is None:
            message = "audit: AUDIT_FILE_FORMAT must be one of 'csv', 'json', 'txt' when AUDIT_DELIVERY is 'file'"
            raise ValueError(message)
        if self.audit_file_rotation_strategy is None:
            message = (
                "audit: AUDIT_FILE_ROTATION_STRATEGY is required and must be one of 'time', 'size', 'size-and-time' "
                "when AUDIT_DELIVERY is 'file'"
            )
            raise ValueError(message)
        return self

    @model_validator(mode="after")
    def _reject_matching_ports(self) -> "Settings":
        """Reject intent_port and health_port being the same (would collide on bind)."""
        if self.intent_port == self.health_port:
            message = "INTENT_PORT and HEALTH_PORT must be different"
            raise ValueError(message)
        return self

    @model_validator(mode="after")
    def _reject_llm_timeout_over_request_timeout(self) -> "Settings":
        """Reject a per-call LLM timeout longer than the whole-request deadline (it could never fire)."""
        if self.llm_timeout_seconds > self.request_timeout_seconds:
            message = "LLM_TIMEOUT_SECONDS must not exceed REQUEST_TIMEOUT_SECONDS"
            raise ValueError(message)
        return self

    @model_validator(mode="after")
    def _reject_fetch_timeouts_over_request_timeout(self) -> "Settings":
        """Reject a schema/policy fetch timeout longer than the whole-request deadline.

        Per field only, like the LLM check: the request deadline itself enforces the total budget,
        so retries and iterations aren't required to sum to fit under it.
        """
        if self.schema_fetch_timeout_seconds > self.request_timeout_seconds:
            message = "SCHEMA_FETCH_TIMEOUT_SECONDS must not exceed REQUEST_TIMEOUT_SECONDS"
            raise ValueError(message)
        if self.policy_fetch_timeout_seconds > self.request_timeout_seconds:
            message = "POLICY_FETCH_TIMEOUT_SECONDS must not exceed REQUEST_TIMEOUT_SECONDS"
            raise ValueError(message)
        return self

    @model_validator(mode="after")
    def _require_redis_url_for_redis_backend(self) -> "Settings":
        """Reject CACHE_BACKEND=redis with no REDIS_URL - there'd be nothing to connect to."""
        if self.cache_backend == "redis" and self.redis_url is None:
            message = "REDIS_URL is required when CACHE_BACKEND is 'redis'"
            raise ValueError(message)
        return self
