"""Runtime configuration for the Intent Agent, loaded from environment / .env."""

from ipaddress import IPv4Address
from pathlib import Path
from typing import Annotated, Any, Literal

from pydantic import (
    Field,
    FilePath,
    HttpUrl,
    IPvAnyAddress,
    Json,
    NonNegativeInt,
    PositiveFloat,
    PositiveInt,
    RedisDsn,
    SecretStr,
    field_validator,
    model_validator,
)
from pydantic_settings import BaseSettings, SettingsConfigDict

from indykite.intent_agent.dependency_status import RESERVED_NAMES

_Port = Annotated[int, Field(ge=1, le=65535)]
_LogLevel = Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"]
# The code path that calls the LLM: Gemini's own client, or any endpoint set by LLM_BASE_URL.
LlmAdapter = Literal["gemini", "generic"]
_LlmApi = Literal["chat_completions", "responses"]
_LlmResponseFormat = Literal["json_schema", "json_object", "none"]
# What the agent itself puts in a request, so LLM_EXTRA_BODY can't replace it.
_RESERVED_BODY_KEYS = frozenset(
    {"model", "messages", "input", "tools", "tool_choice", "response_format", "text", "stream", "n"}
)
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

    # Without LLM_BASE_URL: `gemini`, configured by the GEMINI_* settings below.
    # With it: any name, used only as a label in logs, audit records, `/health` and eval reports.
    llm_provider: str = Field(min_length=1, default="gemini")
    # Any provider, by configuration alone: its OpenAI-compatible endpoint, version path included.
    # Set, it takes precedence over the GEMINI_* settings.
    llm_base_url: HttpUrl | None = None
    # Optional: a self-hosted endpoint may take no key.
    llm_api_key: SecretStr | None = Field(min_length=1, default=None)
    # LLM_MODEL; named apart from `llm_model`, the model in use whichever way it is configured.
    llm_endpoint_model: str | None = Field(min_length=1, default=None, validation_alias="LLM_MODEL")
    llm_api: _LlmApi = "chat_completions"
    # How the JSON answer is asked for. Less than `json_schema` leaves its shape to the skill's text
    # and the validation loop, for an endpoint that takes no schema next to tools.
    llm_response_format: _LlmResponseFormat = "json_schema"
    # Extra request parameters as a JSON object, e.g. {"temperature": 0}.
    llm_extra_body: Json[dict[str, Any]] | None = None
    # Required without LLM_BASE_URL.
    gemini_api_key: SecretStr | None = Field(min_length=1, default=None)
    gemini_model: str = Field(min_length=1, default="gemini-3.5-flash-lite")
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

    introspect_url: HttpUrl
    introspect_client_id: str = Field(min_length=1)
    introspect_client_secret: SecretStr = Field(min_length=1)
    introspect_timeout_seconds: PositiveFloat = 5.0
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

    @property
    def llm_model(self) -> str:
        """The model in use: LLM_MODEL with LLM_BASE_URL set, else GEMINI_MODEL."""
        return self.gemini_model if self.llm_base_url is None else self.llm_endpoint_model or ""

    @property
    def llm_adapter(self) -> LlmAdapter:
        """The code path that calls the LLM; `generic` whenever LLM_BASE_URL is set."""
        return "gemini" if self.llm_base_url is None else "generic"

    @field_validator("llm_provider")
    @classmethod
    def _reject_reserved_provider_name(cls, value: str) -> str:
        """Reject a provider name that would share its `/health` check with another dependency."""
        if value in RESERVED_NAMES:
            message = f"LLM_PROVIDER must not be {value!r}, the name of another /health check"
            raise ValueError(message)
        return value

    @field_validator("llm_extra_body")
    @classmethod
    def _reject_reserved_body_keys(cls, value: dict[str, Any] | None) -> dict[str, Any] | None:
        """Reject an LLM_EXTRA_BODY that would replace a part of the request the agent builds."""
        reserved = sorted(_RESERVED_BODY_KEYS.intersection(value or {}))
        if reserved:
            message = f"LLM_EXTRA_BODY must not set {', '.join(reserved)}"
            raise ValueError(message)
        return value

    @model_validator(mode="after")
    def _require_generic_llm_config(self) -> "Settings":
        """Reject a provider other than Gemini that the LLM_* settings don't fully describe."""
        if self.llm_base_url is None:
            if self.llm_provider != "gemini":
                message = f"LLM_BASE_URL is required when LLM_PROVIDER is {self.llm_provider!r}"
                raise ValueError(message)
            return self
        # The default would label another provider's calls `gemini` in the audit log.
        if "llm_provider" not in self.model_fields_set:
            message = "LLM_PROVIDER is required when LLM_BASE_URL is set"
            raise ValueError(message)
        if self.llm_endpoint_model is None:
            message = "LLM_MODEL is required when LLM_BASE_URL is set"
            raise ValueError(message)
        return self

    @model_validator(mode="after")
    def _require_gemini_api_key(self) -> "Settings":
        """Reject Gemini as the LLM provider without its API key."""
        if self.llm_adapter != "gemini":
            return self
        # SecretStr isn't stripped by str_strip_whitespace, so catch a whitespace-only key here.
        if self.gemini_api_key is None or not self.gemini_api_key.get_secret_value().strip():
            message = "GEMINI_API_KEY is required when LLM_PROVIDER is 'gemini'"
            raise ValueError(message)
        return self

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
