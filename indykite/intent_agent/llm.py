"""The LLM provider seam: what differs per provider - building the chat model, binding a
request's tools and structured-output schema to it, and which of its errors are timeouts.
`generic` is any OpenAI-compatible endpoint, described by the LLM_* settings alone: a new provider
is configuration, not an `_ADAPTERS` entry.
"""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

from langchain_core.language_models import BaseChatModel, LanguageModelInput
from langchain_core.messages import BaseMessage
from langchain_core.outputs import ChatResult
from langchain_core.runnables import Runnable
from langchain_core.tools import StructuredTool
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_openai import ChatOpenAI
from openai import APITimeoutError, OpenAIError
from pydantic import BaseModel

from indykite.intent_agent.config import LlmAdapter, Settings
from indykite.intent_agent.errors import LlmProviderError

type _BoundModel = Runnable[Any, BaseMessage]

_STANDARD_TOOL_CALL_KEYS = frozenset({"id", "type", "function", "index"})
_TOOL_CALL_EXTRAS = "tool_call_extras"
# The API requires a name on a JSON-schema response format. The model sees it: not a setting.
_RESPONSE_FORMAT_NAME = "intent_extraction"
# The client requires a key, and would otherwise send an OPENAI_API_KEY from the environment to
# whatever provider this is.
_NO_API_KEY = "unset"


@dataclass(frozen=True)
class _Adapter:
    """How one provider's chat model is built and bound, and the errors its client raises for a timeout."""

    build: Callable[[Settings], BaseChatModel]
    bind: Callable[[Settings, BaseChatModel, Sequence[StructuredTool], dict[str, Any]], _BoundModel]
    timeout_errors: tuple[type[Exception], ...] = ()
    # Errors whose message must not leave the service: it can quote part of the API key.
    redacted_errors: tuple[type[Exception], ...] = ()


def _build_gemini(settings: Settings) -> BaseChatModel:
    return ChatGoogleGenerativeAI(model=settings.gemini_model, api_key=settings.gemini_api_key, temperature=0)


def _bind_gemini(
    _settings: Settings, llm: BaseChatModel, tools: Sequence[StructuredTool], response_schema: dict[str, Any]
) -> _BoundModel:
    return llm.bind_tools(tools, response_mime_type="application/json", response_schema=response_schema)


class _CompatibleChatModel(ChatOpenAI):
    """A ChatOpenAI that sends a tool call's non-standard fields back as it received them.

    The stock client drops them, and an endpoint can require them on the next turn: Gemini rejects a
    conversation whose tool calls lost their `extra_content` signature.
    """

    def _create_chat_result(
        self, response: dict[str, Any] | BaseModel, generation_info: dict[str, Any] | None = None
    ) -> ChatResult:
        result = super()._create_chat_result(response, generation_info)
        data = response if isinstance(response, dict) else response.model_dump()
        for generation, choice in zip(result.generations, data["choices"], strict=True):
            extras = {
                call.get("id"): extra
                for call in choice["message"].get("tool_calls") or []
                if (
                    extra := {
                        key: value
                        for key, value in call.items()
                        if key not in _STANDARD_TOOL_CALL_KEYS and value is not None
                    }
                )
            }
            if extras:
                generation.message.additional_kwargs[_TOOL_CALL_EXTRAS] = extras
        return result

    def _get_request_payload(
        self, input_: LanguageModelInput, *, stop: list[str] | None = None, **kwargs: object
    ) -> dict[str, Any]:
        payload = super()._get_request_payload(input_, stop=stop, **kwargs)
        extras: dict[str | None, dict[str, Any]] = {}
        for message in self._convert_input(input_).to_messages():
            extras |= message.additional_kwargs.get(_TOOL_CALL_EXTRAS, {})
        for message in payload.get("messages", []):
            for call in message.get("tool_calls") or []:
                call.update(extras.get(call.get("id"), {}))
        return payload


def _build_generic(settings: Settings) -> BaseChatModel:
    # No temperature: some reasoning models reject any value but their default.
    # No client retries: a backoff inside LLM_TIMEOUT_SECONDS would turn a 429 or 5xx into a timeout.
    # No client timeout: LLM_TIMEOUT_SECONDS fires long before the client's own (10 min, 5 s to
    # connect), so `timeout_errors` only matters once that setting is raised past the client's.
    return _CompatibleChatModel(
        model=settings.llm_model,
        api_key=settings.llm_api_key or _NO_API_KEY,
        base_url=str(settings.llm_base_url),
        max_retries=0,
        # Explicit, or the client picks the API by the model's name.
        use_responses_api=settings.llm_api == "responses",
        extra_body=settings.llm_extra_body,
    )


def _bind_generic(
    settings: Settings, llm: BaseChatModel, tools: Sequence[StructuredTool], response_schema: dict[str, Any]
) -> _BoundModel:
    if settings.llm_response_format == "none":
        return llm.bind_tools(tools)
    # Not strict: strict mode wants every field required and no free-form object, which
    # context.parameters and context.qualifiers are. The answer is validated afterwards either way.
    response_format: dict[str, Any] = {"type": settings.llm_response_format}
    if settings.llm_response_format == "json_schema":
        response_format["json_schema"] = {
            "name": _RESPONSE_FORMAT_NAME,
            "schema": response_schema,
            "strict": False,
        }
    if settings.llm_api == "responses":
        # Bound separately: bind_tools rewrites a response format it is given.
        return llm.bind_tools(tools, strict=False).bind(response_format=response_format)
    # In the body, not as an argument: next to that one the client refuses tools that aren't
    # `strict`, a flag not every endpoint knows. Binding replaces the model's own extra_body.
    return llm.bind_tools(tools, extra_body={**(settings.llm_extra_body or {}), "response_format": response_format})


_ADAPTERS: dict[LlmAdapter, _Adapter] = {
    "gemini": _Adapter(build=_build_gemini, bind=_bind_gemini),
    "generic": _Adapter(
        build=_build_generic,
        bind=_bind_generic,
        timeout_errors=(APITimeoutError,),
        # Also what the client raises for a body that isn't a completion, quoting that body.
        redacted_errors=(OpenAIError, ValueError, TypeError, LookupError),
    ),
}


def build_chat_model(settings: Settings) -> BaseChatModel:
    """Build the configured chat model."""
    return _ADAPTERS[settings.llm_adapter].build(settings)


def bind_structured_output(
    settings: Settings, llm: BaseChatModel, tools: Sequence[StructuredTool], response_schema: dict[str, Any]
) -> _BoundModel:
    """Bind the tools and the JSON schema the final answer must follow, the way the provider expects them."""
    return _ADAPTERS[settings.llm_adapter].bind(settings, llm, tools, response_schema)


def is_timeout(settings: Settings, exc: BaseException) -> bool:
    """Whether `exc` is the configured provider's own client giving up on a call that took too long."""
    return isinstance(exc, _ADAPTERS[settings.llm_adapter].timeout_errors)


def without_provider_text(settings: Settings, exc: Exception) -> Exception:
    """`exc` itself, or an LlmProviderError in its place when the provider's error text can't be shown to a caller."""
    if not isinstance(exc, _ADAPTERS[settings.llm_adapter].redacted_errors):
        return exc
    status = getattr(exc, "status_code", None)
    detail = f"{type(exc).__name__} (status {status})" if isinstance(status, int) else type(exc).__name__
    return LlmProviderError(f"{settings.llm_provider} call failed: {detail}")
