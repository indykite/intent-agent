"""The LLM provider seam: what differs per provider - building the chat model, binding a
request's tools and structured-output schema to it, and which of its errors are timeouts.
A new provider is one `_PROVIDERS` entry.
"""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, ToolMessage
from langchain_core.runnables import Runnable, RunnableLambda
from langchain_core.tools import StructuredTool
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_ollama import ChatOllama
from langchain_openai import ChatOpenAI
from ollama import ResponseError as OllamaResponseError
from openai import APITimeoutError, OpenAIError

from indykite.intent_agent.config import OPENAI_RESPONSE_FORMAT_NAME, LlmProvider, Settings
from indykite.intent_agent.errors import LlmProviderError

type _BoundModel = Runnable[Any, BaseMessage]

# The tool agent.py builds to deliver a skill's instructions and the data schema.
_SKILL_ACTIVATION_TOOL = "activate_skill"


@dataclass(frozen=True)
class _Provider:
    """How one provider's chat model is built and bound, and the errors its client raises for a timeout."""

    build: Callable[[Settings], BaseChatModel]
    bind: Callable[[BaseChatModel, Sequence[StructuredTool], dict[str, Any]], _BoundModel]
    timeout_errors: tuple[type[Exception], ...] = ()
    # Errors whose message must not leave the service: OpenAI's quotes part of the API key,
    # Ollama's is whatever its server answered.
    redacted_errors: tuple[type[Exception], ...] = ()


def _build_gemini(settings: Settings) -> BaseChatModel:
    return ChatGoogleGenerativeAI(model=settings.gemini_model, api_key=settings.gemini_api_key, temperature=0)


def _bind_gemini(llm: BaseChatModel, tools: Sequence[StructuredTool], response_schema: dict[str, Any]) -> _BoundModel:
    return llm.bind_tools(tools, response_mime_type="application/json", response_schema=response_schema)


def _build_openai(settings: Settings) -> BaseChatModel:
    # No temperature: OpenAI's reasoning models reject any value but their default.
    # No client retries: a backoff inside LLM_TIMEOUT_SECONDS would turn a 429 or 5xx into a timeout.
    # No client timeout: LLM_TIMEOUT_SECONDS fires long before the client's own (10 min, 5 s to
    # connect), so `timeout_errors` only matters once that setting is raised past the client's.
    return ChatOpenAI(
        model=settings.openai_model,
        api_key=settings.openai_api_key,
        base_url=str(settings.openai_base_url) if settings.openai_base_url else None,
        max_retries=0,
    )


def _bind_openai(llm: BaseChatModel, tools: Sequence[StructuredTool], response_schema: dict[str, Any]) -> _BoundModel:
    # The answer is not strict: strict mode wants every field required and no free-form object,
    # which context.parameters and context.qualifiers are. It is validated afterwards either way.
    # The tools are: the Chat Completions API refuses a response format next to a non-strict tool.
    response_format = {"name": OPENAI_RESPONSE_FORMAT_NAME, "schema": response_schema, "strict": False}
    return llm.bind_tools(tools, strict=True, response_format=response_format)


class _ChatOllamaNamingToolResults(ChatOllama):
    """ChatOllama that names each tool result after the tool call it answers.

    Ollama identifies a tool result by `tool_name`; langchain-ollama sends only `tool_call_id`, which
    the ollama client drops, and a model whose template needs one or the other (muse-glimmer) then
    fails the call with a 500.
    """

    def _convert_messages_to_ollama_messages(self, messages: list[BaseMessage]) -> Sequence[Any]:
        converted = super()._convert_messages_to_ollama_messages(messages)
        names = {
            call["id"]: call["name"]
            for message in messages
            if isinstance(message, AIMessage)
            for call in message.tool_calls
        }
        for message in converted:
            if message.get("role") == "tool" and message.get("tool_call_id") in names:
                message["tool_name"] = names[message["tool_call_id"]]
        return converted


# OLLAMA_THINK's on/off values as the booleans Ollama expects; a level is sent as it is.
_OLLAMA_THINK: dict[str | None, bool] = {"false": False, "true": True}


def _build_ollama(settings: Settings) -> BaseChatModel:
    # The server is not contacted until the first call: the model isn't validated at startup.
    # No client timeout or retries: LLM_TIMEOUT_SECONDS bounds the call (its 3 s default is far
    # too short for a local model, so it has to be raised).
    return _ChatOllamaNamingToolResults(
        model=settings.ollama_model,
        base_url=str(settings.ollama_base_url) if settings.ollama_base_url else None,
        num_ctx=settings.ollama_num_ctx,
        reasoning=_OLLAMA_THINK.get(settings.ollama_think, settings.ollama_think),
        temperature=0,
    )


def _skill_delivered(messages: Sequence[BaseMessage]) -> bool:
    """Whether a call to the skill activation tool has been answered in `messages`."""
    activations = {
        call["id"]
        for message in messages
        if isinstance(message, AIMessage)
        for call in message.tool_calls
        if call["name"] == _SKILL_ACTIVATION_TOOL
    }
    return any(isinstance(message, ToolMessage) and message.tool_call_id in activations for message in messages)


def _bind_ollama(llm: BaseChatModel, tools: Sequence[StructuredTool], response_schema: dict[str, Any]) -> _BoundModel:
    # Ollama applies a response format from the first token, which leaves the model no way to emit a
    # tool call: bound from the start, the skill would never be activated. So the schema is bound
    # only once the skill has been delivered, or when the model declines to call a tool - every
    # final answer is then schema-shaped, as with Gemini, whatever the model does before.
    can_call_tools = llm.bind_tools(tools)
    answers_in_schema = llm.bind_tools(tools, format=response_schema)

    async def route(messages: list[BaseMessage]) -> BaseMessage:
        if not _skill_delivered(messages):
            response = await can_call_tools.ainvoke(messages)
            if getattr(response, "tool_calls", None):
                return response
        return await answers_in_schema.ainvoke(messages)

    return RunnableLambda(route)


_PROVIDERS: dict[LlmProvider, _Provider] = {
    "gemini": _Provider(build=_build_gemini, bind=_bind_gemini),
    "openai": _Provider(
        build=_build_openai, bind=_bind_openai, timeout_errors=(APITimeoutError,), redacted_errors=(OpenAIError,)
    ),
    "ollama": _Provider(build=_build_ollama, bind=_bind_ollama, redacted_errors=(OllamaResponseError,)),
}


def build_chat_model(settings: Settings) -> BaseChatModel:
    """Build the chat model of the configured LLM_PROVIDER."""
    return _PROVIDERS[settings.llm_provider].build(settings)


def bind_structured_output(
    provider: LlmProvider, llm: BaseChatModel, tools: Sequence[StructuredTool], response_schema: dict[str, Any]
) -> _BoundModel:
    """Bind the tools and the JSON schema the final answer must follow, the way `provider` expects them."""
    return _PROVIDERS[provider].bind(llm, tools, response_schema)


def is_timeout(provider: LlmProvider, exc: BaseException) -> bool:
    """Whether `exc` is `provider`'s own client giving up on a call that took too long."""
    return isinstance(exc, _PROVIDERS[provider].timeout_errors)


def without_provider_text(provider: LlmProvider, exc: Exception) -> Exception:
    """`exc` itself, or an LlmProviderError in its place when `provider`'s error text can't be shown to a caller."""
    if not isinstance(exc, _PROVIDERS[provider].redacted_errors):
        return exc
    status = getattr(exc, "status_code", None)
    detail = f"{type(exc).__name__} (status {status})" if isinstance(status, int) else type(exc).__name__
    return LlmProviderError(f"{provider} call failed: {detail}")
