import asyncio
import json

import httpx2
import pytest
from langchain_core.tools import StructuredTool
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_openai import ChatOpenAI
from openai import APITimeoutError, OpenAIError, RateLimitError

from indykite.intent_agent import llm
from indykite.intent_agent.config import Settings

_OPENAI_REQUEST = httpx2.Request("POST", "https://api.openai.com/v1/chat/completions")
_OPENAI_TIMEOUT = APITimeoutError(request=_OPENAI_REQUEST)
_OPENAI_RATE_LIMIT = RateLimitError("slow down", response=httpx2.Response(429, request=_OPENAI_REQUEST), body=None)


def _settings_for(adapter, baseline_env, monkeypatch, **env):
    """Settings whose calls go through `adapter`, with `env` on top."""
    baseline_env()
    generic = {"LLM_PROVIDER": "acme", "LLM_BASE_URL": "https://llm.acme.example/v1", "LLM_MODEL": "acme-1"}
    for name, value in {**(generic if adapter == "generic" else {}), **env}.items():
        monkeypatch.setenv(name, value)
    return Settings(_env_file=None)


def test_build_chat_model_builds_the_configured_gemini_model(baseline_env, monkeypatch):
    baseline_env()
    monkeypatch.setenv("GEMINI_MODEL", "gemini-3.1-flash-lite")

    model = llm.build_chat_model(Settings(_env_file=None))

    assert isinstance(model, ChatGoogleGenerativeAI)
    assert model.model.removeprefix("models/") == "gemini-3.1-flash-lite"
    assert model.temperature == 0
    assert model.google_api_key.get_secret_value() == "test-key"


def test_gemini_binding_asks_for_json_following_the_response_schema(mocker, baseline_env, monkeypatch):
    chat_model = mocker.Mock()
    tools = [mocker.Mock()]
    response_schema = {"type": "object"}

    bound = llm.bind_structured_output(
        _settings_for("gemini", baseline_env, monkeypatch), chat_model, tools, response_schema
    )

    assert bound is chat_model.bind_tools.return_value
    chat_model.bind_tools.assert_called_once_with(
        tools, response_mime_type="application/json", response_schema=response_schema
    )


@pytest.mark.parametrize(
    ("adapter", "exc", "expected"),
    [
        pytest.param("generic", _OPENAI_RATE_LIMIT, False, id="generic-other-error"),
        pytest.param("gemini", _OPENAI_TIMEOUT, False, id="another-providers-timeout"),
        pytest.param("generic", _OPENAI_TIMEOUT, True, id="generic-client-timeout"),
    ],
)
def test_is_timeout_recognises_only_the_providers_own_timeout_error(baseline_env, monkeypatch, adapter, exc, expected):
    assert llm.is_timeout(_settings_for(adapter, baseline_env, monkeypatch), exc) is expected


@pytest.mark.parametrize(
    ("exc", "detail"),
    [
        pytest.param(_OPENAI_RATE_LIMIT, "RateLimitError (status 429)", id="error-status"),
        pytest.param(_OPENAI_TIMEOUT, "APITimeoutError", id="no-response"),
        pytest.param(ValueError("got str: <html>secret</html>"), "ValueError", id="body-that-is-no-completion"),
    ],
)
def test_without_provider_text_names_the_configured_provider_of_a_generic_endpoint(
    baseline_env, monkeypatch, exc, detail
):
    safe = llm.without_provider_text(_settings_for("generic", baseline_env, monkeypatch), exc)

    assert str(safe) == f"acme call failed: {detail}"


@pytest.mark.parametrize(
    ("adapter", "exc"),
    [
        pytest.param("gemini", _OPENAI_RATE_LIMIT, id="gemini-is-left-as-it-is"),
        pytest.param("generic", TimeoutError(), id="our-own-timeout"),
    ],
)
def test_without_provider_text_returns_any_other_error_unchanged(baseline_env, monkeypatch, adapter, exc):
    assert llm.without_provider_text(_settings_for(adapter, baseline_env, monkeypatch), exc) is exc


def test_build_chat_model_builds_a_generic_endpoints_model(baseline_env, monkeypatch):
    """With no LLM_API_KEY, the key of another provider in the environment is not sent instead."""
    env = {"OPENAI_API_KEY": "openai-test-key", "LLM_EXTRA_BODY": '{"temperature": 0}'}

    model = llm.build_chat_model(_settings_for("generic", baseline_env, monkeypatch, **env))

    assert isinstance(model, ChatOpenAI)
    # Unset, so a reasoning model that only takes its default temperature isn't sent one.
    assert model.temperature is None
    assert (model.model_name, model.openai_api_base) == ("acme-1", "https://llm.acme.example/v1")
    assert model.openai_api_key.get_secret_value() == "unset"
    assert model.extra_body == {"temperature": 0}
    assert model.max_retries == 0
    assert model.use_responses_api is False


_CHAT_JSON_SCHEMA = {
    "type": "json_schema",
    "json_schema": {"name": "intent_extraction", "schema": {"type": "object"}, "strict": False},
}
_RESPONSES_JSON_SCHEMA = {
    "type": "json_schema",
    "name": "intent_extraction",
    "schema": {"type": "object"},
    "strict": False,
}


@pytest.mark.parametrize(
    ("env", "expected"),
    [
        pytest.param(
            {"LLM_API": "chat_completions", "LLM_RESPONSE_FORMAT": "json_schema"},
            _CHAT_JSON_SCHEMA,
            id="chat-json-schema",
        ),
        pytest.param(
            {"LLM_API": "chat_completions", "LLM_RESPONSE_FORMAT": "json_object"},
            {"type": "json_object"},
            id="chat-json-object",
        ),
        pytest.param({"LLM_API": "chat_completions", "LLM_RESPONSE_FORMAT": "none"}, None, id="chat-none"),
        pytest.param(
            {"LLM_API": "responses", "LLM_RESPONSE_FORMAT": "json_schema"},
            _RESPONSES_JSON_SCHEMA,
            id="responses-json-schema",
        ),
        pytest.param(
            {"LLM_API": "responses", "LLM_RESPONSE_FORMAT": "json_object"},
            {"type": "json_object"},
            id="responses-json-object",
        ),
        pytest.param({"LLM_API": "responses", "LLM_RESPONSE_FORMAT": "none"}, None, id="responses-none"),
    ],
)
def test_generic_request_body_follows_the_llm_settings(mocker, baseline_env, monkeypatch, env, expected):
    """The body the real client sends: the tools, the extra parameters and the format where that API wants it."""
    settings = _settings_for("generic", baseline_env, monkeypatch, LLM_EXTRA_BODY='{"temperature": 0}', **env)
    requests = []

    async def rejected(_transport, request):
        requests.append(request)
        return httpx2.Response(400, json={"error": {"message": "no"}}, request=request)

    mocker.patch.object(httpx2.AsyncHTTPTransport, "handle_async_request", rejected)
    tool = StructuredTool.from_function(lambda name: name, name="activate_skill", description="Load a skill.")
    bound = llm.bind_structured_output(settings, llm.build_chat_model(settings), [tool], {"type": "object"})

    with pytest.raises(OpenAIError):
        asyncio.run(bound.ainvoke("hello"))

    (request,) = requests
    body = json.loads(request.content)
    sent = body.get("text", {}).get("format") if env["LLM_API"] == "responses" else body.get("response_format")
    assert sent == expected
    assert body["temperature"] == 0
    (sent_tool,) = body["tools"]
    assert sent_tool.get("function", sent_tool)["name"] == "activate_skill"
