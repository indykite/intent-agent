import asyncio

import httpx
import httpx2
import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_ollama import ChatOllama
from langchain_openai import ChatOpenAI
from ollama import Message as OllamaMessage
from ollama import ResponseError as OllamaResponseError
from openai import APITimeoutError, RateLimitError

from indykite.intent_agent import llm
from indykite.intent_agent.agent import IntentAgent
from indykite.intent_agent.config import Settings
from indykite.intent_agent.errors import LlmProviderError

_OPENAI_REQUEST = httpx2.Request("POST", "https://api.openai.com/v1/chat/completions")
_OPENAI_TIMEOUT = APITimeoutError(request=_OPENAI_REQUEST)
_OPENAI_RATE_LIMIT = RateLimitError("slow down", response=httpx2.Response(429, request=_OPENAI_REQUEST), body=None)


def _openai_settings(baseline_env, monkeypatch, **env):
    baseline_env()
    for name, value in {"LLM_PROVIDER": "openai", "OPENAI_API_KEY": "openai-test-key", **env}.items():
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


def test_gemini_binding_asks_for_json_following_the_response_schema(mocker):
    chat_model = mocker.Mock()
    tools = [mocker.Mock()]
    response_schema = {"type": "object"}

    bound = llm.bind_structured_output("gemini", chat_model, tools, response_schema)

    assert bound is chat_model.bind_tools.return_value
    chat_model.bind_tools.assert_called_once_with(
        tools, response_mime_type="application/json", response_schema=response_schema
    )


@pytest.mark.parametrize(
    ("base_url", "expected"),
    [
        pytest.param(None, None, id="openai-itself"),
        pytest.param("https://llm-proxy.example.com/v1", "https://llm-proxy.example.com/v1", id="compatible-endpoint"),
    ],
)
def test_build_chat_model_builds_the_configured_openai_model(baseline_env, monkeypatch, base_url, expected):
    env = {"OPENAI_MODEL": "openai-test-model", **({"OPENAI_BASE_URL": base_url} if base_url else {})}

    model = llm.build_chat_model(_openai_settings(baseline_env, monkeypatch, **env))

    assert isinstance(model, ChatOpenAI)
    assert model.model_name == "openai-test-model"
    assert model.openai_api_key.get_secret_value() == "openai-test-key"
    assert model.openai_api_base == expected
    # Unset, so a reasoning model that only takes its default temperature isn't sent one.
    assert model.temperature is None
    assert model.max_retries == 0


def test_openai_binding_asks_for_the_response_schema_without_strict_mode(mocker):
    chat_model = mocker.Mock()
    tools = [mocker.Mock()]
    response_schema = {"type": "object"}

    bound = llm.bind_structured_output("openai", chat_model, tools, response_schema)

    assert bound is chat_model.bind_tools.return_value
    chat_model.bind_tools.assert_called_once_with(
        tools, strict=True, response_format={"name": "intent_extraction", "schema": response_schema, "strict": False}
    )


@pytest.mark.parametrize(
    ("provider", "exc", "expected"),
    [
        pytest.param("openai", _OPENAI_TIMEOUT, True, id="openai-client-timeout"),
        pytest.param("openai", _OPENAI_RATE_LIMIT, False, id="openai-other-error"),
        pytest.param("gemini", _OPENAI_TIMEOUT, False, id="another-providers-timeout"),
    ],
)
def test_is_timeout_recognises_only_the_providers_own_timeout_error(provider, exc, expected):
    assert llm.is_timeout(provider, exc) is expected


def test_without_provider_text_replaces_an_openai_error_by_its_class_and_status():
    safe = llm.without_provider_text("openai", _OPENAI_RATE_LIMIT)

    assert isinstance(safe, LlmProviderError)
    assert str(safe) == "openai call failed: RateLimitError (status 429)"


def test_without_provider_text_names_only_the_class_when_there_was_no_response():
    assert str(llm.without_provider_text("openai", _OPENAI_TIMEOUT)) == "openai call failed: APITimeoutError"


@pytest.mark.parametrize(
    ("provider", "exc"),
    [
        pytest.param("openai", ValueError("not the client's"), id="not-an-openai-error"),
        pytest.param("gemini", _OPENAI_RATE_LIMIT, id="gemini-is-left-as-it-is"),
    ],
)
def test_without_provider_text_returns_any_other_error_unchanged(provider, exc):
    assert llm.without_provider_text(provider, exc) is exc


def _ollama_settings(baseline_env, monkeypatch, **env):
    baseline_env()
    monkeypatch.delenv("GEMINI_API_KEY")
    for name, value in {"LLM_PROVIDER": "ollama", "OLLAMA_MODEL": "qwen3:latest", **env}.items():
        monkeypatch.setenv(name, value)
    return Settings(_env_file=None)


@pytest.mark.parametrize(
    ("env", "base_url", "num_ctx"),
    [
        pytest.param({}, None, None, id="client-and-server-defaults"),
        pytest.param(
            {"OLLAMA_BASE_URL": "http://host.docker.internal:11434", "OLLAMA_NUM_CTX": "16384"},
            "http://host.docker.internal:11434/",
            16384,
            id="remote-server-with-a-context-window",
        ),
    ],
)
def test_build_chat_model_builds_the_configured_ollama_model(baseline_env, monkeypatch, env, base_url, num_ctx):
    model = llm.build_chat_model(_ollama_settings(baseline_env, monkeypatch, **env))

    assert isinstance(model, ChatOllama)
    assert (model.model, model.base_url, model.num_ctx, model.temperature) == ("qwen3:latest", base_url, num_ctx, 0)


@pytest.mark.parametrize(
    ("think", "reasoning"),
    [
        pytest.param(None, None, id="unset-keeps-the-model-default"),
        pytest.param("false", False, id="off"),
        pytest.param("true", True, id="on"),
        pytest.param("low", "low", id="level"),
    ],
)
def test_ollama_think_reaches_the_model_as_ollama_expects_it(baseline_env, monkeypatch, think, reasoning):
    env = {} if think is None else {"OLLAMA_THINK": think}

    model = llm.build_chat_model(_ollama_settings(baseline_env, monkeypatch, **env))

    assert model.reasoning == reasoning


def test_ollama_tool_results_reach_the_client_named_after_their_tool_call(baseline_env, monkeypatch):
    model = llm.build_chat_model(_ollama_settings(baseline_env, monkeypatch))
    messages = [
        HumanMessage("prompt"),
        AIMessage(content="", tool_calls=[{"name": "activate_skill", "args": {}, "id": "call-1"}]),
        ToolMessage(content="skill", tool_call_id="call-1"),
        ToolMessage(content="orphan", tool_call_id="call-unknown"),
    ]

    sent = [OllamaMessage.model_validate(m) for m in model._convert_messages_to_ollama_messages(messages)]

    assert [(m.role, m.tool_name) for m in sent] == [
        ("user", None),
        ("assistant", None),
        ("tool", "activate_skill"),
        ("tool", None),
    ]


def test_building_the_ollama_model_does_not_contact_the_server(baseline_env, monkeypatch, mocker):
    send = mocker.patch.object(httpx.Client, "send")

    llm.build_chat_model(_ollama_settings(baseline_env, monkeypatch))

    send.assert_not_called()


def _ollama_binding(mocker, answers):
    """The Ollama binding over a fake chat model whose two bound variants answer from `answers`.

    Returns the binding and the (can-call-tools, answers-in-schema) fakes, in that order.
    """
    can_call_tools, answers_in_schema = (mocker.Mock(ainvoke=mocker.AsyncMock(side_effect=a)) for a in answers)
    chat_model = mocker.Mock()
    chat_model.bind_tools.side_effect = lambda _tools, **kwargs: (
        answers_in_schema if "format" in kwargs else can_call_tools
    )
    bound = llm.bind_structured_output("ollama", chat_model, ["tool"], {"type": "object"})
    return bound, can_call_tools, answers_in_schema, chat_model


_CALLS_SKILL = AIMessage(content="", tool_calls=[{"name": "activate_skill", "args": {}, "id": "call-1"}])
_ANSWER = AIMessage(content='{"evaluations": []}')
_ACTIVATION = [HumanMessage("prompt"), _CALLS_SKILL, ToolMessage(content="skill", tool_call_id="call-1")]


def test_ollama_binding_binds_the_schema_only_to_its_answering_variant(mocker):
    _bound, _tools_only, _in_schema, chat_model = _ollama_binding(mocker, [[], []])

    assert chat_model.bind_tools.call_args_list == [
        mocker.call(["tool"]),
        mocker.call(["tool"], format={"type": "object"}),
    ]


def test_ollama_binding_lets_the_model_call_a_tool_before_the_skill_is_delivered(mocker):
    bound, can_call_tools, answers_in_schema, _ = _ollama_binding(mocker, [[_CALLS_SKILL], []])

    response = asyncio.run(bound.ainvoke([HumanMessage("prompt")]))

    assert response is _CALLS_SKILL
    answers_in_schema.ainvoke.assert_not_called()
    can_call_tools.ainvoke.assert_awaited_once()


def test_ollama_binding_asks_again_in_the_schema_when_the_model_calls_no_tool(mocker):
    prose = AIMessage(content="Sure, here are the documents.")
    bound, _, answers_in_schema, _ = _ollama_binding(mocker, [[prose], [_ANSWER]])

    response = asyncio.run(bound.ainvoke([HumanMessage("prompt")]))

    assert response is _ANSWER
    answers_in_schema.ainvoke.assert_awaited_once()


@pytest.mark.parametrize(
    "messages",
    [
        pytest.param(_ACTIVATION, id="skill-delivered"),
        pytest.param([*_ACTIVATION, HumanMessage("feedback")], id="after-validation-feedback"),
    ],
)
def test_ollama_binding_answers_in_the_schema_once_the_skill_is_delivered(mocker, messages):
    bound, can_call_tools, _, _ = _ollama_binding(mocker, [[], [_ANSWER]])

    assert asyncio.run(bound.ainvoke(messages)) is _ANSWER
    can_call_tools.ainvoke.assert_not_called()


def test_ollama_binding_keeps_tools_available_while_only_another_tool_has_answered(mocker):
    schema_call = AIMessage(content="", tool_calls=[{"name": "get_data_schema", "args": {}, "id": "call-0"}])
    messages = [HumanMessage("prompt"), schema_call, ToolMessage(content="schema", tool_call_id="call-0")]
    bound, can_call_tools, answers_in_schema, _ = _ollama_binding(mocker, [[_CALLS_SKILL], []])

    assert asyncio.run(bound.ainvoke(messages)) is _CALLS_SKILL
    answers_in_schema.ainvoke.assert_not_called()
    can_call_tools.ainvoke.assert_awaited_once()


def test_the_skill_the_ollama_binding_waits_for_is_the_tool_the_agent_builds(baseline_env, monkeypatch, mocker):
    agent = IntentAgent(
        _ollama_settings(baseline_env, monkeypatch),
        llm=mocker.Mock(),
        schema_client=mocker.Mock(),
        policy_client=mocker.Mock(),
    )

    tool = agent._make_activate_skill_tool({}, None)

    assert tool.name == llm._SKILL_ACTIVATION_TOOL


def test_without_provider_text_replaces_an_ollama_error_by_its_class_and_status():
    safe = llm.without_provider_text("ollama", OllamaResponseError("model 'qwen3:latest' not found", 404))

    assert isinstance(safe, LlmProviderError)
    assert str(safe) == "ollama call failed: ResponseError (status 404)"


def test_without_provider_text_leaves_ollamas_connection_error_as_it_is():
    """Ollama's client raises the builtin ConnectionError with a fixed, helpful message."""
    exc = ConnectionError("Failed to connect to Ollama.")

    assert llm.without_provider_text("ollama", exc) is exc
