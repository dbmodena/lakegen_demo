import json
from types import SimpleNamespace

import httpx
import pytest

from pneuma_engine.indexing import EMBEDDING_NON_FINITE_FALLBACK_PREFIX, _embed
from pneuma_engine.oci_client import (
    OCICompatOpenAI,
    OCISettings,
    _Chat,
    _Embeddings,
    chat_endpoint_options,
)


class _FakeChatEndpoint:
    """An OpenAI-compatible client that records requests and replays answers."""

    def __init__(self, *answers):
        self.answers = list(answers)
        self.requests = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **request):
        self.requests.append(json.loads(json.dumps(request)))
        text = self.answers.pop(0)
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=text))])


def _endpoint_chat_client(endpoint, **settings):
    # Built without __init__: no OCI config is needed to exercise the chat path.
    client = object.__new__(OCICompatOpenAI)
    client._oci_settings = OCISettings(
        chat_base_url="http://127.0.0.1:11434/v1", retry_initial_delay=0, **settings
    )
    client._chat_client = endpoint
    client._oci_client = None
    return client


def test_pneuma_chat_on_an_openai_endpoint_keeps_the_oci_contract():
    """Judge requests reach the local model with the settings OCI would get."""
    endpoint = _FakeChatEndpoint('{"relevant": true, "reason": "r"}')
    client = _endpoint_chat_client(endpoint)
    schema = {"type": "object", "properties": {"relevant": {"type": "boolean"}}}

    text = client.chat_completion(
        [{"role": "system", "content": "judge"}, {"role": "user", "content": "doc"}],
        model="gpt-4o-mini",
        max_tokens=200,
        temperature=0.0,
        top_p=1.0,
        seed=7,
        json_schema=schema,
        json_schema_name="verdict",
    )

    assert text == '{"relevant": true, "reason": "r"}'
    [request] = endpoint.requests
    # Pneuma's OpenAI default name never reaches the endpoint.
    assert request["model"] == "gpt-oss:20b"
    assert request["max_tokens"] == 1024  # the OCI floor, as for OCI
    assert request["reasoning_effort"] == "low" and request["seed"] == 7
    assert request["response_format"] == {
        "type": "json_schema",
        "json_schema": {"name": "verdict", "schema": schema, "strict": True},
    }


def test_pneuma_narration_through_openai_client_surface_uses_the_endpoint():
    """Pneuma's summarizer calls chat.completions.create on the client it holds."""
    endpoint = _FakeChatEndpoint("", "The borough of the incident.")
    client = _endpoint_chat_client(endpoint, chat_model="local-model")
    client.chat = _Chat(client)
    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": "Describe the boro column."}],
        max_tokens=400,
    )

    assert response.choices[0].message.content == "The borough of the incident."
    first, second = endpoint.requests
    assert first["model"] == second["model"] == "local-model"
    # An empty answer is retried with twice the budget and a plain-text nudge.
    assert second["max_tokens"] == 2 * first["max_tokens"]
    assert second["messages"][-1]["content"].endswith(
        "Return the requested brief answer as plain text."
    )
    assert "response_format" not in first


class _FakeOllama:
    """Ollama's /api/embed: records requests, answers NaN for marked texts, fails on cue."""

    def __init__(self, *, failures=0):
        self.requests = []
        self.failures = failures

    def handler(self, request):
        body = json.loads(request.content)
        self.requests.append((request.url.path, body))
        if self.failures:
            self.failures -= 1
            return httpx.Response(503, text="server busy")
        if any("NAN" in text for text in body["input"] if not text.startswith("Represent")):
            return httpx.Response(
                500, json={"error": "failed to encode response: json: unsupported value: NaN"}
            )
        return httpx.Response(
            200, json={"embeddings": [[float(len(text)), 1.0] for text in body["input"]]}
        )


def _embedding_client(ollama, **settings):
    # Built without __init__: no OCI config is needed to exercise the embedding path.
    client = object.__new__(OCICompatOpenAI)
    client._oci_settings = OCISettings(
        ollama_embedding_url="http://ollama", retry_initial_delay=0, **settings
    )
    client._oci_client = None
    client._embedding_client = httpx.Client(
        base_url="http://ollama", transport=httpx.MockTransport(ollama.handler)
    )
    client.embeddings = _Embeddings(client)
    return client


def test_embeddings_go_to_ollama_with_the_model_and_the_texts_only():
    """No OCI call and no Ollama options: another option set would reload a shared model."""
    ollama = _FakeOllama()
    client = _embedding_client(ollama, ollama_embedding_model="bge-m3")

    vectors = client.create_embeddings(["abc", "de"], input_type="SEARCH_QUERY")

    assert vectors == [[3.0, 1.0], [2.0, 1.0]]
    assert ollama.requests == [("/api/embed", {"model": "bge-m3", "input": ["abc", "de"]})]


def test_ollama_nan_is_not_retried_and_indexing_recovers_it_with_the_prefix():
    """The NaN answer repeats, so it goes straight to the indexing's prefixed fallback."""
    ollama = _FakeOllama()
    client = _embedding_client(ollama)

    vectors = _embed(client, ["ok", "NAN row"], "text-embedding-3-small")

    assert vectors[0] == [2.0, 1.0]
    assert vectors[1] == [float(len(EMBEDDING_NON_FINITE_FALLBACK_PREFIX + "NAN row")), 1.0]
    sent = [body["input"] for _path, body in ollama.requests]
    # the batch, then each half once (no retry of the NaN), then the prefixed text
    assert sent == [
        ["ok", "NAN row"],
        ["ok"],
        ["NAN row"],
        [EMBEDDING_NON_FINITE_FALLBACK_PREFIX + "NAN row"],
    ]


def test_an_ollama_server_error_is_retried():
    ollama = _FakeOllama(failures=2)
    client = _embedding_client(ollama)

    assert client.create_embeddings(["abc"]) == [[3.0, 1.0]]
    assert len(ollama.requests) == 3


def test_chat_endpoint_extra_body_reaches_every_request():
    """A dedicated Qwen endpoint gets its thinking switch on each judge request."""
    endpoint = _FakeChatEndpoint('{"relevant": false}')
    extra = {"chat_template_kwargs": {"enable_thinking": False}}
    client = _endpoint_chat_client(endpoint, chat_extra_body=extra)

    client.chat_completion(
        [{"role": "user", "content": "doc"}],
        model=None,
        max_tokens=64,
        temperature=0.0,
        top_p=1.0,
        seed=None,
    )

    assert endpoint.requests[0]["extra_body"] == extra


def test_chat_endpoint_key_comes_from_the_named_variable(monkeypatch):
    monkeypatch.setenv("SOME_ENDPOINT_KEY", "sk-test")
    args = SimpleNamespace(
        chat_api_key_env="SOME_ENDPOINT_KEY",
        chat_extra_body='{"chat_template_kwargs": {"enable_thinking": false}}',
    )

    assert chat_endpoint_options(args) == {
        "chat_api_key": "sk-test",
        "chat_extra_body": {"chat_template_kwargs": {"enable_thinking": False}},
    }
    assert chat_endpoint_options(SimpleNamespace(chat_api_key_env=None, chat_extra_body=None)) == {}


def test_chat_endpoint_options_refuse_a_missing_key_or_a_non_object_body(monkeypatch):
    monkeypatch.delenv("ABSENT_KEY", raising=False)
    with pytest.raises(ValueError, match="ABSENT_KEY is not set"):
        chat_endpoint_options(SimpleNamespace(chat_api_key_env="ABSENT_KEY", chat_extra_body=None))
    with pytest.raises(ValueError, match="JSON object"):
        chat_endpoint_options(SimpleNamespace(chat_api_key_env=None, chat_extra_body="[1]"))
