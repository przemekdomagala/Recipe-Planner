"""Tests for the Ollama client, against a mocked HTTP transport."""

import json
from collections.abc import Callable
from typing import NoReturn

import httpx
import pytest
from app.clients.ollama import OllamaClient
from app.core.config import Settings
from app.core.exceptions import (
    LLMAuthError,
    LLMModelNotFoundError,
    LLMQuotaError,
    LLMResponseError,
    LLMUnavailableError,
)
from app.services.llm import ChatMessage

Handler = Callable[[httpx.Request], httpx.Response]


def make_client(handler: Handler, *, dim: int = 3, batch_size: int = 32) -> OllamaClient:
    """Create a client for a fake Ollama Cloud with an API key and nomic-style prefixes.

    Args:
        handler: Answers the client's requests.
        dim: Expected embedding size.
        batch_size: Maximum texts per embed request.

    Returns:
        The client.
    """
    return OllamaClient(
        base_url="https://ollama.test/",
        api_key="secret",
        chat_model="gemma4:31b",
        embedding_model="nomic-embed-text",
        embedding_dim=dim,
        query_prefix="search_query: ",
        document_prefix="search_document: ",
        batch_size=batch_size,
        max_tokens=200,
        transport=httpx.MockTransport(handler),
    )


async def test_chat_sends_auth_and_returns_content() -> None:
    """Chat posts a non-streaming request with the bearer key and returns the reply."""
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        """Record the request and answer like Ollama.

        Args:
            request: The request the client sent.

        Returns:
            The fake server's response.
        """
        seen.append(request)
        return httpx.Response(200, json={"message": {"role": "assistant", "content": " Hi! "}})

    async with make_client(handler) as client:
        reply = await client.chat([ChatMessage("user", "Hello")])

    assert reply == "Hi!"
    request = seen[0]
    assert request.url.path == "/api/chat"
    assert request.headers["Authorization"] == "Bearer secret"
    body = json.loads(request.content)
    assert body["model"] == "gemma4:31b"
    assert body["stream"] is False
    assert body["think"] is False
    assert body["options"]["num_predict"] == 200
    assert body["messages"] == [{"role": "user", "content": "Hello"}]


async def test_chat_sends_json_schema_and_token_override() -> None:
    """Structured output goes out as Ollama's `format`; `max_tokens` overrides the default."""
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        """Record the request and answer with JSON.

        Args:
            request: The request the client sent.

        Returns:
            The fake server's response.
        """
        seen.append(request)
        return httpx.Response(200, json={"message": {"content": '{"ok": true}'}})

    schema = {"type": "object", "properties": {"ok": {"type": "boolean"}}}
    async with make_client(handler) as client:
        reply = await client.chat([ChatMessage("user", "x")], json_schema=schema, max_tokens=900)

    assert reply == '{"ok": true}'
    body = json.loads(seen[0].content)
    assert body["format"] == schema
    assert body["options"]["num_predict"] == 900


async def test_chat_without_schema_sends_no_format() -> None:
    """Plain chat leaves `format` out, so the model answers in free text."""
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        """Record the request.

        Args:
            request: The request the client sent.

        Returns:
            The fake server's response.
        """
        seen.append(request)
        return httpx.Response(200, json={"message": {"content": "ok"}})

    async with make_client(handler) as client:
        await client.chat([ChatMessage("user", "x")])

    assert "format" not in json.loads(seen[0].content)


async def test_no_auth_header_without_key() -> None:
    """A local server (no key) gets no Authorization header."""
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        """Record the request.

        Args:
            request: The request the client sent.

        Returns:
            The fake server's response.
        """
        seen.append(request)
        return httpx.Response(200, json={"message": {"content": "ok"}})

    client = OllamaClient(
        base_url="http://localhost:11434",
        chat_model="m",
        embedding_model="e",
        embedding_dim=3,
        transport=httpx.MockTransport(handler),
    )
    async with client:
        await client.chat([ChatMessage("user", "x")])

    assert "Authorization" not in seen[0].headers


async def test_embed_documents_batches_and_prefixes() -> None:
    """Documents are prefixed and sent in batches; vectors come back in order."""
    batches: list[list[str]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        """Return one vector per input, encoding the global index.

        Args:
            request: The request the client sent.

        Returns:
            The fake server's response.
        """
        inputs = json.loads(request.content)["input"]
        offset = sum(len(b) for b in batches)
        batches.append(inputs)
        return httpx.Response(
            200, json={"embeddings": [[float(offset + i), 0.0, 0.0] for i in range(len(inputs))]}
        )

    async with make_client(handler, batch_size=2) as client:
        vectors = await client.embed_documents(["a", "b", "c"])
        query = await client.embed_query("q")

    assert batches == [
        ["search_document: a", "search_document: b"],
        ["search_document: c"],
        ["search_query: q"],
    ]
    assert [v[0] for v in vectors] == [0.0, 1.0, 2.0]
    assert query == [3.0, 0.0, 0.0]


async def test_embedding_dimension_mismatch_is_rejected() -> None:
    """Vectors that don't match EMBEDDING_DIM raise instead of corrupting the index."""
    handler: Handler = lambda request: httpx.Response(200, json={"embeddings": [[1.0, 2.0]]})  # noqa: E731

    async with make_client(handler, dim=3) as client:
        with pytest.raises(LLMResponseError, match="2-dim"):
            await client.embed_query("q")


@pytest.mark.parametrize(
    ("response", "error"),
    [
        (httpx.Response(401, json={"error": "unauthorized"}), LLMAuthError),
        (httpx.Response(402, json={"error": "Add usage credits"}), LLMQuotaError),
        (httpx.Response(429, json={"error": "rate limited"}), LLMQuotaError),
        (
            httpx.Response(404, json={"error": "model 'gemma4:31b' not found"}),
            LLMModelNotFoundError,
        ),
        (httpx.Response(500, json={"error": "boom"}), LLMResponseError),
        (httpx.Response(500, text="plain text failure"), LLMResponseError),
        (httpx.Response(200, json={"unexpected": True}), LLMResponseError),
        (httpx.Response(200, json={"message": {"content": 42}}), LLMResponseError),
        (httpx.Response(200, json=["not", "an", "object"]), LLMResponseError),
        (httpx.Response(200, text="not json"), LLMResponseError),
    ],
)
async def test_http_errors_map_to_domain_errors(
    response: httpx.Response, error: type[Exception]
) -> None:
    """Ollama's error responses become specific `LLMError` subclasses.

    Args:
        response: The HTTP response Ollama sends.
        error: Expected exception type.
    """
    async with make_client(lambda request: response) as client:
        with pytest.raises(error):
            await client.chat([ChatMessage("user", "x")])


async def test_connection_failure_is_unavailable() -> None:
    """Network errors become `LLMUnavailableError`."""

    def handler(request: httpx.Request) -> httpx.Response:
        """Simulate a refused connection.

        Args:
            request: The request the client sent.

        Returns:
            The fake server's response.
        """
        raise httpx.ConnectError("refused", request=request)

    async with make_client(handler) as client:
        with pytest.raises(LLMUnavailableError):
            await client.chat([ChatMessage("user", "x")])


def test_embedding_settings_fall_back_to_chat_server() -> None:
    """Embeddings reuse the chat server and key unless configured separately."""
    shared = Settings(
        _env_file=None,
        ollama_base_url="https://ollama.com",
        ollama_api_key="k",
        embedding_base_url=None,
        embedding_api_key=None,
    )
    separate = Settings(
        _env_file=None,
        ollama_base_url="https://ollama.com",
        ollama_api_key="k",
        embedding_base_url="http://localhost:11434",
        embedding_api_key=None,
    )

    assert shared.embedding_server_url == "https://ollama.com"
    assert shared.embedding_server_key is not None
    assert shared.embedding_server_key.get_secret_value() == "k"
    assert separate.embedding_server_url == "http://localhost:11434"
    assert separate.embedding_server_key is None  # the cloud key never leaks elsewhere


def test_blank_settings_count_as_unset() -> None:
    """Empty env values (as Compose passes them) don't disable the fallbacks."""
    config = Settings(
        _env_file=None, ollama_api_key="k", embedding_base_url="", embedding_api_key=" "
    )

    assert config.embedding_server_url == config.ollama_base_url
    assert config.embedding_server_key is not None
    assert config.embedding_server_key.get_secret_value() == "k"


async def test_timeout_is_unavailable() -> None:
    """A timed-out request becomes `LLMUnavailableError`."""

    def handler(request: httpx.Request) -> NoReturn:
        """Simulate a server that doesn't answer in time.

        Args:
            request: The request the client sent.

        Raises:
            httpx.ReadTimeout: Always.
        """
        raise httpx.ReadTimeout("slow", request=request)

    async with make_client(handler) as client:
        with pytest.raises(LLMUnavailableError, match="timed out"):
            await client.chat([ChatMessage("user", "x")])


async def test_embedding_count_mismatch_is_rejected() -> None:
    """A reply with fewer vectors than inputs is an `LLMResponseError`; no input, no call."""
    calls: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        """Return a single vector whatever was sent.

        Args:
            request: The request the client sent.

        Returns:
            The fake server's response.
        """
        calls.append(request)
        return httpx.Response(200, json={"embeddings": [[0.0, 0.0, 0.0]]})

    async with make_client(handler, dim=3) as client:
        assert await client.embed_documents([]) == []
        assert calls == []
        with pytest.raises(LLMResponseError, match="number of embeddings"):
            await client.embed_documents(["a", "b"])


async def test_status_of_an_unreachable_server() -> None:
    """`status` reports an unreachable server instead of raising."""
    async with make_client(lambda request: httpx.Response(503)) as client:
        status = await client.status()

    assert status.reachable is False
    assert status.chat_model_available is False
