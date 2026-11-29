"""Tests for the command-line tasks (`python -m app.cli`)."""

import contextlib
import json
from collections.abc import Callable

import httpx
import pytest
from app import cli
from app.clients.ollama import OllamaClient
from app.clients.themealdb import TheMealDBClient
from app.db.base import Base
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine
from sqlalchemy.pool import StaticPool

from tests.fakes import FakeChatModel, FakeEmbedder
from tests.test_themealdb import make_meal

Handler = Callable[[httpx.Request], httpx.Response]


@pytest.fixture
def embedder(monkeypatch: pytest.MonkeyPatch) -> FakeEmbedder:
    """Point the CLI at a fresh in-memory database and a fake embedding model.

    Every test runs one command, i.e. one event loop, against its own database.

    Args:
        monkeypatch: Pytest's monkeypatch fixture.

    Returns:
        The fake embedder the commands use.
    """
    engine = create_async_engine(
        "sqlite+aiosqlite:///:memory:",
        poolclass=StaticPool,
        connect_args={"check_same_thread": False},
    )

    async def init_db() -> None:
        """Create the schema on the test engine."""
        async with engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all)

    fake = FakeEmbedder()
    monkeypatch.setattr(cli, "init_db", init_db)
    monkeypatch.setattr(
        cli, "AsyncSessionLocal", async_sessionmaker(engine, expire_on_commit=False)
    )
    monkeypatch.setattr(
        OllamaClient, "for_embeddings", classmethod(lambda cls: contextlib.nullcontext(fake))
    )
    return fake


def serve_mealdb(monkeypatch: pytest.MonkeyPatch, handler: Handler) -> None:
    """Make the CLI's TheMealDB client talk to a fake server.

    Args:
        monkeypatch: Pytest's monkeypatch fixture.
        handler: Answers the client's requests.
    """
    monkeypatch.setattr(
        cli, "TheMealDBClient", lambda: TheMealDBClient(transport=httpx.MockTransport(handler))
    )


def test_ingest_mealdb_imports_and_indexes(
    monkeypatch: pytest.MonkeyPatch, embedder: FakeEmbedder, capsys: pytest.CaptureFixture[str]
) -> None:
    """`ingest-mealdb` fetches the letters, applies `--limit` and reports the counts.

    Args:
        monkeypatch: Pytest's monkeypatch fixture.
        embedder: The fake embedder the command uses.
        capsys: Pytest's output capture.
    """

    def handler(request: httpx.Request) -> httpx.Response:
        """Serve two meals for "a".

        Args:
            request: The request the client sent.

        Returns:
            The fake server's response.
        """
        return httpx.Response(200, json={"meals": [make_meal("1", "Apple Pie"), make_meal("2")]})

    serve_mealdb(monkeypatch, handler)

    assert cli.main(["ingest-mealdb", "--letters", "a", "--limit", "1"]) == 0

    out = capsys.readouterr().out
    assert "Fetched 1 recipes from TheMealDB" in out
    assert "processed 1/1" in out
    assert "Created 1, updated 0, (re)indexed 1" in out
    assert embedder.calls == 1


def test_reindex_reports_counts(embedder: FakeEmbedder, capsys: pytest.CaptureFixture[str]) -> None:
    """`reindex` on an empty knowledge base has nothing to do.

    Args:
        embedder: The fake embedder the command uses.
        capsys: Pytest's output capture.
    """
    assert cli.main(["reindex", "--force"]) == 0

    assert "(Re)indexed 0, already up to date 0" in capsys.readouterr().out
    assert embedder.calls == 0


def test_llm_status_prints_both_servers(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """`llm-status` prints the status of the chat and the embedding server.

    Args:
        monkeypatch: Pytest's monkeypatch fixture.
        capsys: Pytest's output capture.
    """

    def client(cls: type[OllamaClient]) -> OllamaClient:
        """Build a client for a fake server that has no models.

        Args:
            cls: The client class.

        Returns:
            The client.
        """
        return cls(
            base_url="http://ollama",
            chat_model="chat",
            embedding_model="embed",
            embedding_dim=3,
            transport=httpx.MockTransport(lambda request: httpx.Response(200, json={})),
        )

    monkeypatch.setattr(OllamaClient, "for_chat", classmethod(client))
    monkeypatch.setattr(OllamaClient, "for_embeddings", classmethod(client))

    assert cli.main(["llm-status"]) == 0

    out = capsys.readouterr().out
    assert out.startswith("chat: {")
    assert "embeddings: {" in out
    assert '"reachable": true' in out


def test_source_errors_exit_with_1(
    monkeypatch: pytest.MonkeyPatch, embedder: FakeEmbedder, capsys: pytest.CaptureFixture[str]
) -> None:
    """A failing recipe source is reported on stderr with exit code 1.

    Args:
        monkeypatch: Pytest's monkeypatch fixture.
        embedder: The fake embedder the command uses.
        capsys: Pytest's output capture.
    """
    serve_mealdb(monkeypatch, lambda request: httpx.Response(500))

    assert cli.main(["ingest-mealdb", "--letters", "a"]) == 1

    assert "Error: TheMealDB request for 'a' failed" in capsys.readouterr().err


def test_invent_prints_the_recipe(
    monkeypatch: pytest.MonkeyPatch, embedder: FakeEmbedder, capsys: pytest.CaptureFixture[str]
) -> None:
    """`invent` prints the model's validated recipe with its ingredients and steps.

    Args:
        monkeypatch: Pytest's monkeypatch fixture.
        embedder: The fake embedder the command uses.
        capsys: Pytest's output capture.
    """
    reply = {
        "title": "Chickpea Spinach Stew",
        "summary": "A quick stew.",
        "servings": 2,
        "ingredients": [
            {"name": "chickpeas", "quantity": 400, "unit": "g"},
            {"name": "spinach", "quantity": 200, "unit": "g"},
        ],
        "steps": ["Warm the chickpeas for 10 minutes.", "Stir in the spinach."],
        "substitutions": [{"original": "cream", "substitute": None, "reason": "dairy-free"}],
    }
    chat = FakeChatModel(json.dumps(reply))
    monkeypatch.setattr(
        OllamaClient, "for_chat", classmethod(lambda cls: contextlib.nullcontext(chat))
    )

    code = cli.main(["invent", "--ingredients", "chickpeas, spinach", "--allergen", "dairy"])

    out = capsys.readouterr().out
    assert code == 0
    assert "Chickpea Spinach Stew  [llm, model: fake-chat]" in out
    assert " * 400 g chickpeas" in out
    assert "  1. Warm the chickpeas for 10 minutes." in out
    assert "Grounded in: no reference" in out


def test_invent_exit_codes(
    monkeypatch: pytest.MonkeyPatch, embedder: FakeEmbedder, capsys: pytest.CaptureFixture[str]
) -> None:
    """An invalid request exits with 2; no usable recipe (and nothing to fall back on), 1.

    Args:
        monkeypatch: Pytest's monkeypatch fixture.
        embedder: The fake embedder the command uses.
        capsys: Pytest's output capture.
    """
    chat = FakeChatModel("not a recipe")
    monkeypatch.setattr(
        OllamaClient, "for_chat", classmethod(lambda cls: contextlib.nullcontext(chat))
    )

    assert cli.main(["invent"]) == 2
    assert "Invalid request" in capsys.readouterr().err

    assert cli.main(["invent", "--idea", "soup"]) == 1
    assert "Error: No recipe could be invented" in capsys.readouterr().err
