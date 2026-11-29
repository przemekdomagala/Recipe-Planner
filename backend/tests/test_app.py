"""Tests for the application wiring: lifespan, dependencies and the database session."""

import pytest
from app import main
from app.api.deps import get_chat_client, get_embedding_client
from app.core.config import settings
from app.db.session import get_db
from fastapi import Request
from sqlalchemy.ext.asyncio import AsyncSession


async def test_lifespan_provides_the_llm_clients(monkeypatch: pytest.MonkeyPatch) -> None:
    """The lifespan opens one chat and one embedding client; the dependencies return them.

    Args:
        monkeypatch: Pytest's monkeypatch fixture.
    """

    async def init_db() -> None:
        """Skip the database bootstrap (it needs PostgreSQL)."""

    monkeypatch.setattr(main, "init_db", init_db)
    app = main.create_app()

    async with main.lifespan(app):
        request = Request({"type": "http", "app": app})
        chat, embeddings = get_chat_client(request), get_embedding_client(request)
        assert chat is app.state.chat_client
        assert embeddings is app.state.embedding_client
        assert chat.chat_model == settings.llm_model
        assert embeddings.embedding_model == settings.embedding_model


async def test_get_db_yields_a_session() -> None:
    """The request-scoped dependency yields an async session (opened lazily)."""
    async for session in get_db():
        assert isinstance(session, AsyncSession)
