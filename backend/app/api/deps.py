"""Reusable FastAPI dependencies for the routers."""

from typing import Annotated, cast

from fastapi import Depends, Request
from sqlalchemy.ext.asyncio import AsyncSession

from app.clients.ollama import OllamaClient
from app.db.session import get_db
from app.services.llm import ChatModel, Embedder

DbSession = Annotated[AsyncSession, Depends(get_db)]


def get_chat_client(request: Request) -> OllamaClient:
    """Provide the chat-model client created in the app lifespan.

    Args:
        request: The incoming request, whose app holds the client.

    Returns:
        The shared chat client (tests override this dependency with a fake).
    """
    return cast(OllamaClient, request.app.state.chat_client)


def get_embedding_client(request: Request) -> OllamaClient:
    """Provide the embedding-model client created in the app lifespan.

    Args:
        request: The incoming request, whose app holds the client.

    Returns:
        The shared embedding client (tests override this dependency with a fake).
    """
    return cast(OllamaClient, request.app.state.embedding_client)


# Services only see the protocols, so any implementation (or a test fake) fits.
EmbedderDep = Annotated[Embedder, Depends(get_embedding_client)]
ChatModelDep = Annotated[ChatModel, Depends(get_chat_client)]
