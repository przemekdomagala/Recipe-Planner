"""Recipe assistant endpoints (`/api/assistant`): RAG answers from the chat model."""

from fastapi import APIRouter

from app.api.deps import ChatModelDep, DbSession, EmbedderDep
from app.schemas.assistant import AskRequest, AskResponse
from app.services.assistant import answer_question

router = APIRouter(prefix="/assistant", tags=["assistant"])


@router.post("/ask", response_model=AskResponse)
async def ask(
    payload: AskRequest, db: DbSession, embedder: EmbedderDep, chat_model: ChatModelDep
) -> AskResponse:
    """Answer a cooking question grounded in the recipes retrieved for it.

    Args:
        payload: The question, how many recipes to use as context, and filters.
        db: Database session.
        embedder: Embedding model for retrieval.
        chat_model: Chat model that writes the answer.

    Returns:
        The answer with the recipes it is based on.

    Raises:
        LLMError: Mapped to 503 if the LLM backend is unreachable, unauthorized or lacks
            the model.
    """
    return await answer_question(db, payload, embedder, chat_model)
