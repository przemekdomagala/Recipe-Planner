"""Exception handlers mapping LLM failures, which any AI endpoint can hit, to HTTP errors."""

from fastapi import FastAPI, Request, status
from fastapi.responses import JSONResponse

from app.core.exceptions import LLMError, LLMResponseError


async def _llm_error_handler(_request: Request, exc: Exception) -> JSONResponse:
    """Turn an LLM failure into a JSON error response.

    Args:
        _request: The request that failed (unused).
        exc: The `LLMError` that was raised.

    Returns:
        502 for a bad upstream answer (`LLMResponseError`), otherwise 503 (unreachable,
        unauthorized, out of credits or missing model).
    """
    code = (
        status.HTTP_502_BAD_GATEWAY
        if isinstance(exc, LLMResponseError)
        else status.HTTP_503_SERVICE_UNAVAILABLE
    )
    return JSONResponse(status_code=code, content={"detail": str(exc)})


def register_exception_handlers(app: FastAPI) -> None:
    """Install the LLM error handler.

    Args:
        app: The application to configure.
    """
    app.add_exception_handler(LLMError, _llm_error_handler)
