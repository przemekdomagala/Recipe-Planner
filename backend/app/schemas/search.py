"""Schemas for semantic recipe search (the retrieval step of the RAG pipeline)."""

from pydantic import BaseModel, Field

from app.schemas.common import OptionalText, Text


class RecipeSearchFilters(BaseModel):
    """Optional exact-match (case-insensitive) metadata filters applied before ranking."""

    category: OptionalText = Field(default=None, max_length=64, examples=["Seafood"])
    area: OptionalText = Field(default=None, max_length=64, examples=["Italian"])


class RecipeSearchRequest(BaseModel):
    """Natural-language recipe search request."""

    query: Text = Field(max_length=500, description="Natural-language search query")
    limit: int = Field(default=5, ge=1, le=20)
    filters: RecipeSearchFilters = Field(default_factory=RecipeSearchFilters)
    min_score: float | None = Field(
        default=None, ge=-1, le=1, description="Drop hits whose cosine similarity is lower"
    )


class MatchedChunk(BaseModel):
    """A chunk of a recipe that matched the query."""

    kind: str = Field(description='"overview" or "instructions"')
    content: str
    score: float = Field(description="Cosine similarity to the query (higher is better)")


class RecipeSearchHit(BaseModel):
    """A recipe matched by the search, scored by its best-matching chunk."""

    recipe_id: int
    title: str
    category: str | None
    area: str | None
    thumbnail_url: str | None
    score: float = Field(description="Cosine similarity of the best chunk (higher is better)")
    matches: list[MatchedChunk]


class RecipeSearchResponse(BaseModel):
    """Search results for a query, best first."""

    query: str
    results: list[RecipeSearchHit]
