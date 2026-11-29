"""Recipe search: the retrieval step of the RAG pipeline.

The query is embedded, the nearest chunks are fetched from the vector store and grouped
by recipe; a recipe's score is the similarity of its best-matching chunk.

`search_fused` runs several queries (e.g. "what's in the fridge" and "what I feel like")
and merges them with reciprocal rank fusion: one embedding of a long, mixed query blurs
its parts, while separate queries each find their own best matches.
"""

from collections.abc import Sequence

from sqlalchemy.ext.asyncio import AsyncSession

from app import crud
from app.core.config import settings
from app.crud.chunk import ScoredChunk
from app.schemas.search import (
    MatchedChunk,
    RecipeSearchFilters,
    RecipeSearchHit,
    RecipeSearchRequest,
    RecipeSearchResponse,
)
from app.services.llm import Embedder

# Standard RRF damping constant: a rank-1 hit scores 1/61, so no single list dominates.
_RRF_K = 60
# `RecipeSearchRequest` limits; longer generated queries are cut.
_MAX_QUERY_CHARS = 500
_MAX_PER_QUERY = 20


async def search_recipes(
    db: AsyncSession, request: RecipeSearchRequest, embedder: Embedder
) -> RecipeSearchResponse:
    """Find the recipes most relevant to `request.query`.

    Args:
        db: Database session.
        request: The query, result limit, filters and minimum score.
        embedder: Embedding model for the query.

    Returns:
        The matching recipes, best first.

    Raises:
        LLMError: If the query can't be embedded.
    """
    query_vector = await embedder.embed_query(request.query)
    scored = await crud.chunk.nearest_chunks(
        db,
        query_vector,
        k=request.limit * settings.search_candidates_per_hit,
        filters=request.filters,
    )
    hits = group_by_recipe(scored)
    if request.min_score is not None:
        hits = [hit for hit in hits if hit.score >= request.min_score]
    return RecipeSearchResponse(query=request.query, results=hits[: request.limit])


def group_by_recipe(scored: list[ScoredChunk]) -> list[RecipeSearchHit]:
    """Merge chunk hits into one hit per recipe, ordered by the best chunk's score.

    Args:
        scored: Chunk hits sorted best first, as returned by `crud.chunk.nearest_chunks`.

    Returns:
        One hit per recipe, with all its matching chunks.
    """
    hits: dict[int, RecipeSearchHit] = {}
    for item in scored:
        recipe = item.chunk.recipe
        match = MatchedChunk(kind=item.chunk.kind, content=item.chunk.content, score=item.score)
        if recipe.id in hits:
            hits[recipe.id].matches.append(match)
            continue
        hits[recipe.id] = RecipeSearchHit(
            recipe_id=recipe.id,
            title=recipe.title,
            category=recipe.category,
            area=recipe.area,
            thumbnail_url=recipe.thumbnail_url,
            score=item.score,
            matches=[match],
        )
    return list(hits.values())


async def search_fused(
    db: AsyncSession,
    queries: Sequence[str],
    embedder: Embedder,
    *,
    limit: int,
    filters: RecipeSearchFilters | None = None,
) -> list[RecipeSearchHit]:
    """Search with several queries and merge the results by reciprocal rank fusion.

    A recipe's fused rank is the sum of `1 / (60 + rank)` over the queries that found it,
    so recipes several queries agree on come first. Each hit keeps the matches of every
    query and the best cosine similarity as its `score`. Blank and duplicate queries are
    skipped; with a single query this is plain `search_recipes`.

    Args:
        db: Database session.
        queries: The queries, e.g. the fridge and the user's wish.
        embedder: Embedding model for the queries.
        limit: Maximum number of recipes to return.
        filters: Optional recipe metadata filters, applied to every query.

    Returns:
        The recipes, best fused rank first.

    Raises:
        LLMError: If a query can't be embedded.
    """
    unique = list(
        dict.fromkeys(query.strip()[:_MAX_QUERY_CHARS] for query in queries if query.strip())
    )
    fused: dict[int, float] = {}
    merged: dict[int, RecipeSearchHit] = {}
    for query in unique:
        response = await search_recipes(
            db,
            RecipeSearchRequest(
                query=query,
                limit=min(limit, _MAX_PER_QUERY),
                filters=filters or RecipeSearchFilters(),
            ),
            embedder,
        )
        for rank, hit in enumerate(response.results, start=1):
            fused[hit.recipe_id] = fused.get(hit.recipe_id, 0.0) + 1 / (_RRF_K + rank)
            known = merged.get(hit.recipe_id)
            if known is None:
                merged[hit.recipe_id] = hit.model_copy(deep=True)
                continue
            known.matches.extend(hit.matches)
            known.score = max(known.score, hit.score)
    order = sorted(merged, key=lambda recipe_id: (-fused[recipe_id], -merged[recipe_id].score))
    return [merged[recipe_id] for recipe_id in order[:limit]]
