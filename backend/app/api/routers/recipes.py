"""Recipe endpoints (`/api/recipes`), including semantic search."""

from collections.abc import Sequence
from typing import Annotated

from fastapi import APIRouter, HTTPException, Query, status

from app import crud
from app.api.deps import DbSession, EmbedderDep
from app.core.exceptions import IngredientsNotFoundError
from app.models.recipe import Recipe
from app.schemas.nutrition import RecipeNutritionRead
from app.schemas.recipe import RecipeCreate, RecipeRead
from app.schemas.search import RecipeSearchRequest, RecipeSearchResponse
from app.services.indexing import try_index_recipe
from app.services.nutrition import estimate_recipe
from app.services.prep_time import estimate_prep_time
from app.services.recipe_search import search_recipes

router = APIRouter(prefix="/recipes", tags=["recipes"])


async def _get_recipe(db: DbSession, recipe_id: int) -> Recipe:
    """Load a recipe or fail with 404.

    Args:
        db: Database session.
        recipe_id: Recipe primary key.

    Returns:
        The recipe with its ingredients.

    Raises:
        HTTPException: 404 if the recipe does not exist.
    """
    recipe = await crud.recipe.get_recipe(db, recipe_id)
    if recipe is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Recipe not found")
    return recipe


@router.post("", response_model=RecipeRead, status_code=status.HTTP_201_CREATED)
async def create_recipe(payload: RecipeCreate, db: DbSession, embedder: EmbedderDep) -> Recipe:
    """Create a recipe together with its ingredient links, then index it for search.

    Indexing is best effort: if the embedding model is unavailable the recipe is still
    created, and `python -m app.cli reindex` indexes it later.

    Args:
        payload: The recipe and its ingredient lines.
        db: Database session.
        embedder: Embedding model used to index the recipe.

    Returns:
        The created recipe with its ingredients.

    Raises:
        HTTPException: 422 if any referenced ingredient id does not exist.
    """
    try:
        recipe_id = (await crud.recipe.create_recipe(db, payload)).id
    except IngredientsNotFoundError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    await try_index_recipe(db, recipe_id, embedder)
    # Re-load: a failed indexing attempt rolls back, which expires loaded instances.
    created = await crud.recipe.get_recipe(db, recipe_id)
    assert created is not None  # noqa: S101
    return created


@router.get("", response_model=list[RecipeRead])
async def list_recipes(
    db: DbSession,
    skip: Annotated[int, Query(ge=0)] = 0,
    limit: Annotated[int, Query(ge=1, le=100)] = 50,
) -> Sequence[Recipe]:
    """List recipes ordered by id.

    Args:
        db: Database session.
        skip: Number of recipes to skip.
        limit: Maximum number of recipes to return.

    Returns:
        One page of recipes with their ingredients.
    """
    return await crud.recipe.get_recipes(db, skip=skip, limit=limit)


@router.post("/search", response_model=RecipeSearchResponse)
async def search(
    payload: RecipeSearchRequest, db: DbSession, embedder: EmbedderDep
) -> RecipeSearchResponse:
    """Semantic search: the recipes whose chunks are most similar to the query.

    Args:
        payload: The query, result limit and filters.
        db: Database session.
        embedder: Embedding model for the query.

    Returns:
        The matching recipes, best first.

    Raises:
        LLMError: Mapped to 503 if the embedding model is unavailable.
    """
    return await search_recipes(db, payload, embedder)


@router.get("/{recipe_id}", response_model=RecipeRead)
async def get_recipe(recipe_id: int, db: DbSession) -> Recipe:
    """Return a single recipe.

    Args:
        recipe_id: Recipe primary key.
        db: Database session.

    Returns:
        The recipe with its ingredients.

    Raises:
        HTTPException: 404 if the recipe does not exist.
    """
    return await _get_recipe(db, recipe_id)


@router.get("/{recipe_id}/nutrition", response_model=RecipeNutritionRead)
async def get_recipe_nutrition(recipe_id: int, db: DbSession) -> RecipeNutritionRead:
    """Estimate a recipe's nutrition (total and per serving) and preparation time.

    Args:
        recipe_id: Recipe primary key.
        db: Database session.

    Returns:
        The estimates and how much of the recipe the nutrition lexicon recognized.

    Raises:
        HTTPException: 404 if the recipe does not exist.
    """
    recipe = await _get_recipe(db, recipe_id)
    nutrition = estimate_recipe(recipe)
    prep = estimate_prep_time(recipe)
    return RecipeNutritionRead(
        recipe_id=recipe.id,
        title=recipe.title,
        servings=nutrition.servings,
        per_serving=nutrition.per_serving.rounded(),
        total=nutrition.total.rounded(),
        coverage=nutrition.coverage,
        unmatched_ingredients=list(nutrition.unmatched),
        prep_minutes=prep.total_minutes,
        active_minutes=prep.active_minutes,
        prep_time_explicit=prep.explicit,
    )
