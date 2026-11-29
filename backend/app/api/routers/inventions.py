"""AI recipe invention endpoints (`/api/inventions`): new recipes and safe variants."""

from fastapi import APIRouter, HTTPException, status

from app import crud
from app.api.deps import ChatModelDep, DbSession, EmbedderDep
from app.core.exceptions import InventionFailedError, RecipeNotFoundError
from app.models import Recipe
from app.schemas import InventedRecipe, InventionRequest, InventionResponse, RecipeRead
from app.services.invention import invent_recipe, save_invention

router = APIRouter(prefix="/inventions", tags=["inventions"])


@router.post("", response_model=InventionResponse)
async def invent(
    payload: InventionRequest, db: DbSession, embedder: EmbedderDep, chat_model: ChatModelDep
) -> InventionResponse:
    """Invent a recipe (from the fridge or an idea) or adapt one, grounded in the recipes.

    The model's recipe is checked against the allergens, diet and avoided ingredients; if
    it fails, the model is asked to repair it, then the substitution rules adapt it, then
    a retrieved recipe adapted by the rules is returned instead (see `strategy`).
    Returns 404 for an unknown base recipe, 422 if no recipe could be made to fit, and
    503 if the LLM backend is unavailable.
    """
    try:
        return await invent_recipe(db, payload, embedder, chat_model)
    except RecipeNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    except InventionFailedError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@router.post("/save", response_model=RecipeRead, status_code=status.HTTP_201_CREATED)
async def save(payload: InventedRecipe, db: DbSession, embedder: EmbedderDep) -> Recipe:
    """Save an invented recipe to the knowledge base (`source="invented"`) and index it.

    Indexing is best effort, as for recipes created through `POST /api/recipes`.
    """
    recipe_id = await save_invention(db, payload, embedder)
    recipe = await crud.recipe.get_recipe(db, recipe_id)
    assert recipe is not None  # noqa: S101
    return recipe
