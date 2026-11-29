"""AI meal plan endpoints (`/api/meal-plans`)."""

from datetime import date
from typing import Annotated

from fastapi import APIRouter, HTTPException, Path, Query, Response, status

from app import crud
from app.api.deps import ChatModelDep, DbSession, EmbedderDep
from app.core.exceptions import NoRecipesFitError
from app.models.meal_plan import MealPlan
from app.schemas.meal_plan import MealPlanRead, MealPlanRequest, MealPlanSummary
from app.schemas.nutrition import DaySummary
from app.services.meal_plan import generate_meal_plan, plan_view
from app.services.tracking import day_summary, log_plan_day

router = APIRouter(prefix="/meal-plans", tags=["meal plans"])


async def _get_plan(db: DbSession, plan_id: int) -> MealPlan:
    """Load a plan or fail with 404.

    Args:
        db: Database session.
        plan_id: Meal plan primary key.

    Returns:
        The plan with meals, recipes and ingredients loaded.

    Raises:
        HTTPException: 404 if the plan doesn't exist.
    """
    plan = await crud.meal_plan.get_plan(db, plan_id)
    if plan is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Meal plan not found")
    return plan


@router.post("", response_model=MealPlanRead, status_code=status.HTTP_201_CREATED)
async def create_meal_plan(
    payload: MealPlanRequest, db: DbSession, embedder: EmbedderDep, chat_model: ChatModelDep
) -> MealPlanRead:
    """Generate and save a plan: retrieved recipes, drafted by the LLM, validated by rules.

    Allergens, diet, avoided ingredients and the prep-time limit are enforced; the plan is
    then adjusted toward the nutrition goals and to minimize waste (see `adjustments`).

    Args:
        payload: Days, meals, goals, restrictions and preferences of the plan.
        db: Database session.
        embedder: Embedding model for retrieval.
        chat_model: Chat model that drafts the plan.

    Returns:
        The saved plan.

    Raises:
        HTTPException: 422 if no retrieved recipe fits the restrictions.
        LLMError: Mapped to 503 if the LLM backend is unavailable.
    """
    try:
        plan = await generate_meal_plan(db, payload, embedder, chat_model)
    except NoRecipesFitError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return plan_view(plan)


@router.get("", response_model=list[MealPlanSummary])
async def list_meal_plans(
    db: DbSession, limit: Annotated[int, Query(ge=1, le=100)] = 20
) -> list[MealPlanSummary]:
    """List saved plans, newest first.

    Args:
        db: Database session.
        limit: Maximum number of plans to return.

    Returns:
        The plans without their meals.
    """
    return [
        MealPlanSummary(
            id=plan.id,
            created_at=plan.created_at,
            start_date=plan.start_date,
            days=plan.days,
            slots=plan.request.get("slots", []),
            model=plan.model,
        )
        for plan in await crud.meal_plan.list_plans(db, limit=limit)
    ]


@router.get("/{plan_id}", response_model=MealPlanRead)
async def get_meal_plan(plan_id: int, db: DbSession) -> MealPlanRead:
    """Return a saved plan with nutrition and shopping list recomputed from its recipes.

    Args:
        plan_id: Meal plan primary key.
        db: Database session.

    Returns:
        The plan.

    Raises:
        HTTPException: 404 if the plan doesn't exist.
    """
    return plan_view(await _get_plan(db, plan_id))


@router.delete("/{plan_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_meal_plan(plan_id: int, db: DbSession) -> Response:
    """Delete a plan; food log entries logged from it are kept.

    Args:
        plan_id: Meal plan primary key.
        db: Database session.

    Returns:
        An empty 204 response.

    Raises:
        HTTPException: 404 if the plan doesn't exist.
    """
    await crud.meal_plan.delete_plan(db, await _get_plan(db, plan_id))
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.post("/{plan_id}/days/{day}/log", response_model=DaySummary)
async def log_meal_plan_day(
    plan_id: int,
    day: Annotated[int, Path(ge=1, le=7)],
    db: DbSession,
    eaten_on: Annotated[date | None, Query(description="Defaults to the plan's date")] = None,
) -> DaySummary:
    """Log every meal of a plan day in the food log (re-logging replaces that day's entries).

    Args:
        plan_id: Meal plan primary key.
        day: Day of the plan, from 1.
        db: Database session.
        eaten_on: Date to log the meals on; defaults to the plan's date for that day.

    Returns:
        The summary of the day the meals were logged on.

    Raises:
        HTTPException: 404 if the plan doesn't exist or has no such day.
    """
    plan = await _get_plan(db, plan_id)
    if day > plan.days:
        raise HTTPException(status_code=404, detail=f"The plan has {plan.days} day(s)")
    logged_on = await log_plan_day(db, plan, day, eaten_on=eaten_on)
    return await day_summary(db, logged_on)
