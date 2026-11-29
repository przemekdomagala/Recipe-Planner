"""Daily macro tracking endpoints (`/api/tracking`)."""

from datetime import date, timedelta
from typing import Annotated

from fastapi import APIRouter, HTTPException, Query, Response, status

from app import crud
from app.api.deps import DbSession
from app.core.exceptions import RecipeNotFoundError
from app.schemas import DaySummary, DayTotals, FoodLogCreate, FoodLogRead, NutritionGoals
from app.services.tracking import day_summary, entry_view, history, log_food

router = APIRouter(prefix="/tracking", tags=["tracking"])

_MAX_HISTORY_DAYS = 92


@router.get("/goals", response_model=NutritionGoals)
async def get_goals(db: DbSession) -> NutritionGoals:
    """The daily goals (EU reference intakes until goals are saved)."""
    return await crud.tracking.get_goals(db)


@router.put("/goals", response_model=NutritionGoals)
async def set_goals(payload: NutritionGoals, db: DbSession) -> NutritionGoals:
    """Save the daily goals; a goal set to null isn't tracked. Meal plans use them too."""
    return await crud.tracking.set_goals(db, payload)


@router.post("/entries", response_model=FoodLogRead, status_code=status.HTTP_201_CREATED)
async def create_entry(payload: FoodLogCreate, db: DbSession) -> FoodLogRead:
    """Log a recipe (nutrition estimated for the servings) or a manual entry.

    Raises:
        HTTPException: 422 if the recipe doesn't exist.
    """
    try:
        entry = await log_food(db, payload, today=date.today())
    except RecipeNotFoundError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return entry_view(entry)


@router.delete("/entries/{entry_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_entry(entry_id: int, db: DbSession) -> Response:
    """Delete a food log entry.

    Raises:
        HTTPException: 404 if the entry doesn't exist.
    """
    entry = await crud.tracking.get_entry(db, entry_id)
    if entry is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Entry not found")
    await crud.tracking.delete_entry(db, entry)
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.get("/days/{day}", response_model=DaySummary)
async def get_day(day: date, db: DbSession) -> DaySummary:
    """What was eaten on a day, its totals and what's left of the goals."""
    return await day_summary(db, day)


@router.get("/history", response_model=list[DayTotals])
async def get_history(
    db: DbSession,
    start: Annotated[date | None, Query(description="Defaults to 6 days before `end`")] = None,
    end: Annotated[date | None, Query(description="Defaults to today")] = None,
) -> list[DayTotals]:
    """Daily totals for a date range (at most 92 days), including empty days.

    Raises:
        HTTPException: 422 if the range is reversed or too long.
    """
    last = end or date.today()
    first = start or last - timedelta(days=6)
    if first > last or (last - first).days >= _MAX_HISTORY_DAYS:
        raise HTTPException(
            status_code=422, detail=f"Use a range of 1 to {_MAX_HISTORY_DAYS} days, start <= end"
        )
    return await history(db, first, last)
