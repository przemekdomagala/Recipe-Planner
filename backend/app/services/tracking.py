"""Daily macro tracking: logging recipes, manual entries and plan days, and day summaries."""

from collections import defaultdict
from collections.abc import Sequence
from datetime import date, timedelta

from sqlalchemy.ext.asyncio import AsyncSession

from app import crud
from app.core.exceptions import RecipeNotFoundError
from app.models import FoodLogEntry, MealPlan
from app.schemas import (
    DaySummary,
    DayTotals,
    FoodLogCreate,
    FoodLogRead,
    MealSlot,
    NutritionGoals,
    Remaining,
)
from app.services.meal_plan import meal_nutrition, nutrients_out
from app.services.nutrition import Nutrients as Amount
from app.services.nutrition import total


def _amount(entry: FoodLogEntry) -> Amount:
    """An entry's recorded nutrition."""
    return Amount(entry.kcal, entry.protein_g, entry.carbs_g, entry.fat_g)


def entry_view(entry: FoodLogEntry) -> FoodLogRead:
    """The API representation of a food log entry."""
    return FoodLogRead(
        id=entry.id,
        eaten_on=entry.eaten_on,
        slot=MealSlot(entry.slot) if entry.slot else None,
        recipe_id=entry.recipe_id,
        meal_plan_id=entry.meal_plan_id,
        name=entry.name,
        servings=entry.servings,
        nutrition=nutrients_out(_amount(entry)),
    )


def _entry(eaten_on: date, slot: str | None, name: str, amount: Amount) -> FoodLogEntry:
    """A new entry recording `amount` (rounded like the API shows it)."""
    rounded = amount.rounded()
    return FoodLogEntry(
        eaten_on=eaten_on,
        slot=slot,
        name=name,
        kcal=rounded.kcal,
        protein_g=rounded.protein_g,
        carbs_g=rounded.carbs_g,
        fat_g=rounded.fat_g,
    )


async def log_food(db: AsyncSession, data: FoodLogCreate, *, today: date) -> FoodLogEntry:
    """Log a recipe (nutrition estimated for the servings) or a manual entry.

    Raises:
        RecipeNotFoundError: If `data.recipe_id` doesn't exist.
    """
    eaten_on = data.eaten_on or today
    slot = data.slot.value if data.slot else None
    if data.recipe_id is not None:
        recipe = await crud.recipe.get_recipe(db, data.recipe_id)
        if recipe is None:
            raise RecipeNotFoundError(data.recipe_id)
        entry = _entry(eaten_on, slot, recipe.title, meal_nutrition(recipe, data.servings))
        entry.recipe_id, entry.servings = recipe.id, data.servings
    else:
        assert data.name is not None and data.kcal is not None  # noqa: S101 (validated)
        amount = Amount(data.kcal, data.protein_g or 0.0, data.carbs_g or 0.0, data.fat_g or 0.0)
        entry = _entry(eaten_on, slot, data.name, amount)
    (created,) = await crud.tracking.add_entries(db, [entry])
    return created


async def log_plan_day(
    db: AsyncSession, plan: MealPlan, day: int, *, eaten_on: date | None = None
) -> date:
    """Log every meal of one plan day (replacing an earlier log of that day).

    Args:
        db: Database session.
        plan: The plan, with meals, recipes and ingredients loaded.
        day: Day of the plan, from 1.
        eaten_on: Date to log the meals on; defaults to the plan's date for that day.

    Returns:
        The date the meals were logged on.
    """
    logged_on = eaten_on or plan.start_date + timedelta(days=day - 1)
    entries = []
    for meal in (m for m in plan.meals if m.day == day):
        entry = _entry(
            logged_on, meal.slot, meal.recipe.title, meal_nutrition(meal.recipe, meal.servings)
        )
        entry.recipe_id, entry.servings = meal.recipe_id, meal.servings
        entry.meal_plan_id, entry.plan_day = plan.id, day
        entries.append(entry)
    await crud.tracking.replace_plan_day(db, plan.id, day, entries)
    return logged_on


def _remaining(goals: NutritionGoals, totals: Amount) -> Remaining:
    """Goal minus totals for each goal that is set."""

    def left(goal: float | None, value: float) -> float | None:
        """What's left of one goal (`None` without a goal)."""
        return None if goal is None else round(goal - value, 1)

    return Remaining(
        kcal=left(goals.kcal, totals.kcal),
        protein_g=left(goals.protein_g, totals.protein_g),
        carbs_g=left(goals.carbs_g, totals.carbs_g),
        fat_g=left(goals.fat_g, totals.fat_g),
    )


async def day_summary(db: AsyncSession, day: date) -> DaySummary:
    """What was eaten on `day`, against the saved goals."""
    entries = await crud.tracking.entries_between(db, day, day)
    goals = await crud.tracking.get_goals(db)
    totals = total(map(_amount, entries))
    return DaySummary(
        date=day,
        entries=[entry_view(entry) for entry in entries],
        totals=nutrients_out(totals),
        goals=goals,
        remaining=_remaining(goals, totals),
    )


async def history(db: AsyncSession, start: date, end: date) -> list[DayTotals]:
    """Daily totals from `start` to `end` (inclusive), including days with nothing logged."""
    by_day: dict[date, list[FoodLogEntry]] = defaultdict(list)
    for entry in await crud.tracking.entries_between(db, start, end):
        by_day[entry.eaten_on].append(entry)
    days: Sequence[date] = [start + timedelta(days=i) for i in range((end - start).days + 1)]
    return [
        DayTotals(
            date=day,
            entries=len(by_day[day]),
            totals=nutrients_out(total(map(_amount, by_day[day]))),
        )
        for day in days
    ]
