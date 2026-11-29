"""Daily macro tracking: logging recipes, manual entries and plan days, and day summaries."""

from collections import defaultdict
from collections.abc import Sequence
from datetime import date, timedelta

from sqlalchemy.ext.asyncio import AsyncSession

from app import crud
from app.core.exceptions import RecipeNotFoundError
from app.models.meal_plan import MealPlan
from app.models.tracking import FoodLogEntry
from app.schemas.nutrition import (
    DaySummary,
    DayTotals,
    FoodLogCreate,
    FoodLogRead,
    MealSlot,
    Nutrients,
    NutritionGoals,
    Remaining,
)
from app.services.nutrition import meal_nutrition


def _amount(entry: FoodLogEntry) -> Nutrients:
    """Read an entry's recorded nutrition.

    Args:
        entry: A food log entry.

    Returns:
        Its nutrients.
    """
    return Nutrients(entry.kcal, entry.protein_g, entry.carbs_g, entry.fat_g)


def entry_view(entry: FoodLogEntry) -> FoodLogRead:
    """Build the API representation of a food log entry.

    Args:
        entry: A food log entry.

    Returns:
        The entry with its nutrition.
    """
    return FoodLogRead(
        id=entry.id,
        eaten_on=entry.eaten_on,
        slot=MealSlot(entry.slot) if entry.slot else None,
        recipe_id=entry.recipe_id,
        meal_plan_id=entry.meal_plan_id,
        name=entry.name,
        servings=entry.servings,
        nutrition=_amount(entry).rounded(),
    )


def _entry(eaten_on: date, slot: str | None, name: str, amount: Nutrients) -> FoodLogEntry:
    """Create an entry recording an amount (rounded like the API shows it).

    Args:
        eaten_on: The day it was eaten.
        slot: The meal of the day, if any.
        name: What was eaten.
        amount: Its nutrition.

    Returns:
        The new, unsaved entry.
    """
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

    Args:
        db: Database session.
        data: The recipe and servings, or a named manual entry with its nutrition.
        today: Date used when `data.eaten_on` is not set.

    Returns:
        The saved entry.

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
        amount = Nutrients(data.kcal, data.protein_g or 0.0, data.carbs_g or 0.0, data.fat_g or 0.0)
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


def _remaining(goals: NutritionGoals, totals: Nutrients) -> Remaining:
    """Compute what's left of each goal that is set.

    Args:
        goals: The daily goals.
        totals: What was eaten.

    Returns:
        Goal minus total per goal; `None` for goals that aren't set.
    """

    def left(goal: float | None, value: float) -> float | None:
        """Compute what's left of one goal.

        Args:
            goal: The goal, if set.
            value: The amount eaten.

        Returns:
            The rest, rounded to one decimal, or `None` without a goal.
        """
        return None if goal is None else round(goal - value, 1)

    return Remaining(
        kcal=left(goals.kcal, totals.kcal),
        protein_g=left(goals.protein_g, totals.protein_g),
        carbs_g=left(goals.carbs_g, totals.carbs_g),
        fat_g=left(goals.fat_g, totals.fat_g),
    )


async def day_summary(db: AsyncSession, day: date) -> DaySummary:
    """Summarize what was eaten on a day against the saved goals.

    Args:
        db: Database session.
        day: The date.

    Returns:
        The entries, totals, goals and what's left of them.
    """
    entries = await crud.tracking.entries_between(db, day, day)
    goals = await crud.tracking.get_goals(db)
    totals = sum(map(_amount, entries), Nutrients())
    return DaySummary(
        date=day,
        entries=[entry_view(entry) for entry in entries],
        totals=totals.rounded(),
        goals=goals,
        remaining=_remaining(goals, totals),
    )


async def history(db: AsyncSession, start: date, end: date) -> list[DayTotals]:
    """Compute daily totals for a date range, including days with nothing logged.

    Args:
        db: Database session.
        start: First day (inclusive).
        end: Last day (inclusive).

    Returns:
        One total per day, oldest first.
    """
    by_day: dict[date, list[FoodLogEntry]] = defaultdict(list)
    for entry in await crud.tracking.entries_between(db, start, end):
        by_day[entry.eaten_on].append(entry)
    days: Sequence[date] = [start + timedelta(days=i) for i in range((end - start).days + 1)]
    return [
        DayTotals(
            date=day,
            entries=len(by_day[day]),
            totals=sum(map(_amount, by_day[day]), Nutrients()).rounded(),
        )
        for day in days
    ]
