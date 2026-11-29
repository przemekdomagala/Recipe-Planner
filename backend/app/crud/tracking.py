"""Database access for nutrition goals and the food log."""

from collections.abc import Sequence
from datetime import date

from sqlalchemy import delete, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.models.tracking import GOALS_ID, FoodLogEntry, NutritionGoal
from app.schemas.nutrition import DEFAULT_GOALS, NutritionGoals


async def get_goals(db: AsyncSession) -> NutritionGoals:
    """Return the saved daily goals.

    Args:
        db: Database session.

    Returns:
        The goals, or the EU reference intakes if none were saved.
    """
    row = await db.get(NutritionGoal, GOALS_ID)
    if row is None:
        return DEFAULT_GOALS
    return NutritionGoals(
        kcal=row.kcal, protein_g=row.protein_g, carbs_g=row.carbs_g, fat_g=row.fat_g
    )


async def set_goals(db: AsyncSession, goals: NutritionGoals) -> NutritionGoals:
    """Save the daily goals, replacing the previous ones.

    Args:
        db: Database session.
        goals: The new goals.

    Returns:
        The saved goals.
    """
    row = await db.get(NutritionGoal, GOALS_ID)
    if row is None:
        row = NutritionGoal(id=GOALS_ID)
        db.add(row)
    row.kcal, row.protein_g = goals.kcal, goals.protein_g
    row.carbs_g, row.fat_g = goals.carbs_g, goals.fat_g
    await db.commit()
    return goals


async def add_entries(db: AsyncSession, entries: Sequence[FoodLogEntry]) -> list[FoodLogEntry]:
    """Insert food log entries.

    Args:
        db: Database session.
        entries: The new entries.

    Returns:
        The entries, refreshed with their ids.
    """
    db.add_all(entries)
    await db.commit()
    for entry in entries:
        await db.refresh(entry)
    return list(entries)


async def replace_plan_day(
    db: AsyncSession, plan_id: int, day: int, entries: Sequence[FoodLogEntry]
) -> list[FoodLogEntry]:
    """Replace the entries logged from one day of a plan, so re-logging doesn't double up.

    Args:
        db: Database session.
        plan_id: Meal plan primary key.
        day: Day of the plan, from 1.
        entries: The day's new entries.

    Returns:
        The inserted entries with their ids.
    """
    await db.execute(
        delete(FoodLogEntry).where(
            FoodLogEntry.meal_plan_id == plan_id, FoodLogEntry.plan_day == day
        )
    )
    return await add_entries(db, entries)


async def entries_between(db: AsyncSession, start: date, end: date) -> Sequence[FoodLogEntry]:
    """Return the entries eaten in a date range.

    Args:
        db: Database session.
        start: First day (inclusive).
        end: Last day (inclusive).

    Returns:
        The entries by day, in the order they were logged.
    """
    result = await db.scalars(
        select(FoodLogEntry)
        .where(FoodLogEntry.eaten_on >= start, FoodLogEntry.eaten_on <= end)
        .order_by(FoodLogEntry.eaten_on, FoodLogEntry.id)
    )
    return result.all()


async def get_entry(db: AsyncSession, entry_id: int) -> FoodLogEntry | None:
    """Load one food log entry.

    Args:
        db: Database session.
        entry_id: Food log entry primary key.

    Returns:
        The entry, or `None` if it doesn't exist.
    """
    return await db.get(FoodLogEntry, entry_id)


async def delete_entry(db: AsyncSession, entry: FoodLogEntry) -> None:
    """Delete one food log entry.

    Args:
        db: Database session.
        entry: The entry to delete.
    """
    await db.delete(entry)
    await db.commit()
