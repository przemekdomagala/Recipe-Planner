"""Database access for nutrition goals and the food log."""

from collections.abc import Sequence
from datetime import date

from sqlalchemy import delete, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.models import GOALS_ID, FoodLogEntry, NutritionGoal
from app.schemas import DEFAULT_GOALS, NutritionGoals


async def get_goals(db: AsyncSession) -> NutritionGoals:
    """The saved daily goals, or the EU reference intakes if none were saved."""
    row = await db.get(NutritionGoal, GOALS_ID)
    if row is None:
        return DEFAULT_GOALS
    return NutritionGoals(
        kcal=row.kcal, protein_g=row.protein_g, carbs_g=row.carbs_g, fat_g=row.fat_g
    )


async def set_goals(db: AsyncSession, goals: NutritionGoals) -> NutritionGoals:
    """Save the daily goals (replacing the previous ones)."""
    row = await db.get(NutritionGoal, GOALS_ID)
    if row is None:
        row = NutritionGoal(id=GOALS_ID)
        db.add(row)
    row.kcal, row.protein_g = goals.kcal, goals.protein_g
    row.carbs_g, row.fat_g = goals.carbs_g, goals.fat_g
    await db.commit()
    return goals


async def add_entries(db: AsyncSession, entries: Sequence[FoodLogEntry]) -> list[FoodLogEntry]:
    """Insert food log entries and return them with their ids."""
    db.add_all(entries)
    await db.commit()
    for entry in entries:
        await db.refresh(entry)
    return list(entries)


async def replace_plan_day(
    db: AsyncSession, plan_id: int, day: int, entries: Sequence[FoodLogEntry]
) -> list[FoodLogEntry]:
    """Replace the entries logged from one day of a plan, so re-logging doesn't double up."""
    await db.execute(
        delete(FoodLogEntry).where(
            FoodLogEntry.meal_plan_id == plan_id, FoodLogEntry.plan_day == day
        )
    )
    return await add_entries(db, entries)


async def entries_between(db: AsyncSession, start: date, end: date) -> Sequence[FoodLogEntry]:
    """Entries eaten from `start` to `end` (inclusive), in the order they were logged."""
    result = await db.scalars(
        select(FoodLogEntry)
        .where(FoodLogEntry.eaten_on >= start, FoodLogEntry.eaten_on <= end)
        .order_by(FoodLogEntry.eaten_on, FoodLogEntry.id)
    )
    return result.all()


async def get_entry(db: AsyncSession, entry_id: int) -> FoodLogEntry | None:
    """Return one entry, or `None` if missing."""
    return await db.get(FoodLogEntry, entry_id)


async def delete_entry(db: AsyncSession, entry: FoodLogEntry) -> None:
    """Delete one entry."""
    await db.delete(entry)
    await db.commit()
