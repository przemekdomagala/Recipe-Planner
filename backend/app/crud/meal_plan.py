"""Database access for saved meal plans."""

from collections.abc import Sequence

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from app.models import MealPlan, MealPlanEntry, Recipe, RecipeIngredient

# A plan's meals with their recipes and ingredients: everything `plan_view` derives from.
_WITH_MEALS = (
    selectinload(MealPlan.meals)
    .selectinload(MealPlanEntry.recipe)
    .selectinload(Recipe.ingredients)
    .selectinload(RecipeIngredient.ingredient)
)


async def create_plan(db: AsyncSession, plan: MealPlan) -> MealPlan:
    """Insert a plan with its meals and return it re-loaded for `plan_view`."""
    db.add(plan)
    await db.commit()
    created = await get_plan(db, plan.id)
    assert created is not None  # noqa: S101
    return created


async def get_plan(db: AsyncSession, plan_id: int) -> MealPlan | None:
    """Return a plan with meals, recipes and ingredients loaded, or `None` if missing."""
    result = await db.scalars(
        select(MealPlan)
        .where(MealPlan.id == plan_id)
        .options(_WITH_MEALS)
        .execution_options(populate_existing=True)
    )
    return result.one_or_none()


async def list_plans(db: AsyncSession, *, limit: int = 20) -> Sequence[MealPlan]:
    """Return the most recent plans first (without their meals)."""
    result = await db.scalars(select(MealPlan).order_by(MealPlan.id.desc()).limit(limit))
    return result.all()


async def delete_plan(db: AsyncSession, plan: MealPlan) -> None:
    """Delete a plan and its meals (logged food entries keep their nutrition)."""
    await db.delete(plan)
    await db.commit()
