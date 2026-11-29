"""Database access for saved meal plans."""

from collections.abc import Sequence

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from app.models.meal_plan import MealPlan, MealPlanEntry
from app.models.recipe import Recipe
from app.models.recipe_ingredient import RecipeIngredient

# A plan's meals with their recipes and ingredients: everything `plan_view` derives from.
_WITH_MEALS = (
    selectinload(MealPlan.meals)
    .selectinload(MealPlanEntry.recipe)
    .selectinload(Recipe.ingredients)
    .selectinload(RecipeIngredient.ingredient)
)


async def create_plan(db: AsyncSession, plan: MealPlan) -> MealPlan:
    """Insert a plan with its meals.

    Args:
        db: Database session.
        plan: The new plan, with its meal entries attached.

    Returns:
        The plan re-loaded with everything `plan_view` needs.
    """
    db.add(plan)
    await db.commit()
    created = await get_plan(db, plan.id)
    assert created is not None  # noqa: S101
    return created


async def get_plan(db: AsyncSession, plan_id: int) -> MealPlan | None:
    """Load a plan with its meals, recipes and ingredients.

    Args:
        db: Database session.
        plan_id: Meal plan primary key.

    Returns:
        The plan, or `None` if it doesn't exist.
    """
    result = await db.scalars(
        select(MealPlan)
        .where(MealPlan.id == plan_id)
        .options(_WITH_MEALS)
        .execution_options(populate_existing=True)
    )
    return result.one_or_none()


async def list_plans(db: AsyncSession, *, limit: int = 20) -> Sequence[MealPlan]:
    """List the most recent plans (without their meals).

    Args:
        db: Database session.
        limit: Maximum number of plans to return.

    Returns:
        The plans, newest first.
    """
    result = await db.scalars(select(MealPlan).order_by(MealPlan.id.desc()).limit(limit))
    return result.all()


async def delete_plan(db: AsyncSession, plan: MealPlan) -> None:
    """Delete a plan and its meals (logged food entries keep their nutrition).

    Args:
        db: Database session.
        plan: The plan to delete.
    """
    await db.delete(plan)
    await db.commit()
