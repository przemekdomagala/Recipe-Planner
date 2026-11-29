"""Meal plan ORM models: a saved plan and its meals."""

from __future__ import annotations

from datetime import date, datetime
from typing import TYPE_CHECKING, Any

from sqlalchemy import JSON, DateTime, ForeignKey, String, Text, func
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.db.base import Base

# Type-only imports: the models reference each other, so importing them at runtime
# would be circular. SQLAlchemy resolves the names from its registry instead.
if TYPE_CHECKING:
    from app.models.recipe import Recipe


class MealPlan(Base):
    """A generated plan. Nutrition, shopping list and waste are derived from its meals.

    `request` and `goals` keep what the plan was made for; `adjustments`, `warnings` and
    `excluded` record what the validation did when it was generated.
    """

    __tablename__ = "meal_plans"

    id: Mapped[int] = mapped_column(primary_key=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    start_date: Mapped[date]
    days: Mapped[int]
    request: Mapped[dict[str, Any]] = mapped_column(JSON)
    goals: Mapped[dict[str, Any]] = mapped_column(JSON)
    model: Mapped[str | None] = mapped_column(String(100), default=None)
    summary: Mapped[str | None] = mapped_column(Text, default=None)
    adjustments: Mapped[list[str]] = mapped_column(JSON, default=list)
    warnings: Mapped[list[str]] = mapped_column(JSON, default=list)
    excluded: Mapped[list[dict[str, Any]]] = mapped_column(JSON, default=list)

    meals: Mapped[list[MealPlanEntry]] = relationship(
        back_populates="plan",
        cascade="all, delete-orphan",
        passive_deletes=True,
        order_by="[MealPlanEntry.day, MealPlanEntry.position]",
    )


class MealPlanEntry(Base):
    """One meal of a plan: a recipe in a day's slot, with the servings per person."""

    __tablename__ = "meal_plan_entries"

    id: Mapped[int] = mapped_column(primary_key=True)
    plan_id: Mapped[int] = mapped_column(
        ForeignKey("meal_plans.id", ondelete="CASCADE"), index=True
    )
    day: Mapped[int]
    slot: Mapped[str] = mapped_column(String(16))
    # Order of the slot within the day (breakfast 0, lunch 1, dinner 2).
    position: Mapped[int]
    recipe_id: Mapped[int] = mapped_column(ForeignKey("recipes.id", ondelete="CASCADE"))
    servings: Mapped[float]
    source: Mapped[str] = mapped_column(String(16))

    plan: Mapped[MealPlan] = relationship(back_populates="meals")
    recipe: Mapped[Recipe] = relationship()
