"""Daily macro tracking ORM models: the nutrition goals and the food log."""

from datetime import date, datetime

from sqlalchemy import DateTime, ForeignKey, String, func
from sqlalchemy.orm import Mapped, mapped_column

from app.db.base import Base

# The app has no users yet, so there is a single goals row with this id.
GOALS_ID = 1


class NutritionGoal(Base):
    """The daily nutrition targets; a null column means no target."""

    __tablename__ = "nutrition_goals"

    id: Mapped[int] = mapped_column(primary_key=True)
    kcal: Mapped[float | None] = mapped_column(default=None)
    protein_g: Mapped[float | None] = mapped_column(default=None)
    carbs_g: Mapped[float | None] = mapped_column(default=None)
    fat_g: Mapped[float | None] = mapped_column(default=None)


class FoodLogEntry(Base):
    """Something eaten on a day. Nutrition is a snapshot taken when it was logged."""

    __tablename__ = "food_log_entries"

    id: Mapped[int] = mapped_column(primary_key=True)
    eaten_on: Mapped[date] = mapped_column(index=True)
    slot: Mapped[str | None] = mapped_column(String(16), default=None)
    recipe_id: Mapped[int | None] = mapped_column(
        ForeignKey("recipes.id", ondelete="SET NULL"), default=None
    )
    # Set when the entry was logged from a meal plan day (re-logging replaces those entries).
    meal_plan_id: Mapped[int | None] = mapped_column(
        ForeignKey("meal_plans.id", ondelete="SET NULL"), default=None, index=True
    )
    plan_day: Mapped[int | None] = mapped_column(default=None)
    name: Mapped[str] = mapped_column(String(200))
    servings: Mapped[float | None] = mapped_column(default=None)
    kcal: Mapped[float]
    protein_g: Mapped[float]
    carbs_g: Mapped[float]
    fat_g: Mapped[float]
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
