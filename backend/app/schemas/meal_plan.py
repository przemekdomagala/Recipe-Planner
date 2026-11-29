"""Schemas for AI weekly meal plans (RAG + LLM, validated by nutrition and waste logic)."""

from datetime import date, datetime
from typing import Literal

from pydantic import BaseModel, Field, field_validator

from app.schemas.fridge import Allergen, Diet, ExcludedRecipe, clean_ingredient_names
from app.schemas.nutrition import SLOT_ORDER, MealSlot, Nutrients, NutritionGoals

MealSource = Literal["llm", "optimizer"]


class MealPlanRequest(BaseModel):
    """What the plan must achieve and respect."""

    start_date: date | None = Field(default=None, description="First day; defaults to today")
    days: int = Field(default=7, ge=1, le=7)
    slots: list[MealSlot] = Field(
        default_factory=lambda: list(SLOT_ORDER), min_length=1, description="Meals per day"
    )
    goals: NutritionGoals | None = Field(
        default=None, description="Daily targets; defaults to the saved tracking goals"
    )
    max_prep_minutes: int | None = Field(
        default=None, ge=5, le=480, description="Longest acceptable time for one meal"
    )
    allergens: list[Allergen] = Field(default_factory=list)
    diet: Diet | None = None
    avoid: list[str] = Field(default_factory=list, max_length=20, examples=[["mushroom"]])
    preferences: str | None = Field(
        default=None, max_length=300, examples=["Mediterranean, lots of fish, nothing too spicy"]
    )
    use_up: list[str] = Field(
        default_factory=list,
        max_length=30,
        description="Ingredients already at home that the plan should use up",
        examples=[["spinach", "feta"]],
    )
    max_repeats: int = Field(default=2, ge=1, le=7, description="Times one recipe may appear")
    people: int = Field(default=1, ge=1, le=12, description="Scales the shopping list")

    @field_validator("slots")
    @classmethod
    def canonical_slots(cls, value: list[MealSlot]) -> list[MealSlot]:
        """Drop duplicates and order the slots as they're eaten."""
        return [slot for slot in SLOT_ORDER if slot in value]

    @field_validator("avoid", "use_up")
    @classmethod
    def clean_names(cls, value: list[str]) -> list[str]:
        """Normalize ingredient names, dropping blanks and duplicates."""
        return clean_ingredient_names(value)

    @field_validator("allergens")
    @classmethod
    def unique_allergens(cls, value: list[Allergen]) -> list[Allergen]:
        """Drop duplicate allergens, keeping the original order."""
        return list(dict.fromkeys(value))

    @field_validator("preferences")
    @classmethod
    def blank_to_none(cls, value: str | None) -> str | None:
        """Strip the preferences and treat blank ones as missing."""
        return (value or "").strip() or None


class PlannedMeal(BaseModel):
    """One meal of the plan; nutrition is for the planned servings."""

    slot: MealSlot
    recipe_id: int
    title: str
    category: str | None
    area: str | None
    thumbnail_url: str | None
    servings: float = Field(description="Recipe servings per person, scaled to the goals")
    prep_minutes: int
    nutrition: Nutrients
    source: MealSource = Field(description='"llm" if the model chose it, else "optimizer"')


class PlanDay(BaseModel):
    """One day of the plan with its totals per person."""

    day: int = Field(ge=1)
    date: date
    meals: list[PlannedMeal]
    totals: Nutrients


class ShoppingItem(BaseModel):
    """An ingredient to buy for the whole plan."""

    name: str
    amounts: list[str] = Field(examples=[["450 g", "2 pieces"]])
    meals: int = Field(description="Number of planned meals that use it")
    perishable: bool
    have: bool = Field(description="Listed in the request's `use_up`, so no need to buy it")


class MealPlanSummary(BaseModel):
    """A saved plan, without its contents."""

    id: int
    created_at: datetime
    start_date: date
    days: int
    slots: list[MealSlot]
    model: str | None = Field(description="Chat model that drafted the plan; null if none")


class MealPlanRead(MealPlanSummary):
    """A saved plan with meals, nutrition, shopping list and what the validation changed."""

    goals: NutritionGoals
    restrictions: str
    preferences: str | None
    summary: str | None = Field(description="The model's short description of the plan")
    plan: list[PlanDay]
    daily_average: Nutrients
    shopping_list: list[ShoppingItem]
    single_use_perishables: list[str] = Field(
        description="Perishables only one meal uses: the leftovers are likely to be wasted"
    )
    adjustments: list[str] = Field(description="Changes made to the model's draft, and why")
    warnings: list[str]
    excluded: list[ExcludedRecipe] = Field(
        description="Retrieved recipes left out for the restrictions or the time limit"
    )
