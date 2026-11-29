"""Schemas for nutrition estimates, nutrition goals and daily macro tracking."""

from datetime import date
from enum import StrEnum

from pydantic import BaseModel, Field, field_validator, model_validator


class MealSlot(StrEnum):
    """A meal of the day, in the order they're eaten."""

    BREAKFAST = "breakfast"
    LUNCH = "lunch"
    DINNER = "dinner"


SLOT_ORDER = list(MealSlot)


class Nutrients(BaseModel):
    """Energy and macronutrients (estimates)."""

    kcal: float
    protein_g: float
    carbs_g: float
    fat_g: float


class NutritionGoals(BaseModel):
    """Daily targets; a target left out (null) isn't planned or tracked against."""

    kcal: float | None = Field(default=None, ge=800, le=6000)
    protein_g: float | None = Field(default=None, ge=0, le=500)
    carbs_g: float | None = Field(default=None, ge=0, le=1000)
    fat_g: float | None = Field(default=None, ge=0, le=400)

    @property
    def is_empty(self) -> bool:
        """Whether no target is set."""
        return all(value is None for value in self.model_dump().values())


# EU reference intakes for an average adult (Regulation 1169/2011, Annex XIII).
DEFAULT_GOALS = NutritionGoals(kcal=2000, protein_g=50, carbs_g=260, fat_g=70)


class RecipeNutritionRead(BaseModel):
    """A recipe's estimated nutrition and preparation time."""

    recipe_id: int
    title: str
    servings: int = Field(description="Servings the recipe is assumed to make")
    per_serving: Nutrients
    total: Nutrients
    coverage: float = Field(
        ge=0, le=1, description="Share of ingredient lines the nutrition lexicon recognized"
    )
    unmatched_ingredients: list[str] = Field(description="Ingredients counted as zero")
    prep_minutes: int = Field(description="Estimated total time, start to plate")
    active_minutes: int = Field(description="Estimated hands-on time")
    prep_time_explicit: bool = Field(
        description="Whether the instructions state durations (else cooking time is a guess)"
    )


class FoodLogCreate(BaseModel):
    """Log something eaten: a recipe (nutrition is estimated) or a manual entry."""

    eaten_on: date | None = Field(default=None, description="Defaults to today")
    slot: MealSlot | None = None
    recipe_id: int | None = None
    servings: float = Field(default=1, gt=0, le=10, description="Servings of the recipe eaten")
    name: str | None = Field(default=None, max_length=200, description="For manual entries")
    kcal: float | None = Field(default=None, ge=0, le=10000)
    protein_g: float | None = Field(default=None, ge=0, le=1000)
    carbs_g: float | None = Field(default=None, ge=0, le=2000)
    fat_g: float | None = Field(default=None, ge=0, le=1000)

    @field_validator("name")
    @classmethod
    def blank_name_to_none(cls, value: str | None) -> str | None:
        """Strip the name and treat a blank one as missing."""
        return (value or "").strip() or None

    @model_validator(mode="after")
    def recipe_or_manual(self) -> "FoodLogCreate":
        """Require either a recipe or a named manual entry with its energy, not both."""
        manual = [self.kcal, self.protein_g, self.carbs_g, self.fat_g]
        if self.recipe_id is not None:
            if any(value is not None for value in manual):
                raise ValueError("nutrition is estimated for recipes; don't pass kcal or macros")
        elif self.name is None or self.kcal is None:
            raise ValueError("give a recipe_id, or a name and kcal for a manual entry")
        return self


class FoodLogRead(BaseModel):
    """One logged meal or snack, with the nutrition recorded when it was logged."""

    id: int
    eaten_on: date
    slot: MealSlot | None
    recipe_id: int | None
    meal_plan_id: int | None
    name: str
    servings: float | None
    nutrition: Nutrients


class Remaining(BaseModel):
    """What's left of each goal; negative means over it, null means no goal."""

    kcal: float | None
    protein_g: float | None
    carbs_g: float | None
    fat_g: float | None


class DaySummary(BaseModel):
    """What was eaten on a day, against the goals."""

    date: date
    entries: list[FoodLogRead]
    totals: Nutrients
    goals: NutritionGoals
    remaining: Remaining = Field(description="Goal minus totals, for the goals that are set")


class DayTotals(BaseModel):
    """Totals of one day, for history charts."""

    date: date
    entries: int
    totals: Nutrients
