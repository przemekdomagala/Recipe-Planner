"""SQLAlchemy ORM models.

Every model must be imported here so it is registered on `Base.metadata` (and thus
picked up by `create_all`).
"""

from app.models.ingredient import Ingredient
from app.models.meal_plan import MealPlan, MealPlanEntry
from app.models.recipe import Recipe
from app.models.recipe_chunk import RecipeChunk
from app.models.recipe_ingredient import RecipeIngredient
from app.models.tracking import GOALS_ID, FoodLogEntry, NutritionGoal

__all__ = [
    "GOALS_ID",
    "FoodLogEntry",
    "Ingredient",
    "MealPlan",
    "MealPlanEntry",
    "NutritionGoal",
    "Recipe",
    "RecipeChunk",
    "RecipeIngredient",
]
