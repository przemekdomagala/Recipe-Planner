"""Pydantic request/response schemas for the API."""

from app.schemas.assistant import AskRequest, AskResponse
from app.schemas.fridge import (
    Adaptation,
    Allergen,
    Diet,
    ExcludedRecipe,
    FridgeRequest,
    FridgeResponse,
    FridgeSuggestion,
)
from app.schemas.ingest import ExternalIngredient, ExternalRecipe
from app.schemas.ingredient import IngredientCreate, IngredientRead, normalize_ingredient_name
from app.schemas.meal_plan import (
    MealPlanRead,
    MealPlanRequest,
    MealPlanSummary,
    PlanDay,
    PlannedMeal,
    ShoppingItem,
)
from app.schemas.nutrition import (
    DEFAULT_GOALS,
    DaySummary,
    DayTotals,
    FoodLogCreate,
    FoodLogRead,
    MealSlot,
    Nutrients,
    NutritionGoals,
    RecipeNutritionRead,
    Remaining,
)
from app.schemas.recipe import (
    RecipeCreate,
    RecipeIngredientCreate,
    RecipeIngredientRead,
    RecipeRead,
)
from app.schemas.search import (
    MatchedChunk,
    RecipeSearchFilters,
    RecipeSearchHit,
    RecipeSearchRequest,
    RecipeSearchResponse,
)

__all__ = [
    "DEFAULT_GOALS",
    "Adaptation",
    "Allergen",
    "AskRequest",
    "AskResponse",
    "DaySummary",
    "DayTotals",
    "Diet",
    "ExcludedRecipe",
    "ExternalIngredient",
    "ExternalRecipe",
    "FoodLogCreate",
    "FoodLogRead",
    "FridgeRequest",
    "FridgeResponse",
    "FridgeSuggestion",
    "IngredientCreate",
    "IngredientRead",
    "MatchedChunk",
    "MealPlanRead",
    "MealPlanRequest",
    "MealPlanSummary",
    "MealSlot",
    "Nutrients",
    "NutritionGoals",
    "PlanDay",
    "PlannedMeal",
    "RecipeCreate",
    "RecipeIngredientCreate",
    "RecipeIngredientRead",
    "RecipeNutritionRead",
    "RecipeRead",
    "RecipeSearchFilters",
    "RecipeSearchHit",
    "RecipeSearchRequest",
    "RecipeSearchResponse",
    "Remaining",
    "ShoppingItem",
    "normalize_ingredient_name",
]
