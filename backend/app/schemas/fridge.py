"""Schemas for "What's in the Fridge" suggestions (RAG + LLM, constraint-checked)."""

from pydantic import BaseModel, Field, field_validator

from app.schemas.common import IngredientNames, OptionalText, Restrictions
from app.schemas.search import RecipeSearchFilters


class FridgeRequest(Restrictions):
    """What the user has at hand, plus the restrictions every suggestion must respect."""

    ingredients: IngredientNames = Field(
        min_length=1, max_length=40, examples=[["chicken", "rice", "garlic", "spinach"]]
    )
    note: OptionalText = Field(
        default=None, max_length=300, description="Free-text wish, e.g. 'quick weeknight dinner'"
    )
    max_suggestions: int = Field(default=3, ge=1, le=5)
    assume_staples: bool = Field(
        default=True, description="Count salt, pepper, oil, water and sugar as available"
    )
    filters: RecipeSearchFilters = Field(default_factory=RecipeSearchFilters)

    @field_validator("ingredients")
    @classmethod
    def require_ingredient(cls, value: list[str]) -> list[str]:
        """Require at least one ingredient that isn't blank.

        Args:
            value: The normalized fridge contents.

        Returns:
            The contents, unchanged.

        Raises:
            ValueError: If every listed ingredient was blank.
        """
        if not value:
            raise ValueError("list at least one ingredient")
        return value


class Adaptation(BaseModel):
    """A change to a recipe: swap or drop an ingredient, or a cooking tip."""

    replace: str | None = Field(description="Recipe ingredient replaced; null for a plain tip")
    substitute: str | None = Field(description="What to use instead; null means leave it out")
    note: str


class FridgeSuggestion(BaseModel):
    """A recipe suggested for the fridge; it satisfies every restriction of the request."""

    rank: int = Field(ge=1)
    recipe_id: int
    title: str
    category: str | None
    area: str | None
    thumbnail_url: str | None
    reason: str | None = Field(description="Why it fits (LLM); null when ranked without the LLM")
    used_ingredients: list[str] = Field(description="Recipe ingredients you already have")
    missing_ingredients: list[str] = Field(description="Ingredients you'd still need")
    adaptations: list[Adaptation]
    coverage: float = Field(
        ge=0, le=1, description="Share of the (adapted) recipe's non-staple ingredients you have"
    )
    similarity: float = Field(description="Retrieval similarity of the recipe to the fridge")


class ExcludedRecipe(BaseModel):
    """A retrieved recipe dropped because it breaks the request's restrictions."""

    recipe_id: int
    title: str
    reasons: list[str] = Field(examples=[["butter: contains dairy"]])


class FridgeResponse(BaseModel):
    """Ranked, constraint-checked suggestions for what's in the fridge."""

    ingredients: list[str] = Field(description="The normalized fridge contents")
    suggestions: list[FridgeSuggestion]
    excluded: list[ExcludedRecipe]
    model: str | None = Field(description="Chat model that ranked the suggestions; null if none")
