"""Schemas for AI recipe invention: new or adapted recipes, grounded in RAG, rule-checked."""

from typing import Literal, Self

from pydantic import BaseModel, Field, field_validator, model_validator

from app.schemas.fridge import Allergen, Diet, clean_ingredient_names
from app.schemas.nutrition import Nutrients
from app.schemas.search import RecipeSearchFilters

# How the returned recipe came about, from most to least creative:
# - llm: the model's first draft passed validation;
# - llm_repaired: a draft passed after the model was shown what failed;
# - rule_adapted: the model's last draft, with the substitution rules applied to it;
# - retrieved_fallback: a recipe from the knowledge base, made compliant by the rules.
Strategy = Literal["llm", "llm_repaired", "rule_adapted", "retrieved_fallback"]


class InventionRequest(BaseModel):
    """What to invent: from the fridge, from an idea, or as a variant of an existing recipe.

    At least one of `ingredients`, `idea` and `base_recipe_id` is needed.
    """

    ingredients: list[str] = Field(
        default_factory=list,
        max_length=40,
        description="What's at hand; the recipe should be built around it",
        examples=[["chickpeas", "spinach", "coconut milk", "rice"]],
    )
    idea: str | None = Field(
        default=None, max_length=300, examples=["a cosy curry that's ready in 30 minutes"]
    )
    base_recipe_id: int | None = Field(
        default=None, description="Adapt this recipe instead of inventing from scratch"
    )
    allergens: list[Allergen] = Field(default_factory=list)
    diet: Diet | None = None
    avoid: list[str] = Field(default_factory=list, max_length=20, examples=[["mushroom"]])
    max_prep_minutes: int | None = Field(default=None, ge=10, le=480)
    servings: int = Field(default=2, ge=1, le=12)
    only_fridge: bool = Field(
        default=False,
        description="Use only the listed ingredients (and staples, if assumed)",
    )
    assume_staples: bool = Field(
        default=True, description="Count salt, pepper, oil, water and sugar as available"
    )
    filters: RecipeSearchFilters = Field(default_factory=RecipeSearchFilters)

    @field_validator("ingredients", "avoid")
    @classmethod
    def clean_names(cls, value: list[str]) -> list[str]:
        """Normalize ingredient names, dropping blanks and duplicates."""
        return clean_ingredient_names(value)

    @field_validator("allergens")
    @classmethod
    def unique_allergens(cls, value: list[Allergen]) -> list[Allergen]:
        """Drop duplicate allergens, keeping the original order."""
        return list(dict.fromkeys(value))

    @field_validator("idea")
    @classmethod
    def blank_idea_to_none(cls, value: str | None) -> str | None:
        """Strip the idea and treat a blank one as missing."""
        return (value or "").strip() or None

    @model_validator(mode="after")
    def something_to_go_on(self) -> Self:
        """Require a starting point; `only_fridge` needs a fridge."""
        if not (self.ingredients or self.idea or self.base_recipe_id is not None):
            raise ValueError("give ingredients, an idea or a base_recipe_id")
        if self.only_fridge and not self.ingredients:
            raise ValueError("only_fridge needs a list of ingredients")
        return self


class InventedIngredient(BaseModel):
    """One ingredient line of an invented recipe."""

    name: str = Field(min_length=1, max_length=120)
    quantity: float | None = Field(default=None, gt=0)
    unit: str | None = Field(default=None, max_length=32)
    have: bool = Field(default=False, description="In the fridge (or a staple)")


class InventedRecipe(BaseModel):
    """A generated recipe, as returned by the API and accepted for saving."""

    title: str = Field(min_length=1, max_length=200)
    summary: str = Field(default="", max_length=500)
    category: str | None = Field(default=None, max_length=64)
    area: str | None = Field(default=None, max_length=64)
    tags: list[str] = Field(default_factory=list, max_length=10)
    servings: int = Field(ge=1, le=12)
    ingredients: list[InventedIngredient] = Field(min_length=1, max_length=40)
    steps: list[str] = Field(min_length=1, max_length=30)

    @field_validator("title", "summary")
    @classmethod
    def strip_text(cls, value: str) -> str:
        """Strip surrounding whitespace."""
        return value.strip()

    @field_validator("steps")
    @classmethod
    def clean_steps(cls, value: list[str]) -> list[str]:
        """Strip steps and drop blank ones; at least one must remain."""
        steps = [" ".join(step.split()) for step in value if step.strip()]
        if not steps:
            raise ValueError("at least one step is needed")
        return steps

    def instructions(self) -> str:
        """The steps as stored recipe instructions, one numbered step per line."""
        return "\n".join(f"{number}. {step}" for number, step in enumerate(self.steps, start=1))


class Substitution(BaseModel):
    """An ingredient changed for the restrictions or the fridge."""

    original: str
    substitute: str | None = Field(description="null means it's left out")
    reason: str
    source: Literal["llm", "rules"] = Field(
        description="Proposed by the model or applied by the substitution rules"
    )


class InventionSource(BaseModel):
    """A knowledge-base recipe the invention was grounded on."""

    recipe_id: int
    title: str
    similarity: float = Field(description="Retrieval similarity; 1 for the base recipe")
    used: bool = Field(description="The model says it drew on this recipe")


class ValidationReport(BaseModel):
    """What the rules checked, and what they found on the way to the returned recipe."""

    passed: bool = Field(description="The returned recipe meets every hard constraint")
    attempts: int = Field(description="Model drafts generated (first draft + repairs)")
    rejected: list[str] = Field(
        description="Problems with earlier drafts that led to a repair or a fallback"
    )
    warnings: list[str] = Field(
        description="Soft goals the returned recipe misses (prep time, fridge-only)"
    )


class InventionResponse(BaseModel):
    """An invented (or adapted) recipe that satisfies every restriction of the request."""

    recipe: InventedRecipe
    strategy: Strategy
    substitutions: list[Substitution]
    used_ingredients: list[str] = Field(description="Recipe ingredients you already have")
    missing_ingredients: list[str] = Field(description="Ingredients you'd still need")
    per_serving: Nutrients = Field(description="Estimated nutrition of one serving")
    nutrition_coverage: float = Field(
        ge=0, le=1, description="Share of ingredient lines the nutrition lexicon recognized"
    )
    prep_minutes: int = Field(description="Estimated total time")
    base_recipe: InventionSource | None
    sources: list[InventionSource] = Field(description="Reference recipes given to the model")
    validation: ValidationReport
    model: str | None = Field(description="Chat model that wrote the recipe; null for fallbacks")
