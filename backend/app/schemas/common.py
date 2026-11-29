"""Field types and models shared by several schemas."""

from enum import StrEnum
from typing import Annotated

from pydantic import AfterValidator, BaseModel, Field, StringConstraints


def normalize_ingredient_name(name: str) -> str:
    """Collapse whitespace and lowercase an ingredient name.

    Args:
        name: Ingredient name as typed by a user or read from a dataset.

    Returns:
        The normalized name, so "Tomato " and "tomato" compare equal.
    """
    return " ".join(name.split()).lower()


def clean_ingredient_names(values: list[str]) -> list[str]:
    """Normalize ingredient names, dropping blanks and duplicates.

    Args:
        values: Raw ingredient names.

    Returns:
        The normalized names in their original order (the first duplicate wins).
    """
    return list(dict.fromkeys(name for name in map(normalize_ingredient_name, values) if name))


def _blank_to_none(value: str | None) -> str | None:
    """Strip optional text and treat a blank value as missing.

    Args:
        value: The submitted text, if any.

    Returns:
        The stripped text, or `None` if nothing is left.
    """
    return (value or "").strip() or None


def _unique[T](values: list[T]) -> list[T]:
    """Drop duplicates, keeping the original order.

    Args:
        values: Items that may repeat.

    Returns:
        Every item once, in order of first appearance.
    """
    return list(dict.fromkeys(values))


# Required text: surrounding whitespace is stripped and blank text is rejected.
Text = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
# Optional text: stripped, and blank text becomes `None`.
OptionalText = Annotated[str | None, AfterValidator(_blank_to_none)]
# Ingredient names: normalized, without blanks or duplicates.
IngredientNames = Annotated[list[str], AfterValidator(clean_ingredient_names)]


class Allergen(StrEnum):
    """The 14 major allergens of EU Regulation 1169/2011 (milk is called `dairy`)."""

    GLUTEN = "gluten"
    CRUSTACEANS = "crustaceans"
    EGGS = "eggs"
    FISH = "fish"
    PEANUTS = "peanuts"
    SOY = "soy"
    DAIRY = "dairy"
    TREE_NUTS = "tree_nuts"
    CELERY = "celery"
    MUSTARD = "mustard"
    SESAME = "sesame"
    SULPHITES = "sulphites"
    LUPIN = "lupin"
    MOLLUSCS = "molluscs"


class Diet(StrEnum):
    """Dietary patterns that rule out whole food groups."""

    VEGETARIAN = "vegetarian"
    VEGAN = "vegan"
    PESCATARIAN = "pescatarian"


class Restrictions(BaseModel):
    """Restrictions every suggested recipe must respect (fridge suggestions, meal plans)."""

    allergens: Annotated[list[Allergen], AfterValidator(_unique)] = Field(
        default_factory=list, description="Allergens no recipe may contain"
    )
    diet: Diet | None = None
    avoid: IngredientNames = Field(
        default_factory=list,
        max_length=20,
        description="Other ingredients to keep out (dislikes, intolerances)",
        examples=[["mushroom"]],
    )
