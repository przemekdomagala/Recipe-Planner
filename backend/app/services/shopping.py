"""Shopping list for a meal plan: ingredient amounts summed across meals."""

from collections import defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Final

from app.models import Recipe
from app.schemas import ShoppingItem
from app.services.ingredient_text import find_ingredient
from app.services.nutrition import is_perishable

# Metric units that can be summed; anything else is summed per unit as written.
_MASS: Final = {"g": 1.0, "gram": 1.0, "kg": 1000.0, "mg": 0.001, "oz": 28.35, "lb": 453.6,
                "lbs": 453.6, "pound": 453.6}  # fmt: skip
_VOLUME: Final = {"ml": 1.0, "l": 1000.0, "litre": 1000.0, "liter": 1000.0, "cl": 10.0,
                  "dl": 100.0}  # fmt: skip


@dataclass(frozen=True, slots=True)
class PlannedRecipe:
    """A recipe cooked for the plan, scaled from its full yield."""

    recipe: Recipe
    # Fraction of the recipe's yield needed (servings eaten x people / recipe servings).
    scale: float


def _normalize(quantity: float, unit: str | None) -> tuple[float, str]:
    """Express metric amounts in g or ml so they can be summed; keep other units."""
    word = (unit or "").strip().lower().rstrip(".")
    singular = word[:-1] if word.endswith("s") and len(word) > 3 else word
    for key in (word, singular):
        if key in _MASS:
            return quantity * _MASS[key], "g"
        if key in _VOLUME:
            return quantity * _VOLUME[key], "ml"
    return quantity, word


def _format(quantity: float, unit: str) -> str:
    """A readable amount: `450 g`, `1.5 cup`, `3`."""
    number = f"{round(quantity):d}" if quantity >= 10 else f"{round(quantity, 1):g}"
    return f"{number} {unit}".strip()


def shopping_list(meals: Sequence[PlannedRecipe], have: Iterable[str]) -> list[ShoppingItem]:
    """Every ingredient of the planned meals with summed amounts, perishables first."""
    have = list(have)
    amounts: dict[str, dict[str, float]] = defaultdict(lambda: defaultdict(float))
    unquantified: dict[str, list[str]] = defaultdict(list)
    uses: dict[str, int] = defaultdict(int)
    for meal in meals:
        for line in meal.recipe.ingredients:
            name = line.ingredient.name
            uses[name] += 1
            if line.quantity is None:
                note = (line.unit or "").strip().lower()
                if note and note not in unquantified[name]:
                    unquantified[name].append(note)
                continue
            quantity, unit = _normalize(line.quantity * meal.scale, line.unit)
            amounts[name][unit] += quantity
    items = [
        ShoppingItem(
            name=name,
            amounts=[_format(q, u) for u, q in amounts[name].items()] + unquantified[name],
            meals=count,
            perishable=is_perishable(name),
            have=find_ingredient(have, name) is not None,
        )
        for name, count in uses.items()
    ]
    return sorted(items, key=lambda item: (item.have, not item.perishable, item.name))
