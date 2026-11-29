"""Rule-based ingredient substitutions for allergen-safe and diet-compliant variants.

The table maps an ingredient phrase to alternatives in order of preference. Every
alternative is re-checked against the user's restrictions before it's offered, so the
table only has to be sensible, not safe: oat milk is a fine swap for milk unless the user
avoids gluten, in which case the next alternative is taken.

Used twice by recipe invention (`app.services.invention`): the safe swaps for the base
and reference recipes go into the prompt as hints, and when the model's recipe still
fails validation, the deterministic fallback applies them itself.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Final

from app.services.dietary import DietaryConstraints
from app.services.ingredient_text import Tokens, contains_phrase, tokenize

# phrase -> alternatives, best first. Compound phrases ("peanut butter", "chicken stock")
# beat their parts because the longest matching phrase wins.
_TABLE: Final[dict[str, tuple[str, ...]]] = {
    # Dairy
    "butter": ("olive oil", "vegetable oil", "coconut oil"),
    "milk": ("oat milk", "soy milk", "rice milk", "coconut milk"),
    "buttermilk": ("soy milk with lemon juice", "rice milk with lemon juice"),
    "cream": ("coconut cream",),
    "sour cream": ("coconut yogurt",),
    "creme fraiche": ("coconut yogurt",),
    "yogurt": ("coconut yogurt",),
    "yoghurt": ("coconut yogurt",),
    "cheese": ("nutritional yeast",),
    "parmesan": ("nutritional yeast",),
    "mozzarella": ("nutritional yeast",),
    "cheddar": ("nutritional yeast",),
    "feta": ("marinated tofu", "olives"),
    "paneer": ("firm tofu", "chickpeas"),
    "ricotta": ("blended silken tofu",),
    "ghee": ("vegetable oil", "coconut oil"),
    # Eggs
    "egg": ("ground flaxseed with water", "chia seeds with water", "aquafaba"),
    "mayonnaise": ("vegan mayonnaise",),
    # Gluten
    "flour": ("rice flour", "gluten free flour", "corn flour"),
    "pasta": ("gluten free pasta", "rice noodles"),
    "spaghetti": ("gluten free spaghetti", "rice noodles"),
    "linguine": ("gluten free linguine", "rice noodles"),
    "penne": ("gluten free penne",),
    "macaroni": ("gluten free macaroni",),
    "noodle": ("rice noodles", "glass noodles"),
    "bread": ("gluten free bread",),
    "breadcrumb": ("gluten free breadcrumbs", "ground almonds"),
    "couscous": ("quinoa", "rice"),
    "bulgur": ("quinoa", "rice"),
    "tortilla": ("corn tortilla",),
    "soy sauce": ("tamari", "coconut aminos"),
    "beer": ("gluten free beer", "vegetable stock"),
    # Meat
    "chicken": ("chickpeas", "firm tofu"),
    "beef": ("brown lentils", "mushrooms"),
    "mince": ("brown lentils", "mushrooms"),
    "pork": ("jackfruit", "mushrooms"),
    "lamb": ("aubergine", "chickpeas"),
    "bacon": ("smoked paprika", "smoked tofu"),
    "ham": ("smoked tofu", "mushrooms"),
    "sausage": ("vegetarian sausages",),
    "chorizo": ("smoked paprika",),
    "turkey": ("firm tofu", "chickpeas"),
    "duck": ("mushrooms",),
    "chicken stock": ("vegetable stock",),
    "beef stock": ("vegetable stock", "mushroom stock"),
    "lamb stock": ("vegetable stock",),
    "gelatin": ("agar agar",),
    "gelatine": ("agar agar",),
    "lard": ("vegetable oil",),
    "suet": ("vegetable shortening",),
    # Fish and seafood
    "fish": ("firm tofu", "chickpeas"),
    "fish sauce": ("soy sauce", "tamari", "salt"),
    "salmon": ("firm tofu", "chickpeas"),
    "tuna": ("chickpeas", "white beans"),
    "cod": ("firm tofu", "cauliflower"),
    "anchovy": ("capers", "olives"),
    "worcestershire sauce": ("soy sauce", "tamari", "balsamic vinegar"),
    "prawn": ("king oyster mushrooms", "firm tofu"),
    "shrimp": ("king oyster mushrooms", "firm tofu"),
    "crab": ("hearts of palm",),
    "mussel": ("mushrooms",),
    "squid": ("king oyster mushrooms",),
    # Nuts, peanuts, sesame and soy
    "peanut": ("sunflower seeds", "pumpkin seeds"),
    "peanut butter": ("sunflower seed spread", "tahini"),
    "almond": ("sunflower seeds", "pumpkin seeds"),
    "ground almonds": ("rice flour", "oats"),
    "cashew": ("sunflower seeds", "pumpkin seeds"),
    "walnut": ("pumpkin seeds", "sunflower seeds"),
    "pecan": ("pumpkin seeds",),
    "hazelnut": ("pumpkin seeds",),
    "pistachio": ("pumpkin seeds",),
    "pine nut": ("sunflower seeds", "pumpkin seeds"),
    "pesto": ("basil oil",),
    "sesame oil": ("olive oil", "vegetable oil"),
    "sesame seed": ("pumpkin seeds", "sunflower seeds"),
    "tahini": ("sunflower seed spread", "olive oil"),
    "tofu": ("chickpeas", "paneer"),
    "tamari": ("coconut aminos",),
    "miso": ("salt",),
    # Others
    "honey": ("maple syrup", "agave syrup"),
    "celery": ("fennel", "leek"),
    "mustard": ("horseradish", "lemon juice"),
    "dijon mustard": ("horseradish", "lemon juice"),
    "wine": ("vegetable stock", "lemon juice"),
    "red wine": ("vegetable stock", "grape juice"),
    "white wine": ("vegetable stock", "lemon juice"),
    "balsamic vinegar": ("lemon juice", "apple juice"),
}

_ENTRIES: Final[tuple[tuple[Tokens, tuple[str, ...]], ...]] = tuple(
    sorted(((tokenize(key), options) for key, options in _TABLE.items()), key=lambda e: -len(e[0]))
)


@dataclass(frozen=True, slots=True)
class Swap:
    """A rule-based change: `substitute` instead of `original` (`None` = leave it out)."""

    original: str
    substitute: str | None
    reason: str


def alternatives(ingredient: str) -> tuple[str, ...]:
    """List candidate replacements for an ingredient (the longest matching phrase wins).

    Args:
        ingredient: An ingredient name.

    Returns:
        The replacements, best first; empty if no rule covers the ingredient.
    """
    tokens = tokenize(ingredient)
    for phrase, options in _ENTRIES:
        if contains_phrase(tokens, phrase):
            return options
    return ()


def safe_substitute(ingredient: str, constraints: DietaryConstraints) -> str | None:
    """Find the first alternative to an ingredient that respects the restrictions.

    Args:
        ingredient: The ingredient to replace.
        constraints: The restrictions the replacement must respect.

    Returns:
        The substitute, or `None` if no alternative is safe.
    """
    return next(
        (option for option in alternatives(ingredient) if not constraints.reasons(option)), None
    )


def plan_swaps(ingredients: Sequence[str], constraints: DietaryConstraints) -> list[Swap]:
    """Plan a swap for every ingredient that breaks the restrictions.

    An ingredient without a safe alternative is left out (`substitute=None`).

    Args:
        ingredients: A recipe's ingredient names.
        constraints: The restrictions to enforce.

    Returns:
        The swaps, in input order.
    """
    swaps = []
    for ingredient in ingredients:
        reasons = constraints.reasons(ingredient)
        if reasons:
            swaps.append(
                Swap(ingredient, safe_substitute(ingredient, constraints), "; ".join(reasons))
            )
    return swaps
