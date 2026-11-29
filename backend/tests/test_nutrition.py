"""Unit tests for the nutrition, prep-time and shopping-list estimates."""

import pytest
from app.models.ingredient import Ingredient
from app.models.recipe import Recipe
from app.models.recipe_ingredient import RecipeIngredient
from app.services.nutrition import (
    amount_in_grams,
    estimate_recipe,
    estimate_servings,
    is_perishable,
    match_food,
)
from app.services.prep_time import estimate_prep_time, mentioned_minutes
from app.services.shopping import PlannedRecipe, shopping_list


def recipe(
    lines: list[tuple[str, float | None, str | None]], instructions: str = "Cook."
) -> Recipe:
    """Build a transient recipe with the given ingredient lines.

    Args:
        lines: `(name, quantity, unit)` of each ingredient.
        instructions: Recipe method.

    Returns:
        The unsaved recipe.
    """
    return Recipe(
        title="Test",
        instructions=instructions,
        tags=[],
        ingredients=[
            RecipeIngredient(quantity=quantity, unit=unit, ingredient=Ingredient(name=name))
            for name, quantity, unit in lines
        ],
    )


@pytest.mark.parametrize(
    ("ingredient", "food"),
    [
        ("Chicken Breasts", "chicken breast"),
        ("chicken", "chicken"),
        ("Chicken Stock", "stock"),
        ("Coconut Milk", "coconut milk"),
        ("Peanut Butter", "peanut butter"),
        ("Butter Beans", "bean"),
        ("Red Pepper", "red pepper"),
        ("Roasted pepper", "red pepper"),
        ("Red Pepper Flakes", "spice"),
        ("Black Pepper", "spice"),
        ("Birds-eye chillies", "chilli"),
        ("Tomatoes", "tomato"),
        ("Tomato Puree", "tomato puree"),
        ("Sweet Potatoes", "sweet potato"),
        ("Egg Yolks", "egg yolk"),
        ("Bay Leaves", "spice"),
    ],
)
def test_most_specific_food_wins(ingredient: str, food: str) -> None:
    """The longest matching phrase decides, so compound names aren't misread.

    Args:
        ingredient: Ingredient name as a recipe lists it.
        food: Name of the lexicon entry it should match.
    """
    found = match_food(ingredient)
    assert found is not None
    assert found.name == food


def test_unknown_food_is_none() -> None:
    """Ingredients outside the lexicon aren't guessed."""
    assert match_food("Nougatine") is None


@pytest.mark.parametrize(
    ("ingredient", "quantity", "unit", "grams"),
    [
        ("Rice", 200, "g", 200),
        ("Rice", 1.5, "kg", 1500),
        ("Small Potatoes", 650, "g/1lb 8 oz", 650),  # TheMealDB: metric first
        ("Milk", 2, "cups", 2 * 240 * 1.03),
        ("Olive Oil", 2, "tbs", 2 * 15 * 0.92),
        ("Eggs", 3, None, 150),
        ("Onion", 1, "large", 150 * 1.3),
        ("Garlic", 3, "cloves", 15),
        ("Chopped Tomatoes", 1, "can", 400),
        ("Salt", None, "pinch", 0.4),
        ("Parsley", None, "to taste", 1),
        ("Lemon", None, None, 100),
    ],
)
def test_amounts_are_converted_to_grams(
    ingredient: str, quantity: float | None, unit: str | None, grams: float
) -> None:
    """Weights, volumes (with density), pieces and packages become grams.

    Args:
        ingredient: Ingredient name as a recipe lists it.
        quantity: Parsed quantity.
        unit: Parsed unit.
        grams: Expected weight in grams.
    """
    food = match_food(ingredient)
    assert food is not None
    assert amount_in_grams(food, quantity, unit) == pytest.approx(grams)


def test_recipe_estimate_sums_ingredients_and_estimates_servings() -> None:
    """Totals add up the lines; servings follow the recipe's size; unknowns are reported."""
    estimate = estimate_recipe(
        recipe([("Chicken Breast", 600, "g"), ("Rice", 300, "g"), ("Nougatine", 50, "g")])
    )

    assert estimate.total.kcal == pytest.approx(6 * 165 + 3 * 360)
    assert estimate.total.protein_g == pytest.approx(6 * 31 + 3 * 6.6)
    assert estimate.servings == 3  # 2070 kcal / 700 per serving
    assert estimate.per_serving.kcal == pytest.approx((6 * 165 + 3 * 360) / 3)
    assert estimate.coverage == pytest.approx(2 / 3, abs=1e-3)
    assert estimate.unmatched == ("Nougatine",)


def test_deep_frying_oil_is_mostly_not_eaten() -> None:
    """Only part of a large amount of oil is counted (what the food absorbs)."""
    estimate = estimate_recipe(recipe([("Vegetable Oil", 1, "litre")]))

    grams = 60 + 0.1 * (920 - 60)
    assert estimate.total.fat_g == pytest.approx(grams)


@pytest.mark.parametrize(
    ("grams", "kcal", "servings"),
    [(0, 0, 4), (1800, 2400, 4), (300, 300, 1), (6000, 9000, 10), (900, 4200, 6)],
)
def test_servings_estimate(grams: float, kcal: float, servings: int) -> None:
    """A serving is at most ~450 g or ~700 kcal; unknown sizes use the default.

    Args:
        grams: Recipe weight.
        kcal: Recipe energy.
        servings: Expected number of servings.
    """
    assert estimate_servings(grams, kcal) == servings


def test_perishables() -> None:
    """Fresh produce, meat and dairy spoil; dried, ground or canned forms don't."""
    assert is_perishable("Baby Spinach")
    assert is_perishable("Chicken Thighs")
    assert not is_perishable("Dried Parsley")
    assert not is_perishable("Rice")
    assert not is_perishable("Unknown thing")


@pytest.mark.parametrize(
    ("instructions", "minutes"),
    [
        ("Simmer for 20 minutes, then bake 1-1½ hours.", 20 + 90),
        ("Cook 10 to 15 mins. Rest for half an hour.", 15 + 30),
        ("Marinate overnight. Grill for 8 min.", 480 + 8),
        ("Bake for an hour and 30 minutes", 60 + 30),
        ("Mix everything and serve.", None),
    ],
)
def test_mentioned_durations(instructions: str, minutes: float | None) -> None:
    """Durations are summed, ranges count with their upper bound.

    Args:
        instructions: Recipe method.
        minutes: Expected sum of the mentioned durations.
    """
    assert mentioned_minutes(instructions) == minutes


def test_prep_time_estimate() -> None:
    """Total time is hands-on time plus the stated durations, rounded up to 5 minutes."""
    lines: list[tuple[str, float | None, str | None]] = [("Egg", 2, None), ("Milk", 1, "cup")]
    stated = estimate_prep_time(recipe(lines, "Whisk, then cook for 4 minutes."))
    guessed = estimate_prep_time(recipe(lines, "Whisk and cook."))

    assert (stated.total_minutes, stated.active_minutes, stated.explicit) == (15, 10, True)
    assert (guessed.total_minutes, guessed.explicit) == (25, False)


def test_shopping_list_sums_and_flags() -> None:
    """Metric amounts are summed across meals and scaled; have/perishable are flagged."""
    first = recipe([("Spinach", 200, "g"), ("Rice", 1, "kg"), ("Salt", None, "pinch")])
    second = recipe([("Spinach", 0.1, "kg"), ("Lemon", 2, None)])

    items = shopping_list([PlannedRecipe(first, 0.5), PlannedRecipe(second, 1.0)], ["lemon"])

    by_name = {item.name: item for item in items}
    assert by_name["Spinach"].amounts == ["200 g"]
    assert by_name["Spinach"].meals == 2
    assert by_name["Spinach"].perishable
    assert by_name["Rice"].amounts == ["500 g"]
    assert by_name["Salt"].amounts == ["pinch"]
    assert by_name["Lemon"].have
    assert items[-1].name == "Lemon"  # things you have come last
    assert items[0].name == "Spinach"  # perishables first
