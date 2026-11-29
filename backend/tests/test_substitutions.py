"""Unit tests for the rule-based ingredient substitutions."""

from app.schemas.common import Allergen, Diet
from app.services.dietary import DietaryConstraints
from app.services.substitutions import Swap, alternatives, plan_swaps, safe_substitute


def test_longest_matching_phrase_wins() -> None:
    """Compound names get their own swaps ("chicken stock" isn't swapped like chicken)."""
    assert alternatives("Chicken Stock") == ("vegetable stock",)
    assert alternatives("chicken thighs")[0] == "chickpeas"
    assert alternatives("peanut butter")[0] == "sunflower seed spread"
    assert alternatives("saffron") == ()


def test_substitutes_are_checked_against_every_restriction() -> None:
    """An alternative that breaks another restriction is skipped for the next one."""
    dairy = DietaryConstraints(frozenset({Allergen.DAIRY}))
    assert safe_substitute("milk", dairy) == "oat milk"
    # Oat milk contains gluten and soy milk soy, so rice milk it is.
    dairy_gluten_soy = DietaryConstraints(
        frozenset({Allergen.DAIRY, Allergen.GLUTEN, Allergen.SOY})
    )
    assert safe_substitute("whole milk", dairy_gluten_soy) == "rice milk"
    # Tofu is the fallback for paneer, but not with a soy allergy.
    assert safe_substitute("paneer", DietaryConstraints(frozenset({Allergen.SOY}))) == "chickpeas"
    assert safe_substitute("saffron", dairy) is None


def test_plan_swaps_covers_only_restricted_ingredients() -> None:
    """Allowed ingredients are kept; ones without a safe alternative are left out."""
    constraints = DietaryConstraints(frozenset({Allergen.GLUTEN}), Diet.VEGAN, ("mushroom",))

    swaps = plan_swaps(["Butter", "rice", "soy sauce", "mushrooms", "honey"], constraints)

    assert swaps == [
        Swap("Butter", "olive oil", "not vegan (dairy)"),
        Swap("soy sauce", "tamari", "contains gluten"),
        Swap("mushrooms", None, "you avoid mushroom"),
        Swap("honey", "maple syrup", "not vegan (honey)"),
    ]
