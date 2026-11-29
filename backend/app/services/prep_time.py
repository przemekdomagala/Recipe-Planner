"""Deterministic preparation-time estimates from a recipe's instructions.

TheMealDB has no timing data, so the total time is estimated as hands-on time (from the
number of ingredients) plus every duration the instructions mention ("simmer for 20
minutes", "bake 1-1½ hours", "marinate overnight"). Ranges count with their upper bound,
so a prep-time limit is never broken by an optimistic reading.
"""

import re
from dataclasses import dataclass
from typing import Final

from app.models.recipe import Recipe

_NUMBER = r"\d+(?:[.,]\d+)?(?:\s*½|\s*1/2)?|½|\bhalf an?\b|\ban?\b"
_DURATION: Final = re.compile(
    rf"(?P<low>{_NUMBER})(?:\s*(?:-|\u2013|to|or)\s*(?P<high>{_NUMBER}))?\s*"
    r"(?P<unit>hours?\b|hrs?\b|h\b|minutes?\b|mins?\b)",
    re.IGNORECASE,
)
_OVERNIGHT: Final = re.compile(r"\bovernight\b", re.IGNORECASE)
_OVERNIGHT_MINUTES: Final = 8 * 60
# One duration longer than this is probably not a cooking step ("keeps for 48 hours").
_MAX_STEP_MINUTES: Final = 12 * 60
# Hands-on time: a base plus a little per ingredient (weighing, chopping), capped.
_BASE_ACTIVE_MINUTES: Final = 5
_MINUTES_PER_INGREDIENT: Final = 2
_MAX_ACTIVE_MINUTES: Final = 60
# Cooking time assumed when the instructions mention no duration at all.
_DEFAULT_COOKING_MINUTES: Final = 15


@dataclass(frozen=True, slots=True)
class PrepTime:
    """A recipe's estimated time from start to plate, in minutes."""

    total_minutes: int
    active_minutes: int
    # Whether the instructions mention durations (otherwise the cooking time is a guess).
    explicit: bool


def _to_minutes(value: str, unit: str) -> float:
    """Convert one number ("1½", "an", "half an") in `unit` to minutes.

    Args:
        value: The number as written.
        unit: `hour(s)`, `hr(s)`, `h`, `minute(s)` or `min(s)`.

    Returns:
        The duration in minutes.
    """
    text = value.strip().lower()
    if text.startswith("half"):
        amount = 0.5
    elif text in ("a", "an"):
        amount = 1.0
    else:
        half = 0.5 if text.endswith(("½", "1/2")) else 0.0
        digits = re.match(r"\d+(?:[.,]\d+)?", text)
        amount = (float(digits[0].replace(",", ".")) if digits else 0.0) + half
    return amount * (60 if unit.lower().startswith("h") else 1)


def mentioned_minutes(instructions: str) -> float | None:
    """Add up the durations mentioned in the instructions (ranges count with their maximum).

    Args:
        instructions: The recipe's method.

    Returns:
        The total in minutes, or `None` if no duration is mentioned.
    """
    found: list[float] = []
    for match in _DURATION.finditer(instructions):
        value = match["high"] or match["low"]
        minutes = _to_minutes(value, match["unit"])
        if 0 < minutes <= _MAX_STEP_MINUTES:
            found.append(minutes)
    found.extend(_OVERNIGHT_MINUTES for _ in _OVERNIGHT.finditer(instructions))
    return sum(found) if found else None


def _round_up_to_five(minutes: float) -> int:
    """Round up to the next multiple of 5 minutes.

    Args:
        minutes: A duration.

    Returns:
        The rounded duration.
    """
    return int(-(-minutes // 5) * 5)


def estimate_prep_time(recipe: Recipe) -> PrepTime:
    """Estimate how long a recipe takes from start to plate.

    Args:
        recipe: The recipe, with its ingredients loaded.

    Returns:
        The total and hands-on minutes, and whether the instructions state durations.
    """
    active = min(
        _BASE_ACTIVE_MINUTES + _MINUTES_PER_INGREDIENT * len(recipe.ingredients),
        _MAX_ACTIVE_MINUTES,
    )
    mentioned = mentioned_minutes(recipe.instructions)
    cooking = mentioned if mentioned is not None else _DEFAULT_COOKING_MINUTES
    return PrepTime(
        total_minutes=_round_up_to_five(active + cooking),
        active_minutes=_round_up_to_five(active),
        explicit=mentioned is not None,
    )
