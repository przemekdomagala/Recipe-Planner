"""Recipe invention: new dishes and allergen-safe variants, grounded in the knowledge base.

Pipeline (the same "LLM proposes, rules decide" shape as fridge suggestions and plans):

1. **Retrieve** references with several queries fused by rank (`search_fused`): the
   fridge contents, the user's idea and, when adapting, the base recipe itself. Each
   reference is analyzed against the fridge and the restrictions.
2. **Prompt** with the task, the restrictions, the base recipe (if any), the numbered
   references and *safe swaps*: rule-checked substitutes (`app.services.substitutions`)
   for every restricted ingredient in them, so even a small model has good options.
3. **Generate** one recipe as JSON matching a schema (title, ingredients with amounts,
   steps, substitutions, which references it drew on).
4. **Validate** deterministically. Hard checks: no restricted ingredient in the ingredient
   list, title, summary or steps (`app.services.dietary`), at least two ingredients and
   two steps. Soft checks: the prep-time limit (`app.services.prep_time`) and, with
   `only_fridge`, nothing beyond the fridge and staples.
5. **Fall back** when validation fails, from most to least creative:
   - *repair*: the model sees its draft and the list of problems, up to
     `invention_max_repairs` times (an invalid JSON reply is retried the same way);
   - *rule_adapted*: the substitution rules are applied to the model's last draft;
   - *retrieved_fallback*: the base recipe or the best reference, made compliant by the
     same rules.
   A recipe that misses only soft goals is returned with warnings; one that breaks a
   hard constraint never is. If nothing passes, `InventionFailedError` is raised.

Nutrition and prep time of the result are estimated like those of stored recipes.
"""

import logging
import re
import uuid
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Final

from pydantic import BaseModel, Field, ValidationError
from sqlalchemy.ext.asyncio import AsyncSession

from app import crud
from app.core.config import settings
from app.core.exceptions import InventionFailedError, RecipeNotFoundError
from app.models.ingredient import Ingredient
from app.models.recipe import Recipe
from app.models.recipe_ingredient import RecipeIngredient
from app.schemas.common import normalize_ingredient_name
from app.schemas.ingest import ExternalIngredient, ExternalRecipe
from app.schemas.invention import (
    InventedIngredient,
    InventedRecipe,
    InventionRequest,
    InventionResponse,
    InventionSource,
    Strategy,
    Substitution,
    ValidationReport,
)
from app.services.chunking import format_ingredient, split_steps
from app.services.dietary import DietaryConstraints, Violation
from app.services.fridge import PANTRY_STAPLES
from app.services.indexing import try_index_recipe
from app.services.ingredient_text import find_ingredient
from app.services.llm import ChatMessage, ChatModel, Embedder
from app.services.nutrition import estimate_recipe
from app.services.prep_time import estimate_prep_time
from app.services.recipe_search import search_fused
from app.services.substitutions import Swap, plan_swaps

logger = logging.getLogger(__name__)

# Saved inventions are stored with this source (and a random external id).
INVENTED_SOURCE: Final = "invented"
_MIN_INGREDIENTS: Final = 2
_MIN_STEPS: Final = 2
# Reference ranking: similarity to the request, how much of the fridge it uses, conflicts.
_SIMILARITY_WEIGHT: Final = 0.5
_COVERAGE_WEIGHT: Final = 0.5
_CONFLICT_PENALTY: Final = 0.1
# Prompt size caps (prompt processing dominates the time to an answer on CPU).
_MAX_BASE_METHOD_CHARS: Final = 1200
_MAX_REFERENCE_METHOD_CHARS: Final = 350
_MAX_SWAPS_IN_PROMPT: Final = 12
# Reply caps; they go into the JSON schema so small models can't ramble past the token cap.
_MAX_TITLE: Final = 80
_MAX_SUMMARY: Final = 240
_MAX_NAME: Final = 60
_MAX_UNIT: Final = 16
_MAX_STEP: Final = 300
_MAX_REASON: Final = 120
_MAX_LLM_INGREDIENTS: Final = 20
_MAX_LLM_STEPS: Final = 12
_MAX_LLM_SUBSTITUTIONS: Final = 6

SYSTEM_PROMPT = """\
You are the recipe developer of a meal-planning app. Write ONE recipe for the user.
Ground it in the reference recipes from the knowledge base: borrow their techniques,
flavour pairings, amounts and timings, but don't copy one unchanged (unless adapting).
Hard rules:
- Respect every restriction. Never use a restricted ingredient and never mention one
  anywhere (title, summary, steps), not even as "instead of X" or "no X".
- Prefer the listed safe swaps for restricted ingredients; they are checked by rules.
- List every ingredient the steps use, each with a quantity and a unit
  (g, ml, tbsp, tsp, cup, or a count like 2 with unit null). Use plain names ("onion").
- Steps: 3 to 8 short imperative sentences in order, with heat levels and times.
- "substitutions": each ingredient you changed from the base or reference recipes because
  of the restrictions or the fridge: original, substitute (null if left out), and why.
- "inspired_by": the numbers of the references you drew on.
- Write in the language of the user's idea (English if there is none)."""


# --- The model's reply ----------------------------------------------------------------
# Length caps live only in the JSON schema, where they shape generation; validation stays
# lenient and over-long values are cut in post-processing instead of failing the reply.


class _LLMIngredient(BaseModel):
    """An ingredient line as written by the model."""

    name: str = Field(json_schema_extra={"maxLength": _MAX_NAME})
    quantity: float | None = None
    unit: str | None = Field(default=None, json_schema_extra={"maxLength": _MAX_UNIT})


class _LLMSubstitution(BaseModel):
    """A change the model says it made."""

    original: str = Field(json_schema_extra={"maxLength": _MAX_NAME})
    substitute: str | None = Field(default=None, json_schema_extra={"maxLength": _MAX_NAME})
    reason: str = Field(default="", json_schema_extra={"maxLength": _MAX_REASON})


class _LLMRecipe(BaseModel):
    """The structured reply the model is asked for."""

    title: str = Field(json_schema_extra={"maxLength": _MAX_TITLE})
    summary: str = Field(default="", json_schema_extra={"maxLength": _MAX_SUMMARY})
    category: str | None = Field(default=None, json_schema_extra={"maxLength": 40})
    area: str | None = Field(default=None, json_schema_extra={"maxLength": 40})
    servings: int | None = Field(default=None, json_schema_extra={"minimum": 1, "maximum": 12})
    ingredients: list[_LLMIngredient] = Field(json_schema_extra={"maxItems": _MAX_LLM_INGREDIENTS})
    steps: list[str] = Field(
        json_schema_extra={"maxItems": _MAX_LLM_STEPS, "items": {"maxLength": _MAX_STEP}}
    )
    substitutions: list[_LLMSubstitution] = Field(
        default_factory=list, json_schema_extra={"maxItems": _MAX_LLM_SUBSTITUTIONS}
    )
    inspired_by: list[int] = Field(default_factory=list)


def reply_schema(references: int) -> dict[str, Any]:
    """Build the JSON schema for the model's recipe.

    Args:
        references: Number of references in the prompt.

    Returns:
        The schema; `inspired_by` may only name existing reference numbers.
    """
    schema = _LLMRecipe.model_json_schema()
    inspired = schema["properties"]["inspired_by"]
    if references:
        inspired["items"] = {"type": "integer", "enum": list(range(1, references + 1))}
        inspired["maxItems"] = references
    else:
        inspired["maxItems"] = 0
    return schema


# --- Analysis -----------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class _Reference:
    """A retrieved recipe, analyzed against the fridge and the restrictions."""

    recipe: Recipe
    similarity: float
    conflicts: list[Violation]
    coverage: float

    @property
    def score(self) -> float:
        """Rank the reference for the prompt.

        Returns:
            Weighted relevance plus fridge use, minus a penalty per conflict.
        """
        return (
            _SIMILARITY_WEIGHT * max(self.similarity, 0.0)
            + _COVERAGE_WEIGHT * self.coverage
            - _CONFLICT_PENALTY * len(self.conflicts)
        )


@dataclass(slots=True)
class _Context:
    """Everything the generation and validation steps need about one request."""

    request: InventionRequest
    constraints: DietaryConstraints
    base: Recipe | None
    references: list[_Reference]
    # Every retrieved recipe, best first; the fallback can use any of them.
    pool: list[_Reference]
    staples: frozenset[str]

    def has(self, ingredient: str) -> bool:
        """Check whether the user has an ingredient (in the fridge or as a staple).

        Args:
            ingredient: An ingredient name.

        Returns:
            `True` if it is available.
        """
        if self.is_staple(ingredient):
            return True
        return find_ingredient(self.request.ingredients, ingredient) is not None

    def is_staple(self, ingredient: str) -> bool:
        """Check whether an ingredient is an assumed pantry staple.

        Args:
            ingredient: An ingredient name.

        Returns:
            `True` for staples (only when `assume_staples` is set).
        """
        return normalize_ingredient_name(ingredient) in self.staples

    def coverage(self, names: Sequence[str]) -> float:
        """Measure how much of the fridge a recipe with these ingredients uses.

        Args:
            names: The recipe's ingredient names.

        Returns:
            The share of the fridge contents used (0-1); 0 without a fridge.
        """
        fridge = self.request.ingredients
        if not fridge:
            return 0.0
        return sum(1 for item in fridge if find_ingredient(names, item) is not None) / len(fridge)


@dataclass(slots=True)
class _Check:
    """The outcome of validating one candidate recipe."""

    issues: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        """Check whether every hard constraint holds.

        Returns:
            `True` if there are no issues (warnings are allowed).
        """
        return not self.issues


@dataclass(slots=True)
class _Candidate:
    """A recipe on its way to the response, with the changes made to it."""

    recipe: InventedRecipe
    substitutions: list[Substitution]
    inspired_by: list[int]
    check: _Check
    # Which model draft this is (1 = first); 0 for the retrieved fallback.
    attempt: int = 0


def _names(recipe: Recipe) -> list[str]:
    """List the ingredient names of a stored recipe.

    Args:
        recipe: The recipe, with its ingredients loaded.

    Returns:
        The names, in recipe order.
    """
    return [item.ingredient.name for item in recipe.ingredients]


def build_queries(request: InventionRequest, base: Recipe | None) -> list[str]:
    """Build the retrieval queries, phrased like the recipes' overview chunks where possible.

    Args:
        request: The invention request.
        base: The recipe to adapt, if any.

    Returns:
        One query per aspect: the fridge, the idea and the base recipe.
    """
    diet = f"{request.diet.value.capitalize()} recipe" if request.diet else "Recipe"
    queries = []
    if request.ingredients:
        queries.append(f"{diet} with ingredients: {', '.join(request.ingredients)}")
    if request.idea:
        queries.append(f"{diet}: {request.idea}")
    if base is not None:
        meta = ", ".join(part for part in (base.category, base.area) if part)
        queries.append(
            f"Recipe: {base.title}" + (f"\nCategory: {meta}" if meta else "") + "\n"
            f"Ingredients: {', '.join(_names(base))}"
        )
    return queries


async def _build_context(
    db: AsyncSession, request: InventionRequest, embedder: Embedder
) -> _Context:
    """Load the base recipe, retrieve and rank the references.

    Args:
        db: Database session.
        request: The invention request.
        embedder: Embedding model for retrieval.

    Returns:
        The context for generation and validation.

    Raises:
        RecipeNotFoundError: If `base_recipe_id` doesn't exist.
        LLMError: If a query can't be embedded.
    """
    base = None
    if request.base_recipe_id is not None:
        base = await crud.recipe.get_recipe(db, request.base_recipe_id)
        if base is None:
            raise RecipeNotFoundError(request.base_recipe_id)
    constraints = DietaryConstraints.from_request(request)
    staples = PANTRY_STAPLES if request.assume_staples else frozenset()
    context = _Context(request, constraints, base, [], [], staples)

    hits = await search_fused(
        db,
        build_queries(request, base),
        embedder,
        limit=settings.invention_candidate_pool,
        filters=request.filters,
    )
    similarity = {
        hit.recipe_id: hit.score for hit in hits if base is None or hit.recipe_id != base.id
    }
    recipes = await crud.recipe.get_recipes_by_ids(db, list(similarity))
    context.pool = sorted(
        (
            _Reference(
                recipe=recipe,
                similarity=similarity[recipe.id],
                conflicts=constraints.violations(_names(recipe)),
                coverage=context.coverage(_names(recipe)),
            )
            for recipe in recipes
        ),
        key=lambda reference: reference.score,
        reverse=True,
    )
    context.references = context.pool[: settings.invention_context_recipes]
    return context


# --- Prompt -------------------------------------------------------------------------


def _method(recipe: Recipe, limit: int) -> str:
    """Render a recipe's method on one line.

    Args:
        recipe: A stored recipe.
        limit: Maximum length in characters.

    Returns:
        The method, cut to `limit` characters (marked with `[...]`).
    """
    method = " ".join(split_steps(recipe.instructions)) or recipe.instructions
    return method if len(method) <= limit else method[:limit].rstrip() + " [...]"


def _recipe_block(recipe: Recipe, *, method_chars: int) -> str:
    """Render a recipe with amounts and method for the prompt.

    Args:
        recipe: The recipe, with its ingredients loaded.
        method_chars: Maximum length of the method.

    Returns:
        The title with metadata, the ingredient line and the method.
    """
    meta = ", ".join(part for part in (recipe.category, recipe.area) if part)
    ingredients = ", ".join(
        format_ingredient(item.ingredient.name, item.quantity, item.unit)
        for item in recipe.ingredients
    )
    return (
        f"{recipe.title}" + (f" ({meta})" if meta else "") + "\n"
        f"Ingredients: {ingredients or 'not listed'}\n"
        f"Method: {_method(recipe, method_chars)}"
    )


def prompt_swaps(context: _Context) -> list[Swap]:
    """Plan rule-checked swaps for the restricted ingredients of the base and references.

    Args:
        context: The request's context.

    Returns:
        At most `_MAX_SWAPS_IN_PROMPT` swaps.
    """
    names: list[str] = []
    for recipe in [context.base, *(ref.recipe for ref in context.references)]:
        if recipe is not None:
            names.extend(_names(recipe))
    unique = list(dict.fromkeys(names))
    return plan_swaps(unique, context.constraints)[:_MAX_SWAPS_IN_PROMPT]


def build_messages(context: _Context) -> list[ChatMessage]:
    """Assemble the system prompt and the task, restrictions, swaps and references.

    Args:
        context: The request's context.

    Returns:
        The system and user messages.
    """
    request = context.request
    lines = []
    if context.base is not None:
        lines.append(
            "Task: adapt the base recipe below. Keep its character and change only what the "
            "restrictions, the fridge or the idea require."
        )
    else:
        lines.append("Task: invent a new recipe.")
    if request.ingredients:
        rule = (
            "use ONLY these (plus staples: salt, pepper, oil, water, sugar)"
            if request.only_fridge and request.assume_staples
            else "use ONLY these"
            if request.only_fridge
            else "build the dish around these"
        )
        lines.append(f"Fridge ({rule}): {', '.join(request.ingredients)}")
    if request.idea:
        lines.append(f"Idea: {request.idea}")
    lines.append(f"Restrictions: {context.constraints.describe()}")
    lines.append(f"Servings: {request.servings}")
    if request.max_prep_minutes is not None:
        lines.append(f"Time limit: at most {request.max_prep_minutes} minutes in total")
    swaps = prompt_swaps(context)
    if swaps:
        rendered = "; ".join(
            f"{swap.original} -> {swap.substitute or 'leave out'}" for swap in swaps
        )
        lines.append(f"Safe swaps: {rendered}")
    if context.base is not None:
        block = _recipe_block(context.base, method_chars=_MAX_BASE_METHOD_CHARS)
        lines.append(f"\nBase recipe:\n{block}")
    if context.references:
        blocks = "\n\n".join(
            f"[{number}] " + _recipe_block(ref.recipe, method_chars=_MAX_REFERENCE_METHOD_CHARS)
            for number, ref in enumerate(context.references, start=1)
        )
        lines.append(f"\nReferences:\n\n{blocks}")
    return [ChatMessage("system", SYSTEM_PROMPT), ChatMessage("user", "\n".join(lines))]


def repair_messages(
    messages: Sequence[ChatMessage], reply: str, problems: Sequence[str]
) -> list[ChatMessage]:
    """Continue the conversation with the model's reply and what failed validation.

    Args:
        messages: The conversation so far.
        reply: The model's last reply.
        problems: What the reply failed on.

    Returns:
        The conversation, ending with the request to fix the problems.
    """
    listed = "\n".join(f"- {problem}" for problem in problems)
    return [
        *messages,
        ChatMessage("assistant", reply),
        ChatMessage(
            "user",
            f"Your recipe failed these checks:\n{listed}\n"
            "Fix every problem and return the complete corrected recipe as JSON. "
            "Don't mention restricted ingredients anywhere.",
        ),
    ]


# --- Conversion and validation ------------------------------------------------------


def _clip(value: str | None, limit: int) -> str:
    """Collapse whitespace in a string from the model and cut it.

    Args:
        value: The text, if any.
        limit: Maximum length.

    Returns:
        The cleaned text ("" for none).
    """
    return " ".join((value or "").split())[:limit]


def _clean_name(value: str | None) -> str | None:
    """Normalize an ingredient name from the model.

    Args:
        value: The name as the model wrote it.

    Returns:
        The normalized, length-capped name, or `None` if blank.
    """
    return normalize_ingredient_name(value or "")[:_MAX_NAME] or None


def from_reply(reply: _LLMRecipe, context: _Context) -> InventedRecipe:
    """Turn the model's reply into an `InventedRecipe` (cleaned, deduplicated, capped).

    Args:
        reply: The parsed reply.
        context: The request's context.

    Returns:
        The recipe; category and area come from the base recipe when adapting.

    Raises:
        ValidationError: If nothing usable is left (no title, ingredients or steps).
    """
    ingredients: list[InventedIngredient] = []
    for item in reply.ingredients[:_MAX_LLM_INGREDIENTS]:
        name = _clean_name(item.name)
        if name is None or any(line.name == name for line in ingredients):
            continue
        quantity = item.quantity if item.quantity is not None and item.quantity > 0 else None
        unit = _clip(item.unit, _MAX_UNIT) or None
        ingredients.append(
            InventedIngredient(name=name, quantity=quantity, unit=unit, have=context.has(name))
        )
    base = context.base
    servings = reply.servings if reply.servings and 1 <= reply.servings <= 12 else None
    return InventedRecipe(
        title=_clip(reply.title, _MAX_TITLE),
        summary=_clip(reply.summary, _MAX_SUMMARY),
        category=(base.category if base else None) or _clip(reply.category, 40) or None,
        area=(base.area if base else None) or _clip(reply.area, 40) or None,
        servings=servings or context.request.servings,
        ingredients=ingredients,
        steps=[_clip(step, _MAX_STEP) for step in reply.steps[:_MAX_LLM_STEPS]],
    )


def _llm_substitutions(reply: _LLMRecipe, context: _Context) -> list[Substitution]:
    """Keep the model's substitutions that are plausible and safe.

    A substitute that breaks the restrictions is dropped; when adapting, so is a change
    of an ingredient the base recipe doesn't have.

    Args:
        reply: The parsed reply.
        context: The request's context.

    Returns:
        The kept substitutions.
    """
    kept = []
    for item in reply.substitutions[:_MAX_LLM_SUBSTITUTIONS]:
        original = _clean_name(item.original)
        substitute = _clean_name(item.substitute)
        if original is None or original == substitute:
            continue
        if context.base is not None:
            original = find_ingredient(_names(context.base), original)
            if original is None:
                continue
        if substitute is not None and context.constraints.reasons(substitute):
            continue
        kept.append(
            Substitution(
                original=original,
                substitute=substitute,
                reason=_clip(item.reason, _MAX_REASON),
                source="llm",
            )
        )
    return kept


def as_recipe(draft: InventedRecipe) -> Recipe:
    """Build a transient (never saved) ORM recipe for the nutrition and prep-time estimators.

    Args:
        draft: The invented recipe.

    Returns:
        An unsaved recipe with the same title, steps and ingredient lines.
    """
    return Recipe(
        title=draft.title,
        instructions=draft.instructions(),
        ingredients=[
            RecipeIngredient(
                ingredient=Ingredient(name=item.name), quantity=item.quantity, unit=item.unit
            )
            for item in draft.ingredients
        ],
    )


def validate(draft: InventedRecipe, context: _Context) -> _Check:
    """Check a recipe against the request: hard constraints first, then soft goals.

    Args:
        draft: The recipe to check.
        context: The request's context.

    Returns:
        The issues (hard constraints) and warnings (prep time, fridge use).
    """
    check = _Check()
    constraints = context.constraints
    for violation in constraints.violations(item.name for item in draft.ingredients):
        check.issues.append(f"ingredient {violation}")
    for label, text in (("title", draft.title), ("summary", draft.summary)):
        for violation in constraints.text_violations(text):
            check.issues.append(f'{label} mentions "{violation.ingredient}" ({violation.reason})')
    for number, step in enumerate(draft.steps, start=1):
        for violation in constraints.text_violations(step):
            check.issues.append(
                f'step {number} mentions "{violation.ingredient}" ({violation.reason})'
            )
    if not draft.title:
        check.issues.append("the recipe has no title")
    if len(draft.ingredients) < _MIN_INGREDIENTS:
        check.issues.append(f"list at least {_MIN_INGREDIENTS} ingredients")
    if len(draft.steps) < _MIN_STEPS:
        check.issues.append(f"write at least {_MIN_STEPS} steps")

    request = context.request
    if request.max_prep_minutes is not None:
        minutes = estimate_prep_time(as_recipe(draft)).total_minutes
        if minutes > request.max_prep_minutes:
            check.warnings.append(
                f"takes about {minutes} min, over the {request.max_prep_minutes}-minute limit"
            )
    if request.only_fridge:
        extra = [item.name for item in draft.ingredients if not context.has(item.name)]
        if extra:
            check.warnings.append(f"needs ingredients not in the fridge: {', '.join(extra)}")
    elif request.ingredients and not any(context.has(i.name) for i in draft.ingredients):
        check.warnings.append("uses none of the fridge ingredients")
    return check


# --- Rule-based adaptation ----------------------------------------------------------


def _mention_pattern(name: str) -> re.Pattern[str]:
    """Build a regex for an ingredient name in free text.

    Args:
        name: The ingredient name.

    Returns:
        A case-insensitive pattern matching the name, allowing plural endings.
    """
    words = [re.escape(word) for word in name.split()]
    body = r"\s+".join(f"{word}(?:e?s)?" for word in words)
    return re.compile(rf"\b{body}\b", re.IGNORECASE)


def _same_case(found: str, replacement: str, *, title: bool) -> str:
    """Case a replacement like the text it replaces.

    Args:
        found: The matched text.
        replacement: The substitute.
        title: Whether the text is a title (Title Case) or prose (first letter only).

    Returns:
        The replacement, capitalized if `found` was.
    """
    if not found[:1].isupper():
        return replacement
    return replacement.title() if title else replacement[:1].upper() + replacement[1:]


def _replace_restricted(
    text: str, name: str, replacement: str, constraints: DietaryConstraints, *, title: bool
) -> str:
    """Replace the mentions of `name` in `text` that are restricted in their context.

    A mention is judged with the two words before it, so "coconut cream" and "peanut
    butter" stay when cream or butter are swapped, and so does an earlier substitute.

    Args:
        text: Title, summary or step.
        name: The ingredient to replace.
        replacement: Its substitute ("" to remove it).
        constraints: The restrictions that decide what is restricted.
        title: Whether `text` is a title.

    Returns:
        The text with the restricted mentions replaced.
    """

    def substitute(match: re.Match[str]) -> str:
        """Replace the match if it's restricted together with its preceding words.

        Args:
            match: A mention of the ingredient.

        Returns:
            The replacement, or the mention unchanged.
        """
        before = text[: match.start()].split()[-2:]
        found = match.group(0)
        window = " ".join([*before, found])
        if not constraints.reasons(window):
            return found
        return _same_case(found, replacement, title=title)

    return _mention_pattern(name).sub(substitute, text)


def _rewrite(
    text: str, swaps: Sequence[Swap], constraints: DietaryConstraints, *, title: bool = False
) -> str:
    """Replace mentions of swapped ingredients in `text` with their substitutes.

    The full name is replaced first ("double cream"), then each of its words that is
    restricted on its own ("the cream"). Left-out ingredients are simply removed.

    Args:
        text: Title, summary or step.
        swaps: The planned swaps.
        constraints: The restrictions that decide what is restricted.
        title: Whether `text` is a title.

    Returns:
        The rewritten text, with dangling punctuation and connectives tidied.
    """
    for swap in swaps:
        replacement = swap.substitute or ""
        text = _replace_restricted(text, swap.original, replacement, constraints, title=title)
        for word in swap.original.split():
            if word != swap.original and constraints.reasons(word):
                text = _replace_restricted(text, word, replacement, constraints, title=title)
    text = re.sub(r"\s+([,.;:!?])", r"\1", text)
    text = re.sub(r"\b(?:the|and|with|or)\s*([,.;:!?])", r"\1", text, flags=re.IGNORECASE)
    return " ".join(text.split())


def apply_rules(
    draft: InventedRecipe, context: _Context
) -> tuple[InventedRecipe, list[Substitution]]:
    """Make a recipe compliant with the substitution rules.

    Restricted ingredients are swapped for their first safe alternative (or left out) and
    their mentions in the title, summary and steps are rewritten; a step that still names
    a restricted food is dropped. The result still has to pass `validate`.

    Args:
        draft: The recipe to adapt.
        context: The request's context.

    Returns:
        The adapted recipe and the substitutions made to its ingredients.
    """
    constraints = context.constraints
    swaps = plan_swaps([item.name for item in draft.ingredients], constraints)
    # Restricted foods named only in the text get swapped there too.
    named = {swap.original for swap in swaps}
    texts = [draft.title, draft.summary, *draft.steps]
    for text in texts:
        for violation in constraints.text_violations(text):
            phrase = normalize_ingredient_name(violation.ingredient)
            for word in phrase.split():
                if word not in named and constraints.reasons(word):
                    named.add(word)
                    swaps.extend(plan_swaps([word], constraints))
    replaced = {swap.original: swap.substitute for swap in swaps}

    ingredients: list[InventedIngredient] = []
    for item in draft.ingredients:
        name = replaced.get(item.name, item.name)
        if name is None or any(line.name == name for line in ingredients):
            continue
        changed = item.name in replaced
        ingredients.append(
            InventedIngredient(
                name=name,
                quantity=item.quantity,
                unit=item.unit,
                have=context.has(name) if changed else item.have,
            )
        )
    steps = [_rewrite(step, swaps, constraints) for step in draft.steps]
    steps = [step for step in steps if step and not constraints.text_violations(step)]
    title = _rewrite(draft.title, swaps, constraints, title=True)
    if not title or constraints.text_violations(title):
        title = "Adapted recipe"
    summary = _rewrite(draft.summary, swaps, constraints)
    if constraints.text_violations(summary):
        summary = ""
    category = draft.category
    if category and constraints.text_violations(category):
        # "Chicken" or "Beef" no longer describes a vegetarian variant.
        diet = constraints.diet
        category = diet.value.capitalize() if diet else None
    adapted = draft.model_copy(
        update={
            "title": title,
            "summary": summary,
            "category": category,
            "ingredients": ingredients or draft.ingredients,
            "steps": steps or draft.steps,
        }
    )
    substitutions = [
        Substitution(
            original=swap.original, substitute=swap.substitute, reason=swap.reason, source="rules"
        )
        for swap in swaps
        if swap.original in {item.name for item in draft.ingredients}
    ]
    return adapted, substitutions


def from_stored(recipe: Recipe, context: _Context) -> InventedRecipe | None:
    """Convert a stored recipe into an `InventedRecipe` for the fallback.

    Args:
        recipe: The recipe, with its ingredients loaded.
        context: The request's context.

    Returns:
        The recipe, or `None` if it has no ingredients or steps.
    """
    ingredients = [
        InventedIngredient(
            name=item.ingredient.name,
            quantity=item.quantity if item.quantity and item.quantity > 0 else None,
            unit=item.unit,
            have=context.has(item.ingredient.name),
        )
        for item in recipe.ingredients
    ]
    steps = split_steps(recipe.instructions)
    if not ingredients or not steps:
        return None
    return InventedRecipe(
        title=recipe.title,
        summary="",
        category=recipe.category,
        area=recipe.area,
        tags=list(recipe.tags or [])[:10],
        servings=estimate_recipe(recipe).servings,
        ingredients=ingredients[:40],
        steps=steps[:30],
    )


# --- Orchestration ------------------------------------------------------------------


async def _generate(
    chat_model: ChatModel, context: _Context, rejected: list[str]
) -> tuple[_Candidate | None, _Candidate | None, int]:
    """Ask the model for a recipe, repairing it while validation fails.

    Args:
        chat_model: The chat model.
        context: The request's context.
        rejected: Receives the problems of every rejected draft.

    Returns:
        `(accepted, last_draft, attempts)`: the first draft that passed every hard check
        (preferring one without warnings), the last structurally valid draft (for
        rule-based adaptation), and how many drafts were requested.

    Raises:
        LLMError: If the model can't be reached (unlike a bad reply, not recoverable).
    """
    messages = build_messages(context)
    schema = reply_schema(len(context.references))
    accepted: _Candidate | None = None
    last: _Candidate | None = None
    attempts = 0
    for attempt in range(settings.invention_max_repairs + 1):
        attempts += 1
        raw = await chat_model.chat(
            messages, json_schema=schema, max_tokens=settings.invention_max_tokens
        )
        try:
            reply = _LLMRecipe.model_validate_json(raw)
            draft = from_reply(reply, context)
        except ValidationError:
            logger.warning("Recipe invention: invalid reply (attempt %s)", attempt + 1)
            problems = ["the reply wasn't a complete recipe in the JSON schema"]
        else:
            check = validate(draft, context)
            last = _Candidate(
                draft, _llm_substitutions(reply, context), reply.inspired_by, check, attempts
            )
            fewer_warnings = accepted is None or len(check.warnings) < len(accepted.check.warnings)
            if check.passed and fewer_warnings:
                accepted = last
            if check.passed and not check.warnings:
                break
            problems = check.issues + check.warnings
        rejected.extend(f"draft {attempt + 1}: {problem}" for problem in problems)
        messages = repair_messages(messages, raw, problems)
    return accepted, last, attempts


def _fallback(context: _Context) -> _Candidate | None:
    """Make the base recipe or a retrieved one compliant by the rules.

    Every candidate is tried; the first that passes with the fewest warnings wins.

    Args:
        context: The request's context.

    Returns:
        The best compliant candidate, or `None` if none passes.
    """
    stored = [context.base] if context.base is not None else []
    stored.extend(ref.recipe for ref in context.pool)
    best: _Candidate | None = None
    for recipe in stored:
        draft = from_stored(recipe, context)
        if draft is None:
            continue
        adapted, substitutions = apply_rules(draft, context)
        check = validate(adapted, context)
        if not check.passed:
            continue
        if best is None or len(check.warnings) < len(best.check.warnings):
            best = _Candidate(adapted, substitutions, [], check)
        if not check.warnings:
            break
    return best


def _choose(
    context: _Context, accepted: _Candidate | None, last: _Candidate | None, rejected: list[str]
) -> tuple[_Candidate, Strategy]:
    """Pick the result: the model's accepted draft, else the fallbacks in order.

    Args:
        context: The request's context.
        accepted: The model's accepted draft, if any.
        last: The model's last structurally valid draft, if any.
        rejected: Receives the problems of rejected candidates.

    Returns:
        The chosen candidate and how it was obtained.

    Raises:
        InventionFailedError: If no candidate passes the hard checks.
    """
    if accepted is not None:
        return accepted, "llm" if accepted.attempt == 1 else "llm_repaired"
    if last is not None:
        adapted, rule_swaps = apply_rules(last.recipe, context)
        check = validate(adapted, context)
        if check.passed:
            substitutions = [*last.substitutions, *rule_swaps]
            return _Candidate(adapted, substitutions, last.inspired_by, check), "rule_adapted"
        rejected.extend(f"rule-adapted draft: {problem}" for problem in check.issues)
    fallback = _fallback(context)
    if fallback is None:
        raise InventionFailedError(rejected[-3:])
    return fallback, "retrieved_fallback"


def _source(context: _Context, used: Sequence[int]) -> list[InventionSource]:
    """List the reference recipes given to the model.

    Args:
        context: The request's context.
        used: Numbers of the references the model says it drew on.

    Returns:
        The references, marking the ones it drew on.
    """
    return [
        InventionSource(
            recipe_id=ref.recipe.id,
            title=ref.recipe.title,
            similarity=round(ref.similarity, 4),
            used=number in used,
        )
        for number, ref in enumerate(context.references, start=1)
    ]


async def invent_recipe(
    db: AsyncSession, request: InventionRequest, embedder: Embedder, chat_model: ChatModel
) -> InventionResponse:
    """Invent (or adapt) a recipe that satisfies every restriction of the request.

    Args:
        db: Database session.
        request: Fridge contents, idea or base recipe, restrictions and servings.
        embedder: Embedding model for retrieval.
        chat_model: Chat model that writes the recipe.

    Returns:
        The recipe with nutrition, prep time, sources, substitutions and validation report.

    Raises:
        RecipeNotFoundError: If `base_recipe_id` doesn't exist.
        InventionFailedError: If neither the model nor any fallback yields a valid recipe.
        LLMError: If embedding fails or the chat model is unavailable.
    """
    context = await _build_context(db, request, embedder)
    rejected: list[str] = []
    accepted, last, attempts = await _generate(chat_model, context, rejected)
    chosen, strategy = _choose(context, accepted, last, rejected)

    recipe = chosen.recipe
    nutrition = estimate_recipe(as_recipe(recipe))
    base = context.base
    return InventionResponse(
        recipe=recipe,
        strategy=strategy,
        substitutions=chosen.substitutions,
        used_ingredients=[item.name for item in recipe.ingredients if context.has(item.name)],
        missing_ingredients=[
            item.name for item in recipe.ingredients if not context.has(item.name)
        ],
        per_serving=nutrition.total.scaled(1 / recipe.servings).rounded(),
        nutrition_coverage=nutrition.coverage,
        prep_minutes=estimate_prep_time(as_recipe(recipe)).total_minutes,
        base_recipe=(
            InventionSource(recipe_id=base.id, title=base.title, similarity=1.0, used=True)
            if base is not None
            else None
        ),
        sources=_source(context, chosen.inspired_by),
        validation=ValidationReport(
            passed=True, attempts=attempts, rejected=rejected, warnings=chosen.check.warnings
        ),
        model=chat_model.chat_model if strategy != "retrieved_fallback" else None,
    )


async def save_invention(db: AsyncSession, recipe: InventedRecipe, embedder: Embedder) -> int:
    """Store an invented recipe in the knowledge base and index it (best effort).

    Args:
        db: Database session.
        recipe: The invented recipe.
        embedder: Embedding model used to index it.

    Returns:
        The new recipe's id.
    """
    stored, _ = await crud.recipe.upsert_external_recipe(
        db,
        ExternalRecipe(
            source=INVENTED_SOURCE,
            external_id=uuid.uuid4().hex,
            title=recipe.title,
            instructions=recipe.instructions(),
            category=recipe.category,
            area=recipe.area,
            tags=recipe.tags,
            ingredients=[
                ExternalIngredient(name=item.name, quantity=item.quantity, unit=item.unit)
                for item in recipe.ingredients
            ],
        ),
    )
    recipe_id = stored.id
    await try_index_recipe(db, recipe_id, embedder)
    return recipe_id
