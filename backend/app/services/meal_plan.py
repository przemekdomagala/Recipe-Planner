"""AI weekly meal plans: RAG retrieval, an LLM draft, then deterministic validation.

Pipeline (the same shape as the fridge suggestions):

1. **Retrieve** a candidate pool with `recipe_search`, one query per meal slot (breakfast,
   lunch, dinner), phrased with the diet, the preferences and the ingredients to use up.
2. **Analyze** each candidate deterministically: dietary conflicts and the prep-time limit
   are hard constraints (such recipes are excluded); nutrition per serving
   (`app.services.nutrition`), perishable ingredients and how well it suits each slot are
   what the plan is optimized on.
3. **Generate**: the chat model drafts the plan from the numbered candidates, as JSON
   matching a schema (valid days, slots and recipe numbers only).
4. **Validate and adjust**, where the rules decide: picks that repeat a recipe too often
   or twice on one day are dropped, empty slots are filled, and a local search swaps
   meals while that improves the plan's objective: closeness to the daily goals (after
   scaling each day's portions), food waste (perishables only one meal uses), use of what
   the user already has, slot fit and variety. The model's picks get a small bonus, so
   they're only replaced for a real improvement; every replacement is reported.

If the model's reply isn't valid JSON for the schema, the optimizer plans every meal, so
a small or misbehaving model degrades the plan's quality, never its constraints.
"""

import logging
from collections import Counter
from collections.abc import Callable, Sequence
from copy import deepcopy
from dataclasses import dataclass
from datetime import date, timedelta
from typing import Any, Final

from pydantic import BaseModel, Field, ValidationError
from sqlalchemy.ext.asyncio import AsyncSession

from app import crud
from app.core.config import settings
from app.core.exceptions import NoRecipesFitError
from app.models import MealPlan, MealPlanEntry, Recipe
from app.schemas import (
    ExcludedRecipe,
    MealPlanRead,
    MealPlanRequest,
    MealSlot,
    NutritionGoals,
    PlanDay,
    PlannedMeal,
    RecipeSearchRequest,
)
from app.schemas import Nutrients as NutrientsOut
from app.schemas.meal_plan import MealSource
from app.schemas.nutrition import SLOT_ORDER
from app.services.dietary import DietaryConstraints
from app.services.ingredient_text import find_ingredient
from app.services.llm import ChatMessage, ChatModel, Embedder
from app.services.nutrition import Nutrients, estimate_recipe, is_perishable, match_food, total
from app.services.prep_time import PrepTime, estimate_prep_time
from app.services.recipe_search import search_recipes
from app.services.shopping import PlannedRecipe, shopping_list

logger = logging.getLogger(__name__)

# --- Slot fit ------------------------------------------------------------------------

_MAINS: Final = frozenset(
    {"beef", "chicken", "lamb", "pork", "seafood", "pasta", "goat", "vegetarian", "vegan"}
)
_LIGHT: Final = frozenset({"side", "starter", "miscellaneous"})
_BREAKFAST_TAGS: Final = frozenset({"breakfast", "brunch"})
_SLOT_QUERY: Final = {
    MealSlot.BREAKFAST: "Breakfast recipe",
    MealSlot.LUNCH: "Light lunch recipe",
    MealSlot.DINNER: "Dinner main course recipe",
}
# A recipe is listed as "good for" a slot in the prompt from this fit on.
_GOOD_FIT: Final = 0.7


def slot_fit(recipe: Recipe, slot: MealSlot) -> float:
    """How well a recipe suits a meal slot (0-1), from its category and tags."""
    category = (recipe.category or "").lower()
    breakfast = category == "breakfast" or bool(
        _BREAKFAST_TAGS.intersection(tag.lower() for tag in recipe.tags)
    )
    if slot is MealSlot.BREAKFAST:
        if breakfast:
            return 1.0
        if category == "dessert":
            return 0.2
        return 0.4 if category in _LIGHT | {"vegetarian", "vegan", ""} else 0.15
    if breakfast:
        return 0.4 if slot is MealSlot.LUNCH else 0.2
    if category == "dessert":
        return 0.1
    if category in _LIGHT:
        return 0.8 if slot is MealSlot.LUNCH else 0.6
    return 1.0 if category in _MAINS else 0.7


# --- Candidates ----------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class PlanCandidate:
    """A retrieved recipe that satisfies the hard constraints, analyzed for planning."""

    recipe: Recipe
    per_serving: Nutrients
    coverage: float
    prep: PrepTime
    # Perishable foods (lexicon names, so "baby spinach" and "spinach" are one food).
    perishables: frozenset[str]
    # Items of the request's `use_up` that the recipe uses.
    uses_up: frozenset[str]
    fit: dict[MealSlot, float]
    similarity: dict[MealSlot, float]

    @property
    def id(self) -> int:
        """The recipe id."""
        return self.recipe.id


def analyze(
    recipe: Recipe, request: MealPlanRequest, similarity: dict[MealSlot, float]
) -> PlanCandidate:
    """Analyze a recipe (ingredients loaded) for the plan."""
    names = [line.ingredient.name for line in recipe.ingredients]
    perishables = frozenset(
        food.name for name in names if is_perishable(name) and (food := match_food(name))
    )
    nutrition = estimate_recipe(recipe)
    return PlanCandidate(
        recipe=recipe,
        per_serving=nutrition.per_serving,
        coverage=nutrition.coverage,
        prep=estimate_prep_time(recipe),
        perishables=perishables,
        uses_up=frozenset(item for item in request.use_up if find_ingredient(names, item)),
        fit={slot: slot_fit(recipe, slot) for slot in request.slots},
        similarity=similarity,
    )


def build_query(request: MealPlanRequest, slot: MealSlot) -> str:
    """Retrieval query for one slot, phrased like a recipe overview chunk."""
    query = _SLOT_QUERY[slot]
    if request.diet:
        query = f"{request.diet.value.capitalize()} {query.lower()}"
    if request.use_up:
        query += f" with ingredients: {', '.join(request.use_up)}"
    return f"{query}\n{request.preferences}" if request.preferences else query


# --- Objective -----------------------------------------------------------------------

Cell = tuple[int, MealSlot]
Grid = dict[Cell, PlanCandidate]

_PORTIONS: Final = (0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0)
_WEIGHTS: Final = {
    "nutrition": 1.0,
    "waste": 0.3,
    "use_up": 0.4,
    "fit": 1.0,
    "variety": 0.3,
    "similarity": 0.2,
    "draft": 0.5,
    "empty": 3.0,
}
_REASONS: Final = {
    "nutrition": "closer to your daily goals",
    "waste": "shares fresh ingredients with other meals",
    "use_up": "uses up what you have",
    "fit": "better suited to the meal",
    "variety": "more variety",
    "similarity": "closer to your preferences",
}
_MAX_PASSES: Final = 4
_EPSILON: Final = 1e-6


def portion_factor(kcal: float, goal_kcal: float | None) -> float:
    """Servings multiplier bringing a day's kcal closest to the goal (0.5-2, in quarters)."""
    if goal_kcal is None or kcal <= 0:
        return 1.0
    return min(_PORTIONS, key=lambda portion: abs(portion - goal_kcal / kcal))


def _deviation(amount: Nutrients, goals: NutritionGoals) -> float:
    """Mean relative distance of `amount` from the set goals (each capped at 1)."""
    pairs = [
        (amount.kcal, goals.kcal),
        (amount.protein_g, goals.protein_g),
        (amount.carbs_g, goals.carbs_g),
        (amount.fat_g, goals.fat_g),
    ]
    distances = [min(abs(value - goal) / goal, 1.0) for value, goal in pairs if goal]
    return sum(distances) / len(distances) if distances else 0.0


@dataclass(frozen=True, slots=True)
class _Planner:
    """The plan's shape and preferences; scores grids of meals."""

    days: int
    slots: tuple[MealSlot, ...]
    goals: NutritionGoals
    use_up: frozenset[str]
    max_repeats: int

    @property
    def cells(self) -> list[Cell]:
        """Every (day, slot) of the plan, in order."""
        return [(day, slot) for day in range(self.days) for slot in self.slots]

    def day_meals(self, grid: Grid, day: int) -> list[PlanCandidate]:
        """The planned meals of one day."""
        return [grid[(day, slot)] for slot in self.slots if (day, slot) in grid]

    def factor(self, grid: Grid, day: int) -> float:
        """The portion multiplier of one day."""
        kcal = sum(meal.per_serving.kcal for meal in self.day_meals(grid, day))
        return portion_factor(kcal, self.goals.kcal)

    def components(self, grid: Grid, draft: Grid) -> dict[str, float]:
        """The objective's terms (lower is better, except the subtracted rewards)."""
        cells = len(self.cells)
        nutrition = 0.0
        for day in range(self.days):
            meals = self.day_meals(grid, day)
            day_total = total(meal.per_serving for meal in meals)
            nutrition += _deviation(day_total.scaled(self.factor(grid, day)), self.goals)
        meals = list(grid.values())
        # Per distinct recipe: cooking the same recipe again doesn't "share" its ingredients.
        distinct = {meal.id: meal for meal in meals}.values()
        food_uses = Counter(food for meal in distinct for food in meal.perishables)
        single_use = sum(1 for food, uses in food_uses.items() if uses == 1)
        used_up: set[str] = set()
        for meal in meals:
            used_up |= meal.uses_up
        repeats = Counter(meal.id for meal in meals)
        return {
            "nutrition": nutrition / self.days,
            "waste": single_use / cells,
            "use_up": -(len(used_up) / len(self.use_up)) if self.use_up else 0.0,
            "fit": sum(1 - meal.fit[slot] for (_, slot), meal in grid.items()) / cells,
            "variety": sum(count - 1 for count in repeats.values()) / cells,
            "similarity": -sum(meal.similarity.get(slot, 0.0) for (_, slot), meal in grid.items())
            / cells,
            "draft": -sum(1 for cell, meal in grid.items() if draft.get(cell) is meal) / cells,
            "empty": (cells - len(grid)) / cells,
        }

    def score(self, grid: Grid, draft: Grid) -> float:
        """The weighted objective (lower is better)."""
        return sum(_WEIGHTS[name] * value for name, value in self.components(grid, draft).items())

    def allows(self, grid: Grid, cell: Cell, candidate: PlanCandidate) -> bool:
        """Whether `candidate` may go into `cell` (no repeat on a day, at most `max_repeats`)."""
        others = {other: meal for other, meal in grid.items() if other != cell}
        if any(meal.id == candidate.id and day == cell[0] for (day, _), meal in others.items()):
            return False
        return sum(1 for meal in others.values() if meal.id == candidate.id) < self.max_repeats

    def best_for(
        self, grid: Grid, draft: Grid, cell: Cell, pool: Sequence[PlanCandidate]
    ) -> tuple[PlanCandidate | None, float]:
        """The allowed candidate scoring best in `cell`, and that score."""
        best: PlanCandidate | None = None
        best_score = float("inf")
        for candidate in pool:
            if not self.allows(grid, cell, candidate):
                continue
            score = self.score({**grid, cell: candidate}, draft)
            if score < best_score - _EPSILON:
                best, best_score = candidate, score
        return best, best_score

    def reason(self, before: Grid, after: Grid, draft: Grid) -> str:
        """Why a swap helped: the term that improved the most."""
        old, new = self.components(before, draft), self.components(after, draft)
        gains = {name: _WEIGHTS[name] * (old[name] - new[name]) for name in _REASONS}
        return _REASONS[max(gains, key=lambda name: gains[name])]


# --- LLM -----------------------------------------------------------------------------

SYSTEM_PROMPT = """\
You are the meal-planning assistant of a recipe app. Draft a meal plan from the numbered
candidate recipes ONLY. They already respect the user's allergies, diet and time limit.
- Plan every requested meal of every day: exactly one recipe per day and meal.
- Use recipes for the meals they're "good for" (no dessert for dinner).
- Aim for the daily goals: add up the kcal and macros of a day's meals (per serving).
- Vary the week: never the same recipe twice on one day, and respect the repeat limit.
- Reduce food waste: prefer recipes that share fresh ingredients, and use the
  ingredients the user wants to use up.
- "summary": at most two short sentences about the plan, in the language of the user's
  preferences (English if there are none)."""

_MAX_SUMMARY_CHARS = 300


class _LLMMeal(BaseModel):
    """One meal drafted by the model."""

    day: int
    slot: MealSlot
    recipe: int


class _LLMPlan(BaseModel):
    """The structured reply the model is asked for."""

    meals: list[_LLMMeal]
    summary: str = Field(default="", json_schema_extra={"maxLength": _MAX_SUMMARY_CHARS})


_BASE_SCHEMA = _LLMPlan.model_json_schema()


def reply_schema(candidates: int, days: int, slots: Sequence[MealSlot]) -> dict[str, Any]:
    """JSON schema for the reply: valid days, slots and recipe numbers only."""
    schema = deepcopy(_BASE_SCHEMA)
    schema["properties"]["meals"]["maxItems"] = days * len(slots)
    schema["$defs"]["MealSlot"]["enum"] = [slot.value for slot in slots]
    meal = schema["$defs"]["_LLMMeal"]["properties"]
    meal["day"]["enum"] = list(range(1, days + 1))
    meal["recipe"]["enum"] = list(range(1, candidates + 1))
    return schema


def _format_goals(goals: NutritionGoals) -> str:
    """Goals for the prompt, e.g. `2000 kcal, 50 g protein`."""
    parts = [f"{goals.kcal:.0f} kcal"] if goals.kcal else []
    for value, label in ((goals.protein_g, "protein"), (goals.carbs_g, "carbs")):
        if value is not None:
            parts.append(f"{value:.0f} g {label}")
    if goals.fat_g is not None:
        parts.append(f"{goals.fat_g:.0f} g fat")
    return ", ".join(parts) or "none"


def build_messages(
    request: MealPlanRequest,
    start: date,
    goals: NutritionGoals,
    constraints: DietaryConstraints,
    candidates: Sequence[PlanCandidate],
) -> list[ChatMessage]:
    """Assemble the system prompt and the plan's requirements with numbered candidates."""
    blocks = []
    for number, candidate in enumerate(candidates, start=1):
        recipe, n = candidate.recipe, candidate.per_serving
        meta = ", ".join(part for part in (recipe.category, recipe.area) if part)
        good_for = [slot.value for slot, fit in candidate.fit.items() if fit >= _GOOD_FIT]
        lines = [
            f"[{number}] {recipe.title}" + (f" ({meta})" if meta else ""),
            f"Per serving: {n.kcal:.0f} kcal, protein {n.protein_g:.0f} g, "
            f"carbs {n.carbs_g:.0f} g, fat {n.fat_g:.0f} g; about {candidate.prep.total_minutes}"
            " min",
            f"Good for: {', '.join(good_for) or 'any meal (not ideal)'}",
        ]
        if candidate.perishables:
            lines.append(f"Fresh: {', '.join(sorted(candidate.perishables))}")
        if candidate.uses_up:
            lines.append(f"Uses up: {', '.join(sorted(candidate.uses_up))}")
        blocks.append("\n".join(lines))
    end = start + timedelta(days=request.days - 1)
    user_prompt = (
        f"Days: {request.days} ({start.isoformat()} to {end.isoformat()})\n"
        f"Meals per day: {', '.join(slot.value for slot in request.slots)}\n"
        f"Daily goals: {_format_goals(goals)}\n"
        f"Restrictions (already applied): {constraints.describe()}\n"
        + (f"Preferences: {request.preferences}\n" if request.preferences else "")
        + (f"Use up: {', '.join(request.use_up)}\n" if request.use_up else "")
        + f"A recipe may appear at most {request.max_repeats} times.\n\n"
        "Candidates:\n\n" + "\n\n".join(blocks)
    )
    return [ChatMessage("system", SYSTEM_PROMPT), ChatMessage("user", user_prompt)]


async def _ask_model(
    chat_model: ChatModel, messages: Sequence[ChatMessage], schema: dict[str, Any]
) -> _LLMPlan | None:
    """Ask for a structured draft; `None` if the reply doesn't match the schema.

    Raises:
        LLMError: If the model can't be reached (unlike a bad reply, this isn't recoverable).
    """
    raw = await chat_model.chat(
        messages, json_schema=schema, max_tokens=settings.meal_plan_max_tokens
    )
    try:
        return _LLMPlan.model_validate_json(raw)
    except ValidationError:
        logger.warning("Meal plan: invalid structured reply, planning without the model")
        return None


# --- Generation ----------------------------------------------------------------------


def _rank_key(slot: MealSlot) -> Callable[[PlanCandidate], float]:
    """Sort key ranking candidates for one slot by fit and retrieval similarity."""

    def key(candidate: PlanCandidate) -> float:
        """Fit plus similarity for `slot`."""
        return candidate.fit[slot] + candidate.similarity.get(slot, 0.0)

    return key


def _context(pool: Sequence[PlanCandidate], slots: Sequence[MealSlot]) -> list[PlanCandidate]:
    """The candidates for the prompt: the best per slot, taken in turns."""
    rankings = [sorted(pool, key=_rank_key(slot), reverse=True) for slot in slots]
    chosen: dict[int, PlanCandidate] = {}
    limit = min(settings.meal_plan_context_recipes, len(pool))
    position = 0
    while len(chosen) < limit:
        for ranking in rankings:
            if position < len(ranking) and len(chosen) < limit:
                chosen.setdefault(ranking[position].id, ranking[position])
        position += 1
    return list(chosen.values())


def _label(cell: Cell) -> str:
    """`Day 2 dinner`."""
    return f"Day {cell[0] + 1} {cell[1].value}"


def _apply_draft(
    reply: _LLMPlan, planner: _Planner, context: Sequence[PlanCandidate], notes: list[str]
) -> Grid:
    """The model's valid picks as a grid; rejected picks are explained in `notes`."""
    grid: Grid = {}
    for pick in reply.meals:
        cell = (pick.day - 1, pick.slot)
        if cell not in planner.cells or cell in grid or not 1 <= pick.recipe <= len(context):
            continue
        candidate = context[pick.recipe - 1]
        if planner.allows(grid, cell, candidate):
            grid[cell] = candidate
            continue
        same_day = any(m.id == candidate.id for m in planner.day_meals(grid, cell[0]))
        why = (
            "already planned that day"
            if same_day
            else f"would exceed the limit of {planner.max_repeats} per plan"
        )
        notes.append(f"{_label(cell)}: dropped {candidate.recipe.title} ({why}).")
    return grid


def _optimize(
    planner: _Planner, grid: Grid, draft: Grid, pool: Sequence[PlanCandidate]
) -> dict[Cell, str]:
    """Fill empty cells, then swap meals while the objective improves (in place).

    Returns:
        The reason of the last change of every changed cell.
    """
    reasons: dict[Cell, str] = {}
    for cell in planner.cells:
        if cell not in grid:
            best, _ = planner.best_for(grid, draft, cell, pool)
            if best is not None:
                grid[cell] = best
                reasons[cell] = "the draft left it empty"
    for _ in range(_MAX_PASSES):
        improved = False
        for cell in planner.cells:
            if cell not in grid:
                continue
            current = planner.score(grid, draft)
            others = [c for c in pool if c.id != grid[cell].id]
            best, score = planner.best_for(grid, draft, cell, others)
            if best is not None and score < current - _EPSILON:
                after = {**grid, cell: best}
                reasons[cell] = planner.reason(grid, after, draft)
                grid[cell] = best
                improved = True
        if not improved:
            break
    return reasons


async def generate_meal_plan(
    db: AsyncSession,
    request: MealPlanRequest,
    embedder: Embedder,
    chat_model: ChatModel,
    *,
    today: date | None = None,
) -> MealPlan:
    """Generate, validate and save a meal plan.

    Raises:
        NoRecipesFitError: If no retrieved recipe satisfies the restrictions.
        LLMError: If embedding fails or the chat model is unavailable.
    """
    start = request.start_date or today or date.today()
    goals = request.goals or await crud.tracking.get_goals(db)
    constraints = DietaryConstraints.from_request(request)

    similarity: dict[int, dict[MealSlot, float]] = {}
    for slot in request.slots:
        search = await search_recipes(
            db,
            RecipeSearchRequest(
                query=build_query(request, slot), limit=settings.meal_plan_candidates_per_slot
            ),
            embedder,
        )
        for hit in search.results:
            similarity.setdefault(hit.recipe_id, {})[slot] = max(hit.score, 0.0)
    recipes = await crud.recipe.get_recipes_by_ids(db, list(similarity))

    pool: list[PlanCandidate] = []
    excluded: list[ExcludedRecipe] = []
    for recipe in recipes:
        names = [line.ingredient.name for line in recipe.ingredients]
        reasons = list(dict.fromkeys(map(str, constraints.violations(names))))
        prep = estimate_prep_time(recipe)
        if request.max_prep_minutes is not None and prep.total_minutes > request.max_prep_minutes:
            reasons.append(
                f"takes about {prep.total_minutes} min (limit {request.max_prep_minutes})"
            )
        if reasons:
            excluded.append(
                ExcludedRecipe(recipe_id=recipe.id, title=recipe.title, reasons=reasons)
            )
        else:
            pool.append(analyze(recipe, request, similarity[recipe.id]))
    if not pool:
        raise NoRecipesFitError(len(recipes))

    planner = _Planner(
        days=request.days,
        slots=tuple(request.slots),
        goals=goals,
        use_up=frozenset(request.use_up),
        max_repeats=request.max_repeats,
    )
    context = _context(pool, request.slots)
    reply = await _ask_model(
        chat_model,
        build_messages(request, start, goals, constraints, context),
        reply_schema(len(context), request.days, request.slots),
    )
    notes: list[str] = []
    warnings: list[str] = []
    draft: Grid = {}
    if reply is not None:
        draft = _apply_draft(reply, planner, context, notes)
    else:
        warnings.append("The model's draft wasn't usable; the optimizer planned every meal.")

    grid = dict(draft)
    changes = _optimize(planner, grid, draft, pool)
    for cell in planner.cells:
        if cell not in changes or cell not in grid:
            continue
        before = draft.get(cell)
        if before is None:
            if reply is not None:
                notes.append(f"{_label(cell)}: added {grid[cell].recipe.title} ({changes[cell]}).")
        elif before.id != grid[cell].id:
            notes.append(
                f"{_label(cell)}: {before.recipe.title} → {grid[cell].recipe.title}"
                f" ({changes[cell]})."
            )

    empty = len(planner.cells) - len(grid)
    if empty:
        warnings.append(
            f"{empty} meal(s) couldn't be planned: too few recipes fit. Allow more repeats,"
            " relax the restrictions or import more recipes."
        )
    if len({meal.id for meal in grid.values()}) < len(grid):
        warnings.append(f"Only {len(pool)} recipe(s) fit, so some meals repeat.")
    coverage = [meal.coverage for meal in grid.values()]
    if coverage and sum(coverage) / len(coverage) < 0.8:
        warnings.append(
            "Nutrition is estimated from ingredient names; some ingredients weren't recognized,"
            " so the totals are likely too low."
        )

    plan = MealPlan(
        start_date=start,
        days=request.days,
        request=request.model_dump(mode="json"),
        goals=goals.model_dump(mode="json"),
        model=chat_model.chat_model if reply is not None else None,
        summary=(reply.summary.strip()[:_MAX_SUMMARY_CHARS] or None) if reply else None,
        adjustments=notes,
        warnings=warnings,
        excluded=[item.model_dump(mode="json") for item in excluded],
        meals=[
            MealPlanEntry(
                day=day + 1,
                slot=slot.value,
                position=SLOT_ORDER.index(slot),
                recipe_id=grid[(day, slot)].id,
                servings=planner.factor(grid, day),
                source="llm" if draft.get((day, slot)) is grid[(day, slot)] else "optimizer",
            )
            for day, slot in planner.cells
            if (day, slot) in grid
        ],
    )
    return await crud.meal_plan.create_plan(db, plan)


# --- Reading a saved plan ------------------------------------------------------------


def nutrients_out(amount: Nutrients) -> NutrientsOut:
    """The API representation, rounded."""
    rounded = amount.rounded()
    return NutrientsOut(
        kcal=rounded.kcal,
        protein_g=rounded.protein_g,
        carbs_g=rounded.carbs_g,
        fat_g=rounded.fat_g,
    )


def meal_nutrition(recipe: Recipe, servings: float) -> Nutrients:
    """Estimated nutrition of `servings` of a recipe (ingredients loaded)."""
    return estimate_recipe(recipe).per_serving.scaled(servings)


def plan_view(plan: MealPlan) -> MealPlanRead:
    """The API representation of a saved plan (meals, recipes and ingredients loaded).

    Nutrition, the shopping list and the waste check are derived from the current recipes.
    """
    request = MealPlanRequest.model_validate(plan.request)
    days: list[PlanDay] = []
    day_totals: list[Nutrients] = []
    for day in range(1, plan.days + 1):
        meals: list[PlannedMeal] = []
        amounts: list[Nutrients] = []
        for entry in (e for e in plan.meals if e.day == day):
            recipe = entry.recipe
            nutrition = meal_nutrition(recipe, entry.servings)
            amounts.append(nutrition)
            source: MealSource = "llm" if entry.source == "llm" else "optimizer"
            meals.append(
                PlannedMeal(
                    slot=MealSlot(entry.slot),
                    recipe_id=recipe.id,
                    title=recipe.title,
                    category=recipe.category,
                    area=recipe.area,
                    thumbnail_url=recipe.thumbnail_url,
                    servings=entry.servings,
                    prep_minutes=estimate_prep_time(recipe).total_minutes,
                    nutrition=nutrients_out(nutrition),
                    source=source,
                )
            )
        day_total = total(amounts)
        day_totals.append(day_total)
        days.append(
            PlanDay(
                day=day,
                date=plan.start_date + timedelta(days=day - 1),
                meals=meals,
                totals=nutrients_out(day_total),
            )
        )

    servings = settings.default_recipe_servings
    cooked = [PlannedRecipe(e.recipe, e.servings * request.people / servings) for e in plan.meals]
    recipes = {entry.recipe_id: entry.recipe for entry in plan.meals}.values()
    food_uses = Counter(
        food
        for recipe in recipes
        for food in {
            match_food(line.ingredient.name)
            for line in recipe.ingredients
            if is_perishable(line.ingredient.name)
        }
        if food is not None
    )
    have = request.use_up
    single_use = sorted(
        food.name
        for food, uses in food_uses.items()
        if uses == 1 and find_ingredient(have, food.name) is None
    )
    return MealPlanRead(
        id=plan.id,
        created_at=plan.created_at,
        start_date=plan.start_date,
        days=plan.days,
        slots=request.slots,
        model=plan.model,
        goals=NutritionGoals.model_validate(plan.goals),
        restrictions=DietaryConstraints.from_request(request).describe(),
        preferences=request.preferences,
        summary=plan.summary,
        plan=days,
        daily_average=nutrients_out(total(day_totals).scaled(1 / plan.days)),
        shopping_list=shopping_list(cooked, have),
        single_use_perishables=single_use,
        adjustments=plan.adjustments,
        warnings=plan.warnings,
        excluded=[ExcludedRecipe.model_validate(item) for item in plan.excluded],
    )
