"""Tests for AI meal plans (`/api/meal-plans`) and the planner's optimizer."""

import json
from collections.abc import Callable, Sequence
from typing import Any

import pytest
from app.core.exceptions import LLMUnavailableError
from app.models.recipe import Recipe
from app.schemas.ingest import ExternalIngredient, ExternalRecipe
from app.schemas.nutrition import MealSlot, Nutrients, NutritionGoals
from app.services.ingestion import ingest_recipes
from app.services.llm import ChatMessage
from app.services.meal_plan import (
    PlanCandidate,
    _optimize,
    _Planner,
    portion_factor,
    slot_fit,
)
from app.services.prep_time import PrepTime
from httpx import AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession

from tests.fakes import FakeChatModel, FakeEmbedder, prompt_numbers

URL = "/api/meal-plans"
NO_GOALS: dict[str, None] = {"kcal": None, "protein_g": None, "carbs_g": None, "fat_g": None}

Line = tuple[str, float | None, str | None]
RECIPES: list[tuple[str, str, str, list[Line]]] = [
    (
        "Spinach Omelette",
        "Breakfast",
        "Whisk the eggs. Cook for 5 minutes.",
        [("eggs", 3, None), ("spinach", 100, "g"), ("butter", 1, "tbsp")],
    ),
    (
        "Porridge with Berries",
        "Breakfast",
        "Simmer for 5 minutes.",
        [("oats", 80, "g"), ("milk", 300, "ml"), ("blueberries", 100, "g"), ("honey", 1, "tbsp")],
    ),
    (
        "Chicken Rice Bowl",
        "Chicken",
        "Cook the rice for 15 minutes. Fry the chicken for 10 minutes.",
        [("chicken breast", 500, "g"), ("rice", 300, "g"), ("spinach", 200, "g")],
    ),
    (
        "Salmon Traybake",
        "Seafood",
        "Roast for 30 minutes.",
        [("salmon", 600, "g"), ("potatoes", 800, "g"), ("lemon", 1, None)],
    ),
    (
        "Lentil Soup",
        "Vegan",
        "Simmer for 25 minutes.",
        [("red lentils", 300, "g"), ("carrots", 2, None), ("onion", 1, None)],
    ),
    (
        "Beef Stew",
        "Beef",
        "Brown the beef, then simmer for 2-3 hours.",
        [("beef", 800, "g"), ("potatoes", 600, "g"), ("carrots", 3, None), ("red wine", 250, "ml")],
    ),
    (
        "Chocolate Cake",
        "Dessert",
        "Bake for 40 minutes.",
        [("flour", 200, "g"), ("sugar", 200, "g"), ("butter", 200, "g"), ("eggs", 4, None)],
    ),
    (
        "Feta Spinach Pasta",
        "Vegetarian",
        "Boil the pasta for 10 minutes.",
        [("pasta", 400, "g"), ("spinach", 200, "g"), ("feta", 200, "g"), ("garlic", 2, "cloves")],
    ),
]

Reply = Callable[[Sequence[ChatMessage]], str]


@pytest.fixture(autouse=True)
async def knowledge_base(db_session: AsyncSession, embedder: FakeEmbedder) -> None:
    """Ingest a small knowledge base for every test in this module.

    Args:
        db_session: Session on the test database.
        embedder: The fake embedder the app uses.
    """
    await ingest_recipes(
        db_session,
        [
            ExternalRecipe(
                source="test",
                external_id=str(index),
                title=title,
                category=category,
                instructions=instructions,
                ingredients=[
                    ExternalIngredient(name=name, quantity=quantity, unit=unit)
                    for name, quantity, unit in lines
                ],
            )
            for index, (title, category, instructions, lines) in enumerate(RECIPES)
        ],
        embedder,
    )


def draft(*meals: tuple[int, str, str], summary: str = "A balanced week.") -> Reply:
    """Build a model reply planning `(day, slot, title)` meals.

    Args:
        *meals: The planned meals.
        summary: The plan's summary.

    Returns:
        A reply function for `FakeChatModel`.
    """

    def reply(messages: Sequence[ChatMessage]) -> str:
        """Resolve titles to prompt numbers and answer with JSON.

        Args:
            messages: The prompt.

        Returns:
            The JSON reply.
        """
        by_title = prompt_numbers(messages)
        planned = [
            {"day": day, "slot": slot, "recipe": by_title[title]} for day, slot, title in meals
        ]
        return json.dumps({"meals": planned, "summary": summary})

    return reply


async def plan(client: AsyncClient, **payload: Any) -> dict[str, Any]:
    """POST a plan request and return the JSON body, asserting success.

    Args:
        client: HTTP client wired to the app.
        **payload: Request fields besides the start date.

    Returns:
        The response body.
    """
    response = await client.post(URL, json={"start_date": "2026-11-30", **payload})
    assert response.status_code == 201, response.text
    body: dict[str, Any] = response.json()
    return body


def meals(body: dict[str, Any]) -> dict[tuple[int, str], str]:
    """Index a plan's meals by cell.

    Args:
        body: A plan as returned by the API.

    Returns:
        `{(day, slot): title}`.
    """
    return {(day["day"], m["slot"]): m["title"] for day in body["plan"] for m in day["meals"]}


async def test_llm_draft_is_kept_and_saved(client: AsyncClient, chat_model: FakeChatModel) -> None:
    """A valid draft becomes the plan; it's saved and can be read back unchanged.

    Args:
        client: HTTP client wired to the app with the test database and fake models.
        chat_model: The fake chat model the app uses.
    """
    chat_model.reply = draft((1, "breakfast", "Spinach Omelette"))

    body = await plan(client, days=1, slots=["breakfast"], goals=NO_GOALS)

    assert body["model"] == "fake-chat"
    assert body["summary"] == "A balanced week."
    assert body["start_date"] == "2026-11-30"
    (day,) = body["plan"]
    assert day["date"] == "2026-11-30"
    (meal,) = day["meals"]
    assert (meal["title"], meal["slot"], meal["source"]) == ("Spinach Omelette", "breakfast", "llm")
    assert meal["servings"] == 1.0  # no kcal goal: nothing to scale to
    assert meal["prep_minutes"] == 20  # 5 + 2 per ingredient + 5 min cooking, rounded up
    assert meal["nutrition"]["kcal"] > 0
    assert day["totals"] == meal["nutrition"] == body["daily_average"]
    assert body["adjustments"] == []
    assert {item["name"] for item in body["shopping_list"]} == {"eggs", "spinach", "butter"}

    saved = await client.get(f"{URL}/{body['id']}")
    assert saved.status_code == 200
    assert saved.json() == body
    listed = (await client.get(URL)).json()
    assert [p["id"] for p in listed] == [body["id"]]
    assert listed[0]["slots"] == ["breakfast"]


async def test_prompt_and_schema(client: AsyncClient, chat_model: FakeChatModel) -> None:
    """The prompt states the requirements; the schema only allows valid days, slots, recipes.

    Args:
        client: HTTP client wired to the app with the test database and fake models.
        chat_model: The fake chat model the app uses.
    """
    chat_model.reply = draft()

    await plan(
        client,
        days=3,
        slots=["dinner", "lunch", "dinner"],
        goals={"kcal": 1800, "protein_g": 90},
        preferences="lots of fish",
        use_up=["Spinach"],
        max_repeats=1,
    )

    system, user = chat_model.received[0]
    assert "candidate recipes ONLY" in system.content
    assert user.content.startswith(
        "Days: 3 (2026-11-30 to 2026-12-02)\nMeals per day: lunch, dinner\n"
        "Daily goals: 1800 kcal, 90 g protein\nRestrictions (already applied): none\n"
        "Preferences: lots of fish\nUse up: spinach\nA recipe may appear at most 1 times."
    )
    assert "Uses up: spinach" in user.content
    assert "Good for: lunch, dinner" in user.content
    (schema,) = chat_model.schemas
    assert schema is not None
    assert schema["properties"]["meals"]["maxItems"] == 6
    assert schema["$defs"]["MealSlot"]["enum"] == ["lunch", "dinner"]
    assert schema["$defs"]["_LLMMeal"]["properties"]["day"]["enum"] == [1, 2, 3]
    assert schema["$defs"]["_LLMMeal"]["properties"]["recipe"]["enum"] == list(
        range(1, len(RECIPES) + 1)
    )


async def test_restrictions_and_time_limit_are_hard_constraints(
    client: AsyncClient, chat_model: FakeChatModel
) -> None:
    """Conflicting or slow recipes never reach the prompt or the plan, and are reported.

    Args:
        client: HTTP client wired to the app with the test database and fake models.
        chat_model: The fake chat model the app uses.
    """
    chat_model.reply = "not json"

    body = await plan(client, days=7, allergens=["dairy"], diet="pescatarian", max_prep_minutes=60)

    planned = set(meals(body).values())
    assert planned
    forbidden = {"Spinach Omelette", "Porridge with Berries", "Chicken Rice Bowl", "Beef Stew"}
    assert not planned & (forbidden | {"Chocolate Cake", "Feta Spinach Pasta"})
    excluded = {e["title"]: e["reasons"] for e in body["excluded"]}
    assert excluded["Beef Stew"] == [
        "beef: not pescatarian (meat)",
        "takes about 195 min (limit 60)",
    ]
    assert excluded["Spinach Omelette"] == ["butter: contains dairy"]
    prompt = prompt_numbers(chat_model.received[0])
    assert set(prompt) == {"Salmon Traybake", "Lentil Soup"}
    assert body["restrictions"] == "pescatarian; allergic to: dairy"


async def test_invalid_picks_are_dropped_and_explained(
    client: AsyncClient, chat_model: FakeChatModel
) -> None:
    """A recipe twice on one day or beyond the repeat limit is dropped and the slot refilled.

    Args:
        client: HTTP client wired to the app with the test database and fake models.
        chat_model: The fake chat model the app uses.
    """
    chat_model.reply = draft(
        (1, "lunch", "Lentil Soup"),
        (1, "dinner", "Lentil Soup"),
        (2, "lunch", "Salmon Traybake"),
        (2, "dinner", "Salmon Traybake"),
        (3, "lunch", "Lentil Soup"),
    )

    body = await plan(client, days=3, slots=["lunch", "dinner"], goals=NO_GOALS, max_repeats=1)

    assert "Day 1 dinner: dropped Lentil Soup (already planned that day)." in body["adjustments"]
    limit = "Day 3 lunch: dropped Lentil Soup (would exceed the limit of 1 per plan)."
    assert limit in body["adjustments"]
    planned = meals(body)
    assert len(planned) == 6  # every slot filled
    assert len(set(planned.values())) == 6  # max_repeats=1
    assert any(a.startswith("Day 1 dinner: added ") for a in body["adjustments"])
    sources = {(d["day"], m["slot"]): m["source"] for d in body["plan"] for m in d["meals"]}
    assert sources[(1, "dinner")] == "optimizer"


async def test_malformed_reply_falls_back_to_the_optimizer(
    client: AsyncClient, chat_model: FakeChatModel
) -> None:
    """Without a usable draft every meal is planned deterministically, with a warning.

    Args:
        client: HTTP client wired to the app with the test database and fake models.
        chat_model: The fake chat model the app uses.
    """
    chat_model.reply = "Here is your plan: Monday ..."

    body = await plan(client, days=2)

    assert body["model"] is None
    assert body["summary"] is None
    assert len(meals(body)) == 6
    assert all(m["source"] == "optimizer" for d in body["plan"] for m in d["meals"])
    assert body["warnings"][0].startswith("The model's draft wasn't usable")
    breakfasts = {title for (_, slot), title in meals(body).items() if slot == "breakfast"}
    assert breakfasts <= {"Spinach Omelette", "Porridge with Berries"}
    dinners = {title for (_, slot), title in meals(body).items() if slot == "dinner"}
    assert "Chocolate Cake" not in dinners


async def test_optimizer_replaces_a_poor_pick(
    client: AsyncClient, chat_model: FakeChatModel
) -> None:
    """Cake for dinner breaks the goals and the slot; it's swapped, with the reason.

    Args:
        client: HTTP client wired to the app with the test database and fake models.
        chat_model: The fake chat model the app uses.
    """
    chat_model.reply = draft((1, "dinner", "Chocolate Cake"))

    body = await plan(client, days=1, slots=["dinner"], goals={"kcal": 800, "protein_g": 45})

    ((_, title),) = meals(body).items()
    assert title != "Chocolate Cake"
    (note,) = body["adjustments"]
    assert note.startswith(f"Day 1 dinner: Chocolate Cake → {title} (")


async def test_portions_are_scaled_to_the_kcal_goal(
    client: AsyncClient, chat_model: FakeChatModel
) -> None:
    """Each day's servings move in quarters toward the kcal goal.

    Args:
        client: HTTP client wired to the app with the test database and fake models.
        chat_model: The fake chat model the app uses.
    """
    chat_model.reply = draft((1, "lunch", "Lentil Soup"))

    low = await plan(client, days=1, slots=["lunch"], goals={"kcal": 800})
    high = await plan(client, days=1, slots=["lunch"], goals={"kcal": 3000})

    low_meal, high_meal = low["plan"][0]["meals"][0], high["plan"][0]["meals"][0]
    assert low_meal["title"] == high_meal["title"]
    assert low_meal["servings"] < high_meal["servings"]
    assert {low_meal["servings"], high_meal["servings"]} <= {0.5, 0.75, 1, 1.25, 1.5, 1.75, 2}
    assert low["plan"][0]["totals"]["kcal"] < high["plan"][0]["totals"]["kcal"]


async def test_use_up_and_waste(client: AsyncClient, chat_model: FakeChatModel) -> None:
    """Ingredients to use up are planned in and listed as already at home.

    Args:
        client: HTTP client wired to the app with the test database and fake models.
        chat_model: The fake chat model the app uses.
    """
    chat_model.reply = "{}"

    body = await plan(client, days=2, slots=["lunch", "dinner"], use_up=["feta"], max_repeats=1)

    assert "Feta Spinach Pasta" in meals(body).values()
    feta = next(item for item in body["shopping_list"] if item["name"] == "feta")
    assert feta["have"]
    assert "feta" not in body["single_use_perishables"]


async def test_saved_goals_are_the_default(client: AsyncClient, chat_model: FakeChatModel) -> None:
    """Without goals in the request, the tracking goals are used.

    Args:
        client: HTTP client wired to the app with the test database and fake models.
        chat_model: The fake chat model the app uses.
    """
    chat_model.reply = "{}"
    await client.put("/api/tracking/goals", json={"kcal": 1500, "protein_g": 100})

    body = await plan(client, days=1)

    assert body["goals"] == {"kcal": 1500, "protein_g": 100, "carbs_g": None, "fat_g": None}
    assert "Daily goals: 1500 kcal, 100 g protein" in chat_model.received[0][1].content


async def test_no_fitting_recipe_is_422(client: AsyncClient, chat_model: FakeChatModel) -> None:
    """When everything is excluded the model isn't called and nothing is saved.

    Args:
        client: HTTP client wired to the app with the test database and fake models.
        chat_model: The fake chat model the app uses.
    """
    response = await client.post(URL, json={"diet": "vegan", "max_prep_minutes": 5})

    assert response.status_code == 422
    assert "None of the 8 retrieved recipes" in response.json()["detail"]
    assert chat_model.received == []
    assert (await client.get(URL)).json() == []


async def test_llm_unavailable_is_503(client: AsyncClient, chat_model: FakeChatModel) -> None:
    """Transport failures are not masked by the fallback.

    Args:
        client: HTTP client wired to the app with the test database and fake models.
        chat_model: The fake chat model the app uses.
    """
    chat_model.error = LLMUnavailableError("Ollama is unreachable")

    response = await client.post(URL, json={})

    assert response.status_code == 503


async def test_log_plan_day_and_delete(client: AsyncClient, chat_model: FakeChatModel) -> None:
    """Logging a day adds its meals to the food log; re-logging replaces them.

    Args:
        client: HTTP client wired to the app with the test database and fake models.
        chat_model: The fake chat model the app uses.
    """
    chat_model.reply = "{}"
    body = await plan(client, days=2, slots=["lunch", "dinner"])

    first = await client.post(f"{URL}/{body['id']}/days/2/log")
    again = await client.post(f"{URL}/{body['id']}/days/2/log")

    assert first.status_code == again.status_code == 200
    summary = again.json()
    assert summary["date"] == "2026-12-01"
    assert [e["name"] for e in summary["entries"]] == [m["title"] for m in body["plan"][1]["meals"]]
    assert summary["totals"]["kcal"] == pytest.approx(body["plan"][1]["totals"]["kcal"], abs=1)
    assert all(e["meal_plan_id"] == body["id"] for e in summary["entries"])
    assert (await client.post(f"{URL}/{body['id']}/days/3/log")).status_code == 404

    assert (await client.delete(f"{URL}/{body['id']}")).status_code == 204
    assert (await client.get(f"{URL}/{body['id']}")).status_code == 404
    kept = (await client.get("/api/tracking/days/2026-12-01")).json()
    assert len(kept["entries"]) == 2  # the food log keeps what was eaten


@pytest.mark.parametrize(
    "payload",
    [
        {"days": 0},
        {"days": 8},
        {"slots": []},
        {"slots": ["brunch"]},
        {"goals": {"kcal": 100}},
        {"max_prep_minutes": 1},
        {"diet": "keto"},
    ],
)
async def test_invalid_requests_are_rejected(client: AsyncClient, payload: dict[str, Any]) -> None:
    """Out-of-range days, unknown slots and implausible goals fail validation.

    Args:
        client: HTTP client wired to the app with the test database and fake models.
        payload: A request body that must be rejected.
    """
    response = await client.post(URL, json=payload)

    assert response.status_code == 422


# --- Planner unit tests --------------------------------------------------------------


def candidate(
    recipe_id: int,
    kcal: float,
    *,
    category: str = "Chicken",
    perishables: frozenset[str] = frozenset(),
) -> PlanCandidate:
    """Build a synthetic candidate for one dinner slot.

    Args:
        recipe_id: Id of the (transient) recipe.
        kcal: Energy per serving.
        category: Recipe category, for the slot fit.
        perishables: Perishable foods the recipe uses.

    Returns:
        The candidate.
    """
    recipe = Recipe(id=recipe_id, title=f"R{recipe_id}", category=category, tags=[])
    return PlanCandidate(
        recipe=recipe,
        per_serving=Nutrients(kcal, kcal / 20, kcal / 10, kcal / 40),
        coverage=1.0,
        prep=PrepTime(30, 10, True),
        perishables=perishables,
        uses_up=frozenset(),
        fit={MealSlot.DINNER: slot_fit(recipe, MealSlot.DINNER)},
        similarity={MealSlot.DINNER: 0.5},
    )


def planner(days: int, goals: NutritionGoals, max_repeats: int = 7) -> _Planner:
    """Build a dinner-only planner.

    Args:
        days: Days of the plan.
        goals: Daily goals.
        max_repeats: Times one recipe may appear.

    Returns:
        The planner.
    """
    return _Planner(
        days=days,
        slots=(MealSlot.DINNER,),
        goals=goals,
        use_up=frozenset(),
        max_repeats=max_repeats,
    )


def test_portion_factor_rounds_to_quarters() -> None:
    """The multiplier is the quarter step closest to goal / kcal, within 0.5-2."""
    assert portion_factor(1000, 2000) == 2.0
    assert portion_factor(1000, 5000) == 2.0
    assert portion_factor(800, 1000) == 1.25
    assert portion_factor(1000, None) == 1.0


def test_optimizer_prefers_shared_perishables() -> None:
    """With equal nutrition, meals sharing fresh food beat single-use perishables."""
    spinach = frozenset({"spinach"})
    pool = [
        candidate(1, 600, perishables=frozenset({"mushroom"})),
        candidate(2, 600, perishables=spinach),
        candidate(3, 600, perishables=spinach),
    ]
    shape = planner(2, NutritionGoals(), max_repeats=1)
    grid = {(0, MealSlot.DINNER): pool[0]}

    changes = _optimize(shape, grid, {}, pool)

    assert {meal.id for meal in grid.values()} == {2, 3}
    assert changes[(0, MealSlot.DINNER)] == "shares fresh ingredients with other meals"


def test_repeating_a_recipe_does_not_count_as_sharing() -> None:
    """Two different recipes sharing spinach beat cooking one spinach recipe twice."""
    spinach = frozenset({"spinach"})
    pool = [candidate(1, 600, perishables=spinach), candidate(2, 600, perishables=spinach)]
    shape = planner(2, NutritionGoals(), max_repeats=2)
    repeated = {(0, MealSlot.DINNER): pool[0], (1, MealSlot.DINNER): pool[0]}
    varied = {(0, MealSlot.DINNER): pool[0], (1, MealSlot.DINNER): pool[1]}

    assert shape.components(repeated, {})["waste"] > shape.components(varied, {})["waste"]
    assert shape.score(varied, {}) < shape.score(repeated, {})


def test_optimizer_respects_repeat_limit_and_leaves_gaps() -> None:
    """With too few recipes, slots stay empty rather than breaking `max_repeats`."""
    pool = [candidate(1, 600)]
    grid: dict[tuple[int, MealSlot], PlanCandidate] = {}

    _optimize(planner(3, NutritionGoals(), max_repeats=2), grid, {}, pool)

    assert len(grid) == 2


def test_slot_fit() -> None:
    """Breakfast recipes suit breakfast, mains suit dinner, desserts suit neither."""
    breakfast = Recipe(title="B", category="Breakfast", tags=[])
    dessert = Recipe(title="D", category="Dessert", tags=[])
    main = Recipe(title="M", category="Beef", tags=["Brunch"])

    assert slot_fit(breakfast, MealSlot.BREAKFAST) == 1.0
    assert slot_fit(breakfast, MealSlot.DINNER) < 0.5
    assert slot_fit(dessert, MealSlot.DINNER) < 0.5
    assert slot_fit(main, MealSlot.BREAKFAST) == 1.0  # tagged brunch
    assert slot_fit(main, MealSlot.DINNER) == 0.2  # ...which makes it a poor dinner
