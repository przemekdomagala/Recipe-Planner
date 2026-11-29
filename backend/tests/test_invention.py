"""Tests for recipe invention (`POST /api/inventions`, `POST /api/inventions/save`)."""

import json
from collections.abc import Callable, Sequence
from typing import Any

import pytest
from app.core.config import settings
from app.core.exceptions import LLMUnavailableError
from app.schemas.common import Allergen, Diet
from app.schemas.ingest import ExternalIngredient, ExternalRecipe
from app.services.dietary import DietaryConstraints
from app.services.ingestion import ingest_recipes
from app.services.llm import ChatMessage
from httpx import AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession

from tests.fakes import FakeChatModel, FakeEmbedder

URL = "/api/inventions"

Line = tuple[str, float | None, str | None]

RECIPES: list[tuple[str, str, str, list[Line], str]] = [
    (
        "Creamy Chicken Pasta",
        "Chicken",
        "Italian",
        [
            ("chicken breast", 300, "g"),
            ("spaghetti", 200, "g"),
            ("double cream", 200, "ml"),
            ("butter", 30, "g"),
            ("garlic", 2, None),
            ("parmesan", 50, "g"),
        ],
        "Cook the spaghetti.\nFry the chicken in butter with garlic.\n"
        "Stir in the double cream and parmesan.\nToss with the spaghetti.",
    ),
    (
        "Chickpea Spinach Curry",
        "Vegetarian",
        "Indian",
        [
            ("chickpeas", 400, "g"),
            ("spinach", 200, "g"),
            ("coconut milk", 400, "ml"),
            ("onion", 1, None),
            ("garlic", 2, None),
            ("curry powder", 2, "tbsp"),
        ],
        "Fry the onion and garlic for 5 minutes.\n"
        "Add the curry powder, chickpeas and coconut milk and simmer for 15 minutes.\n"
        "Stir in the spinach until wilted.",
    ),
    (
        "Vegetable Fried Rice",
        "Vegetarian",
        "Chinese",
        [("rice", 250, "g"), ("eggs", 2, None), ("peas", 100, "g"), ("soy sauce", 2, "tbsp")],
        "Scramble the eggs.\nFry the rice and peas, then add the eggs and soy sauce.",
    ),
    (
        "Beef Stew",
        "Beef",
        "British",
        [
            ("beef", 500, "g"),
            ("carrots", 3, None),
            ("potatoes", 4, None),
            ("beef stock", 500, "ml"),
            ("flour", 2, "tbsp"),
        ],
        "Brown the beef in the flour.\nAdd the vegetables and stock and simmer for 2 hours.",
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
                area=area,
                instructions=instructions,
                ingredients=[
                    ExternalIngredient(name=name, quantity=quantity, unit=unit)
                    for name, quantity, unit in lines
                ],
            )
            for index, (title, category, area, lines, instructions) in enumerate(RECIPES)
        ],
        embedder,
    )


def recipe_json(title: str, ingredients: Sequence[Line], steps: Sequence[str], **extra: Any) -> str:
    """Build a model reply describing one recipe.

    Args:
        title: Recipe title.
        ingredients: Ingredient names.
        steps: The method's steps.
        **extra: Further reply fields, e.g. `substitutions`.

    Returns:
        The reply as JSON.
    """
    return json.dumps(
        {
            "title": title,
            "summary": extra.pop("summary", "A quick dish."),
            "servings": extra.pop("servings", 2),
            "ingredients": [
                {"name": name, "quantity": quantity, "unit": unit}
                for name, quantity, unit in ingredients
            ],
            "steps": list(steps),
            **extra,
        }
    )


def in_turn(*replies: str) -> Reply:
    """Build a model that answers with `replies` one after the other (the last one repeats).

    Args:
        *replies: The canned replies, in order.

    Returns:
        A reply function for `FakeChatModel`.
    """
    calls = 0

    def reply(_messages: Sequence[ChatMessage]) -> str:
        """Return the next canned reply.

        Args:
            _messages: The prompt (unused).

        Returns:
            The reply.
        """
        nonlocal calls
        calls += 1
        return replies[min(calls, len(replies)) - 1]

    return reply


CURRY: list[Line] = [
    ("chickpeas", 400, "g"),
    ("spinach", 150, "g"),
    ("coconut milk", 200, "ml"),
    ("garlic", 2, None),
    ("ginger", 1, "tbsp"),
]
CURRY_STEPS = [
    "Fry the garlic and ginger in oil for 2 minutes.",
    "Add the chickpeas and coconut milk and simmer for 10 minutes.",
    "Stir in the spinach and season with salt.",
]


async def invent(client: AsyncClient, **payload: Any) -> dict[str, Any]:
    """POST an invention request and return the JSON body, asserting success.

    Args:
        client: HTTP client wired to the app.
        **payload: The request.

    Returns:
        The response body.
    """
    response = await client.post(URL, json=payload)
    assert response.status_code == 200, response.text
    body: dict[str, Any] = response.json()
    return body


def by_title(body: dict[str, Any]) -> dict[str, int]:
    """Index the knowledge-base recipes of a response by title (from its sources).

    Args:
        body: An invention response.

    Returns:
        Recipe ids by title.
    """
    return {source["title"]: source["recipe_id"] for source in body["sources"]}


async def recipe_id(client: AsyncClient, title: str) -> int:
    """Look up the id of a knowledge-base recipe.

    Args:
        client: HTTP client wired to the app.
        title: The recipe's title.

    Returns:
        Its id.
    """
    recipes = (await client.get("/api/recipes")).json()
    return next(int(recipe["id"]) for recipe in recipes if recipe["title"] == title)


def assert_compliant(recipe: dict[str, Any], constraints: DietaryConstraints) -> None:
    """Assert that no restricted food appears anywhere in a returned recipe.

    Args:
        recipe: The recipe as returned by the API.
        constraints: The restrictions it must respect.
    """
    assert constraints.violations(item["name"] for item in recipe["ingredients"]) == []
    for text in (recipe["title"], recipe["summary"], *recipe["steps"]):
        assert constraints.text_violations(text) == [], text


async def test_valid_draft_is_returned_with_estimates(
    client: AsyncClient, chat_model: FakeChatModel
) -> None:
    """A draft that passes validation is returned as is, with nutrition and sources.

    Args:
        client: HTTP client wired to the app with the test database and fake models.
        chat_model: The fake chat model the app uses.
    """
    chat_model.reply = recipe_json(
        "Coconut Chickpea Skillet", CURRY, CURRY_STEPS, inspired_by=[1], category="Vegetarian"
    )

    body = await invent(
        client, ingredients=["chickpeas", "Spinach", "garlic"], idea="a quick curry"
    )

    assert body["strategy"] == "llm"
    assert body["model"] == "fake-chat"
    assert body["validation"] == {"passed": True, "attempts": 1, "rejected": [], "warnings": []}
    recipe = body["recipe"]
    assert recipe["title"] == "Coconut Chickpea Skillet"
    assert recipe["category"] == "Vegetarian"
    assert [item["have"] for item in recipe["ingredients"]] == [True, True, False, True, False]
    assert body["used_ingredients"] == ["chickpeas", "spinach", "garlic"]
    assert body["missing_ingredients"] == ["coconut milk", "ginger"]
    assert body["per_serving"]["kcal"] > 100
    assert body["prep_minutes"] >= 10
    assert body["base_recipe"] is None
    assert body["sources"][0]["title"] == "Chickpea Spinach Curry"
    assert body["sources"][0]["used"] is True
    assert all(not source["used"] for source in body["sources"][1:])

    (schema,) = chat_model.schemas
    assert schema is not None
    inspired = schema["properties"]["inspired_by"]
    assert inspired["items"]["enum"] == list(range(1, len(body["sources"]) + 1))
    system, user = chat_model.received[0]
    assert "Respect every restriction" in system.content
    assert user.content.startswith("Task: invent a new recipe.\n")
    assert "Fridge (build the dish around these): chickpeas, spinach, garlic" in user.content
    assert "Idea: a quick curry\nRestrictions: none\nServings: 2" in user.content
    assert "Safe swaps" not in user.content
    assert "[1] Chickpea Spinach Curry (Vegetarian, Indian)" in user.content


async def test_failed_draft_is_repaired_by_the_model(
    client: AsyncClient, chat_model: FakeChatModel
) -> None:
    """The model sees what failed and its fixed recipe is used; swaps are offered upfront.

    Args:
        client: HTTP client wired to the app with the test database and fake models.
        chat_model: The fake chat model the app uses.
    """
    base = await recipe_id(client, "Creamy Chicken Pasta")
    first = recipe_json(
        "Garlic Chicken Pasta",
        [("chicken breast", 300, "g"), ("spaghetti", 200, "g"), ("butter", 30, "g")],
        ["Cook the spaghetti.", "Fry the chicken in butter."],
    )
    fixed = recipe_json(
        "Silky Garlic Chicken Pasta",
        [
            ("chicken breast", 300, "g"),
            ("spaghetti", 200, "g"),
            ("olive oil", 2, "tbsp"),
            ("coconut cream", 200, "ml"),
        ],
        ["Cook the spaghetti.", "Fry the chicken in olive oil.", "Stir in the coconut cream."],
        substitutions=[
            {"original": "Butter", "substitute": "olive oil", "reason": "Dairy-free."},
            {"original": "double cream", "substitute": "coconut cream", "reason": "Same body."},
            {"original": "truffle", "substitute": "mushroom", "reason": "Not in the recipe."},
            {"original": "parmesan", "substitute": "ricotta", "reason": "Unsafe."},
            {"original": "parmesan", "substitute": None, "reason": "Left out."},
        ],
    )
    chat_model.reply = in_turn(first, fixed)

    body = await invent(client, base_recipe_id=base, allergens=["dairy"])

    assert body["strategy"] == "llm_repaired"
    assert body["validation"]["attempts"] == 2
    assert body["validation"]["rejected"] == [
        "draft 1: ingredient butter: contains dairy",
        'draft 1: step 2 mentions "Fry the chicken in butter" (contains dairy)',
    ]
    assert body["recipe"]["title"] == "Silky Garlic Chicken Pasta"
    assert body["recipe"]["category"] == "Chicken"  # the base recipe's labels are kept
    assert body["base_recipe"] == {
        "recipe_id": base,
        "title": "Creamy Chicken Pasta",
        "similarity": 1.0,
        "used": True,
    }
    assert base not in {source["recipe_id"] for source in body["sources"]}
    assert body["substitutions"] == [
        {"original": "butter", "substitute": "olive oil", "reason": "Dairy-free.", "source": "llm"},
        {
            "original": "double cream",
            "substitute": "coconut cream",
            "reason": "Same body.",
            "source": "llm",
        },
        {"original": "parmesan", "substitute": None, "reason": "Left out.", "source": "llm"},
    ]

    prompt = chat_model.received[0][1].content
    assert prompt.startswith("Task: adapt the base recipe below.")
    assert "Restrictions: allergic to: dairy" in prompt
    assert (
        "Safe swaps: butter -> olive oil; double cream -> coconut cream; "
        "parmesan -> nutritional yeast"
    ) in prompt
    assert "Base recipe:\nCreamy Chicken Pasta (Chicken, Italian)" in prompt
    repair = chat_model.received[1]
    assert [message.role for message in repair] == ["system", "user", "assistant", "user"]
    assert repair[2].content == first
    assert "- ingredient butter: contains dairy" in repair[3].content


async def test_rules_adapt_a_draft_the_model_cannot_fix(
    client: AsyncClient, chat_model: FakeChatModel, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Restricted ingredients and mentions are swapped by the rules, without new mistakes.

    Args:
        client: HTTP client wired to the app with the test database and fake models.
        chat_model: The fake chat model the app uses.
        monkeypatch: Pytest's monkeypatch fixture.
    """
    monkeypatch.setattr(settings, "invention_max_repairs", 0)
    chat_model.reply = recipe_json(
        "Creamy Spinach Chickpeas",
        [("chickpeas", 400, "g"), ("spinach", 150, "g"), ("double cream", 100, "ml")],
        [
            "Warm the chickpeas in the coconut milk.",
            "Stir in the cream and the spinach.",
            "Finish with a knob of butter.",
        ],
    )

    body = await invent(client, ingredients=["chickpeas", "spinach"], allergens=["dairy"])

    assert body["strategy"] == "rule_adapted"
    assert body["model"] == "fake-chat"
    assert len(chat_model.received) == 1
    recipe = body["recipe"]
    assert [item["name"] for item in recipe["ingredients"]] == [
        "chickpeas",
        "spinach",
        "coconut cream",
    ]
    assert recipe["steps"] == [
        "Warm the chickpeas in the coconut milk.",
        "Stir in the coconut cream and the spinach.",
        "Finish with a knob of olive oil.",
    ]
    assert body["substitutions"] == [
        {
            "original": "double cream",
            "substitute": "coconut cream",
            "reason": "contains dairy",
            "source": "rules",
        }
    ]
    rejected = body["validation"]["rejected"]
    assert "draft 1: ingredient double cream: contains dairy" in rejected
    assert any(problem.startswith("draft 1: step 3 mentions") for problem in rejected)
    assert_compliant(recipe, DietaryConstraints(frozenset({Allergen.DAIRY})))


async def test_malformed_replies_fall_back_to_a_retrieved_recipe(
    client: AsyncClient, chat_model: FakeChatModel
) -> None:
    """Without a usable draft, the best compliant knowledge-base recipe is returned.

    Args:
        client: HTTP client wired to the app with the test database and fake models.
        chat_model: The fake chat model the app uses.
    """
    chat_model.reply = "Sure! Here's a lovely recipe: ..."

    body = await invent(client, ingredients=["chickpeas", "spinach"], diet="vegetarian")

    assert body["strategy"] == "retrieved_fallback"
    assert body["model"] is None
    assert body["recipe"]["title"] == "Chickpea Spinach Curry"
    assert body["recipe"]["steps"][0] == "Fry the onion and garlic for 5 minutes."
    assert body["substitutions"] == []
    assert body["validation"]["attempts"] == 1 + settings.invention_max_repairs
    assert body["validation"]["rejected"] == [
        "draft 1: the reply wasn't a complete recipe in the JSON schema",
        "draft 2: the reply wasn't a complete recipe in the JSON schema",
    ]


async def test_fallback_makes_the_base_recipe_compliant(
    client: AsyncClient, chat_model: FakeChatModel
) -> None:
    """Adapting to a vegan, gluten-free diet without the model: every swap is rule-checked.

    Args:
        client: HTTP client wired to the app with the test database and fake models.
        chat_model: The fake chat model the app uses.
    """
    base = await recipe_id(client, "Creamy Chicken Pasta")
    chat_model.reply = "{}"

    body = await invent(client, base_recipe_id=base, diet="vegan", allergens=["gluten"])

    assert body["strategy"] == "retrieved_fallback"
    names = [item["name"] for item in body["recipe"]["ingredients"]]
    assert names == [  # stored recipes list ingredients alphabetically
        "olive oil",
        "chickpeas",
        "coconut cream",
        "garlic",
        "nutritional yeast",
        "gluten free spaghetti",
    ]
    assert body["recipe"]["steps"][1] == "Fry the chickpeas in olive oil with garlic."
    assert body["recipe"]["title"] == "Creamy Chickpeas Gluten Free Pasta"
    assert body["recipe"]["category"] == "Vegan"
    assert {swap["original"] for swap in body["substitutions"]} == {
        "chicken breast",
        "spaghetti",
        "double cream",
        "butter",
        "parmesan",
    }
    assert all(swap["source"] == "rules" for swap in body["substitutions"])
    constraints = DietaryConstraints(frozenset({Allergen.GLUTEN}), Diet.VEGAN)
    assert_compliant(body["recipe"], constraints)


async def test_soft_goals_trigger_a_repair_but_never_block(
    client: AsyncClient, chat_model: FakeChatModel
) -> None:
    """A slow recipe is retried; if it stays slow it's returned with a warning.

    Args:
        client: HTTP client wired to the app with the test database and fake models.
        chat_model: The fake chat model the app uses.
    """
    slow = recipe_json("Slow Chickpea Stew", CURRY, [*CURRY_STEPS, "Simmer for 2 hours."])
    chat_model.reply = slow

    body = await invent(client, ingredients=["chickpeas"], max_prep_minutes=30)

    assert body["strategy"] == "llm"
    assert len(chat_model.received) == 2
    (warning,) = body["validation"]["warnings"]
    assert warning.endswith("over the 30-minute limit")
    assert "Time limit: at most 30 minutes in total" in chat_model.received[0][1].content


async def test_only_fridge_is_enforced_through_repair(
    client: AsyncClient, chat_model: FakeChatModel
) -> None:
    """With `only_fridge`, extra ingredients are sent back to the model to remove.

    Args:
        client: HTTP client wired to the app with the test database and fake models.
        chat_model: The fake chat model the app uses.
    """
    fridge_only = recipe_json(
        "Garlic Spinach Chickpeas",
        [("chickpeas", 400, "g"), ("spinach", 150, "g"), ("garlic", 2, None), ("salt", 1, "tsp")],
        ["Fry the garlic in oil.", "Add the chickpeas and spinach and season."],
    )
    chat_model.reply = in_turn(recipe_json("Curry", CURRY, CURRY_STEPS), fridge_only)

    body = await invent(client, ingredients=["chickpeas", "spinach", "garlic"], only_fridge=True)

    assert body["strategy"] == "llm_repaired"
    assert body["validation"]["warnings"] == []
    assert body["validation"]["rejected"] == [
        "draft 1: needs ingredients not in the fridge: coconut milk, ginger"
    ]
    assert body["missing_ingredients"] == []
    assert "Fridge (use ONLY these (plus staples" in chat_model.received[0][1].content


async def test_nothing_to_fall_back_on_is_422(
    client: AsyncClient, chat_model: FakeChatModel
) -> None:
    """With no usable draft and no retrieved recipe, the request fails cleanly.

    Args:
        client: HTTP client wired to the app with the test database and fake models.
        chat_model: The fake chat model the app uses.
    """
    chat_model.reply = "no"

    response = await client.post(URL, json={"idea": "ceviche", "filters": {"area": "Peruvian"}})

    assert response.status_code == 422
    assert "No recipe could be invented" in response.json()["detail"]


async def test_unknown_base_recipe_is_404(client: AsyncClient) -> None:
    """Adapting a recipe that doesn't exist fails before retrieval.

    Args:
        client: HTTP client wired to the app with the test database and fake models.
    """
    response = await client.post(URL, json={"base_recipe_id": 999})

    assert response.status_code == 404


async def test_llm_unavailable_is_503(client: AsyncClient, chat_model: FakeChatModel) -> None:
    """Transport failures are not masked by the fallbacks.

    Args:
        client: HTTP client wired to the app with the test database and fake models.
        chat_model: The fake chat model the app uses.
    """
    chat_model.error = LLMUnavailableError("Ollama is unreachable")

    response = await client.post(URL, json={"idea": "soup"})

    assert response.status_code == 503


@pytest.mark.parametrize(
    "payload",
    [
        {},
        {"ingredients": [" "], "idea": "  "},
        {"idea": "soup", "only_fridge": True},
        {"idea": "soup", "servings": 0},
        {"idea": "soup", "diet": "keto"},
    ],
)
async def test_invalid_requests_are_rejected(client: AsyncClient, payload: dict[str, Any]) -> None:
    """A request needs a starting point; `only_fridge` needs a fridge.

    Args:
        client: HTTP client wired to the app with the test database and fake models.
        payload: A request body that must be rejected.
    """
    response = await client.post(URL, json=payload)

    assert response.status_code == 422


async def test_saved_invention_is_stored_and_searchable(client: AsyncClient) -> None:
    """Saving creates an `invented` recipe that semantic search finds.

    Args:
        client: HTTP client wired to the app with the test database and fake models.
    """
    recipe = {
        "title": "Smoky Chickpea Tacos",
        "summary": "Weeknight tacos.",
        "category": "Vegetarian",
        "servings": 2,
        "ingredients": [
            {"name": "Chickpeas", "quantity": 400, "unit": "g", "have": True},
            {"name": "corn tortilla", "quantity": 6, "unit": None},
        ],
        "steps": ["Roast the chickpeas with paprika.", "Fill the tortillas."],
    }

    response = await client.post(f"{URL}/save", json=recipe)

    assert response.status_code == 201, response.text
    saved = response.json()
    assert saved["source"] == "invented"
    assert saved["instructions"] == ("1. Roast the chickpeas with paprika.\n2. Fill the tortillas.")
    assert {line["ingredient"]["name"] for line in saved["ingredients"]} == {
        "chickpeas",
        "corn tortilla",
    }
    search = await client.post(
        "/api/recipes/search", json={"query": "smoky chickpea tacos", "limit": 1}
    )
    assert search.json()["results"][0]["recipe_id"] == saved["id"]
