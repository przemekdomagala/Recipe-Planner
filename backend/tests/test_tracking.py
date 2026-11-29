"""Tests for daily macro tracking (`/api/tracking`) and recipe nutrition."""

from typing import Any

import pytest
from app import crud
from app.schemas.ingest import ExternalIngredient, ExternalRecipe
from app.services.ingestion import ingest_recipes
from httpx import AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession

from tests.fakes import FakeEmbedder

DAY = "2026-11-30"


@pytest.fixture
async def recipe_id(db_session: AsyncSession, embedder: FakeEmbedder) -> int:
    """Ingest a recipe with known amounts: 400 g chicken breast and 200 g rice (2 servings).

    Args:
        db_session: Session on the test database.
        embedder: The fake embedder the app uses.

    Returns:
        The recipe's id.
    """
    await ingest_recipes(
        db_session,
        [
            ExternalRecipe(
                source="test",
                external_id="1",
                title="Chicken and Rice",
                instructions="Cook the rice for 15 minutes.",
                ingredients=[
                    ExternalIngredient(name="Chicken Breast", quantity=400, unit="g"),
                    ExternalIngredient(name="Rice", quantity=200, unit="g"),
                    ExternalIngredient(name="Nougatine", quantity=50, unit="g"),
                ],
            )
        ],
        embedder,
    )
    (only,) = await crud.recipe.get_recipe_ids(db_session)
    return only


async def log(client: AsyncClient, **payload: Any) -> dict[str, Any]:
    """POST a food log entry, asserting success.

    Args:
        client: HTTP client wired to the app.
        **payload: The entry.

    Returns:
        The created entry.
    """
    response = await client.post("/api/tracking/entries", json={"eaten_on": DAY, **payload})
    assert response.status_code == 201, response.text
    body: dict[str, Any] = response.json()
    return body


async def test_goals_default_to_reference_intakes_and_can_be_saved(client: AsyncClient) -> None:
    """Without saved goals the EU reference intakes apply; PUT replaces them.

    Args:
        client: HTTP client wired to the app with the test database and fake models.
    """
    default = (await client.get("/api/tracking/goals")).json()
    assert default == {"kcal": 2000, "protein_g": 50, "carbs_g": 260, "fat_g": 70}

    goals = {"kcal": 1800, "protein_g": 120, "carbs_g": None, "fat_g": 60}
    assert (await client.put("/api/tracking/goals", json=goals)).json() == goals
    assert (await client.get("/api/tracking/goals")).json() == goals


async def test_recipe_nutrition_endpoint(client: AsyncClient, recipe_id: int) -> None:
    """Totals, per-serving values, coverage and prep time of a recipe.

    Args:
        client: HTTP client wired to the app with the test database and fake models.
        recipe_id: Id of the seeded chicken and rice recipe.
    """
    response = await client.get(f"/api/recipes/{recipe_id}/nutrition")

    assert response.status_code == 200
    body = response.json()
    kcal = 4 * 165 + 2 * 360  # the unknown nougatine counts as zero
    assert body["total"]["kcal"] == pytest.approx(kcal)
    assert body["servings"] == 2
    assert body["per_serving"]["kcal"] == pytest.approx(kcal / 2)
    assert body["coverage"] == pytest.approx(2 / 3, abs=1e-3)
    assert body["unmatched_ingredients"] == ["nougatine"]
    assert (body["prep_minutes"], body["prep_time_explicit"]) == (30, True)
    assert (await client.get("/api/recipes/999/nutrition")).status_code == 404


async def test_day_summary_tracks_recipes_and_manual_entries(
    client: AsyncClient, recipe_id: int
) -> None:
    """Recipe entries are estimated for the servings; totals and remaining follow.

    Args:
        client: HTTP client wired to the app with the test database and fake models.
        recipe_id: Id of the seeded chicken and rice recipe.
    """
    await client.put("/api/tracking/goals", json={"kcal": 2000, "protein_g": 150})
    meal = await log(client, recipe_id=recipe_id, servings=1.5, slot="lunch")
    snack = await log(client, name="Apple", kcal=95, carbs_g=25)

    assert meal["name"] == "Chicken and Rice"
    assert meal["nutrition"]["kcal"] == pytest.approx(round(1380 / 2 * 1.5))
    assert snack["nutrition"] == {"kcal": 95, "protein_g": 0, "carbs_g": 25, "fat_g": 0}

    summary = (await client.get(f"/api/tracking/days/{DAY}")).json()
    assert [e["name"] for e in summary["entries"]] == ["Chicken and Rice", "Apple"]
    kcal = meal["nutrition"]["kcal"] + 95
    assert summary["totals"]["kcal"] == pytest.approx(kcal)
    assert summary["remaining"]["kcal"] == pytest.approx(2000 - kcal)
    assert summary["remaining"]["protein_g"] == pytest.approx(150 - meal["nutrition"]["protein_g"])
    assert summary["remaining"]["fat_g"] is None  # no goal


async def test_delete_entry(client: AsyncClient, recipe_id: int) -> None:
    """Deleting an entry removes it; other days and other entries are untouched.

    Args:
        client: HTTP client wired to the app with the test database and fake models.
        recipe_id: Id of the seeded chicken and rice recipe.
    """
    entry = await log(client, recipe_id=recipe_id)
    await log(client, name="Toast", kcal=150, eaten_on="2026-11-29")

    assert (await client.delete(f"/api/tracking/entries/{entry['id']}")).status_code == 204
    assert (await client.delete(f"/api/tracking/entries/{entry['id']}")).status_code == 404
    assert (await client.get(f"/api/tracking/days/{DAY}")).json()["entries"] == []
    previous = (await client.get("/api/tracking/days/2026-11-29")).json()
    assert previous["totals"]["kcal"] == 150


async def test_history_includes_empty_days(client: AsyncClient) -> None:
    """Every day of the range is listed, with its totals.

    Args:
        client: HTTP client wired to the app with the test database and fake models.
    """
    await log(client, name="Soup", kcal=300, protein_g=10)
    await log(client, name="Bread", kcal=200)

    history = (
        await client.get("/api/tracking/history", params={"start": "2026-11-28", "end": DAY})
    ).json()

    assert [(d["date"], d["entries"], d["totals"]["kcal"]) for d in history] == [
        ("2026-11-28", 0, 0),
        ("2026-11-29", 0, 0),
        (DAY, 2, 500),
    ]
    reversed_range = {"start": DAY, "end": "2026-11-01"}
    assert (await client.get("/api/tracking/history", params=reversed_range)).status_code == 422
    too_long = {"start": "2026-01-01", "end": DAY}
    assert (await client.get("/api/tracking/history", params=too_long)).status_code == 422


@pytest.mark.parametrize(
    "payload",
    [
        {},
        {"name": "Apple"},
        {"kcal": 95},
        {"recipe_id": 1, "kcal": 500},
        {"name": "Apple", "kcal": -1},
        {"recipe_id": 1, "servings": 0},
        {"name": " ", "kcal": 95},
    ],
)
async def test_invalid_entries_are_rejected(client: AsyncClient, payload: dict[str, Any]) -> None:
    """An entry needs a recipe, or a name and kcal, but not a recipe with manual values.

    Args:
        client: HTTP client wired to the app with the test database and fake models.
        payload: A request body that must be rejected.
    """
    response = await client.post("/api/tracking/entries", json=payload)

    assert response.status_code == 422


async def test_unknown_recipe_is_422(client: AsyncClient) -> None:
    """Logging a recipe that doesn't exist fails.

    Args:
        client: HTTP client wired to the app with the test database and fake models.
    """
    response = await client.post("/api/tracking/entries", json={"recipe_id": 999})

    assert response.status_code == 422
    assert response.json()["detail"] == "Recipe 999 not found"
