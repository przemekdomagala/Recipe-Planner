"""Command-line tasks for the knowledge base.

Usage (from `backend/`, or `docker compose exec backend python -m app.cli ...`)::

    uv run python -m app.cli ingest-mealdb              # import + index all of TheMealDB
    uv run python -m app.cli ingest-mealdb --letters ab # only meals starting with a/b
    uv run python -m app.cli reindex [--force]          # (re)embed stale or all recipes
    uv run python -m app.cli llm-status                 # check the Ollama connection
    uv run python -m app.cli invent --ingredients "chickpeas, spinach" --allergen dairy
"""

import argparse
import asyncio
import logging
import sys

from pydantic import ValidationError

from app.clients.ollama import OllamaClient
from app.clients.themealdb import ALL_LETTERS, TheMealDBClient
from app.core.exceptions import (
    InventionFailedError,
    LLMError,
    RecipeNotFoundError,
    RecipeSourceError,
)
from app.db.session import AsyncSessionLocal, init_db
from app.schemas.common import Allergen, Diet
from app.schemas.invention import InventionRequest, InventionResponse
from app.services.chunking import format_ingredient
from app.services.indexing import reindex_recipes
from app.services.ingestion import ingest_recipes
from app.services.invention import invent_recipe


def _progress(done: int, total: int) -> None:
    """Print a single-line progress counter.

    Args:
        done: Recipes processed so far.
        total: Recipes to process.
    """
    end = "\n" if done == total else ""
    print(f"\r  processed {done}/{total}", end=end, flush=True)


async def _ingest_mealdb(letters: str, limit: int | None, force: bool) -> None:
    """Fetch TheMealDB recipes and ingest them.

    Args:
        letters: First letters of the meal names to fetch.
        limit: Import at most this many recipes; `None` for all.
        force: Re-embed recipes whose text didn't change.
    """
    await init_db()
    async with TheMealDBClient() as source:
        recipes = await source.fetch_all(letters)
    if limit is not None:
        recipes = recipes[:limit]
    print(f"Fetched {len(recipes)} recipes from TheMealDB")
    async with OllamaClient.for_embeddings() as embedder, AsyncSessionLocal() as db:
        report = await ingest_recipes(
            db, recipes, embedder, force_reindex=force, on_progress=_progress
        )
    print(f"Created {report.created}, updated {report.updated}, (re)indexed {report.indexed}")


async def _reindex(force: bool) -> None:
    """Re-embed recipes whose chunks are missing or stale.

    Args:
        force: Re-embed every recipe.
    """
    await init_db()
    async with OllamaClient.for_embeddings() as embedder, AsyncSessionLocal() as db:
        report = await reindex_recipes(db, embedder, force=force)
    print(f"(Re)indexed {report.indexed}, already up to date {report.unchanged}")


async def _llm_status() -> None:
    """Print the chat and embedding server status."""
    async with OllamaClient.for_chat() as chat, OllamaClient.for_embeddings() as embeddings:
        for role, client in (("chat", chat), ("embeddings", embeddings)):
            print(f"{role}: {(await client.status()).model_dump_json(indent=2)}")


def _print_invention(result: InventionResponse) -> None:
    """Print an invented recipe and how it was validated.

    Args:
        result: The invention result.
    """
    recipe = result.recipe
    print(f"\n{recipe.title}  [{result.strategy}, model: {result.model or 'none'}]")
    if recipe.summary:
        print(recipe.summary)
    nutrition = result.per_serving
    print(
        f"{recipe.servings} servings, ~{result.prep_minutes} min, per serving "
        f"~{nutrition.kcal:.0f} kcal, {nutrition.protein_g:.0f} g protein"
    )
    print("\nIngredients:")
    for item in recipe.ingredients:
        mark = "*" if item.have else " "
        print(f" {mark} {format_ingredient(item.name, item.quantity, item.unit)}")
    print("\nSteps:")
    for number, step in enumerate(recipe.steps, start=1):
        print(f"  {number}. {step}")
    if result.substitutions:
        print("\nSubstitutions:")
        for swap in result.substitutions:
            print(
                f"  {swap.original} -> {swap.substitute or 'leave out'} "
                f"({swap.reason}; {swap.source})"
            )
    sources = [source.title for source in result.sources if source.used]
    if result.base_recipe:
        sources.insert(0, f"{result.base_recipe.title} (base)")
    print(f"\nGrounded in: {', '.join(sources) or 'no reference'}")
    report = result.validation
    print(f"Drafts: {report.attempts}; rejected on the way: {len(report.rejected)}")
    for problem in report.rejected:
        print(f"  - {problem}")
    for warning in report.warnings:
        print(f"  ! {warning}")
    print("(* = in your fridge)")


async def _invent(request: InventionRequest) -> None:
    """Invent a recipe with the configured Ollama models and print it.

    Args:
        request: What to invent.
    """
    await init_db()
    async with (
        OllamaClient.for_chat() as chat,
        OllamaClient.for_embeddings() as embedder,
        AsyncSessionLocal() as db,
    ):
        _print_invention(await invent_recipe(db, request, embedder, chat))


def main(argv: list[str] | None = None) -> int:
    """Parse arguments and run the chosen command.

    Args:
        argv: Command-line arguments; `None` means `sys.argv[1:]`.

    Returns:
        The process exit code: 0 on success, 1 if a command failed (LLM, recipe source,
        unknown recipe or no fitting invention), 2 for an invalid invention request.
    """
    parser = argparse.ArgumentParser(
        prog="python -m app.cli", description="Recipe knowledge base tasks."
    )
    commands = parser.add_subparsers(dest="command", required=True)

    ingest = commands.add_parser("ingest-mealdb", help="import and index TheMealDB recipes")
    ingest.add_argument("--letters", default=ALL_LETTERS, help="first letters to fetch")
    ingest.add_argument("--limit", type=int, default=None, help="import at most N recipes")
    ingest.add_argument("--force", action="store_true", help="re-embed unchanged recipes too")

    reindex = commands.add_parser("reindex", help="embed recipes with missing/stale chunks")
    reindex.add_argument("--force", action="store_true", help="re-embed every recipe")

    commands.add_parser("llm-status", help="check the Ollama servers and models")

    invent = commands.add_parser("invent", help="invent or adapt a recipe (needs Ollama)")
    invent.add_argument("--ingredients", default="", help="comma-separated fridge contents")
    invent.add_argument("--idea", default=None, help="free-text wish")
    invent.add_argument("--base-id", type=int, default=None, help="recipe id to adapt")
    invent.add_argument(
        "--allergen", action="append", default=[], choices=[a.value for a in Allergen]
    )
    invent.add_argument("--diet", default=None, choices=[d.value for d in Diet])
    invent.add_argument("--avoid", default="", help="comma-separated ingredients to avoid")
    invent.add_argument("--max-minutes", type=int, default=None, help="prep-time limit")
    invent.add_argument("--servings", type=int, default=2)
    invent.add_argument("--only-fridge", action="store_true", help="use only --ingredients")

    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    try:
        if args.command == "ingest-mealdb":
            asyncio.run(_ingest_mealdb(args.letters, args.limit, args.force))
        elif args.command == "reindex":
            asyncio.run(_reindex(args.force))
        elif args.command == "invent":
            request = InventionRequest(
                ingredients=args.ingredients.split(","),
                idea=args.idea,
                base_recipe_id=args.base_id,
                allergens=args.allergen,
                diet=args.diet,
                avoid=args.avoid.split(","),
                max_prep_minutes=args.max_minutes,
                servings=args.servings,
                only_fridge=args.only_fridge,
            )
            asyncio.run(_invent(request))
        else:
            asyncio.run(_llm_status())
    except ValidationError as exc:
        print(f"Invalid request: {exc}", file=sys.stderr)
        return 2
    except (LLMError, RecipeSourceError, RecipeNotFoundError, InventionFailedError) as exc:
        print(f"\nError: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
