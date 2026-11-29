"""Aggregate router mounting all resource routers under `/api`."""

from fastapi import APIRouter

from app.api.routers import (
    assistant,
    fridge,
    ingredients,
    inventions,
    meal_plans,
    recipes,
    tracking,
)

api_router = APIRouter(prefix="/api")
api_router.include_router(ingredients.router)
api_router.include_router(recipes.router)
api_router.include_router(assistant.router)
api_router.include_router(fridge.router)
api_router.include_router(meal_plans.router)
api_router.include_router(tracking.router)
api_router.include_router(inventions.router)
