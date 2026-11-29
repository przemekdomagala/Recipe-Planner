"""Ingredient request/response schemas."""

from typing import Annotated

from pydantic import AfterValidator, BaseModel, ConfigDict, Field

from app.schemas.common import Text, normalize_ingredient_name


class IngredientCreate(BaseModel):
    """Payload for creating an ingredient; the name is stored normalized."""

    name: Annotated[Text, AfterValidator(normalize_ingredient_name)] = Field(max_length=120)


class IngredientRead(BaseModel):
    """Ingredient as returned by the API."""

    model_config = ConfigDict(from_attributes=True)

    id: int
    name: str
