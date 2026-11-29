"""Recipe request/response schemas."""

from pydantic import BaseModel, ConfigDict, Field, field_validator

from app.schemas.common import OptionalText, Text
from app.schemas.ingredient import IngredientRead


class RecipeIngredientCreate(BaseModel):
    """One ingredient line of a new recipe, with an optional amount."""

    ingredient_id: int
    quantity: float | None = Field(default=None, gt=0)
    unit: str | None = Field(default=None, max_length=32)


class RecipeCreate(BaseModel):
    """Payload for creating a recipe."""

    title: Text = Field(max_length=200)
    instructions: Text
    category: OptionalText = Field(default=None, max_length=64)
    area: OptionalText = Field(default=None, max_length=64, description="Cuisine, e.g. Italian")
    tags: list[str] = Field(default_factory=list)
    ingredients: list[RecipeIngredientCreate] = Field(default_factory=list)

    @field_validator("tags")
    @classmethod
    def clean_tags(cls, value: list[str]) -> list[str]:
        """Strip tags and drop blanks and duplicates.

        Args:
            value: The submitted tags.

        Returns:
            The cleaned tags in their original order.
        """
        return list(dict.fromkeys(tag.strip() for tag in value if tag.strip()))

    @field_validator("ingredients")
    @classmethod
    def unique_ingredients(
        cls, value: list[RecipeIngredientCreate]
    ) -> list[RecipeIngredientCreate]:
        """Reject recipes that list the same ingredient more than once.

        Args:
            value: The submitted ingredient lines.

        Returns:
            The lines, unchanged.

        Raises:
            ValueError: If an ingredient id appears twice.
        """
        ids = [item.ingredient_id for item in value]
        if len(ids) != len(set(ids)):
            raise ValueError("each ingredient may only be listed once per recipe")
        return value


class RecipeIngredientRead(BaseModel):
    """One ingredient line of a recipe as returned by the API."""

    model_config = ConfigDict(from_attributes=True)

    ingredient: IngredientRead
    quantity: float | None
    unit: str | None


class RecipeRead(BaseModel):
    """Public representation of a recipe. Chunks and embeddings are intentionally not exposed."""

    model_config = ConfigDict(from_attributes=True)

    id: int
    title: str
    instructions: str
    source: str = Field(description='"user" or the dataset it was imported from')
    category: str | None
    area: str | None
    tags: list[str]
    thumbnail_url: str | None
    source_url: str | None
    ingredients: list[RecipeIngredientRead]
