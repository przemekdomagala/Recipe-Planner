"""Domain exceptions raised by the crud layer and mapped to HTTP errors by routers."""


class DuplicateIngredientError(Exception):
    """Raised when creating an ingredient whose name already exists."""

    def __init__(self, name: str) -> None:
        """Store the conflicting ingredient name.

        Args:
            name: The (normalized) name that already exists.
        """
        super().__init__(f"Ingredient '{name}' already exists")
        self.name = name


class IngredientsNotFoundError(Exception):
    """Raised when a recipe references ingredient ids that don't exist."""

    def __init__(self, missing_ids: list[int]) -> None:
        """Store the ingredient ids that could not be found.

        Args:
            missing_ids: Sorted list of unknown ingredient ids.
        """
        super().__init__(f"Unknown ingredient ids: {missing_ids}")
        self.missing_ids = missing_ids


class LLMError(Exception):
    """Base class for failures talking to the LLM / embedding backend (Ollama)."""


class LLMUnavailableError(LLMError):
    """Raised when the LLM backend can't be reached or doesn't answer in time."""


class LLMModelNotFoundError(LLMError):
    """Raised when the configured model isn't installed in the LLM backend."""

    def __init__(self, model: str) -> None:
        """Store the missing model name.

        Args:
            model: Model tag that the backend doesn't know, e.g. `gemma4:31b`.
        """
        super().__init__(f"Model '{model}' is not available; pull it with `ollama pull {model}`")
        self.model = model


class LLMResponseError(LLMError):
    """Raised when the LLM backend answers with an error or an unexpected payload."""


class RecipeSourceError(Exception):
    """Raised when an external recipe source (e.g. TheMealDB) can't be read."""


class LLMAuthError(LLMError):
    """Raised when the LLM backend rejects the API key (missing or invalid)."""


class LLMQuotaError(LLMError):
    """Raised when the LLM backend refuses for billing/quota reasons (HTTP 402/429)."""


class NoRecipesFitError(Exception):
    """Raised when no retrieved recipe satisfies a meal plan's restrictions."""

    def __init__(self, retrieved: int) -> None:
        """Store how many recipes were retrieved (and all excluded).

        Args:
            retrieved: Number of recipes retrieved for the plan.
        """
        detail = (
            "The knowledge base is empty; import recipes with `make seed`."
            if retrieved == 0
            else f"None of the {retrieved} retrieved recipes fits these restrictions."
        )
        super().__init__(detail)
        self.retrieved = retrieved


class RecipeNotFoundError(Exception):
    """Raised when a request references a recipe id that doesn't exist."""

    def __init__(self, recipe_id: int) -> None:
        """Store the unknown recipe id.

        Args:
            recipe_id: The id that could not be found.
        """
        super().__init__(f"Recipe {recipe_id} not found")
        self.recipe_id = recipe_id


class InventionFailedError(Exception):
    """Raised when neither the model nor any fallback yields a recipe that fits."""

    def __init__(self, problems: list[str]) -> None:
        """Store what the last candidate failed on.

        Args:
            problems: Validation problems of the last draft or fallback tried.
        """
        detail = "No recipe could be invented that fits these restrictions"
        if problems:
            detail += ": " + "; ".join(problems[:3])
        super().__init__(detail)
        self.problems = problems
