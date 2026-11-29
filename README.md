# Recipe Planner

Web application focused on personalized meal planning, dietary management, and smart recipe generation, utilizing AI.

## Current Project stage

**Milestone 5: Recipe invention & demo.** The LLM invents new recipes and adapts existing ones (substitutions, allergen-safe and diet-compliant variants, creative dishes from the fridge), grounded in recipes retrieved from the knowledge base. Every recipe is checked by the dietary rules; when a draft fails, the model repairs it, and if that fails too, rule-based substitutions and retrieved recipes serve as fallbacks. Retrieval now fuses several queries by rank. Milestone 4 added weekly meal plans drafted by the LLM and adjusted by deterministic nutrition and waste-minimization logic, plus daily macro tracking. Earlier milestones: a FastAPI + async SQLAlchemy backend, a React (Vite + TypeScript) frontend and a PostgreSQL database with the **pgvector** extension are wired together through Docker Compose. Recipes from [TheMealDB](https://www.themealdb.com/api.php) are chunked, embedded and searched semantically. A RAG assistant answers questions with **qwen3.5:4b** in the local Ollama app.

| Area                      | State                                                                  |
| ------------------------- | ---------------------------------------------------------------------- |
| Ingredients and recipes   | Implemented: create and list via the API and the UI                    |
| Database schema           | Implemented: `Ingredient`, `Recipe`, `RecipeIngredient`; created with `create_all` at start-up (no migrations yet) |
| Knowledge base            | Implemented: TheMealDB import (`make seed`), idempotent upserts, chunking + embeddings in `recipe_chunks` (pgvector, HNSW) |
| RAG search                | Implemented: `POST /api/recipes/search` (semantic search with category/cuisine filters) |
| LLM                       | Implemented: `POST /api/assistant/ask`, answers grounded in retrieved recipes (local Ollama app) |
| Fridge suggestions        | Implemented: `POST /api/fridge/suggestions`, constraint-checked (allergens, diets, dislikes) |
| Meal planning             | Implemented: `POST /api/meal-plans`, weekly plans (goals, prep-time limit, restrictions, preferences, use-up items), shopping list, saved plans |
| Nutrition & tracking      | Implemented: estimated nutrition and prep time per recipe, daily goals, food log, day summaries and history |
| AI recipe generation      | Implemented: `POST /api/inventions` (new recipes from the fridge or an idea, adapted variants of existing ones), validated with repair and fallbacks; `POST /api/inventions/save` |
| Backend tests             | CRUD, chunking, ingestion, search (incl. fused queries), assistant, fridge, meal plans, recipe invention, substitutions, nutrition, tracking, HTTP clients; SQLite by default, optionally Postgres |
| Frontend tests            | None yet                                                               |

```
.
├── backend/              FastAPI app (uv-managed, Python 3.12)
│   ├── app/
│   │   ├── api/          routers (ingredients, recipes, assistant, fridge, meal plans, tracking, inventions, health), deps, error handlers
│   │   ├── clients/      HTTP clients: Ollama (chat + embeddings), TheMealDB
│   │   ├── core/         settings (env) and domain exceptions
│   │   ├── crud/         database access, incl. the vector store query (`crud/chunk.py`)
│   │   ├── db/           declarative Base, async engine/session, `get_db` dependency
│   │   ├── models/       Ingredient, Recipe, RecipeIngredient, RecipeChunk (`embedding vector(768)`)
│   │   ├── schemas/      Pydantic request/response models
│   │   ├── services/     chunking, indexing, ingestion, recipe_search, assistant, fridge, meal_plan,
│   │   │                 invention, dietary + substitutions rules, nutrition, prep_time, llm protocols
│   │   └── cli.py        `python -m app.cli ingest-mealdb | reindex | llm-status | invent`
│   └── tests/            pytest suite
├── frontend/             React + Vite + TypeScript
├── db/init/              SQL run on first DB start (enables pgvector)
├── docker-compose.yml    db + backend + frontend
└── .env.example          configuration template (copy to `.env`)
```

## LLM setup (Ollama)

The backend talks only to the **local Ollama app** (`http://localhost:11434`; from Docker `http://host.docker.internal:11434`). No API key is needed.

| Role       | Default model                | Setting |
| ---------- | ---------------------------- | ------- |
| Chat       | `qwen3.5:4b`, thinking off   | `LLM_MODEL`, `LLM_THINK` |
| Embeddings | `nomic-embed-text` (768-dim) | `EMBEDDING_MODEL`, `EMBEDDING_DIM` |

```bash
ollama pull qwen3.5:4b
ollama pull nomic-embed-text
make llm-status                 # or GET /health/llm
```

Any Ollama model works as `LLM_MODEL`. That includes `-cloud` models such as `gemma4:31b-cloud` (after `ollama signin`), but those need usage credits on the ollama.com account; without them chat fails with `402`, which the API reports as `503`. `LLM_THINK=true` turns on reasoning for models that support it. It's much slower on CPU.

## Run everything with Docker Compose

Requires Docker with the Compose plugin.

```bash
# create your local config, then edit .env and change the credentials if needed
cp .env.example .env

docker compose up --build
```

| Service  | URL                                                      |
| -------- | -------------------------------------------------------- |
| Frontend | http://localhost:5173                                    |
| Backend  | http://localhost:8000 (interactive docs: `/docs`)        |
| Postgres | `localhost:5433` (host port set by `POSTGRES_PORT`; user/password/db: `recipe`/`recipe`/`recipe_planner`) |

On start-up the backend runs `CREATE EXTENSION IF NOT EXISTS vector` and creates the tables. Then load the knowledge base (about 300 recipes, takes a few minutes):

```bash
make seed                    # or: docker compose exec backend python -m app.cli ingest-mealdb
make seed ARGS="--limit 30"  # quicker sample
```

Re-running `make seed` is cheap. Recipes are upserted by `(source, external_id)` and only re-embedded when their text or the embedding model changed.

> **Upgrading from milestone 1:** the schema changed (new `recipe_chunks` table and new `recipes` columns) and there are no migrations yet. Run `make reset` (it deletes the database volume), then `make up` and `make seed`.

Stop the stack with `docker compose down` (add `-v` to also delete the database volume).

> The frontend calls the backend directly from the browser at `VITE_API_URL` (default `http://localhost:8000`); this value is baked in at build time, so re-run `docker compose up --build` after changing it. The backend's CORS allow-list is `CORS_ORIGINS`.

Verify the pgvector extension is active:

```bash
docker compose exec db psql -U recipe -d recipe_planner -c "\dx vector" -c "\d recipes"
```

## Linting, formatting and type checking (backend)

Requires [uv](https://docs.astral.sh/uv/); `uv run` installs the pinned Python 3.12 and the dependencies on first use.

```bash
cd backend
uv run ruff check .             # lint (add --fix to auto-fix)
uv run ruff format --check .    # check formatting (drop --check to reformat)
uv run mypy                     # strict type checking
```

## Tests (backend)

```bash
cd backend
uv run pytest
```

By default the tests use an in-memory SQLite database (via `aiosqlite`), so they need **no running services**; the `embedding` column transparently falls back to JSON there. FastAPI's `get_db` dependency is overridden with a per-test database, so every test starts from an empty schema.

To run the same suite against real PostgreSQL + pgvector instead (e.g. the Compose database; use a throw-away database since tables are dropped after each test):

```bash
docker compose up -d db
docker compose exec db createdb -U recipe recipe_test
cd backend
TEST_DATABASE_URL=postgresql+asyncpg://recipe:recipe@localhost:5433/recipe_test uv run pytest
```

Running tests inside the backend container is not supported because the image deliberately excludes dev dependencies and tests.

## API overview

| Method | Path                    | Description                                              |
| ------ | ----------------------- | -------------------------------------------------------- |
| GET    | `/health`               | Liveness check                                           |
| GET    | `/health/llm`           | Reachability of the chat/embedding servers and whether the models are installed |
| POST   | `/api/ingredients`      | Create an ingredient (names are trimmed + lowercased; `409` on duplicates) |
| GET    | `/api/ingredients`      | List ingredients                                         |
| POST   | `/api/recipes`          | Create a recipe (`ingredients: [{ingredient_id, quantity, unit}]`, optional `category`, `area`, `tags`); indexed right away (best effort) |
| GET    | `/api/recipes`          | List recipes (`skip`, `limit`)                           |
| GET    | `/api/recipes/{id}`     | Get one recipe                                           |
| POST   | `/api/recipes/search`   | Semantic search: `{query, limit, filters: {category, area}, min_score}` → recipes with their matching chunks |
| POST   | `/api/assistant/ask`    | RAG answer: `{question, max_recipes, filters}` → `{answer, model, sources}` |
| POST   | `/api/fridge/suggestions` | Recipes for what's in the fridge, checked against allergens, diet and dislikes |
| GET    | `/api/recipes/{id}/nutrition` | Estimated kcal/macros (total and per serving), servings, prep time |
| POST   | `/api/meal-plans`       | Generate and save a plan: `{days, slots, goals, max_prep_minutes, allergens, diet, avoid, preferences, use_up, max_repeats, people}` (`422` if no recipe fits) |
| GET    | `/api/meal-plans`, `/api/meal-plans/{id}` | Saved plans; a plan's nutrition and shopping list are recomputed from its recipes |
| DELETE | `/api/meal-plans/{id}`  | Delete a plan (logged food is kept)                      |
| POST   | `/api/meal-plans/{id}/days/{day}/log` | Log a plan day's meals (re-logging replaces them) |
| GET/PUT | `/api/tracking/goals`  | Daily kcal/protein/carbs/fat goals (EU reference intakes by default; also the default for plans) |
| POST   | `/api/tracking/entries` | Log `{recipe_id, servings}` (estimated) or `{name, kcal, ...}` (manual) |
| DELETE | `/api/tracking/entries/{id}` | Delete a log entry                                  |
| GET    | `/api/tracking/days/{date}` | Entries, totals, goals and what's left               |
| GET    | `/api/tracking/history` | Daily totals for `start`..`end` (default: the last 7 days) |
| POST   | `/api/inventions`       | Invent or adapt a recipe: `{ingredients, idea, base_recipe_id, allergens, diet, avoid, max_prep_minutes, servings, only_fridge}` → recipe, `strategy`, substitutions, nutrition, sources, validation report (`404` unknown base recipe, `422` if nothing fits) |
| POST   | `/api/inventions/save`  | Save an invented recipe (`source: "invented"`) and index it for search |

LLM failures map to `503` (Ollama unreachable, model missing, no cloud credits) or `502` (invalid upstream response).

## RAG pipeline

```
TheMealDB ──► ingestion ──► chunking ──► embeddings (Ollama) ──► recipe_chunks (pgvector, HNSW)
                                                                          │
question ──► embed query ──► top-k chunks (cosine) ──► group by recipe ──►│ sources
                                    └──► full recipes as numbered context ──► qwen3.5:4b ──► answer
```

- **Ingestion** (`clients/themealdb.py`, `services/ingestion.py`): one `search.php?f=<letter>` request per letter. Free-text measures such as `1 1/2 cups` are parsed into quantity + unit, and ingredients are normalized and shared across recipes.
- **Chunking** (`services/chunking.py`): one *overview* chunk (title, category, cuisine, tags, ingredients) plus *instructions* chunks. The instructions are split on steps, packed up to `CHUNK_MAX_CHARS` and overlap by one step. Every chunk starts with the recipe title.
- **Indexing** (`services/indexing.py`): a recipe's chunks are rebuilt only when its text or the embedding model changed. `make reindex` catches up on recipes created while the embedder was down.
- **Retrieval** (`crud/chunk.py`, `services/recipe_search.py`): pgvector `<=>` on PostgreSQL. A recipe's score is its best chunk's cosine similarity. The SQLite test suite uses an exact numpy fallback. Features that know several things about the request (fridge contents, a free-text wish, a base recipe) run one query each and merge them with **reciprocal rank fusion** (`search_fused`), since a single embedding of a long mixed query blurs its parts.
- **Generation** (`services/assistant.py`): the retrieved recipes go into the prompt as numbered context. The model answers only from them, cites `[n]` and replies in the question's language. If nothing is retrieved, the LLM isn't called.
- The services depend on the `Embedder` / `ChatModel` protocols (`services/llm.py`), so the provider can be swapped and the tests use deterministic fakes.
- `nomic-embed-text` is English-centric, and TheMealDB is English. For non-English queries, consider a multilingual embedder such as `bge-m3` (`EMBEDDING_DIM=1024`, then `make reset && make seed`).

## Meal planning & nutrition

```
request ──► one search per meal slot ──► candidates ──► hard constraints (allergens, diet, avoid, prep limit) ──► excluded
                                              │
                                              └──► numbered context ──► LLM draft (JSON schema) ──► validate & optimize ──► saved plan
```

- **Nutrition** (`services/nutrition.py`): TheMealDB has no nutrition data, so it's estimated. Ingredient names are matched against a food lexicon (per 100 g, rounded USDA values; the most specific phrase wins, so "chicken stock" is stock). Measures (`1.5 cups`, `200 g`, `2 large`, `1 can`) become grams through piece weights and densities. Servings are estimated from the recipe's size (at most ~450 g or ~700 kcal per serving), and large amounts of frying oil count only what's absorbed. On a sample of 415 TheMealDB recipes, the lexicon recognizes ~98% of ingredient lines. Unknown ingredients count as zero and are reported (`coverage`, `unmatched_ingredients`).
- **Prep time** (`services/prep_time.py`): hands-on time from the ingredient count plus every duration the instructions mention ("simmer 20 minutes", "1-1½ hours", "overnight"; ranges count with their upper bound).
- **Plan generation** (`services/meal_plan.py`): the model sees per-serving kcal/macros, prep time, suitable meals, fresh ingredients and use-up matches for each candidate, and returns `{meals: [{day, slot, recipe}], summary}`. The JSON schema only allows valid days, slots and recipe numbers.
- **Validation and adjustment**: a recipe twice on one day or beyond `max_repeats` is dropped. Then a local search fills empty slots and swaps meals while that improves an objective made of: distance to the daily goals (after scaling each day's portions in quarter servings, 0.5–2), single-use perishables (waste), use of `use_up` items, slot fit (no dessert for dinner) and variety. The model's picks get a bonus, so they're only replaced for a real gain. Every change is listed in `adjustments` with its reason. If the reply isn't valid JSON, the optimizer plans everything.
- Generating a week with `qwen3.5:4b` on a laptop takes a few minutes, mostly prompt processing (`MEAL_PLAN_CONTEXT_RECIPES` sets how many candidates go into the prompt). The Ollama timeout is `OLLAMA_TIMEOUT_SECONDS` (300 s).
- The new tables (`meal_plans`, `meal_plan_entries`, `nutrition_goals`, `food_log_entries`) are created at start-up; no `make reset` is needed when upgrading from milestone 3.

## Recipe invention

```
request ──► fused retrieval (fridge, idea, base recipe) ──► references + conflicts ──► safe swaps (rules)
                                                                     │
          ┌──────────────── repair (problems fed back) ◄── fail ─────┤
          ▼                                                          │
LLM draft (JSON schema) ──► validate (dietary rules, structure, prep time, fridge-only) ──► pass ──► recipe
                                  │ still failing
                                  ▼
          rule-adapted draft ──► validate ──► pass ──► recipe
                                  │ fail
                                  ▼
          base / retrieved recipe + rules ──► validate ──► pass ──► recipe   (else 422)
```

- **Modes**: invent from what's in the fridge (`ingredients`, optionally `only_fridge`), from a free-text `idea`, or adapt an existing recipe (`base_recipe_id`): "make this dairy-free", "a vegan version", "use my chickpeas instead". The modes combine.
- **Grounding** (`services/invention.py`): the fridge, the idea and the base recipe are separate retrieval queries fused by rank. The best `INVENTION_CONTEXT_RECIPES` references go into the prompt with amounts and an abbreviated method. The model is told to borrow their techniques and pairings, and to list which references it drew on (`sources[].used`).
- **Safe swaps** (`services/substitutions.py`): a table of substitutes for dairy, eggs, gluten, meat, fish, nuts, sesame, soy, honey and more, in order of preference. Each candidate is re-checked against *all* restrictions, so with dairy and gluten allergies, milk becomes soy milk rather than oat milk. The swaps for the restricted ingredients of the base and reference recipes are given to the model as hints.
- **Validation** (hard): no restricted ingredient in the ingredient list, title, summary or steps. Steps are checked phrase by phrase (`DietaryConstraints.text_violations`), so "coconut milk and milk" still counts the second milk, and "instead of butter" counts too. A recipe also needs at least two ingredients and two steps. **Soft goals**: the prep-time limit (estimated as for stored recipes) and `only_fridge`. A recipe that misses a soft goal triggers a repair, and is returned with a warning if it still misses it. A recipe that breaks a hard rule is never returned.
- **Fallbacks**, reported as `strategy`:
  - `llm`: the first draft passed.
  - `llm_repaired`: the model was shown its draft and the list of problems, and fixed them (`INVENTION_MAX_REPAIRS`, default 1). An invalid JSON reply is retried the same way.
  - `rule_adapted`: the rules swapped the remaining restricted ingredients in the model's last draft and rewrote their mentions in the text ("cream" → "coconut cream", while existing "coconut milk" stays).
  - `retrieved_fallback`: the model produced nothing usable, so the base recipe or the best retrieved one is made compliant by the same rules.
  - Every step on the way is listed in `validation.rejected`. If nothing passes, the API answers `422`. If Ollama is unreachable, the API answers `503` and doesn't mask it with a fallback.
- **Output**: ingredients with amounts and a `have` flag, steps, substitutions (marked `llm` or `rules`), estimated nutrition per serving and prep time, and the sources. `POST /api/inventions/save` stores the recipe as `source: "invented"` and indexes it, so it shows up in search, the fridge and meal plans.
- With `qwen3.5:4b` on a laptop, one draft takes about 1.5–2 minutes (measured 94–117 s); each repair adds about as much again.

## Demo

With the stack running (`make up-d`), the knowledge base seeded (`make seed`) and the Ollama models pulled, open http://localhost:5173, or use the API/CLI:

1. **Creative dish from the fridge**: "Invent a recipe" panel, ingredients `chickpeas, spinach, coconut milk, rice`, idea `cosy weeknight dinner`, diet *Vegan*, max time 40.
   ```bash
   make invent ARGS='--ingredients "chickpeas, spinach, coconut milk, rice" --idea "cosy weeknight dinner" --diet vegan --max-minutes 40'
   ```
2. **Allergen-safe variant**: pick a creamy recipe (e.g. a chicken pasta) under "Adapt", tick *Dairy* and *Gluten*. The substitutions list which ingredients changed and whether the LLM or the rules changed them.
   ```bash
   curl -s localhost:8000/api/inventions -H 'Content-Type: application/json' \
     -d '{"base_recipe_id": 1, "allergens": ["dairy", "gluten"]}' | jq '.strategy, .substitutions'
   ```
3. **Fridge-only cooking**: tick "Only what I have". Extra ingredients are sent back to the model for repair, and any that remain are shown as a warning.
4. **Fallbacks**: set `LLM_MODEL=qwen2.5:0.5b` (a model too small for the schema) and repeat step 2. The response is `rule_adapted` or `retrieved_fallback`, still compliant, and `validation.rejected` shows why.
5. **Save** the recipe, then find it with semantic search, the fridge panel or the next meal plan.
