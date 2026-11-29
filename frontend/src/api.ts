/**
 * Typed client for the Recipe Planner backend API.
 *
 * The interfaces below mirror the backend's Pydantic schemas; keep them in sync.
 */

/** Ingredient as returned by the API (`IngredientRead`). */
export interface Ingredient {
  id: number
  name: string
}

/** One ingredient line of a recipe, with an optional amount (`RecipeIngredientRead`). */
export interface RecipeIngredient {
  ingredient: Ingredient
  quantity: number | null
  unit: string | null
}

/** Recipe as returned by the API (`RecipeRead`). */
export interface Recipe {
  id: number
  title: string
  instructions: string
  /** `"user"` or the dataset the recipe was imported from, e.g. `"themealdb"`. */
  source: string
  category: string | null
  /** Cuisine, e.g. `"Italian"`. */
  area: string | null
  tags: string[]
  thumbnail_url: string | null
  source_url: string | null
  ingredients: RecipeIngredient[]
}

/** Payload for creating a recipe (`RecipeCreate`). */
export interface NewRecipe {
  title: string
  instructions: string
  ingredients: { ingredient_id: number }[]
}

/** Backend base URL; Vite inlines `VITE_API_URL` at build time. */
const API_URL: string = import.meta.env.VITE_API_URL ?? 'http://localhost:8000'

/**
 * Send a JSON request to the backend and parse the JSON response.
 *
 * @param path - API path starting with `/`, e.g. `/api/recipes`.
 * @param init - Extra `fetch` options (method, body, headers).
 * @returns The parsed response body.
 * @throws Error carrying the backend's `detail` message (or the status text) on non-2xx responses.
 */
async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(`${API_URL}${path}`, {
    ...init,
    headers: { 'Content-Type': 'application/json', ...init?.headers },
  })
  if (!response.ok) {
    let detail = response.statusText
    try {
      const body: unknown = await response.json()
      if (typeof body === 'object' && body !== null && 'detail' in body) {
        const raw = (body as { detail: unknown }).detail
        detail = typeof raw === 'string' ? raw : JSON.stringify(raw)
      }
    } catch {
      // Response had no JSON body; keep the status text.
    }
    throw new Error(detail)
  }
  // 204 No Content (deletes) has no body to parse.
  if (response.status === 204) return undefined as T
  return (await response.json()) as T
}

/** Fetch all ingredients, sorted by name. */
export const listIngredients = (): Promise<Ingredient[]> => request('/api/ingredients')

/** Create an ingredient; the backend normalizes the name and rejects duplicates. */
export const createIngredient = (name: string): Promise<Ingredient> =>
  request('/api/ingredients', { method: 'POST', body: JSON.stringify({ name }) })

/** Fetch recipes in creation order. */
export const listRecipes = (): Promise<Recipe[]> => request('/api/recipes')

/** Create a recipe with links to existing ingredients. */
export const createRecipe = (recipe: NewRecipe): Promise<Recipe> =>
  request('/api/recipes', { method: 'POST', body: JSON.stringify(recipe) })

/** Optional metadata filters for search and the assistant (`RecipeSearchFilters`). */
export interface SearchFilters {
  category?: string | null
  area?: string | null
}

/** A recipe chunk that matched a query (`MatchedChunk`). */
export interface MatchedChunk {
  kind: 'overview' | 'instructions'
  content: string
  /** Cosine similarity to the query (higher is better). */
  score: number
}

/** One recipe found by semantic search (`RecipeSearchHit`). */
export interface SearchHit {
  recipe_id: number
  title: string
  category: string | null
  area: string | null
  thumbnail_url: string | null
  /** Similarity of the best-matching chunk. */
  score: number
  matches: MatchedChunk[]
}

/** Semantic search results (`RecipeSearchResponse`). */
export interface SearchResponse {
  query: string
  results: SearchHit[]
}

/** The assistant's answer and the recipes it was grounded on (`AskResponse`). */
export interface AskResponse {
  question: string
  answer: string
  /** Chat model that wrote the answer; `null` when no recipe matched and no LLM ran. */
  model: string | null
  sources: SearchHit[]
}

/** Semantic recipe search over the knowledge base. */
export const searchRecipes = (
  query: string,
  limit = 6,
  filters: SearchFilters = {},
): Promise<SearchResponse> =>
  request('/api/recipes/search', {
    method: 'POST',
    body: JSON.stringify({ query, limit, filters }),
  })

/** Ask the RAG assistant a cooking question. */
export const askAssistant = (
  question: string,
  filters: SearchFilters = {},
): Promise<AskResponse> =>
  request('/api/assistant/ask', { method: 'POST', body: JSON.stringify({ question, filters }) })

/** The 14 major EU allergens (`Allergen`); milk is called `dairy`. */
export type Allergen =
  | 'gluten'
  | 'crustaceans'
  | 'eggs'
  | 'fish'
  | 'peanuts'
  | 'soy'
  | 'dairy'
  | 'tree_nuts'
  | 'celery'
  | 'mustard'
  | 'sesame'
  | 'sulphites'
  | 'lupin'
  | 'molluscs'

/** Dietary patterns that rule out whole food groups (`Diet`). */
export type Diet = 'vegetarian' | 'vegan' | 'pescatarian'

/** What's in the fridge plus the restrictions every suggestion must respect (`FridgeRequest`). */
export interface FridgeRequest {
  ingredients: string[]
  allergens?: Allergen[]
  diet?: Diet | null
  /** Other ingredients to keep out (dislikes, intolerances). */
  avoid?: string[]
  /** Free-text wish, e.g. "quick weeknight dinner". */
  note?: string | null
  /** 1–5, default 3. */
  max_suggestions?: number
  /** Count salt, pepper, oil, water and sugar as available (default true). */
  assume_staples?: boolean
  filters?: SearchFilters
}

/** A change to a recipe: an ingredient swap or removal, or a plain tip (`Adaptation`). */
export interface Adaptation {
  /** Recipe ingredient replaced; `null` for a plain tip. */
  replace: string | null
  /** What to use instead; `null` means leave it out. */
  substitute: string | null
  note: string
}

/** A constraint-checked recipe suggestion (`FridgeSuggestion`). */
export interface FridgeSuggestion {
  rank: number
  recipe_id: number
  title: string
  category: string | null
  area: string | null
  thumbnail_url: string | null
  /** Why it fits, written by the LLM; `null` when ranked without it. */
  reason: string | null
  used_ingredients: string[]
  missing_ingredients: string[]
  adaptations: Adaptation[]
  /** Share (0–1) of the adapted recipe's non-staple ingredients you have. */
  coverage: number
  similarity: number
}

/** A retrieved recipe dropped for breaking the restrictions (`ExcludedRecipe`). */
export interface ExcludedRecipe {
  recipe_id: number
  title: string
  /** E.g. `"butter: contains dairy"`. */
  reasons: string[]
}

/** Ranked fridge suggestions (`FridgeResponse`). */
export interface FridgeResponse {
  /** The normalized fridge contents. */
  ingredients: string[]
  suggestions: FridgeSuggestion[]
  excluded: ExcludedRecipe[]
  /** Chat model that ranked the suggestions; `null` if none did. */
  model: string | null
}

/** Ask for recipes that use what's in the fridge and respect the given restrictions. */
export const suggestFromFridge = (fridge: FridgeRequest): Promise<FridgeResponse> =>
  request('/api/fridge/suggestions', { method: 'POST', body: JSON.stringify(fridge) })

/** A meal of the day (`MealSlot`). */
export type MealSlot = 'breakfast' | 'lunch' | 'dinner'

/** Energy and macronutrients; estimates (`Nutrients`). */
export interface Nutrients {
  kcal: number
  protein_g: number
  carbs_g: number
  fat_g: number
}

/** Daily targets; `null` means no target (`NutritionGoals`). */
export interface NutritionGoals {
  kcal: number | null
  protein_g: number | null
  carbs_g: number | null
  fat_g: number | null
}

/** What a weekly plan must achieve and respect (`MealPlanRequest`). */
export interface MealPlanRequest {
  /** ISO date; defaults to today. */
  start_date?: string | null
  /** 1–7, default 7. */
  days?: number
  slots?: MealSlot[]
  /** Defaults to the saved tracking goals. */
  goals?: NutritionGoals | null
  max_prep_minutes?: number | null
  allergens?: Allergen[]
  diet?: Diet | null
  avoid?: string[]
  preferences?: string | null
  /** Ingredients at home that the plan should use up. */
  use_up?: string[]
  /** Times one recipe may appear, default 2. */
  max_repeats?: number
  /** Scales the shopping list, default 1. */
  people?: number
}

/** One meal of a plan; nutrition is for the planned servings (`PlannedMeal`). */
export interface PlannedMeal {
  slot: MealSlot
  recipe_id: number
  title: string
  category: string | null
  area: string | null
  thumbnail_url: string | null
  /** Recipe servings per person, scaled toward the kcal goal. */
  servings: number
  prep_minutes: number
  nutrition: Nutrients
  /** `"llm"` if the model chose it, `"optimizer"` if the validation did. */
  source: 'llm' | 'optimizer'
}

/** One day of a plan (`PlanDay`). */
export interface PlanDay {
  day: number
  date: string
  meals: PlannedMeal[]
  totals: Nutrients
}

/** An ingredient to buy for the plan (`ShoppingItem`). */
export interface ShoppingItem {
  name: string
  amounts: string[]
  meals: number
  perishable: boolean
  /** Listed in `use_up`, so already at home. */
  have: boolean
}

/** A saved plan without its contents (`MealPlanSummary`). */
export interface MealPlanSummary {
  id: number
  created_at: string
  start_date: string
  days: number
  slots: MealSlot[]
  model: string | null
}

/** A saved plan with meals, nutrition, shopping list and validation notes (`MealPlanRead`). */
export interface MealPlan extends MealPlanSummary {
  goals: NutritionGoals
  restrictions: string
  preferences: string | null
  summary: string | null
  plan: PlanDay[]
  daily_average: Nutrients
  shopping_list: ShoppingItem[]
  /** Perishables only one meal uses (likely waste). */
  single_use_perishables: string[]
  /** Changes made to the model's draft, and why. */
  adjustments: string[]
  warnings: string[]
  excluded: ExcludedRecipe[]
}

/** Generate and save a plan (can take a few minutes with a local model). */
export const createMealPlan = (body: MealPlanRequest): Promise<MealPlan> =>
  request('/api/meal-plans', { method: 'POST', body: JSON.stringify(body) })

/** Saved plans, newest first. */
export const listMealPlans = (): Promise<MealPlanSummary[]> => request('/api/meal-plans')

/** One saved plan. */
export const getMealPlan = (id: number): Promise<MealPlan> => request(`/api/meal-plans/${id}`)

/** Delete a saved plan (logged food is kept). */
export const deleteMealPlan = (id: number): Promise<void> =>
  request(`/api/meal-plans/${id}`, { method: 'DELETE' })

/** One logged meal or snack (`FoodLogRead`). */
export interface FoodLogEntry {
  id: number
  eaten_on: string
  slot: MealSlot | null
  recipe_id: number | null
  meal_plan_id: number | null
  name: string
  servings: number | null
  nutrition: Nutrients
}

/** What's left of each goal; negative = over, `null` = no goal (`Remaining`). */
export type Remaining = NutritionGoals

/** A day of the food log against the goals (`DaySummary`). */
export interface DaySummary {
  date: string
  entries: FoodLogEntry[]
  totals: Nutrients
  goals: NutritionGoals
  remaining: Remaining
}

/** Payload for logging food: a recipe, or a name with kcal (`FoodLogCreate`). */
export interface NewFoodLogEntry {
  eaten_on?: string | null
  slot?: MealSlot | null
  recipe_id?: number | null
  servings?: number
  name?: string | null
  kcal?: number | null
  protein_g?: number | null
  carbs_g?: number | null
  fat_g?: number | null
}

/** Log every meal of a plan day (replaces an earlier log of that day). */
export const logMealPlanDay = (planId: number, day: number): Promise<DaySummary> =>
  request(`/api/meal-plans/${planId}/days/${day}/log`, { method: 'POST' })

/** The saved daily goals. */
export const getGoals = (): Promise<NutritionGoals> => request('/api/tracking/goals')

/** Save the daily goals (also the default for new plans). */
export const saveGoals = (goals: NutritionGoals): Promise<NutritionGoals> =>
  request('/api/tracking/goals', { method: 'PUT', body: JSON.stringify(goals) })

/** A day of the food log. */
export const getDay = (date: string): Promise<DaySummary> => request(`/api/tracking/days/${date}`)

/** Log a recipe or a manual entry. */
export const logFood = (entry: NewFoodLogEntry): Promise<FoodLogEntry> =>
  request('/api/tracking/entries', { method: 'POST', body: JSON.stringify(entry) })

/** Delete a food log entry. */
export const deleteFoodLogEntry = (id: number): Promise<void> =>
  request(`/api/tracking/entries/${id}`, { method: 'DELETE' })

/** What to invent: from the fridge, from an idea, or as a variant of a recipe (`InventionRequest`). */
export interface InventionRequest {
  ingredients?: string[]
  idea?: string | null
  /** Adapt this recipe instead of inventing from scratch. */
  base_recipe_id?: number | null
  allergens?: Allergen[]
  diet?: Diet | null
  avoid?: string[]
  /** 10–480 minutes. */
  max_prep_minutes?: number | null
  /** 1–12, default 2. */
  servings?: number
  /** Use only the listed ingredients (plus staples, if assumed). */
  only_fridge?: boolean
  assume_staples?: boolean
  filters?: SearchFilters
}

/** One ingredient line of an invented recipe (`InventedIngredient`). */
export interface InventedIngredient {
  name: string
  quantity: number | null
  unit: string | null
  /** In the fridge (or a staple). */
  have: boolean
}

/** A generated recipe; also the payload for saving it (`InventedRecipe`). */
export interface InventedRecipe {
  title: string
  summary: string
  category: string | null
  area: string | null
  tags: string[]
  servings: number
  ingredients: InventedIngredient[]
  steps: string[]
}

/** How the returned recipe came about, from most to least creative (`Strategy`). */
export type InventionStrategy = 'llm' | 'llm_repaired' | 'rule_adapted' | 'retrieved_fallback'

/** An ingredient changed for the restrictions or the fridge (`Substitution`). */
export interface Substitution {
  original: string
  /** `null` means it's left out. */
  substitute: string | null
  reason: string
  source: 'llm' | 'rules'
}

/** A knowledge-base recipe the invention was grounded on (`InventionSource`). */
export interface InventionSource {
  recipe_id: number
  title: string
  similarity: number
  /** The model says it drew on this recipe. */
  used: boolean
}

/** What the rules checked on the way to the returned recipe (`ValidationReport`). */
export interface ValidationReport {
  passed: boolean
  /** Model drafts generated (first draft + repairs). */
  attempts: number
  /** Problems of earlier drafts that led to a repair or a fallback. */
  rejected: string[]
  /** Soft goals the returned recipe misses (prep time, fridge-only). */
  warnings: string[]
}

/** An invented recipe that satisfies every restriction of the request (`InventionResponse`). */
export interface InventionResponse {
  recipe: InventedRecipe
  strategy: InventionStrategy
  substitutions: Substitution[]
  used_ingredients: string[]
  missing_ingredients: string[]
  per_serving: Nutrients
  /** Share (0–1) of ingredient lines the nutrition lexicon recognized. */
  nutrition_coverage: number
  prep_minutes: number
  base_recipe: InventionSource | null
  sources: InventionSource[]
  validation: ValidationReport
  /** Chat model that wrote the recipe; `null` for the retrieved fallback. */
  model: string | null
}

/** Invent (or adapt) a recipe grounded in the knowledge base and checked by the rules. */
export const inventRecipe = (invention: InventionRequest): Promise<InventionResponse> =>
  request('/api/inventions', { method: 'POST', body: JSON.stringify(invention) })

/** Save an invented recipe to the knowledge base (`source: "invented"`). */
export const saveInvention = (recipe: InventedRecipe): Promise<Recipe> =>
  request('/api/inventions/save', { method: 'POST', body: JSON.stringify(recipe) })
