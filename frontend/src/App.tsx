import { useCallback, useEffect, useState } from 'react'
import { listIngredients, listRecipes, type Ingredient, type Recipe } from './api'
import { AssistantPanel } from './components/AssistantPanel'
import { FridgePanel } from './components/FridgePanel'
import { IngredientForm } from './components/IngredientForm'
import { InventionPanel } from './components/InventionPanel'
import { MealPlanPanel } from './components/MealPlanPanel'
import { RecipeForm } from './components/RecipeForm'
import { RecipeList } from './components/RecipeList'
import { TrackerPanel } from './components/TrackerPanel'
import { todayIso } from './format'

/** Root component: loads ingredients and recipes and renders the forms and the list. */
function App() {
  const [ingredients, setIngredients] = useState<Ingredient[]>([])
  const [recipes, setRecipes] = useState<Recipe[]>([])
  const [error, setError] = useState<string | null>(null)
  // Logging a plan day remounts the tracker on that day.
  const [tracked, setTracked] = useState({ date: todayIso(), version: 0 })

  /** Reload ingredients and recipes from the backend, surfacing any error. */
  const refresh = useCallback(async () => {
    try {
      const [loadedIngredients, loadedRecipes] = await Promise.all([
        listIngredients(),
        listRecipes(),
      ])
      setIngredients(loadedIngredients)
      setRecipes(loadedRecipes)
      setError(null)
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Could not reach the backend')
    }
  }, [])

  useEffect(() => {
    // State is only set after the awaited fetch resolves, not synchronously.
    // oxlint-disable-next-line react/set-state-in-effect
    void refresh()
  }, [refresh])

  return (
    <main>
      <h1>Recipe Planner</h1>
      {error && <p className="error">Backend error: {error}</p>}
      <MealPlanPanel
        onLogged={(date) => setTracked((prev) => ({ date, version: prev.version + 1 }))}
      />
      <TrackerPanel
        key={`${tracked.date}-${tracked.version}`}
        initialDate={tracked.date}
        recipes={recipes}
      />
      <FridgePanel />
      <InventionPanel recipes={recipes} onSaved={refresh} />
      <AssistantPanel />
      <div className="grid">
        <div>
          <IngredientForm ingredients={ingredients} onCreated={refresh} />
          <RecipeForm ingredients={ingredients} onCreated={refresh} />
        </div>
        <RecipeList recipes={recipes} />
      </div>
    </main>
  )
}

export default App
