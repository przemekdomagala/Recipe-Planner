import { useState, type SubmitEventHandler } from 'react'
import {
  inventRecipe,
  saveInvention,
  type Allergen,
  type Diet,
  type InventionResponse,
  type InventionStrategy,
  type Recipe,
} from '../api'
import { formatNutrients, optionalNumber } from '../format'
import { ALLERGENS, DIETS, splitList } from '../restrictions'

/** What each strategy means, shown next to the recipe. */
const STRATEGY_LABELS: Record<InventionStrategy, string> = {
  llm: 'Written by the LLM, passed every check',
  llm_repaired: 'Written by the LLM, fixed after a failed check',
  rule_adapted: 'LLM draft, made safe by the substitution rules',
  retrieved_fallback: 'Knowledge-base recipe, made safe by the substitution rules',
}

/** `200 g chickpeas`, `2 garlic`, `salt`. */
const ingredientLine = (name: string, quantity: number | null, unit: string | null): string =>
  [quantity !== null ? String(quantity) : '', unit ?? '', name].filter(Boolean).join(' ')

/** The invented recipe with its checks, substitutions, sources and a save button. */
function InventionResult({
  result,
  onSaved,
}: {
  result: InventionResponse
  onSaved: () => void
}) {
  const [saving, setSaving] = useState(false)
  const [savedId, setSavedId] = useState<number | null>(null)
  const [error, setError] = useState<string | null>(null)
  const { recipe, validation } = result
  const meta = [recipe.category, recipe.area].filter(Boolean).join(' · ')
  const usedSources = result.sources.filter((source) => source.used)

  /** Store the recipe in the knowledge base. */
  const save = async () => {
    setSaving(true)
    setError(null)
    try {
      setSavedId((await saveInvention(recipe)).id)
      onSaved()
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Saving failed')
    } finally {
      setSaving(false)
    }
  }

  return (
    <article className="invention">
      <h3>
        {recipe.title}
        <span className="badge">{result.strategy.replace('_', ' ')}</span>
      </h3>
      <p className="muted small">{STRATEGY_LABELS[result.strategy]}</p>
      {recipe.summary && <p>{recipe.summary}</p>}
      <p className="muted">
        {meta && `${meta} · `}
        {recipe.servings} servings · ~{result.prep_minutes} min · per serving{' '}
        {formatNutrients(result.per_serving)}
      </p>

      <div className="grid">
        <div>
          <h4>Ingredients</h4>
          <ul className="adaptations">
            {recipe.ingredients.map((item) => (
              <li key={item.name}>
                {ingredientLine(item.name, item.quantity, item.unit)}
                {item.have && <span className="muted"> ✓ have</span>}
              </li>
            ))}
          </ul>
        </div>
        <div>
          <h4>Steps</h4>
          <ol className="adaptations">
            {recipe.steps.map((step, i) => (
              <li key={i}>{step}</li>
            ))}
          </ol>
        </div>
      </div>

      {result.substitutions.length > 0 && (
        <>
          <h4>Substitutions</h4>
          <ul className="adaptations">
            {result.substitutions.map((swap, i) => (
              <li key={i}>
                <strong>
                  {swap.original} → {swap.substitute ?? 'leave out'}
                </strong>
                {swap.reason && `: ${swap.reason}`}
                <span className="muted small"> ({swap.source === 'llm' ? 'LLM' : 'rules'})</span>
              </li>
            ))}
          </ul>
        </>
      )}

      {validation.warnings.map((warning) => (
        <p key={warning} className="warning">
          ⚠ {warning}
        </p>
      ))}
      <p className="muted small">
        {result.base_recipe && `Adapted from ${result.base_recipe.title}. `}
        {usedSources.length > 0 &&
          `Inspired by ${usedSources.map((source) => source.title).join(', ')}. `}
        {result.model ? `Written by ${result.model}. ` : ''}
        Restrictions are checked against ingredient names and steps; always read the labels.
      </p>
      {validation.rejected.length > 0 && (
        <details>
          <summary className="muted">
            {validation.attempts} draft(s); {validation.rejected.length} problem(s) fixed on the
            way
          </summary>
          <ul>
            {validation.rejected.map((problem, i) => (
              <li key={i} className="muted small">
                {problem}
              </li>
            ))}
          </ul>
        </details>
      )}

      <div className="row">
        <button type="button" onClick={save} disabled={saving || savedId !== null}>
          {savedId !== null ? `Saved as recipe #${savedId}` : 'Save to my recipes'}
        </button>
      </div>
      {error && <p className="error">{error}</p>}
    </article>
  )
}

/**
 * "Invent a recipe": a new dish from the fridge or an idea, or an allergen-safe variant
 * of an existing recipe, grounded in the knowledge base and checked by the dietary rules.
 */
export function InventionPanel({
  recipes,
  onSaved,
}: {
  recipes: Recipe[]
  onSaved: () => void
}) {
  const [fridge, setFridge] = useState('')
  const [idea, setIdea] = useState('')
  const [baseId, setBaseId] = useState('')
  const [allergens, setAllergens] = useState<Set<Allergen>>(new Set())
  const [diet, setDiet] = useState<Diet | ''>('')
  const [avoid, setAvoid] = useState('')
  const [maxPrep, setMaxPrep] = useState('')
  const [servings, setServings] = useState(2)
  const [onlyFridge, setOnlyFridge] = useState(false)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const [result, setResult] = useState<InventionResponse | null>(null)

  const ingredients = splitList(fridge)
  const canSubmit = ingredients.length > 0 || idea.trim() !== '' || baseId !== ''

  /** Add or remove an allergen from the selection. */
  const toggleAllergen = (allergen: Allergen) =>
    setAllergens((prev) => {
      const next = new Set(prev)
      if (next.has(allergen)) next.delete(allergen)
      else next.add(allergen)
      return next
    })

  /** Ask the backend to invent a recipe for the current inputs. */
  const handleSubmit: SubmitEventHandler<HTMLFormElement> = async (event) => {
    event.preventDefault()
    if (!canSubmit) return
    setLoading(true)
    setError(null)
    try {
      setResult(
        await inventRecipe({
          ingredients,
          idea: idea.trim() || null,
          base_recipe_id: baseId ? Number(baseId) : null,
          allergens: [...allergens],
          diet: diet || null,
          avoid: splitList(avoid),
          max_prep_minutes: optionalNumber(maxPrep),
          servings,
          only_fridge: onlyFridge && ingredients.length > 0,
        }),
      )
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Request failed')
    } finally {
      setLoading(false)
    }
  }

  return (
    <section className="assistant">
      <h2>Invent a recipe</h2>
      <form className="column" onSubmit={handleSubmit}>
        <input
          value={fridge}
          onChange={(event) => setFridge(event.target.value)}
          placeholder="What you have, comma-separated: chickpeas, spinach, coconut milk"
          aria-label="Ingredients at hand"
        />
        <input
          value={idea}
          onChange={(event) => setIdea(event.target.value)}
          placeholder="Idea, e.g. a cosy curry ready in 30 minutes"
          maxLength={300}
          aria-label="Idea"
        />
        <select
          value={baseId}
          onChange={(event) => setBaseId(event.target.value)}
          aria-label="Recipe to adapt"
        >
          <option value="">Invent from scratch (or pick a recipe to adapt)</option>
          {recipes.map((recipe) => (
            <option key={recipe.id} value={recipe.id}>
              Adapt: {recipe.title}
            </option>
          ))}
        </select>
        <fieldset className="allergens">
          <legend className="muted">Allergies</legend>
          {ALLERGENS.map(({ value, label }) => (
            <label key={value} className="check">
              <input
                type="checkbox"
                checked={allergens.has(value)}
                onChange={() => toggleAllergen(value)}
              />
              {label}
            </label>
          ))}
        </fieldset>
        <div className="row wrap">
          <select
            value={diet}
            onChange={(event) => setDiet(event.target.value as Diet | '')}
            aria-label="Diet"
          >
            {DIETS.map(({ value, label }) => (
              <option key={value} value={value}>
                {label}
              </option>
            ))}
          </select>
          <input
            value={avoid}
            onChange={(event) => setAvoid(event.target.value)}
            placeholder="Avoid (comma-separated): mushroom"
            aria-label="Ingredients to avoid"
          />
        </div>
        <div className="row wrap">
          <label className="field">
            <span className="muted small">Max time (min)</span>
            <input
              type="number"
              min={10}
              max={480}
              value={maxPrep}
              onChange={(event) => setMaxPrep(event.target.value)}
              placeholder="any"
            />
          </label>
          <label className="field">
            <span className="muted small">Servings</span>
            <input
              type="number"
              min={1}
              max={12}
              value={servings}
              onChange={(event) => setServings(Number(event.target.value) || 2)}
            />
          </label>
          <label className="check">
            <input
              type="checkbox"
              checked={onlyFridge}
              disabled={ingredients.length === 0}
              onChange={(event) => setOnlyFridge(event.target.checked)}
            />
            Only what I have (plus staples)
          </label>
          <button type="submit" disabled={loading || !canSubmit}>
            Invent
          </button>
        </div>
      </form>

      {loading && (
        <p className="muted">Retrieving references, drafting and checking the recipe…</p>
      )}
      {error && <p className="error">{error}</p>}
      {!loading && result && (
        // Remount per result so the save state resets.
        <InventionResult key={JSON.stringify(result.recipe)} result={result} onSaved={onSaved} />
      )}
    </section>
  )
}
