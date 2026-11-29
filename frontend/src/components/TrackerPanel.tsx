import { useCallback, useEffect, useState, type SubmitEventHandler } from 'react'
import {
  deleteFoodLogEntry,
  getDay,
  logFood,
  saveGoals,
  type DaySummary,
  type MealSlot,
  type NutritionGoals,
  type Recipe,
} from '../api'
import { formatNutrients, optionalNumber } from '../format'

type MacroKey = keyof NutritionGoals

const MACROS: { key: MacroKey; label: string; unit: string }[] = [
  { key: 'kcal', label: 'Energy', unit: 'kcal' },
  { key: 'protein_g', label: 'Protein', unit: 'g' },
  { key: 'carbs_g', label: 'Carbs', unit: 'g' },
  { key: 'fat_g', label: 'Fat', unit: 'g' },
]

/** A progress bar of a total against its goal (no bar without a goal). */
function MacroBar({ label, unit, value, goal }: {
  label: string
  unit: string
  value: number
  goal: number | null
}) {
  const share = goal ? Math.min(value / goal, 1.5) : 0
  return (
    <div className="macro">
      <div className="macro-label small">
        <span>{label}</span>
        <span className="muted">
          {Math.round(value)}
          {goal ? ` / ${Math.round(goal)}` : ''} {unit}
        </span>
      </div>
      {goal ? (
        <div className="bar" aria-hidden="true">
          <div
            className={share > 1.05 ? 'bar-fill over' : 'bar-fill'}
            style={{ width: `${Math.min(share, 1) * 100}%` }}
          />
        </div>
      ) : (
        <p className="muted small">No goal</p>
      )}
    </div>
  )
}

/** Daily macro tracking: what was eaten on a day against the goals, and logging more. */
export function TrackerPanel({ initialDate, recipes }: { initialDate: string; recipes: Recipe[] }) {
  const [date, setDate] = useState(initialDate)
  const [day, setDay] = useState<DaySummary | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [editingGoals, setEditingGoals] = useState(false)
  const [goalDraft, setGoalDraft] = useState<Record<MacroKey, string>>({
    kcal: '',
    protein_g: '',
    carbs_g: '',
    fat_g: '',
  })
  const [recipeId, setRecipeId] = useState('')
  const [servings, setServings] = useState('1')
  const [slot, setSlot] = useState<MealSlot | ''>('')
  const [manual, setManual] = useState({ name: '', kcal: '', protein_g: '', carbs_g: '', fat_g: '' })

  /** Reload the selected day. */
  const refresh = useCallback(async () => {
    try {
      setDay(await getDay(date))
      setError(null)
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Could not load the day')
    }
  }, [date])

  useEffect(() => {
    // State is only set after the awaited fetch resolves, not synchronously.
    // oxlint-disable-next-line react/set-state-in-effect
    void refresh()
  }, [refresh])

  /** Run an action, then reload the day; errors are shown. */
  const run = async (action: () => Promise<unknown>) => {
    try {
      await action()
      await refresh()
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Request failed')
    }
  }

  /** Open the goals editor with the current goals. */
  const editGoals = () => {
    const goals = day?.goals
    setGoalDraft({
      kcal: goals?.kcal?.toString() ?? '',
      protein_g: goals?.protein_g?.toString() ?? '',
      carbs_g: goals?.carbs_g?.toString() ?? '',
      fat_g: goals?.fat_g?.toString() ?? '',
    })
    setEditingGoals(true)
  }

  /** Save the edited goals. */
  const handleGoals: SubmitEventHandler<HTMLFormElement> = async (event) => {
    event.preventDefault()
    await run(() =>
      saveGoals({
        kcal: optionalNumber(goalDraft.kcal),
        protein_g: optionalNumber(goalDraft.protein_g),
        carbs_g: optionalNumber(goalDraft.carbs_g),
        fat_g: optionalNumber(goalDraft.fat_g),
      }),
    )
    setEditingGoals(false)
  }

  /** Log the selected recipe. */
  const handleRecipe: SubmitEventHandler<HTMLFormElement> = async (event) => {
    event.preventDefault()
    if (!recipeId) return
    await run(() =>
      logFood({
        eaten_on: date,
        slot: slot || null,
        recipe_id: Number(recipeId),
        servings: optionalNumber(servings) ?? 1,
      }),
    )
  }

  /** Log a manual entry. */
  const handleManual: SubmitEventHandler<HTMLFormElement> = async (event) => {
    event.preventDefault()
    const kcal = optionalNumber(manual.kcal)
    if (!manual.name.trim() || kcal === null) return
    await run(() =>
      logFood({
        eaten_on: date,
        slot: slot || null,
        name: manual.name,
        kcal,
        protein_g: optionalNumber(manual.protein_g),
        carbs_g: optionalNumber(manual.carbs_g),
        fat_g: optionalNumber(manual.fat_g),
      }),
    )
    setManual({ name: '', kcal: '', protein_g: '', carbs_g: '', fat_g: '' })
  }

  return (
    <section className="assistant">
      <div className="plan-day-head">
        <h2>Daily macros</h2>
        <input
          type="date"
          value={date}
          onChange={(event) => setDate(event.target.value)}
          aria-label="Day"
        />
      </div>
      {error && <p className="error">{error}</p>}
      {day && (
        <>
          <div className="macros">
            {MACROS.map(({ key, label, unit }) => (
              <MacroBar
                key={key}
                label={label}
                unit={unit}
                value={day.totals[key]}
                goal={day.goals[key]}
              />
            ))}
          </div>
          {editingGoals ? (
            <form className="row wrap" onSubmit={handleGoals}>
              {MACROS.map(({ key, label, unit }) => (
                <input
                  key={key}
                  type="number"
                  min={0}
                  className="narrow"
                  value={goalDraft[key]}
                  onChange={(event) => setGoalDraft({ ...goalDraft, [key]: event.target.value })}
                  placeholder={`${label} ${unit}`}
                  aria-label={`${label} goal`}
                />
              ))}
              <button type="submit">Save goals</button>
              <button type="button" className="secondary" onClick={() => setEditingGoals(false)}>
                Cancel
              </button>
            </form>
          ) : (
            <button type="button" className="link small" onClick={editGoals}>
              Edit goals
            </button>
          )}

          {day.entries.length === 0 ? (
            <p className="muted">Nothing logged for this day yet.</p>
          ) : (
            <ul className="log">
              {day.entries.map((entry) => (
                <li key={entry.id}>
                  <div>
                    <p>
                      {entry.slot && <span className="muted">{entry.slot} · </span>}
                      {entry.name}
                      {entry.servings !== null && (
                        <span className="muted"> × {entry.servings}</span>
                      )}
                    </p>
                    <p className="muted small">{formatNutrients(entry.nutrition)}</p>
                  </div>
                  <button
                    type="button"
                    className="link danger"
                    onClick={() => void run(() => deleteFoodLogEntry(entry.id))}
                    aria-label={`Delete ${entry.name}`}
                  >
                    delete
                  </button>
                </li>
              ))}
            </ul>
          )}
        </>
      )}

      <div className="column">
        <select
          value={slot}
          onChange={(event) => setSlot(event.target.value as MealSlot | '')}
          aria-label="Meal"
        >
          <option value="">Any meal</option>
          <option value="breakfast">Breakfast</option>
          <option value="lunch">Lunch</option>
          <option value="dinner">Dinner</option>
        </select>
        <form className="row" onSubmit={handleRecipe}>
          <select
            value={recipeId}
            onChange={(event) => setRecipeId(event.target.value)}
            aria-label="Recipe"
          >
            <option value="">Log a recipe…</option>
            {recipes.map((recipe) => (
              <option key={recipe.id} value={recipe.id}>
                {recipe.title}
              </option>
            ))}
          </select>
          <input
            type="number"
            min={0.25}
            max={10}
            step={0.25}
            className="narrow"
            value={servings}
            onChange={(event) => setServings(event.target.value)}
            aria-label="Servings"
          />
          <button type="submit" disabled={!recipeId}>
            Log
          </button>
        </form>
        <form className="row wrap" onSubmit={handleManual}>
          <input
            value={manual.name}
            onChange={(event) => setManual({ ...manual, name: event.target.value })}
            placeholder="Or something else, e.g. apple"
            maxLength={200}
            aria-label="Food name"
          />
          {(['kcal', 'protein_g', 'carbs_g', 'fat_g'] as const).map((key) => (
            <input
              key={key}
              type="number"
              min={0}
              className="narrow"
              value={manual[key]}
              onChange={(event) => setManual({ ...manual, [key]: event.target.value })}
              placeholder={key === 'kcal' ? 'kcal' : key.replace('_g', ' g')}
              aria-label={key}
            />
          ))}
          <button type="submit" disabled={!manual.name.trim() || !manual.kcal}>
            Add
          </button>
        </form>
      </div>
    </section>
  )
}
