import { useCallback, useEffect, useState, type SubmitEventHandler } from 'react'
import {
  createMealPlan,
  deleteMealPlan,
  getMealPlan,
  listMealPlans,
  logMealPlanDay,
  type Allergen,
  type Diet,
  type MealPlan,
  type MealPlanSummary,
  type MealSlot,
  type Nutrients,
  type NutritionGoals,
  type PlanDay,
} from '../api'
import { formatNutrients, optionalNumber, todayIso } from '../format'
import { ALLERGENS, DIETS, splitList } from '../restrictions'

const SLOTS: { value: MealSlot; label: string }[] = [
  { value: 'breakfast', label: 'Breakfast' },
  { value: 'lunch', label: 'Lunch' },
  { value: 'dinner', label: 'Dinner' },
]

/** `Mon 30 Nov` for an ISO date. */
const formatDate = (iso: string): string =>
  new Date(`${iso}T00:00:00`).toLocaleDateString(undefined, {
    weekday: 'short',
    day: 'numeric',
    month: 'short',
  })

/** How far a day's kcal is from the goal, e.g. `+4%`. */
const kcalDelta = (totals: Nutrients, goals: NutritionGoals): string | null => {
  if (!goals.kcal) return null
  const delta = Math.round(((totals.kcal - goals.kcal) / goals.kcal) * 100)
  return `${delta >= 0 ? '+' : ''}${delta}% of goal`
}

/** One day of the plan with its meals, totals and a button to log it. */
function DayCard({
  day,
  goals,
  onLog,
  logging,
}: {
  day: PlanDay
  goals: NutritionGoals
  onLog: () => void
  logging: boolean
}) {
  const delta = kcalDelta(day.totals, goals)
  return (
    <li className="plan-day">
      <div className="plan-day-head">
        <h3>
          Day {day.day} <span className="muted">· {formatDate(day.date)}</span>
        </h3>
        <button type="button" className="secondary" onClick={onLog} disabled={logging}>
          Log this day
        </button>
      </div>
      <ul className="plan-meals">
        {day.meals.map((meal) => (
          <li key={meal.slot}>
            {meal.thumbnail_url ? (
              <img src={`${meal.thumbnail_url}/small`} alt="" loading="lazy" />
            ) : (
              <span className="thumb" />
            )}
            <div>
              <p className="muted small">
                {meal.slot} · {meal.servings} serving{meal.servings === 1 ? '' : 's'} · ~
                {meal.prep_minutes} min
                {meal.source === 'optimizer' && (
                  <span className="badge" title="Chosen or replaced by the validation">
                    adjusted
                  </span>
                )}
              </p>
              <p>{meal.title}</p>
              <p className="muted small">{formatNutrients(meal.nutrition)}</p>
            </div>
          </li>
        ))}
      </ul>
      <p className="small">
        <strong>Total:</strong> {formatNutrients(day.totals)}
        {delta && <span className="muted"> ({delta})</span>}
      </p>
    </li>
  )
}

/** The generated plan: summary, days, shopping list and what the validation changed. */
function PlanView({
  plan,
  onLogged,
}: {
  plan: MealPlan
  onLogged: (date: string) => void
}) {
  const [logging, setLogging] = useState<number | null>(null)
  const [error, setError] = useState<string | null>(null)

  /** Log one day of the plan into the food log. */
  const logDay = async (day: PlanDay) => {
    setLogging(day.day)
    setError(null)
    try {
      const summary = await logMealPlanDay(plan.id, day.day)
      onLogged(summary.date)
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Could not log the day')
    } finally {
      setLogging(null)
    }
  }

  const toBuy = plan.shopping_list.filter((item) => !item.have)
  const atHome = plan.shopping_list.filter((item) => item.have)
  return (
    <div className="plan">
      {plan.summary && <p>{plan.summary}</p>}
      <p className="muted small">
        {plan.model ? `Drafted by ${plan.model}, ` : 'Planned without the LLM, '}
        validated against: {plan.restrictions}. Daily average:{' '}
        {formatNutrients(plan.daily_average)}.
      </p>
      {plan.warnings.map((warning) => (
        <p key={warning} className="warning small">
          {warning}
        </p>
      ))}
      {error && <p className="error">{error}</p>}
      <ul className="plan-days">
        {plan.plan.map((day) => (
          <DayCard
            key={day.day}
            day={day}
            goals={plan.goals}
            logging={logging === day.day}
            onLog={() => void logDay(day)}
          />
        ))}
      </ul>

      <details>
        <summary>Shopping list ({toBuy.length} items)</summary>
        <ul className="shopping">
          {toBuy.map((item) => (
            <li key={item.name}>
              {item.name}
              {item.amounts.length > 0 && (
                <span className="muted"> — {item.amounts.join(' + ')}</span>
              )}
              {item.perishable && <span className="badge">fresh</span>}
            </li>
          ))}
        </ul>
        {atHome.length > 0 && (
          <p className="muted small">Already at home: {atHome.map((i) => i.name).join(', ')}</p>
        )}
        {plan.single_use_perishables.length > 0 && (
          <p className="muted small">
            Only one meal uses these, so leftovers may go to waste:{' '}
            {plan.single_use_perishables.join(', ')}
          </p>
        )}
      </details>
      {plan.adjustments.length > 0 && (
        <details>
          <summary>{plan.adjustments.length} change(s) to the model's draft</summary>
          <ul className="small">
            {plan.adjustments.map((note) => (
              <li key={note}>{note}</li>
            ))}
          </ul>
        </details>
      )}
      {plan.excluded.length > 0 && (
        <details>
          <summary className="muted">
            {plan.excluded.length} recipe(s) left out for your restrictions or time limit
          </summary>
          <ul className="small">
            {plan.excluded.map((recipe) => (
              <li key={recipe.recipe_id}>
                {recipe.title} <span className="muted">— {recipe.reasons.join('; ')}</span>
              </li>
            ))}
          </ul>
        </details>
      )}
      <p className="muted small">
        Nutrition and prep times are estimated from ingredient names and amounts; always read
        the labels.
      </p>
    </div>
  )
}

/**
 * AI weekly meal planning: the LLM drafts a plan from retrieved recipes, then the backend
 * enforces restrictions and the time limit and adjusts it toward the goals and less waste.
 */
export function MealPlanPanel({ onLogged }: { onLogged: (date: string) => void }) {
  const [startDate, setStartDate] = useState(todayIso())
  const [days, setDays] = useState(7)
  const [slots, setSlots] = useState<Set<MealSlot>>(new Set(['breakfast', 'lunch', 'dinner']))
  const [goals, setGoals] = useState({ kcal: '', protein_g: '', carbs_g: '', fat_g: '' })
  const [maxPrep, setMaxPrep] = useState('')
  const [allergens, setAllergens] = useState<Set<Allergen>>(new Set())
  const [diet, setDiet] = useState<Diet | ''>('')
  const [avoid, setAvoid] = useState('')
  const [preferences, setPreferences] = useState('')
  const [useUp, setUseUp] = useState('')
  const [people, setPeople] = useState(1)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const [plan, setPlan] = useState<MealPlan | null>(null)
  const [saved, setSaved] = useState<MealPlanSummary[]>([])

  /** Reload the list of saved plans. */
  const refreshSaved = useCallback(async () => {
    try {
      setSaved(await listMealPlans())
    } catch {
      // The backend error is already shown at the top of the page.
    }
  }, [])

  useEffect(() => {
    // State is only set after the awaited fetch resolves, not synchronously.
    // oxlint-disable-next-line react/set-state-in-effect
    void refreshSaved()
  }, [refreshSaved])

  /** Toggle a value in a set held in state. */
  const toggle = <T,>(setter: (update: (prev: Set<T>) => Set<T>) => void, value: T) =>
    setter((prev) => {
      const next = new Set(prev)
      if (next.has(value)) next.delete(value)
      else next.add(value)
      return next
    })

  /** Generate a plan for the form's settings. */
  const handleSubmit: SubmitEventHandler<HTMLFormElement> = async (event) => {
    event.preventDefault()
    const targets: NutritionGoals = {
      kcal: optionalNumber(goals.kcal),
      protein_g: optionalNumber(goals.protein_g),
      carbs_g: optionalNumber(goals.carbs_g),
      fat_g: optionalNumber(goals.fat_g),
    }
    const anyGoal = Object.values(targets).some((value) => value !== null)
    setLoading(true)
    setError(null)
    try {
      setPlan(
        await createMealPlan({
          start_date: startDate || null,
          days,
          slots: SLOTS.map((s) => s.value).filter((slot) => slots.has(slot)),
          goals: anyGoal ? targets : null,
          max_prep_minutes: optionalNumber(maxPrep),
          allergens: [...allergens],
          diet: diet || null,
          avoid: splitList(avoid),
          preferences: preferences.trim() || null,
          use_up: splitList(useUp),
          people,
        }),
      )
      void refreshSaved()
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Request failed')
    } finally {
      setLoading(false)
    }
  }

  /** Open a saved plan. */
  const openPlan = async (id: number) => {
    setError(null)
    try {
      setPlan(await getMealPlan(id))
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Could not load the plan')
    }
  }

  /** Delete a saved plan. */
  const removePlan = async (id: number) => {
    try {
      await deleteMealPlan(id)
      if (plan?.id === id) setPlan(null)
      await refreshSaved()
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Could not delete the plan')
    }
  }

  return (
    <section className="assistant">
      <h2>Weekly meal plan</h2>
      <form className="column" onSubmit={handleSubmit}>
        <div className="row wrap">
          <label className="field">
            <span className="muted small">Start</span>
            <input
              type="date"
              value={startDate}
              onChange={(event) => setStartDate(event.target.value)}
            />
          </label>
          <label className="field">
            <span className="muted small">Days</span>
            <select value={days} onChange={(event) => setDays(Number(event.target.value))}>
              {[1, 2, 3, 4, 5, 6, 7].map((n) => (
                <option key={n} value={n}>
                  {n}
                </option>
              ))}
            </select>
          </label>
          <label className="field">
            <span className="muted small">Max prep (min)</span>
            <input
              type="number"
              min={5}
              max={480}
              value={maxPrep}
              onChange={(event) => setMaxPrep(event.target.value)}
              placeholder="any"
            />
          </label>
          <label className="field">
            <span className="muted small">People</span>
            <input
              type="number"
              min={1}
              max={12}
              value={people}
              onChange={(event) => setPeople(Number(event.target.value) || 1)}
            />
          </label>
        </div>
        <fieldset className="allergens">
          <legend className="muted">Meals</legend>
          {SLOTS.map(({ value, label }) => (
            <label key={value} className="check">
              <input
                type="checkbox"
                checked={slots.has(value)}
                onChange={() => toggle(setSlots, value)}
              />
              {label}
            </label>
          ))}
        </fieldset>
        <fieldset className="allergens">
          <legend className="muted">Daily goals (blank = your saved goals)</legend>
          <div className="row wrap">
            {(
              [
                ['kcal', 'kcal'],
                ['protein_g', 'protein g'],
                ['carbs_g', 'carbs g'],
                ['fat_g', 'fat g'],
              ] as const
            ).map(([key, label]) => (
              <input
                key={key}
                type="number"
                min={0}
                className="narrow"
                value={goals[key]}
                onChange={(event) => setGoals({ ...goals, [key]: event.target.value })}
                placeholder={label}
                aria-label={label}
              />
            ))}
          </div>
        </fieldset>
        <fieldset className="allergens">
          <legend className="muted">Allergies</legend>
          {ALLERGENS.map(({ value, label }) => (
            <label key={value} className="check">
              <input
                type="checkbox"
                checked={allergens.has(value)}
                onChange={() => toggle(setAllergens, value)}
              />
              {label}
            </label>
          ))}
        </fieldset>
        <div className="row">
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
            placeholder="Avoid (comma-separated): mushroom, coriander"
            aria-label="Ingredients to avoid"
          />
        </div>
        <input
          value={useUp}
          onChange={(event) => setUseUp(event.target.value)}
          placeholder="Use up what you have (comma-separated): spinach, feta"
          aria-label="Ingredients to use up"
        />
        <div className="row">
          <input
            value={preferences}
            onChange={(event) => setPreferences(event.target.value)}
            placeholder="Preferences, e.g. Mediterranean, plenty of fish"
            maxLength={300}
            aria-label="Preferences"
          />
          <button type="submit" disabled={loading || slots.size === 0}>
            Plan my week
          </button>
        </div>
      </form>

      {loading && (
        <p className="muted">
          Retrieving recipes, drafting the plan with the LLM and validating it… this can take a
          few minutes with a local model.
        </p>
      )}
      {error && <p className="error">{error}</p>}
      {!loading && plan && <PlanView plan={plan} onLogged={onLogged} />}

      {saved.length > 0 && (
        <details>
          <summary className="muted">Saved plans ({saved.length})</summary>
          <ul className="saved-plans small">
            {saved.map((item) => (
              <li key={item.id}>
                <button type="button" className="link" onClick={() => void openPlan(item.id)}>
                  {formatDate(item.start_date)} · {item.days} day(s) · {item.slots.join(', ')}
                </button>
                <button
                  type="button"
                  className="link danger"
                  onClick={() => void removePlan(item.id)}
                  aria-label={`Delete plan ${item.id}`}
                >
                  delete
                </button>
              </li>
            ))}
          </ul>
        </details>
      )}
    </section>
  )
}
