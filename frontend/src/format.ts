import type { Nutrients } from './api'

/** `612 kcal · P 38 g · C 54 g · F 22 g`. */
export const formatNutrients = (n: Nutrients): string =>
  `${Math.round(n.kcal)} kcal · P ${Math.round(n.protein_g)} g · C ${Math.round(n.carbs_g)} g · F ${Math.round(n.fat_g)} g`

/** Today's date as `YYYY-MM-DD` in the local time zone. */
export const todayIso = (): string => {
  const now = new Date()
  const local = new Date(now.getTime() - now.getTimezoneOffset() * 60_000)
  return local.toISOString().slice(0, 10)
}

/** Parse an optional number input; blank means `null`. */
export const optionalNumber = (text: string): number | null => {
  const trimmed = text.trim()
  if (!trimmed) return null
  const value = Number(trimmed)
  return Number.isFinite(value) ? value : null
}
