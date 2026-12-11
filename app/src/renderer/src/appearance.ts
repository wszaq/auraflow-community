export const appearances = ['system', 'light', 'dark'] as const
export type Appearance = (typeof appearances)[number]

export const palettes = [
  { id: 'green-glass', label: 'Green Glass' },
  { id: 'graphite-royal', label: 'Aurora Graphite + Royal' },
  { id: 'charcoal-royal-orange', label: 'Charcoal Royal + Orange' }
] as const
export type Palette = (typeof palettes)[number]['id']

export function readPalette(): Palette {
  const saved = localStorage.getItem('auraflow.palette')
  return palettes.find((palette) => palette.id === saved)?.id ?? 'green-glass'
}

export function savePalette(palette: Palette): void {
  localStorage.setItem('auraflow.palette', palette)
  document.documentElement.dataset.palette = palette
}

const storageKey = 'auraflow.appearance'

export function readAppearance(): Appearance {
  const saved = localStorage.getItem(storageKey)
  return saved === 'light' || saved === 'dark' ? saved : 'system'
}

function applyAppearance(): void {
  const mode = readAppearance()
  const systemDark = window.matchMedia('(prefers-color-scheme: dark)').matches
  document.documentElement.dataset.lgTheme = mode === 'system' ? (systemDark ? 'dark' : 'light') : mode
}

export function startAppearance(): void {
  applyAppearance()
  document.documentElement.dataset.palette = readPalette()
  window.matchMedia('(prefers-color-scheme: dark)').addEventListener('change', applyAppearance)
}

export function saveAppearance(mode: Appearance): void {
  localStorage.setItem(storageKey, mode)
  applyAppearance()
}
