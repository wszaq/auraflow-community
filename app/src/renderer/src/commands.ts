/**
 * Command palette model.
 *
 * The shell owns the commands it can run itself (record, preferences, open a meeting).
 * The open pane contributes the rest through `onCommands`, because only it knows whether
 * summarizing is possible right now — the palette never reaches into a pane's state.
 */

export type Command = {
  id: string
  label: string
  /** Shown right-aligned; the shortcut if there is one, otherwise nothing. */
  hint?: string
  /** A dot in this colour, so the eye can sort commands by kind at a glance. */
  color: string
  disabled?: boolean
  run: () => void
}

/** Case-insensitive subsequence match, so "sum" and "smrz" both find "Summarize". */
export function matches(query: string, text: string): boolean {
  const q = query.trim().toLowerCase()
  if (!q) return true
  const t = text.toLowerCase()
  let i = 0
  for (const ch of t) {
    if (ch === q[i]) i++
    if (i === q.length) return true
  }
  return false
}
