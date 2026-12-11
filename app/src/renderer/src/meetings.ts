import type { Meeting } from './api/client'

/**
 * Sidebar grouping helpers. The meeting list is the app's permanent left column, so it
 * is grouped by recency the way a file tree is — pure functions, unit-tested, no React.
 */

export type MeetingGroup = { label: string; items: Meeting[] }

/** Group order is fixed; a bucket with no meetings is dropped rather than shown empty. */
const BUCKETS = ['Today', 'Yesterday', 'This week', 'Earlier'] as const

function startOfDay(d: Date): number {
  return new Date(d.getFullYear(), d.getMonth(), d.getDate()).getTime()
}

/**
 * Which recency bucket a meeting falls in. `started_at` is a local-time ISO string;
 * an unparseable one falls back to "Earlier" rather than throwing.
 */
export function dayBucket(startedAt: string, now: Date = new Date()): string {
  const d = new Date(startedAt)
  if (Number.isNaN(d.getTime())) return 'Earlier'
  const days = Math.round((startOfDay(now) - startOfDay(d)) / 86_400_000)
  if (days <= 0) return 'Today'
  if (days === 1) return 'Yesterday'
  if (days < 7) return 'This week'
  return 'Earlier'
}

/** Bucket meetings for the sidebar, preserving the order the backend returned them in. */
export function groupMeetings(meetings: Meeting[], now: Date = new Date()): MeetingGroup[] {
  const byLabel = new Map<string, Meeting[]>()
  for (const m of meetings) {
    const label = dayBucket(m.started_at, now)
    const bucket = byLabel.get(label)
    if (bucket) bucket.push(m)
    else byLabel.set(label, [m])
  }
  return BUCKETS.filter((label) => byLabel.has(label)).map((label) => ({
    label,
    items: byLabel.get(label) as Meeting[]
  }))
}

/**
 * The timestamp shown on a sidebar row. The group header already names the day, so a
 * row inside Today/Yesterday/This week only needs the clock time; older rows carry a
 * short MM-DD instead. Sliced off the ISO string, like the rest of the app's date
 * handling, so it does not drift with locale.
 */
export function rowTimestamp(startedAt: string, now: Date = new Date()): string {
  if (startedAt.length < 16) return startedAt
  return dayBucket(startedAt, now) === 'Earlier' ? startedAt.slice(5, 10) : startedAt.slice(11, 16)
}
