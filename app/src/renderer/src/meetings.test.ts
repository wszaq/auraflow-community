import { describe, expect, it } from 'vitest'
import type { Meeting } from './api/client'
import { dayBucket, groupMeetings, rowTimestamp } from './meetings'

const NOW = new Date(2026, 7, 22, 14, 30) // 2026-08-22 local

function meeting(overrides: Partial<Meeting> = {}): Meeting {
  return {
    id: 1,
    title: 'Weekly demo',
    engine: 'faster-whisper',
    status: 'done',
    started_at: '2026-08-22T10:00:00',
    ended_at: '2026-08-22T11:00:00',
    segment_count: 0,
    ...overrides
  }
}

describe('dayBucket', () => {
  it('buckets by calendar day, not elapsed hours', () => {
    // 23:59 yesterday and 00:01 today are 2 minutes apart but different buckets.
    expect(dayBucket('2026-08-22T00:01:00', NOW)).toBe('Today')
    expect(dayBucket('2026-08-21T23:59:00', NOW)).toBe('Yesterday')
  })

  it('covers the rest of the week, then everything older', () => {
    expect(dayBucket('2026-08-20T09:00:00', NOW)).toBe('This week') // 2 days back
    expect(dayBucket('2026-08-16T09:00:00', NOW)).toBe('This week') // 6 days back — last day in
    expect(dayBucket('2026-08-15T09:00:00', NOW)).toBe('Earlier') // 7 days back — first day out
    expect(dayBucket('2026-01-02T09:00:00', NOW)).toBe('Earlier')
  })

  it('treats a future timestamp as today rather than inventing a bucket', () => {
    expect(dayBucket('2026-08-23T09:00:00', NOW)).toBe('Today')
  })

  it('falls back to Earlier on an unparseable timestamp', () => {
    expect(dayBucket('not-a-date', NOW)).toBe('Earlier')
  })
})

describe('groupMeetings', () => {
  it('orders buckets newest-first and drops empty ones', () => {
    const groups = groupMeetings(
      [
        meeting({ id: 1, started_at: '2026-08-22T10:00:00' }),
        meeting({ id: 2, started_at: '2026-05-01T10:00:00' }),
        meeting({ id: 3, started_at: '2026-08-21T10:00:00' })
      ],
      NOW
    )
    expect(groups.map((g) => g.label)).toEqual(['Today', 'Yesterday', 'Earlier'])
    expect(groups.map((g) => g.items.map((m) => m.id))).toEqual([[1], [3], [2]])
  })

  it('preserves backend order inside a bucket', () => {
    const groups = groupMeetings(
      [
        meeting({ id: 7, started_at: '2026-08-22T09:00:00' }),
        meeting({ id: 4, started_at: '2026-08-22T18:00:00' }),
        meeting({ id: 9, started_at: '2026-08-22T12:00:00' })
      ],
      NOW
    )
    expect(groups).toHaveLength(1)
    expect(groups[0].items.map((m) => m.id)).toEqual([7, 4, 9])
  })

  it('returns nothing for an empty list', () => {
    expect(groupMeetings([], NOW)).toEqual([])
  })
})

describe('rowTimestamp', () => {
  it('shows clock time while the group header still names the day', () => {
    expect(rowTimestamp('2026-08-22T09:30:00', NOW)).toBe('09:30')
    expect(rowTimestamp('2026-08-21T23:05:00', NOW)).toBe('23:05')
    expect(rowTimestamp('2026-08-18T07:00:00', NOW)).toBe('07:00')
  })

  it('falls back to a short date once the day header is just "Earlier"', () => {
    expect(rowTimestamp('2026-08-11T10:00:00', NOW)).toBe('08-11')
    expect(rowTimestamp('2026-01-02T10:00:00', NOW)).toBe('01-02')
  })

  it('passes through anything too short to slice', () => {
    expect(rowTimestamp('2026-08-22', NOW)).toBe('2026-08-22')
  })
})
