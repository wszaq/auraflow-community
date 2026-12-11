import { describe, expect, it } from 'vitest'
import { matches } from './commands'

describe('matches', () => {
  it('accepts everything for an empty or blank query', () => {
    expect(matches('', 'Summarize this meeting')).toBe(true)
    expect(matches('   ', 'Summarize this meeting')).toBe(true)
  })

  it('matches a plain substring, ignoring case', () => {
    expect(matches('summ', 'Summarize this meeting')).toBe(true)
    expect(matches('MEETING', 'Summarize this meeting')).toBe(true)
  })

  it('matches letters in order with gaps, so abbreviations work', () => {
    expect(matches('smrz', 'Summarize this meeting')).toBe(true)
    expect(matches('nrec', 'New recording')).toBe(true)
  })

  it('rejects letters that are out of order or absent', () => {
    expect(matches('zrams', 'Summarize this meeting')).toBe(false)
    expect(matches('xyz', 'Summarize this meeting')).toBe(false)
  })

  it('matches meeting titles with punctuation and non-ASCII', () => {
    expect(matches('rozmowa', 'Rozmowa z klientem — demo')).toBe(true)
    expect(matches('demo', 'Rozmowa z klientem — demo')).toBe(true)
  })
})
