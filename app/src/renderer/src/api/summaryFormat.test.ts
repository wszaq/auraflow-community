import { describe, it, expect } from 'vitest'
import type { Summary } from './client'
import { summaryToPlainText, summaryToHtml, summaryEmail } from './summaryFormat'

const base: Summary = {
  meeting_id: 1,
  summary: 'We discussed the budget & the <Q3> plan.',
  action_items: ['Send the quote', 'Call the client'],
  speakers: [],
  sections: { decisions: ['Budget approved'], quotes: ['That was a good idea'] },
  model: 'gemma3:4b',
  created_at: '2026-07-16T10:00:00',
  template: 'general',
  template_confidence: null,
  recommended_actions: {
    followup_email: 'Hello,\nthank you for the meeting.',
    tasks: [{ owner: 'Alex', task: 'Prepare the report', due: 'Friday' }],
    decisions_to_confirm: ['Rollout date']
  }
}

describe('summaryToPlainText', () => {
  it('includes summary, action items, sections and recommended actions', () => {
    const t = summaryToPlainText(base, 'AuraFlow meeting')
    expect(t).toContain('AuraFlow meeting')
    expect(t).toContain('We discussed the budget')
    expect(t).toContain('- Send the quote')
    expect(t).toContain('Recommended actions')
    expect(t).toContain('Alex — Prepare the report (Friday)')
  })
  it('handles null recommended_actions and empty sections', () => {
    const t = summaryToPlainText({ ...base, recommended_actions: null, sections: {} })
    expect(t).toContain('We discussed the budget')
    expect(t).not.toContain('Recommended actions')
  })
})

describe('summaryToHtml', () => {
  it('escapes HTML-special characters in dynamic text', () => {
    const h = summaryToHtml(base, 'A & B <x>')
    expect(h).toContain('budget &amp; the &lt;Q3&gt; plan')
    expect(h).toContain('<h1>A &amp; B &lt;x&gt;</h1>')
    expect(h).not.toContain('<Q3>')
  })
  it('renders bullet lists for action items', () => {
    const h = summaryToHtml(base)
    expect(h).toContain('<li>Send the quote</li>')
  })
})

describe('summaryEmail', () => {
  it('builds subject from the title and a plain-text body', () => {
    const { subject, body } = summaryEmail(base, 'AuraFlow meeting')
    expect(subject).toBe('Meeting summary: AuraFlow meeting')
    expect(body).toContain('Send the quote')
  })
  it('falls back to a generic subject without a title', () => {
    expect(summaryEmail(base).subject).toBe('Meeting summary')
  })
})
