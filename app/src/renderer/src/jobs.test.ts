import { describe, expect, it } from 'vitest'
import type { JobSnapshot, Meeting } from './api/client'
import {
  bannerJob,
  idleMeetingDisplay,
  jobDisplay,
  jobForMeeting,
  jobMeetingTitle,
  meetingBusy,
  queuedJobCount,
  shouldPollDetail,
  shouldRefreshMeetings
} from './jobs'

function job(overrides: Partial<JobSnapshot> = {}): JobSnapshot {
  return {
    meeting_id: 1,
    kind: 'summary',
    phase: 'Summarizing…',
    state: 'running',
    queued_ahead: 0,
    progress: null,
    ...overrides
  }
}

function meeting(overrides: Partial<Meeting> = {}): Meeting {
  return {
    id: 1,
    title: 'Weekly demo',
    engine: 'faster-whisper',
    status: 'done',
    started_at: '2026-07-20T10:00:00',
    ended_at: '2026-07-20T11:00:00',
    segment_count: 0,
    ...overrides
  }
}

describe('desktop job presentation', () => {
  it('selects the running slot for the banner and reports queued work', () => {
    const jobs = [
      job({ meeting_id: 2, state: 'queued', queued_ahead: 1 }),
      job({ meeting_id: 1, kind: 'agent', phase: 'Detecting meeting type…' }),
      job({ meeting_id: 3, state: 'queued', queued_ahead: 2 })
    ]

    expect(bannerJob(jobs)).toEqual(jobs[1])
    expect(queuedJobCount(jobs)).toBe(2)
  })

  it('keeps an archived meeting title available to the global banner', () => {
    const active = job({ meeting_id: 8, phase: 'Improving transcript…' })
    expect(jobMeetingTitle(active, [meeting({ id: 8, title: 'Archived planning', archived: true })])).toBe(
      'Archived planning'
    )
  })

  it('renders running, queued and cancelling row labels unmistakably', () => {
    expect(jobDisplay(job())).toMatchObject({ label: 'Summarizing…', spinning: true })
    expect(jobDisplay(job({ state: 'queued', queued_ahead: 3 }))).toMatchObject({
      label: 'Queued · 3 ahead',
      spinning: false
    })
    expect(jobDisplay(job({ state: 'cancelling' }))).toMatchObject({
      label: 'Cancelling…',
      spinning: true
    })
  })

  it('uses Android idle precedence for meeting badges', () => {
    expect(idleMeetingDisplay(meeting({ status: 'recording', has_summary: true, segment_count: 4 })).label).toBe(
      'Recording'
    )
    expect(idleMeetingDisplay(meeting({ has_summary: true, segment_count: 4 })).label).toBe('Summarized')
    expect(idleMeetingDisplay(meeting({ has_summary: false, segment_count: 4 })).label).toBe('Transcribed')
    expect(idleMeetingDisplay(meeting({ agent_status: 'awaiting_confirm', segment_count: 4 })).label).toBe('Transcribed')
    expect(idleMeetingDisplay(meeting()).label).toBe('Recorded')
  })

  it('refreshes during processing and once when the final job disappears', () => {
    expect(shouldRefreshMeetings(2, 2)).toBe(true)
    expect(shouldRefreshMeetings(1, 0)).toBe(true)
    expect(shouldRefreshMeetings(0, 0)).toBe(false)
  })

  it('discovers post-stop none to queued/running and stays busy for all states', () => {
    const deadline = 31_000
    expect(shouldPollDetail(null, deadline, 1_000)).toBe(true)

    const queued = job({ state: 'queued', queued_ahead: 1 })
    const running = job({ state: 'running' })
    expect(shouldPollDetail(queued, deadline, 35_000)).toBe(true)
    expect(shouldPollDetail(running, deadline, 35_000)).toBe(true)
    expect(jobForMeeting([queued], queued.meeting_id)).toBe(queued)
    expect(meetingBusy(queued)).toBe(true)
    expect(meetingBusy(running)).toBe(true)
    expect(meetingBusy(job({ state: 'cancelling' }))).toBe(true)
    expect(meetingBusy(null, true)).toBe(true)
  })
})
