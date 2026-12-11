import type { JobSnapshot, Meeting } from './api/client'

export interface JobDisplay {
  label: string
  color: string
  spinning: boolean
}

export function jobForMeeting(jobs: JobSnapshot[], meetingId: number): JobSnapshot | null {
  return jobs.find((job) => job.meeting_id === meetingId) ?? null
}

/** The global slot owns the banner; when it is between jobs, show the next FIFO item. */
export function bannerJob(jobs: JobSnapshot[]): JobSnapshot | null {
  return jobs.find((job) => job.state === 'running' || job.state === 'cancelling') ?? jobs[0] ?? null
}

export function queuedJobCount(jobs: JobSnapshot[]): number {
  return jobs.filter((job) => job.state === 'queued').length
}

export function jobMeetingTitle(job: JobSnapshot, meetings: Meeting[]): string {
  return meetings.find((meeting) => meeting.id === job.meeting_id)?.title ?? `Meeting ${job.meeting_id}`
}

export function jobDisplay(job: JobSnapshot): JobDisplay {
  if (job.state === 'cancelling') {
    return { label: 'Cancelling…', color: 'var(--lg-orange)', spinning: true }
  }
  if (job.state === 'queued') {
    return {
      label: `Queued · ${job.queued_ahead} ahead`,
      color: 'var(--lg-orange)',
      spinning: false
    }
  }
  return { label: job.phase, color: 'var(--lg-accent)', spinning: true }
}

/** Idle row precedence mirrors Android and deliberately ignores stale processor status fields. */
export function idleMeetingDisplay(meeting: Meeting): { label: string; color: string } {
  if (meeting.status === 'recording') return { label: 'Recording', color: 'var(--lg-red)' }
  if (meeting.has_summary) return { label: 'Summarized', color: 'var(--lg-purple)' }
  if ((meeting.segment_count ?? 0) > 0) return { label: 'Transcribed', color: 'var(--lg-green)' }
  return { label: 'Recorded', color: 'var(--lg-gray)' }
}

/** Refresh on every active poll, plus the first poll that observes the queue becoming empty. */
export function shouldRefreshMeetings(previousJobs: number, currentJobs: number): boolean {
  return currentJobs > 0 || previousJobs > 0
}

export function meetingBusy(job: JobSnapshot | null, launchPending = false): boolean {
  return job !== null || launchPending
}

export function shouldPollDetail(
  job: JobSnapshot | null,
  postStopDeadline: number,
  now: number
): boolean {
  return job !== null || now < postStopDeadline
}
