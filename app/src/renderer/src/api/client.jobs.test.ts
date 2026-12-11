import { afterEach, describe, expect, it, vi } from 'vitest'
import { ApiClient, type JobSnapshot } from './client'

afterEach(() => vi.unstubAllGlobals())

describe('ApiClient job coordinator contract', () => {
  it('uses the configured template unless the user requests a different one', async () => {
    const fetchMock = vi.fn().mockResolvedValue({ ok: true, json: async () => ({}) })
    vi.stubGlobal('fetch', fetchMock)
    const api = new ApiClient('http://127.0.0.1:8181')
    await api.summarize(12)
    await api.summarize(12, 'project-review')

    expect(fetchMock.mock.calls).toEqual([
      ['http://127.0.0.1:8181/meetings/12/summary', { method: 'POST', headers: undefined, body: undefined }],
      ['http://127.0.0.1:8181/meetings/12/summary', {
        method: 'POST', headers: { 'content-type': 'application/json' }, body: '{"template":"project-review"}'
      }]
    ])
  })

  it('reads fixed job snapshots from GET /jobs', async () => {
    const snapshots: JobSnapshot[] = [
      {
        meeting_id: 12,
        kind: 'agent',
        phase: 'Creating report…',
        state: 'running',
        queued_ahead: 0,
        progress: null
      }
    ]
    const fetchMock = vi.fn().mockResolvedValue({ ok: true, json: async () => ({ jobs: snapshots }) })
    vi.stubGlobal('fetch', fetchMock)

    await expect(new ApiClient('http://127.0.0.1:8181').getJobs()).resolves.toEqual({ jobs: snapshots })
    expect(fetchMock).toHaveBeenCalledWith('http://127.0.0.1:8181/jobs', {
      method: 'GET',
      headers: undefined,
      body: undefined
    })
  })

  it('uses the per-meeting cancellation endpoint and state response', async () => {
    const fetchMock = vi.fn().mockResolvedValue({
      ok: true,
      json: async () => ({ meeting_id: 12, state: 'cancelling' })
    })
    vi.stubGlobal('fetch', fetchMock)

    await expect(new ApiClient('http://127.0.0.1:8181').cancelJob(12)).resolves.toEqual({
      meeting_id: 12,
      state: 'cancelling'
    })
    expect(fetchMock).toHaveBeenCalledWith('http://127.0.0.1:8181/meetings/12/job/cancel', {
      method: 'POST',
      headers: undefined,
      body: undefined
    })
  })
})
