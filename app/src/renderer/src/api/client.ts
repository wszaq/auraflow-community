export interface Segment {
  id: number
  meeting_id: number
  idx: number
  text: string
  t_ms: number | null
  created_at: string
  speaker?: string | null
  start_ms?: number | null
  end_ms?: number | null
}

export interface Meeting {
  id: number
  title: string
  engine: string | null
  status: string
  started_at: string
  ended_at: string | null
  segment_count?: number
  segments?: Segment[]
  has_audio?: boolean
  diarization_status?: string
  retranscribe_status?: string
  obsidian_exported_at?: string | null
  archived?: boolean
  transcribe_status?: string
  summary_status?: string
  has_summary?: boolean
  agent_status?: string
  agent_template?: string | null
  agent_confidence?: number | null
  /** Why the last run failed, when the backend judged the reason worth showing. */
  last_error?: string | null
}

export type JobKind = 'agent' | 'transcribe' | 'retranscribe' | 'diarize' | 'summary'

export type JobState = 'queued' | 'running' | 'cancelling'

export interface JobSnapshot {
  meeting_id: number
  kind: JobKind
  phase: string
  state: JobState
  queued_ahead: number
  progress: number | null
}

export interface CancelJobResult {
  meeting_id: number
  state: 'cancelled' | 'cancelling'
}

export interface Summary {
  meeting_id: number
  summary: string
  action_items: string[]
  speakers: string[]
  /** The other enabled structured sections (decisions/risks/participants/timeline/quotes), each a
   * list of strings. key_points → `summary` and action_items are hoisted out; `{}` for old summaries. */
  sections: Record<string, string[]>
  model: string
  created_at: string
  /** The concrete template actually used (never "auto" — that's resolved before generation). */
  template: string | null
  /** The classifier's confidence when the template was auto-detected; null when a concrete
   * template was picked (by the user or settings) and detection never ran. */
  template_confidence: number | null
  /** Grounded next-actions (draft follow-up email + owner/due tasks + decisions to confirm).
   * Object-shaped (unlike `sections`), off unless `recommend_actions` is enabled in settings;
   * null when the feature was off (or the summary predates it). */
  recommended_actions: {
    followup_email: string
    tasks: { owner: string | null; task: string; due: string | null }[]
    decisions_to_confirm: string[]
  } | null
}

/** Display labels for the structured section ids (backend owns the catalog; the view owns the copy).
 * Unknown ids fall back to a title-cased id via {@link sectionLabel}. */
export const SECTION_LABELS: Record<string, string> = {
  key_points: 'Key points',
  action_items: 'Action items',
  decisions: 'Decisions',
  risks: 'Risks',
  participants: 'Participants',
  timeline: 'Timeline',
  quotes: 'Quotes'
}

export function sectionLabel(id: string): string {
  return SECTION_LABELS[id] ?? id.replace(/_/g, ' ').replace(/\b\w/g, (c) => c.toUpperCase())
}

/** Display labels for the meeting-template ids (backend owns the registry; the view owns the copy). */
export const TEMPLATE_LABELS: Record<string, string> = {
  auto: 'Auto (detect)',
  universal: 'General meeting report',
  discovery: 'Discovery',
  'project-review': 'Project review',
  technical: 'Technical discussion',
  'voice-note': 'Voice note',
  workshop: 'Workshop',
  'daily-review': 'Personal daily review',
  'follow-up-email': 'Follow-up email',
  general: 'Brief meeting summary',
  standup: 'Team standup',
  sales: 'Sales',
  brainstorm: 'Brainstorm',
  interview: 'Interview',
  board: 'Board'
}

/** Summary-control metadata keyed to the active LLM tier (from `GET /config/summary-meta`).
 * `templates[].auto_sections` = the sections on by default for that template on this tier;
 * `sections[].available` = whether the tier may produce it at all (the cap/override settle). */
export interface SummaryMeta {
  model: string
  length_options: string[]
  templates: { id: string; auto_sections: string[] }[]
  sections: { id: string; always_on: boolean; available: boolean }[]
}

export interface ChatMessage {
  id?: number
  role: 'user' | 'assistant'
  content: string
  created_at?: string
}

export interface ModelEntry {
  id: string
  label: string
  size_bytes: number
  note: string
  downloaded: boolean
  downloading: boolean
  progress: number
  error: string
}

export interface EngineModels {
  engine: string
  selected: string | null
  models: ModelEntry[]
}

export interface ModelsCatalog {
  engines: EngineModels[]
  default_engine: string
  diarization?: ModelEntry[]
  llm?: ModelEntry[]
  retranscribe?: ModelEntry[]
}

export interface DownloadState {
  status: string
  downloaded_bytes: number
  total_bytes: number
  progress: number
  error: string
}

export interface OllamaPull {
  name: string
  status: string
  detail: string
  total: number
  completed: number
  progress: number
  error: string
}

export interface OllamaModels {
  reachable: boolean
  host: string
  active: string
  installed: { name: string; size_bytes: number }[]
  suggestions: { name: string; size_bytes: number; note: string }[]
  pull: OllamaPull | null
}

/** Thin REST client for the local AuraFlow backend. */
export class ApiClient {
  constructor(private base: string) {}

  get wsBase(): string {
    return this.base.replace(/^http/, 'ws')
  }

  transcribeWsUrl(engine: string, meetingId: number): string {
    return `${this.wsBase}/ws/transcribe?engine=${encodeURIComponent(engine)}&meeting_id=${meetingId}`
  }

  audioUrl(meetingId: number): string {
    return `${this.base}/meetings/${meetingId}/audio`
  }

  getEngines(): Promise<{ available: string[]; default: string }> {
    return this.req('GET', '/engines')
  }

  /** Launches summarization as a background job on the backend; returns immediately with
   * `summary_status: 'running'`. Poll {@link getMeeting} for `summary_status` and refetch
   * {@link getSummary} when it reaches `done` — the job survives leaving the detail screen. */
  summarize(id: number, template?: string): Promise<{ meeting_id: number; summary_status: string }> {
    return this.req('POST', `/meetings/${id}/summary`, template ? { template } : undefined)
  }

  classifyMeeting(id: number): Promise<{ template: string; confidence: number; low_confidence: boolean }> {
    return this.req('POST', `/meetings/${id}/classify`)
  }

  retryAgent(id: number): Promise<{ meeting_id: number; agent_status: string }> {
    return this.req('POST', `/meetings/${id}/agent/retry`)
  }

  getJobs(): Promise<{ jobs: JobSnapshot[] }> {
    return this.req('GET', '/jobs')
  }

  cancelJob(id: number): Promise<CancelJobResult> {
    return this.req('POST', `/meetings/${id}/job/cancel`)
  }

  getSummary(id: number): Promise<Summary> {
    return this.req('GET', `/meetings/${id}/summary`)
  }

  updateSummary(id: number, summary: string, actionItems: string[]): Promise<Summary> {
    return this.req('PATCH', `/meetings/${id}/summary`, { summary, action_items: actionItems })
  }

  getChat(id: number): Promise<ChatMessage[]> {
    return this.req('GET', `/meetings/${id}/chat`)
  }

  sendChat(id: number, question: string): Promise<{ question: string; answer: string }> {
    return this.req('POST', `/meetings/${id}/chat`, { question })
  }

  getModels(): Promise<ModelsCatalog> {
    return this.req('GET', '/models')
  }

  getOfflineReady(): Promise<{
    offline_ready: boolean
    required: Array<{ engine: string; id: string; label: string }>
    missing: Array<{ engine: string; id: string; label: string }>
  }> {
    return this.req('GET', '/models/offline-ready')
  }

  downloadModel(engine: string, modelId: string): Promise<DownloadState> {
    return this.req('POST', '/models/download', { engine, model_id: modelId })
  }

  cancelModelDownload(engine: string, modelId: string): Promise<DownloadState> {
    return this.req('POST', '/models/cancel', { engine, model_id: modelId })
  }

  deleteModel(engine: string, modelId: string): Promise<{ deleted: string; removed: boolean }> {
    return this.req('POST', '/models/delete', { engine, model_id: modelId })
  }

  getOllamaModels(): Promise<OllamaModels> {
    return this.req('GET', '/ollama/models')
  }

  pullOllamaModel(name: string): Promise<OllamaPull> {
    return this.req('POST', '/ollama/pull', { name })
  }

  cancelOllamaPull(): Promise<OllamaPull> {
    return this.req('POST', '/ollama/pull/cancel', {})
  }

  deleteOllamaModel(name: string): Promise<{ deleted: string }> {
    return this.req('POST', '/ollama/delete', { name })
  }

  getConfig(): Promise<Record<string, unknown>> {
    return this.req('GET', '/config')
  }

  getSummaryMeta(model?: string): Promise<SummaryMeta> {
    const q = model ? `?model=${encodeURIComponent(model)}` : ''
    return this.req('GET', `/config/summary-meta${q}`)
  }

  updateConfig(patch: Record<string, unknown>): Promise<Record<string, unknown>> {
    return this.req('PATCH', '/config', patch)
  }

  exportObsidian(
    id: number,
    part?: 'transcript' | 'summary' | 'audio'
  ): Promise<{ paths: string[]; exported_at: string }> {
    return this.req('POST', `/meetings/${id}/export/obsidian`, part ? { part } : undefined)
  }

  createMeeting(engine: string): Promise<Meeting> {
    return this.req('POST', '/meetings', { engine })
  }

  finishMeeting(id: number): Promise<Meeting> {
    return this.req('PATCH', `/meetings/${id}`, { status: 'done', ended_at: new Date().toISOString() })
  }

  renameMeeting(id: number, title: string): Promise<Meeting> {
    return this.req('PATCH', `/meetings/${id}`, { title })
  }

  setArchived(id: number, archived: boolean): Promise<Meeting> {
    return this.req('PATCH', `/meetings/${id}`, { archived })
  }

  deleteMeeting(id: number): Promise<{ deleted: number }> {
    return this.req('DELETE', `/meetings/${id}`)
  }

  getMeeting(id: number): Promise<Meeting> {
    return this.req('GET', `/meetings/${id}`)
  }

  diarize(id: number, numSpeakers?: number): Promise<{ meeting_id: number; diarization_status: string }> {
    return this.req('POST', `/meetings/${id}/diarize`, { num_speakers: numSpeakers ?? null })
  }

  transcribe(id: number): Promise<{ meeting_id: number; transcribe_status: string }> {
    return this.req('POST', `/meetings/${id}/transcribe`)
  }

  retranscribe(id: number, language?: string): Promise<{ meeting_id: number; retranscribe_status: string }> {
    return this.req('POST', `/meetings/${id}/retranscribe`, { language: language ?? null })
  }

  renameSpeaker(id: number, oldLabel: string, newLabel: string): Promise<{ changed: number }> {
    return this.req('PATCH', `/meetings/${id}/speakers`, { old: oldLabel, new: newLabel })
  }

  updateSegment(meetingId: number, segmentId: number, text: string): Promise<Segment> {
    return this.req('PATCH', `/meetings/${meetingId}/segments/${segmentId}`, { text })
  }

  listMeetings(): Promise<Meeting[]> {
    return this.req('GET', '/meetings')
  }

  logConsent(meetingId: number, acknowledged: boolean): Promise<{ meeting_id: number; ts: string; acknowledged: boolean }> {
    return this.req('POST', '/consent', { meeting_id: meetingId, acknowledged })
  }

  getConsentLog(): Promise<{ entries: Array<{ meeting_id: number; ts: string; acknowledged: boolean }> }> {
    return this.req('GET', '/consent')
  }

  consentExportUrl(): string {
    return `${this.base}/consent/export`
  }

  getDiagnostics(): Promise<{ has_error: boolean; log: string; env: Record<string, string> }> {
    return this.req('GET', '/diagnostics')
  }

  private async req<T>(method: string, path: string, body?: unknown): Promise<T> {
    const res = await fetch(`${this.base}${path}`, {
      method,
      headers: body ? { 'content-type': 'application/json' } : undefined,
      body: body ? JSON.stringify(body) : undefined
    })
    if (!res.ok) {
      // Surface the backend's `{detail}` so callers can show it verbatim. `detail` is usually a
      // string, but some guards (e.g. diarization model_missing/model_corrupt) return an object
      // `{error, code}` — pull `.error` out of those rather than rendering "[object Object]".
      let detail = ''
      try {
        const d = ((await res.json()) as { detail?: unknown })?.detail
        if (typeof d === 'string') detail = d
        else if (d && typeof d === 'object' && 'error' in d) detail = String((d as { error: unknown }).error)
        else if (d != null) detail = JSON.stringify(d)
      } catch {
        /* non-JSON error body */
      }
      throw new Error(detail || `${method} ${path} → ${res.status}`)
    }
    return res.json() as Promise<T>
  }
}
