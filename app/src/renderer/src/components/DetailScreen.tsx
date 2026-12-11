import { useEffect, useRef, useState } from 'react'
import type { ApiClient, JobSnapshot, Meeting, ModelsCatalog, Segment, Summary } from '../api/client'
import type { Command } from '../commands'
import SummaryView from './SummaryPanel'
import { Save, Sparkles, Chat, Check, Pencil, Close, Waveform, PanelRight, ChevronDown } from './icons'
import PaneHeader from './PaneHeader'
import ChatPanel from './ChatPanel'
import { jobDisplay, jobForMeeting, meetingBusy as isMeetingBusy, shouldPollDetail } from '../jobs'

/** A transcript turn for display. Diarized segments add a speaker + offsets. */
type Turn = Pick<Segment, 'id' | 'text'> & { speaker?: string | null; start_ms?: number | null; end_ms?: number | null }

// Per-speaker accent, drawn from the Apple system palette by order of appearance.
const SPEAKER_TOKENS = [
  '--lg-green',
  '--lg-blue',
  '--lg-purple',
  '--lg-orange',
  '--lg-indigo',
  '--lg-pink',
  '--lg-teal',
  '--lg-mint'
]

/** The inspector's three companion views of the open meeting. */
type InspectorTab = 'summary' | 'chat' | 'speakers'
const INSPECTOR_TABS: InspectorTab[] = ['summary', 'chat', 'speakers']

function tintBg(color: string, pct = 16): string {
  return `color-mix(in srgb, ${color} ${pct}%, transparent)`
}

function msg(e: unknown): string {
  return e instanceof Error ? e.message : String(e)
}

export default function DetailScreen({
  api,
  meetingId,
  postStop,
  sidebarOpen,
  onToggleSidebar,
  onCommands,
  focus = false,
  onExitFocus,
  onOpenPalette
}: {
  api: ApiClient
  meetingId: number
  postStop?: boolean
  sidebarOpen: boolean
  onToggleSidebar: () => void
  /** Publishes this pane's commands to the ⌘K palette; cleared when the pane closes. */
  onCommands?: (commands: Command[]) => void
  /** Reading mode: no chrome bar, no side panes, a wider measure. */
  focus?: boolean
  onExitFocus?: () => void
  /** Focus mode has no sidebar, so the capsule's title is how you reach another meeting. */
  onOpenPalette?: () => void
}): React.JSX.Element {
  const [title, setTitle] = useState('')
  // Which inspector tab is showing beside the transcript; null closes the pane.
  const [inspectorOpen, setInspectorOpen] = useState(true)
  const [tab, setTab] = useState<InspectorTab>('summary')
  const [segments, setSegments] = useState<Turn[]>([])
  const [hasAudio, setHasAudio] = useState(false)
  const [diarStatus, setDiarStatus] = useState('none')
  const [numSpeakers, setNumSpeakers] = useState('')
  const [retrStatus, setRetrStatus] = useState('none')
  const [agentStatus, setAgentStatus] = useState('none')
  const [summaryStatus, setSummaryStatus] = useState('none')
  // The backend only fills last_error for a failure the user can act on (a transcript over the
  // model's context window today); anything else stays the generic wording below.
  const [lastError, setLastError] = useState<string | null>(null)
  const [playMs, setPlayMs] = useState(0)
  const [editing, setEditing] = useState<string | null>(null)
  const [editValue, setEditValue] = useState('')
  // Inline transcript correction: the segment id under edit + its draft text.
  const [editingSeg, setEditingSeg] = useState<number | null>(null)
  const [segDraft, setSegDraft] = useState('')
  const [error, setError] = useState<string | null>(null)
  const [catalog, setCatalog] = useState<ModelsCatalog | null>(null)
  const [job, setJob] = useState<JobSnapshot | null>(null)
  const [launchPending, setLaunchPending] = useState(false)
  const [jobPollEpoch, setJobPollEpoch] = useState(0)
  // Summary + vault-save state (driven from the sticky action bar at the top).
  const [summary, setSummary] = useState<Summary | null>(null)
  const [exporting, setExporting] = useState(false)
  const [exportedAt, setExportedAt] = useState<string | null>(null)
  // Transient "file saved" confirmation, like the Android snackbar.
  const [toast, setToast] = useState<{ text: string; tone: 'ok' | 'err' } | null>(null)
  const audioRef = useRef<HTMLAudioElement | null>(null)
  const toastTimer = useRef<ReturnType<typeof setTimeout> | null>(null)
  const launchPendingRef = useRef(false)
  const previousJobRef = useRef<JobSnapshot | null>(null)
  const titleEditingRef = useRef(false)
  const titleSavePendingRef = useRef(false)

  const diarReady =
    (catalog?.diarization?.length ?? 0) > 0 && (catalog?.diarization?.every((m) => m.downloaded) ?? false)
  // Re-transcription is offered only where the backend supports it (macOS → non-empty group).
  const retrSupported = (catalog?.retranscribe?.length ?? 0) > 0
  const retrReady = retrSupported && (catalog?.retranscribe?.every((m) => m.downloaded) ?? false)
  const meetingBusy = isMeetingBusy(job, launchPending)

  // Distinct speakers in order of first appearance (only present once a meeting is diarized).
  const speakers = Array.from(
    segments.reduce((set, s) => (s.speaker ? set.add(s.speaker) : set), new Set<string>())
  )
  /** Turns per speaker — the roster's only quantitative cue, counted from what's on screen. */
  const turnCounts = segments.reduce((acc, s) => {
    if (s.speaker) acc.set(s.speaker, (acc.get(s.speaker) ?? 0) + 1)
    return acc
  }, new Map<string, number>())

  const speakerColor = (label?: string | null): string =>
    label ? `var(${SPEAKER_TOKENS[speakers.indexOf(label) % SPEAKER_TOKENS.length]})` : 'var(--lg-gray)'

  function flash(text: string, tone: 'ok' | 'err'): void {
    if (toastTimer.current) clearTimeout(toastTimer.current)
    setToast({ text, tone })
    toastTimer.current = setTimeout(() => setToast(null), 4500)
  }

  function applyMeeting(meeting: Meeting, resetPlayback = false): void {
    if (!titleEditingRef.current && !titleSavePendingRef.current) setTitle(meeting.title)
    setSegments(meeting.segments ?? [])
    setHasAudio(Boolean(meeting.has_audio))
    setDiarStatus(meeting.diarization_status ?? 'none')
    setRetrStatus(meeting.retranscribe_status ?? 'none')
    setAgentStatus(meeting.agent_status ?? 'none')
    setSummaryStatus(meeting.summary_status ?? 'none')
    setLastError(meeting.last_error ?? null)
    setExportedAt(meeting.obsidian_exported_at ?? null)
    if (resetPlayback) setPlayMs(0)
  }

  async function refreshMeeting(resetPlayback = false): Promise<Meeting> {
    const meeting = await api.getMeeting(meetingId)
    applyMeeting(meeting, resetPlayback)
    if (meeting.has_summary || meeting.summary_status === 'done' || meeting.agent_status === 'done') {
      void api.getSummary(meetingId).then(setSummary).catch(() => {})
    }
    return meeting
  }

  // Load meeting + summary on mount and whenever meetingId changes.
  useEffect(() => {
    setToast(null)
    setSummary(null)
    setJob(null)
    previousJobRef.current = null
    void (async () => {
      try {
        const m = await api.getMeeting(meetingId)
        applyMeeting(m, true)
        setError(null)
      } catch (e) {
        setError(String(e))
      }
    })()
    void api.getModels().then(setCatalog).catch(() => {})
    void api.getSummary(meetingId).then(setSummary).catch(() => setSummary(null))
  }, [api, meetingId])

  // Clear any pending toast timer on unmount.
  useEffect(() => () => { if (toastTimer.current) clearTimeout(toastTimer.current) }, [])

  async function beginWatchingJob(): Promise<void> {
    try {
      const { jobs } = await api.getJobs()
      const current = jobForMeeting(jobs, meetingId)
      if (current) {
        previousJobRef.current = current
        setJob(current)
      } else {
        // The job already came and went (a classify fallback takes milliseconds). The poll below
        // only refreshes on a seen-then-gone job, so pick up the result here or the pane keeps
        // showing the state from before the action.
        await refreshMeeting()
      }
    } catch {
      // The restarted poll below retries without delaying the start response.
    } finally {
      setJobPollEpoch((value) => value + 1)
    }
  }

  async function transcribe(): Promise<void> {
    if (meetingBusy || launchPendingRef.current) return
    launchPendingRef.current = true
    setLaunchPending(true)
    setError(null)
    try {
      await api.transcribe(meetingId)
      await beginWatchingJob()
    } catch (e) {
      setError(`Couldn't start transcription — ${String(e)}`)
    } finally {
      launchPendingRef.current = false
      setLaunchPending(false)
    }
  }

  // Poll coordinator state while this meeting has work. Direct post-stop navigation gets a
  // thirty-second discovery window when automatic summaries are enabled, covering the short gap between
  // WebSocket finalization and backend submission.
  useEffect(() => {
    let stopped = false
    let timer: ReturnType<typeof setTimeout> | undefined

    const start = async (): Promise<void> => {
      let postStopDeadline = 0
      if (postStop) {
        try {
          const config = await api.getConfig()
          if (config.auto_summarize === true) postStopDeadline = Date.now() + 30_000
        } catch {
          // Config failure should not block the initial jobs probe.
        }
      }

      const poll = async (): Promise<void> => {
        try {
          const { jobs } = await api.getJobs()
          if (stopped) return
          const current = jobForMeeting(jobs, meetingId)
          const previous = previousJobRef.current
          previousJobRef.current = current
          setJob(current)
          if (previous && !current) {
            await refreshMeeting()
          } else if (!current && Date.now() < postStopDeadline) {
            // A very fast job can start and finish between one-second coordinator polls. Keep
            // meeting metadata in sync during discovery so its generated title/summary is not
            // missed even in that narrow window.
            const meeting = await refreshMeeting()
            if (['done', 'error'].includes(meeting.agent_status ?? 'none')) {
              postStopDeadline = 0
            }
          }
          if (!stopped && shouldPollDetail(current, postStopDeadline, Date.now())) {
            timer = setTimeout(() => void poll(), 1000)
          }
        } catch {
          if (!stopped && Date.now() < postStopDeadline) {
            timer = setTimeout(() => void poll(), 1000)
          }
        }
      }

      await poll()
    }

    void start()
    return () => {
      stopped = true
      if (timer) clearTimeout(timer)
    }
  }, [api, meetingId, postStop, jobPollEpoch])

  async function retryAgentRun(): Promise<void> {
    if (meetingBusy || launchPendingRef.current) return
    launchPendingRef.current = true
    setLaunchPending(true)
    try {
      const result = await api.retryAgent(meetingId)
      setAgentStatus(result.agent_status)
      await beginWatchingJob()
    } catch {
      void api
        .getMeeting(meetingId)
        .then((m) => setAgentStatus(m.agent_status ?? 'none'))
        .catch(() => {})
    } finally {
      launchPendingRef.current = false
      setLaunchPending(false)
    }
  }

  async function saveTitle(): Promise<void> {
    titleSavePendingRef.current = true
    try {
      const saved = await api.renameMeeting(meetingId, title || 'Untitled meeting')
      setTitle(saved.title)
    } catch {
      /* non-fatal */
    } finally {
      titleSavePendingRef.current = false
    }
  }

  async function summarize(template?: string): Promise<void> {
    if (meetingBusy || launchPendingRef.current) return
    launchPendingRef.current = true
    setLaunchPending(true)
    try {
      await api.summarize(meetingId, template)
      await beginWatchingJob()
    } catch (e) {
      // Pre-flight rejections (empty transcript / LLM unavailable) still surface synchronously.
      flash(msg(e), 'err')
    } finally {
      launchPendingRef.current = false
      setLaunchPending(false)
    }
  }

  // Save one attachment (audio | transcript | summary) to the Obsidian vault, each on its own.
  async function save(part: 'audio' | 'transcript' | 'summary' | undefined, label: string): Promise<void> {
    setExporting(true)
    try {
      const r = await api.exportObsidian(meetingId, part)
      setExportedAt(r.exported_at)
      const name = r.paths[0]?.split('/').pop() ?? ''
      flash(`${label} saved to vault · ${name}`, 'ok')
    } catch (e) {
      flash(msg(e), 'err')
    } finally {
      setExporting(false)
    }
  }

  function seekTo(ms?: number | null): void {
    if (ms == null || !audioRef.current) return
    audioRef.current.currentTime = ms / 1000
    void audioRef.current.play().catch(() => {})
  }

  async function identifySpeakers(): Promise<void> {
    if (meetingBusy || launchPendingRef.current) return
    launchPendingRef.current = true
    setLaunchPending(true)
    setError(null)
    const n = parseInt(numSpeakers, 10)
    try {
      await api.diarize(meetingId, Number.isFinite(n) && n > 0 ? n : undefined)
      await beginWatchingJob()
    } catch (e) {
      setError(`Couldn't start diarization — ${String(e)}`)
      // A corrupt model may have just been removed server-side (model_corrupt) — refresh the
      // catalog so the control flips to the "download diarization models" prompt.
      void api.getModels().then(setCatalog).catch(() => {})
    } finally {
      launchPendingRef.current = false
      setLaunchPending(false)
    }
  }

  async function retranscribe(): Promise<void> {
    if (meetingBusy || launchPendingRef.current) return
    launchPendingRef.current = true
    setLaunchPending(true)
    setError(null)
    try {
      await api.retranscribe(meetingId)
      await beginWatchingJob()
    } catch (e) {
      setError(`Couldn't start re-transcription — ${String(e)}`)
    } finally {
      launchPendingRef.current = false
      setLaunchPending(false)
    }
  }

  async function cancelProcessing(): Promise<void> {
    if (!job || job.state === 'cancelling') return
    if (job.state !== 'queued') setJob({ ...job, state: 'cancelling' })
    try {
      const result = await api.cancelJob(meetingId)
      if (result.state === 'cancelled') {
        setJob(null)
        previousJobRef.current = null
      } else {
        setJob((current) => (current ? { ...current, state: 'cancelling' } : current))
      }
      setJobPollEpoch((value) => value + 1)
    } catch (e) {
      setError(`Couldn't cancel processing — ${String(e)}`)
      setJobPollEpoch((value) => value + 1)
    }
  }

  function startSegEdit(s: Turn): void {
    setEditingSeg(s.id)
    setSegDraft(s.text)
  }

  async function commitSegEdit(id: number): Promise<void> {
    const next = segDraft.trim()
    setEditingSeg(null)
    const cur = segments.find((x) => x.id === id)
    if (!next || !cur || next === cur.text) return
    try {
      await api.updateSegment(meetingId, id, next)
      setSegments((prev) => prev.map((x) => (x.id === id ? { ...x, text: next } : x)))
    } catch (e) {
      flash(msg(e), 'err')
    }
  }

  async function commitRename(oldLabel: string): Promise<void> {
    const next = editValue.trim()
    setEditing(null)
    if (!next || next === oldLabel) return
    try {
      await api.renameSpeaker(meetingId, oldLabel, next)
      const m = await api.getMeeting(meetingId)
      setSegments(m.segments ?? [])
    } catch (e) {
      setError(String(e))
    }
  }

  // `summarize` is rebuilt every render; the palette holds onto whatever it was given,
  // so route through a ref rather than let a command capture a stale one.
  const summarizeRef = useRef(summarize)
  summarizeRef.current = summarize

  const canSummarize = !meetingBusy && segments.length > 0

  function askAboutMeeting(): void {
    setInspectorOpen(true)
    setTab('chat')
  }

  // Publish this pane's commands to ⌘K, and take them away again when it closes —
  // "Summarize this meeting" must not survive into Preferences.
  useEffect(() => {
    onCommands?.([
      {
        id: 'summarize',
        label: summary ? 'Re-summarize this meeting' : 'Summarize this meeting',
        hint: '⌘S',
        color: 'var(--lg-purple)',
        disabled: !canSummarize,
        run: () => void summarizeRef.current()
      },
      {
        id: 'ask',
        label: 'Ask about this meeting',
        hint: '⌘J',
        color: 'var(--lg-teal)',
        run: askAboutMeeting
      }
    ])
    return () => onCommands?.([])
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [onCommands, summary, canSummarize])

  // The accelerators those commands advertise. Pane-local, because the actions are.
  useEffect(() => {
    function onKey(e: KeyboardEvent): void {
      if (!(e.metaKey || e.ctrlKey)) return
      const key = e.key.toLowerCase()
      if (key === 's' && canSummarize) {
        e.preventDefault()
        void summarizeRef.current()
      } else if (key === 'j') {
        e.preventDefault()
        askAboutMeeting()
      }
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [canSummarize])

  /**
   * Speakers inspector tab: the roster, renameable in place, plus the controls that
   * produce it. Laid out as a column — the old inline legend was a wrap-row squeezed
   * between the audio player and the transcript, which is where it went unnoticed.
   */
  const speakersTab = !hasAudio ? (
    <p className="lg-footnote" style={{ color: 'var(--lg-label-tertiary)' }}>
      Speaker identification needs the recording, and this meeting has no audio.
    </p>
  ) : diarStatus === 'running' ? (
    <span className="lg-footnote inline-flex items-start">
      <span
        className="mr-2 mt-0.5 inline-block h-3 w-3 shrink-0 animate-spin rounded-full"
        style={{ border: '2px solid var(--lg-fill)', borderTopColor: 'var(--lg-green)' }}
      />
      Identifying speakers… (re-transcribing the recording)
    </span>
  ) : speakers.length > 0 && diarStatus === 'done' ? (
    <div className="flex flex-col gap-2">
      <p className="lg-footnote uppercase tracking-wide">Roster</p>
      {speakers.map((sp) => (
        <div key={sp} className="flex items-center gap-2.5">
          <span
            className="h-2.5 w-2.5 shrink-0 rounded-full"
            style={{ background: speakerColor(sp) }}
            aria-hidden
          />
          {editing === sp ? (
            <input
              autoFocus
              value={editValue}
              onChange={(e) => setEditValue(e.target.value)}
              onBlur={() => void commitRename(sp)}
              onKeyDown={(e) => {
                if (e.key === 'Enter') (e.target as HTMLInputElement).blur()
                if (e.key === 'Escape') setEditing(null)
              }}
              className="lg-input h-8 min-w-0 flex-1 text-[14px]"
            />
          ) : (
            <button
              onClick={() => {
                setEditing(sp)
                setEditValue(sp)
              }}
              title="Click to rename"
              className="lg-body min-w-0 flex-1 truncate text-left transition hover:brightness-125"
            >
              {sp}
            </button>
          )}
          <span
            className="lg-footnote shrink-0 tabular-nums"
            style={{ color: 'var(--lg-label-tertiary)' }}
          >
            {turnCounts.get(sp) ?? 0} turns
          </span>
        </div>
      ))}
      <p className="lg-footnote mt-2" style={{ color: 'var(--lg-label-tertiary)' }}>
        Renaming rewrites the transcript. Save to vault again to sync the note.
      </p>
    </div>
  ) : diarReady ? (
    <div className="flex flex-col items-start gap-2.5">
      <p className="lg-footnote" style={{ color: 'var(--lg-label-tertiary)' }}>
        Split the transcript by voice and label who said what.
      </p>
      <div className="flex items-center gap-2">
        <input
          value={numSpeakers}
          onChange={(e) => setNumSpeakers(e.target.value.replace(/[^0-9]/g, ''))}
          placeholder="auto"
          title="Number of speakers (leave blank to auto-detect)"
          className="lg-input h-9 w-16 rounded-full text-center text-[14px]"
        />
        <span className="lg-footnote"># speakers</span>
      </div>
      <button
        onClick={() => void identifySpeakers()}
        disabled={meetingBusy}
        className="lg-btn lg-btn--tinted h-9 w-full gap-1.5 text-[14px]"
      >
        <Waveform className="h-[18px] w-[18px]" />
        {diarStatus === 'error' ? 'Retry speaker ID' : 'Identify speakers'}
      </button>
      {diarStatus === 'error' && (
        <span className="lg-footnote" style={{ color: 'var(--lg-red)' }}>
          Last run failed.
        </span>
      )}
    </div>
  ) : (
    <span className="lg-footnote" style={{ color: 'var(--lg-orange)' }}>
      Download the diarization models in Preferences to identify speakers.
    </span>
  )

  const speakerChip = (sp: string): React.JSX.Element => {
    const color = speakerColor(sp)
    return (
      <span
        className="lg-chip h-[22px] px-2.5 text-[11px]"
        style={{ color, background: tintBg(color) }}
      >
        {sp}
      </span>
    )
  }

  return (
    <div className="relative flex min-h-0 flex-1">
      <section className="flex min-w-0 flex-1 flex-col">
      {focus ? (
        // No chrome bar at all — but the window still needs a drag region and the
        // macOS traffic lights still need their corner.
        <div className="app-drag h-[52px] shrink-0" />
      ) : (
      <PaneHeader
        sidebarOpen={sidebarOpen}
        onToggleSidebar={onToggleSidebar}
        title={title || 'Meeting'}
      >
        <button
          onClick={() => setInspectorOpen((open) => !open)}
          aria-label={inspectorOpen ? 'Hide inspector' : 'Show inspector'}
          title={inspectorOpen ? 'Hide inspector' : 'Show inspector'}
          className="aura-iconbtn"
          style={inspectorOpen ? { background: 'var(--lg-fill-secondary)', color: 'var(--lg-label)' } : undefined}
        >
          <PanelRight className="h-[18px] w-[18px]" />
        </button>
      </PaneHeader>
      )}

      <div className="min-h-0 flex-1 overflow-y-auto">
        <div
          className={`aura-rise mx-auto flex w-full flex-col ${
            focus ? 'max-w-[760px] gap-6 px-12 pb-40 pt-8' : 'max-w-[720px] gap-4 px-6 pb-16 pt-5'
          }`}
        >
      <input
        value={title}
        onChange={(e) => setTitle(e.target.value)}
        onFocus={() => {
          titleEditingRef.current = true
        }}
        onBlur={() => {
          titleEditingRef.current = false
          void saveTitle()
        }}
        onKeyDown={(e) => {
          if (e.key === 'Enter') (e.target as HTMLInputElement).blur()
        }}
        placeholder="Meeting title"
        className="lg-title2 w-full rounded-[var(--lg-radius-sm)] bg-transparent px-2 py-1 outline-none focus:bg-[var(--lg-fill-tertiary)]"
      />

      {job && (() => {
        const display = jobDisplay(job)
        return (
          <div className="lg-glass aura-job-banner flex items-center gap-3 px-4 py-3">
            {display.spinning ? (
              <span
                className="inline-block h-4 w-4 shrink-0 animate-spin rounded-full"
                style={{ border: '2px solid var(--lg-fill)', borderTopColor: display.color }}
                aria-hidden
              />
            ) : (
              <span
                className="inline-block h-2.5 w-2.5 shrink-0 rounded-full"
                style={{ background: display.color }}
                aria-hidden
              />
            )}
            <div className="min-w-0 flex-1">
              <p className="lg-headline">{display.label}</p>
              {job.progress != null && (
                <div
                  className="mt-2 h-1.5 overflow-hidden rounded-full"
                  style={{ background: 'var(--lg-fill-tertiary)' }}
                  role="progressbar"
                  aria-valuenow={Math.round(job.progress * 100)}
                  aria-valuemin={0}
                  aria-valuemax={100}
                >
                  <span
                    className="block h-full rounded-full"
                    style={{
                      width: `${Math.max(0, Math.min(100, job.progress * 100))}%`,
                      background: 'var(--lg-accent)'
                    }}
                  />
                </div>
              )}
            </div>
            <button
              type="button"
              disabled={job.state === 'cancelling'}
              onClick={() => void cancelProcessing()}
              className="lg-btn lg-btn--tinted h-8 shrink-0 px-3 text-[12px]"
            >
              {job.state === 'cancelling' ? 'Cancelling…' : 'Cancel'}
            </button>
          </div>
        )
      })()}

      {/* Sticky action bar — stays reachable no matter how long the transcript runs.
          In focus mode the floating capsule takes over its job. */}
      {!focus && (
      <div className="sticky top-0 z-10">
        <div className="lg-glass flex flex-col gap-2 px-3 py-2.5">
          <div className="flex flex-wrap items-center gap-2">
            <button
              onClick={() => void transcribe()}
              disabled={meetingBusy || !hasAudio}
              title={hasAudio ? undefined : 'No recording for this meeting'}
              className="lg-btn lg-btn--tinted h-9 gap-1.5 text-[14px]"
            >
              <Waveform className="h-[18px] w-[18px]" />
              {segments.length > 0 ? 'Re-transcribe' : 'Transcribe'}
            </button>
            <button
              onClick={() => void summarize()}
              disabled={meetingBusy || segments.length === 0}
              title={segments.length === 0 ? 'Transcript is empty' : undefined}
              className="lg-btn lg-btn--filled h-9 gap-1.5 text-[14px]"
            >
              <Sparkles className="h-[18px] w-[18px]" />
              {summary ? 'Re-summarize' : 'Summarize'}
            </button>

            {/* Save group — kept together and pushed to the right; compact glass buttons. */}
            <div className="ml-auto flex items-center gap-1.5">
              <span className="lg-footnote self-center uppercase tracking-wide">Save to vault</span>
              <button
                onClick={() => void save('audio', 'Audio')}
                disabled={exporting || !hasAudio}
                title={hasAudio ? 'Save the recording to your vault' : 'No recording for this meeting'}
                className="lg-btn lg-btn--glass h-8 gap-1.5 px-3 text-[12px]"
              >
                <Save className="h-4 w-4" />
                Audio
              </button>
              <button
                onClick={() => void save('transcript', 'Transcript')}
                disabled={exporting || segments.length === 0}
                title="Save the transcript note to your vault"
                className="lg-btn lg-btn--glass h-8 gap-1.5 px-3 text-[12px]"
              >
                <Save className="h-4 w-4" />
                Transcript
              </button>
              <button
                onClick={() => void save('summary', 'Summary')}
                disabled={exporting || !summary}
                title={summary ? 'Save the summary note to your vault' : 'Summarize first'}
                className="lg-btn lg-btn--glass h-8 gap-1.5 px-3 text-[12px]"
              >
                <Save className="h-4 w-4" />
                Summary
              </button>
            </div>
          </div>

          {toast && (
            <p
              className="lg-footnote inline-flex items-center gap-1 break-all"
              style={{ color: toast.tone === 'ok' ? 'var(--lg-green)' : 'var(--lg-red)' }}
            >
              {toast.tone === 'ok' && <Check className="h-4 w-4 shrink-0" />}
              {toast.text}
            </p>
          )}
          {!toast && exportedAt && (
            <p className="lg-footnote" style={{ color: 'var(--lg-label-tertiary)' }}>
              Last saved to vault · {exportedAt.slice(0, 16).replace('T', ' ')}
            </p>
          )}
        </div>
      </div>

      )}

      {error && (
        <div className="lg-glass px-4 py-3">
          <span className="lg-footnote" style={{ color: 'var(--lg-red)' }}>{error}</span>
        </div>
      )}

      {hasAudio && !focus && (
        <div className="lg-glass overflow-hidden p-2">
          <audio
            key={meetingId}
            ref={audioRef}
            controls
            src={api.audioUrl(meetingId)}
            onTimeUpdate={(e) => setPlayMs(e.currentTarget.currentTime * 1000)}
            className="w-full"
          />
        </div>
      )}

      {/* Re-transcription: reprocess the recording with a higher-quality model for a cleaner transcript. */}
      {hasAudio && retrSupported && !focus && (
        <div className="flex flex-wrap items-center gap-2">
          {retrStatus === 'running' ? (
            <span className="lg-footnote inline-flex items-center">
              <span
                className="mr-2 inline-block h-3 w-3 animate-spin rounded-full align-middle"
                style={{ border: '2px solid var(--lg-fill)', borderTopColor: 'var(--lg-green)' }}
              />
              Re-transcribing with a higher-quality model…
            </span>
          ) : retrReady ? (
            <>
              <button
                onClick={() => void retranscribe()}
                disabled={meetingBusy}
                title="Re-transcribe the recording with a higher-quality model (large-v3-turbo) — replaces the current transcript"
                className="lg-btn lg-btn--glass h-9 text-[14px]"
              >
                {retrStatus === 'error'
                  ? 'Retry re-transcription'
                  : retrStatus === 'done'
                    ? 'Re-transcribe again'
                    : 'Improve transcript quality'}
              </button>
              {retrStatus === 'done' && (
                <span className="lg-footnote" style={{ color: 'var(--lg-green)' }}>Transcript improved.</span>
              )}
              {retrStatus === 'error' && (
                <span className="lg-footnote" style={{ color: 'var(--lg-red)' }}>Last run failed.</span>
              )}
            </>
          ) : (
            <span className="lg-footnote" style={{ color: 'var(--lg-orange)' }}>
              Download the re-transcription model in Preferences to improve transcript quality.
            </span>
          )}
        </div>
      )}

      <div className={focus ? 'min-h-48' : 'lg-glass lg-card min-h-48'}>
        {segments.length === 0 && (
          <p className="lg-body" style={{ color: 'var(--lg-label-tertiary)' }}>Transcript will appear here…</p>
        )}
        {segments.map((s, i) => {
          const editingThis = editingSeg === s.id
          const active =
            !editingThis && s.start_ms != null && s.end_ms != null && playMs >= s.start_ms && playMs < s.end_ms
          return (
            <div
              key={s.id ?? i}
              onClick={() => { if (!editingThis) seekTo(s.start_ms) }}
              className={`group -mx-2 rounded-[var(--lg-radius-xs)] px-2 leading-relaxed ${focus ? 'py-2.5 text-[17px]' : 'py-1'} ${s.start_ms != null && !editingThis ? 'cursor-pointer' : ''}`}
              style={active ? { background: tintBg('var(--lg-accent)', 20), boxShadow: 'inset 0 0 0 1px color-mix(in srgb, var(--lg-accent) 40%, transparent)' } : undefined}
            >
              {editingThis ? (
                <div className="flex flex-col gap-1.5" onClick={(e) => e.stopPropagation()}>
                  <textarea
                    autoFocus
                    value={segDraft}
                    onChange={(e) => setSegDraft(e.target.value)}
                    onKeyDown={(e) => {
                      if (e.key === 'Escape') setEditingSeg(null)
                      if (e.key === 'Enter' && (e.metaKey || e.ctrlKey)) void commitSegEdit(s.id)
                    }}
                    rows={2}
                    className="lg-input w-full resize-y text-[15px] leading-relaxed"
                  />
                  <div className="flex items-center gap-1.5">
                    <button onClick={() => void commitSegEdit(s.id)} className="lg-btn lg-btn--filled h-7 gap-1 px-2.5 text-[12px]">
                      <Check className="h-3.5 w-3.5" />
                      Save
                    </button>
                    <button onClick={() => setEditingSeg(null)} className="lg-btn lg-btn--glass h-7 gap-1 px-2.5 text-[12px]">
                      <Close className="h-3.5 w-3.5" />
                      Cancel
                    </button>
                    <span className="lg-footnote" style={{ color: 'var(--lg-label-tertiary)' }}>⌘↵ to save · Esc to cancel</span>
                  </div>
                </div>
              ) : (
                <>
                  {s.speaker && <span className="mr-2 align-middle">{speakerChip(s.speaker)}</span>}
                  <span className="lg-body">{s.text}</span>
                  {diarStatus !== 'running' && (
                    <button
                      onClick={(e) => { e.stopPropagation(); startSegEdit(s) }}
                      title="Edit text"
                      className="ml-1.5 inline-flex h-5 w-5 items-center justify-center rounded align-middle opacity-0 transition hover:brightness-150 group-hover:opacity-100"
                      style={{ color: 'var(--lg-label-tertiary)' }}
                    >
                      <Pencil className="h-3.5 w-3.5" />
                    </button>
                  )}
                </>
              )}
            </div>
          )
        })}
      </div>

      {/* A manual-summary failure is only worth showing while there is no summary: a later
          successful agent run sets agent_status, never summary_status, so an old 'error' there
          would otherwise sit next to a good summary. The agent line keeps its own condition. */}
      {(agentStatus === 'error' || (summaryStatus === 'error' && !summary)) && (
        <div className="flex flex-col gap-1.5">
          <div className="flex flex-wrap items-center gap-2">
            <span className="lg-footnote" style={{ color: 'var(--lg-red)' }}>
              {agentStatus === 'error' ? 'Automatic summary failed.' : 'Summary failed.'}
            </span>
            {agentStatus === 'error' && (
              <button
                onClick={() => void retryAgentRun()}
                disabled={meetingBusy}
                className="lg-btn lg-btn--tinted h-7 px-2.5 text-[12px]"
              >
                Retry
              </button>
            )}
          </div>
          {lastError && (
            <span className="lg-footnote" style={{ color: 'var(--lg-label-secondary)' }}>
              {lastError}
            </span>
          )}
        </div>
      )}

        </div>
      </div>
      </section>

      {/* Focus mode's only chrome. It floats over the text rather than framing it, and
          carries the way out — with no header bar there is nothing else to click. */}
      {focus && (
        <div className="pointer-events-none absolute inset-x-0 top-[26px] z-20 flex justify-center">
          <div className="aura-capsule pointer-events-auto">
            {/* The title is the switcher, as it is the only way to another meeting with
                the sidebar folded away — not a label repeating the heading below. */}
            <button
              onClick={onOpenPalette}
              title="Go to another meeting (⌘K)"
              className="flex h-9 max-w-[330px] items-center gap-2 rounded-[var(--lg-radius-capsule)] pl-3.5 pr-2.5"
              style={{ background: 'transparent', border: 'none', color: 'var(--lg-label)', cursor: 'pointer' }}
            >
              <span className="lg-headline min-w-0 truncate">{title || 'Meeting'}</span>
              <ChevronDown
                className="h-[15px] w-[15px] shrink-0"
                style={{ color: 'var(--lg-label-secondary)' }}
              />
            </button>
            <span className="aura-capsule__sep" />
            <button
              onClick={() => void summarizeRef.current()}
              disabled={!canSummarize}
              title={summary ? 'Re-summarize' : 'Summarize'}
              aria-label={summary ? 'Re-summarize' : 'Summarize'}
              className="aura-iconbtn"
            >
              <Sparkles className="h-[17px] w-[17px]" />
            </button>
            <button
              onClick={() => {
                onExitFocus?.()
                askAboutMeeting()
              }}
              title="Ask about this meeting"
              aria-label="Ask about this meeting"
              className="aura-iconbtn"
            >
              <Chat className="h-[17px] w-[17px]" />
            </button>
            <button
              onClick={() => void save(undefined, 'Meeting')}
              disabled={exporting}
              title="Save the whole meeting to the vault"
              aria-label="Save meeting to vault"
              className="aura-iconbtn"
            >
              <Save className="h-[17px] w-[17px]" />
            </button>
            <span className="aura-capsule__sep" />
            <button
              onClick={onExitFocus}
              title="Leave focus mode (⇧⌘F)"
              aria-label="Leave focus mode"
              className="lg-btn lg-btn--glass h-8 gap-1.5 px-3 text-[13px]"
            >
              <Close className="h-4 w-4" />
              Exit focus
            </button>
          </div>
        </div>
      )}

      {/* Inspector — the meeting's companion views. The transcript is the evidence and
          keeps the main column; the summary, the roster and Q&A sit beside it so reading
          one never costs you the other. */}
      {inspectorOpen && !focus && (
        <aside className="lg-glass--thick flex w-[360px] shrink-0 flex-col border-l border-[var(--lg-separator)]">
          <div
            className="app-drag flex h-[52px] shrink-0 items-center gap-4 border-b border-[var(--lg-separator)] pl-5 pr-2.5"
            role="tablist"
          >
            {INSPECTOR_TABS.map((t) => (
              <button
                key={t}
                role="tab"
                aria-selected={tab === t}
                onClick={() => setTab(t)}
                className="aura-tab capitalize"
              >
                {t}
              </button>
            ))}
            <span className="flex-1" />
            <button
              onClick={() => setInspectorOpen(false)}
              aria-label="Close inspector"
              title="Close inspector"
              className="app-no-drag aura-iconbtn"
            >
              <Close className="h-[17px] w-[17px]" />
            </button>
          </div>

          {/* Chat keeps its own scroll container (the composer stays pinned); the other
              two tabs scroll as one column. */}
          {tab === 'chat' ? (
            <div role="tabpanel" aria-label="Chat" className="min-h-0 flex-1">
              <ChatPanel api={api} meetingId={meetingId} />
            </div>
          ) : (
            <div
              role="tabpanel"
              aria-label={tab === 'summary' ? 'Summary' : 'Speakers'}
              className="min-h-0 flex-1 overflow-y-auto p-5"
            >
              {tab === 'summary' ? (
                summary ? (
                  <SummaryView
                    summary={summary}
                    title={title}
                    onSave={async (text, items) => {
                      try {
                        setSummary(await api.updateSummary(meetingId, text, items))
                        flash('Summary updated · Save to vault to sync the note', 'ok')
                      } catch (e) {
                        flash(msg(e), 'err')
                        throw e
                      }
                    }}
                    onResummarize={(template) => void summarize(template)}
                    resummarizeDisabled={meetingBusy}
                  />
                ) : (
                  <div className="flex flex-col items-start gap-3">
                    <p className="lg-footnote" style={{ color: 'var(--lg-label-tertiary)' }}>
                      No summary yet.
                    </p>
                    <button
                      onClick={() => void summarize()}
                      disabled={meetingBusy || segments.length === 0}
                      title={segments.length === 0 ? 'Transcript is empty' : undefined}
                      className="lg-btn lg-btn--filled h-9 gap-1.5 text-[14px]"
                    >
                      <Sparkles className="h-[18px] w-[18px]" />
                      Summarize
                    </button>
                  </div>
                )
              ) : (
                speakersTab
              )}
            </div>
          )}
        </aside>
      )}
    </div>
  )
}
