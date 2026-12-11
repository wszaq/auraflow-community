import { useCallback, useEffect, useRef, useState } from 'react'
import type { ApiClient, JobSnapshot, Meeting, ModelsCatalog } from '../api/client'
import { Mic, Pencil, Archive, Restore, Trash, Check, Waveform } from './icons'
import {
  bannerJob,
  idleMeetingDisplay,
  jobDisplay,
  jobForMeeting,
  jobMeetingTitle,
  queuedJobCount,
  shouldRefreshMeetings
} from '../jobs'
import { groupMeetings, rowTimestamp } from '../meetings'

// --- helpers ----------------------------------------------------------------

// Status pill — colour drawn from the Apple system palette so it adapts to light/dark.
function tintBg(color: string, pct = 16): string {
  return `color-mix(in srgb, ${color} ${pct}%, transparent)`
}

// --- toast ------------------------------------------------------------------

interface Toast {
  id: number
  title: string
  meetingId: number
  timerId: ReturnType<typeof setTimeout>
}

// --- component --------------------------------------------------------------

interface Props {
  api: ApiClient
  /** Highlights the row for the meeting currently open in the content pane. */
  selectedId: number | null
  onOpen: (id: number) => void
  onRecord: () => void
  onOpenSettings: () => void
}

export default function MeetingsList({
  api,
  selectedId,
  onOpen,
  onRecord,
  onOpenSettings
}: Props): React.JSX.Element {
  const [meetings, setMeetings] = useState<Meeting[]>([])
  const [filter, setFilter] = useState<'active' | 'archived'>('active')
  const [renaming, setRenaming] = useState<number | null>(null)
  const [renameValue, setRenameValue] = useState('')
  const [toasts, setToasts] = useState<Toast[]>([])
  const [catalog, setCatalog] = useState<ModelsCatalog | null>(null)
  const [jobs, setJobs] = useState<JobSnapshot[]>([])
  const toastCounter = useRef(0)
  const jobCountRef = useRef(0)

  // Mirror RecordScreen's modelReady logic: only a known-but-undownloaded selected model blocks.
  function computeModelReady(c: ModelsCatalog | null): boolean {
    if (!c) return true
    const defaultGroup = c.engines.find((e) => e.engine === c.default_engine)
    if (!defaultGroup) return true
    const selected = defaultGroup.models.find((m) => m.id === defaultGroup.selected)
    return !selected || selected.downloaded
  }

  const modelReady = computeModelReady(catalog)

  const load = useCallback(() => {
    api.listMeetings().then((ms) => setMeetings(ms)).catch(() => {})
  }, [api])

  useEffect(() => { load() }, [load])

  useEffect(() => {
    let stopped = false
    const poll = (): void => {
      void api
        .getJobs()
        .then(({ jobs: next }) => {
          if (stopped) return
          const previousCount = jobCountRef.current
          jobCountRef.current = next.length
          setJobs(next)
          if (shouldRefreshMeetings(previousCount, next.length)) load()
        })
        .catch(() => {})
    }
    poll()
    const interval = setInterval(poll, 1000)
    return () => {
      stopped = true
      clearInterval(interval)
    }
  }, [api, load])

  useEffect(() => {
    void api.getModels().then(setCatalog).catch(() => {})
  }, [api])

  const visible = meetings.filter((m) => filter === 'archived' ? !!m.archived : !m.archived)

  // --- rename ---------------------------------------------------------------
  function startRename(m: Meeting) {
    setRenaming(m.id)
    setRenameValue(m.title)
  }

  async function commitRename(id: number) {
    const val = renameValue.trim()
    if (val) {
      await api.renameMeeting(id, val)
      load()
    }
    setRenaming(null)
  }

  // --- archive / restore ----------------------------------------------------
  async function toggleArchive(m: Meeting) {
    await api.setArchived(m.id, !m.archived)
    load()
  }

  async function cancel(job: JobSnapshot): Promise<void> {
    if (job.state !== 'queued') {
      setJobs((current) =>
        current.map((item) =>
          item.meeting_id === job.meeting_id ? { ...item, state: 'cancelling' } : item
        )
      )
    }
    try {
      const result = await api.cancelJob(job.meeting_id)
      if (result.state === 'cancelled') {
        setJobs((current) => current.filter((item) => item.meeting_id !== job.meeting_id))
      } else {
        setJobs((current) =>
          current.map((item) =>
            item.meeting_id === job.meeting_id ? { ...item, state: 'cancelling' } : item
          )
        )
      }
    } catch {
      // The next one-second poll restores authoritative state.
    }
  }

  // --- delete with undo -----------------------------------------------------
  function handleDelete(m: Meeting) {
    setMeetings((prev) => prev.filter((x) => x.id !== m.id))
    const id = ++toastCounter.current
    const timerId = setTimeout(() => {
      api.deleteMeeting(m.id).catch(() => {})
      setToasts((prev) => prev.filter((t) => t.id !== id))
    }, 5000)
    setToasts((prev) => [...prev, { id, title: m.title, meetingId: m.id, timerId }])
  }

  function undoDelete(toast: Toast) {
    clearTimeout(toast.timerId)
    setToasts((prev) => prev.filter((t) => t.id !== toast.id))
    load()
  }

  // Unified icon action button used in the row trailing zone.
  const iconBtn = (
    icon: React.JSX.Element,
    title: string,
    onClick: () => void,
    danger = false
  ): React.JSX.Element => (
    <button
      title={title}
      aria-label={title}
      onClick={(e) => {
        e.stopPropagation()
        onClick()
      }}
      className={`aura-iconbtn ${danger ? 'aura-iconbtn--danger' : ''}`}
    >
      {icon}
    </button>
  )

  // --- render ---------------------------------------------------------------
  const activeBannerJob = bannerJob(jobs)
  const queued = queuedJobCount(jobs)

  return (
    <div className="flex min-h-0 flex-1 flex-col">
      {/* Fixed top block — the primary action and the filter never scroll away. */}
      <div className="flex shrink-0 flex-col gap-2.5 px-3 pb-3">
        <button onClick={onRecord} className="lg-btn aura-cta h-11 w-full text-[15px]">
          <Mic className="h-[18px] w-[18px]" />
          New recording
        </button>

        {!modelReady && (
          <button
            onClick={onOpenSettings}
            className="lg-glass flex w-full items-center gap-2 rounded-[var(--lg-radius-sm)] px-3 py-2 text-left"
          >
            <span className="lg-footnote" style={{ color: 'var(--lg-orange)' }}>
              Download a transcription model to start recording.
            </span>
          </button>
        )}

        <div className="lg-segmented w-full" role="tablist">
          {(['active', 'archived'] as const).map((f) => (
            <button
              key={f}
              aria-selected={filter === f}
              onClick={() => setFilter(f)}
              className="flex-1 capitalize"
            >
              {f}
            </button>
          ))}
        </div>

        {/* Global processing strip. It lives with the list because it reports on the
            list — which meeting is busy, and how many are waiting behind it. */}
        {activeBannerJob && (
          <div
            role="button"
            tabIndex={0}
            onClick={() => onOpen(activeBannerJob.meeting_id)}
            onKeyDown={(event) => {
              if (event.key === 'Enter' || event.key === ' ') onOpen(activeBannerJob.meeting_id)
            }}
            className="lg-glass aura-job-banner flex cursor-pointer items-center gap-2.5 rounded-[var(--lg-radius-sm)] px-3 py-2"
          >
            <span
              className="inline-block h-3.5 w-3.5 shrink-0 animate-spin rounded-full"
              style={{ border: '2px solid var(--lg-fill)', borderTopColor: 'var(--lg-accent)' }}
              aria-hidden
            />
            <div className="min-w-0 flex-1">
              <p className="truncate text-[13px] leading-[18px]">
                {activeBannerJob.state === 'cancelling' ? 'Cancelling…' : activeBannerJob.phase}
              </p>
              <p className="lg-footnote truncate text-[11px] leading-[14px]">
                {jobMeetingTitle(activeBannerJob, meetings)}
                {queued > 0 && ` · ${queued} queued`}
              </p>
            </div>
            <button
              type="button"
              disabled={activeBannerJob.state === 'cancelling'}
              onClick={(event) => {
                event.stopPropagation()
                void cancel(activeBannerJob)
              }}
              className="lg-btn lg-btn--plain h-auto shrink-0 px-1 text-[12px]"
            >
              {activeBannerJob.state === 'cancelling' ? 'Cancelling…' : 'Cancel'}
            </button>
          </div>
        )}

      </div>

      {/* Grouped, scrolling meeting list — the permanent index. */}
      <div className="min-h-0 flex-1 overflow-y-auto px-2 pb-2">
        {visible.length === 0 ? (
          <div className="mt-10 flex flex-col items-center gap-2.5 px-4 text-center">
            <Waveform className="h-6 w-6" style={{ color: 'var(--lg-label-quaternary)' }} />
            <p className="lg-footnote">
              {filter === 'archived'
                ? 'Nothing archived.'
                : 'No recordings yet. Your meetings will appear here.'}
            </p>
          </div>
        ) : (
          groupMeetings(visible).map((group) => (
            <div key={group.label}>
              <p
                className="px-2 pb-1 pt-3.5 text-[11px] font-semibold uppercase leading-[13px] tracking-[0.08em]"
                style={{ color: 'var(--lg-label-tertiary)' }}
              >
                {group.label}
              </p>
              <ul className="flex flex-col gap-0.5">
                {group.items.map((m) => {
                  const job = jobForMeeting(jobs, m.id)
                  const chip = job ? jobDisplay(job) : { ...idleMeetingDisplay(m), spinning: false }
                  const selected = m.id === selectedId
                  return (
                    <li
                      key={m.id}
                      onClick={() => {
                        if (renaming !== m.id) onOpen(m.id)
                      }}
                      className="group relative flex cursor-pointer items-center gap-2 rounded-[var(--lg-radius-sm)] px-2.5 py-1.5 transition-colors hover:bg-[var(--lg-fill-quaternary)]"
                      style={
                        selected
                          ? {
                              background: tintBg('var(--lg-accent)', 14),
                              boxShadow: 'inset 2px 0 0 var(--lg-accent)'
                            }
                          : undefined
                      }
                    >
                      <div className="min-w-0 flex-1">
                        {renaming === m.id ? (
                          <input
                            autoFocus
                            value={renameValue}
                            onChange={(e) => setRenameValue(e.target.value)}
                            onBlur={() => commitRename(m.id)}
                            onKeyDown={(e) => {
                              if (e.key === 'Enter') {
                                void commitRename(m.id)
                              }
                              if (e.key === 'Escape') setRenaming(null)
                            }}
                            onClick={(e) => e.stopPropagation()}
                            className="lg-input h-7 text-[14px]"
                          />
                        ) : (
                          <span
                            className={`block truncate text-[15px] leading-5 ${selected ? 'font-semibold' : ''}`}
                            style={{ color: 'var(--lg-label)' }}
                          >
                            {m.title}
                          </span>
                        )}

                        <div className="flex items-center gap-1.5 tabular-nums">
                          <span
                            className="truncate text-[12px] leading-4"
                            style={{ color: 'var(--lg-label-secondary)' }}
                          >
                            {rowTimestamp(m.started_at)}
                            {m.segment_count !== undefined && ` · ${m.segment_count} seg`}
                          </span>
                        </div>
                      </div>

                      {/* Status glyph — a spinner while busy, otherwise the idle state. */}
                      {(job || chip.label) && (
                        <span
                          className="shrink-0"
                          title={chip.label}
                          style={{ color: chip.color, lineHeight: 0 }}
                        >
                          {chip.spinning ? (
                            <span
                              className="inline-block h-2.5 w-2.5 animate-spin rounded-full"
                              style={{ border: '1.5px solid currentColor', borderRightColor: 'transparent' }}
                              aria-hidden
                            />
                          ) : m.obsidian_exported_at ? (
                            <Check className="h-4 w-4" />
                          ) : null}
                        </span>
                      )}

                      {/* Row actions — revealed on hover. Absolutely positioned so they float
                          over the row's trailing edge; laid out inline they would compress the
                          title to a dozen characters in a 280px column. */}
                      <div
                        className="absolute right-1.5 top-1/2 flex -translate-y-1/2 items-center rounded-[var(--lg-radius-xs)] px-0.5 opacity-0 transition-opacity group-hover:opacity-100"
                        style={{
                          background: 'var(--lg-glass-thick-bg)',
                          backdropFilter: 'var(--lg-material-thin)',
                          WebkitBackdropFilter: 'var(--lg-material-thin)'
                        }}
                        onClick={(e) => e.stopPropagation()}
                      >
                        {job ? (
                          <button
                            type="button"
                            disabled={job.state === 'cancelling'}
                            onClick={() => void cancel(job)}
                            className="lg-btn lg-btn--plain h-auto px-1 text-[12px]"
                          >
                            {job.state === 'cancelling' ? 'Cancelling…' : 'Cancel'}
                          </button>
                        ) : (
                          <>
                            {iconBtn(<Pencil className="h-4 w-4" />, 'Rename', () => startRename(m))}
                            {iconBtn(
                              m.archived ? <Restore className="h-4 w-4" /> : <Archive className="h-4 w-4" />,
                              m.archived ? 'Restore' : 'Archive',
                              () => void toggleArchive(m)
                            )}
                            {iconBtn(<Trash className="h-4 w-4" />, 'Delete', () => handleDelete(m), true)}
                          </>
                        )}
                      </div>
                    </li>
                  )
                })}
              </ul>
            </div>
          ))
        )}
      </div>

      {/* Undo toasts */}
      {toasts.length > 0 && (
        <div className="fixed bottom-6 left-1/2 z-30 flex -translate-x-1/2 flex-col gap-2">
          {toasts.map((t) => (
            <div key={t.id} className="lg-glass lg-glass--thick flex items-center gap-3 rounded-full px-4 py-2">
              <span className="lg-footnote" style={{ color: 'var(--lg-label)' }}>
                Deleted &ldquo;{t.title}&rdquo;
              </span>
              <button onClick={() => undoDelete(t)} className="lg-btn lg-btn--plain h-auto px-1 text-[14px]">
                Undo
              </button>
            </div>
          ))}
        </div>
      )}
    </div>
  )
}
