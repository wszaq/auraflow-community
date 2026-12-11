import { useCallback, useEffect, useState } from 'react'
import type { ApiClient, ModelEntry, ModelsCatalog } from '../api/client'
import { Check } from './icons'

const ENGINE_LABEL: Record<string, string> = {
  whisper: 'Whisper',
  'faster-whisper': 'Faster-Whisper',
  parakeet: 'Parakeet'
}

function fmtSize(bytes: number): string {
  const gb = bytes / 1024 ** 3
  if (gb >= 1) return `${gb.toFixed(gb >= 10 ? 0 : 1)} GB`
  return `${Math.round(bytes / 1024 ** 2)} MB`
}

type Selection = {
  default_engine?: string
  whisper_model?: string
  faster_whisper_model?: string
  parakeet_model?: string
}

export default function ModelManager({
  api,
  defaultEngine,
  selection,
  onChange
}: {
  api: ApiClient
  defaultEngine: string
  selection: { whisper: string; 'faster-whisper': string; parakeet: string }
  onChange: (patch: Selection) => void
}): React.JSX.Element {
  const [catalog, setCatalog] = useState<ModelsCatalog | null>(null)
  const [confirming, setConfirming] = useState<string | null>(null)

  const refresh = useCallback(() => api.getModels().then(setCatalog).catch(() => {}), [api])
  useEffect(() => {
    void refresh()
  }, [refresh])

  // Poll only while a download is in flight, so the bar advances without busy-polling at rest.
  const anyDownloading =
    (catalog?.engines.some((e) => e.models.some((m) => m.downloading)) ?? false) ||
    (catalog?.diarization?.some((m) => m.downloading) ?? false) ||
    (catalog?.retranscribe?.some((m) => m.downloading) ?? false)
  useEffect(() => {
    if (!anyDownloading) return
    const iv = setInterval(() => void refresh(), 800)
    return () => clearInterval(iv)
  }, [anyDownloading, refresh])

  async function download(engine: string, id: string): Promise<void> {
    await api.downloadModel(engine, id).catch(() => {})
    void refresh()
  }
  async function cancel(engine: string, id: string): Promise<void> {
    await api.cancelModelDownload(engine, id).catch(() => {})
    void refresh()
  }
  async function remove(engine: string, id: string): Promise<void> {
    setConfirming(null)
    await api.deleteModel(engine, id).catch(() => {})
    void refresh()
  }

  if (!catalog) return <p className="lg-footnote">Loading models…</p>

  const info = (m: ModelEntry): React.JSX.Element => (
    <span className="min-w-0 flex-1">
      <span className="flex items-baseline gap-2">
        <span className="lg-body truncate">{m.label}</span>
        <span className="lg-footnote">{fmtSize(m.size_bytes)}</span>
      </span>
      {m.note && <span className="lg-footnote block truncate">{m.note}</span>}
      {m.error && (
        <span className="lg-footnote block" style={{ color: 'var(--lg-red)' }}>Download failed — {m.error}</span>
      )}
    </span>
  )

  const action = (engine: string, m: ModelEntry, deletable: boolean): React.JSX.Element => {
    const key = `${engine}:${m.id}`
    return (
      <span className="flex shrink-0 items-center gap-2">
        {m.downloading ? (
          <>
            <span className="h-1.5 w-24 overflow-hidden rounded-full" style={{ background: 'var(--lg-fill)' }}>
              <span
                className="block h-full rounded-full transition-[width] duration-500"
                style={{
                  width: `${Math.max(4, Math.round(m.progress * 100))}%`,
                  background: 'var(--lg-accent)',
                  boxShadow: '0 0 10px color-mix(in srgb, var(--lg-accent) 60%, transparent)'
                }}
              />
            </span>
            <span className="lg-footnote w-9 text-right font-mono">{Math.round(m.progress * 100)}%</span>
            <button
              onClick={(e) => {
                e.stopPropagation()
                void cancel(engine, m.id)
              }}
              className="lg-btn lg-btn--glass h-7 px-3 text-[12px]"
            >
              Cancel
            </button>
          </>
        ) : m.downloaded ? (
          confirming === key ? (
            <span className="flex items-center gap-1">
              <button
                onClick={(e) => {
                  e.stopPropagation()
                  void remove(engine, m.id)
                }}
                className="lg-btn lg-btn--glass h-7 px-3 text-[12px]"
                style={{ color: 'var(--lg-red)' }}
              >
                Remove
              </button>
              <button
                onClick={(e) => {
                  e.stopPropagation()
                  setConfirming(null)
                }}
                className="lg-btn lg-btn--glass h-7 px-3 text-[12px]"
              >
                Keep
              </button>
            </span>
          ) : (
            <>
              <span className="lg-footnote inline-flex items-center gap-1" style={{ color: 'var(--lg-green)' }}>
                <Check className="h-4 w-4" /> Downloaded
              </span>
              {deletable && (
                <button
                  onClick={(e) => {
                    e.stopPropagation()
                    setConfirming(key)
                  }}
                  title="Delete model"
                  className="lg-btn lg-btn--glass h-7 px-3 text-[12px]"
                >
                  Delete
                </button>
              )}
            </>
          )
        ) : (
          <button
            onClick={(e) => {
              e.stopPropagation()
              void download(engine, m.id)
            }}
            className="lg-btn lg-btn--tinted h-7 px-3 text-[12px]"
          >
            Download
          </button>
        )}
      </span>
    )
  }

  const ROW_BASE =
    'flex w-full items-center gap-3 rounded-[var(--lg-radius-md)] px-3 py-2.5 text-left transition'

  const row = (engine: string, m: ModelEntry, selected: boolean): React.JSX.Element => {
    const select = (): void => onChange({ [`${engine.replace(/-/g, '_')}_model`]: m.id } as Selection)
    return (
      <div
        key={m.id}
        role="radio"
        aria-checked={selected}
        tabIndex={0}
        onClick={select}
        onKeyDown={(e) => {
          if (e.key === 'Enter' || e.key === ' ') {
            e.preventDefault()
            select()
          }
        }}
        className={`${ROW_BASE} cursor-pointer focus:outline-none ${selected ? '' : 'bg-[var(--lg-fill-tertiary)] hover:bg-[var(--lg-fill-secondary)]'}`}
        style={
          selected
            ? {
                background: 'color-mix(in srgb, var(--lg-accent) 12%, transparent)',
                boxShadow: 'inset 0 0 0 1px color-mix(in srgb, var(--lg-accent) 35%, transparent)'
              }
            : undefined
        }
      >
        <span
          className="grid h-4 w-4 shrink-0 place-items-center rounded-full"
          style={{
            border: `1px solid ${selected ? 'var(--lg-accent)' : 'var(--lg-label-tertiary)'}`,
            background: selected ? 'color-mix(in srgb, var(--lg-accent) 20%, transparent)' : 'transparent'
          }}
        >
          {selected && <span className="h-1.5 w-1.5 rounded-full" style={{ background: 'var(--lg-accent)' }} />}
        </span>
        {info(m)}
        {action(engine, m, m.downloaded && !selected)}
      </div>
    )
  }

  // Non-selectable models (diarization, re-transcription) render as plain download rows (no
  // radio) rather than the engine model selectors above — they're used by a feature, not picked.
  const plainRow = (engine: string, m: ModelEntry): React.JSX.Element => (
    <div key={m.id} className={`${ROW_BASE} bg-[var(--lg-fill-tertiary)]`}>
      {info(m)}
      {action(engine, m, m.downloaded)}
    </div>
  )

  return (
    <div className="flex flex-col gap-4">
      <div className="flex items-center gap-3">
        <span className="lg-footnote">Engine</span>
        <div className="lg-segmented" role="tablist">
          {catalog.engines.map((e) => (
            <button
              key={e.engine}
              aria-selected={defaultEngine === e.engine}
              onClick={() => onChange({ default_engine: e.engine })}
            >
              {ENGINE_LABEL[e.engine] ?? e.engine}
            </button>
          ))}
        </div>
      </div>

      {catalog.engines.map((e) => {
        const chosen = selection[e.engine as 'whisper' | 'faster-whisper' | 'parakeet'] ?? e.selected ?? ''
        return (
          <div key={e.engine} className={`flex flex-col gap-1.5 ${defaultEngine === e.engine ? '' : 'opacity-60'}`}>
            <span className="lg-footnote uppercase tracking-wide">{ENGINE_LABEL[e.engine] ?? e.engine} models</span>
            {e.models.map((m) => row(e.engine, m, chosen === m.id))}
          </div>
        )
      })}

      {catalog.diarization && catalog.diarization.length > 0 && (
        <div className="flex flex-col gap-1.5">
          <span className="lg-footnote uppercase tracking-wide">Diarization models</span>
          <span className="lg-footnote" style={{ color: 'var(--lg-label-tertiary)' }}>
            Both are required to identify speakers in a recording.
          </span>
          {catalog.diarization.map((m) => plainRow('diarization', m))}
        </div>
      )}

      {catalog.retranscribe && catalog.retranscribe.length > 0 && (
        <div className="flex flex-col gap-1.5">
          <span className="lg-footnote uppercase tracking-wide">Re-transcription model</span>
          <span className="lg-footnote" style={{ color: 'var(--lg-label-tertiary)' }}>
            Optional — re-transcribes a finished recording at higher quality for a cleaner transcript.
          </span>
          {catalog.retranscribe.map((m) => plainRow('mlx-whisper', m))}
        </div>
      )}
    </div>
  )
}
