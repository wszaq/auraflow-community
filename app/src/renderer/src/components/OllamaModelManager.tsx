import { useCallback, useEffect, useState } from 'react'
import type { ApiClient, OllamaModels } from '../api/client'

function fmtSize(bytes: number): string {
  const gb = bytes / 1024 ** 3
  if (gb >= 1) return `${gb.toFixed(gb >= 10 ? 0 : 1)} GB`
  return `${Math.round(bytes / 1024 ** 2)} MB`
}

const ROW_BASE = 'flex w-full items-center gap-3 rounded-[var(--lg-radius-md)] px-3 py-2.5'

export default function OllamaModelManager({
  api,
  active,
  onSelect
}: {
  api: ApiClient
  active: string
  onSelect: (name: string) => void
}): React.JSX.Element {
  const [data, setData] = useState<OllamaModels | null>(null)
  const [custom, setCustom] = useState('')
  const [confirming, setConfirming] = useState<string | null>(null)

  const refresh = useCallback(() => api.getOllamaModels().then(setData).catch(() => {}), [api])
  useEffect(() => {
    void refresh()
  }, [refresh])

  const pulling = data?.pull?.status === 'pulling'
  useEffect(() => {
    if (!pulling) return
    const iv = setInterval(() => void refresh(), 800)
    return () => clearInterval(iv)
  }, [pulling, refresh])

  async function pull(name: string): Promise<void> {
    if (!name.trim()) return
    await api.pullOllamaModel(name.trim()).catch(() => {})
    void refresh()
  }
  async function cancel(): Promise<void> {
    await api.cancelOllamaPull().catch(() => {})
    void refresh()
  }
  async function remove(name: string): Promise<void> {
    setConfirming(null)
    await api.deleteOllamaModel(name).catch(() => {})
    void refresh()
  }

  if (!data) return <p className="lg-footnote">Loading Ollama models…</p>

  if (!data.reachable) {
    return (
      <div className="lg-glass px-4 py-3">
        <span className="lg-footnote" style={{ color: 'var(--lg-orange)' }}>
          Ollama isn’t reachable at <span className="font-mono">{data.host}</span>. Start it with{' '}
          <span className="font-mono">ollama serve</span> to manage summary/chat models here. Transcription works
          without it.
        </span>
      </div>
    )
  }

  const installedNames = new Set(data.installed.map((m) => m.name))
  const toPull = data.suggestions.filter((s) => !installedNames.has(s.name))
  const p = data.pull

  return (
    <div className="flex flex-col gap-3">
      {active && !installedNames.has(active) && (
        <div className="lg-glass px-4 py-2.5">
          <span className="lg-footnote" style={{ color: 'var(--lg-orange)' }}>
            Active model “{active}” isn’t installed yet — pull it below, or pick an installed one.
          </span>
        </div>
      )}

      <div className="flex flex-col gap-1.5">
        <span className="lg-footnote uppercase tracking-wide">Installed</span>
        {data.installed.length === 0 && <p className="lg-footnote">No models installed yet.</p>}
        {data.installed.map((m) => {
          const selected = active === m.name
          return (
            <div
              key={m.name}
              role="radio"
              aria-checked={selected}
              tabIndex={0}
              onClick={() => onSelect(m.name)}
              onKeyDown={(e) => {
                if (e.key === 'Enter' || e.key === ' ') {
                  e.preventDefault()
                  onSelect(m.name)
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
              <span className="lg-body min-w-0 flex-1 truncate">{m.name}</span>
              <span className="lg-footnote shrink-0">{fmtSize(m.size_bytes)}</span>
              {selected ? (
                <span className="lg-footnote shrink-0" style={{ color: 'var(--lg-green)' }}>active</span>
              ) : confirming === m.name ? (
                <span className="flex shrink-0 items-center gap-1">
                  <button
                    onClick={(e) => {
                      e.stopPropagation()
                      void remove(m.name)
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
                <button
                  onClick={(e) => {
                    e.stopPropagation()
                    setConfirming(m.name)
                  }}
                  title="Delete model"
                  className="lg-btn lg-btn--glass h-7 px-3 text-[12px]"
                >
                  Delete
                </button>
              )}
            </div>
          )
        })}
      </div>

      {p && (p.status === 'pulling' || p.status === 'error') && (
        <div className={`${ROW_BASE} bg-[var(--lg-fill-tertiary)]`}>
          <span className="min-w-0 flex-1">
            <span className="lg-body block truncate">{p.name}</span>
            <span
              className="lg-footnote block truncate"
              style={p.status === 'error' ? { color: 'var(--lg-red)' } : undefined}
            >
              {p.status === 'error' ? `Failed — ${p.error}` : p.detail || 'starting…'}
            </span>
          </span>
          {p.status === 'pulling' && (
            <>
              <span className="h-1.5 w-24 overflow-hidden rounded-full" style={{ background: 'var(--lg-fill)' }}>
                <span
                  className="block h-full rounded-full transition-[width] duration-500"
                  style={{
                    width: `${Math.max(4, Math.round(p.progress * 100))}%`,
                    background: 'var(--lg-accent)',
                    boxShadow: '0 0 10px color-mix(in srgb, var(--lg-accent) 60%, transparent)'
                  }}
                />
              </span>
              <button onClick={() => void cancel()} className="lg-btn lg-btn--glass h-7 px-3 text-[12px]">
                Cancel
              </button>
            </>
          )}
        </div>
      )}

      <div className="flex flex-col gap-1.5">
        <span className="lg-footnote uppercase tracking-wide">Pull a model</span>
        {toPull.map((s) => (
          <div key={s.name} className={`${ROW_BASE} bg-[var(--lg-fill-tertiary)]`}>
            <span className="min-w-0 flex-1">
              <span className="flex items-baseline gap-2">
                <span className="lg-body truncate">{s.name}</span>
                <span className="lg-footnote">≈ {fmtSize(s.size_bytes)}</span>
              </span>
              <span className="lg-footnote block truncate">{s.note}</span>
            </span>
            <button
              onClick={() => void pull(s.name)}
              disabled={pulling}
              className="lg-btn lg-btn--tinted h-7 px-3 text-[12px]"
            >
              Pull
            </button>
          </div>
        ))}
        <div className="flex items-center gap-2 pt-1">
          <input
            value={custom}
            onChange={(e) => setCustom(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === 'Enter') {
                void pull(custom)
                setCustom('')
              }
            }}
            placeholder="Other model tag, e.g. phi4-mini"
            className="lg-input h-9 flex-1 text-[14px]"
          />
          <button
            onClick={() => {
              void pull(custom)
              setCustom('')
            }}
            disabled={pulling || !custom.trim()}
            className="lg-btn lg-btn--glass h-9 px-3 text-[13px]"
          >
            Pull
          </button>
        </div>
      </div>
    </div>
  )
}
