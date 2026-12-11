import { useCallback, useEffect, useState } from 'react'
import type { ApiClient, ModelsCatalog } from '../api/client'
import { Check } from './icons'

function fmtSize(bytes: number): string {
  const gb = bytes / 1024 ** 3
  if (gb >= 1) return `${gb.toFixed(gb >= 10 ? 0 : 1)} GB`
  return `${Math.round(bytes / 1024 ** 2)} MB`
}

const ROW_BASE = 'flex w-full items-center gap-3 rounded-[var(--lg-radius-md)] px-3 py-2.5'

/** Download + selection for the bundled local LLM(s) (llama-server backend) — the Windows
 * analogue of OllamaModelManager: radio-selects which downloaded GGUF is active. */
export default function LlmModelManager({
  api,
  active,
  onSelect
}: {
  api: ApiClient
  active: string
  onSelect: (id: string) => void
}): React.JSX.Element {
  const [catalog, setCatalog] = useState<ModelsCatalog | null>(null)
  const [confirming, setConfirming] = useState<string | null>(null)

  const refresh = useCallback(() => api.getModels().then(setCatalog).catch(() => {}), [api])
  const remove = useCallback(
    (id: string) => {
      setConfirming(null)
      void api
        .deleteModel('llm', id)
        .then(() => refresh())
        .catch(() => {})
    },
    [api, refresh]
  )
  useEffect(() => {
    void refresh()
  }, [refresh])

  const models = catalog?.llm ?? []
  const anyDownloading = models.some((m) => m.downloading)
  useEffect(() => {
    if (!anyDownloading) return
    const iv = setInterval(() => void refresh(), 800)
    return () => clearInterval(iv)
  }, [anyDownloading, refresh])

  if (!catalog) return <p className="lg-footnote">Loading…</p>
  if (models.length === 0) return <p className="lg-footnote">No bundled model configured.</p>

  return (
    <div className="flex flex-col gap-1.5">
      {models.map((m) => {
        const selectable = m.downloaded
        const selected = selectable && active === m.id
        return (
          <div
            key={m.id}
            role={selectable ? 'radio' : undefined}
            aria-checked={selectable ? selected : undefined}
            tabIndex={selectable ? 0 : undefined}
            onClick={selectable ? () => onSelect(m.id) : undefined}
            onKeyDown={
              selectable
                ? (e) => {
                    if (e.key === 'Enter' || e.key === ' ') {
                      e.preventDefault()
                      onSelect(m.id)
                    }
                  }
                : undefined
            }
            className={`${ROW_BASE} ${selectable ? 'cursor-pointer focus:outline-none' : ''} ${
              selected ? '' : 'bg-[var(--lg-fill-tertiary)]'
            } ${selectable && !selected ? 'hover:bg-[var(--lg-fill-secondary)]' : ''}`}
            style={
              selected
                ? {
                    background: 'color-mix(in srgb, var(--lg-accent) 12%, transparent)',
                    boxShadow: 'inset 0 0 0 1px color-mix(in srgb, var(--lg-accent) 35%, transparent)'
                  }
                : undefined
            }
          >
            {selectable && (
              <span
                className="grid h-4 w-4 shrink-0 place-items-center rounded-full"
                style={{
                  border: `1px solid ${selected ? 'var(--lg-accent)' : 'var(--lg-label-tertiary)'}`,
                  background: selected ? 'color-mix(in srgb, var(--lg-accent) 20%, transparent)' : 'transparent'
                }}
              >
                {selected && <span className="h-1.5 w-1.5 rounded-full" style={{ background: 'var(--lg-accent)' }} />}
              </span>
            )}
            <span className="min-w-0 flex-1">
              <span className="flex items-baseline gap-2">
                <span className="lg-body truncate">{m.label}</span>
                <span className="lg-footnote">{fmtSize(m.size_bytes)}</span>
              </span>
              {m.note && <span className="lg-footnote block truncate">{m.note}</span>}
              {m.error && (
                <span className="lg-footnote block" style={{ color: 'var(--lg-red)' }}>
                  Download failed — {m.error}
                </span>
              )}
            </span>
            {m.downloading ? (
              <span className="flex shrink-0 items-center gap-2">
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
                <button
                  onClick={(e) => {
                    e.stopPropagation()
                    void api.cancelModelDownload('llm', m.id).then(() => refresh())
                  }}
                  className="lg-btn lg-btn--glass h-7 px-3 text-[12px]"
                >
                  Cancel
                </button>
              </span>
            ) : m.downloaded ? (
              <span className="flex shrink-0 items-center gap-2">
                {confirming === m.id ? (
                  <span className="flex items-center gap-1">
                    <button
                      onClick={(e) => {
                        e.stopPropagation()
                        remove(m.id)
                      }}
                      className="lg-btn lg-btn--glass h-7 px-3 text-[12px]"
                      style={{ color: 'var(--lg-red)' }}
                    >
                      Delete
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
                    <span
                      className="lg-footnote inline-flex items-center gap-1"
                      style={{ color: selected ? 'var(--lg-green)' : 'var(--lg-label-tertiary)' }}
                    >
                      <Check className="h-4 w-4" /> {selected ? 'Active' : 'Downloaded'}
                    </span>
                    {/* The active model can't be deleted — deleting it would break summaries;
                        pick another model first, then remove this one. */}
                    {!selected && (
                      <button
                        onClick={(e) => {
                          e.stopPropagation()
                          setConfirming(m.id)
                        }}
                        title="Delete model"
                        className="lg-btn lg-btn--glass h-7 px-3 text-[12px]"
                      >
                        Delete
                      </button>
                    )}
                  </>
                )}
              </span>
            ) : (
              <button
                onClick={(e) => {
                  e.stopPropagation()
                  void api.downloadModel('llm', m.id).then(() => refresh())
                }}
                className="lg-btn lg-btn--tinted h-7 px-3 text-[12px]"
              >
                Download
              </button>
            )}
          </div>
        )
      })}
    </div>
  )
}
