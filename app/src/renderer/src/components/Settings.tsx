import { appearances, palettes, readAppearance, readPalette, saveAppearance, savePalette } from '../appearance'
import { useEffect, useState } from 'react'
import type { ApiClient, SummaryMeta } from '../api/client'
import { TEMPLATE_LABELS, sectionLabel } from '../api/client'
import { getClientErrors } from '../diagnostics'
import LlmModelManager from './LlmModelManager'
import ModelManager from './ModelManager'
import OllamaModelManager from './OllamaModelManager'
import { Close } from './icons'

type Cfg = Record<string, unknown>

type CategoryId =
  | 'appearance'
  | 'microphone'
  | 'transcription'
  | 'summary-model'
  | 'ai-summaries'
  | 'export'
  | 'privacy'
  | 'diagnostics'

const CATEGORIES: { id: CategoryId; label: string }[] = [
  { id: 'appearance', label: 'Appearance' },
  { id: 'microphone', label: 'Microphone' },
  { id: 'transcription', label: 'Transcription' },
  { id: 'summary-model', label: 'Summary & Chat Model' },
  { id: 'ai-summaries', label: 'AI Summaries' },
  { id: 'export', label: 'Export' },
  { id: 'privacy', label: 'Privacy' },
  { id: 'diagnostics', label: 'Diagnostics' }
]

export default function Settings({
  api,
  onClose
}: {
  api: ApiClient
  onClose: () => void
}): React.JSX.Element {
  const [cfg, setCfg] = useState<Cfg | null>(null)
  const [appearance, setAppearance] = useState(readAppearance)
  const [palette, setPalette] = useState(readPalette)
  const [saving, setSaving] = useState(false)
  const [msg, setMsg] = useState<string | null>(null)
  const [devices, setDevices] = useState<MediaDeviceInfo[]>([])
  const [micError, setMicError] = useState<string | null>(null)
  const [category, setCategory] = useState<CategoryId>('microphone')
  // Auto-transcribe is offered only where re-transcription is supported (macOS → non-empty group).
  const [retrSupported, setRetrSupported] = useState(false)
  // Summary-control metadata (templates + per-tier section availability); null until loaded.
  const [meta, setMeta] = useState<SummaryMeta | null>(null)
  // Per-meeting RODO consent audit log.
  const [consentLog, setConsentLog] = useState<Array<{ meeting_id: number; ts: string; acknowledged: boolean }>>([])
  // Session diagnostics (backend log + error flag) feeding the bug-report buttons below.
  const [diag, setDiag] = useState<{ has_error: boolean; log: string; env: Record<string, string> } | null>(null)
  // Whether every model the active engine/LLM config needs is already on disk (offline-ready badge).
  const [offline, setOffline] = useState<{
    offline_ready: boolean
    missing: Array<{ engine: string; id: string; label: string }>
  } | null>(null)

  useEffect(() => {
    void api.getConfig().then(setCfg).catch((e) => setMsg(String(e)))
    void api.getModels().then((c) => setRetrSupported((c.retranscribe?.length ?? 0) > 0)).catch(() => {})
    void api.getConsentLog().then((r) => setConsentLog(r.entries)).catch(() => {})
    void api.getDiagnostics().then(setDiag).catch(() => {})
    void api.getOfflineReady().then(setOffline).catch(() => {})
  }, [api])

  // The active summary model (backend-dependent) — its tier decides which sections are available.
  const activeModel =
    cfg == null
      ? null
      : (((cfg.llm_backend as string) ?? 'ollama') === 'ollama'
          ? (cfg.ollama_model as string | undefined)
          : (cfg.llm_model_id as string | undefined)) ?? null

  // Re-fetch section availability whenever the picked model changes, so the AI-Summaries controls
  // reflect the pending selection live (before Save) instead of the stale mount-time tier.
  useEffect(() => {
    if (activeModel == null) return
    void api.getSummaryMeta(activeModel).then(setMeta).catch(() => {})
  }, [api, activeModel])

  useEffect(() => {
    let cancelled = false
    async function loadDevices(): Promise<void> {
      // Device labels are blank until the mic permission has been granted at least once
      // in this session — prime it with a throwaway capture, then release it immediately.
      try {
        const primer = await navigator.mediaDevices.getUserMedia({ audio: true })
        primer.getTracks().forEach((t) => t.stop())
      } catch (e) {
        if (!cancelled) setMicError(String(e))
        return
      }
      try {
        const list = await navigator.mediaDevices.enumerateDevices()
        if (!cancelled) setDevices(list.filter((d) => d.kind === 'audioinput'))
      } catch (e) {
        if (!cancelled) setMicError(String(e))
      }
    }
    void loadDevices()
    navigator.mediaDevices.addEventListener('devicechange', loadDevices)
    return () => {
      cancelled = true
      navigator.mediaDevices.removeEventListener('devicechange', loadDevices)
    }
  }, [])

  function buildReportText(): string {
    const env = diag?.env ?? {}
    const envLines = Object.entries(env).map(([k, v]) => `${k}: ${v}`).join('\n')
    return (
      envLines +
      '\n\n--- Backend log ---\n' +
      (diag?.log ?? '') +
      '\n--- Client log ---\n' +
      getClientErrors().join('\n')
    )
  }

  function emailReport(): void {
    void window.auraflow.reportMailto({ subject: 'AuraFlow bug report', body: buildReportText() })
  }

  function saveReport(): void {
    void window.auraflow.reportSaveTxt({ defaultName: 'auraflow-report.txt', content: buildReportText() })
  }

  async function exportConsentLog(): Promise<void> {
    const res = await fetch(api.consentExportUrl())
    const blob = await res.blob()
    const url = URL.createObjectURL(blob)
    const a = document.createElement('a')
    a.href = url
    a.download = 'auraflow-consent-log.jsonl'
    a.click()
    URL.revokeObjectURL(url)
  }

  function set(key: string, value: unknown): void {
    setCfg((c) => ({ ...(c ?? {}), [key]: value }))
  }

  async function save(): Promise<void> {
    if (!cfg) return
    setSaving(true)
    setMsg(null)
    try {
      setCfg(await api.updateConfig(cfg))
      setMsg('Saved.')
    } catch (e) {
      setMsg(String(e))
    } finally {
      setSaving(false)
    }
  }

  if (!cfg) return <p className="lg-footnote">{msg ?? 'Loading settings…'}</p>

  const platform = window.auraflow.platform
  const isWindows = platform === 'win32'
  // Loopback works on both desktop targets since the Electron 43 upgrade (macOS via the CoreAudio
  // Tap API, 14.2+). Linux is not a shipping target and has no loopback path.
  const canCaptureSystemAudio = isWindows || platform === 'darwin'

  const field = (label: string, key: string, placeholder = ''): React.JSX.Element => (
    <label className="flex flex-col gap-1.5">
      <span className="lg-footnote">{label}</span>
      <input
        value={(cfg[key] as string) ?? ''}
        onChange={(e) => set(key, e.target.value)}
        placeholder={placeholder}
        className="lg-input"
      />
    </label>
  )

  // --- AI-summary controls: template + length + section toggles ---------------
  const template = (cfg.meeting_template as string) ?? 'auto'
  // report_sections: explicit per-section override; {} / null = follow the template defaults.
  const override = (cfg.report_sections as Record<string, boolean> | null) ?? {}
  const autoSections = meta?.templates.find((t) => t.id === template)?.auto_sections ?? []

  type MetaSection = SummaryMeta['sections'][number]
  const sectionOn = (s: MetaSection): boolean => {
    if (s.always_on) return true
    if (!s.available) return false
    return s.id in override ? override[s.id] : autoSections.includes(s.id)
  }
  // Materialize every available, non-locked section's current state into an explicit override,
  // then flip the toggled one — so what the user sees is exactly what gets saved.
  const toggleSection = (id: string, value: boolean): void => {
    if (!meta) return
    const next: Record<string, boolean> = {}
    for (const s of meta.sections) {
      if (s.always_on || !s.available) continue
      next[s.id] = s.id === id ? value : sectionOn(s)
    }
    set('report_sections', next)
  }

  return (
    <div className="fixed inset-0 z-40">
      <div
        className="absolute inset-0"
        style={{ background: 'rgba(0,0,0,0.5)' }}
        onClick={onClose}
        aria-hidden
      />
      {/* A sheet, not a pane: preferences are a detour, and the meeting you were reading
          stays visible behind them. Escape and the backdrop both close it. */}
      <div
        role="dialog"
        aria-modal
        aria-label="Preferences"
        className="lg-glass--thick aura-rise absolute left-1/2 top-[80px] flex h-[600px] max-h-[calc(100vh-160px)] w-[760px] max-w-[calc(100vw-64px)] -translate-x-1/2 flex-col overflow-hidden rounded-[24px]"
      >
      <div className="flex h-[56px] shrink-0 items-center gap-2.5 border-b border-[var(--lg-separator)] pl-[22px] pr-3">
        <span className="lg-title3 flex-1">Preferences</span>
        <button onClick={onClose} aria-label="Close" title="Close" className="aura-iconbtn">
          <Close className="h-[17px] w-[17px]" />
        </button>
      </div>

      <div className="flex min-h-0 flex-1 flex-col overflow-hidden pt-4">

      {offline && (
        <div className="flex flex-col gap-1 px-[22px] pb-4">
          <div
            className="flex items-center gap-2 self-start rounded-full px-3 py-1.5"
            style={{ background: offline.offline_ready ? 'color-mix(in srgb, var(--lg-green) 12%, transparent)' : 'var(--lg-fill)' }}
          >
            <span
              className="h-1.5 w-1.5 rounded-full"
              style={{ background: offline.offline_ready ? 'var(--lg-green)' : 'var(--lg-label-tertiary)' }}
            />
            <span
              className="lg-footnote"
              style={{ color: offline.offline_ready ? 'var(--lg-green)' : 'var(--lg-label-secondary)', fontWeight: 600 }}
            >
              {offline.offline_ready ? 'Offline-ready' : 'Offline setup incomplete'}
            </span>
          </div>
          {!offline.offline_ready && offline.missing.length > 0 && (
            <span className="lg-footnote" style={{ color: 'var(--lg-label-tertiary)' }}>
              Missing: {offline.missing.map((m) => m.label).join(', ')}
            </span>
          )}
        </div>
      )}

      <div className="flex min-h-0 flex-1 border-t border-[var(--lg-separator)]">
        <nav
          role="tablist"
          aria-orientation="vertical"
          className="flex w-[210px] shrink-0 flex-col gap-0.5 overflow-y-auto border-r border-[var(--lg-separator)] px-2.5 py-3"
        >
          {CATEGORIES.map((c, index) => (
            <button
              key={c.id}
              type="button"
              role="tab"
              id={`preferences-tab-${c.id}`}
              aria-controls="preferences-panel"
              aria-selected={category === c.id}
              tabIndex={category === c.id ? 0 : -1}
              onKeyDown={(event) => {
                let next: number
                switch (event.key) {
                  case 'ArrowDown': next = (index + 1) % CATEGORIES.length; break
                  case 'ArrowUp': next = (index + CATEGORIES.length - 1) % CATEGORIES.length; break
                  case 'Home': next = 0; break
                  case 'End': next = CATEGORIES.length - 1; break
                  default: return
                }
                event.preventDefault()
                setCategory(CATEGORIES[next].id)
                document.getElementById(`preferences-tab-${CATEGORIES[next].id}`)?.focus()
              }}
              onClick={() => setCategory(c.id)}
              className="lg-body w-full shrink-0 whitespace-normal rounded-[var(--lg-radius-sm)] px-3 py-2.5 text-left transition-colors"
              style={{
                background: category === c.id ? 'var(--lg-fill)' : 'transparent',
                color: category === c.id ? 'var(--lg-label)' : 'var(--lg-label-secondary)',
                fontWeight: category === c.id ? 600 : 400
              }}
            >
              {c.label}
            </button>
          ))}
        </nav>

        <div id="preferences-panel" role="tabpanel" aria-labelledby={`preferences-tab-${category}`} className="min-w-0 flex-1 overflow-y-auto px-6 py-5">
          <div className="flex flex-col gap-3">
            {category === 'appearance' && (
              <>
              <fieldset>
                <legend className="lg-title3">Theme</legend>
                <p className="lg-footnote mt-1 mb-4">System follows your device appearance.</p>
                <div className="flex flex-wrap gap-2">
                  {appearances.map((mode) => (
                    <label key={mode} className="aura-theme-choice">
                      <span aria-hidden="true" className={`aura-theme-swatch aura-theme-swatch--${mode}`} />
                      <span className="flex items-center gap-2">
                        <input
                          type="radio"
                          name="appearance"
                          value={mode}
                          checked={appearance === mode}
                          onChange={() => {
                            saveAppearance(mode)
                            setAppearance(mode)
                          }}
                        />
                        {mode[0].toUpperCase() + mode.slice(1)}
                      </span>
                    </label>
                  ))}
                </div>
              </fieldset>
              <fieldset className="mt-5">
                <legend className="lg-title3">Palette</legend>
                <p className="lg-footnote mt-1 mb-4">Each palette supports light and dark themes.</p>
                <div className="flex flex-col gap-2">
                  {palettes.map((choice) => (
                    <label key={choice.id} className="aura-palette-choice">
                      <input
                        type="radio"
                        name="palette"
                        value={choice.id}
                        checked={palette === choice.id}
                        onChange={() => {
                          savePalette(choice.id)
                          setPalette(choice.id)
                        }}
                      />
                      <span>{choice.label}</span>
                      <span aria-hidden="true" className={`aura-palette-swatch aura-palette-swatch--${choice.id}`} />
                    </label>
                  ))}
                </div>
              </fieldset>
              </>
            )}
            {category === 'microphone' && (
              <>
                <label className="flex flex-col gap-1.5">
                  <span className="lg-footnote">Input device</span>
                  <select
                    value={(cfg.input_device_id as string) ?? ''}
                    onChange={(e) => set('input_device_id', e.target.value || null)}
                    className="lg-input"
                  >
                    <option value="">System default</option>
                    {devices.map((d) => (
                      <option key={d.deviceId} value={d.deviceId}>
                        {d.label || `Microphone (${d.deviceId.slice(0, 8)})`}
                      </option>
                    ))}
                  </select>
                </label>
                {micError && (
                  <span className="lg-footnote" style={{ color: 'var(--lg-orange)' }}>
                    Couldn’t list microphones: {micError}
                  </span>
                )}
              </>
            )}

            {category === 'transcription' && (
              <>
                <label className="flex flex-col gap-1.5">
                  <span className="lg-footnote">Audio source</span>
                  <span className="lg-footnote" style={{ color: 'var(--lg-label-tertiary)' }}>
                    What gets recorded: your mic, the system's playback audio, or both mixed together.
                  </span>
                  <select
                    value={(cfg.capture_source as string) ?? 'mic'}
                    onChange={(e) => set('capture_source', e.target.value)}
                    className="lg-input self-start"
                  >
                    <option value="mic">Mic</option>
                    <option value="system" disabled={!canCaptureSystemAudio}>
                      System audio
                    </option>
                    <option value="both" disabled={!canCaptureSystemAudio}>
                      Mic + System
                    </option>
                  </select>
                  {/* Only macOS prompts (Screen Recording, via TCC); Windows loopback asks nothing,
                      so it keeps the no-footnote rendering it had before macOS support landed. */}
                  {!canCaptureSystemAudio ? (
                    <span className="lg-footnote" style={{ color: 'var(--lg-label-tertiary)' }}>
                      System / far-end audio capture is available on macOS and Windows only.
                    </span>
                  ) : (
                    !isWindows && (
                      <span className="lg-footnote" style={{ color: 'var(--lg-label-tertiary)' }}>
                        Capturing system audio asks for a one-time screen-recording permission. If
                        it is refused, Mic + System keeps recording your microphone alone.
                      </span>
                    )
                  )}
                </label>

                <ModelManager
                  api={api}
                  defaultEngine={(cfg.default_engine as string) ?? 'whisper'}
                  selection={{
                    whisper: (cfg.whisper_model as string) ?? '',
                    'faster-whisper': (cfg.faster_whisper_model as string) ?? '',
                    parakeet: (cfg.parakeet_model as string) ?? ''
                  }}
                  onChange={(patch) => setCfg((c) => ({ ...(c ?? {}), ...patch }))}
                />

                {retrSupported && (
                  <label className="flex items-center justify-between gap-3">
                    <span className="flex flex-col">
                      <span className="lg-body">Auto-improve transcript after recording</span>
                      <span className="lg-footnote" style={{ color: 'var(--lg-label-tertiary)' }}>
                        On stop, re-transcribe with large-v3-turbo for a cleaner transcript.
                      </span>
                    </span>
                    <span className="lg-switch">
                      <input
                        type="checkbox"
                        checked={Boolean(cfg.auto_transcribe)}
                        onChange={(e) => set('auto_transcribe', e.target.checked)}
                      />
                      <span className="lg-track" />
                      <span className="lg-knob" />
                    </span>
                  </label>
                )}

                <label className="flex items-center justify-between gap-3">
                  <span className="flex flex-col">
                    <span className="lg-body">Silence Guard</span>
                    <span className="lg-footnote" style={{ color: 'var(--lg-label-tertiary)' }}>
                      Auto-pause when the room goes quiet, then stop a forgotten recording after a few
                      minutes of silence. A 15-second countdown lets you keep going.
                    </span>
                  </span>
                  <span className="lg-switch">
                    <input
                      type="checkbox"
                      checked={cfg.silence_guard !== false}
                      onChange={(e) => set('silence_guard', e.target.checked)}
                    />
                    <span className="lg-track" />
                    <span className="lg-knob" />
                  </span>
                </label>
              </>
            )}

            {category === 'summary-model' && (
              <>
                {(cfg.llm_backend ?? 'ollama') === 'ollama' ? (
                  <>
                    <OllamaModelManager
                      api={api}
                      active={(cfg.ollama_model as string) ?? ''}
                      onSelect={(name) => set('ollama_model', name)}
                    />
                    {field('Ollama host', 'ollama_host')}
                  </>
                ) : (
                  <>
                    <LlmModelManager
                      api={api}
                      active={(cfg.llm_model_id as string) ?? ''}
                      onSelect={(id) => set('llm_model_id', id)}
                    />

                    {/* The window sets the longest meeting a summary can cover. The minutes are
                        measured token counts at 120 words/min on the qwen2.5 tokenizer (see
                        docs/model-stack-review-2026-12-08.md §3); a fast speaker gets roughly a
                        quarter less. The *wait* is not measured — the backend scales its request
                        timeout with the window on the assumption it grows in step. */}
                    <div className="flex flex-col gap-1.5">
                      <span className="lg-footnote">Context window</span>
                      <span className="lg-footnote" style={{ color: 'var(--lg-label-tertiary)' }}>
                        The longest meeting a summary can cover, at an average talking pace. A
                        larger window uses more memory, and the summary takes longer to write.
                      </span>
                      <div className="lg-segmented self-start" role="tablist">
                        {([
                          { label: '8K · ~20 min', value: 8192 },
                          { label: '16K · ~45 min', value: 16384 },
                          { label: '24K · ~70 min', value: 24576 }
                        ] as { label: string; value: number }[]).map(({ label, value }) => (
                          <button
                            key={value}
                            type="button"
                            aria-selected={((cfg.llm_ctx_size as number) ?? 8192) === value}
                            onClick={() => set('llm_ctx_size', value)}
                          >
                            {label}
                          </button>
                        ))}
                      </div>
                    </div>
                  </>
                )}

                <div className="flex flex-col gap-1.5">
                  <span className="lg-footnote">Summary &amp; chat language</span>
                  <span className="lg-footnote" style={{ color: 'var(--lg-label-tertiary)' }}>
                    Pin the output language, or match the transcript.
                  </span>
                  <div className="lg-segmented self-start" role="tablist">
                    {([
                      { label: 'Auto', value: null },
                      { label: 'Polish', value: 'pl' },
                      { label: 'English', value: 'en' }
                    ] as { label: string; value: string | null }[]).map(({ label, value }) => (
                      <button
                        key={label}
                        type="button"
                        aria-selected={(cfg.summary_language ?? null) === value}
                        onClick={() => set('summary_language', value)}
                      >
                        {label}
                      </button>
                    ))}
                  </div>
                </div>

                <label className="flex items-center justify-between gap-3">
                  <span className="flex flex-col">
                    <span className="lg-body">Recommended actions</span>
                    <span className="lg-footnote" style={{ color: 'var(--lg-label-tertiary)' }}>
                      {isWindows
                        ? 'Include recommended actions in manual summaries. Automatic summaries on Windows always include them.'
                        : 'Draft email, owner/due tasks, decisions to confirm.'}
                    </span>
                  </span>
                  <span className="lg-switch">
                    <input
                      type="checkbox"
                      checked={Boolean(cfg.recommend_actions)}
                      onChange={(e) => set('recommend_actions', e.target.checked)}
                    />
                    <span className="lg-track" />
                    <span className="lg-knob" />
                  </span>
                </label>
              </>
            )}

            {category === 'ai-summaries' && (
              <label className="flex items-center justify-between gap-3">
                <span className="flex flex-col">
                  <span className="lg-body">Summarize after transcription</span>
                  <span className="lg-footnote" style={{ color: 'var(--lg-label-tertiary)' }}>
                    Create a summary when the transcript is ready. When off, select Summarize to start.
                  </span>
                </span>
                <span className="lg-switch">
                  <input
                    type="checkbox"
                    checked={Boolean(cfg.auto_summarize)}
                    onChange={(e) => set('auto_summarize', e.target.checked)}
                  />
                  <span className="lg-track" />
                  <span className="lg-knob" />
                </span>
              </label>
            )}

            {category === 'ai-summaries' &&
              (meta ? (
                <>
                  <label className="flex flex-col gap-1.5">
                    <span className="lg-footnote">Summary template</span>
                    <span className="lg-footnote" style={{ color: 'var(--lg-label-tertiary)' }}>
                      Auto selects a template from each meeting transcript. Choose a specific template to use it for both manual and automatic summaries.
                    </span>
                    <select
                      value={template}
                      onChange={(e) => {
                        set('meeting_template', e.target.value)
                        set('report_sections', {}) // new template → its own defaults (drop prior overrides)
                      }}
                      className="lg-input self-start"
                    >
                      <option value="auto">{TEMPLATE_LABELS.auto}</option>
                      {meta.templates.map((t) => (
                        <option key={t.id} value={t.id}>
                          {TEMPLATE_LABELS[t.id] ?? t.id}
                        </option>
                      ))}
                    </select>
                  </label>

                  <div className="flex flex-col gap-1.5">
                    <span className="lg-footnote">Summary length</span>
                    <div className="lg-segmented self-start" role="tablist">
                      {([
                        { label: 'Shorter', value: 'short' },
                        { label: 'Auto', value: 'auto' },
                        { label: 'Longer', value: 'long' }
                      ] as { label: string; value: string }[]).map(({ label, value }) => (
                        <button
                          key={value}
                          type="button"
                          aria-selected={(cfg.summary_length ?? 'auto') === value}
                          onClick={() => set('summary_length', value)}
                        >
                          {label}
                        </button>
                      ))}
                    </div>
                  </div>

                  <div className="flex flex-col gap-2">
                    <span className="lg-footnote">Sections</span>
                    {meta.sections.map((s) => {
                      const locked = s.always_on
                      const disabled = locked || !s.available
                      return (
                        <label key={s.id} className="flex items-center justify-between gap-3">
                          <span className="flex flex-col">
                            <span
                              className="lg-body"
                              style={disabled && !locked ? { color: 'var(--lg-label-tertiary)' } : undefined}
                            >
                              {sectionLabel(s.id)}
                            </span>
                            {locked && (
                              <span className="lg-footnote" style={{ color: 'var(--lg-label-tertiary)' }}>
                                Always included
                              </span>
                            )}
                            {!locked && !s.available && (
                              <span className="lg-footnote" style={{ color: 'var(--lg-label-tertiary)' }}>
                                Needs a stronger summary model
                              </span>
                            )}
                          </span>
                          <span className="lg-switch">
                            <input
                              type="checkbox"
                              checked={sectionOn(s)}
                              disabled={disabled}
                              onChange={(e) => toggleSection(s.id, e.target.checked)}
                            />
                            <span className="lg-track" />
                            <span className="lg-knob" />
                          </span>
                        </label>
                      )
                    })}
                  </div>
                </>
              ) : (
                <span className="lg-footnote">Loading…</span>
              ))}

            {category === 'export' && (
              <>
                {field('Obsidian vault path', 'obsidian_vault_path', '/path/to/vault')}
                {field('Obsidian subfolder', 'obsidian_subfolder', 'AuraFlow')}
                {field('Webhook URL (optional)', 'webhook_url')}

                <label className="flex items-center justify-between gap-3">
                  <span className="lg-body">Auto-export summary to Obsidian</span>
                  <span className="lg-switch">
                    <input
                      type="checkbox"
                      checked={Boolean(cfg.auto_export)}
                      onChange={(e) => set('auto_export', e.target.checked)}
                    />
                    <span className="lg-track" />
                    <span className="lg-knob" />
                  </span>
                </label>
              </>
            )}

            {category === 'privacy' && (
              <>
                <span className="lg-footnote" style={{ color: 'var(--lg-label-tertiary)' }}>
                  A consent record is written for every recording (RODO audit trail).
                </span>

                {consentLog.length === 0 ? (
                  <span className="lg-footnote" style={{ color: 'var(--lg-label-tertiary)' }}>
                    No consent records yet.
                  </span>
                ) : (
                  <ul className="lg-list flex flex-col gap-1">
                    {consentLog.map((e, i) => (
                      <li key={i} className="lg-list-item">
                        <span>Meeting #{e.meeting_id}</span>
                        <span className="lg-trailing">
                          {new Date(e.ts).toLocaleString()} {e.acknowledged ? '✓' : ''}
                        </span>
                      </li>
                    ))}
                  </ul>
                )}

                <button onClick={exportConsentLog} className="lg-btn lg-btn--tinted self-start">
                  Export log
                </button>
              </>
            )}

            {category === 'diagnostics' && (
              <>
                <span className="lg-footnote" style={{ color: 'var(--lg-label-tertiary)' }}>
                  A report contains only log lines and app/system info — never your audio or
                  transcript. The buttons below enable once an error has happened this session.
                </span>
                <div className="flex items-center gap-3">
                  <button
                    onClick={emailReport}
                    disabled={!diag?.has_error}
                    className="lg-btn lg-btn--tinted"
                  >
                    Email report
                  </button>
                  <button
                    onClick={saveReport}
                    disabled={!diag?.has_error}
                    className="lg-btn lg-btn--plain"
                  >
                    Save report (.txt)
                  </button>
                </div>
              </>
            )}
          </div>
        </div>
      </div>

      {category !== 'appearance' && <div className="flex items-center gap-3 border-t border-[var(--lg-separator)] px-6 py-4">
        <button onClick={save} disabled={saving} className="lg-btn lg-btn--filled h-10">
          {saving ? 'Saving…' : 'Save'}
        </button>
        {msg && <span className="lg-footnote">{msg}</span>}
      </div>}
      </div>
      </div>
    </div>
  )
}
