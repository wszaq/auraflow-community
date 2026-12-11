import { useEffect, useRef, useState } from 'react'
import type { ApiClient, ModelsCatalog } from '../api/client'
import { AudioCapture, type CaptureResult } from '../audio/capture'
import { Mic, Stop } from './icons'
import PaneHeader from './PaneHeader'

const BAR_COUNT = 28 // live-waveform bars

function fmt(sec: number): string {
  const m = Math.floor(sec / 60)
  const s = sec % 60
  return `${m}:${String(s).padStart(2, '0')}`
}

export default function RecordScreen({
  api,
  onFinish,
  sidebarOpen,
  onToggleSidebar
}: {
  api: ApiClient
  onFinish: (meetingId: number) => void
  sidebarOpen: boolean
  onToggleSidebar: () => void
}): React.JSX.Element {
  const [status, setStatus] = useState<'idle' | 'starting' | 'recording' | 'stopping'>('idle')
  const [error, setError] = useState<string | null>(null)
  const [engine, setEngine] = useState('whisper')
  const [engines, setEngines] = useState<string[]>(['whisper'])
  const [elapsed, setElapsed] = useState(0)
  const [catalog, setCatalog] = useState<ModelsCatalog | null>(null)
  const [deviceId, setDeviceId] = useState<string | undefined>(undefined)
  const [showConsent, setShowConsent] = useState(false)
  const [silenceState, setSilenceState] = useState<'active' | 'paused' | 'veto' | null>(null)
  const [vetoSeconds, setVetoSeconds] = useState<number | null>(null)
  const captureRef = useRef<AudioCapture | null>(null)
  const meetingRef = useRef<number | null>(null)
  const recordRef = useRef<HTMLButtonElement>(null)
  const barRefs = useRef<(HTMLSpanElement | null)[]>([])
  const levelsRef = useRef<number[]>([])
  const recording = status === 'recording'

  // The active engine's selected model must be on disk before recording — otherwise the WS
  // connect would trigger a silent multi-GB download. Models not in the catalog don't gate.
  const activeGroup = catalog?.engines.find((e) => e.engine === engine)
  const selectedModel = activeGroup?.models.find((m) => m.id === activeGroup.selected)
  const modelReady = !selectedModel || selectedModel.downloaded

  useEffect(() => {
    void api
      .getEngines()
      .then((e) => {
        setEngines(e.available)
        setEngine(e.default)
      })
      .catch(() => {})
    void api.getModels().then(setCatalog).catch(() => {})
    void api
      .getConfig()
      .then((c) => setDeviceId((c.input_device_id as string) || undefined))
      .catch(() => {})
  }, [api])

  useEffect(() => {
    if (!recording) return
    const t = setInterval(() => setElapsed((e) => e + 1), 1000)
    return () => clearInterval(t)
  }, [recording])

  // Drive the orb glow + waveform from the live mic level (a passive analyser tap).
  // Writes styles directly each frame to avoid re-rendering 28 bars at 60fps.
  useEffect(() => {
    if (!recording) {
      recordRef.current?.style.setProperty('--aura-level', '0')
      barRefs.current.forEach((el) => el && (el.style.transform = 'scaleY(0.06)'))
      return
    }
    // Honour reduced-motion: the level meter is JS-driven (direct style writes), so the
    // CSS reduced-motion guard can't reach it — skip the loop and show a calm static meter.
    if (window.matchMedia('(prefers-reduced-motion: reduce)').matches) {
      recordRef.current?.style.setProperty('--aura-level', '0.1')
      barRefs.current.forEach((el) => el && (el.style.transform = 'scaleY(0.22)'))
      return
    }
    let raf = 0
    let smooth = 0
    const hist = levelsRef.current
    hist.length = 0
    const loop = (): void => {
      let lvl = 0
      try {
        lvl = captureRef.current?.level() ?? 0
      } catch {
        /* analyser detached mid-frame — skip, don't kill the loop */
      }
      smooth += (lvl - smooth) * 0.35 // ease toward the new level for a fluid feel
      recordRef.current?.style.setProperty('--aura-level', smooth.toFixed(3))
      hist.push(smooth)
      if (hist.length > BAR_COUNT) hist.shift()
      for (let i = 0; i < BAR_COUNT; i++) {
        const el = barRefs.current[i]
        if (!el) continue
        const v = hist[hist.length - BAR_COUNT + i] ?? 0
        el.style.transform = `scaleY(${Math.max(0.06, Math.min(1, v * 1.5))})`
      }
      raf = requestAnimationFrame(loop)
    }
    raf = requestAnimationFrame(loop)
    return () => cancelAnimationFrame(raf)
  }, [recording])

  // The record button's idle-state path: show the consent modal before any recording starts.
  function requestStart(): void {
    setShowConsent(true)
  }

  async function beginRecording(): Promise<void> {
    setError(null)
    // Own the button immediately. Opening the socket and the mic takes a moment — and on the
    // first recording of a run the backend is still loading the STT model — so without this the
    // UI sat on "Tap to start recording" the whole time and the click looked like it did nothing.
    setStatus('starting')
    setElapsed(0)
    setSilenceState(null)
    setVetoSeconds(null)
    try {
      const meeting = await api.createMeeting(engine)
      meetingRef.current = meeting.id
      try {
        await api.logConsent(meeting.id, true)
      } catch (e) {
        // The consent write is best-effort — a hiccup here shouldn't block recording.
        console.error('failed to log recording consent', e)
      }
      let source: 'mic' | 'system' | 'both' = 'mic'
      try {
        const cfg = await api.getConfig()
        if (cfg?.capture_source) source = cfg.capture_source as 'mic' | 'system' | 'both'
      } catch {
        /* fall back to mic-only if config can't be read */
      }
      const capture = new AudioCapture()
      captureRef.current = capture
      await capture.start(
        api.transcribeWsUrl(engine, meeting.id),
        (r: CaptureResult) => {
          if (r.type === 'silence_state') {
            setSilenceState(r.state ?? null)
            setVetoSeconds(r.state === 'veto' ? (r.veto_seconds ?? null) : null)
            return
          }
          if (r.type === 'auto_stop') {
            // Veto expired with no one keeping it alive. Finalize like a manual stop — unless the
            // room was empty (r.empty), in which case discard it (the backend deletes the meeting).
            void stop({ discard: r.empty === true })
            return
          }
          if (r.error) {
            setError(r.error)
          }
        },
        { deviceId, source }
      )
      setStatus('recording')
    } catch (e) {
      setError(String(e))
      setStatus('idle')
      captureRef.current = null // start() already released its socket and tracks
      // Clean up the just-created meeting so a failed start (e.g. mic denied)
      // doesn't litter history with an empty meeting.
      const dangling = meetingRef.current
      meetingRef.current = null
      if (dangling != null) void api.deleteMeeting(dangling).catch(() => {})
    }
  }

  // `discard` = an empty-room auto-stop: just release the mic and return to idle. Closing the
  // capture closes the WS, and the backend hard-deletes the junk meeting on its finalize path —
  // so we skip finishMeeting and don't navigate into a meeting that no longer exists.
  async function stop(opts?: { discard?: boolean }): Promise<void> {
    const discard = opts?.discard ?? false
    const meetingId = meetingRef.current
    setStatus('stopping')
    try {
      await captureRef.current?.stop()
      if (!discard && meetingId != null) await api.finishMeeting(meetingId)
    } catch (e) {
      setError(String(e))
    } finally {
      captureRef.current = null
      meetingRef.current = null
      setSilenceState(null)
      setVetoSeconds(null)
      setStatus('idle')
      if (!discard && meetingId != null) onFinish(meetingId)
    }
  }

  // "Keep recording" during the veto countdown: tell the backend to re-arm the guard, and clear
  // the countdown optimistically (the backend confirms with a silence_state 'active' frame too).
  function keepRecording(): void {
    captureRef.current?.sendControl({ keep: true })
    setSilenceState('active')
    setVetoSeconds(null)
  }

  return (
    <>
      <PaneHeader
        sidebarOpen={sidebarOpen}
        onToggleSidebar={onToggleSidebar}
        title="New recording"
        subtitle={status === 'recording' ? fmt(elapsed) : undefined}
      />
      <div className="aura-rise flex min-h-0 flex-1 flex-col gap-5 overflow-y-auto px-6 pb-10 pt-6">
      {/* Engine picker — quiet, top-right; locked while recording. */}
      <div className="flex items-center justify-end gap-2">
        <span className="lg-footnote">Engine</span>
        <div className="lg-segmented" role="tablist">
          {engines.map((en) => (
            <button
              key={en}
              aria-selected={engine === en}
              disabled={recording}
              onClick={() => setEngine(en)}
              className="capitalize disabled:opacity-40"
            >
              {en}
            </button>
          ))}
        </div>
      </div>

      {!modelReady && selectedModel && (
        <div className="lg-glass px-4 py-3">
          <span className="lg-footnote" style={{ color: 'var(--lg-orange)' }}>
            “{selectedModel.label}” isn’t downloaded yet. Open Preferences to download it before recording.
          </span>
        </div>
      )}

      {error && (
        <div className="lg-glass px-4 py-3">
          <span className="lg-footnote" style={{ color: 'var(--lg-red)' }}>{error}</span>
        </div>
      )}

      {/* Record stage — the live, level-reactive centrepiece. */}
      <div className="flex flex-col items-center gap-4 py-3">
        <button
          ref={recordRef}
          onClick={recording ? () => void stop() : requestStart}
          disabled={status === 'stopping' || status === 'starting' || (!recording && !modelReady)}
          aria-label={recording ? 'Stop recording' : 'Start recording'}
          className={`aura-record ${
            recording ? 'aura-record--rec' : status === 'idle' || status === 'starting' ? 'aura-record--idle' : ''
          }`}
        >
          <span className="aura-record__core">
            {status === 'stopping' || status === 'starting' ? (
              <span
                className="h-7 w-7 animate-spin rounded-full"
                style={{ border: '3px solid color-mix(in srgb, currentColor 40%, transparent)', borderTopColor: 'currentColor' }}
              />
            ) : recording ? (
              <Stop className="h-9 w-9" />
            ) : (
              <Mic className="h-9 w-9" />
            )}
          </span>
        </button>

        <div className="aura-wave" aria-hidden>
          {Array.from({ length: BAR_COUNT }).map((_, i) => (
            <span
              key={i}
              ref={(el) => {
                barRefs.current[i] = el
              }}
              className="aura-wave__bar"
            />
          ))}
        </div>

        {recording ? (
          silenceState === 'veto' ? (
            <div className="flex flex-col items-center gap-2">
              <span className="lg-headline" style={{ color: 'var(--lg-red)' }}>
                Auto-stopping in {vetoSeconds ?? 0}s — no speech detected
              </span>
              <button onClick={keepRecording} className="lg-btn lg-btn--filled">
                Keep recording
              </button>
            </div>
          ) : silenceState === 'paused' ? (
            <span
              className="lg-headline inline-flex items-center gap-2"
              style={{ color: 'var(--lg-orange)' }}
            >
              <span
                className="inline-block h-2 w-2 rounded-full"
                style={{ background: 'var(--lg-orange)' }}
              />
              <span className="font-mono">{fmt(elapsed)}</span>
              <span className="lg-footnote" style={{ color: 'var(--lg-orange)' }}>
                Paused — waiting for speech
              </span>
            </span>
          ) : (
            <span
              className="lg-headline inline-flex items-center gap-2 font-mono"
              style={{ color: 'var(--lg-red)' }}
            >
              <span
                className="inline-block h-2 w-2 animate-pulse rounded-full"
                style={{ background: 'var(--lg-red)' }}
              />
              {fmt(elapsed)}
            </span>
          )
        ) : status === 'stopping' ? (
          <span className="lg-footnote">Finishing…</span>
        ) : status === 'starting' ? (
          <span className="lg-footnote">Starting… the first recording after launch loads the model, which can take a minute.</span>
        ) : (
          <span className="lg-footnote">
            {modelReady ? 'Tap to start recording' : 'Download a model to record'}
          </span>
        )}
      </div>

      {showConsent && (
        <div
          className="fixed inset-0 z-50 flex items-center justify-center bg-black/50 p-4"
          role="dialog"
          aria-modal="true"
          aria-label="Recording consent"
        >
          <div className="lg-glass lg-card aura-rise flex max-w-sm flex-col gap-4">
            <h3 className="lg-headline">Recording consent</h3>
            <p className="lg-body" style={{ color: 'var(--lg-label-secondary)' }}>
              This meeting's audio will be recorded and processed locally on this device. By
              continuing, you confirm all participants have been informed and are aware the
              meeting is being recorded.
            </p>
            <div className="flex items-center justify-end gap-3">
              <button onClick={() => setShowConsent(false)} className="lg-btn lg-btn--plain">
                Cancel
              </button>
              <button
                onClick={() => {
                  setShowConsent(false)
                  void beginRecording()
                }}
                className="lg-btn lg-btn--filled"
              >
                Acknowledge &amp; start
              </button>
            </div>
          </div>
        </div>
      )}
    </div>
    </>
  )
}
