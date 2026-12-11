import { useCallback, useEffect, useState } from 'react'
import { ApiClient } from './api/client'
import type { Meeting } from './api/client'
import MeetingsList from './components/MeetingsList'
import RecordScreen from './components/RecordScreen'
import DetailScreen from './components/DetailScreen'
import Settings from './components/Settings'
import PaneHeader from './components/PaneHeader'
import CommandPalette from './components/CommandPalette'
import ErrorBoundary from './components/ErrorBoundary'
import type { Command } from './commands'
import { Gear, PanelLeft, Waveform } from './components/icons'
import { installClientErrorCapture } from './diagnostics'

installClientErrorCapture()

// ---------------------------------------------------------------------------
// Shell
// ---------------------------------------------------------------------------
// A persistent two-pane workspace: the meeting list never navigates away, and the
// content pane swaps between the open meeting, a recording in progress, and
// preferences. Panes render their own PaneHeader because the trailing actions
// belong to that pane's state.

type Pane = 'meeting' | 'record'

export default function App(): React.JSX.Element {
  const [api, setApi] = useState<ApiClient | null>(null)
  const [status, setStatus] = useState('connecting to backend…')
  const [pane, setPane] = useState<Pane>('meeting')
  const [prefsOpen, setPrefsOpen] = useState(false)
  const [focus, setFocus] = useState(false)
  const [selectedId, setSelectedId] = useState<number | null>(null)
  const [postStop, setPostStop] = useState(false)
  const [sidebarOpen, setSidebarOpen] = useState(true)
  const [paletteOpen, setPaletteOpen] = useState(false)
  const [paletteMeetings, setPaletteMeetings] = useState<Meeting[]>([])
  // Contributed by whichever pane is open — see `commands.ts`.
  const [paneCommands, setPaneCommands] = useState<Command[]>([])

  useEffect(() => {
    void (async () => {
      const base = await window.auraflow.getBackendUrl()
      if (!base) {
        setStatus('backend not running')
        return
      }
      try {
        const res = await fetch(`${base}/health`)
        const body = await res.json()
        setStatus(`${body.name} v${body.version}`)
        setApi(new ApiClient(base))
      } catch {
        setStatus('backend unreachable')
      }
    })()
  }, [])

  function openMeeting(id: number, fromStop = false): void {
    setSelectedId(id)
    setPostStop(fromStop)
    setPane('meeting')
  }

  // Focus is a way of reading one transcript, so it cannot outlive that context.
  const focusMode = focus && pane === 'meeting' && selectedId != null

  function toggleSidebar(): void {
    setSidebarOpen((open) => !open)
  }

  // The palette reads a fresh list each time it opens rather than mirroring the
  // sidebar's copy, so a meeting recorded in this session is always findable.
  useEffect(() => {
    if (!paletteOpen || !api) return
    void api.listMeetings().then(setPaletteMeetings).catch(() => {})
  }, [paletteOpen, api])

  // Global shortcuts. Every accelerator the palette advertises is handled here, so a
  // hint shown next to a command is always one that actually fires.
  useEffect(() => {
    function onKey(e: KeyboardEvent): void {
      // One Escape dismisses exactly one layer, topmost first. This is the only Escape
      // handler in the app on purpose: when the palette also closed itself, React flushed
      // that update synchronously mid-event, so this listener then saw no overlay and
      // exited focus mode too — one keypress collapsing two layers.
      if (e.key === 'Escape') {
        if (paletteOpen) setPaletteOpen(false)
        else if (prefsOpen) setPrefsOpen(false)
        else setFocus(false)
        return
      }
      if (!(e.metaKey || e.ctrlKey)) return
      const key = e.key.toLowerCase()
      if (key === 'k') {
        e.preventDefault()
        setPaletteOpen((open) => !open)
      } else if (key === 'f' && e.shiftKey) {
        e.preventDefault()
        setFocus((on) => !on)
      } else if (key === 'r' && !e.shiftKey) {
        e.preventDefault()
        setPane('record')
      } else if (key === ',') {
        e.preventDefault()
        setPrefsOpen(true)
      }
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [paletteOpen, prefsOpen])

  // Identity-stable so the open pane can register from an effect without looping.
  const registerCommands = useCallback((cmds: Command[]) => setPaneCommands(cmds), [])

  const commands: Command[] = [
    {
      id: 'record',
      label: 'New recording',
      hint: '⌘R',
      color: 'var(--lg-accent)',
      run: () => setPane('record')
    },
    ...paneCommands,
    {
      id: 'focus',
      label: focusMode ? 'Leave focus mode' : 'Focus mode',
      hint: '⇧⌘F',
      color: 'var(--lg-blue)',
      disabled: pane !== 'meeting' || selectedId == null,
      run: () => setFocus((on) => !on)
    },
    {
      id: 'preferences',
      label: 'Preferences',
      hint: '⌘,',
      color: 'var(--lg-gray)',
      run: () => setPrefsOpen(true)
    }
  ]

  const paneChrome = { sidebarOpen, onToggleSidebar: toggleSidebar }

  return (
    <div className="flex h-screen overflow-hidden">
      {/* Sidebar — permanent. Its top strip is the drag region that clears the
          macOS traffic lights, so the content pane needs no leading inset. */}
      {api && sidebarOpen && !focusMode && (
        <aside className="lg-glass--thick flex w-[280px] shrink-0 flex-col border-r border-[var(--lg-separator)]">
          <div className="app-drag flex h-[52px] shrink-0 items-center justify-end pr-2.5">
            <button
              onClick={toggleSidebar}
              title="Hide sidebar"
              aria-label="Hide sidebar"
              className="app-no-drag aura-iconbtn"
            >
              <PanelLeft className="h-[18px] w-[18px]" />
            </button>
          </div>

          <MeetingsList
            api={api}
            selectedId={selectedId}
            onOpen={(id) => openMeeting(id)}
            onRecord={() => setPane('record')}
            onOpenSettings={() => setPrefsOpen(true)}
          />

          <div className="flex h-11 shrink-0 items-center gap-2 border-t border-[var(--lg-separator)] pl-4 pr-2">
            <span
              className="inline-block h-1.5 w-1.5 shrink-0 rounded-full"
              style={{ background: 'var(--lg-green)' }}
              aria-hidden
            />
            <span className="lg-footnote min-w-0 flex-1 truncate">{status}</span>
            <button
              onClick={() => setPrefsOpen(true)}
              title="Preferences"
              aria-label="Preferences"
              className="aura-iconbtn"
            >
              <Gear className="h-[17px] w-[17px]" />
            </button>
          </div>
        </aside>
      )}

      {/* One bad API shape used to unmount the whole window. The boundary is keyed to the
          pane so navigating away clears it — the sidebar stays live behind a broken pane. */}
      <section className="flex min-w-0 flex-1 flex-col">
        <ErrorBoundary key={`${pane}:${selectedId ?? 'none'}`}>
        {!api ? (
          <>
            <PaneHeader {...paneChrome} title="AuraFlow" />
            <div className="flex flex-1 items-center justify-center px-6">
              <p className="lg-body" style={{ color: 'var(--lg-label-secondary)' }}>
                {status}
              </p>
            </div>
          </>
        ) : pane === 'record' ? (
          <RecordScreen
            {...paneChrome}
            api={api}
            onFinish={(id) => openMeeting(id, true)}
          />
        ) : selectedId != null ? (
          <DetailScreen
            {...paneChrome}
            api={api}
            meetingId={selectedId}
            postStop={postStop}
            onCommands={registerCommands}
            focus={focusMode}
            onExitFocus={() => setFocus(false)}
            onOpenPalette={() => setPaletteOpen(true)}
          />
        ) : (
          <>
            <PaneHeader {...paneChrome} title="AuraFlow" />
            <div className="flex flex-1 flex-col items-center justify-center gap-2.5 px-6 text-center">
              <Waveform className="h-7 w-7" style={{ color: 'var(--lg-label-tertiary)' }} />
              <p className="lg-footnote">Select a meeting, or start a new recording.</p>
            </div>
          </>
        )}
        </ErrorBoundary>
      </section>

      {api && prefsOpen && <Settings api={api} onClose={() => setPrefsOpen(false)} />}

      {api && paletteOpen && (
        <CommandPalette
          commands={commands}
          meetings={paletteMeetings}
          onOpenMeeting={(id) => openMeeting(id)}
          onClose={() => setPaletteOpen(false)}
        />
      )}
    </div>
  )
}
