import {
  app,
  BrowserWindow,
  clipboard,
  desktopCapturer,
  dialog,
  ipcMain,
  nativeTheme,
  session,
  shell,
  systemPreferences
} from 'electron'
import { join } from 'path'
import { writeFile } from 'node:fs/promises'
import { startBackend, stopBackend, type BackendHandle } from './backend'

app.setName('AuraFlow Community')
app.setPath('userData', join(app.getPath('appData'), 'AuraFlow Community'))

let backend: BackendHandle | null = null
let mainWindow: BrowserWindow | null = null

function createWindow(): void {
  mainWindow = new BrowserWindow({
    width: 1040,
    height: 760,
    // Preferences uses a fixed-width sidebar (Settings.tsx) that needs a width floor to stay
    // usable. The height floor must fit the sidebar's 7 fixed categories without its own
    // scrollbar (independent of the content pane's scroll) — 760 is the validated default
    // height itself; anything lower measurably double-scrolls the sidebar.
    minWidth: 760,
    minHeight: 760,
    show: false,
    // Hidden-inset titlebar (Liquid Glass): traffic lights float over the renderer's
    // glass toolbar, which is the window's drag region. Nudge the lights to sit
    // vertically centred in the ~52px toolbar.
    titleBarStyle: 'hiddenInset',
    trafficLightPosition: { x: 19, y: 18 },
    // Match the Liquid Glass wallpaper base so there's no flash before the renderer
    // paints; pick the variant for the current system appearance.
    backgroundColor: nativeTheme.shouldUseDarkColors ? '#0A0B12' : '#F7F7F4',
    title: 'AuraFlow Community',
    webPreferences: {
      preload: join(__dirname, '../preload/index.js'),
      sandbox: false
    }
  })

  mainWindow.on('ready-to-show', () => mainWindow?.show())
  mainWindow.webContents.setWindowOpenHandler(({ url }) => {
    shell.openExternal(url)
    return { action: 'deny' }
  })

  if (process.env.ELECTRON_RENDERER_URL) {
    mainWindow.loadURL(process.env.ELECTRON_RENDERER_URL)
  } else {
    mainWindow.loadFile(join(__dirname, '../renderer/index.html'))
  }
}

app.whenReady().then(async () => {
  try {
    backend = await startBackend()
  } catch (err) {
    console.error('failed to start backend:', err)
  }
  ipcMain.handle('backend:url', () => backend?.baseUrl ?? null)

  // Bug-report actions (Settings → Diagnostics): OS-level "send" and "save" for the
  // client-built report text (backend log + client errors + env — never audio/transcript).
  ipcMain.handle('report:mailto', (_e, { subject, body }: { subject: string; body: string }) => {
    // Long logs blow past OS mailto URL limits; cap the body — the full log goes to the .txt fallback.
    const url = `mailto:?subject=${encodeURIComponent(subject)}&body=${encodeURIComponent(body.slice(0, 1500))}`
    shell.openExternal(url)
  })
  ipcMain.handle(
    'report:saveTxt',
    async (_e, { defaultName, content }: { defaultName: string; content: string }) => {
      if (!mainWindow) return null
      const { canceled, filePath } = await dialog.showSaveDialog(mainWindow, {
        defaultPath: defaultName,
        filters: [{ name: 'Text', extensions: ['txt'] }]
      })
      if (canceled || !filePath) return null
      await writeFile(filePath, content, 'utf8')
      return filePath
    }
  )

  // Summary "send via email" (summary panel): open the OS mail client with the summary prefilled.
  // Cap the body for the OS mailto URL limit; the summary's Copy button covers the full content.
  ipcMain.handle('summary:mailto', (_e, { subject, body }: { subject: string; body: string }) => {
    const url = `mailto:?subject=${encodeURIComponent(subject)}&body=${encodeURIComponent(body.slice(0, 1800))}`
    shell.openExternal(url)
  })

  // Copy actions (summary panel): write to the OS clipboard from the MAIN process. The renderer's
  // navigator.clipboard is denied by our media-only setPermissionRequestHandler above, so clipboard
  // writes must go through Electron's clipboard module here. `html` (when present) lets a paste into
  // Word/Outlook/Gmail keep formatting; `text` is the plain-text flavour for everything else.
  ipcMain.handle('clipboard:write', (_e, { text, html }: { text: string; html?: string }) => {
    clipboard.write(html ? { text, html } : { text })
  })

  // The renderer captures the mic via getUserMedia; Chromium routes that request through
  // the session's permission handler, which must grant "media" or it is denied. Electron 45
  // splits screen capture out of "media" into its own "display-capture" permission, so grant
  // that too — otherwise the next major silently breaks system-audio capture.
  session.defaultSession.setPermissionRequestHandler((_wc, permission, callback) => {
    callback(permission === 'media' || permission === 'display-capture')
  })

  // System/far-end audio (Settings → capture source = System/Both). Loopback is now asked for on
  // both desktop platforms: Chromium's own loopback on Windows, and on macOS Apple's CoreAudio
  // Tap API, which reached this same path in Electron 39 (electron/electron#49717) — NOT
  // ScreenCaptureKit, as the plans originally assumed. Needs macOS 14.2+ and the
  // NSAudioCaptureUsageDescription key that electron-builder.yml sets.
  //
  // No macOS-version gate on purpose: an older macOS simply yields a stream with no audio track,
  // and capture.ts already treats "no audio track" as the denial case rather than silently
  // recording nothing. Escape hatch if the tap ever misbehaves:
  //   app.commandLine.appendSwitch('disable-features', 'MacCatapLoopbackAudioForScreenShare')
  session.defaultSession.setDisplayMediaRequestHandler(async (_request, callback) => {
    // Always answer. Electron puts no timeout on this handler, so a rejected getSources() (or a
    // never-called callback) would leave the renderer's getDisplayMedia() pending forever and the
    // Record button stuck before its own error handling. No screen source — macOS without Screen
    // Recording permission — is answered as an explicit denial, which capture.ts already handles.
    let sources: Electron.DesktopCapturerSource[] = []
    try {
      sources = await desktopCapturer.getSources({ types: ['screen'] })
    } catch (e) {
      console.error('desktopCapturer.getSources failed', e)
    }
    if (!sources[0]) {
      // No streams = denial: Electron answers getDisplayMedia with INVALID_DISPLAY_CAPTURE_CONSTRAINTS
      // (electron_browser_context.cc) and, because video was requested, also throws a TypeError at
      // this call — that throw is the denial working, not a failure to handle.
      try {
        callback({})
      } catch {
        /* denied */
      }
      return
    }
    callback({ video: sources[0], audio: 'loopback' as const })
  })

  // macOS also gates the mic at the OS (TCC) layer; trigger the system prompt up front so the
  // first recording can capture audio. No-op if already granted or previously denied (in which
  // case the user must re-enable it in System Settings → Privacy & Security → Microphone).
  if (
    process.platform === 'darwin' &&
    systemPreferences.getMediaAccessStatus('microphone') !== 'granted'
  ) {
    void systemPreferences.askForMediaAccess('microphone')
  }

  createWindow()
  app.on('activate', () => {
    if (BrowserWindow.getAllWindows().length === 0) createWindow()
  })
})

// v1 is a single-window utility: closing the window quits the app (and the backend).
app.on('window-all-closed', () => app.quit())

// will-quit must actually wait for the backend (and any llama-server grandchild) to be gone
// before the process exits, so preventDefault + exit once cleanup resolves. app.exit() skips
// re-emitting before-quit/will-quit, so this doesn't re-enter itself.
app.on('will-quit', (event) => {
  if (!backend) return
  event.preventDefault()
  const handle = backend
  backend = null
  void stopBackend(handle).then(() => app.exit())
})

// Electron ignores termination signals by default; quit gracefully (and tear down the
// backend) so an editor stop / kill doesn't orphan the Python process.
for (const sig of ['SIGTERM', 'SIGINT'] as const) {
  process.on(sig, () => {
    void stopBackend(backend).then(() => {
      backend = null
      app.exit()
    })
  })
}
