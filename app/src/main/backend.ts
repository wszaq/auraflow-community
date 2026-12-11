import { app } from 'electron'
import { execFile, spawn, type ChildProcess } from 'child_process'
import { createServer } from 'net'
import { existsSync } from 'fs'
import { delimiter, join } from 'path'

export interface BackendHandle {
  proc: ChildProcess
  baseUrl: string
  port: number
}

function findFreePort(): Promise<number> {
  return new Promise((resolve, reject) => {
    const srv = createServer()
    srv.on('error', reject)
    srv.listen(0, '127.0.0.1', () => {
      const { port } = srv.address() as { port: number }
      srv.close(() => resolve(port))
    })
  })
}

async function waitForHealth(baseUrl: string, timeoutMs = 45000): Promise<void> {
  const start = Date.now()
  while (Date.now() - start < timeoutMs) {
    try {
      const res = await fetch(`${baseUrl}/health`)
      if (res.ok) return
    } catch {
      /* not up yet */
    }
    await new Promise((r) => setTimeout(r, 500))
  }
  throw new Error('backend health check timed out')
}

function resolveBackendDir(): string {
  if (process.env.AURAFLOW_BACKEND_DIR) return process.env.AURAFLOW_BACKEND_DIR
  // Packaged: the backend (source + venv) is copied into Contents/Resources/backend.
  if (app.isPackaged) return join(process.resourcesPath, 'backend')
  // Dev: app.getAppPath() is the app/ project dir; the backend is its sibling.
  return join(app.getAppPath(), '..', 'backend')
}

function resolvePython(backendDir: string): string {
  if (process.env.AURAFLOW_BACKEND_PYTHON) return process.env.AURAFLOW_BACKEND_PYTHON
  // Packaged: run the relocatable standalone interpreter bundled in Resources/python-base
  // directly (NOT the venv's own python, whose paths point outside the bundle). Its deps are
  // made importable via PYTHONPATH in startBackend, so nothing outside the bundle is needed —
  // the app stays self-contained and relocatable.
  if (app.isPackaged) {
    return process.platform === 'win32'
      ? join(process.resourcesPath, 'python-base', 'python.exe')
      : join(process.resourcesPath, 'python-base', 'bin', 'python3.11')
  }
  return process.platform === 'win32'
    ? join(backendDir, '.venv', 'Scripts', 'python.exe')
    : join(backendDir, '.venv', 'bin', 'python')
}

function resolveSitePackages(backendDir: string): string {
  // Packaged Windows venv layout is `.venv/Lib/site-packages` (no `python3.11/` segment,
  // capital `Lib`); POSIX is `.venv/lib/python3.11/site-packages`.
  return process.platform === 'win32'
    ? join(backendDir, '.venv', 'Lib', 'site-packages')
    : join(backendDir, '.venv', 'lib', 'python3.11', 'site-packages')
}

export async function startBackend(): Promise<BackendHandle> {
  const backendDir = resolveBackendDir()
  const python = resolvePython(backendDir)
  if (!existsSync(python)) {
    throw new Error(
      `backend python not found at ${python} — set up the venv: ` +
        `uv venv --python 3.11 backend/.venv && uv pip install -r backend/requirements.txt`
    )
  }

  const port = await findFreePort()
  const baseUrl = `http://127.0.0.1:${port}`
  const env: NodeJS.ProcessEnv = { ...process.env }
  // Authoritative data location: Electron's per-user dir, in both dev and packaged runs (the
  // backend's own platform-default fallback in config.py is the belt to this suspenders).
  env.AURAFLOW_DATA_DIR = app.getPath('userData')
  if (app.isPackaged) {
    // The bundled interpreter ships only the stdlib; the backend's third-party deps live
    // in the copied venv's site-packages. Prepend them so torch/faster-whisper/sherpa/etc. import.
    const sitePackages = resolveSitePackages(backendDir)
    env.PYTHONPATH = [sitePackages, env.PYTHONPATH].filter(Boolean).join(delimiter)
    // The backend source ships INSIDE the signed app bundle, so letting CPython cache
    // bytecode next to it writes __pycache__/*.pyc into Contents/Resources/backend and
    // breaks the code signature — a validly-sealed bundle degrades to "a sealed resource
    // is missing or invalid". The seal breaks not on a predictable first launch but
    // whenever a code path with no cached bytecode is first exercised (2026-08-22:
    // exercising the job queue wrote auraflow/{,api/}__pycache__/jobs.cpython-311.pyc —
    // two files, enough to invalidate it), and a broken seal is what invites Gatekeeper to
    // quarantine the app.
    //
    // Sending the cache OUTSIDE the bundle fixes that without giving up caching. Python
    // mirrors the source tree under this prefix, so nothing is ever written to
    // Contents/Resources. The predecessor here was PYTHONDONTWRITEBYTECODE=1, which kept
    // the seal safe by disabling caching outright and cost ~1.3 s of import time on every
    // launch (measured 2026-08-26 on the installed build: 1.56-1.80 s with no usable cache
    // versus 0.29 s with one). Shipping the build machine's bytecode is not an alternative
    // — packaging rewrites source mtimes, so only 3 of 400 sampled .pyc still validated.
    //
    // Do NOT set PYTHONDONTWRITEBYTECODE alongside this: it wins, and the cache goes cold
    // again. Corollary for any signing step: verify the seal AFTER exercising the app.
    env.PYTHONPYCACHEPREFIX = join(app.getPath('userData'), 'pycache')
    if (process.platform === 'win32') {
      // Windows-only: llm/llama_server.py resolves this to spawn the bundled llama-server
      // binary (extraResources ships it to Resources/llama). Unset on other platforms/dev,
      // where it either doesn't apply (macOS uses Ollama) or the dev fallback path resolves it.
      env.AURAFLOW_LLAMA_SERVER = join(process.resourcesPath, 'llama', 'llama-server.exe')
    }
  }
  const proc = spawn(
    python,
    ['-m', 'uvicorn', 'auraflow.app:app', '--host', '127.0.0.1', '--port', String(port), '--app-dir', backendDir],
    { cwd: backendDir, env, stdio: ['ignore', 'pipe', 'pipe'] }
  )
  proc.stdout?.on('data', (d) => process.stdout.write(`[backend] ${d}`))
  proc.stderr?.on('data', (d) => process.stderr.write(`[backend] ${d}`))
  proc.on('exit', (code) => console.log(`[backend] exited with code ${code}`))

  await waitForHealth(baseUrl)
  console.log(`backend healthy on :${port}`)
  return { proc, baseUrl, port }
}

export function stopBackend(handle: BackendHandle | null): Promise<void> {
  if (!handle || handle.proc.killed) return Promise.resolve()
  const { proc } = handle

  return new Promise((resolve) => {
    let resolved = false
    const done = (): void => {
      if (resolved) return
      resolved = true
      resolve()
    }
    proc.once('exit', done)

    if (process.platform === 'win32') {
      // child.kill('SIGTERM') is a no-op for Windows console processes and, even when it did
      // work, wouldn't reach grandchildren (e.g. a spawned llama-server) — taskkill /T /F
      // kills the whole process tree in one shot.
      execFile('taskkill', ['/PID', String(proc.pid), '/T', '/F'], () => {
        /* the 'exit' listener (or the fallback timer below) resolves the promise */
      })
    } else {
      proc.kill('SIGTERM')
    }

    // Escalate/give up if the process doesn't exit promptly (e.g. wedged mid-transcription).
    const timer = setTimeout(() => {
      if (!proc.killed) proc.kill('SIGKILL')
      done()
    }, 3000)
    timer.unref()
  })
}
