// Tiny client-error collector feeding the Settings → Diagnostics bug-report text.
// Kept separate from api/client.ts: this is renderer-local state, not a backend call.

const clientErrors: string[] = []
let installed = false

export function installClientErrorCapture(): void {
  if (installed) return
  installed = true
  window.addEventListener('error', (e) => {
    clientErrors.push(`${new Date().toISOString()} ${e.message}`)
  })
  window.addEventListener('unhandledrejection', (e) => {
    clientErrors.push(`${new Date().toISOString()} unhandledrejection: ${String(e.reason)}`)
  })
}

/**
 * Records an error the window-level listeners above never see. React reports a render
 * crash to its error boundary only — no `error` event is dispatched — so without this
 * the one failure most worth reporting would be missing from the bug report.
 */
export function recordClientError(message: string): void {
  clientErrors.push(`${new Date().toISOString()} ${message}`)
}

export function getClientErrors(): string[] {
  return clientErrors
}
