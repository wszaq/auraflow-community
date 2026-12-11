import { Component } from 'react'
import type { ErrorInfo, ReactNode } from 'react'
import { recordClientError } from '../diagnostics'

/**
 * Keeps one bad render from taking the window with it.
 *
 * Without this, a single unexpected API shape — a field the backend stopped sending, a
 * null where a list was assumed — throws during render and React unmounts the entire
 * tree, leaving a black window with no way back. Recording, transcription and the
 * backend itself are all unaffected by such a throw, so blanking the UI loses the user
 * far more than the one pane that actually broke.
 *
 * The error is reported through the same client-error capture that feeds the in-app
 * bug report, so a crash here still reaches Diagnostics.
 */
export default class ErrorBoundary extends Component<
  { children: ReactNode },
  { error: Error | null }
> {
  state: { error: Error | null } = { error: null }

  static getDerivedStateFromError(error: Error): { error: Error } {
    return { error }
  }

  componentDidCatch(error: Error, info: ErrorInfo): void {
    console.error('Renderer crashed:', error, info.componentStack)
    recordClientError(`renderer crash: ${error.message}${info.componentStack ?? ''}`)
  }

  render(): ReactNode {
    const { error } = this.state
    if (!error) return this.props.children

    return (
      <div className="flex h-screen flex-col items-center justify-center gap-4 px-8 text-center">
        <p className="lg-title3">Something in the interface broke.</p>
        <p className="lg-footnote max-w-[420px]" style={{ color: 'var(--lg-label-secondary)' }}>
          Your recordings and transcripts are safe — they live in the backend, which is
          still running. Pick another meeting from the sidebar, or reload the window.
        </p>
        <p
          className="lg-footnote max-w-[420px] break-words font-mono"
          style={{ color: 'var(--lg-label-tertiary)' }}
        >
          {error.message}
        </p>
        <button
          onClick={() => window.location.reload()}
          className="lg-btn lg-btn--filled h-9 text-[14px]"
        >
          Reload
        </button>
      </div>
    )
  }
}
