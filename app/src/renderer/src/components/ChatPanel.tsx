import { useEffect, useRef, useState } from 'react'
import type { ApiClient, ChatMessage } from '../api/client'
import { Send } from './icons'

/**
 * Grounded Q&A about one meeting. Rendered as an inspector tab beside the transcript —
 * no card chrome of its own, and the composer stays pinned while the thread scrolls.
 */
export default function ChatPanel({ api, meetingId }: { api: ApiClient; meetingId: number }): React.JSX.Element {
  const [messages, setMessages] = useState<ChatMessage[]>([])
  const [input, setInput] = useState('')
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState<string | null>(null)

  const scrollRef = useRef<HTMLDivElement>(null)

  useEffect(() => {
    setMessages([])
    void api.getChat(meetingId).then(setMessages).catch(() => {})
  }, [api, meetingId])

  // Keep the newest message in view as the conversation (context) grows.
  useEffect(() => {
    const el = scrollRef.current
    if (el) el.scrollTop = el.scrollHeight
  }, [messages, busy])

  async function send(): Promise<void> {
    const q = input.trim()
    if (!q || busy) return
    setInput('')
    setError(null)
    setBusy(true)
    setMessages((m) => [...m, { role: 'user', content: q }])
    try {
      const res = await api.sendChat(meetingId, q)
      setMessages((m) => [...m, { role: 'assistant', content: res.answer }])
    } catch (e) {
      setError(String(e))
    } finally {
      setBusy(false)
    }
  }

  return (
    <div className="flex h-full min-h-0 flex-col">
      <div ref={scrollRef} className="flex min-h-0 flex-1 flex-col gap-2.5 overflow-y-auto p-4">
        {messages.length === 0 && !busy && (
          <p className="lg-footnote" style={{ color: 'var(--lg-label-tertiary)' }}>
            Ask anything about this meeting — answers are grounded in the transcript.
          </p>
        )}
        {messages.map((m, i) => (
          <div key={i} className={m.role === 'user' ? 'text-right' : 'text-left'}>
            <span
              className="inline-block max-w-[88%] rounded-[var(--lg-radius-md)] px-3 py-2 text-left text-[15px] leading-5"
              style={
                m.role === 'user'
                  ? { background: 'var(--aura-accent-fill)', color: 'var(--lg-on-accent)' }
                  : { background: 'var(--lg-fill)', color: 'var(--lg-label)', border: '1px solid var(--lg-glass-edge)' }
              }
            >
              {m.content}
            </span>
          </div>
        ))}
        {busy && <p className="lg-footnote">thinking…</p>}
      </div>

      {error && (
        <p className="lg-footnote shrink-0 px-4 pb-2" style={{ color: 'var(--lg-red)' }}>
          {error}
        </p>
      )}

      <div className="flex shrink-0 items-center gap-2 border-t border-[var(--lg-separator)] p-3">
        <input
          value={input}
          onChange={(e) => setInput(e.target.value)}
          onKeyDown={(e) => {
            if (e.key === 'Enter') void send()
          }}
          placeholder="Ask about this meeting"
          className="lg-input h-9 flex-1 text-[14px]"
        />
        <button
          onClick={send}
          disabled={busy}
          aria-label="Send"
          title="Send"
          className="lg-btn lg-btn--filled h-9 w-9 shrink-0 p-0"
        >
          <Send className="h-4 w-4 shrink-0" />
        </button>
      </div>
    </div>
  )
}
