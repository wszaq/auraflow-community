import { useEffect, useMemo, useRef, useState } from 'react'
import type { Meeting } from '../api/client'
import type { Command } from '../commands'
import { matches } from '../commands'
import { rowTimestamp } from '../meetings'
import { Search } from './icons'

/**
 * ⌘K palette — one keyboard route to every meeting and every action.
 *
 * Commands and meetings share a single ranked list so the arrow keys never have to
 * cross a section boundary; the headings are labels over that list, not separate ones.
 */
export default function CommandPalette({
  commands,
  meetings,
  onOpenMeeting,
  onClose
}: {
  commands: Command[]
  meetings: Meeting[]
  onOpenMeeting: (id: number) => void
  onClose: () => void
}): React.JSX.Element {
  const [query, setQuery] = useState('')
  const [cursor, setCursor] = useState(0)
  const listRef = useRef<HTMLDivElement>(null)

  const hits = useMemo(() => {
    const cmds = commands.filter((c) => !c.disabled && matches(query, c.label))
    const mtgs = meetings.filter((m) => matches(query, m.title || 'Untitled')).slice(0, 6)
    return { cmds, mtgs, total: cmds.length + mtgs.length }
  }, [commands, meetings, query])

  // A new query renumbers the list, so the old cursor would point at something else.
  useEffect(() => setCursor(0), [query])

  // Follow the cursor when arrowing past the fold.
  useEffect(() => {
    listRef.current?.querySelector('[data-active="true"]')?.scrollIntoView({ block: 'nearest' })
  }, [cursor])

  function runAt(i: number): void {
    if (i < hits.cmds.length) {
      hits.cmds[i].run()
    } else {
      const m = hits.mtgs[i - hits.cmds.length]
      if (m) onOpenMeeting(m.id)
    }
    onClose()
  }

  function onKeyDown(e: React.KeyboardEvent): void {
    // Escape is deliberately not handled here — App owns it, so that one keypress
    // dismisses exactly one layer. See the note on its keydown effect.
    if (e.key === 'ArrowDown') {
      e.preventDefault()
      setCursor((c) => (hits.total ? (c + 1) % hits.total : 0))
    } else if (e.key === 'ArrowUp') {
      e.preventDefault()
      setCursor((c) => (hits.total ? (c - 1 + hits.total) % hits.total : 0))
    } else if (e.key === 'Enter') {
      e.preventDefault()
      if (hits.total) runAt(cursor)
    }
  }

  const row = (i: number, key: string, body: React.JSX.Element): React.JSX.Element => (
    <div
      key={key}
      role="option"
      aria-selected={cursor === i}
      data-active={cursor === i}
      onMouseMove={() => setCursor(i)}
      onClick={() => runAt(i)}
      className="flex cursor-pointer items-center gap-3 rounded-[10px] px-3.5 py-2"
      style={cursor === i ? { background: 'var(--lg-fill-secondary)' } : undefined}
    >
      {body}
    </div>
  )

  return (
    <div className="fixed inset-0 z-50" onKeyDown={onKeyDown}>
      <div
        className="absolute inset-0"
        style={{ background: 'rgba(0,0,0,0.48)' }}
        onClick={onClose}
        aria-hidden
      />
      <div
        role="dialog"
        aria-modal
        aria-label="Command palette"
        className="lg-glass--thick absolute left-1/2 top-[110px] flex max-h-[460px] w-[600px] -translate-x-1/2 flex-col overflow-hidden rounded-[20px]"
      >
        <div className="flex h-[58px] shrink-0 items-center gap-3 border-b border-[var(--lg-separator)] px-[18px]">
          <Search className="h-[18px] w-[18px] shrink-0" style={{ color: 'var(--lg-label-tertiary)' }} />
          {/* `outline` is set inline to opt out of the global focus ring, which is
              unlayered and would otherwise win. That ring earns its keep everywhere else;
              here the input is the dialog's only focusable element and holds focus the
              whole time it is open, so the ring marks nothing and merely draws a box
              around a deliberately borderless field. */}
          <input
            autoFocus
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            placeholder="Search meetings or run a command"
            aria-label="Search meetings or run a command"
            className="min-w-0 flex-1 border-none bg-transparent text-[18px]"
            style={{ color: 'var(--lg-label)', outline: 'none' }}
          />
          <span className="aura-kbd shrink-0">esc</span>
        </div>

        <div ref={listRef} className="min-h-0 flex-1 overflow-y-auto p-2" role="listbox">
          {hits.total === 0 && (
            <p className="lg-footnote px-3.5 py-3" style={{ color: 'var(--lg-label-tertiary)' }}>
              Nothing matches “{query}”.
            </p>
          )}

          {hits.cmds.length > 0 && (
            <p className="lg-footnote px-3.5 pb-1 pt-2.5 uppercase tracking-wide">Actions</p>
          )}
          {hits.cmds.map((c, i) =>
            row(
              i,
              c.id,
              <>
                <span
                  className="h-[7px] w-[7px] shrink-0 rounded-full"
                  style={{ background: c.color }}
                  aria-hidden
                />
                <span className="lg-body min-w-0 flex-1 truncate">{c.label}</span>
                {c.hint && <span className="aura-kbd shrink-0">{c.hint}</span>}
              </>
            )
          )}

          {hits.mtgs.length > 0 && (
            <p className="lg-footnote px-3.5 pb-1 pt-3.5 uppercase tracking-wide">Meetings</p>
          )}
          {hits.mtgs.map((m, i) =>
            row(
              hits.cmds.length + i,
              `m${m.id}`,
              <>
                <span className="lg-body min-w-0 flex-1 truncate">{m.title || 'Untitled'}</span>
                <span
                  className="lg-footnote shrink-0 tabular-nums"
                  style={{ color: 'var(--lg-label-tertiary)' }}
                >
                  {rowTimestamp(m.started_at)}
                </span>
              </>
            )
          )}
        </div>
      </div>
    </div>
  )
}
