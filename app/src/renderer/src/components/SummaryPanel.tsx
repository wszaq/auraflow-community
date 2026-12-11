import { useState } from 'react'
import type { Summary } from '../api/client'
import { TEMPLATE_LABELS, sectionLabel } from '../api/client'
import { summaryToPlainText, summaryToHtml, summaryEmail } from '../api/summaryFormat'
import { Pencil, Check, Close, Send, Copy } from './icons'

/** Render of a meeting summary with inline editing (fix wording / action items). Summarizing
 * + vault-saving are driven from DetailScreen's top action bar; only the edit toggle lives here.
 * `onSave` persists the edit (parent calls the API and refreshes its summary state).
 * `onResummarize` generates a new report with the selected template.
 * `title` (the meeting title) seeds the email subject and the Copy/Email formatted output. */
export default function SummaryView({
  summary,
  onSave,
  onResummarize,
  resummarizeDisabled,
  title
}: {
  summary: Summary
  onSave: (summary: string, actionItems: string[]) => Promise<void>
  onResummarize?: (template: string) => void
  resummarizeDisabled?: boolean
  title?: string
}): React.JSX.Element {
  const [editing, setEditing] = useState(false)
  const [draftSummary, setDraftSummary] = useState('')
  // Action items edited as one-per-line text; blank lines are dropped on save.
  const [draftItems, setDraftItems] = useState('')
  const [saving, setSaving] = useState(false)
  const [copiedActions, setCopiedActions] = useState(false)
  const [copiedSummary, setCopiedSummary] = useState(false)
  const actions = summary.recommended_actions

  function emailSummary(): void {
    void window.auraflow.summaryMailto(summaryEmail(summary, title))
  }

  async function copySummary(): Promise<void> {
    // Write via the main process (Electron clipboard) — the renderer's navigator.clipboard is
    // blocked by the app's media-only permission handler. html keeps formatting on rich pastes;
    // text is the plain-text flavour.
    await window.auraflow.clipboardWrite({
      text: summaryToPlainText(summary, title),
      html: summaryToHtml(summary, title)
    })
    setCopiedSummary(true)
    setTimeout(() => setCopiedSummary(false), 1500)
  }

  function copyActions(): void {
    if (!actions) return
    const parts: string[] = []
    if (actions.followup_email) parts.push('Follow-up email:\n' + actions.followup_email)
    if (actions.tasks.length > 0)
      parts.push(
        'Tasks:\n' +
          actions.tasks
            .map((t) => `- ${t.owner ? t.owner + ' — ' : ''}${t.task}${t.due ? ' (' + t.due + ')' : ''}`)
            .join('\n')
      )
    if (actions.decisions_to_confirm.length > 0)
      parts.push('Decisions to confirm:\n' + actions.decisions_to_confirm.map((d) => '- ' + d).join('\n'))
    void window.auraflow.clipboardWrite({ text: parts.join('\n\n') }).then(() => {
      setCopiedActions(true)
      setTimeout(() => setCopiedActions(false), 1500)
    })
  }

  function start(): void {
    setDraftSummary(summary.summary)
    setDraftItems(summary.action_items.join('\n'))
    setEditing(true)
  }

  async function commit(): Promise<void> {
    setSaving(true)
    try {
      const items = draftItems
        .split('\n')
        .map((s) => s.trim())
        .filter(Boolean)
      await onSave(draftSummary.trim(), items)
      setEditing(false)
    } catch {
      /* parent surfaced the error; keep the editor open so the draft isn't lost */
    } finally {
      setSaving(false)
    }
  }

  return (
    <div>
      {/* No card chrome and no "Summary" heading — the inspector tab already names
          this view, so the pane opens straight onto the content. */}
      {!editing && (
        <div className="mb-3 flex items-center justify-end gap-1.5">
          <button
            onClick={emailSummary}
            title="Email this summary"
            className="lg-btn lg-btn--plain h-7 gap-1.5 px-2 text-[12px]"
          >
            <Send className="h-4 w-4" />
            Email
          </button>
          <button
            onClick={() => void copySummary()}
            title="Copy summary (with formatting)"
            className="lg-btn lg-btn--plain h-7 gap-1.5 px-2 text-[12px]"
          >
            <Copy className="h-4 w-4" />
            {copiedSummary ? 'Copied ✓' : 'Copy'}
          </button>
          <button onClick={start} title="Edit summary" className="aura-iconbtn">
            <Pencil className="h-4 w-4" />
          </button>
        </div>
      )}

      <div className="flex flex-col gap-3">
        {summary.template && (
          <div className="flex flex-wrap items-center gap-2">
            <span className="lg-footnote">
              Template{' '}
              <strong style={{ color: 'var(--lg-label)' }}>
                {TEMPLATE_LABELS[summary.template ?? ''] ?? summary.template}
              </strong>
            </span>
            {onResummarize && (
              <select
                aria-label="Generate with another template"
                value=""
                onChange={(e) => onResummarize(e.target.value)}
                disabled={resummarizeDisabled}
                className="lg-input h-7 px-2 text-[12px]"
              >
                <option value="" disabled>Generate with another template</option>
                {Object.entries(TEMPLATE_LABELS)
                  .filter(([id]) => id !== 'auto' && id !== summary.template)
                  .map(([id, label]) => <option key={id} value={id}>{label}</option>)}
              </select>
            )}
          </div>
        )}

        {summary.speakers?.length > 0 && (
          <p className="lg-footnote">
            Introduced themselves:{' '}
            <span style={{ color: 'var(--lg-label)' }}>{summary.speakers.join(', ')}</span>
          </p>
        )}

        {editing ? (
          <>
            <textarea
              autoFocus
              value={draftSummary}
              onChange={(e) => setDraftSummary(e.target.value)}
              rows={5}
              className="lg-input w-full resize-y text-[15px] leading-relaxed"
            />
            <div>
              <p className="lg-footnote mb-1">Action items (one per line)</p>
              <textarea
                value={draftItems}
                onChange={(e) => setDraftItems(e.target.value)}
                rows={4}
                placeholder="One action item per line"
                className="lg-input w-full resize-y text-[15px] leading-relaxed"
              />
            </div>
            <div className="flex items-center gap-1.5">
              <button
                onClick={() => void commit()}
                disabled={saving}
                className="lg-btn lg-btn--filled h-8 gap-1.5 px-3 text-[13px]"
              >
                <Check className="h-4 w-4" />
                {saving ? 'Saving…' : 'Save'}
              </button>
              <button
                onClick={() => setEditing(false)}
                disabled={saving}
                className="lg-btn lg-btn--glass h-8 gap-1.5 px-3 text-[13px]"
              >
                <Close className="h-4 w-4" />
                Cancel
              </button>
            </div>
          </>
        ) : (
          <>
            <p className="lg-body whitespace-pre-wrap leading-relaxed">{summary.summary}</p>
            {summary.action_items.length > 0 && (
              <div>
                <p className="lg-footnote mb-1">Action items</p>
                <ul className="lg-body list-inside list-disc space-y-1">
                  {summary.action_items.map((a, i) => (
                    <li key={i}>{a}</li>
                  ))}
                </ul>
              </div>
            )}
            {/* Structured sections (decisions/risks/participants/timeline/quotes) in catalog order,
             * non-empty only. quotes read as verbatim pulls, so they're italicized. */}
            {Object.entries(summary.sections ?? {})
              .filter(([, items]) => items.length > 0)
              .map(([id, items]) => (
                <div key={id}>
                  <p className="lg-footnote mb-1">{sectionLabel(id)}</p>
                  <ul className="lg-body list-inside list-disc space-y-1">
                    {items.map((v, i) => (
                      <li key={i} className={id === 'quotes' ? 'italic' : undefined}>
                        {id === 'quotes' ? `“${v}”` : v}
                      </li>
                    ))}
                  </ul>
                </div>
              ))}

            {actions &&
              (actions.followup_email || actions.tasks.length > 0 || actions.decisions_to_confirm.length > 0) && (
                <div className="flex flex-col gap-2 border-t border-[var(--lg-separator)] pt-3">
                  <div className="flex items-center justify-between gap-2">
                    <h4 className="lg-headline">Recommended actions</h4>
                    <button onClick={copyActions} className="lg-btn lg-btn--plain h-7 px-2 text-[12px]">
                      {copiedActions ? 'Copied ✓' : 'Copy'}
                    </button>
                  </div>
                  {actions.followup_email && (
                    <div>
                      <p className="lg-footnote mb-1">Follow-up email</p>
                      <p className="lg-body lg-glass whitespace-pre-wrap rounded-lg border border-[var(--lg-separator)] p-2.5 font-mono text-[13px] leading-relaxed">
                        {actions.followup_email}
                      </p>
                    </div>
                  )}
                  {actions.tasks.length > 0 && (
                    <div>
                      <p className="lg-footnote mb-1">Tasks</p>
                      <ul className="lg-body list-inside list-disc space-y-1">
                        {actions.tasks.map((t, i) => (
                          <li key={i}>
                            {t.owner ? `${t.owner} — ` : ''}
                            {t.task}
                            {t.due ? ` (${t.due})` : ''}
                          </li>
                        ))}
                      </ul>
                    </div>
                  )}
                  {actions.decisions_to_confirm.length > 0 && (
                    <div>
                      <p className="lg-footnote mb-1">Decisions to confirm</p>
                      <ul className="lg-body list-inside list-disc space-y-1">
                        {actions.decisions_to_confirm.map((d, i) => (
                          <li key={i}>{d}</li>
                        ))}
                      </ul>
                    </div>
                  )}
                </div>
              )}
          </>
        )}

        <p className="lg-footnote" style={{ color: 'var(--lg-label-tertiary)' }}>model: {summary.model}</p>
      </div>
    </div>
  )
}
