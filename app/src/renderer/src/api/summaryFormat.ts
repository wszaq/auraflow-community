import type { Summary } from './client'
import { sectionLabel } from './client'

/** English copy for the summary formatter/exporter — mirrors the exact headings SummaryPanel
 * renders (and that `obsidian.py`'s export uses) so Email/Copy output reads identically to the
 * on-screen summary. */
const LABELS = {
  actionItems: 'Action items',
  recommended: 'Recommended actions',
  followupEmail: 'Follow-up email',
  tasks: 'Tasks',
  decisions: 'Decisions to confirm',
  subject: 'Meeting summary'
}

function esc(s: string): string {
  return s.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;')
}

function sectionEntries(summary: Summary): [string, string, string[]][] {
  return Object.entries(summary.sections ?? {})
    .filter(([, items]) => items.length > 0)
    .map(([id, items]) => [id, sectionLabel(id), items] as [string, string, string[]])
}

function taskLine(t: { owner: string | null; task: string; due: string | null }): string {
  return `${t.owner ? t.owner + ' — ' : ''}${t.task}${t.due ? ' (' + t.due + ')' : ''}`
}

export function summaryToPlainText(summary: Summary, title?: string): string {
  const blocks: string[] = []
  if (title?.trim()) blocks.push(title.trim())
  if (summary.summary?.trim()) blocks.push(summary.summary.trim())
  if (summary.action_items.length > 0)
    blocks.push(LABELS.actionItems + ':\n' + summary.action_items.map((a) => '- ' + a).join('\n'))
  for (const [id, heading, items] of sectionEntries(summary))
    blocks.push(heading + ':\n' + items.map((v) => '- ' + (id === 'quotes' ? `“${v}”` : v)).join('\n'))
  const ra = summary.recommended_actions
  if (ra && (ra.followup_email || ra.tasks.length > 0 || ra.decisions_to_confirm.length > 0)) {
    blocks.push(LABELS.recommended)
    if (ra.followup_email) blocks.push(LABELS.followupEmail + ':\n' + ra.followup_email)
    if (ra.tasks.length > 0)
      blocks.push(LABELS.tasks + ':\n' + ra.tasks.map((t) => '- ' + taskLine(t)).join('\n'))
    if (ra.decisions_to_confirm.length > 0)
      blocks.push(LABELS.decisions + ':\n' + ra.decisions_to_confirm.map((d) => '- ' + d).join('\n'))
  }
  return blocks.join('\n\n')
}

export function summaryToHtml(summary: Summary, title?: string): string {
  const out: string[] = []
  const p = (s: string): string => `<p>${esc(s).replace(/\n/g, '<br>')}</p>`
  const ul = (items: string[], italic = false): string =>
    '<ul>' + items.map((v) => `<li>${italic ? '<em>' + esc(v) + '</em>' : esc(v)}</li>`).join('') + '</ul>'
  if (title?.trim()) out.push(`<h1>${esc(title.trim())}</h1>`)
  if (summary.summary?.trim()) out.push(p(summary.summary.trim()))
  if (summary.action_items.length > 0)
    out.push(`<h2>${esc(LABELS.actionItems)}</h2>` + ul(summary.action_items))
  for (const [id, heading, items] of sectionEntries(summary))
    out.push(`<h2>${esc(heading)}</h2>` + ul(items, id === 'quotes'))
  const ra = summary.recommended_actions
  if (ra && (ra.followup_email || ra.tasks.length > 0 || ra.decisions_to_confirm.length > 0)) {
    out.push(`<h2>${esc(LABELS.recommended)}</h2>`)
    if (ra.followup_email) out.push(`<h3>${esc(LABELS.followupEmail)}</h3>` + p(ra.followup_email))
    if (ra.tasks.length > 0) out.push(`<h3>${esc(LABELS.tasks)}</h3>` + ul(ra.tasks.map(taskLine)))
    if (ra.decisions_to_confirm.length > 0)
      out.push(`<h3>${esc(LABELS.decisions)}</h3>` + ul(ra.decisions_to_confirm))
  }
  return `<div>${out.join('')}</div>`
}

export function summaryEmail(summary: Summary, title?: string): { subject: string; body: string } {
  const t = title?.trim()
  return { subject: t ? `${LABELS.subject}: ${t}` : LABELS.subject, body: summaryToPlainText(summary, title) }
}
