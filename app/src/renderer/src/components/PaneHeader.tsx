import { PanelLeft } from './icons'

/**
 * The 52px chrome bar at the top of the content pane — also the window drag region
 * (hidden-inset titlebar). Each pane renders its own, because the trailing actions
 * belong to that pane's state.
 *
 * With the sidebar showing, the macOS traffic lights sit over the sidebar and this bar
 * needs no leading inset. With it hidden they land here instead, so the bar reclaims the
 * 80px clearance and shows the control that brings the sidebar back.
 */
export default function PaneHeader({
  sidebarOpen,
  onToggleSidebar,
  title,
  subtitle,
  children
}: {
  sidebarOpen: boolean
  onToggleSidebar: () => void
  title: string
  subtitle?: string
  children?: React.ReactNode
}): React.JSX.Element {
  return (
    <header
      className="app-drag lg-glass--chrome flex h-[52px] shrink-0 items-center gap-2 border-b border-[var(--lg-separator)] pr-3"
      style={{ paddingLeft: sidebarOpen ? 20 : 88 }}
    >
      {!sidebarOpen && (
        <button
          onClick={onToggleSidebar}
          title="Show sidebar"
          aria-label="Show sidebar"
          className="app-no-drag aura-iconbtn"
        >
          <PanelLeft className="h-[18px] w-[18px]" />
        </button>
      )}

      <div className="flex min-w-0 flex-1 items-baseline gap-2">
        <span className="lg-headline truncate">{title}</span>
        {subtitle && <span className="lg-footnote shrink-0">{subtitle}</span>}
      </div>

      {children && <div className="app-no-drag flex shrink-0 items-center gap-1.5">{children}</div>}
    </header>
  )
}
