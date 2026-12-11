import { contextBridge, ipcRenderer } from 'electron'

const api = {
  /** Base URL of the local AuraFlow backend (e.g. http://127.0.0.1:PORT), or null if it failed to start. */
  getBackendUrl: (): Promise<string | null> => ipcRenderer.invoke('backend:url'),
  /** Open the OS mail client with a prefilled bug report (body capped to ~1500 chars). */
  reportMailto: (payload: { subject: string; body: string }): Promise<void> =>
    ipcRenderer.invoke('report:mailto', payload),
  /** Save the full bug-report text to a .txt file the user picks; null if cancelled. */
  reportSaveTxt: (payload: { defaultName: string; content: string }): Promise<string | null> =>
    ipcRenderer.invoke('report:saveTxt', payload),
  /** Open the OS mail client with a prefilled meeting summary (body capped for the mailto URL limit). */
  summaryMailto: (payload: { subject: string; body: string }): Promise<void> =>
    ipcRenderer.invoke('summary:mailto', payload),
  /** Write plain text (+ optional rich HTML) to the OS clipboard via the main process — the
   * renderer's navigator.clipboard is blocked by the media-only session permission handler. */
  clipboardWrite: (payload: { text: string; html?: string }): Promise<void> =>
    ipcRenderer.invoke('clipboard:write', payload),
  /** OS the client is running on (e.g. 'darwin', 'win32') — gates Windows-only UI like system-audio capture. */
  platform: process.platform
}

contextBridge.exposeInMainWorld('auraflow', api)

export type AuraflowApi = typeof api
