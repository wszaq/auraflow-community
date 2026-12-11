/// <reference types="vite/client" />

declare global {
  interface Window {
    auraflow: {
      getBackendUrl: () => Promise<string | null>
      reportMailto: (payload: { subject: string; body: string }) => Promise<void>
      reportSaveTxt: (payload: { defaultName: string; content: string }) => Promise<string | null>
      summaryMailto: (payload: { subject: string; body: string }) => Promise<void>
      clipboardWrite: (payload: { text: string; html?: string }) => Promise<void>
      platform: string
    }
  }
}

export {}
