import { afterEach, describe, expect, it, vi } from 'vitest'
import { closeWebSocket } from './capture'

class FakeSocket {
  readyState = 1
  closeCalls = 0
  private closeListeners = new Set<() => void>()

  addEventListener(type: string, listener: EventListenerOrEventListenerObject): void {
    if (type === 'close') this.closeListeners.add(listener as () => void)
  }

  removeEventListener(type: string, listener: EventListenerOrEventListenerObject): void {
    if (type === 'close') this.closeListeners.delete(listener as () => void)
  }

  close(): void {
    this.closeCalls += 1
  }

  emitClose(): void {
    this.readyState = 3
    for (const listener of [...this.closeListeners]) listener()
  }
}

afterEach(() => vi.useRealTimers())

describe('AudioCapture WebSocket shutdown', () => {
  it('waits for the WebSocket close handshake', async () => {
    vi.useFakeTimers()
    const socket = new FakeSocket()
    let finished = false
    const closing = closeWebSocket(socket as unknown as WebSocket).then(() => {
      finished = true
    })

    expect(socket.closeCalls).toBe(1)
    await Promise.resolve()
    expect(finished).toBe(false)

    socket.emitClose()
    await closing
    expect(finished).toBe(true)
  })

  it('falls back after exactly five seconds when close never arrives', async () => {
    vi.useFakeTimers()
    const socket = new FakeSocket()
    let finished = false
    const closing = closeWebSocket(socket as unknown as WebSocket).then(() => {
      finished = true
    })

    await vi.advanceTimersByTimeAsync(4_999)
    expect(finished).toBe(false)
    await vi.advanceTimersByTimeAsync(1)
    await closing
    expect(finished).toBe(true)
  })
})
