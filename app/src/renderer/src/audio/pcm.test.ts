import { describe, it, expect } from 'vitest'
import { floatToInt16, floatBufferToInt16 } from './pcm'

describe('pcm conversion', () => {
  it('maps zero and full-scale endpoints', () => {
    expect(floatToInt16(0)).toBe(0)
    expect(floatToInt16(1)).toBe(32767) // 1 * 0x7fff
    expect(floatToInt16(-1)).toBe(-32768) // -1 * 0x8000
  })

  it('clamps out-of-range samples', () => {
    expect(floatToInt16(2)).toBe(32767)
    expect(floatToInt16(-2)).toBe(-32768)
  })

  it('converts a Float32 buffer to an Int16Array of equal length', () => {
    const out = floatBufferToInt16(new Float32Array([0, 0.5, -0.5, 1, -1]))
    expect(out).toBeInstanceOf(Int16Array)
    expect(out.length).toBe(5)
    expect(out[0]).toBe(0)
    expect(out[1]).toBe(Math.trunc(0.5 * 0x7fff)) // 16383
    expect(out[3]).toBe(32767)
    expect(out[4]).toBe(-32768)
  })
})
