/** Float32 [-1, 1] → int16 using the asymmetric full-range mapping.
 *  This formula is mirrored verbatim inside the AudioWorklet in `worklet.ts`
 *  (the worklet runs in a separate context and cannot import this module). */
export function floatToInt16(sample: number): number {
  const s = Math.max(-1, Math.min(1, sample))
  return s < 0 ? s * 0x8000 : s * 0x7fff
}

/** Convert a Float32 PCM buffer to int16 PCM of the same length. */
export function floatBufferToInt16(input: Float32Array): Int16Array {
  const out = new Int16Array(input.length)
  for (let i = 0; i < input.length; i++) out[i] = floatToInt16(input[i])
  return out
}
