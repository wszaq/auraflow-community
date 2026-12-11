// AudioWorklet processor source. Loaded via a Blob URL (robust across dev and packaged
// file:// builds). It downmixes to channel 0, clamps, and converts Float32 → int16 using
// the same formula as pcm.ts, posting ~100 ms int16 chunks as transferable ArrayBuffers.
const WORKLET_SOURCE = `
const BUFFER_SIZE = 1600; // 100 ms @ 16 kHz
class AuraflowPCMProcessor extends AudioWorkletProcessor {
  constructor() {
    super();
    this._buf = new Int16Array(BUFFER_SIZE);
    this._off = 0;
  }
  process(inputs) {
    const input = inputs[0] && inputs[0][0];
    if (!input) return true;
    for (let i = 0; i < input.length; i++) {
      const s = Math.max(-1, Math.min(1, input[i]));
      this._buf[this._off++] = s < 0 ? s * 0x8000 : s * 0x7fff;
      if (this._off >= BUFFER_SIZE) {
        this.port.postMessage(this._buf.buffer, [this._buf.buffer]);
        this._buf = new Int16Array(BUFFER_SIZE);
        this._off = 0;
      }
    }
    return true;
  }
}
registerProcessor('auraflow-pcm', AuraflowPCMProcessor);
`

let cachedUrl: string | null = null

export function workletUrl(): string {
  if (!cachedUrl) {
    cachedUrl = URL.createObjectURL(new Blob([WORKLET_SOURCE], { type: 'application/javascript' }))
  }
  return cachedUrl
}
