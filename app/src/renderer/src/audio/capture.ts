import { workletUrl } from './worklet'

/** Ask the server-facing socket to close and wait for its close handshake. The timeout keeps a
 * broken socket from trapping the recording screen forever, while still giving the backend stop
 * path time to persist the final segment and enqueue post-stop processing. */
export function closeWebSocket(ws: WebSocket, timeoutMs = 5000): Promise<void> {
  if (ws.readyState === 3) return Promise.resolve()
  return new Promise((resolve) => {
    let settled = false
    const finish = (): void => {
      if (settled) return
      settled = true
      clearTimeout(timer)
      ws.removeEventListener('close', finish)
      resolve()
    }
    const timer = setTimeout(finish, timeoutMs)
    ws.addEventListener('close', finish, { once: true })
    try {
      ws.close()
    } catch {
      finish()
    }
  })
}

export interface CaptureResult {
  is_partial?: boolean
  data?: { text: string }
  time?: number
  error?: string
  // Silence Guard control frames (server → client), discriminated by `type`. A control frame
  // carries none of the transcription fields above.
  type?: 'silence_state' | 'auto_stop'
  state?: 'active' | 'paused' | 'veto'
  veto_seconds?: number
  empty?: boolean
}

/** Captures audio at 16 kHz mono int16 and streams PCM to the backend WS, relaying results.
 *  Default source is 'mic' — that path (single getUserMedia → analyser tap + worklet → muted
 *  sink → destination) is unchanged from before 'system'/'both' existed. 'system'/'both' add a
 *  getDisplayMedia(audio) stream (loopback on both Windows and macOS 14.2+; see
 *  docs/plans/features-system-audio.md) whose audio is summed into the same worklet node — no
 *  worklet/pcm changes needed. */
export class AudioCapture {
  private ctx?: AudioContext
  private streams: MediaStream[] = []
  private node?: AudioWorkletNode
  private ws?: WebSocket
  private analyser?: AnalyserNode
  private levelBuf?: Uint8Array<ArrayBuffer>

  async start(
    wsUrl: string,
    onResult: (r: CaptureResult) => void,
    opts?: { deviceId?: string; source?: 'mic' | 'system' | 'both' }
  ): Promise<void> {
    try {
      await this.begin(wsUrl, onResult, opts)
    } catch (e) {
      // A failed start releases whatever it already acquired — the socket is open before any
      // audio is requested, so a refused mic or missing system audio would otherwise leave a
      // live backend session (and possibly a held mic) behind for a meeting the caller is
      // about to delete. stop() tolerates the partial state.
      await this.stop()
      throw e
    }
  }

  /** The far-end (loopback) stream, or undefined when there is none. Two ways this comes back
   *  empty-handed — the user dismisses the permission (getDisplayMedia rejects), or the platform
   *  hands back a stream with no audio track (macOS below 14.2, the tap unavailable) — and they
   *  mean the same thing to the caller: there is no system audio to record. */
  private async acquireSystemAudio(): Promise<MediaStream | undefined> {
    let sys: MediaStream
    try {
      sys = await navigator.mediaDevices.getDisplayMedia({ audio: true, video: true })
    } catch (e) {
      console.warn('system audio not permitted', e)
      return undefined
    }
    sys.getVideoTracks().forEach((t) => t.stop()) // only wanted the audio track
    if (sys.getAudioTracks().length > 0) return sys
    sys.getTracks().forEach((t) => t.stop())
    return undefined
  }

  private async begin(
    wsUrl: string,
    onResult: (r: CaptureResult) => void,
    opts?: { deviceId?: string; source?: 'mic' | 'system' | 'both' }
  ): Promise<void> {
    const source = opts?.source ?? 'mic'
    this.ws = new WebSocket(wsUrl)
    this.ws.binaryType = 'arraybuffer'
    this.ws.onmessage = (e) => {
      try {
        onResult(JSON.parse(e.data as string))
      } catch {
        /* ignore non-JSON frames */
      }
    }
    await new Promise<void>((resolve, reject) => {
      if (!this.ws) return reject(new Error('no socket'))
      this.ws.onopen = () => resolve()
      this.ws.onerror = () => reject(new Error('could not connect to transcription socket'))
    })

    const baseAudioConstraints = {
      echoCancellation: false,
      noiseSuppression: false,
      autoGainControl: false
    }
    if (source === 'mic' || source === 'both') {
      const deviceId = opts?.deviceId
      let mic: MediaStream
      try {
        mic = await navigator.mediaDevices.getUserMedia({
          audio: deviceId ? { ...baseAudioConstraints, deviceId: { exact: deviceId } } : baseAudioConstraints
        })
      } catch (e) {
        if (!deviceId) throw e
        // The saved device may have been unplugged since it was selected — fall back to
        // whatever the OS considers the default input rather than failing the recording.
        mic = await navigator.mediaDevices.getUserMedia({ audio: baseAudioConstraints })
      }
      this.streams.push(mic)
    }
    if (source === 'system' || source === 'both') {
      // Loopback on Windows and macOS alike (see setDisplayMediaRequestHandler in main). With no
      // far-end audio the response depends on whether the mic can carry the recording alone.
      // Recording silence and calling it success is the one outcome this must not produce.
      const sys = await this.acquireSystemAudio()
      if (sys) {
        this.streams.push(sys)
      } else if (source === 'system') {
        throw new Error('System audio is unavailable (permission refused or unsupported here) — nothing would be recorded.')
      } else {
        // 'both': the mic is already captured, so keep recording and say what was lost.
        onResult({ error: 'System audio unavailable — recording the microphone only.' })
      }
    }

    const ctx = new AudioContext({ sampleRate: 16000 })
    this.ctx = ctx
    await ctx.audioWorklet.addModule(workletUrl())

    const sources = this.streams.map((s) => ctx.createMediaStreamSource(s))

    // Passive level tap: a parallel branch off the first source (the mic, when present) for the
    // live waveform. It never connects onward, so it can't affect the PCM the worklet streams to
    // the backend.
    this.analyser = ctx.createAnalyser()
    this.analyser.fftSize = 256
    this.levelBuf = new Uint8Array(this.analyser.fftSize)
    sources[0]?.connect(this.analyser)

    const node = new AudioWorkletNode(ctx, 'auraflow-pcm')
    this.node = node
    node.port.onmessage = (e) => {
      if (this.ws?.readyState === WebSocket.OPEN) this.ws.send(e.data as ArrayBuffer)
    }
    // Muted sink keeps the (pull-based) audio graph running without echoing to speakers.
    const sink = ctx.createGain()
    sink.gain.value = 0
    // Web Audio sums every source connected to the same node, so mic + system audio merge into
    // the one mono int16 stream the worklet emits.
    sources.forEach((src) => src.connect(node))
    node.connect(sink)
    sink.connect(ctx.destination)
  }

  /** Send a JSON control frame to the backend (e.g. Silence Guard's {keep:true}). No-op if the
   *  socket isn't open. Text frames are distinct from the binary PCM the worklet streams. */
  sendControl(msg: unknown): void {
    if (this.ws?.readyState === WebSocket.OPEN) this.ws.send(JSON.stringify(msg))
  }

  /** Current mic loudness as 0..1 (RMS of the time-domain signal); 0 when not capturing. */
  level(): number {
    if (!this.analyser || !this.levelBuf) return 0
    this.analyser.getByteTimeDomainData(this.levelBuf)
    let sum = 0
    for (let i = 0; i < this.levelBuf.length; i++) {
      const v = (this.levelBuf[i] - 128) / 128
      sum += v * v
    }
    // RMS of typical speech sits near ~0.05–0.2; scale so normal talking fills the meter.
    return Math.min(1, Math.sqrt(sum / this.levelBuf.length) * 3.4)
  }

  async stop(): Promise<void> {
    this.node?.disconnect()
    this.analyser?.disconnect()
    this.streams.forEach((s) => s.getTracks().forEach((t) => t.stop()))
    this.streams = []
    await this.ctx?.close().catch(() => {})
    const ws = this.ws
    if (ws) await closeWebSocket(ws)
    this.node = undefined
    this.analyser = undefined
    this.levelBuf = undefined
    this.ctx = undefined
    this.ws = undefined
  }
}
