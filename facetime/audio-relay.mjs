// Keep receiving during track negotiation. Otherwise AudioStream's unbounded
// reader FIFO can leave a permanent audio backlog while video drops old frames.
export class AudioRelay {
  constructor(capture, onError, { now = () => performance.now(), maxBufferedMs = 10000 } = {}) {
    this.capture = capture;
    this.onError = onError;
    this.now = now;
    this.maxBufferedMs = maxBufferedMs;
    this.queue = [];
    this.bufferedMs = 0;
    this.ready = false;
    this.closed = false;
    this.heardContent = false;
    this.task = undefined;
    this.generation = 0;
    this.started = now();
    this.metrics = {
      trimmedStartupSilenceMs: 0,
      peakBufferedMs: 0,
      maxCaptureAgeMs: 0,
      publicationMs: null,
      capturedFrames: 0,
      startupPeak: 0,
    };
  }

  push(frame) {
    if (this.closed) return;
    const duration = (frame.samplesPerChannel / frame.sampleRate) * 1000;
    if (!Number.isFinite(duration) || duration <= 0) throw new Error('Invalid audio duration');
    // Opus reconstructs known zero input as -1/0/+1 PCM16 in the transport
    // fixture. Allow only that one-bit floor (~-90 dBFS), retain 80 ms preroll,
    // and stop trimming permanently at the first larger sample or publication.
    // This is not a speech VAD, gain threshold, or mid-utterance silence filter.
    const silent = frame.data.every((sample) => Math.abs(sample) <= 1);
    if (!this.ready)
      for (const sample of frame.data)
        this.metrics.startupPeak = Math.max(this.metrics.startupPeak, Math.abs(sample));
    if (!silent) this.heardContent = true;
    this.queue.push({ frame, duration, received: this.now() });
    this.bufferedMs += duration;
    if (!this.ready && !this.heardContent) {
      while (this.queue.length > 1 && this.bufferedMs - this.queue[0].duration >= 80) {
        const old = this.queue.shift();
        this.bufferedMs -= old.duration;
        this.metrics.trimmedStartupSilenceMs += old.duration;
      }
    }
    this.metrics.peakBufferedMs = Math.max(this.metrics.peakBufferedMs, this.bufferedMs);
    if (this.bufferedMs > this.maxBufferedMs) {
      this.close();
      this.onError(new Error('Audio relay exceeded its bounded backlog'));
      return;
    }
    this.pump();
  }

  published() {
    if (this.closed || this.ready) return;
    this.ready = true;
    this.metrics.publicationMs = this.now() - this.started;
    this.pump();
  }

  pump() {
    if (this.closed || !this.ready || this.task || !this.queue.length) return;
    this.task = (async () => {
      while (!this.closed && this.queue.length) {
        const item = this.queue.shift();
        const generation = this.generation;
        this.bufferedMs = Math.max(0, this.bufferedMs - item.duration);
        this.metrics.maxCaptureAgeMs = Math.max(
          this.metrics.maxCaptureAgeMs,
          this.now() - item.received,
        );
        await this.capture(item.frame);
        if (generation !== this.generation) this.clearNative?.();
        this.metrics.capturedFrames++;
      }
    })()
      .catch((error) => {
        if (!this.closed) {
          this.close();
          this.onError(error);
        }
      })
      .finally(() => {
        this.task = undefined;
        this.pump();
      });
  }

  async drained() {
    while (this.task) await this.task;
  }

  clear(clearNative) {
    this.generation++;
    this.queue.length = 0;
    this.bufferedMs = 0;
    this.clearNative = clearNative;
    clearNative();
  }

  close() {
    this.closed = true;
    this.queue.length = 0;
    this.bufferedMs = 0;
  }
}
