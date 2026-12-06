// Optional compensation for decode/republish skew, not handset lip-sync proof.
// Keep receiving while waiting: backpressuring VideoStream would grow its FIFO.
export function videoDelay(value = 0) {
  const delay = Number(value);
  if (!Number.isFinite(delay) || delay < 0 || delay > 250) {
    throw new Error('Video sync delay must be between 0 and 250 ms');
  }
  return delay;
}

export class VideoPlayout {
  constructor(
    capture,
    delayMs,
    onError,
    { now = () => performance.now(), schedule = setTimeout, cancel = clearTimeout } = {},
  ) {
    this.capture = capture;
    this.delayMs = videoDelay(delayMs);
    this.onError = onError;
    this.now = now;
    this.schedule = schedule;
    this.cancel = cancel;
    this.queue = [];
    this.timer = undefined;
    this.closed = false;
    // Covers 250 ms at 24 FPS, plus a small arrival-burst allowance.
    this.capacity = 8;
  }

  push(frame) {
    if (this.closed) return;
    if (!this.delayMs) {
      this.capture(frame);
      return;
    }
    this.queue.push({ frame, due: this.now() + this.delayMs });
    if (this.queue.length > this.capacity) this.queue.shift();
    this.arm();
  }

  arm() {
    if (this.closed || this.timer !== undefined || !this.queue.length) return;
    this.timer = this.schedule(
      () => {
        this.timer = undefined;
        if (this.closed) return;
        let latest;
        const now = this.now();
        // After a stall publish only the newest due frame, not a catch-up burst.
        while (this.queue.length && this.queue[0].due <= now) latest = this.queue.shift();
        try {
          if (latest) this.capture(latest.frame);
        } catch {
          this.close();
          this.onError();
          return;
        }
        this.arm();
      },
      Math.max(0, this.queue[0].due - this.now()),
    );
  }

  clear() {
    if (this.timer !== undefined) this.cancel(this.timer);
    this.timer = undefined;
    this.queue.length = 0;
  }

  close() {
    this.closed = true;
    this.clear();
  }
}
