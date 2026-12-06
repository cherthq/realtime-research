// Keep only counters and per-watcher aliases. Raw reports contain peer addresses,
// track IDs and credentials. These observations are not handset playout times.
const counters = new Set([
  'packetsReceived',
  'packetsLost',
  'packetsDiscarded',
  'concealedSamples',
  'silentConcealedSamples',
  'totalSamplesReceived',
  'concealmentEvents',
  'removedSamplesForAcceleration',
  'insertedSamplesForDeceleration',
  'jitterBufferEmittedCount',
  'fecPacketsReceived',
  'fecPacketsDiscarded',
  'framesDropped',
  'framesDecoded',
  'freezeCount',
  'totalSamplesCount',
  'synthesizedSamplesEvents',
]);
const gauges = new Set([
  'jitter',
  'jitterBufferDelay',
  'jitterBufferTargetDelay',
  'jitterBufferMinimumDelay',
  'roundTripTime',
  'fractionLost',
  'totalPlayoutDelay',
  'totalSamplesDuration',
  'synthesizedSamplesDuration',
]);
const accumulators = [
  'jitterBufferDelay',
  'jitterBufferTargetDelay',
  'jitterBufferMinimumDelay',
  'totalPlayoutDelay',
  'totalSamplesDuration',
  'synthesizedSamplesDuration',
];

function integer(value) {
  if (typeof value === 'bigint') return value;
  if (typeof value === 'number' && Number.isSafeInteger(value)) return BigInt(value);
  return undefined;
}

function safeInteger(value) {
  return value <= BigInt(Number.MAX_SAFE_INTEGER) && value >= BigInt(Number.MIN_SAFE_INTEGER)
    ? Number(value)
    : value.toString();
}

// One instance per room observation lifetime. A replaced stream or counter reset
// starts a new interval; omitted SDK fields are never synthesized as zero.
export class TransportStats {
  constructor() {
    this.previous = new Map();
    this.sequence = 0;
    this.playouts = new Map();
    this.playoutSequence = 0;
  }

  playoutAlias(direction, id) {
    if (typeof id !== 'string' || !id) return undefined;
    const key = JSON.stringify([direction, id]);
    if (!this.playouts.has(key)) {
      // Per-observer aliases only, bounded even across repeated track changes.
      if (this.playouts.size >= 256) this.playouts.delete(this.playouts.keys().next().value);
      this.playouts.set(key, `playout-${++this.playoutSequence}`);
    }
    return this.playouts.get(key);
  }

  snapshot(result, observedAtMs = performance.now()) {
    const rows = [],
      next = new Map();
    for (const direction of ['publisherStats', 'subscriberStats']) {
      const reports = result?.[direction];
      if (!Array.isArray(reports)) continue;
      const codecs = new Map(
        reports
          .filter((s) => s.stats?.case === 'codec')
          .map((s) => [s.stats.value.rtc?.id, s.stats.value.codec?.clockRate]),
      );
      for (const s of reports) {
        const { case: type, value: v } = s.stats || {};
        if (!['inboundRtp', 'remoteInboundRtp', 'mediaPlayout'].includes(type) || !v) continue;
        const kind = type === 'mediaPlayout' ? v.audioPlayout?.kind : v.stream?.kind;
        if (!['audio', 'video'].includes(kind)) continue;
        const identity = v.rtc?.id ?? v.stream?.ssrc;
        // Never correlate unidentified reports by array position.
        const key =
          identity == null ? Symbol() : JSON.stringify([direction, type, identity, v.stream?.ssrc]);
        const old = this.previous.get(key);
        const row = {
          direction,
          type,
          kind,
          stream: old?.row.stream ?? `stream-${++this.sequence}`,
        };
        const exact = {};
        for (const group of ['received', 'inbound', 'remoteInbound', 'audioPlayout']) {
          for (const [field, value] of Object.entries(v[group] || {})) {
            if (counters.has(field)) {
              const n = integer(value);
              if (n !== undefined) {
                exact[field] = n;
                row[field] = safeInteger(n);
              }
            } else if (
              gauges.has(field) &&
              typeof value === 'number' &&
              Number.isFinite(value) &&
              value >= 0
            ) {
              row[field] = value;
            }
          }
        }
        // This is a sender-media timeline estimate, NOT a phone speaker receipt.
        // Native bindings can report zero when unsupported/not initialized.
        const estimated = v.inbound?.estimatedPlayoutTimestamp;
        if (typeof estimated === 'number' && Number.isFinite(estimated) && estimated > 0) {
          row.estimatedPlayoutTimestamp = estimated;
        }
        const playout = this.playoutAlias(
          direction,
          type === 'mediaPlayout' ? v.rtc?.id : v.inbound?.playoutId,
        );
        if (playout) row.playout = playout;
        const stamp = integer(v.rtc?.timestamp);
        if (stamp !== undefined) row.statsTimestamp = safeInteger(stamp); // SDK-native units.
        const clockRate = codecs.get(v.stream?.codecId);
        if (Number.isInteger(clockRate) && clockRate > 0) row.clockRate = clockRate;
        if (old && stamp !== undefined && old.stamp !== undefined && stamp <= old.stamp) {
          // A duplicate/out-of-order report must not replace the last fresh
          // baseline, or its counters could hide a later recovery interval.
          row.stale = true;
          rows.push(row);
          next.set(key, old);
          continue;
        }
        const reset =
          old &&
          (old.row.kind !== kind ||
            old.row.clockRate !== row.clockRate ||
            Object.entries(exact).some(
              ([k, n]) => k !== 'packetsLost' && old.exact[k] !== undefined && n < old.exact[k],
            ) ||
            accumulators.some(
              (k) => row[k] !== undefined && old.row[k] !== undefined && row[k] < old.row[k],
            ));
        if (reset) {
          row.stream = `stream-${++this.sequence}`;
          row.counterReset = true;
        }
        if (
          old &&
          !reset &&
          observedAtMs > old.observedAtMs &&
          (stamp === undefined || old.stamp === undefined || stamp > old.stamp)
        ) {
          row.intervalMs = observedAtMs - old.observedAtMs;
          row.delta = {};
          for (const [field, n] of Object.entries(exact)) {
            if (old.exact[field] !== undefined)
              row.delta[field] = safeInteger(n - old.exact[field]);
          }
          for (const field of accumulators) {
            if (row[field] !== undefined && old.row[field] !== undefined) {
              row.delta[field] = row[field] - old.row[field];
            }
          }
          const emitted =
            exact.jitterBufferEmittedCount === undefined ||
            old.exact.jitterBufferEmittedCount === undefined
              ? 0n
              : exact.jitterBufferEmittedCount - old.exact.jitterBufferEmittedCount;
          if (emitted > 0n && emitted <= BigInt(Number.MAX_SAFE_INTEGER)) {
            for (const [field, name] of [
              ['jitterBufferDelay', 'bufferMeanMs'],
              ['jitterBufferTargetDelay', 'bufferTargetMeanMs'],
              ['jitterBufferMinimumDelay', 'bufferMinimumMeanMs'],
            ]) {
              if (row[field] !== undefined && old.row[field] !== undefined) {
                row[name] = (1000 * (row[field] - old.row[field])) / Number(emitted);
              }
            }
          }
          const played = row.delta.totalSamplesCount;
          if (
            typeof played === 'number' &&
            played > 0 &&
            row.delta.totalPlayoutDelay !== undefined
          ) {
            row.playoutMeanMs = (1000 * row.delta.totalPlayoutDelay) / played;
          }
          // Do not assume a codec RTP clock equals the decoder sample rate.
          // Retain exact sample deltas for analysis with a verified rate.
        }
        rows.push(row);
        next.set(key, { row, exact, stamp, observedAtMs });
      }
    }
    this.previous = next;
    return rows;
  }
}

export function watchTransport(room, label, report = console.info, { intervalMs = 5000 } = {}) {
  if (!Number.isInteger(intervalMs) || intervalMs < 500 || intervalMs > 60000) {
    throw new RangeError('Transport diagnostic interval must be 500–60000 ms');
  }
  let busy = false,
    stopped = false;
  const stats = new TransportStats();
  const emit = (value) => {
    try {
      report(JSON.stringify(value));
    } catch {
      /* Never break media for diagnostics. */
    }
  };
  const tick = async () => {
    if (busy || stopped || !room.isConnected) return;
    busy = true;
    try {
      const result = await room.getRtcStats();
      if (!stopped)
        emit({
          event: 'facetime_transport',
          label,
          at: Date.now(),
          rows: stats.snapshot(result),
          scope: 'server RTC; not handset playout',
        });
    } catch {
      if (!stopped) emit({ event: 'facetime_transport_unavailable', label });
    } finally {
      busy = false;
    }
  };
  const timer = setInterval(tick, intervalMs);
  timer.unref();
  return () => {
    stopped = true;
    clearInterval(timer);
  };
}
