// Private loopback transport. PCM and its visual target share a call, sequence
// and epoch BEFORE RTC encoding. No inference of audio identity from silence.
import net from 'node:net';
import { timingSafeEqual } from 'node:crypto';

const MAX_PACKET = 640 * 1024;
export function encodePacket(header, payload = Buffer.alloc(0)) {
  const json = Buffer.from(JSON.stringify(header));
  if (json.length > 2048 || json.length + payload.length + 4 > MAX_PACKET)
    throw Error('Oversized pair');
  const prefix = Buffer.alloc(8);
  prefix.writeUInt32BE(json.length + payload.length + 4, 0);
  prefix.writeUInt32BE(json.length, 4);
  return Buffer.concat([prefix, json, payload]);
}

export class PacketReader {
  constructor(deliver) {
    this.pending = Buffer.alloc(0);
    this.deliver = deliver;
  }
  push(data) {
    // TCP can split the length, header or payload at any byte.
    this.pending = Buffer.concat([this.pending, data]);
    while (this.pending.length >= 4) {
      const size = this.pending.readUInt32BE(0);
      if (size < 6 || size > MAX_PACKET) throw Error('Invalid packet length');
      if (this.pending.length < size + 4) break;
      const length = this.pending.readUInt32BE(4);
      if (length < 2 || length > 2048 || length + 4 > size) throw Error('Invalid header length');
      const header = JSON.parse(this.pending.subarray(8, 8 + length).toString('utf8'));
      if (!header || Array.isArray(header) || typeof header !== 'object')
        throw Error('Invalid header');
      const payload = this.pending.subarray(8 + length, size + 4);
      this.pending = this.pending.subarray(size + 4);
      this.deliver(header, payload);
    }
    if (this.pending.length > MAX_PACKET + 4) throw Error('Unbounded receive buffer');
  }
}

export function validatePair(h, payload) {
  if (
    h.v !== 1 ||
    h.type !== 'pair' ||
    !Number.isSafeInteger(h.seq) ||
    h.seq < 0 ||
    !Number.isInteger(h.epoch) ||
    h.epoch < 0 ||
    h.epoch >= 65535 ||
    !Number.isSafeInteger(h.position) ||
    h.position < 0 ||
    h.position % 1920 ||
    h.position / 1920 >= 65535 ||
    typeof h.speaking !== 'boolean' ||
    h.samples !== 1920 ||
    h.width !== 512 ||
    h.height !== 384 ||
    payload.length !== 3840 + 512 * 384 * 3
  ) {
    throw Error('Invalid paired media contract');
  }
}

export class PairedPublisher {
  constructor({
    captureAudio,
    captureVideo,
    clearAudio,
    queuedSeconds,
    now = () => performance.now(),
    sleep = (ms) => new Promise((r) => setTimeout(r, ms)),
    video = true,
  }) {
    Object.assign(this, {
      captureAudio,
      captureVideo,
      clearAudio,
      queuedSeconds,
      now,
      sleep,
      video,
    });
    this.cancelEpoch = -1;
    this.latestEpoch = -1;
    this.generation = 0;
    this.lastSequence = -1;
    this.closed = false;
    this.pending = 0;
    this.tail = Promise.resolve();
    this.phase = 24;
    this.inputs = 0;
    this.outputs = 0;
    this.metrics = {
      pairs: 0,
      stalePairs: 0,
      cancellations: 0,
      audioSamples: 0,
      videoFrames: 0,
      decimatedFrames: 0,
      maxPending: 0,
      maxPairMs: 0,
    };
  }
  stale(h) {
    return (
      this.closed ||
      h.epoch < this.latestEpoch ||
      h.epoch < this.cancelEpoch ||
      (h.speaking && h.epoch === this.cancelEpoch)
    );
  }
  cancel(epoch) {
    if (!Number.isInteger(epoch) || epoch < 0 || epoch >= 65535)
      throw Error('Invalid cancel epoch');
    if (epoch <= this.cancelEpoch || epoch < this.latestEpoch) return false;
    this.cancelEpoch = epoch;
    this.generation++;
    this.metrics.cancellations++;
    this.clearAudio();
    return true;
  }
  accept(h, payload) {
    validatePair(h, payload);
    if (this.closed || h.seq !== this.lastSequence + 1)
      throw Error('Closed or discontinuous pair stream');
    if (this.pending >= 2) throw Error('Pair handoff backlog exceeded');
    this.lastSequence = h.seq;
    this.pending++;
    this.metrics.maxPending = Math.max(this.metrics.maxPending, this.pending);
    const task = this.tail
      .then(async () => {
        if (this.stale(h)) {
          this.metrics.stalePairs++;
          return { accepted: false, video: false };
        }
        this.latestEpoch = h.epoch;
        const generation = this.generation,
          start = this.now();
        // Copy into aligned PCM storage; a variable JSON header need not align to 2 bytes.
        const pcm = new Int16Array(1920);
        for (let i = 0; i < pcm.length; i++) pcm[i] = payload.readInt16LE(i * 2);
        await this.captureAudio(pcm);
        if (generation !== this.generation || this.stale(h)) {
          // A native capture already in flight may finish after clearQueue.
          // Serial pair processing ensures replacement audio has not begun yet.
          this.clearAudio();
          this.metrics.stalePairs++;
          return { accepted: false, video: false };
        }
        const shift = Math.max(0, this.outputs / 24 - this.inputs / 25) * 1000;
        this.phase += 24;
        this.inputs++;
        const keep = this.phase >= 25;
        if (keep) this.phase -= 25;
        const queue = this.queuedSeconds();
        if (!Number.isFinite(queue) || queue < 0 || queue > 0.25)
          throw Error('Invalid or overloaded native audio clock');
        const due = this.now() + queue * 1000 - 40 + (keep ? shift : 0);
        await this.sleep(Math.max(0, due - this.now()));
        if (generation !== this.generation || this.stale(h)) {
          this.metrics.stalePairs++;
          return { accepted: false, video: false };
        }
        if (keep && this.video) {
          await this.captureVideo(payload.subarray(3840), h);
          this.metrics.videoFrames++;
        } else if (!keep) this.metrics.decimatedFrames++;
        if (keep) this.outputs++;
        this.metrics.pairs++;
        this.metrics.audioSamples += 1920;
        this.metrics.maxPairMs = Math.max(this.metrics.maxPairMs, this.now() - start);
        return { accepted: true, video: keep && this.video, queue_ms: this.queuedSeconds() * 1000 };
      })
      .finally(() => {
        this.pending--;
      });
    this.tail = task.catch(() => {});
    return task;
  }
  close() {
    this.closed = true;
    this.generation++;
    this.clearAudio();
  }
}

export async function listenPaired({
  token,
  publisher,
  onAuthenticate = async () => {},
  onCancel = () => {},
  onError = () => {},
}) {
  if (!/^[a-f0-9]{64}$/.test(token)) throw Error('A random 256-bit call capability is required');
  let active,
    closed = false;
  const sockets = new Set();
  const server = net.createServer((socket) => {
    if (sockets.size >= 4) {
      socket.destroy();
      return;
    }
    sockets.add(socket);
    socket.setNoDelay(true);
    socket.setTimeout(5000);
    let authenticated = false,
      ready = false;
    const fail = (error) => {
      socket.destroy();
      if (authenticated && !closed) {
        publisher.close();
        onError(error);
      }
    };
    const reader = new PacketReader((h, payload) => {
      if (!authenticated) {
        if (
          h.v !== 1 ||
          h.type !== 'hello' ||
          payload.length ||
          typeof h.token !== 'string' ||
          h.token.length !== token.length ||
          !timingSafeEqual(Buffer.from(h.token), Buffer.from(token)) ||
          active
        ) {
          throw Error('Invalid call capability');
        }
        authenticated = true;
        active = socket;
        void Promise.resolve()
          .then(onAuthenticate)
          .then(() => {
            if (!closed && !socket.destroyed) {
              ready = true;
              socket.write(encodePacket({ v: 1, type: 'ready' }));
            }
          })
          .catch(fail);
        return;
      }
      if (!ready) throw Error('Media sent before publisher readiness');
      if (h.type === 'cancel' && h.v === 1 && !payload.length) {
        const changed = publisher.cancel(h.epoch);
        onCancel({ epoch: h.epoch, changed, at: performance.now() });
        socket.write(encodePacket({ v: 1, type: 'cancel_ack', epoch: h.epoch }));
        return;
      }
      const accepted = publisher.accept(h, payload);
      void accepted
        .then((result) => {
          if (!socket.destroyed)
            socket.write(encodePacket({ v: 1, type: 'ack', seq: h.seq, ...result }));
        })
        .catch(fail);
    });
    socket.on('data', (data) => {
      try {
        reader.push(data);
      } catch (error) {
        fail(error);
      }
    });
    socket.on('timeout', () => fail(Error('Pair handoff idle timeout')));
    socket.on('error', (error) => {
      if (authenticated && !closed) onError(error);
    });
    socket.on('close', () => {
      sockets.delete(socket);
      if (socket === active) {
        active = undefined;
        if (!closed) {
          publisher.close();
          onError(Error('Pair producer disconnected'));
        }
      }
    });
  });
  await new Promise((resolve, reject) => {
    server.once('error', reject);
    server.listen(0, '127.0.0.1', resolve);
  });
  return {
    port: server.address().port,
    async close() {
      closed = true;
      publisher.close();
      for (const s of sockets) s.destroy();
      await new Promise((resolve) => server.close(resolve));
      await publisher.tail;
    },
  };
}
