import test from 'node:test';
import assert from 'node:assert/strict';
import net from 'node:net';
import { encodePacket, PacketReader, PairedPublisher, listenPaired } from './paired-handoff.mjs';

const header = (seq, epoch = 1) => ({
  v: 1,
  type: 'pair',
  seq,
  epoch,
  position: seq * 1920,
  speaking: true,
  samples: 1920,
  width: 512,
  height: 384,
});
function bytes(value = 250) {
  const b = Buffer.alloc(3840 + 512 * 384 * 3);
  for (let i = 0; i < 1920; i++) b.writeInt16LE(value, i * 2);
  return b;
}
function fixture() {
  let now = 0,
    end = 0;
  const audio = [],
    video = [],
    clears = [];
  const publisher = new PairedPublisher({
    now: () => now,
    sleep: async (ms) => {
      now += ms;
    },
    queuedSeconds: () => Math.max(0, end - now) / 1000,
    clearAudio: () => {
      end = now;
      clears.push(now);
    },
    captureAudio: async (pcm) => {
      now += Math.max(0, end + 40 - now - 100);
      end = Math.max(now, end) + 40;
      audio.push(pcm.slice());
    },
    captureVideo: async (rgb, h) => video.push({ at: now, seq: h.seq, epoch: h.epoch }),
  });
  return {
    publisher,
    audio,
    video,
    clears,
    stall: (ms) => {
      now += ms;
    },
  };
}

test('binary framing survives fragmented headers and coalesced packets', () => {
  const got = [],
    parser = new PacketReader((h, b) => got.push([h, Buffer.from(b)]));
  const packet = encodePacket(header(0), bytes());
  for (let n = 0; n < packet.length; n += 137) parser.push(packet.subarray(n, n + 137));
  parser.push(
    Buffer.concat([
      encodePacket({ v: 1, type: 'cancel', epoch: 2 }),
      encodePacket({ v: 1, type: 'cancel', epoch: 3 }),
    ]),
  );
  assert.equal(got.length, 3);
  assert.deepEqual(got[0][1], bytes());
  assert.throws(() => new PacketReader(() => {}).push(Buffer.from([255, 255, 255, 255])), /length/);
});

test('25-to-24 decimation retains every PCM sample and never exceeds the publication cap', async () => {
  const f = fixture();
  for (let n = 0; n < 250; n++) await f.publisher.accept(header(n), bytes(n));
  assert.equal(f.video.length, 240);
  assert.equal(f.audio.length, 250);
  for (let n = 0; n < 250; n++) assert.ok(f.audio[n].every((v) => v === n));
  for (let n = 2; n < f.video.length; n++)
    assert.ok(f.video[n].at - f.video[n - 1].at >= 1000 / 24 - 0.01);
  assert.equal(f.publisher.metrics.audioSamples, 480000);
});

for (const delay of [100, 250, 500])
  test(`a ${delay}ms upstream stall preserves paired ordering without dropping PCM`, async () => {
    const f = fixture();
    for (let n = 0; n < 75; n++) {
      if (n === 30) f.stall(delay);
      await f.publisher.accept(header(n), bytes(n));
    }
    assert.equal(f.audio.length, 75);
    assert.deepEqual(
      f.audio.map((p) => p[0]),
      Array.from({ length: 75 }, (_, n) => n),
    );
    assert.ok(f.video.every((v, i) => !i || v.seq > f.video[i - 1].seq));
    assert.equal(f.publisher.metrics.maxPending, 1);
  });

test('cancel invalidates an in-flight native write before accepting replacement onset without silence', async () => {
  const f = fixture();
  let unblock, entered;
  const original = f.publisher.captureAudio;
  const started = new Promise((r) => (entered = r));
  f.publisher.captureAudio = async (pcm) => {
    await original(pcm);
    entered();
    await new Promise((r) => (unblock = r));
  };
  const old = f.publisher.accept(header(0), bytes(1000));
  await started;
  assert.equal(f.publisher.cancel(2), true);
  assert.equal(f.publisher.cancel(2), false);
  f.publisher.captureAudio = original;
  const replacement = f.publisher.accept(header(1, 3), bytes(777));
  unblock();
  assert.equal((await old).accepted, false);
  assert.equal((await replacement).accepted, true);
  assert.deepEqual(
    f.video.map((x) => x.epoch),
    [3],
  );
  assert.ok(f.audio.at(-1).every((x) => x === 777));
  const clears = f.clears.length;
  assert.equal(f.publisher.cancel(2), false);
  assert.equal(f.clears.length, clears);
});

test('reordered old epochs are rejected, gaps and oversized queues fail explicitly', async () => {
  const f = fixture();
  await f.publisher.accept(header(0, 3), bytes());
  assert.equal((await f.publisher.accept(header(1, 1), bytes())).accepted, false);
  assert.equal(f.audio.length, 1);
  assert.throws(() => f.publisher.accept(header(3, 3), bytes()), /discontinuous/);
  let unblock;
  f.publisher.captureAudio = () => new Promise((r) => (unblock = r));
  const a = f.publisher.accept(header(2, 3), bytes());
  const b = f.publisher.accept(header(3, 3), bytes());
  assert.throws(() => f.publisher.accept(header(4, 3), bytes()), /backlog/);
  await new Promise((r) => setImmediate(r));
  f.publisher.close();
  unblock();
  await Promise.all([a, b]);
});

test('loopback capability rejects the wrong call and binds one authenticated producer', async () => {
  const f = fixture(),
    errors = [];
  const server = await listenPaired({
    token: 'a'.repeat(64),
    publisher: f.publisher,
    onError: (e) => errors.push(e.message),
  });
  try {
    const denied = net.connect(server.port, '127.0.0.1');
    const ended = new Promise((r) => denied.on('close', r));
    denied.write(encodePacket({ v: 1, type: 'hello', token: 'b'.repeat(64) }));
    await ended;
    assert.equal(f.publisher.closed, false);
    const socket = net.connect(server.port, '127.0.0.1');
    const replies = [],
      read = new PacketReader((h) => replies.push(h));
    socket.on('data', (d) => read.push(d));
    socket.write(encodePacket({ v: 1, type: 'hello', token: 'a'.repeat(64) }));
    for (let n = 0; n < 30 && !replies.length; n++) await new Promise((r) => setTimeout(r, 5));
    assert.equal(replies[0].type, 'ready');
    socket.write(encodePacket(header(0), bytes()));
    for (let n = 0; n < 30 && replies.length < 2; n++) await new Promise((r) => setTimeout(r, 5));
    assert.equal(replies[1].accepted, true);
    assert.deepEqual(errors, []);
    await server.close();
    socket.destroy();
  } finally {
    if (!f.publisher.closed) await server.close();
  }
});
