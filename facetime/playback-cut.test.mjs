import test from 'node:test';
import assert from 'node:assert/strict';
import { PlaybackCut } from './playback-cut.mjs';
import { AudioRelay } from './audio-relay.mjs';

const id = (epoch, position = 0) => (epoch + 1) * 65536 + position;
const audio = (amplitude = 0) => ({
  data: new Int16Array(960).fill(amplitude),
  sampleRate: 48000,
  samplesPerChannel: 960,
});
function gate() {
  const calls = [];
  const cut = new PlaybackCut({
    clearAudio: () => calls.push('audio'),
    clearVideo: () => calls.push('video'),
  });
  return { cut, calls };
}

test('new video advances its own watermark even when cancel notice is lost', () => {
  const { cut, calls } = gate();
  assert.equal(cut.video(id(2, 100)), true);
  assert.equal(cut.video(id(4, 1)), true);
  assert.equal(cut.video(id(2, 101)), false);
  assert.equal(cut.cancel(3), false); // delayed notice must not mute new speech
  assert.deepEqual(calls, []);
  assert.equal(cut.cancel(5), true);
});

test('audio-only cancellation does not wait for a nonexistent video track', () => {
  const cut = new PlaybackCut({ clearAudio() {}, clearVideo() {}, requireVideo: false });
  cut.cancel(1);
  assert.equal(cut.audio(audio(1000)), false);
  for (let i = 0; i < 3; i++) assert.equal(cut.audio(audio()), false);
  assert.equal(cut.audio(audio()), true);
  assert.equal(cut.audio(audio(1000)), true);
});

test('untagged startup video is dropped separately from missing response metadata', () => {
  const { cut } = gate();
  assert.equal(cut.video(undefined), false);
  assert.equal(cut.metrics.untaggedStartupFrames, 1);
  assert.equal(cut.metrics.missingMetadataFrames, 0);
  cut.cancel(1);
  assert.equal(cut.video(undefined), false);
  assert.equal(cut.metrics.missingMetadataFrames, 1);
  assert.equal(cut.gated, true);
});

test('cancel clears both queues, rejects old video, and cannot be replayed', () => {
  const { cut, calls } = gate();
  assert.equal(cut.cancel(4), true);
  assert.deepEqual(calls, ['audio', 'video']);
  assert.equal(cut.video(id(3, 100)), false);
  assert.equal(cut.video(id(4, 1)), false);
  for (const epoch of [4, 3, -1, 65535, 1.5, '5', NaN]) assert.equal(cut.cancel(epoch), false);
  assert.equal(calls.length, 2);
});

test('new video alone cannot reopen delayed cancelled audio', () => {
  const { cut } = gate();
  cut.cancel(4);
  assert.equal(cut.video(id(4)), true); // fresh listening motion stays visible
  for (let i = 0; i < 50; i++) assert.equal(cut.audio(audio(1000)), false);
  assert.equal(cut.metrics.mutedVoicedAudioMs, 1000);
  assert.equal(cut.video(id(5, 1)), false); // hold speech until old audio drained
  for (let i = 0; i < 3; i++) assert.equal(cut.audio(audio()), false);
  assert.equal(cut.audio(audio()), true);
  assert.equal(cut.metrics.mutedVoicedAudioMs, 1000); // silence is not lost speech
  assert.equal(cut.audio(audio(1000)), true);
  assert.equal(cut.video(id(5, 1)), true);
  assert.equal(cut.video(id(3, 50)), false); // late reordered frame still stale
});

test('quiet audio alone and missing frame metadata cannot release the gate', () => {
  const { cut } = gate();
  cut.cancel(4);
  for (let i = 0; i < 20; i++) assert.equal(cut.audio(audio()), false);
  assert.equal(cut.video(undefined), false);
  assert.equal(cut.video(id(4)), true);
  assert.equal(cut.audio(audio(500)), true);
});

test('subsequent cancel resets drain evidence; normal speech and pauses are untouched', () => {
  const { cut } = gate();
  assert.equal(cut.audio(audio(2)), true);
  cut.cancel(4);
  cut.video(id(4));
  for (let i = 0; i < 4; i++) cut.audio(audio());
  cut.cancel(6);
  assert.equal(cut.audio(audio(1000)), false);
  assert.equal(cut.video(id(5, 1)), false);
  cut.video(id(6));
  for (let i = 0; i < 4; i++) cut.audio(audio());
  assert.equal(cut.audio(audio(2)), true);
});

test('cancel clears pending audio and an in-flight native write without replaying it', async () => {
  let release,
    cleared = 0;
  const seen = [];
  const relay = new AudioRelay(
    async (frame) => {
      seen.push(frame.data[0]);
      if (seen.length === 1) await new Promise((resolve) => (release = resolve));
    },
    (error) => {
      throw error;
    },
  );
  relay.published();
  relay.push(audio(100));
  relay.push(audio(200));
  relay.clear(() => cleared++);
  relay.push(audio(300));
  release();
  await relay.drained();
  assert.deepEqual(seen, [100, 300]);
  assert.equal(cleared, 2);
  relay.close();
});
