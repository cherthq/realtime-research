// A cancel invalidates a response at every republish boundary. It cannot recall
// packets already delivered to Apple's bridge or the handset.
export class PlaybackCut {
  constructor({ clearAudio, clearVideo, requireVideo = true, now = () => performance.now() }) {
    this.clearAudio = clearAudio;
    this.clearVideo = clearVideo;
    this.now = now;
    this.requireVideo = requireVideo;
    this.epoch = -1;
    this.videoEpoch = -1;
    this.gated = false;
    this.quietMs = 0;
    this.freshVideo = !this.requireVideo;
    this.metrics = {
      cancels: 0,
      staleVideoFrames: 0,
      mutedAudioMs: 0,
      mutedVoicedAudioMs: 0,
      missingMetadataFrames: 0,
      untaggedStartupFrames: 0,
      lastGateMs: null,
    };
  }

  cancel(epoch) {
    if (
      !Number.isInteger(epoch) ||
      epoch < 0 ||
      epoch >= 65535 ||
      epoch <= this.epoch ||
      epoch < this.videoEpoch
    )
      return false;
    this.epoch = epoch;
    this.gated = true;
    this.quietMs = 0;
    this.freshVideo = !this.requireVideo;
    this.started = this.now();
    this.clearAudio();
    this.clearVideo();
    this.metrics.cancels++;
    return true;
  }

  video(frameId) {
    if (!Number.isInteger(frameId) || frameId < 65536 || frameId > 0xffffffff) {
      if (this.epoch < 0) this.metrics.untaggedStartupFrames++;
      else this.metrics.missingMetadataFrames++;
      // The source may send an untagged initial frame before its first epoch.
      // Drop it too: unidentified video must never bypass cancellation control.
      return false;
    }
    const epoch = Math.floor(frameId / 65536) - 1;
    const speech = frameId % 65536 > 0;
    if (epoch < this.epoch || epoch < this.videoEpoch || (speech && epoch === this.epoch)) {
      this.metrics.staleVideoFrames++;
      return false;
    }
    // A missed control packet cannot make reordered old video current again.
    // This is video evidence only; it cannot label untagged decoded audio.
    this.videoEpoch = Math.max(this.videoEpoch, epoch);
    this.freshVideo = true;
    this.resume();
    return !speech || !this.gated;
  }

  audio(frame) {
    if (!this.gated) return true;
    let energy = 0;
    for (const value of frame.data) energy += value * value;
    const duration = (frame.samplesPerChannel / frame.sampleRate) * 1000;
    const quiet = energy / frame.data.length <= 48 ** 2;
    this.quietMs = quiet ? this.quietMs + duration : 0;
    this.resume();
    if (this.gated) {
      this.metrics.mutedAudioMs += duration;
      // Distinguish draining transport silence from suppressing audible audio.
      // This is a diagnostic only; it does not change the cancellation gate.
      if (!quiet) this.metrics.mutedVoicedAudioMs += duration;
    }
    return !this.gated;
  }

  resume() {
    // Both signals are required: data messages can overtake old media, and
    // video can arrive before the corresponding audio. Drain, don't accumulate.
    if (this.gated && this.freshVideo && this.quietMs >= 80) {
      this.gated = false;
      this.metrics.lastGateMs = this.now() - this.started;
    }
  }
}
