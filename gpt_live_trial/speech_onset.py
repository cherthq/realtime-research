"""CPU caller-onset observation. Shadow only: never gates or cancels audio.

WebRTC VAD detects voice, not interruption intent. Echo/backchannels need paired
reference and semantic checks before any automatic playback intervention.
"""

from collections import deque
import time


class SpeechOnsetShadow:
    RATE = 48000
    SAMPLES = 960
    BYTES = SAMPLES * 2

    def __init__(self, vad=None):
        if vad is None:
            import webrtcvad

            vad = webrtcvad.Vad(2)
        self.vad = vad
        self.remainder = b""
        self.samples = 0
        self.recent = deque(maxlen=8)
        self.silence = 0
        self.onset = None
        self.events = deque(maxlen=32)
        self.frames = 0
        self.cpu_ns = 0
        self.max_frame_ns = 0
        self.overload_samples = 0

    def feed(self, pcm: bytes, *, output_active: bool):
        if len(pcm) % 2:
            raise ValueError("Incomplete microphone PCM sample")
        # Observation must not stall the real uplink on an abnormal huge batch.
        if len(pcm) > self.RATE * 2:
            self.overload_samples += (len(self.remainder) + len(pcm)) // 2
            self.samples += (len(self.remainder) + len(pcm)) // 2
            self.remainder = b""
            self.recent.clear()
            self.onset = None
            self.silence = 0
            return
        self.remainder += pcm
        while len(self.remainder) >= self.BYTES:
            frame, self.remainder = (
                self.remainder[: self.BYTES],
                self.remainder[self.BYTES :],
            )
            started = time.perf_counter_ns()
            voiced = bool(self.vad.is_speech(frame, self.RATE))
            cost = time.perf_counter_ns() - started
            self.cpu_ns += cost
            self.max_frame_ns = max(self.max_frame_ns, cost)
            self.frames += 1
            self.recent.append(voiced)
            self.samples += self.SAMPLES
            self.silence = 0 if voiced else self.silence + 1
            if self.onset is None and len(self.recent) == 8 and sum(self.recent) >= 6:
                self.onset = self.samples - 8 * self.SAMPLES
                self.events.append(
                    {
                        "input_start_ms": self.onset / 48,
                        "detected_input_ms": self.samples / 48,
                        "detected_monotonic": time.monotonic(),
                        "output_active_proxy": bool(output_active),
                        "echo_checked": False,
                        "action": "observe_only",
                    }
                )
            elif self.onset is not None and self.silence >= 8:
                self.onset = None
                self.recent.clear()

    def snapshot(self):
        return {
            "enabled": True,
            "mode": "shadow_no_playback_control",
            "detector": "webrtcvad-2",
            "input_samples": self.samples,
            "events": list(self.events),
            "frames": self.frames,
            "vad_cpu_mean_ms": self.cpu_ns / self.frames / 1e6 if self.frames else 0,
            "vad_cpu_max_ms": self.max_frame_ns / 1e6,
            "overload_samples_not_observed": self.overload_samples,
            "echo_reference_available": False,
        }
