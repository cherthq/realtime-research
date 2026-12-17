"""Record only deterministic, history-corrected VAE halves at 768.

Both graphs run serially on the calling stream. Keep independent pools. Code
used by a subsequent transaction may own the returned history for many calls.
"""

from contextlib import contextmanager
from copy import copy
from dataclasses import replace
from functools import partial
from time import perf_counter
from weakref import ref

from .combined import Wide
from .heap_policy import stationary

ARMS = ("eagerVAE", "graphVAE")


def replace_inputs(slots, values):
    if len(slots) != len(values):
        raise ValueError("Missing decoder input")
    for buf, src in zip(slots, values, strict=True):
        if (buf.shape, buf.dtype, buf.device) != (src.shape, src.dtype, src.device):
            raise ValueError("Decoder shape changed during graph replay")
        buf.copy_(src)


class Recorded:
    """Lifetime covers every replay. The graph must never outlive its inputs."""

    def __init__(self, original, decode, inputs, decoder, generator, start):
        import torch

        from phase3.appearance import Anchor

        self.decoder = decoder
        self.generator = generator
        self.slots = tuple(t.clone() for t in inputs)
        latent, history, center, scale, weights = self.slots
        shadow = copy(original)
        shadow.cursor = replace(original.cursor, decoder_context=history)
        shadow.appearance = Anchor(center, scale).hook("balance")
        shadow.weights = weights

        def run():
            shadow.ends = []
            (image,) = type(shadow).decode_window(
                shadow, decode, latent, start, start + 16, decoder, generator=generator
            )
            (boundary,) = shadow.ends
            return image, boundary

        # The regular control has already exercised every layout. Verify the
        # fixed decoder uses no generator before entering CUDA graph capture.
        state = generator.get_state()
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(2):
                run()
        stream.synchronize()
        if not torch.equal(state, generator.get_state()):
            raise RuntimeError("No graph for a stochastic decoder")
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph, stream=stream):
            self.image, self.boundary = run()
        self.replays = 0

    def replay(self, inputs, decoder, generator):
        # AvatarForever.reset() creates a fresh generator for each portrait.
        # The pinned VAE rejects stochastic layers and we also check the
        # generator state during capture. Graphs only read the five inputs.
        if decoder is not self.decoder or (
            generator is not self.generator
            and (
                type(generator) is not type(self.generator)
                or generator.device != self.generator.device
            )
        ):
            raise ValueError("Decoder or generator device changed")
        replace_inputs(self.slots, inputs)
        self.graph.replay()
        self.replays += 1
        # The reader consumes pixels on this stream before returning. History
        # escapes the call, so make that copy mandatory.
        return self.image, self.boundary.clone()


class DecoderStudy(Wide):
    def __init__(self):
        super().__init__(False)
        self.methods = ARMS
        self.records = {}
        self.first = 0
        self.silent_pairs = 0
        self.build_ms = 0.0
        self.ready = False

    def stage(self, arm):
        return super().stage("released")

    def configure_anchored(self, runner, arm, anchor):
        super().configure(runner, arm)
        if arm == ARMS[1]:
            if (
                anchor.spatial is not None
                or runner.weights is None
                or runner.appearance is None
                or runner.exposure is not None
                or runner.step != 16
                or runner.split
            ):
                raise ValueError("Unqualified VAE graph")
            runner.decode_window = partial(self.decode, ref(runner), anchor)

    def decode(self, owner, anchor, decode, z, start, end, decoder, *, generator):
        runner = owner()
        if runner is None:
            raise RuntimeError("Unowned graph invocation")
        prior = runner.cursor.decoder_context
        # The engine expands a silence-only prefix to a whole block.
        # Preserve both histories on that path, which has a different
        # convolution support. Never substitute two independent cuts.
        if prior is None or (start, end) == (0, 32):
            if prior is None:
                self.first += 1
            else:
                self.silent_pairs += 1
            yield from type(runner).decode_window(
                runner, decode, z, start, end, decoder, generator=generator
            )
            return
        if start not in (0, 16) or end != start + 16:
            raise ValueError("Unsupported graph interval")
        values = (z, prior, anchor.location, anchor.scale, runner.weights)
        if not self.records:
            if self.ready:
                raise RuntimeError("No graph captured during warm-up")
            begin = perf_counter()
            # No extra histories or calls to the denoiser during graph setup.
            for half in (0, 16):
                self.records[half] = Recorded(
                    runner, decode, values, decoder, generator, half
                )
            self.build_ms = 1000 * (perf_counter() - begin)
        image, tail = self.records[start].replay(values, decoder, generator)
        runner.ends.append(tail)
        yield image

    @contextmanager
    def paired(self, b, d, arm, h, anchor):
        import fixed as f

        if not self.ready and set(self.records) != {0, 16}:
            raise RuntimeError("Missing second warm half")
        self.ready = True
        with stationary(True) as record:
            yield h, anchor
        f.append(
            "preflight.jsonl",
            dict(key=d["key"], shift=d["shift"], method=arm, **record),
        )

    def verify(self):
        return {
            **super().verify(),
            "recorded": {
                "initial": self.first,
                "early": self.records[0].replays,
                "silent_pairs": self.silent_pairs,
                "late": self.records[16].replays,
                "build_ms": self.build_ms,
            },
        }
