"""Per-sampler CUDA graphs for the four steady-state transformer passes.

Only graph the 48 transformer blocks. Audio, prompt preparation, the
scheduler, stochastic sampler, VAE and cancellation are outside capture.
A graph owns scratch buffers, never an issued checkpoint.
"""

from contextlib import contextmanager, nullcontext
from dataclasses import fields, replace
from types import SimpleNamespace

import fixed as f
import history
import numpy as np
import torch
from research.chertavatar.phase2 import RenderAborted

from .cues import CueSlots
from .engine import VIDEO_TOKENS, Engine, Renderer
from .shared import coordinates, ensure_uniform, share, verify_groups
from .support import segment


def add_options(parser):
    parser.add_argument(
        "--cache-schedule",
        action="store_true",
        help="Reuse matching position and timestep embeddings of the frozen model",
    )
    parser.add_argument(
        "--cache-reference",
        action="store_true",
        help="Cache a byte-verified image projection in the current session",
    )
    parser.add_argument(
        "--prepared-audio",
        choices=["cached", "graph"],
        help="Reuse only verified filters and full silent windows",
    )
    parser.add_argument(
        "--swap-cues", action="store_true", help="Avoid the fourth prompt bank"
    )
    parser.add_argument(
        "--reuse-history",
        choices=["plain", "mixed", "single"],
        help="Reuse projections outside the shape-sensitive sampler layers",
    )
    parser.add_argument(
        "--workspace",
        action="store_true",
        help="Share scratch between the front graph and its serialized continuation",
    )
    parser.add_argument(
        "--affine",
        action="store_true",
        help="Fuse video modulation and residuals with two BF16 roundings",
    )
    parser.add_argument(
        "--av-rows",
        action="store_true",
        help="Reuse a single cross-branch gate and project the video shift with the scale",
    )
    parser.add_argument("--fused-rms", action="store_true")
    parser.add_argument(
        "--rotate",
        action="store_true",
        help="Use the verified BF16 split RoPE kernel too",
    )
    prompt = parser.add_mutually_exclusive_group()
    prompt.add_argument("--freeze-text", action="store_true")
    prompt.add_argument(
        "--cue-cache",
        action="store_true",
        help="Stage K/V on each verified quiet, onset or speaking change",
    )
    parser.add_argument(
        "--group-rows",
        action="store_true",
        help="Broadcast one modulation row per verified uniform chunk",
    )
    parser.add_argument(
        "--shared",
        action="store_true",
        help="Reuse identical rotary layouts and uniform modulation rows",
    )
    parser.add_argument(
        "--normalized-text",
        action="store_true",
        help="Include text key normalization in the constant projection",
    )


def streaming_options(parser):
    add_options(parser)
    parser.add_argument(
        "--pixels",
        action="store_true",
        help="Check the fused VAE in the checkpoint and call paths",
    )


def streaming(args):
    result = configured(args)
    if args.pixels:
        from .pixels import PixelFusion

        result.pixels = PixelFusion()
    return result


def configured(args, *, projected=False):
    if args.rotate and not args.fused_rms:
        raise ValueError("--rotate requires --fused-rms")
    norm = None
    if args.fused_rms:
        from .rms import ExactNorm

        norm = ExactNorm(rotate=args.rotate)
    return GraphEngine(
        projected,
        reuse_history=args.reuse_history,
        prepared_audio=args.prepared_audio,
        schedule=args.cache_schedule,
        cache_reference=args.cache_reference,
        group_rows=args.group_rows,
        affine=args.affine,
        av_rows=args.av_rows,
        workspace=args.workspace,
        norm=norm,
        freeze_text=args.freeze_text,
        cue_cache=args.cue_cache,
        swap_cues=args.swap_cues,
        normalized_text=args.normalized_text,
        shared=args.shared,
    )


def transfer(dst, src):
    if isinstance(src, torch.Tensor):
        if dst is None:
            return src.clone()
        if dst.shape != src.shape or dst.dtype != src.dtype or dst.device != src.device:
            raise ValueError("Graph tensor signature changed")
        dst.copy_(src)
        return dst
    if isinstance(src, tuple):
        if dst is not None and len(dst) != len(src):
            raise ValueError("Graph tuple changed")
        return tuple(
            transfer(None if dst is None else dst[i], x) for i, x in enumerate(src)
        )
    if dst is not None and dst != src:
        raise ValueError("Graph mode changed")
    return src


def arguments(old, src, cache):
    values = {}
    for field in fields(src):
        name = field.name
        value = getattr(src, name)
        if name == "ar_feature_cache":
            values[name] = cache
            continue
        prev = None if old is None else getattr(old, name)
        if old is not None and ((prev is None) != (value is None)):
            raise ValueError("Graph optional tensor changed")
        values[name] = transfer(prev, value)
    return replace(src, **values) if old is None else old


def bank(dst, src):
    if dst is None:
        return {k: tuple(x.clone() for x in v) for k, v in src.items()}
    if dst.keys() != src.keys():
        raise ValueError("Incompatible projected history")
    for k, pair in src.items():
        transfer(dst[k], pair)
    return dst


def snapshot(dst, src, *, shared=False):
    if hasattr(src, "video_bank"):
        dst.video_bank = bank(getattr(dst, "video_bank", None), src.video_bank)
    elif hasattr(dst, "video_bank"):
        raise ValueError("Cannot reuse an incompatible snapshot")
    if hasattr(src, "projections"):
        # Projected history completely replaces ARBlockFeatureCache on the
        # suffix. The stock reuse method allocates empty per-layer objects.
        dst.projections = bank(getattr(dst, "projections", None), src.projections)
    else:
        new = not dst.block_caches
        if new:
            dst.block_caches = [type(block)() for block in src.block_caches]
        pe = {}
        seen = {}
        for before, after in zip(src.block_caches, dst.block_caches, strict=True):
            for name, value in vars(before).items():
                prior = getattr(after, name)
                if shared and value is not None and name.endswith("_history_pe"):
                    key = coordinates(value)
                    if new:
                        # The issued checkpoint owns a single independent
                        # clone for each distinct positional input.
                        if key not in pe:
                            pe[key] = transfer(None, value)
                        setattr(after, name, pe[key])
                        continue
                    address = coordinates(prior)
                    if address in seen:
                        if seen[address] != key:
                            raise ValueError("Position sharing changed after capture")
                        continue
                    seen[address] = key
                setattr(after, name, transfer(prior, value))
    dst.populated = True


class GraphEngine(Engine):
    def __init__(
        self,
        projected=False,
        *,
        norm=None,
        freeze_text=False,
        cue_cache=False,
        swap_cues=False,
        normalized_text=False,
        shared=False,
        group_rows=False,
        affine=False,
        av_rows=False,
        workspace=False,
        reuse_history=None,
        prepared_audio=None,
        schedule=False,
        cache_reference=False,
    ):
        super().__init__(projected=projected)
        if reuse_history and (projected or not shared):
            raise ValueError("Selective history requires shared positions only")
        self.reuse_history = reuse_history
        self.interval_cue = None
        self.selective = None
        self.splice = None
        self.prepared_audio = prepared_audio
        self.audio_path = None
        self.schedule_enabled = schedule
        self.cache_reference = cache_reference
        self.embedding_cache = None
        self.window = 16
        self.norm = norm
        self.shared = shared
        if group_rows and not shared:
            raise ValueError("Group modulation requires shared graph mode")
        self.group_rows = group_rows
        self.workspace = None
        if workspace:
            from .workspace import Workspace

            if not shared or projected:
                raise ValueError(
                    "Workspace requires shared positions without projected history"
                )
            self.workspace = Workspace()
        if av_rows and not affine:
            raise ValueError("AV sharing requires --affine")
        self.av_rows = av_rows
        self.affine = None
        self.priming = False
        if affine:
            from .affine import Modulation

            if not group_rows or norm is None:
                raise ValueError(
                    "Fused video modulation requires --group-rows and --fused-rms"
                )
            self.affine = Modulation(norm.modulation)
        if freeze_text and cue_cache:
            raise ValueError("Choose one text cache")
        self.freeze_text = freeze_text or cue_cache
        self.cue_cache = cue_cache
        self.swap = None
        if swap_cues:
            from .exchange import Exchange

            if not cue_cache:
                raise ValueError("Cue exchange requires --cue-cache")
            self.swap = Exchange
        self.slots = None
        self.quiet_variant = "quiet"
        self.shift = None
        self.normalized_text = normalized_text
        self.replays = 0
        self.eager = 0
        if normalized_text and not self.freeze_text:
            raise ValueError("Text normalization requires a fixed context")
        self.text = None
        self.borrowed_text = False
        self.eligible = False
        self.branches = {}
        self.capturing = False
        self.model = None

    def select(self, b, profile):
        if self.model is not b.modules.transformer.velocity_model:
            raise ValueError("A graph is tied to its original model")
        profile = b.warm_profile or profile
        # A new prompt or schedule always bypasses cached projections.
        self.eligible = not self.freeze_text or (
            profile in self.prompts
            and b.sigmas is self.schedule
            and b.prompt_contexts[profile] is self.prompts[profile]
        )
        if self.eligible and self.slots is not None:
            if self.interval_cue is not None:
                self.interval_cue.select(profile)
            self.slots.stage(self.quiet_variant if profile == "quiet" else profile)

    def stats(self):
        return {
            **(
                self.embedding_cache.stats() if self.embedding_cache is not None else {}
            ),
            **(self.audio_path.counters() if self.audio_path is not None else {}),
            **({"pixel_calls": self.pixels.summary()} if self.pixels else {}),
            "replays": self.replays,
            "eager": self.eager,
            "shared_text": self.borrowed_text,
            "text_bytes": 0
            if self.borrowed_text
            else (self.text.bytes if self.text else 0)
            + (self.slots.bytes if self.slots else 0),
            "cue_switches": self.slots.switches if self.slots else 0,
            "fast_continuations": self.workspace.hits if self.workspace else 0,
            "restored_copies": self.workspace.restores if self.workspace else 0,
        }

    @contextmanager
    def capture_text(self, b):
        if not self.freeze_text:
            yield
            return
        from realtime.gpu.prompt_cache import FixedPromptCache

        blocks = self.model.transformer_blocks
        self.schedule = b.sigmas
        names = ("speaking", "quiet", "onset") if self.cue_cache else ("speaking",)
        self.prompts = {name: b.prompt_contexts[name] for name in names}
        slots = [
            (module, name, getattr(module, name))
            for block in blocks
            for module in (block.attn2, block.audio_attn2)
            for name in ("to_k", "to_v", "k_norm")
        ]
        try:
            if self.normalized_text:
                for attn, key, _ in slots:
                    if key == "k_norm":
                        attn.to_k = torch.nn.Sequential(attn.to_k, attn.k_norm)
                        attn.k_norm = torch.nn.Identity()
            b.prompt_cache = self.text = FixedPromptCache(
                blocks, len(b.sigmas) - 1, names
            )
            bound = [
                getattr(module, key) for module, key, _ in slots if key != "k_norm"
            ]
            if bound != self.text.projections:
                raise ValueError("Unexpected prompt projection order")
            yield
        finally:
            b.prompt_cache = None
            for module, name, original in slots:
                setattr(module, name, original)

    def prime(self, b, *, reclaim=False, text_owner=None):
        """Run off the live path with the sampler attached, then rewind."""
        if b.chunk_index < 2 or self.branches or b.prompt_cache is not None:
            raise ValueError(
                "Prime once with steady-state history and no external text cache"
            )
        self.embedding_cache = None
        self.model = b.modules.transformer.velocity_model
        self.evaluations = len(b.sigmas) - 1
        if self.reuse_history:
            from .selective import HistoryReuse

            if (
                self.shift is not None
                or (
                    self.enhance is not None
                    and not getattr(self.enhance, "preserves_projections", False)
                )
                or self.read_anchor is not None
            ):
                raise ValueError(
                    "This cache requires unmodified projections and coordinates"
                )
            self.selective = HistoryReuse(
                self.model,
                self.reuse_history,
                steps=len(b.sigmas) - 1,
                bare=getattr(self, "bare_control", False),
            )
            if self.reuse_history == "single":
                self.splice = self.selective.splice
        saved = f.take(b)
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        self.priming = True
        try:
            from .share_text import borrow

            context = (
                self.capture_text(b)
                if text_owner is None
                else borrow(self, b, text_owner)
            )
            with torch.cuda.stream(side), context:
                quiet = np.zeros((self.window + 7) * f.FS, np.int16)
                for i in range(3):
                    self.capturing = i == 2
                    if reclaim and self.capturing:
                        # Several independent comparison graphs occupy this
                        # worker. Give the next private pool room to grow.
                        # No work or allocation changes during playback.
                        import gc

                        side.synchronize()
                        gc.collect()
                        torch.cuda.empty_cache()
                    ctx = (
                        self.norm.install(capture=self.capturing)
                        if self.norm is not None
                        else nullcontext()
                    )
                    with ctx:
                        profiles = (
                            self.prompts
                            if self.cue_cache and i == 0 and not self.borrowed_text
                            else ("speaking",)
                        )
                        for name in profiles:
                            f.put(b, saved)
                            renderer = Renderer(b, engine=self)
                            for _ in range(32 // self.window):
                                renderer.render(quiet, 1, name)
                    if i == 0 and self.text is not None and not self.borrowed_text:
                        self.text.freeze()
                        if self.cue_cache:
                            self.slots = CueSlots(
                                self.text, self.prompts, swap=self.swap
                            )
                side.synchronize()
        finally:
            self.capturing = False
            self.priming = False
            torch.cuda.current_stream().wait_stream(side)
            f.put(b, saved)
        if len(self.branches) != 32 // self.window or any(
            len(v.calls) != len(b.sigmas) - 1 for v in self.branches.values()
        ):
            raise RuntimeError("Incomplete graph set")
        if self.norm is not None and not self.norm.verified:
            raise RuntimeError("None of the normalization sites qualified")
        if self.prepared_audio is not None:
            from .prepared import Prepared

            self.audio_path = Prepared.prime(b, graph=self.prepared_audio == "graph")
        if self.schedule_enabled:
            from .schedule_cache import Schedule

            self.embedding_cache = Schedule(self.model, steps=len(b.sigmas) - 1)
        self.replays = self.eager = 0
        if self.workspace:
            self.workspace.clear()
            self.workspace.hits = self.workspace.restores = 0

    def prepare(self, cache, key, left, q, k, v):
        if self.selective is not None:
            return self.selective.attend(cache, key, left, q, k, v)
        return super().prepare(cache, key, left, q, k, v)

    def compute(self, step, run, video, audio, cache, prefix, result):
        if (
            self.interval_cue is not None
            and self.slots is not None
            and video.x.shape[1] == 3 * VIDEO_TOKENS
        ):
            if self.window != 16:
                raise ValueError("Use the ordinary 16-tick projection path")
            with self.interval_cue.install(self.model, self.slots, step):
                return self._project(step, run, video, audio, cache, prefix, result)
        return self._project(step, run, video, audio, cache, prefix, result)

    def _project(self, step, run, video, audio, cache, prefix, result):
        if self.selective is None or video.x.shape[1] != 3 * VIDEO_TOKENS:
            return super().compute(step, run, video, audio, cache, prefix, result)
        if not step and prefix is None:
            cache.video_bank = {}
        value = run(video, audio, cache, prefix, result)
        if prefix is None:
            self.selective.finish(cache, step)
        return value

    def execute(self, step, run, stop, video, audio, cache, prefix, result):
        if self.priming and not self.capturing and self.affine is not None:
            reuse = bool(step or prefix is not None)
            if reuse:
                ensure_uniform(video, audio)
            else:
                verify_groups(video.timesteps, VIDEO_TOKENS)
            with share(
                uniform=reuse,
                text=False,
                groups=None if reuse else video.timesteps,
                fused=self.affine,
                cross=self.av_rows,
            ):
                return super().execute(
                    step, run, stop, video, audio, cache, prefix, result
                )
        # Startup is short a history block. Eager execution there has the
        # same math and never shares a graph with a different shape.
        if (
            not self.eligible
            or video.x.shape[1] != 3 * VIDEO_TOKENS
            or (not self.capturing and not self.branches)
        ):
            self.eager += 1
            return super().execute(step, run, stop, video, audio, cache, prefix, result)
        if stop is not None and getattr(self, "serial_windows", False):
            raise ValueError("Serial captures require atomic windows")
        if stop is not None and stop.is_set():
            raise RenderAborted
        suffix = prefix is not None
        tokens = getattr(prefix, "held_tokens", None) if suffix else 0
        if tokens is None:
            tokens = prefix[0, 0][0].shape[1]
        index = 0 if self.window == 32 else segment(self.window, tokens, VIDEO_TOKENS)
        if bool(index) != suffix:
            raise ValueError("Missing committed video prefix")
        reuse = bool(step or suffix)
        if self.shared and reuse:
            ensure_uniform(video, audio)
        if self.group_rows and not reuse:
            verify_groups(video.timesteps, VIDEO_TOKENS)
        if self.capturing and step == 0:
            self.branches[index] = SimpleNamespace(
                cache=history.worker.ARFeatureCache(), kv=None, out={}, calls={}
            )
        slot = self.branches[index]
        memory = self.workspace
        if step == 0 and memory is not None:
            if suffix and self.capturing:
                # The back reads the fixed graph-owned buffers in-place.
                # Every public checkpoint still receives independent copies.
                slot.cache = self.branches[0].cache
                slot.kv = self.branches[index - 1].out
            elif not suffix:
                memory.clear()
        if (
            suffix
            and step == 0
            and (memory is None or not memory.acquire(cache, prefix))
        ):
            snapshot(slot.cache, cache, shared=self.shared)
            slot.kv = bank(slot.kv, prefix)
            if memory is not None:
                memory.record(cache, prefix)
        if self.capturing:
            v = arguments(None, video, slot.cache)
            a = arguments(None, audio, slot.cache)
            graph = torch.cuda.CUDAGraph()
            context = (
                share(
                    uniform=reuse,
                    shift=self.shift if reuse else None,
                    fused=self.affine,
                    cross=self.av_rows,
                    text=self.freeze_text,
                    groups=v.timesteps if self.group_rows and not reuse else None,
                )
                if self.shared
                else nullcontext()
            )
            # Optional research mode. Only solver steps inside a single
            # uninterrupted window run in fixed, serial order. Never share
            # the front and back pools across a rollback.
            pool = None
            if getattr(self, "serial_windows", False):
                if stop is not None:
                    raise ValueError("Serial captures require atomic windows")
                if step:
                    pool = slot.calls[0][0].pool()
            with (
                context,
                torch.cuda.graph(graph, pool=pool, stream=torch.cuda.current_stream()),
            ):
                outputs = self.compute(step, run, v, a, slot.cache, slot.kv, slot.out)
            slot.calls[step] = (graph, v, a, outputs)
        else:
            graph, v, a, outputs = slot.calls[step]
            arguments(v, video, slot.cache)
            arguments(a, audio, slot.cache)
        graph.replay()
        self.replays += 1
        if not suffix:
            cache.populated = True
        # No persistent output is needed until the last Euler evaluation.
        if step + 1 < self.evaluations or self.window == 32:
            return outputs
        continuation = index + 1 < 32 // self.window
        if step and bool(slot.out) != (
            continuation or getattr(self, "save_eight", False)
        ):
            raise ValueError("Missing or unexpected continuation")
        if step and not suffix:
            defer = getattr(memory, "defer", None)
            if defer is not None and defer(cache, result, slot):
                return outputs
            snapshot(cache, slot.cache, shared=self.shared)
        if step and slot.out:
            # A fresh prefix is needed after every non-final segment.
            # Suffix branches read old AR features without modifying them.
            result.update(bank(None, slot.out))
            if continuation and memory is not None:
                memory.record(cache, result)
        return outputs
