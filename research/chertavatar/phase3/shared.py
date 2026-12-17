"""Remove layer-invariant work within one transformer call.

No tensors survive into another call here. Only identity of storage and
layout is sufficient for sharing a positional view. Never infer equality
from shape or from a similar previous chunk.
"""

from contextlib import ExitStack, contextmanager
from dataclasses import replace
from unittest.mock import patch

import torch

from .affine import MapRows


def layout(x):
    return x.data_ptr(), x.shape, x.stride(), x.device, x.dtype


def coordinates(pe):
    return None if pe is None else tuple(layout(x) for x in pe)


def ensure_uniform(video, audio):
    """Only the current block may collapse to one modulation row."""
    for args in (video, audio):
        x = args.timesteps[:, args.ar_current_slice]
        if x.shape[1] == 0 or not torch.equal(x, x[:, :1].expand_as(x)):
            raise ValueError("Variable current timesteps require the ordinary graph")


def verify_groups(timesteps, tokens):
    """Check each history chunk and the current chunk independently."""
    if timesteps.ndim != 3 or timesteps.shape[:2] != (1, 3 * tokens) or tokens <= 0:
        raise ValueError("Expected two history groups and one current group")
    groups = timesteps.unflatten(1, (3, tokens))
    if not torch.equal(groups, groups[:, :, :1].expand_as(groups)):
        raise ValueError("Nonuniform per-token schedule")


class GroupRows:
    """Broadcast one row per chunk for the three modulation operations.

    The vendored blocks use only 1 + scale, value * gate and value + shift.
    Resolve these operations during graph capture without materializing
    a token-length scale, shift or gate. Other arithmetic fails closed.
    """

    def __init__(self, rows, tokens):
        self.rows = rows
        self.tokens = tokens

    def apply(self, op, value):
        if value.shape != (1, 3 * self.tokens, self.rows.size(-1)):
            raise ValueError("Unexpected modulation layout")
        blocks = value.unflatten(1, (3, self.tokens))
        return op(blocks, self.rows.unsqueeze(2)).flatten(1, 2)

    def __rmul__(self, x):
        return self.apply(torch.mul, x)

    def __radd__(self, x):
        if isinstance(x, int) and x == 1:
            return GroupRows(1 + self.rows, self.tokens)
        return self.apply(torch.add, x)


class CrossRows:
    """Two AV directions share a per-solver-step modulation in each layer.

    Bind the four scale/shift rows and the gate once. Only an exact second
    use of the same input objects in this block can consume the second pair.
    Neither the normalized audio nor the video activation is shared here.
    In the continuation path video can change between the two reads.
    """

    def __init__(self, kernel):
        self.kernel = kernel
        self.pending = {}
        self.counters = {2048: 0, 4096: 0}

    def read(
        self, block, table, batch, timestep, gate, indices, num_scale_shift_values=4
    ):
        width = table.shape[-1]
        if (
            batch != 1
            or num_scale_shift_values != 4
            or width not in self.counters
            or table.shape != (5, width)
            or timestep.shape != (1, 1, 4 * width)
            or gate.shape != (1, 1, width)
        ):
            raise ValueError("Expected one cross-attention modulation per block")
        key = (id(block), width)
        if indices == slice(0, 2):
            if key in self.pending:
                raise ValueError("A cross-attention read was not consumed")
            scale, shift, scale2, shift2 = block.get_ada_values(
                table[:4], 1, timestep, slice(0, 4)
            )
            (gate_value,) = block.get_ada_values(table[4:], 1, gate, slice(None))
            self.pending[key] = (table, timestep, gate, scale2, shift2, gate_value)
        elif indices == slice(2, 4) and key in self.pending:
            tb, ts, g, scale, shift, gate_value = self.pending.pop(key)
            if table is not tb or timestep is not ts or g is not gate:
                raise ValueError("Mismatched AV modulation inputs")
            self.counters[width] += 1
        else:
            raise ValueError("Unknown order of cross-attention directions")
        if width == 4096:
            return MapRows(self.kernel, scale), MapRows(self.kernel, shift), gate_value
        return scale, shift, gate_value

    def finish(self, count):
        if self.pending or set(self.counters.values()) != {count}:
            raise ValueError("Incomplete AV modulation reads")


@contextmanager
def share(*, uniform, text, groups=None, shift=None, fused=None, cross=False):
    """Install only while recording the fixed-shape graph."""
    from ltx_core.model.transformer import model, transformer

    old_slice = model._slice_transformer_args
    old_join = transformer._cat_cached_rope
    positions = {}
    reads = 0
    compact_calls = 0
    current_rows = None
    calls_before = fused.calls if fused is not None else None

    def modulate(block, scale_shift_table, batch_size, timestep, indices):
        nonlocal compact_calls
        if uniform and fused is not None and timestep is current_rows:
            values = original(block, scale_shift_table, 1, timestep, indices)
            return tuple(MapRows(fused, x) for x in values)
        if groups is None or timestep is not groups:
            return original(block, scale_shift_table, batch_size, timestep, indices)
        if batch_size != 1 or scale_shift_table.size(0) not in (6, 9):
            raise ValueError("Unknown timestep parameterization")
        size = groups.shape[1] // 3
        values = original(block, scale_shift_table, 1, timestep[:, ::size], indices)
        compact_calls += 1
        if fused is not None:
            return tuple(MapRows(fused, x) for x in values)
        return tuple(GroupRows(x, size) for x in values)

    def compact(args):
        nonlocal current_rows
        result = old_slice(args)
        reduced = result.timesteps[:, :1]
        if result.x.shape[-1] == 4096:
            current_rows = reduced
        return replace(result, timesteps=reduced)

    def join(previous, current):
        nonlocal reads
        rotate = (
            shift is not None
            and previous is not None
            and previous[0].shape == shift.shape
        )
        if rotate:
            reads += 1
        key = coordinates(previous), coordinates(current)
        if key not in positions:
            # Both inputs are views into graph-owned buffers. Keep the
            # original views alive for the duration of this capture.
            value = old_join(previous, current)
            positions[key] = (
                shift.apply(value) if rotate else value,
                previous,
                current,
            )
        return positions[key][0]

    def fixed_context(
        x,
        context,
        attn,
        q_shift,
        q_scale,
        q_gate,
        prompt_scale_shift_table,
        prompt_timestep,
        context_mask=None,
        norm_eps=1e-6,
    ):
        # FixedPromptProjection consumes its saved per-sigma K/V instead of
        # using context. Modulating that unused context repeats work 48 times.
        if not (attn.to_k.frozen and attn.to_v.frozen):
            raise RuntimeError("Prompt projections were not frozen")
        current = transformer.rms_norm(x, eps=norm_eps) * (1 + q_scale) + q_shift
        return attn(current, context=context, mask=context_mask) * q_gate

    with ExitStack() as scope:
        scope.enter_context(patch.object(transformer, "_cat_cached_rope", join))
        if groups is not None or fused is not None:
            cls = transformer.BasicAVTransformerBlock
            original = cls.get_ada_values
            scope.enter_context(patch.object(cls, "get_ada_values", modulate))
        if cross:
            if fused is None:
                raise ValueError("Cross attention reuse requires fused modulation")
            rows = CrossRows(fused)

            def cross_pair(block, *args, **kwargs):
                return rows.read(block, *args, **kwargs)

            scope.enter_context(patch.object(cls, "get_av_ca_ada_values", cross_pair))
        if uniform:
            scope.enter_context(patch.object(model, "_slice_transformer_args", compact))
        if text:
            scope.enter_context(
                patch.object(transformer, "apply_cross_attention_adaln", fixed_context)
            )
        yield
        if cross:
            rows.finish(48)
        expected = 48 * (8 if cross else 6)
        if fused is not None and fused.calls - calls_before != expected:
            raise ValueError(
                f"Expected all {expected} modulation operations, got {fused.calls - calls_before}"
            )
        if shift is not None and reads != 48:
            raise ValueError(f"Expected exactly 48 video cache reads, got {reads}")
        if groups is not None and compact_calls != 48 * 3:
            raise ValueError(
                f"Expected three video modulations in each block, got {compact_calls}"
            )
