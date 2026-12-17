"""Measure a conservative arithmetic budget for the original four-step graph.

Hooks record the actual shapes of only the two dense video MLP projections.
For each output include K products and K-1 additions. Exclude bias, history
queries in the floor estimate, attention, decoder and every audio operation.
This is a floor for this dense execution schedule, not a bound on other
algorithms or approximations. No timing is reported with hooks attached.
"""

from collections import Counter
from contextlib import ExitStack
from math import prod

from .intervals import write

PEAK = 1_979e12  # H100 SXM BF16 with sparsity. Intentionally optimistic.


def reduce(rows, steps, arms):
    expected = {(i, j) for i in range(48) for j in range(2)}
    groups = Counter()
    for i, j, ticks, inputs, outputs in rows:
        if not min(ticks, inputs, outputs) > 0:
            raise ValueError("Bad projection")
        groups[i, j] += 1
    if set(groups) != expected or set(groups.values()) != {steps * arms}:
        raise ValueError("Missing video projection")
    counts = Counter()
    for _, _, n, k, m in rows:
        counts[n, k, m] += 1
    for (n, k, m), count in sorted(counts.items()):
        operations = (2 * k - 1) * m * count
        # Both arms jointly must process the four new temporal codes once
        # per step. Omit the speculative tail, history and any extra rows.
        core = operations * (768 // arms)
        if n < 768 // arms:
            raise ValueError("More rows skipped than assumed")
        yield {
            "rows": n,
            "k": k,
            "m": m,
            "calls": count,
            "ops": operations * n,
            "current_ops": core,
            "optimistic_ms": core * 1000 / PEAK,
        }


def trace(b, rows):
    import torch

    def hook(i, j):
        def record(module, args, output):
            x = args[0]
            m, k = module.weight.shape
            if (
                module.weight.dtype != torch.bfloat16
                or x.dtype != torch.bfloat16
                or output.shape[-1] != m
                or x.shape[-1] != k
                or x.shape[:-1] != output.shape[:-1]
            ):
                raise ValueError("Projection shape or precision changed")
            rows.append((i, j, prod(x.shape[:-1]), k, m))

        return record

    context = ExitStack()
    try:
        for i, layer in enumerate(
            b.modules.transformer.velocity_model.transformer_blocks
        ):
            for j, proj in enumerate((layer.ff.net[0].proj, layer.ff.net[2])):
                context.enter_context(proj.register_forward_hook(hook(i, j)))
        return context
    except BaseException:
        context.close()
        raise


def main():
    import fixed as f
    import torch

    from .baseline import digest, measure, pose, solver
    from .sequence import signal

    b = f.start()
    stats = []
    with torch.inference_mode(), solver(b, 4):
        state, _, _ = pose(b, "call07", 314598)
        x = signal(4)
        for label, arms in [("native", 1), ("split", 2)]:
            h, y, _ = measure(b, state, x, 0, label, None)
            readings = []
            with trace(b, readings):
                check, v, _ = measure(b, state, x, 0, label, None)
            if digest(h) != digest(check) or f.hasharr(y) != f.hasharr(v):
                raise ValueError("Instrumented call changed the trajectory")
            for r in reduce(readings, 4, arms):
                stats.append({"arm": label, **r})
    write(f.ROOT / "work.csv", stats)
    f.write("complete.json", {"rows": len(stats), "peak_bf16": PEAK})


if __name__ == "__main__":
    main()
