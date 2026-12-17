"""Hold the whole-window renderer fixed while varying Euler nodes and the adapter."""

from contextlib import contextmanager

from .generalization import SEED

BASE = (1.0, 0.98125, 0.909375, 0.421875, 0.0)
KEEP = {"late": (0, 2, 3, 4), "early": (0, 1, 2, 4), "bare": (0, 2, 4)}
VARIANTS = {
    f"grid{code}{name}": (ref, name)
    for code, ref in zip(("a", "b"), SEED, strict=True)
    for name in KEEP
}
DESIGN = {
    job: (ref, len(KEEP[mode]) - 1, ("adaptive",))
    for job, (ref, mode) in VARIANTS.items()
}


def levels(job):
    _, name = VARIANTS[job]
    return tuple(BASE[k] for k in KEEP[name])


@contextmanager
def unadapted(b, args):
    import fixed as f
    import torch
    from adapters import STUDENT_SIGMAS, TEACHER_SIGMAS

    if (
        tuple(TEACHER_SIGMAS) != BASE
        or tuple(STUDENT_SIGMAS) != levels("gridabare")
        or args.native_steps != len(args.schedule) - 1
        or tuple(args.schedule) != levels(args.family)
        or args.adapter
        or b.prompt_cache is not None
    ):
        raise ValueError("Wrong sampler or cache")
    # The base checkpoint has never received the two-step hooks in this process.
    saved = b.sigmas
    try:
        b.sigmas = torch.tensor(args.schedule, device=b.device, dtype=torch.float32)
        b._warm_history_shapes()
        b.reset()
        f.write("schedule.json", {"levels": b.sigmas.tolist(), "adapter": False})
        yield
        if not torch.equal(
            b.sigmas,
            torch.tensor(levels(args.family), device=b.device, dtype=torch.float32),
        ):
            raise RuntimeError("Unexpected sampler mutation")
    finally:
        b.sigmas = saved
        b.reset()
