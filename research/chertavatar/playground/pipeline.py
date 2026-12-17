"""Bounded CPU postprocessing for the recorded test. No CUDA calls off the owner thread."""

from concurrent.futures import ThreadPoolExecutor


def pipeline(blocks, finish):
    """Render N+1 on this thread while finishing N on a single CPU worker."""
    with ThreadPoolExecutor(max_workers=1, thread_name_prefix="clip-post") as pool:
        pending = None
        for block in blocks:
            # Render one block ahead at most. Drain before reusing the tracker.
            if pending is not None:
                pending.result()
            pending = pool.submit(finish, *block)
        if pending is not None:
            pending.result()


def overlap(blocks):
    """Wall time shared by a CPU stage and later renders, in milliseconds.

    Exclude the last CPU stage because it has no observed successor.
    The renderer interval includes dispatch, synchronization and readback.
    """
    total = shared = 0.0
    for i, block in enumerate(blocks[:-1]):
        start = block["cpuStartMs"]
        end = start + block["cpuMs"]
        total += block["cpuMs"]
        for later in blocks[i + 1 :]:
            begin = later["renderStartMs"]
            if begin >= end:
                break
            shared += max(0, min(end, begin + later["ms"]) - max(start, begin))
    return round(shared, 2), round(total, 2)
