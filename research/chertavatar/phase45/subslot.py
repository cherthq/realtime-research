"""Admission for a packet with silence before its first word."""


def need(available, look, here, following, packet):
    # Need to cover two adjacent visual packets. The next can render
    # once both required PCM and the exclusive GPU owner are available.
    if (
        available < 16 + look
        or look not in (0, 3, 7)
        or min(here, following, packet) < 0
    ):
        raise ValueError("Incomplete two-packet timing")
    after = max(0.0, 32 + look - available)
    wait = after * 0.04 + packet if after > 0 else 0
    # Allow 120 ms service jitter on the first render and 160 ms
    # wire exposure on the second. An encode takes 25 ms per pair.
    cover = max(here + 0.12, wait) + following + 0.025 + 0.16 - 0.64
    return max(here + 0.12 + 0.025 + 0.04, cover)


def substitute(plan, r, clock, rates, now):
    """Only spend a slot already assigned to generate listening frames."""
    from .sequence import FS

    if (
        not plan
        or plan[1]
        or plan[2]
        or not r.allow_replacement
        or not r.sent.position
        or clock.valid < 3
        or clock.at is None
        or not 0 <= now - clock.at <= 0.125
        or any(item.item.speech_samples for item in r.queue)
    ):
        return plan
    source = r.worker.buffer
    if source.position or not source.receiving:
        return plan
    missing = 23 * FS - len(source.samples)
    listen = (missing + FS - 1) // FS
    if not 1 <= listen <= 8:
        return plan
    edge = plan[0]
    if r.look != 7 or not edge.position:
        raise ValueError("Partial slot needs an ordinary warm start")
    lead = (edge.position - r.published) / (FS * 25) - (now - clock.at)
    cost = rates if (edge.position // FS - 25) % 32 == 0 else rates[::-1]
    budget = need((len(source.samples) + listen * FS) / FS, 7, *cost, 0.08)
    if budget > lead:
        return plan
    return edge, True, listen
