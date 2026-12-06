"""Bound a cancellation quarantine without guessing that output is safe again."""

import time


class OutputRecovery:
    def __init__(self, timeout_seconds=5.0, clock=time.monotonic):
        if not 1 <= timeout_seconds <= 15:
            raise ValueError("Recovery deadline must be bounded to 1–15 seconds")
        self.timeout = timeout_seconds
        self.clock = clock
        self.started = None
        self.expired = False
        self.sequence = 0
        self.reason = None

    def begin(self):
        # Repeated cancellation must neither reopen audio nor extend quarantine.
        if self.started is not None or self.expired:
            return
        self.sequence += 1
        self.started = self.clock()
        self.expired = False
        self.reason = "waiting_for_output_boundary"

    def legacy_quiet_release(self):
        # This records existing behavior; it does not certify a provider boundary.
        if self.poll():
            return False
        self.started = None
        self.reason = "legacy_quiet_gap_release_unverified"
        return True

    def poll(self):
        if self.started is not None and self.clock() - self.started >= self.timeout:
            self.expired = True
            self.reason = "output_boundary_timeout"
        return self.expired

    def snapshot(self):
        return {
            "sequence": self.sequence,
            "pending": self.started is not None,
            "expired": self.poll(),
            "reason": self.reason,
            "resume_verified": False,
            "timeout_seconds": self.timeout,
        }
