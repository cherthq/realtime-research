"""Bounded content-free stage traces. Never label these handset latency."""

from collections import deque
import time


class ConversationTiming:
    def __init__(self, clock=time.monotonic):
        self.clock = clock
        self.received_samples = 0
        self.sent_samples = 0
        self.receive = deque(maxlen=3000)
        self.sent = deque(maxlen=3000)
        self.endpoint = None
        self.callers = {}
        self.rows = deque(maxlen=60)

    def microphone(self, samples_48k):
        start = self.received_samples / 48
        self.received_samples += samples_48k
        self.receive.append((start, self.received_samples / 48, self.clock()))

    def uplink(self, samples_24k):
        if samples_24k <= self.sent_samples:
            return
        self.sent.append((self.sent_samples / 24, samples_24k / 24, self.clock()))
        self.sent_samples = samples_24k

    @staticmethod
    def locate(marks, ms):
        # Packet completion timestamp minus the endpoint's offset in that packet.
        for start, end, stamp in marks:
            if start <= ms <= end:
                return stamp - (end - ms) / 1000
        return None

    def caller(self, end_ms, *, utterance_id=None, start_ms=None):
        ident = str(utterance_id if utterance_id is not None else end_ms)
        previous = self.callers.get(ident)
        if previous and end_ms <= previous["end_ms"]:
            return
        self.endpoint = dict(
            id=ident,
            end_ms=end_ms,
            start=self.locate(self.sent, start_ms) if start_ms is not None else None,
            received=self.locate(self.receive, end_ms),
            sent=self.locate(self.sent, end_ms),
            asr=self.clock(),
        )
        self.callers[ident] = self.endpoint
        while len(self.callers) > 120:
            del self.callers[next(iter(self.callers))]
        self._associate()

    def response(self, epoch, greeting=False, *, received_at=None, admitted_at=None):
        self.rows.append(
            dict(
                epoch=epoch,
                kind="greeting" if greeting else "reply",
                endpoint=None,
                first_provider_audio=self.clock()
                if received_at is None
                else received_at,
                admitted_at=self.clock() if admitted_at is None else admitted_at,
                publication=None,
            )
        )
        self._associate()

    def _associate(self):
        # Recompute when late ASR arrives. Never carry the last question into
        # every subsequent output segment. These are application associations,
        # not provider response IDs or evidence of semantic relevance.
        used = set()
        for row in self.rows:
            row["endpoint"] = None
            row["association"] = "unassigned"
            if row["kind"] == "greeting":
                continue
            stamp = row["first_provider_audio"]
            eligible = [
                e
                for e in self.callers.values()
                if e["sent"] is not None
                and (e["start"] if e["start"] is not None else e["sent"]) <= stamp
            ]
            if not eligible:
                continue
            latest = max(eligible, key=lambda e: e["end_ms"])
            if latest["sent"] > stamp or latest["id"] in used:
                continue
            row["endpoint"] = latest
            row["association"] = "input_interval"
            used.add(latest["id"])

    def published(self, epoch, render_started=None, render_finished=None):
        for row in reversed(self.rows):
            if row["epoch"] == epoch and row["publication"] is None:
                row.update(
                    publication=self.clock(),
                    render_started=render_started,
                    render_finished=render_finished,
                )
                break

    def snapshot(self):
        def delta(a, b):
            return round((b - a) * 1000, 2) if a is not None and b is not None else None

        rows = []
        for row in self.rows:
            endpoint = row["endpoint"] or {}
            rows.append(
                dict(
                    epoch=row["epoch"],
                    kind=row["kind"],
                    caller_id=endpoint.get("id"),
                    association=row["association"],
                    provider_audio_to_admission_ms=delta(
                        row["first_provider_audio"], row["admitted_at"]
                    ),
                    recognized_endpoint_to_paired_publication_ms=delta(
                        endpoint.get("received"), row["publication"]
                    ),
                    input_queue_to_provider_ms=delta(
                        endpoint.get("received"), endpoint.get("sent")
                    ),
                    endpoint_sent_to_transcript_ms=delta(
                        endpoint.get("sent"), endpoint.get("asr")
                    ),
                    endpoint_sent_to_first_provider_audio_ms=delta(
                        endpoint.get("sent"), row["first_provider_audio"]
                    ),
                    provider_audio_to_render_start_ms=delta(
                        row["first_provider_audio"], row.get("render_started")
                    ),
                    first_chunk_render_ms=delta(
                        row.get("render_started"), row.get("render_finished")
                    ),
                    decoded_to_paired_publication_ms=delta(
                        row.get("render_finished"), row["publication"]
                    ),
                )
            )
        return dict(
            scope="server stages from ASR endpoint mapped to received PCM; excludes incoming network, native bridge and phone playout; not semantic response latency",
            turns=rows,
        )
