import asyncio
import json
from realtime.cancel_control import CancelControl


def test_lost_notice_is_retried_duplicate_receipt_is_idempotent():
    async def run():
        c = CancelControl()
        calls = []

        async def publish(payload):
            calls.append(json.loads(payload))
            if len(calls) == 1:
                raise OSError("lost")
            assert not c.receive(json.dumps(dict(type="cancel_ack", epoch=1)))
            assert c.receive(json.dumps(dict(type="cancel_ack", epoch=3)))

        await c.send(3, publish, delays=(0.001, 0.001, 0.001))
        assert len(calls) == 2 and c.ack.is_set()
        old = c.ack_ms
        assert c.receive(json.dumps(dict(type="cancel_ack", epoch=3)))
        assert c.ack_ms == old
        assert not c.receive("[]")
        assert not c.receive("x" * 1025)

    asyncio.run(run())


def test_missing_receipt_is_reported_not_fabricated():
    async def run():
        c = CancelControl()

        async def publish(_):
            pass

        await c.send(4, publish, delays=(0.001, 0.001))
        assert c.attempts == 2 and c.ack_ms is None

    asyncio.run(run())
