"""Opt-in publisher in the standard CLI-owned room; no BYOR callback or SDK fork.

The silent CLI agent continues owning dispatch and teardown. Its authenticated
request binds the exact bridge identity. This API never deletes the CLI room.
"""

import asyncio
import os
from fastapi import APIRouter, Header, HTTPException, Request
from livekit import api
from pydantic import BaseModel, ConfigDict, Field
from realtime.start_receipts import StartReceipts


class PairSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")
    port: int = Field(ge=1024, le=65535)
    token: str = Field(pattern=r"^[a-f0-9]{64}$", repr=False)


class DirectRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    room: str = Field(min_length=1, max_length=200, pattern=r"^[\w.-]+$")
    caller: str = Field(pattern=r"^chert-bridge-[\w.-]{1,180}$")
    control: str = Field(min_length=1, max_length=200, pattern=r"^[\w.-]+$")
    video: bool = True
    paired: PairSpec | None = None


def bind_worker(worker, request, session_id):
    worker.room_name = request.room
    worker.caller_identity = request.caller
    worker.publisher_identity = "chert-avatar-" + session_id
    worker.publisher_is_agent = True
    worker.owns_room = False
    worker.publish_video = request.video
    worker.caller_video_enabled = request.video and worker.settings.camera_vision
    if request.paired:
        worker.paired_handoff = request.paired.model_dump()
        worker.recording_publisher_identity = request.control


async def verify_room(settings, body, *, settle_seconds=1.0):
    async with api.LiveKitAPI(
        settings.livekit_url,
        settings.livekit_api_key,
        settings.livekit_api_secret.get_secret_value(),
    ) as client:

        async def settled():
            deadline = asyncio.get_running_loop().time() + settle_seconds
            while True:
                result = await client.room.list_participants(
                    api.ListParticipantsRequest(room=body.room)
                )
                participants = {p.identity: p for p in result.participants}
                if (
                    body.caller == body.control
                    or body.caller not in participants
                    or body.control not in participants
                ):
                    raise HTTPException(
                        409, "CLI control and expected bridge must already be connected"
                    )
                busy = {
                    ident: p
                    for ident, p in participants.items()
                    if ident != body.caller and p.tracks
                }
                if (
                    body.paired
                    and set(busy) == {body.control}
                    and all(
                        t.name in {"paired-audio", "paired-video"}
                        for t in busy[body.control].tracks
                    )
                ):
                    return
                if not busy:
                    return
                # RTC's unpublish acknowledgement can precede the room-service
                # snapshot. Wait only for this control participant's retiring
                # queue tracks; never accept or wait on another avatar publisher.
                retiring = set(busy) == {body.control} and all(
                    t.name in {"queue-audio", "queue-video"}
                    for t in busy[body.control].tracks
                )
                if not retiring or asyncio.get_running_loop().time() >= deadline:
                    raise HTTPException(
                        409, "CLI room already has another media publisher"
                    )
                await asyncio.sleep(0.05)

        await asyncio.wait_for(settled(), 4)


def install(app, manager, configuration, settings, *, verify=verify_room):
    receipts = StartReceipts()
    router = APIRouter(prefix="/api/facetime/direct")

    async def create(body):
        await verify(settings, body)
        selected = await app.state.voices.resolve_for_call(configuration.avatar_id)
        session = await manager.create(
            configuration.avatar_id,
            selected,
            "avatarforever",
            on_reserved=lambda s: bind_worker(s.worker, body, s.id),
        )
        return dict(
            id=session.id,
            session_key=session.key,
            transport="paired" if body.paired else "direct",
            publisher_identity=session.worker.publisher_identity,
        )

    async def run(body, request, key, recover):
        configuration.authorize_selection(request)
        if body.paired and os.environ.get("CHERT_ENABLE_PAIRED_HANDOFF") != "1":
            raise HTTPException(409, "Paired handoff is not enabled on this host")
        # Include pinned selectors in replay identity; never reallocate on recovery.
        payload = {
            **body.model_dump(),
            "selection": configuration.character_selection.get(),
        }
        result = await receipts.run(
            key, payload, None if recover else lambda: create(body)
        )
        session = manager.sessions.get(result["id"])
        if session is None or session.ended:
            raise HTTPException(410, "That call has ended")
        return result

    @router.post("/start", status_code=201)
    async def start(
        body: DirectRequest, request: Request, x_start_key: str = Header(default="")
    ):
        return await run(body, request, x_start_key, False)

    @router.post("/recover", status_code=201)
    async def recover(
        body: DirectRequest, request: Request, x_start_key: str = Header(default="")
    ):
        return await run(body, request, x_start_key, True)

    app.router.routes[:0] = router.routes
    return receipts.close
