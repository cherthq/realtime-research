"""Authenticated SDK management routes; never expose through the public gateway."""

import asyncio
import base64
from io import BytesIO
import json

from fastapi import HTTPException, Request
from PIL import Image, ImageOps

from .characters import character_id
from .store import (
    InvalidConfiguration,
    MAX_BYTES,
    RevisionConflict,
    normalize_image,
    validate_prompt,
)


def record(runtime, character):
    result = {k: v for k, v in character.items() if k != "version"}
    version = character["version"]
    result["prompt"] = version.prompt
    result["image_sha256"] = version.image_sha256
    return result


async def body(request):
    payload = bytearray()
    async for chunk in request.stream():
        payload.extend(chunk)
        if len(payload) > MAX_BYTES * 4 // 3 + 20000:
            raise HTTPException(413, "Character image is too large")
    try:
        result = json.loads(payload)
    except (ValueError, UnicodeDecodeError):
        raise HTTPException(400, "Invalid JSON") from None
    if not isinstance(result, dict):
        raise HTTPException(422, "A character object is required")
    return result


def install_character_routes(app, runtime):
    @app.get("/api/avatar-config/characters")
    async def listing(request: Request):
        runtime.authorize(request)
        return {
            "characters": [record(runtime, item) for item in runtime.characters.list()]
        }

    @app.get("/api/avatar-config/characters/{ident}")
    async def read(ident: str, request: Request):
        runtime.authorize(request)
        try:
            item = runtime.characters.get(ident)
            result = record(runtime, item)
            # The phone's portrait Fill window, without changing the driving image.
            with Image.open(
                runtime.store.image_path(item["version"].image_sha256)
            ) as image:
                crop = ImageOps.fit(image, (270, 480), method=Image.Resampling.LANCZOS)
                out = BytesIO()
                crop.save(out, format="PNG")
            result["portrait_preview"] = (
                "data:image/png;base64," + base64.b64encode(out.getvalue()).decode()
            )
            return result
        except InvalidConfiguration as exc:
            raise HTTPException(404, str(exc)) from None

    @app.post("/api/avatar-config/characters/{ident}")
    async def publish(ident: str, request: Request):
        runtime.authorize(request)
        data = await body(request)

        async def apply():
            character_id(ident)
            if set(data) - {"prompt", "image", "voice", "expectedRevision"}:
                raise InvalidConfiguration("Unknown character field")
            prompt = validate_prompt(data.get("prompt"))
            voice = data.get("voice", "marin")
            if voice not in {"marin", "cedar"}:
                raise InvalidConfiguration("Choose marin or cedar")
            expected = data.get("expectedRevision")
            if type(expected) is not int or expected < 0:
                raise InvalidConfiguration(
                    "Use expectedRevision 0 to create, or the current revision to update"
                )
            raw = await asyncio.to_thread(normalize_image, data.get("image"))
            sha = runtime.store.put_image(raw)
            async with runtime.write_lock:
                # Validate CAS before touching the renderer.
                existing = next(
                    (v for v in runtime.characters.list() if v["id"] == ident), None
                )
                if (existing["revision"] if existing else 0) != expected:
                    raise RevisionConflict(
                        "Character changed. Reload before publishing."
                    )
                async with runtime.manager.lock:
                    current = runtime.store.current()[1]
                    # Revisions of a prepared portrait need no renderer work.
                    prepared_image = (
                        existing["version"].image_sha256
                        if existing
                        else current.image_sha256
                    )
                    if sha not in {current.image_sha256, prepared_image}:
                        if guard := getattr(runtime.manager, "admission_guard", None):
                            guard()
                        if not runtime.image_switch_verified:
                            raise HTTPException(
                                409, "Image imports await the renderer switching check"
                            )
                        if runtime.manager.active is not None:
                            raise HTTPException(
                                409,
                                "End the active call before preparing a new character",
                            )
                        await runtime.prepare_image(sha, current.image_sha256)
                    saved = runtime.characters.put(ident, prompt, sha, voice, expected)
                return record(runtime, saved)

        # Like ordinary configuration publication, admitted writes finish even if
        # the SDK loses its response; revision checks make uncertain retries safe.
        job = asyncio.create_task(apply())
        runtime.jobs.add(job)

        def completed(task):
            runtime.jobs.discard(task)
            if not task.cancelled():
                task.exception()

        job.add_done_callback(completed)
        try:
            return await asyncio.shield(job)
        except InvalidConfiguration as exc:
            raise HTTPException(422, str(exc)) from None
        except RevisionConflict as exc:
            raise HTTPException(409, str(exc)) from None
        except HTTPException:
            raise
        except Exception:
            raise HTTPException(
                503, "Character preparation failed; no character version was published"
            ) from None

    @app.post("/api/avatar-config/characters/{ident}/use")
    async def select(ident: str, request: Request):
        runtime.authorize(request)
        data = await body(request)
        if set(data) - {"line_id"}:
            raise HTTPException(422, "Unknown selection field")
        try:
            async with runtime.write_lock:
                return runtime.characters.use(ident, data.get("line_id", "default"))
        except InvalidConfiguration as exc:
            raise HTTPException(422, str(exc)) from None
