# Character commands and SDK

The server-side character helper uses the existing private runtime configuration
service. Install this package's dependencies and link the local command with
`npm ci && npm link` from `facetime/`. Alternatively, run `node facetime/cli.mjs`
from the repository root. This is this repository's helper, not a new flag on the
upstream Chert CLI.

Keep `CHERT_AVATAR_CONFIG_TOKEN` in the server environment. It is the separate
runtime configuration token, not the OpenAI, LiveKit or ordinary preview token.
`CHERT_AVATAR_ORIGIN` defaults to `http://127.0.0.1:18837`; use an SSH tunnel or
HTTPS for a remote connection. Do not put this token in browser code.

```sh
chert-avatar character import maya --image ./maya.png --profile ./maya.md --voice marin
chert-avatar character show maya --preview ./maya-phone-crop.png
chert-avatar character use maya --line YOUR_LINE_ID
chert-avatar start --line YOUR_LINE_ID
```

`character use maya` without a line sets the default for future FaceTime calls.
`start --character maya` overrides that default for this worker. `start` runs
the named avatar worker; keep the separate `chert dev` connector from setup step 5
running. It does not dial someone. An already running worker can also select a character from trusted job metadata
`character_id` and `line_id` when its configuration token is available.

Use the SDK directly with `CharacterClient` from [`characters.mjs`](characters.mjs):
`importCharacter(id, {image, prompt, voice, expectedRevision})`,
`useCharacter(id, line)` and `get(id)`. `image` is a PNG/JPEG data URL; `prompt`
is the character personality. Shared call, camera and lookup instructions are
retained. This release supports the Live voices Marin and Cedar. The existing
browser gallery remains unchanged.

The initial revision is 0. Updating an existing character requires its current
revision via `--revision N`. Imports normalize the image to 640x480 and prepare
it on the already-loaded idle renderer before publication. Until the renderer's
A-B-A switching check passes, new-image imports return 409 rather than pretending
the character is ready. The preview shows a centered 9:16 crop; it does not alter
the driving image or configure the FaceTime line's Fit/Fill setting.

Every call pins the character's image, personality and voice at admission.
Changing a character or line assignment affects the next call only. A recovered
start returns the original call and version. Management endpoints remain private
under `/api/avatar-config/characters`; do not add them to public gateway routes.

## Revise a character or switch back

Read the current revision before updating. For example, if `show` reports
revision 1:

```sh
chert-avatar character show maya
chert-avatar character import maya --image ./maya.png --profile ./maya-updated.md --voice cedar --revision 1
```

Reusing that character's prepared image updates its personality/voice for future
calls without running image preparation again. The active call keeps its pinned
version. A new image must wait until the renderer is idle and no FaceTime
operation has reserved the call slot. A stale revision is rejected; read the
current version before deciding whether to retry.

To return a line to a previously imported character, use its saved ID:

```sh
chert-avatar character list
chert-avatar character use brick-room --line YOUR_LINE_ID
```

This changes the next-call selection. A worker started with an explicit
`--character` takes precedence over the line default; restart that worker while
idle with the intended `--character`, or omit the override to follow the line.
The command does not revert the character's content. To restore older content,
import your saved image/profile with the latest revision number. Keep these
source files alongside your private deployment configuration.

## Quick reference

| Action | Command |
| --- | --- |
| List saved characters | `chert-avatar character list` |
| Inspect a revision | `chert-avatar character show maya` |
| Select for the next call on a line | `chert-avatar character use maya --line YOUR_LINE_ID` |
| Override this worker's character | `chert-avatar start --character maya` |
| Follow the saved line choice | `chert-avatar start --line YOUR_LINE_ID` |

There is no `chert --change-character` flag. `chert-avatar` is this repository's
helper. Chert's standard `chert login` / `chert dev` flow still owns the line.

Without `npm link`, from `facetime/` run
`node --env-file=.env.local cli.mjs character list` and substitute the remaining
arguments from the table. Keep `CHERT_AVATAR_CONFIG_TOKEN` in that ignored file.
See [FaceTime setup](README.md#set-up) for the separate worker and connector.

## Personality example

Save a private `maya.md` alongside your portrait:

```text
You are Maya, a Chert video-call companion. Speak in relaxed, natural English.
Answer the actual question and finish the thought. Keep routine answers brief,
but explain more when asked. Remember corrections within this call. Do not
invent personal experiences, camera details or search results.
```

The profile changes conversation instructions. It does not train the renderer,
clone a voice or replace the shared camera, retrieval and cancellation rules.
Use portraits you have permission to use; private imports are not added to the
ten-image public gallery.

## Troubleshooting

- **401/403:** check the private configuration token and target backend. Never
  substitute a room/session token or put the management token in client code.
- **409:** read the current revision, then check whether the renderer is busy or
  its image-switching qualification is still pending. Do not bypass that guard.
- **Selection appears unchanged:** active calls retain their snapshot. Also
  check for a worker `--character` override before starting the next call.
- **Two-GPU deployment:** management traffic goes to the private router. Follow
  the [pool setup](../docs/dual-gpu-deployment.md) and qualify the chosen image on
  each renderer before admitting calls. Keep management routes off public HTTPS.
