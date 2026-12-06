#!/usr/bin/env node
import { readFile, writeFile, stat } from 'node:fs/promises';
import { parseArgs } from 'node:util';
import { spawn } from 'node:child_process';
import { fileURLToPath } from 'node:url';
import { CharacterClient } from './characters.mjs';
import { videoProfile } from './video-profile.mjs';

const help = `Chert avatar SDK helper (server-side)
  chert-avatar character import ID --image portrait.png --profile personality.md [--voice marin|cedar] [--revision N]
  chert-avatar character use ID [--line LINE_ID]
  chert-avatar character list
  chert-avatar character show ID [--preview crop.png]
  chert-avatar start [--character ID] [--line LINE_ID] [--video-profile standard|constrained]
Set CHERT_AVATAR_CONFIG_TOKEN privately and optionally CHERT_AVATAR_ORIGIN.
"start" runs the named avatar worker; keep the Chert connector running separately and call its line.
Imports are validated on the existing idle renderer before they become selectable.`;

try {
  const { values, positionals } = parseArgs({
    allowPositionals: true,
    options: {
      image: { type: 'string' },
      profile: { type: 'string' },
      voice: { type: 'string', default: 'marin' },
      revision: { type: 'string', default: '0' },
      line: { type: 'string' },
      character: { type: 'string' },
      preview: { type: 'string' },
      help: { type: 'boolean' },
      'video-profile': { type: 'string' },
    },
  });
  if (values.help || !positionals.length) {
    console.log(help);
  } else if (positionals[0] === 'start') {
    videoProfile(values['video-profile'] || process.env.CHERT_VIDEO_PROFILE || 'standard');
    if (
      (values.character || values.line) &&
      (!process.env.CHERT_AVATAR_CONFIG_TOKEN || process.env.CHERT_AVATAR_CONFIG_TOKEN.length < 32)
    ) {
      throw new Error('Character/line selection requires CHERT_AVATAR_CONFIG_TOKEN');
    }
    const child = spawn(
      process.execPath,
      [fileURLToPath(new URL('./agent.mjs', import.meta.url)), 'start'],
      {
        stdio: 'inherit',
        env: {
          ...process.env,
          ...(values.character ? { CHERT_CHARACTER_ID: values.character } : {}),
          ...(values.line ? { CHERT_LINE_ID: values.line } : {}),
          ...(values['video-profile'] ? { CHERT_VIDEO_PROFILE: values['video-profile'] } : {}),
        },
      },
    );
    for (const signal of ['SIGINT', 'SIGTERM']) process.on(signal, () => child.kill(signal));
    child.on('error', () => {
      console.error('Could not start the FaceTime connector');
      process.exitCode = 1;
    });
    child.on('exit', (code) => {
      process.exitCode = code ?? 1;
    });
  } else {
    const [group, action, id] = positionals;
    if (
      group !== 'character' ||
      !['import', 'use', 'list', 'show'].includes(action) ||
      (action !== 'list' && !id)
    )
      throw new Error(help);
    const client = new CharacterClient({
      origin: process.env.CHERT_AVATAR_ORIGIN,
      token: process.env.CHERT_AVATAR_CONFIG_TOKEN,
    });
    let result;
    if (action === 'import') {
      if (!values.image || !values.profile) throw new Error('Supply --image and --profile');
      const revision = Number(values.revision);
      if (!Number.isSafeInteger(revision) || revision < 0) throw new Error('Invalid revision');
      if ((await stat(values.image)).size > 10 * 1024 * 1024)
        throw new Error('Use an image smaller than 10 MB');
      const raw = await readFile(values.image);
      const mime = raw.subarray(0, 8).equals(Buffer.from([137, 80, 78, 71, 13, 10, 26, 10]))
        ? 'png'
        : 'jpeg';
      result = await client.importCharacter(id, {
        image: 'data:image/' + mime + ';base64,' + raw.toString('base64'),
        prompt: await readFile(values.profile, 'utf8'),
        voice: values.voice,
        expectedRevision: revision,
      });
    } else if (action === 'use') result = await client.useCharacter(id, values.line);
    else if (action === 'list') result = await client.list();
    else {
      result = await client.get(id);
      if (values.preview)
        await writeFile(
          values.preview,
          Buffer.from(result.portrait_preview.split(',')[1], 'base64'),
        );
      delete result.portrait_preview;
    }
    console.log(JSON.stringify(result, null, 2));
  }
} catch (error) {
  console.error(error.message);
  process.exitCode = 1;
}
