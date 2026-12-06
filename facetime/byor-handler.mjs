// Opt-in Chert BYOR callbacks. The backend owns admission, readiness and cleanup.
// This module never creates a LiveKit room, dispatches an agent, or starts a call.
import { backendOrigin } from './characters.mjs';

const fields = [
  'operation_id',
  'project_id',
  'line_id',
  'call_id',
  'request_id',
  'deadline_at',
  'prepare_deadline_at',
  'maximum_session_expires_at',
  'media',
];

export function createByorHandler({
  origin,
  token,
  character,
  videoProfile = 'standard',
  fetcher = fetch,
} = {}) {
  origin = backendOrigin(origin || 'http://127.0.0.1:18837');
  if (typeof token !== 'string' || token.length < 32)
    throw new Error('BYOR requires the private configuration token');
  if (!['standard', 'constrained'].includes(videoProfile)) throw new Error('Invalid video profile');
  const payload = (call) => ({
    ...Object.fromEntries(fields.map((k) => [k, call[k]])),
    video_profile: videoProfile,
    ...(character ? { character_id: character } : {}),
  });
  async function request(path, value, signal) {
    const response = await fetcher(origin + '/api/facetime/byor/' + path, {
      method: value ? 'POST' : 'GET',
      redirect: 'error',
      headers: { 'content-type': 'application/json', 'x-avatar-config-token': token },
      ...(value ? { body: JSON.stringify(value) } : {}),
      signal: signal || AbortSignal.timeout(3000),
    });
    if (!response.ok) throw new Error('Private BYOR request failed');
    return response.json();
  }
  return {
    version: 1,
    async health() {
      try {
        const result = await request('health');
        return ['available', 'unavailable', 'unknown'].includes(result.status)
          ? result.status
          : 'unknown';
      } catch {
        return 'unknown';
      }
    },
    async prepare(call, context) {
      const pinnedCall = payload(call);
      const remaining = Math.min(
        context.remaining_ms,
        call.prepare_deadline_at - Date.now(),
        call.deadline_at - Date.now(),
      );
      if (context.signal.aborted || !Number.isFinite(remaining) || remaining <= 0)
        return { action: 'decline' };
      const signal = AbortSignal.any([
        context.signal,
        AbortSignal.timeout(Math.max(1, Math.floor(remaining))),
      ]);
      try {
        const result = await request(
          'prepare',
          { call: pinnedCall, remaining_ms: remaining },
          signal,
        );
        if (signal.aborted || Date.now() >= Math.min(call.prepare_deadline_at, call.deadline_at))
          throw new Error('Preparation was cancelled');
        return result;
      } catch {
        // Do not retry creation after an uncertain request. The authenticated
        // transport invokes recover; also request cancellation immediately.
        void request('recover', {
          call: pinnedCall,
          context: { cancel_requested: true, acceptance: 'unknown', authoritative_terminal: false },
        }).catch(() => {});
        return { action: 'decline' };
      }
    },
    async recover(call, context) {
      try {
        return await request('recover', { call: payload(call), context });
      } catch {
        return { settled: false, cleanup: 'unknown' };
      }
    },
    async lifecycle(call, event, context) {
      try {
        return await request('lifecycle', { call: payload(call), event, context });
      } catch {
        return { acknowledged: false };
      }
    },
  };
}

// Lazy initialization: importing this module performs no I/O and does not claim
// the GPU. Missing private config yields unknown health and rejects preparation.
let handler;
function configured() {
  return (handler ??= createByorHandler({
    origin: process.env.CHERT_AVATAR_ORIGIN,
    token: process.env.CHERT_AVATAR_CONFIG_TOKEN,
    character: process.env.CHERT_CHARACTER_ID,
    videoProfile: process.env.CHERT_VIDEO_PROFILE || 'standard',
  }));
}
export default {
  version: 1,
  async health() {
    try {
      return await configured().health();
    } catch {
      return 'unknown';
    }
  },
  async prepare(call, context) {
    try {
      return await configured().prepare(call, context);
    } catch {
      return { action: 'decline' };
    }
  },
  async recover(call, context) {
    try {
      return await configured().recover(call, context);
    } catch {
      return { settled: false, cleanup: 'unknown' };
    }
  },
  async lifecycle(call, event, context) {
    try {
      return await configured().lifecycle(call, event, context);
    } catch {
      return { acknowledged: false };
    }
  },
};
