import { randomBytes } from 'node:crypto';
import { setTimeout as delay } from 'node:timers/promises';
import { backendOrigin } from './characters.mjs';

export const agentName = process.env.CHERT_AGENT_NAME || 'chert-avatar-live';
if (!/^[a-zA-Z0-9_-]{1,64}$/.test(agentName)) throw new Error('Invalid Chert agent name');
const request = { avatar_id: 'call07', model_id: 'avatarforever', mode: 'voice_diagnostic' };

// The start key reconciles a response lost after the GPU slot was reserved.
export async function startSession(
  origin = 'http://127.0.0.1:18837',
  fetcher = fetch,
  {
    character,
    line,
    configToken,
    directRoom,
    signal,
    onQueued,
    onReady,
    wait = (ms, signal) => delay(ms, undefined, { signal }),
    maxWaitMs = 30 * 60 * 1000,
  } = {},
) {
  origin = backendOrigin(origin);
  if ((character || line || directRoom) && (!configToken || configToken.length < 32)) {
    throw new Error('Character selection requires the server configuration token');
  }
  const key = randomBytes(32).toString('hex');
  const options = {
    method: 'POST',
    headers: {
      'content-type': 'application/json',
      'x-start-key': key,
      'x-queue-key': key,
      'x-call-source': 'facetime',
      ...(character ? { 'x-character-id': character } : {}),
      ...(line ? { 'x-chert-line-id': line } : {}),
      ...(character || line || directRoom ? { 'x-avatar-config-token': configToken } : {}),
    },
    body: JSON.stringify(directRoom || request),
  };
  const send = (path) =>
    fetcher(origin + path, {
      ...options,
      redirect: 'error',
      signal: signal
        ? AbortSignal.any([signal, AbortSignal.timeout(20000)])
        : AbortSignal.timeout(20000),
    });
  const deadline = Date.now() + maxWaitMs;
  let session,
    queued = false;
  try {
    while (!session) {
      signal?.throwIfAborted();
      let response;
      try {
        response = await send(directRoom ? '/api/facetime/direct/start' : '/api/sessions');
      } catch {
        signal?.throwIfAborted(); // A hang-up is not a lost-response recovery.
        response = await send(
          directRoom ? '/api/facetime/direct/recover' : '/api/sessions/recover',
        );
      }
      if (!response.ok)
        throw new Error('Avatar session unavailable (HTTP ' + response.status + ')');
      const result = await response.json();
      signal?.throwIfAborted();
      if (response.status !== 202) {
        session = result;
        break;
      }
      if (!result.queued) throw new Error('Invalid waiting queue response');
      queued = true;
      let place = result;
      while (place.state !== 'ready') {
        signal?.throwIfAborted();
        if (Date.now() >= deadline) throw new Error('Waiting queue timed out');
        await onQueued?.(place);
        await wait(2000, signal);
        const poll = await fetcher(origin + '/api/queue', {
          headers: { 'x-queue-key': key },
          redirect: 'error',
          signal: signal
            ? AbortSignal.any([signal, AbortSignal.timeout(10000)])
            : AbortSignal.timeout(10000),
        });
        if (!poll.ok) throw new Error('Waiting queue unavailable (HTTP ' + poll.status + ')');
        place = await poll.json();
      }
      // The worker requires a silent control participant before it can publish
      // into the CLI room. Retire waiting tracks before requesting the slot.
      await onReady?.();
    }
  } catch (error) {
    if (signal?.aborted) {
      // Independent deadline: the caller signal is already cancelled. The
      // router keeps ownership until any late allocation is actually closed.
      const cleanup = await fetcher(origin + '/api/call-start/cancel', {
        method: 'POST',
        headers: { 'x-start-key': key },
        redirect: 'error',
        signal: AbortSignal.timeout(5000),
      }).catch(() => null);
      if (!cleanup?.ok)
        throw new AggregateError([error], 'Call cancelled; backend cleanup is unconfirmed');
    } else if (queued)
      await fetcher(origin + '/api/queue', {
        method: 'DELETE',
        headers: { 'x-queue-key': key },
        redirect: 'error',
        signal: AbortSignal.timeout(5000),
      }).catch(() => {});
    throw error;
  }
  if (
    !session?.id ||
    !session.session_key ||
    (!session.connection && !['direct', 'paired'].includes(session.transport))
  ) {
    throw new Error('Invalid avatar session response');
  }
  if (directRoom && session.transport !== (directRoom.paired ? 'paired' : 'direct'))
    throw new Error('Direct-room transport was not acknowledged');
  return {
    connection: session.connection,
    transport: session.transport || 'relay',
    publisherIdentity: ['direct', 'paired'].includes(session.transport)
      ? `chert-avatar-${session.id}`
      : undefined,
    async control() {
      const response = await fetcher(
        origin + '/api/sessions/' + encodeURIComponent(session.id) + '/control',
        {
          headers: { 'x-session-key': session.session_key },
          redirect: 'error',
          signal: AbortSignal.timeout(2000),
        },
      );
      if (!response.ok) throw new Error('Call control unavailable');
      return response.json();
    },
    async greet() {
      // Backend idempotency prevents duplicate speech after a lost HTTP reply.
      for (let attempt = 0; attempt < 2; attempt++) {
        try {
          const res = await fetcher(
            origin + '/api/sessions/' + encodeURIComponent(session.id) + '/greet',
            {
              method: 'POST',
              headers: { 'x-session-key': session.session_key },
              redirect: 'error',
              signal: AbortSignal.timeout(4000),
            },
          );
          if (res.ok) return;
          if (res.status < 500) break;
        } catch {
          /* Retry the same session's one-time greeting only. */
        }
      }
      throw new Error('Avatar greeting unavailable');
    },
    async close() {
      for (let attempt = 0; attempt < 3; attempt++) {
        try {
          const res = await fetcher(origin + '/api/sessions/' + encodeURIComponent(session.id), {
            method: 'DELETE',
            headers: { 'x-session-key': session.session_key },
            redirect: 'error',
            signal: AbortSignal.timeout(10000),
          });
          if (res.ok || res.status === 404 || res.status === 410) return;
        } catch {
          /* Retry only the same session. */
        }
      }
      throw new Error('Avatar session cleanup could not be confirmed');
    },
  };
}
