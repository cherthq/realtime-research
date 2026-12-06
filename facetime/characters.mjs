// Server-side SDK helper. Configuration tokens never belong in browser code.
export function backendOrigin(origin) {
  const url = new URL(origin);
  if (
    !['http:', 'https:'].includes(url.protocol) ||
    url.username ||
    url.password ||
    url.search ||
    url.hash ||
    url.pathname !== '/'
  ) {
    throw new Error('Use a backend origin without credentials or a path');
  }
  if (url.protocol !== 'https:' && !['127.0.0.1', 'localhost', '[::1]'].includes(url.hostname)) {
    throw new Error('Remote configuration connections require HTTPS or an SSH tunnel');
  }
  return url.origin;
}

export class CharacterClient {
  constructor({ origin = 'http://127.0.0.1:18837', token, fetcher = fetch } = {}) {
    this.origin = backendOrigin(origin);
    if (!token || token.length < 32)
      throw new Error('Set the private configuration token on the server');
    this.token = token;
    this.fetcher = fetcher;
  }

  async request(path, data) {
    const response = await this.fetcher(this.origin + '/api/avatar-config/characters' + path, {
      method: data === undefined ? 'GET' : 'POST',
      headers: { authorization: 'Bearer ' + this.token, 'content-type': 'application/json' },
      ...(data === undefined ? {} : { body: JSON.stringify(data) }),
      redirect: 'error',
      signal: AbortSignal.timeout(120000),
    });
    if (!response.ok)
      throw new Error(
        'Character request failed (HTTP ' +
          response.status +
          '); inspect configuration readiness and revision',
      );
    return response.json();
  }

  list() {
    return this.request('');
  }
  get(id) {
    return this.request('/' + encodeURIComponent(id));
  }
  importCharacter(id, { image, prompt, voice = 'marin', expectedRevision = 0 }) {
    return this.request('/' + encodeURIComponent(id), { image, prompt, voice, expectedRevision });
  }
  useCharacter(id, line = 'default') {
    return this.request('/' + encodeURIComponent(id) + '/use', { line_id: line });
  }
}
