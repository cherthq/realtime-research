// Diagnostic-only source. Same marker layout/frequencies as sync-publish.py.
// No GPU, voice request, room creation, or call to a person is made here.
export function markerPair(index) {
  if (!Number.isSafeInteger(index) || index < 0 || index >= 90 * 25)
    throw Error('Invalid marker index');
  const elapsed = index - 100;
  const id = elapsed >= 0 && elapsed % 75 < 8 ? Math.floor(elapsed / 75) + 1 : 0;
  const rgb = Buffer.alloc(512 * 384 * 3, id ? 255 : 0);
  const pcm = new Int16Array(1920);
  if (id) {
    for (let bit = 0; bit < 8; bit++)
      if (!(id & (1 << bit))) {
        for (let y = 12; y < 36; y++)
          rgb.fill(0, (y * 512 + 12 + bit * 28) * 3, (y * 512 + 36 + bit * 28) * 3);
      }
    for (let n = 0; n < 1920; n++)
      pcm[n] = Math.trunc(
        5000 * Math.sin((2 * Math.PI * (400 + id * 100) * (index * 1920 + n)) / 48000),
      );
  }
  return { id, rgb, pcm };
}

export async function playMarkerFixture(
  output,
  { signal, seconds = 60, onMarker = () => {} } = {},
) {
  if (!Number.isInteger(seconds) || seconds < 20 || seconds > 90)
    throw Error('Use a 20–90 second fixture');
  let previous = 0;
  for (let index = 0; index < seconds * 25; index++) {
    signal?.throwIfAborted();
    const pair = markerPair(index);
    await output.push(pair, index);
    if (pair.id && pair.id !== previous) onMarker({ id: pair.id, source_sample: index * 1920 });
    previous = pair.id;
  }
  return {
    seconds,
    expected_markers: Math.floor((seconds * 25 - 101) / 75) + 1,
    source_samples: seconds * 48000,
    scope: 'Diagnostic source publication, not phone presentation',
  };
}
