// Opt-in transport profiles. Neither profile controls Apple's FaceTime encoder.
export function videoProfile(name = 'standard') {
  // Explicitly retain the source cadence through the forwarding hop. The
  // default encoder downgraded the 512x384 trial to 256x192 at about 20 FPS.
  // This is a bitrate ceiling, not a promise about FaceTime's received quality.
  if (name === 'standard')
    return {
      simulcast: false,
      videoEncoding: { maxBitrate: 1600000n, maxFramerate: 24 },
    };
  if (name === 'constrained')
    return {
      simulcast: false,
      videoEncoding: { maxBitrate: 260000n, maxFramerate: 24 },
    };
  throw new Error('Choose video profile standard or constrained');
}
