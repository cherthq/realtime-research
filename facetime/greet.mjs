// A waiting room is not a call. The bridge-ready signal is set by chert dev.
export function greetOnBridgeReady(room, greet, { enabled = true } = {}) {
  if (!enabled) return () => {};
  let done = false;
  const stop = () => {
    done = true;
    room.off('roomMetadataChanged', check);
  };
  function check() {
    if (done) return;
    let metadata;
    try {
      metadata = JSON.parse(room.metadata || '{}');
    } catch {
      return;
    }
    if (metadata?.chert_bridge_ready !== true) return;
    stop();
    greet();
  }
  room.on('roomMetadataChanged', check);
  check();
  return stop;
}
