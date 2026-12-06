// Explicit sender metadata is different from receiver-local timestampUs.
// Only forward the timing fields we own; never arbitrary participant data.
export function forwardedTiming(value) {
  const result = {};
  if (Number.isInteger(value?.frameId) && value.frameId > 0 && value.frameId <= 0xffffffff) {
    result.frameId = value.frameId;
  }
  const timestamp = value?.userTimestamp;
  if (typeof timestamp === 'bigint' && timestamp > 0n && timestamp <= 0xffffffffffffffffn) {
    result.userTimestamp = timestamp;
  }
  return result;
}
