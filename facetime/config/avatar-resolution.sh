# Source in the avatar backend's launch environment before starting Python.
# Geometry is process-wide; changing it requires an idle backend/renderer restart.
# The Node forwarding agent preserves the received frame dimensions.
# Restored 2026-12-02 after the phone rehearsal exposed latency and crop issues.
# Pair with the project's FaceTime "Fit" setting to preserve the whole 4:3 frame.
export AVATAR_RESOLUTION=512x384
