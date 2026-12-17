"""Local landmark sampling for established pauses, off the GPU.

Run in the existing offline MediaPipe environment. Transfer only the final
frame of an eligible quiet interval over a private pipe. No image is saved.
"""

import contextlib
import json
import os
import subprocess
import sys
from pathlib import Path


@contextlib.contextmanager
def detector(*, aperture=False, score_only=False):
    """Avoid importing the separate CPU environment into the CUDA process."""
    python = os.getenv("CHERT_CPU_PY", sys.executable)
    command = [python, "-I", "-u", str(Path(__file__).resolve())]
    if score_only:
        if not aperture:
            raise ValueError("The offline scoring mesh reports aperture only")
        command.append("--score-only")
    if aperture:
        command.append("--gap")
    with subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE) as p:
        try:
            if p.stdout.readline() != b"ready\n":
                raise RuntimeError("The offline landmark worker did not start")

            def read(frame):
                if frame.dtype.name != "uint8" or frame.shape != (384, 512, 3):
                    raise ValueError("Expected one decoded 512 x 384 RGB frame")
                p.stdin.write(frame.tobytes())
                p.stdin.flush()
                return json.loads(p.stdout.readline())

            yield read
        finally:
            p.stdin.close()
            try:
                p.wait(timeout=5)
            except subprocess.TimeoutExpired:
                p.terminate()
                p.wait(timeout=2)


def measure(mesh, frame, *, aperture=False):
    import numpy as np

    result = mesh.process(frame)
    if not result.multi_face_landmarks or len(result.multi_face_landmarks) != 1:
        return None
    p = result.multi_face_landmarks[0].landmark

    def xy(i):
        return np.array([p[i].x * 512, p[i].y * 384])

    a, b = xy(61), xy(291)
    width = np.linalg.norm(a - b)
    gap = np.linalg.norm(xy(13) - xy(14))
    if not (24 <= width <= 108 and (aperture or gap < 0.055 * width)):
        return None
    center = (xy(13) + xy(14)) * 0.5
    result = [*center.tolist(), float(width)]
    if aperture:
        result.append(float(gap / width))
    return result


def main():
    import cv2
    import mediapipe as mp
    import numpy as np

    cv2.setNumThreads(1)
    size = 384 * 512 * 3
    # Match the raw single-face evaluator on the experiment footage.
    # The in-loop guard uses the more restrictive two-face check above.
    audit = "--score-only" in sys.argv
    if audit:
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "replay"))
        from score import mouth_ratio

        def inspect(frame):
            gap = mouth_ratio(mesh, frame)
            return [gap] if gap is not None else None
    else:

        def inspect(frame):
            return measure(mesh, frame, aperture="--gap" in sys.argv)

    with mp.solutions.face_mesh.FaceMesh(
        static_image_mode=True, max_num_faces=1 if audit else 2, refine_landmarks=True
    ) as mesh:
        # Model initialization belongs to startup, not the measured request.
        measure(mesh, np.zeros((384, 512, 3), np.uint8))
        print("ready", flush=True)
        while raw := sys.stdin.buffer.read(size):
            frame = np.frombuffer(raw, dtype=np.uint8).reshape(384, 512, 3)
            print(
                json.dumps(inspect(frame), allow_nan=False),
                flush=True,
            )


if __name__ == "__main__":
    main()
