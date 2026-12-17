"""768-wide renderer timing only, isolated as in replay/phase1_scale.py."""

import sys


def main():
    from realtime import geometry

    if "realtime.contracts" in sys.modules or "fixed" in sys.modules:
        raise RuntimeError(
            "Start a fresh research interpreter before loading the worker"
        )
    geometry.WIDTH, geometry.HEIGHT = 768, 576

    from . import bench

    if (bench.f.WIDTH, bench.f.HEIGHT) != (768, 576):
        raise ValueError("Mixed geometry")
    bench.main()


if __name__ == "__main__":
    main()
