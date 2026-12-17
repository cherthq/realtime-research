"""Profile packed graph branches under the 768-wide replay geometry."""

import sys


def main():
    from realtime import geometry

    if "fixed" in sys.modules or "realtime.contracts" in sys.modules:
        raise RuntimeError("Geometry must be set before worker import")
    geometry.WIDTH, geometry.HEIGHT = 768, 576
    from phase3 import profile_gpu

    if (profile_gpu.f.WIDTH, profile_gpu.f.HEIGHT) != (768, 576):
        raise RuntimeError("Check geometry")
    profile_gpu.main(cooldown_s=8)


if __name__ == "__main__":
    main()
