"""Isolate additional process-local research geometry from production."""

import runpy
import sys


def main():
    from realtime import geometry

    if "fixed" in sys.modules or "realtime.contracts" in sys.modules:
        raise RuntimeError("Choose a size before importing the GPU worker")
    geometry.WIDTH, geometry.HEIGHT = {
        "512x384": (512, 384),
        "640x480": (640, 480),
        "768x512": (768, 512),
        "768x576": (768, 576),
    }[sys.argv.pop(1)]
    runpy.run_module("phase45.baseline", run_name="__main__")


if __name__ == "__main__":
    main()
