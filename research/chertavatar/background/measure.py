"""Prepare a fixed portrait mask and measure local drift on unmodified renders."""

import argparse
import hashlib
from pathlib import Path

import numpy as np


def portrait_mask(path, width):
    import cv2
    import mediapipe as mp

    image = cv2.imread(str(path))
    if image is None or image.shape[:2] != (480, 640):
        raise ValueError("Expected a 640 × 480 demo portrait")
    height = width * 3 // 4
    rgb = cv2.resize(image, (width, height), interpolation=cv2.INTER_LANCZOS4)[
        :, :, ::-1
    ].copy()
    with (
        mp.solutions.face_mesh.FaceMesh(
            static_image_mode=True, refine_landmarks=True
        ) as mesh,
        mp.solutions.selfie_segmentation.SelfieSegmentation(model_selection=0) as seg,
    ):
        faces = mesh.process(rgb).multi_face_landmarks
        if not faces:
            raise ValueError("No face in the input portrait")
        xy = np.array([(p.x, p.y) for p in faces[0].landmark])
        person = seg.process(rgb).segmentation_mask > 0.1

    def tiles(pixels):
        return (
            pixels.reshape(height // 32, 32, width // 32, 32)
            .max((1, 3))
            .astype(np.uint8)
        )

    face = np.zeros((height, width), np.uint8)
    cv2.fillConvexPoly(face, cv2.convexHull((xy * [width, height]).astype(np.int32)), 1)
    keep = cv2.dilate(tiles(person), np.ones((3, 3), np.uint8))
    return (keep | tiles(face)).astype(bool)


def residual(frame, opening, mask):
    import cv2

    # A common shift in any color channel has zero spatial standard deviation.
    _, spread = cv2.meanStdDev(frame.astype(np.float32) - opening, mask=mask)
    return float(np.sqrt(np.mean(spread**2)))


def measure(path, keep):
    import cv2

    if keep.dtype != bool or keep.ndim != 2 or keep.all() or not keep.any():
        raise ValueError("Expected protected and exterior tiles")
    shape = tuple(size * 32 for size in keep.shape)
    exterior = (~keep).repeat(32, 0).repeat(32, 1).astype(np.uint8)
    mask = cv2.resize(exterior, (512, 384), interpolation=cv2.INTER_NEAREST)[2::4, 2::4]
    capture = cv2.VideoCapture(str(path))
    opening = np.zeros((96, 128, 3), np.float32)
    values = []
    try:
        if not capture.isOpened() or capture.get(cv2.CAP_PROP_FPS) != 25:
            raise ValueError("Expected a 25 fps recording")
        count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        if count <= 25:
            raise ValueError("Need at least one frame after the opening")
        for i in range(count):
            ok, frame = capture.read()
            if not ok or frame.shape[:2] != shape:
                raise ValueError(f"Frame {i} missing or does not match the mask")
            small = cv2.resize(frame, (128, 96), interpolation=cv2.INTER_AREA)
            if i < 25:
                opening += small
                if i == 24:
                    opening /= 25
            else:
                values.append(residual(small, opening, mask))
        if capture.read()[0]:
            raise ValueError("Unexpected extra frames")
    finally:
        capture.release()
    return count, float(np.mean(values))


def compare(paths, keep):
    """Check the comparison horizon before printing any scores."""
    results = [(path, *measure(path, keep)) for path in paths]
    if len({count for _, count, _ in results}) != 1:
        raise ValueError("Compare recordings with the same number of frames")
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("portrait", type=Path)
    parser.add_argument("mask", type=Path)
    parser.add_argument("--width", type=int, choices=(512, 640), required=True)
    parser.add_argument("--movies", type=Path, nargs="+")
    args = parser.parse_args()
    import cv2

    cv2.setNumThreads(1)
    keep = portrait_mask(args.portrait, args.width)
    portrait_id = hashlib.sha256(args.portrait.read_bytes()).hexdigest()
    if args.movies:
        with np.load(args.mask) as data:
            matches = data["portrait"].item() == portrait_id and np.array_equal(
                keep, data["keep"]
            )
        if not matches:
            raise ValueError("Input mask changed")
        for path, count, value in compare(args.movies, keep):
            print(path, "frames and mean local change", count, value)
    else:
        with args.mask.open("xb") as f:
            np.savez(f, keep=keep, portrait=portrait_id)
