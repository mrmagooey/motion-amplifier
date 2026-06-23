"""Size-preserving Laplacian pyramid.

Each level records the exact size of the level above it, so expand() restores
the precise dimensions even for odd sizes. The Laplacian/reconstruct pair is a
telescoping sum, so reconstruct() is an exact (float-tolerance) inverse of
build_laplacian() regardless of the blur kernel.
"""
import numpy as np

from . import backend as _numpy_backend


def build_laplacian(img, levels: int, backend=_numpy_backend) -> list:
    gaussian = [img]
    for _ in range(levels):
        gaussian.append(backend.reduce(gaussian[-1]))

    laplacian = []
    for i in range(levels):
        target = gaussian[i].shape[:2]
        expanded = backend.expand(gaussian[i + 1], target)
        laplacian.append(gaussian[i] - expanded)
    laplacian.append(gaussian[-1])  # residual Gaussian (coarsest)
    return laplacian


def reconstruct(pyr: list, backend=_numpy_backend):
    img = pyr[-1]
    for i in range(len(pyr) - 2, -1, -1):
        img = backend.expand(img, pyr[i].shape[:2]) + pyr[i]
    return img
