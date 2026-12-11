import numpy as np
import soundfile as sf

from math import gcd
from scipy.signal import resample_poly

FS = 16000
EPS = 1e-8

FRAME_LENGTH = 400
HOP_LENGTH = 160
ENERGY_THRESHOLD = 0.01


def read_audio(path):
    x, fs = sf.read(path, always_2d=True)
    x = x.mean(axis=1)

    if len(x) == 0 or not np.isfinite(x).all():
        raise ValueError(f"Invalid audio: {path}")

    if fs != FS:
        g = gcd(fs, FS)
        x = resample_poly(x, FS // g, fs // g)

    if np.max(np.abs(x)) < EPS:
        raise ValueError(f"Silent audio: {path}")

    return x


def stable_region(x):
    starts = np.arange(
        0,
        len(x) - FRAME_LENGTH,
        HOP_LENGTH
    )

    if len(starts) == 0:
        return 0, len(x)

    frames = np.array([
        x[i:i + FRAME_LENGTH]
        for i in starts
    ])

    energy = np.sum(frames ** 2, axis=1)

    threshold = ENERGY_THRESHOLD * energy.max()

    active = np.flatnonzero(
        energy > threshold
    )

    if len(active) == 0:
        return 0, len(x)

    start = starts[active[0]]
    end = starts[active[-1]] + FRAME_LENGTH

    quarter = (end - start) // 4

    stable_start = start + quarter
    stable_end = end - quarter

    if stable_end <= stable_start:
        return int(start), int(end)

    return int(stable_start), int(stable_end)


def extract_stable(x):
    start, end = stable_region(x)

    return x[start:end]