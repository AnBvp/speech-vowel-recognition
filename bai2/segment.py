import numpy as np
import soundfile as sf

from math import gcd
from scipy.signal import resample_poly

FS = 16000
EPS = 1e-8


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
    win = min(len(x), int(0.01 * FS))

    energy = np.convolve(
        x ** 2,
        np.ones(win) / win,
        mode="same"
    )

    indices = np.flatnonzero(
        energy >= 0.01 * energy.max()
    )

    start = indices[0]
    end = indices[-1] + 1

    quarter = (end - start) // 4

    start += quarter
    end -= quarter

    return start, end


def extract_stable(x):
    start, end = stable_region(x)
    return x[start:end]