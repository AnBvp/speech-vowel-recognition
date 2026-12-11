import numpy as np

from functools import lru_cache
from scipy.fft import dct

from src.bai2_segment import FS, EPS

NFFT = 1024
N_FILTERS = 40
FRAME_SHIFT = 10

MFCC_VALUES = [8, 10, 13, 16, 20, 25, 28]

FRAME_VALUES = [10, 15, 20, 25, 30, 40, 50]


def hz_to_mel(f):
    return 2595 * np.log10(1 + f / 700)


def mel_to_hz(m):
    return 700 * (10 ** (m / 2595) - 1)


@lru_cache(None)
def mel_filter_bank():
    f = np.fft.rfftfreq(NFFT, 1 / FS)

    mel_points = np.linspace(
        hz_to_mel(0),
        hz_to_mel(FS / 2),
        N_FILTERS + 2
    )

    hz_points = mel_to_hz(mel_points)

    filters = []

    for i in range(N_FILTERS):
        left = hz_points[i]
        center = hz_points[i + 1]
        right = hz_points[i + 2]

        up = (f - left) / (center - left)
        down = (right - f) / (right - center)

        bank = np.maximum(
            0, np.minimum(up, down)
        )

        filters.append(bank)

    return np.array(filters)


def framing(x, frame_ms=25):
    frame_size = round(FS * frame_ms / 1000)
    hop_size = round(FS * FRAME_SHIFT / 1000)

    if len(x) < frame_size:
        x = np.pad(
            x, (0, frame_size - len(x))
        )

    frames = np.lib.stride_tricks.sliding_window_view(
        x, frame_size
    )[::hop_size]

    return frames


def mfcc_steps(x, frame_ms=25, n_mfcc=13):
    frames = framing(x, frame_ms)

    windowed = frames * np.hamming(
        frames.shape[1]
    )

    spectrum = np.fft.rfft(
        windowed, NFFT, axis=1
    )

    power = np.abs(spectrum) ** 2 / NFFT

    filters = mel_filter_bank()

    mel_energy = power @ filters.T

    log_energy = np.log(
        mel_energy + EPS
    )

    coefficients = dct(
        log_energy,
        type=2,
        axis=1,
        norm="ortho"
    )[:, :n_mfcc]

    vector = coefficients.mean(axis=0)

    return {
        "frames": frames,
        "windowed": windowed,
        "power": power,
        "filters": filters,
        "mel_energy": mel_energy,
        "log_energy": log_energy,
        "mfcc": coefficients,
        "vector": vector
    }


def extract_mfcc(x, frame_ms=25, n_mfcc=13):
    result = mfcc_steps(
        x, frame_ms, n_mfcc
    )

    return result["vector"]


def fit_normalization(X):
    mean = X.mean(axis=0)

    std = np.maximum(
        X.std(axis=0), EPS
    )

    return mean, std


def normalize(X, mean, std):
    return (X - mean) / std