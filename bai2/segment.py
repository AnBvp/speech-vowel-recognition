import numpy as np


def segment_audio(y, sr, frame_ms=25,
                  shift_ms=10, ratio=0.05):

    frame_len = int(sr * frame_ms / 1000)
    frame_shift = int(sr * shift_ms / 1000)

    starts = np.arange(
        0, len(y) - frame_len + 1, frame_shift
    )

    if len(starts) == 0:
        raise ValueError("Tin hieu qua ngan")

    ste = np.array([
        np.sum(y[i:i + frame_len] ** 2)
        for i in starts
    ])

    threshold = ratio * np.max(ste)
    active = np.where(ste > threshold)[0]

    if len(active) == 0:
        raise ValueError("Khong tim thay nguyen am")

    start = starts[active[0]]
    end = starts[active[-1]] + frame_len

    return start, end, ste, starts, threshold


def stable_region(start, end):
    length = end - start

    s1 = start + length // 3
    s2 = start + 2 * length // 3

    return s1, s2