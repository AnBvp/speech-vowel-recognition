import librosa
import numpy as np


def extract_mfcc(y, sr, n_mfcc=13):

    if len(y) < 512:
        raise ValueError("Vung on dinh qua ngan")

    mfcc = librosa.feature.mfcc(
        y=y,
        sr=sr,
        n_mfcc=n_mfcc,
        n_fft=512,
        win_length=int(sr * 0.025),
        hop_length=int(sr * 0.010),
        window="hamming",
        center=False
    )

    return mfcc.T


def mean_mfcc(mfcc):
    return np.mean(mfcc, axis=0)