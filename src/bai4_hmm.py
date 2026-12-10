
from __future__ import annotations

import os
import re
import glob
from functools import lru_cache
from typing import Dict, List, Tuple

import numpy as np
import librosa
from docx import Document
from hmmlearn import hmm
from hmmlearn.base import ConvergenceMonitor
from sklearn.cluster import KMeans

SR = 16000
N_MFCC = 13
N_FEATURES = 39
FRAME_LEN = 0.025
FRAME_HOP = 0.010
N_FFT = 512
N_ITER = 30
TOL = 1e-2
SEED = 42


def load_text_labels(docx_path: str) -> Dict[str, str]:
    if not os.path.isfile(docx_path):
        raise FileNotFoundError(
            f"Khong tim thay TextLabels: {docx_path}"
        )

    doc = Document(docx_path)
    labels = {}

    for table in doc.tables:
        for row in table.rows:
            cells = [cell.text.strip() for cell in row.cells]

            for i in range(0, len(cells) - 1, 3):
                code = cells[i].strip()
                word = cells[i + 1].strip()

                if re.fullmatch(r"VC\d{3}", code) and word:
                    labels[code] = word

    if not labels:
        raise ValueError(
            "Khong doc duoc bang ma tu trong TextLabels.docx"
        )

    return labels


def label_from_path(path: str, code_to_word: Dict[str, str]) -> str:
    stem = os.path.splitext(os.path.basename(path))[0].upper()
    match = re.search(r"(\d{1,3})$", stem)

    if not match:
        raise ValueError(
            f"Ten file khong co ma tu dang so: {path}"
        )

    code = f"VC{int(match.group(1)):03d}"

    if code not in code_to_word:
        raise ValueError(
            f"Ma {code} khong co trong TextLabels.docx ({path})"
        )

    return code


def load_dataset(
    root: str,
    code_to_word: Dict[str, str],
    split: str = "train"
):
    split_root = os.path.join(root, split)

    if not os.path.isdir(split_root):
        raise FileNotFoundError(
            f"Khong tim thay thu muc {split_root}"
        )

    files = sorted(
        glob.glob(
            os.path.join(split_root, "**", "*.wav"),
            recursive=True
        )
    )

    records = []

    for path in files:
        code = label_from_path(path, code_to_word)
        speaker = os.path.basename(
            os.path.dirname(path)
        ).upper()

        records.append((path, code, speaker))

    if not records:
        raise FileNotFoundError(
            f"Khong co file WAV trong {split_root}"
        )

    return records


def load_test_dataset(
    test_root: str,
    code_to_word: Dict[str, str]
):
    if not os.path.isdir(test_root):
        raise FileNotFoundError(
            f"Khong tim thay thu muc test: {test_root}"
        )

    files = sorted(
        glob.glob(
            os.path.join(test_root, "**", "*.wav"),
            recursive=True
        )
    )

    records = []

    for path in files:
        code = label_from_path(path, code_to_word)
        speaker = os.path.basename(
            os.path.dirname(path)
        ).upper()

        records.append((path, code, speaker))

    if not records:
        raise FileNotFoundError(
            f"Khong tim thay WAV trong {test_root}"
        )

    return records


def _trim_silence(y: np.ndarray) -> np.ndarray:
    if y.size == 0:
        return y

    trimmed, _ = librosa.effects.trim(
        y,
        top_db=35,
        frame_length=400,
        hop_length=160
    )

    if trimmed.size < int(0.08 * SR):
        return y

    return trimmed


@lru_cache(maxsize=4096)
def _extract_cached(path: str, mtime: float) -> np.ndarray:
    y, _ = librosa.load(
        path,
        sr=SR,
        mono=True
    )

    y = _trim_silence(y)

    if y.size < 512:
        y = np.pad(
            y,
            (0, max(0, 512 - y.size))
        )

    mfcc = librosa.feature.mfcc(
        y=y,
        sr=SR,
        n_mfcc=N_MFCC,
        n_fft=N_FFT,
        win_length=int(FRAME_LEN * SR),
        hop_length=int(FRAME_HOP * SR),
        window="hamming",
        center=True
    )

    if mfcc.shape[1] < 3:
        mfcc = np.pad(
            mfcc,
            ((0, 0), (0, 3 - mfcc.shape[1])),
            mode="edge"
        )

    width = min(
        9,
        mfcc.shape[1] if mfcc.shape[1] % 2 else mfcc.shape[1] - 1
    )

    width = max(3, width)

    delta = librosa.feature.delta(
        mfcc,
        width=width,
        order=1,
        mode="nearest"
    )

    delta2 = librosa.feature.delta(
        mfcc,
        width=width,
        order=2,
        mode="nearest"
    )

    feats = np.vstack([
        mfcc,
        delta,
        delta2
    ]).T.astype(np.float64)

    feats = np.nan_to_num(
        feats,
        nan=0.0,
        posinf=0.0,
        neginf=0.0
    )

    return feats


def extract_features(path: str) -> np.ndarray:
    return _extract_cached(
        os.path.abspath(path),
        os.path.getmtime(path)
    ).copy()


class FullHistoryMonitor(ConvergenceMonitor):

    def _reset(self):
        super()._reset()
        self.full_history = []

    def report(self, log_prob):
        self.full_history.append(float(log_prob))
        super().report(log_prob)


def make_model(
    n_states: int,
    n_mix: int,
    n_iter: int = N_ITER
):
    model = hmm.GMMHMM(
        n_components=n_states,
        n_mix=n_mix,
        covariance_type="diag",
        n_iter=n_iter,
        tol=TOL,
        random_state=SEED,
        init_params="",
        params="tmcw",
        min_covar=1e-2,
        # hmmlearn's GMMHMM defaults covars_prior to -1.5 for "diag", which makes
        # the M-step denominator (post_mix_sum + 1 + 2*(prior+1)) equal to the
        # mixture's occupancy. A mixture that receives no frames then divides
        # 0/0 -> NaN covariances ("Degenerate mixture covariance"). A positive
        # prior keeps the denominator > 0 and regularizes empty mixtures.
        covars_prior=1e-2,
        covars_weight=1.0
    )

    start = np.zeros(n_states)
    start[0] = 1.0

    trans = np.zeros((n_states, n_states))

    for i in range(n_states - 1):
        trans[i, i] = 0.6
        trans[i, i + 1] = 0.4

    trans[-1, -1] = 1.0

    model.startprob_ = start
    model.transmat_ = trans
    model.monitor_ = FullHistoryMonitor(
        TOL,
        n_iter,
        False
    )

    return model


def init_model(model, sequences: List[np.ndarray]):
    states = model.n_components
    mixes = model.n_mix
    dim = sequences[0].shape[1]

    buckets = [[] for _ in range(states)]

    for seq in sequences:
        chunks = np.array_split(seq, states)

        for k, chunk in enumerate(chunks):
            if len(chunk) == 0:
                chunk = seq[-1:]

            buckets[k].append(chunk)

    all_frames = np.vstack(sequences)

    global_var = np.maximum(
        all_frames.var(axis=0),
        1e-2
    )

    means = np.zeros((states, mixes, dim))
    covars = np.zeros((states, mixes, dim))
    weights = np.zeros((states, mixes))

    for state in range(states):
        frames = np.vstack(buckets[state])
        k = min(mixes, len(frames))

        if k > 1:
            labels = KMeans(
                n_clusters=k,
                n_init=5,
                random_state=SEED
            ).fit_predict(frames)
        else:
            labels = np.zeros(len(frames), dtype=int)

        clusters = []

        for mix in range(k):
            cluster = frames[labels == mix]

            if len(cluster) == 0:
                cluster = frames

            clusters.append(cluster)

        while len(clusters) < mixes:
            clusters.append(
                max(clusters, key=len)
            )

        for mix, cluster in enumerate(clusters):
            means[state, mix] = np.mean(
                cluster,
                axis=0
            )

            covars[state, mix] = np.maximum(
                np.var(cluster, axis=0),
                0.01 * global_var
            )

            weights[state, mix] = max(
                len(cluster),
                1
            )

        weights[state] = np.maximum(
            weights[state],
            1e-3
        )

        weights[state] /= weights[state].sum()

    model.means_ = means
    model.covars_ = covars
    model.weights_ = weights

    return model


def stabilize_model(model):
    model.means_ = np.nan_to_num(
        model.means_,
        nan=0.0,
        posinf=0.0,
        neginf=0.0
    )

    covars = np.asarray(
        model.covars_,
        dtype=np.float64
    )

    covars = np.nan_to_num(
        covars,
        nan=1e-2,
        posinf=1e6,
        neginf=1e-2
    )

    model.covars_ = np.maximum(
        covars,
        1e-2
    )

    weights = np.asarray(
        model.weights_,
        dtype=np.float64
    )

    weights = np.nan_to_num(
        weights,
        nan=0.0,
        posinf=0.0,
        neginf=0.0
    )

    weights = np.maximum(
        weights,
        1e-3
    )

    weights /= weights.sum(
        axis=1,
        keepdims=True
    )

    model.weights_ = weights

    trans = np.asarray(
        model.transmat_,
        dtype=np.float64
    )

    trans = np.nan_to_num(
        trans,
        nan=0.0,
        posinf=0.0,
        neginf=0.0
    )

    for i in range(len(trans)):
        if trans[i].sum() <= 0:
            trans[i, i] = 1.0

        trans[i] /= trans[i].sum()

    model.transmat_ = trans

    return model


def train_word_models(
    features: List[np.ndarray],
    labels: List[str],
    word_codes: List[str],
    n_states: int,
    n_mix: int,
    n_iter: int = N_ITER
):
    models = {}
    histories = {}

    for code in word_codes:
        seqs = [
            x
            for x, label in zip(features, labels)
            if label == code
        ]

        if not seqs:
            raise ValueError(
                f"Fold train khong co mau cua {code}"
            )

        X = np.vstack(seqs)
        lengths = [
            len(seq)
            for seq in seqs
        ]

        model = init_model(
            make_model(
                n_states,
                n_mix,
                n_iter
            ),
            seqs
        )

        try:
            model.fit(X, lengths)
            model = stabilize_model(model)

            score = model.score(seqs[0])

            if not np.isfinite(score):
                raise ValueError(
                    "Log-likelihood khong huu han"
                )

        except Exception as exc:
            raise RuntimeError(
                f"Loi huan luyen HMM cho tu {code}, "
                f"states={n_states}, mixes={n_mix}: {exc}"
            ) from exc

        models[code] = model

        histories[code] = list(
            getattr(
                model.monitor_,
                "full_history",
                []
            )
        )

    return models, histories


def predict(
    models: Dict[str, object],
    X: np.ndarray
):
    scores = {}

    for code, model in models.items():
        try:
            score = float(model.score(X))

            scores[code] = (
                score
                if np.isfinite(score)
                else -np.inf
            )

        except Exception:
            scores[code] = -np.inf

    if not scores or all(
        not np.isfinite(v)
        for v in scores.values()
    ):
        raise RuntimeError(
            "Tat ca HMM deu cho diem khong hop le. "
            "Hay kiem tra models.joblib va MFCC."
        )

    best = max(
        scores,
        key=scores.get
    )

    return best, scores
