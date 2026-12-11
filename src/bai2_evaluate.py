import csv
import re
import numpy as np

from pathlib import Path
from sklearn.model_selection import GroupKFold

from src.bai2_segment import read_audio, stable_region
from src.features_mfcc import extract_mfcc
from src.bai2_kmeans import train_model, predict, LABELS

SEEDS = [42, 43, 44, 45, 46]


def load_dataset(folder):
    folder = Path(folder)

    records = []

    for path in sorted(folder.rglob("*")):
        if path.suffix.lower() != ".wav":
            continue

        parts = path.relative_to(folder).parts

        if len(parts) != 2:
            raise ValueError(f"Unknown layout: {path}")

        speaker = parts[0].lower()

        match = re.fullmatch(
            r"([aeiou])(?:[_-]\d+)?",
            path.stem.lower()
        )

        if match is None:
            raise ValueError(
                f"Cannot determine vowel: {path}"
            )

        vowel = match.group(1)

        x = read_audio(path)

        start, end = stable_region(x)

        records.append({
            "path": path,
            "speaker": speaker,
            "label": vowel,
            "audio": x,
            "start": start,
            "end": end
        })

    if not records:
        raise ValueError(f"No WAV files: {folder}")

    return records


def extract_dataset(records, frame_values):
    X = {}

    Y = np.array([
        r["label"] for r in records
    ])

    G = np.array([
        r["speaker"] for r in records
    ])

    for frame_ms in frame_values:
        vectors = []

        for r in records:
            x = r["audio"][
                r["start"]:r["end"]
            ]

            vector = extract_mfcc(
                x,
                frame_ms,
                n_mfcc=28
            )

            vectors.append(vector)

        X[frame_ms] = np.array(vectors)

        print(
            f"Frame {frame_ms:2d} ms:"
            f" {len(vectors)} vectors",
            flush=True
        )

    return X, Y, G


def accuracy(Y, predicted):
    return 100 * np.mean(Y == predicted)


def create_scorer(X, Y, G, k):
    n_groups = len(set(G))

    if n_groups < 2:
        raise ValueError(
            "Need at least 2 training speakers"
        )

    folds = list(
        GroupKFold(
            n_splits=min(5, n_groups)
        ).split(X[25], Y, G)
    )

    cache = {}

    def score(config):
        if config in cache:
            return cache[config]

        seed_accuracy = []
        all_sse = []
        all_iterations = []

        frame_ms = config[1]

        for seed in SEEDS:
            predicted = np.empty(
                len(Y), dtype=Y.dtype
            )

            for train_idx, val_idx in folds:
                model = train_model(
                    X[frame_ms][train_idx],
                    Y[train_idx],
                    config,
                    k,
                    seed
                )

                pred, _ = predict(
                    X[frame_ms][val_idx],
                    model
                )

                predicted[val_idx] = pred

                all_sse.append(model["sse"])

                all_iterations.append(
                    model["iterations"]
                )

            seed_accuracy.append(
                accuracy(Y, predicted)
            )

        result = {
            "accuracy": float(
                np.mean(seed_accuracy)
            ),
            "std": float(
                np.std(seed_accuracy)
            ),
            "sse": float(
                np.mean(all_sse)
            ),
            "iterations": float(
                np.mean(all_iterations)
            ),
            "seed_accuracy": seed_accuracy
        }

        cache[config] = result

        return result

    return score, cache


def save_csv(path, rows):
    if not rows:
        return

    with open(
        path,
        "w",
        newline="",
        encoding="utf-8-sig"
    ) as f:
        writer = csv.DictWriter(
            f,
            fieldnames=list(rows[0].keys())
        )

        writer.writeheader()
        writer.writerows(rows)