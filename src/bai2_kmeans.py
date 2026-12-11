import numpy as np

from sklearn.cluster import KMeans, kmeans_plusplus

from src.features_mfcc import fit_normalization, normalize

LABELS = list("aeiou")

N_INIT = 10


def initialize_centers(X, k, method, seed):
    if method == "k-means++":
        centers, _ = kmeans_plusplus(
            X,
            n_clusters=k,
            random_state=seed
        )
    else:
        rng = np.random.RandomState(seed)

        indices = rng.choice(
            len(X), k, replace=False
        )

        centers = X[indices]

    return centers.copy()


def train_kmeans(X, k, method="random", seed=42):
    best_model = None
    best_initial = None

    for i in range(N_INIT):
        current_seed = seed + i

        initial = initialize_centers(
            X, k, method, current_seed
        )

        model = KMeans(
            n_clusters=k,
            init=initial,
            n_init=1,
            random_state=current_seed,
            max_iter=300
        )

        model.fit(X)

        if (
            best_model is None
            or model.inertia_ < best_model.inertia_
        ):
            best_model = model
            best_initial = initial.copy()

    return best_model, best_initial


def euclidean(X, centers):
    diff = X[:, None, :] - centers[None, :, :]

    return np.sqrt(
        np.sum(diff ** 2, axis=2)
    )


def weighted_euclidean(X, centers, weights):
    diff = X[:, None, :] - centers[None, :, :]

    return np.sqrt(
        np.sum(diff ** 2 * weights, axis=2)
    )


def train_model(X, Y, config, k=5, seed=42):
    n_mfcc, frame_ms, zscore, init, weighted = config

    A = X[:, :n_mfcc].copy()

    mean, std = fit_normalization(A)

    if zscore:
        A = normalize(A, mean, std)

    centers = []
    initial_centers = []
    labels = []

    sse = 0
    iterations = 0

    for vowel in LABELS:
        C = A[Y == vowel]

        if len(C) < k:
            raise ValueError(
                f"Not enough samples: /{vowel}/, K={k}"
            )

        model, initial = train_kmeans(
            C, k, init, seed
        )

        centers.extend(model.cluster_centers_)
        initial_centers.extend(initial)
        labels.extend([vowel] * k)

        sse += model.inertia_
        iterations += model.n_iter_

    weights = 1 / std ** 2

    return {
        "config": config,
        "centers": np.array(centers),
        "initial_centers": np.array(initial_centers),
        "labels": np.array(labels),
        "mean": mean,
        "std": std,
        "weights": weights,
        "sse": sse,
        "iterations": iterations
    }


def predict(X, model):
    n_mfcc, frame_ms, zscore, init, weighted = (
        model["config"]
    )

    B = X[:, :n_mfcc].copy()

    if zscore:
        B = normalize(
            B, model["mean"], model["std"]
        )

    if weighted:
        distances = weighted_euclidean(
            B,
            model["centers"],
            model["weights"]
        )
    else:
        distances = euclidean(
            B, model["centers"]
        )

    predictions = model["labels"][
        distances.argmin(axis=1)
    ]

    return predictions, distances