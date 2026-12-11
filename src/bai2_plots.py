import numpy as np
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from sklearn.decomposition import PCA
from sklearn.metrics import confusion_matrix

from src.bai2_segment import FS, EPS
from src.features_mfcc import mfcc_steps, NFFT
from src.bai2_kmeans import LABELS, train_model, predict, euclidean, weighted_euclidean
from sklearn.cluster import KMeans
from src.bai2_evaluate import save_csv, accuracy


def save_figure(fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def plot_signal(record, out):
    x = record["audio"]
    start = record["start"]
    end = record["end"]

    vowel = record["label"]

    t = np.arange(len(x)) / FS

    fig, axes = plt.subplots(
        2, 1, figsize=(10, 6)
    )

    axes[0].plot(t, x)

    axes[0].axvspan(
        start / FS,
        end / FS,
        color="orange",
        alpha=0.3
    )

    axes[0].set_title(
        f"/{vowel}/ - Original waveform"
    )

    axes[1].plot(
        t[start:end],
        x[start:end]
    )

    axes[1].set_title("Stable vowel region")

    for ax in axes:
        ax.set_xlabel("Time (s)")
        ax.set_ylabel("Amplitude")
        ax.grid(alpha=0.2)

    save_figure(
        fig, out / f"{vowel}_01_signal.png"
    )


def plot_spectrum(record, out):
    x = record["audio"]

    vowel = record["label"]

    mid = (
        record["start"] + record["end"]
    ) // 2

    fig, axes = plt.subplots(
        2, 1,
        figsize=(10, 7),
        sharex=True,
        sharey=True
    )

    for ax, ms, name in zip(
        axes,
        [40, 5],
        ["Narrowband", "Wideband"]
    ):
        n = min(
            len(x), round(FS * ms / 1000)
        )

        start = max(
            0,
            min(mid - n // 2, len(x) - n)
        )

        frame = x[start:start + n]

        window = np.hamming(n)

        mag = np.abs(
            np.fft.rfft(frame * window, 4096)
        ) / window.sum()

        f = np.fft.rfftfreq(
            4096, 1 / FS
        )

        db = 20 * np.log10(mag + EPS)

        ax.plot(f, db)

        ax.set_title(
            f"{name} spectrum - {ms} ms"
        )

        ax.set_xlim(0, 4000)
        ax.set_ylabel("Magnitude (dB)")
        ax.grid(alpha=0.2)

    axes[1].set_xlabel("Frequency (Hz)")

    fig.suptitle(f"/{vowel}/ - Spectrum comparison")

    save_figure(
        fig, out / f"{vowel}_02_spectrum.png"
    )


def plot_mfcc_steps(record, out):
    x = record["audio"][
        record["start"]:record["end"]
    ]

    vowel = record["label"]

    steps = mfcc_steps(
        x, frame_ms=25, n_mfcc=13
    )

    mid = len(steps["frames"]) // 2

    frame = steps["frames"][mid]

    t = np.arange(len(frame)) / FS * 1000

    f = np.fft.rfftfreq(
        NFFT, 1 / FS
    )

    fig, axes = plt.subplots(
        4, 2, figsize=(13, 12)
    )

    ax = axes.ravel()

    ax[0].plot(t, frame)
    ax[0].set_title("1. Original frame")
    ax[0].set_xlabel("Time (ms)")

    ax[1].plot(
        t, steps["windowed"][mid]
    )

    ax[1].set_title("2. Hamming window")
    ax[1].set_xlabel("Time (ms)")

    ax[2].plot(
        f,
        10 * np.log10(
            steps["power"][mid] + EPS
        )
    )

    ax[2].set_title("3. FFT power spectrum")
    ax[2].set_xlabel("Frequency (Hz)")

    for bank in steps["filters"]:
        ax[3].plot(f, bank)

    ax[3].set_title("4. Mel filter bank")
    ax[3].set_xlabel("Frequency (Hz)")

    ax[4].bar(
        range(40),
        steps["mel_energy"][mid]
    )

    ax[4].set_title("5. Mel energy")
    ax[4].set_xlabel("Filter index")

    ax[5].bar(
        range(40),
        steps["log_energy"][mid]
    )

    ax[5].set_title("6. Log Mel energy")
    ax[5].set_xlabel("Filter index")

    im = ax[6].imshow(
        steps["mfcc"].T,
        aspect="auto",
        origin="lower"
    )

    ax[6].set_title("7. MFCC matrix")
    ax[6].set_xlabel("Frame")
    ax[6].set_ylabel("Coefficient")

    fig.colorbar(im, ax=ax[6])

    ax[7].stem(
        np.arange(13),
        steps["vector"]
    )

    ax[7].set_title("8. Mean MFCC vector")
    ax[7].set_xlabel("Coefficient")

    fig.suptitle(
        f"/{vowel}/ - MFCC extraction"
    )

    save_figure(
        fig, out / f"{vowel}_03_mfcc_steps.png"
    )


def plot_mfcc_comparison(record, n_best, out):
    x = record["audio"][
        record["start"]:record["end"]
    ]

    vowel = record["label"]

    before = mfcc_steps(
        x, 25, 13
    )["mfcc"]

    after = mfcc_steps(
        x, 25, n_best
    )["mfcc"]

    vmin = min(before.min(), after.min())
    vmax = max(before.max(), after.max())

    fig, axes = plt.subplots(
        2, 2, figsize=(12, 8)
    )

    for i, data in enumerate([before, after]):
        im = axes[i, 0].imshow(
            data.T,
            aspect="auto",
            origin="lower",
            vmin=vmin,
            vmax=vmax
        )

        name = "Before" if i == 0 else "After"

        axes[i, 0].set_title(
            f"{name}: {data.shape[1]} MFCC"
        )

        axes[i, 0].set_xlabel("Frame")
        axes[i, 0].set_ylabel("Coefficient")

        fig.colorbar(im, ax=axes[i, 0])

        axes[i, 1].stem(
            np.arange(data.shape[1]),
            data.mean(axis=0)
        )

        axes[i, 1].set_title(
            f"{name}: Mean vector"
        )

        axes[i, 1].set_xlabel("Coefficient")

    save_figure(
        fig, out / f"{vowel}_04_mfcc_compare.png"
    )


def plot_normalization(X, Y, out):
    A = X[:, :13]

    mean = A.mean(axis=0)
    std = np.maximum(A.std(axis=0), EPS)

    Z = (A - mean) / std

    fig, axes = plt.subplots(
        2, 1, figsize=(11, 8)
    )

    axes[0].boxplot(A)
    axes[0].set_title("Before: Original MFCC")

    axes[1].boxplot(Z)
    axes[1].set_title("After: Z-score MFCC")

    for ax in axes:
        ax.set_xlabel("Coefficient (1 = C0)")
        ax.set_ylabel("Value")
        ax.grid(alpha=0.2)

    save_figure(
        fig, out / "TN2_normalization.png"
    )

    fig, axes = plt.subplots(
        1, 2, figsize=(12, 5)
    )

    for ax, data, name in zip(
        axes,
        [A, Z],
        ["Before Z-score", "After Z-score"]
    ):
        P = PCA(
            n_components=2
        ).fit_transform(data)

        for v in LABELS:
            mask = Y == v

            ax.scatter(
                P[mask, 0],
                P[mask, 1],
                label=v,
                alpha=0.75
            )

        ax.set_title(name)
        ax.set_xlabel("PC1")
        ax.set_ylabel("PC2")
        ax.legend()

    save_figure(
        fig, out / "TN2_pca.png"
    )


def plot_kmeans_comparison(X, Y, k, out):
    A = X[:, :13]

    pca = PCA(n_components=2).fit(A)

    P = pca.transform(A)

    fig, axes = plt.subplots(
        2, 2, figsize=(12, 9),
        sharex=True,
        sharey=True
    )

    for i, init in enumerate(
        ["random", "k-means++"]
    ):
        config = (
            13, 25, False, init, False
        )

        model = train_model(
            X, Y, config, k, 42
        )

        for j, key in enumerate([
            "initial_centers", "centers"
        ]):
            ax = axes[i, j]

            centers = pca.transform(
                model[key]
            )

            for v in LABELS:
                mask = Y == v
                cmask = model["labels"] == v

                points = ax.scatter(
                    P[mask, 0],
                    P[mask, 1],
                    label=v,
                    alpha=0.6
                )

                ax.scatter(
                    centers[cmask, 0],
                    centers[cmask, 1],
                    marker="X",
                    s=110,
                    color=points.get_facecolor(),
                    edgecolors="black"
                )

            stage = (
                "Initial centers"
                if j == 0
                else f"Final centers - SSE={model['sse']:.1f}"
            )

            ax.set_title(
                f"{init}: {stage}"
            )

            ax.set_xlabel("PC1")
            ax.set_ylabel("PC2")
            ax.legend()

    save_figure(
        fig, out / "TN3_kmeans_comparison.png"
    )


def plot_weights(X, out):
    A = X[:, :13]

    weights = 1 / np.maximum(
        A.std(axis=0), EPS
    ) ** 2

    weights = weights / weights.mean()

    fig, axes = plt.subplots(
        2, 1,
        figsize=(10, 7),
        sharex=True,
        sharey=True
    )

    axes[0].bar(
        range(13), np.ones(13)
    )

    axes[0].set_title(
        "Before: Euclidean weights"
    )

    axes[1].bar(
        range(13), weights
    )

    axes[1].set_title(
        "After: Relative inverse variance weights"
    )

    for ax in axes:
        ax.set_ylabel("Relative weight")
        ax.set_xticks(range(13))

    axes[1].set_xlabel("MFCC coefficient")

    save_figure(
        fig, out / "TN4_weights.png"
    )


def plot_distances(
    X, Y, Z, actual, k, out, init="random"
):
    fig, axes = plt.subplots(
        1, 2, figsize=(12, 5)
    )

    for ax, weighted in zip(
        axes, [False, True]
    ):
        config = (
            13, 25, False, init, weighted
        )

        model = train_model(
            X, Y, config, k, 42
        )

        pred, distances = predict(
            Z[:1], model
        )

        values = [
            distances[0, model["labels"] == v].min()
            for v in LABELS
        ]

        ax.bar(LABELS, values)

        name = (
            "Weighted Euclidean"
            if weighted else "Euclidean"
        )

        ax.set_title(
            f"{name}\nPrediction: {pred[0]}"
        )

        ax.set_xlabel("Vowel")
        ax.set_ylabel("Minimum distance")

    fig.suptitle(
        f"Recognition example - Actual: {actual[0]}"
    )

    save_figure(
        fig, out / "TN4_distance_comparison.png"
    )


def plot_survey(values, scores, xlabel, name, out):
    fig, ax = plt.subplots(
        figsize=(9, 5)
    )

    ax.plot(values, scores, "o-")

    for x, y in zip(values, scores):
        ax.annotate(
            f"{y:.1f}%",
            (x, y),
            xytext=(0, 8),
            textcoords="offset points",
            ha="center"
        )

    ax.set_xlabel(xlabel)
    ax.set_ylabel("CV accuracy (%)")
    ax.set_title(name)
    ax.set_xticks(values)

    ax.set_ylim(
        max(0, min(scores) - 10),
        min(110, max(scores) + 10)
    )

    ax.grid(alpha=0.3)

    save_figure(
        fig, out / f"{name}.png"
    )


def plot_initialization(random_result, plus_result, out):
    fig, axes = plt.subplots(
        1, 3, figsize=(13, 5)
    )

    for ax, key, title in zip(
        axes,
        ["accuracy", "sse", "iterations"],
        ["CV Accuracy (%)", "Mean SSE", "Mean iterations"]
    ):
        bars = ax.bar(
            ["Random", "K-means++"],
            [
                random_result[key],
                plus_result[key]
            ]
        )

        ax.bar_label(bars, fmt="%.2f")
        ax.set_title(title)
        ax.margins(y=0.2)

    save_figure(
        fig, out / "TN3_metrics.png"
    )


def plot_comparison(rows, out):
    names = [
        r["experiment"] for r in rows
    ]

    cv = [
        r["cv_accuracy"] for r in rows
    ]

    fig, ax = plt.subplots(
        figsize=(12, 6)
    )

    x = np.arange(len(names))

    has_test = all(
        r["test_accuracy"] != ""
        for r in rows
    )

    if has_test:
        a = ax.bar(
            x - 0.18, cv, 0.36,
            label="Validation"
        )

        b = ax.bar(
            x + 0.18,
            [r["test_accuracy"] for r in rows],
            0.36,
            label="Test"
        )

        ax.bar_label(a, fmt="%.1f")
        ax.bar_label(b, fmt="%.1f")
    else:
        a = ax.bar(
            x, cv, label="Validation"
        )

        ax.bar_label(a, fmt="%.1f")

    ax.set_xticks(x)
    ax.set_xticklabels(names)
    ax.set_ylim(0, 110)

    ax.set_ylabel("Accuracy (%)")
    ax.set_title("Before and after improvements")

    ax.legend()
    ax.grid(axis="y", alpha=0.2)

    save_figure(
        fig, out / "TN6_accuracy_comparison.png"
    )


def plot_confusion_pair(
    actual, before, after, out
):
    fig, axes = plt.subplots(
        1, 2, figsize=(12, 5)
    )

    matrices = [
        confusion_matrix(
            actual, pred, labels=LABELS
        )
        for pred in [before, after]
    ]

    vmax = max(
        cm.max() for cm in matrices
    )

    for ax, cm, name in zip(
        axes,
        matrices,
        ["Before: Baseline", "After: Combined"]
    ):
        ax.imshow(
            cm,
            cmap="Blues",
            vmin=0,
            vmax=vmax
        )

        for i in range(5):
            for j in range(5):
                ax.text(
                    j, i, cm[i, j],
                    ha="center",
                    va="center",
                    color=(
                        "white"
                        if cm[i, j] > vmax / 2
                        else "black"
                    )
                )

        ax.set_xticks(range(5))
        ax.set_yticks(range(5))

        ax.set_xticklabels(LABELS)
        ax.set_yticklabels(LABELS)

        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
        ax.set_title(name)

    save_figure(
        fig, out / "TN6_confusion_comparison.png"
    )

def calculate_sse(X, centers):
    distances = (
        X[:, None, :] - centers[None, :, :]
    ) ** 2

    return float(
        distances.sum(axis=2).min(axis=1).sum()
    )


def fit_kmeans(X, initial, iterations):
    return KMeans(
        n_clusters=len(initial),
        init=initial.copy(),
        n_init=1,
        max_iter=iterations,
        random_state=42
    ).fit(X)


def get_history(X, initial, expected):
    fitted = fit_kmeans(X, initial, 300)

    np.testing.assert_allclose(
        fitted.cluster_centers_,
        expected,
        rtol=1e-6,
        atol=1e-6
    )

    history = [initial.copy()]

    for step in range(1, fitted.n_iter_ + 1):
        model = fit_kmeans(X, initial, step)

        history.append(
            model.cluster_centers_.copy()
        )

    history = np.array(history)

    sse = np.array([
        calculate_sse(X, centers)
        for centers in history
    ])

    np.testing.assert_allclose(
        sse[-1],
        fitted.inertia_,
        rtol=1e-6,
        atol=1e-6
    )

    return history, sse


def collect_history(X, Y, model):
    histories = {}

    for vowel in LABELS:
        data = X[Y == vowel]
        mask = model["labels"] == vowel

        initial = model["initial_centers"][mask]
        expected = model["centers"][mask]

        history, sse = get_history(
            data,
            initial,
            expected
        )

        histories[vowel] = {
            "centers": history,
            "sse": sse
        }

    return histories


def total_sse(histories):
    max_length = max(
        len(item["sse"])
        for item in histories.values()
    )

    total = np.zeros(max_length)

    for item in histories.values():
        sse = item["sse"]

        padded = np.pad(
            sse,
            (0, max_length - len(sse)),
            mode="edge"
        )

        total += padded

    return total


def plot_convergence(random_history, plus_history, figures, tables):
    fig, axes = plt.subplots(
        2, 3,
        figsize=(15, 9)
    )

    axes = axes.ravel()

    rows = []

    for i, vowel in enumerate(LABELS):
        ax = axes[i]

        for method, histories in [
            ("Random", random_history),
            ("K-means++", plus_history)
        ]:
            sse = histories[vowel]["sse"]

            ax.plot(
                np.arange(len(sse)),
                sse,
                marker="o",
                label=method
            )

            for step, value in enumerate(sse):
                rows.append({
                    "method": method,
                    "vowel": vowel,
                    "iteration": step,
                    "sse": float(value)
                })

        ax.set_title(f"Vowel /{vowel}/")
        ax.set_xlabel("Iteration")
        ax.set_ylabel("SSE")
        ax.grid(alpha=0.25)
        ax.legend()

    ax = axes[-1]

    for method, histories in [
        ("Random", random_history),
        ("K-means++", plus_history)
    ]:
        sse = total_sse(histories)

        ax.plot(
            np.arange(len(sse)),
            sse,
            marker="o",
            label=method
        )

        for step, value in enumerate(sse):
            rows.append({
                "method": method,
                "vowel": "all",
                "iteration": step,
                "sse": float(value)
            })

    ax.set_title("Total SSE - all vowels")
    ax.set_xlabel("Iteration")
    ax.set_ylabel("Total SSE")
    ax.grid(alpha=0.25)
    ax.legend()

    fig.suptitle(
        "K-means convergence on full training data"
    )

    save_figure(fig, figures / "sse_convergence.png")

    save_csv(
        tables / "convergence.csv",
        rows
    )


def plot_trajectory(X, Y, histories, figures):
    fig, axes = plt.subplots(
        2, 3,
        figsize=(15, 9)
    )

    axes = axes.ravel()

    for i, vowel in enumerate(LABELS):
        ax = axes[i]

        points = X[Y == vowel]

        history = histories[vowel]["centers"]

        ax.scatter(
            points[:, 1],
            points[:, 2],
            color="gray",
            alpha=0.5,
            label="Training samples"
        )

        for c in range(history.shape[1]):
            path = history[:, c, :]

            line, = ax.plot(
                path[:, 1],
                path[:, 2],
                marker="o",
                linewidth=1.5,
                label=f"Cluster {c + 1}"
            )

            color = line.get_color()

            ax.scatter(
                path[0, 1],
                path[0, 2],
                marker="o",
                s=100,
                facecolors="none",
                edgecolors=color,
                linewidths=2
            )

            ax.scatter(
                path[-1, 1],
                path[-1, 2],
                marker="X",
                s=120,
                color=color,
                edgecolors="black"
            )

        ax.set_title(f"Vowel /{vowel}/")
        ax.set_xlabel("MFCC C1")
        ax.set_ylabel("MFCC C2")
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8)

    axes[-1].axis("off")

    axes[-1].text(
        0.05,
        0.7,
        "Circle: Initial centroid\n"
        "Line: Centroid trajectory\n"
        "X: Final centroid",
        fontsize=12,
        transform=axes[-1].transAxes
    )

    fig.suptitle(
        "K-means++ centroid trajectories"
    )

    save_figure(
        fig,
        figures / "centroid_trajectory.png"
    )


def plot_iterations(X, Y, histories, figures):
    vowel = "a"

    points = X[Y == vowel]

    history = histories[vowel]["centers"]
    sse = histories[vowel]["sse"]

    last = len(history) - 1

    stages = sorted({
        0,
        last // 2,
        last
    })

    fig, axes = plt.subplots(
        1,
        len(stages),
        figsize=(5 * len(stages), 5),
        sharex=True,
        sharey=True,
        squeeze=False
    )

    for ax, step in zip(axes.ravel(), stages):
        centers = history[step]

        distances = (
            points[:, None, :]
            - centers[None, :, :]
        ) ** 2

        assigned = distances.sum(axis=2).argmin(axis=1)

        for c in range(history.shape[1]):
            cluster = points[assigned == c]

            ax.scatter(
                cluster[:, 1],
                cluster[:, 2],
                color=f"C{c}",
                alpha=0.65
            )

            ax.scatter(
                centers[c, 1],
                centers[c, 2],
                marker="X",
                s=150,
                color=f"C{c}",
                edgecolors="black"
            )

        ax.set_title(
            f"Iteration {step}\n"
            f"SSE = {sse[step]:.2f}"
        )

        ax.set_xlabel("MFCC C1")
        ax.set_ylabel("MFCC C2")
        ax.grid(alpha=0.25)

    fig.suptitle(
        "K-means++ clustering stages - vowel /a/"
    )

    save_figure(
        fig,
        figures / "clustering_iterations.png"
    )


def class_distances(distances, labels):
    return np.array([
        distances[:, labels == vowel].min(axis=1)
        for vowel in LABELS
    ]).T


def plot_distance_comparison(X, TY, records, model, predicted, figures, tables):
    X = X[:, :model["config"][0]]

    before = euclidean(
        X,
        model["centers"]
    )

    after = weighted_euclidean(
        X,
        model["centers"],
        model["weights"]
    )

    D1 = class_distances(
        before,
        model["labels"]
    )

    D2 = class_distances(
        after,
        model["labels"]
    )

    labels = np.array(LABELS)

    p1 = labels[D1.argmin(axis=1)]
    p2 = labels[D2.argmin(axis=1)]

    corrected = np.flatnonzero(
        (p1 != TY) & (p2 == TY)
    )

    # Chọn một mẫu minh họa tác dụng của trọng số.
    # Không dùng mẫu này để điều chỉnh mô hình.

    idx = (
        int(corrected[0])
        if len(corrected)
        else 0
    )

    fig, axes = plt.subplots(
        1, 2,
        figsize=(12, 5)
    )

    for ax, values, pred, title in [
        (axes[0], D1[idx], p1[idx], "Euclidean"),
        (axes[1], D2[idx], p2[idx], "Weighted Euclidean")
    ]:
        colors = [
            "green" if v == pred else "steelblue"
            for v in LABELS
        ]

        bars = ax.bar(
            LABELS,
            values,
            color=colors
        )

        ax.bar_label(
            bars,
            fmt="%.2f",
            padding=3
        )

        ax.set_ylim(
            0,
            max(values) * 1.2 + 1e-8
        )

        ax.set_xlabel("Vowel")
        ax.set_ylabel("Minimum distance")

        ax.set_title(
            f"{title}\n"
            f"Prediction: /{pred}/"
        )

        ax.grid(axis="y", alpha=0.2)

    speaker = records[idx]["speaker"]

    fig.suptitle(
        f"Distance comparison - {speaker}"
        f" - Actual: /{TY[idx]}/"
    )

    save_figure(
        fig,
        figures / "distance_comparison.png"
    )

    rows = []

    for i, record in enumerate(records):
        for j, vowel in enumerate(LABELS):
            rows.append({
                "speaker": record["speaker"],
                "actual": TY[i],
                "candidate": vowel,
                "euclidean": float(D1[i, j]),
                "weighted_euclidean": float(D2[i, j])
            })

    save_csv(
        tables / "distance_comparison.csv",
        rows
    )

    print(
        "Euclidean TEST:",
        f"{accuracy(TY, p1):.2f}%"
    )

    print(
        "Weighted Euclidean TEST:",
        f"{accuracy(TY, p2):.2f}%"
    )

    print(
        "Illustrative sample:",
        records[idx]["path"]
    )

    print(
        "Corrected samples:",
        len(corrected)
    )

    # Kiểm tra kết quả mô hình chính.


    np.testing.assert_array_equal(
        predicted,
        p2
    )

    print(
        "Final correct:",
        np.sum(predicted == TY),
        "/",
        len(TY)
    )



def plot_training_convergence(X, Y, model, k, seed, figures, tables):
    X = X[:, :model["config"][0]]

    config = list(model["config"])
    config[3] = "random"

    random_model = train_model(X, Y, tuple(config), k, seed)

    random_history = collect_history(X, Y, random_model)
    plus_history = collect_history(X, Y, model)

    for history, fitted in [(random_history, random_model), (plus_history, model)]:
        np.testing.assert_allclose(
            total_sse(history)[-1], fitted["sse"],
            rtol=1e-6, atol=1e-6
        )

    plot_convergence(random_history, plus_history, figures, tables)
    plot_trajectory(X, Y, plus_history, figures)
    plot_iterations(X, Y, plus_history, figures)

    print("Convergence verification: PASSED")
    print("Random final SSE:", random_model["sse"])
    print("K-means++ final SSE:", model["sse"])
