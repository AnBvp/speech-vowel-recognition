import argparse
import numpy as np
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from pathlib import Path
from threadpoolctl import threadpool_limits
from sklearn.metrics import confusion_matrix

from src.bai2_segment import FS

from src.bai2_kmeans import (
    LABELS,
    N_INIT,
    train_model,
    predict
)

from src.bai2_evaluate import (
    load_dataset,
    extract_dataset,
    create_scorer,
    accuracy,
    save_csv
)

from src.bai2_plots import (
    save_figure,
    plot_signal,
    plot_spectrum,
    plot_mfcc_steps,
    plot_weights,
    plot_training_convergence,
    plot_distance_comparison
)


ROOT = Path(__file__).resolve().parent


RESULT_DIR = ROOT / "results" / "bai2"

N_MFCC = 13
FRAME_MS = 25
K_VALUES = [2, 3, 4, 5]
SEED = 42

CONFIG = (
    N_MFCC,
    FRAME_MS,
    False,
    "k-means++",
    True
)


def plot_k_survey(rows, out):
    k = [r["k"] for r in rows]
    acc = [r["cv_accuracy"] for r in rows]
    std = [r["cv_std"] for r in rows]

    fig, ax = plt.subplots(figsize=(8, 5))

    ax.errorbar(
        k,
        acc,
        yerr=std,
        marker="o",
        capsize=5
    )

    for x, y, s in zip(k, acc, std):
        ax.annotate(
            f"{y:.2f}%",
            (x, y + s),
            xytext=(0, 8),
            textcoords="offset points",
            ha="center"
        )

    ax.set_xticks(k)
    ax.set_ylim(
        max(0, min(acc) - max(std) - 5),
        min(105, max(acc) + max(std) + 5)
    )

    ax.set_xlabel("Number of clusters K")
    ax.set_ylabel("CV Accuracy (%)")
    ax.set_title("K-means++ cluster survey")
    ax.grid(alpha=0.3)

    save_figure(
        fig, out / "k_survey.png"
    )


def plot_mfcc_2d(X, Y, model, out):
    fig, axes = plt.subplots(
        1, 2,
        figsize=(13, 5),
        sharex=True,
        sharey=True
    )

    for ax, centers, title in zip(
        axes,
        [
            model["initial_centers"],
            model["centers"]
        ],
        [
            "Initial centroids",
            "Final centroids"
        ]
    ):
        for vowel in LABELS:
            mask = Y == vowel

            points = ax.scatter(
                X[mask, 1],
                X[mask, 2],
                label=f"/{vowel}/",
                alpha=0.65
            )

            C = centers[
                model["labels"] == vowel
            ]

            ax.scatter(
                C[:, 1],
                C[:, 2],
                marker="X",
                s=130,
                c=points.get_facecolor(),
                edgecolors="black"
            )

        ax.set_xlabel("MFCC C1")
        ax.set_ylabel("MFCC C2")
        ax.set_title(title)
        ax.grid(alpha=0.2)
        ax.legend()

    fig.suptitle(
        "Vowel distribution and K-means++ centroids"
    )

    save_figure(
        fig, out / "mfcc_2d.png"
    )


def plot_templates(model, k, out):
    fig, axes = plt.subplots(
        5, 1,
        figsize=(10, 12),
        sharex=True
    )

    for ax, vowel in zip(axes, LABELS):
        centers = model["centers"][
            model["labels"] == vowel
        ]

        for i, center in enumerate(centers):
            ax.plot(
                np.arange(N_MFCC),
                center,
                marker="o",
                label=f"Cluster {i + 1}"
            )

        ax.set_title(f"Vowel /{vowel}/")
        ax.set_ylabel("MFCC")
        ax.grid(alpha=0.2)
        ax.legend(fontsize=8)

    axes[-1].set_xlabel("MFCC coefficient")

    fig.suptitle(
        f"MFCC representative vectors - K={k}"
    )

    save_figure(
        fig, out / "mfcc_templates.png"
    )


def plot_confusion(Y, predicted, out):
    cm = confusion_matrix(
        Y,
        predicted,
        labels=LABELS
    )

    fig, ax = plt.subplots(figsize=(7, 6))

    im = ax.imshow(
        cm,
        cmap="Blues"
    )

    for i in range(len(LABELS)):
        for j in range(len(LABELS)):
            ax.text(
                j, i,
                cm[i, j],
                ha="center",
                va="center",
                color=(
                    "white"
                    if cm[i, j] > cm.max() / 2
                    else "black"
                )
            )

    ax.set_xticks(
        range(len(LABELS)), LABELS
    )

    ax.set_yticks(
        range(len(LABELS)), LABELS
    )

    ax.set_xlabel("Predicted vowel")
    ax.set_ylabel("Actual vowel")

    ax.set_title(
        f"Confusion Matrix - "
        f"Accuracy {accuracy(Y, predicted):.2f}%"
    )

    fig.colorbar(im, ax=ax)

    save_figure(
        fig, out / "confusion_matrix.png"
    )

    rows = []

    for i, vowel in enumerate(LABELS):
        row = {"actual": vowel}

        for j, label in enumerate(LABELS):
            row[label] = int(cm[i, j])

        rows.append(row)

    return rows


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--cv-only", action="store_true")
    parser.add_argument("--data", type=Path, default=ROOT / "data")

    args = parser.parse_args()

    train_dir = args.data / "NguyenAmHuanLuyen-16k"
    test_dir = args.data / "NguyenAmKiemThu-16k"

    out = RESULT_DIR / "cv" if args.cv_only else RESULT_DIR

    figures = out / "figures"
    tables = out / "tables"

    figures.mkdir(parents=True, exist_ok=True)
    tables.mkdir(parents=True, exist_ok=True)

    print("=" * 65)
    print("BAI 2 - OPTIMIZED VOWEL RECOGNITION")
    print("=" * 65)

    print("Sample rate:", FS)
    print("Segmentation: STE S4")
    print("MFCC:", N_MFCC)
    print("Frame length:", FRAME_MS, "ms")
    print("Initialization: K-means++")
    print("Number of initializations:", N_INIT)
    print("Distance: Weighted Euclidean")

    if N_INIT != 10:
        raise ValueError(
            "Set N_INIT = 10 in recognition.py"
        )

    # Load training data

    train_records = load_dataset(train_dir)

    X, Y, G = extract_dataset(
        train_records,
        [FRAME_MS]
    )

    train_X = X[FRAME_MS]

    print("\nTRAIN files:", len(Y))
    print("TRAIN speakers:", len(set(G)))

    for vowel in LABELS:
        print(
            f"/{vowel}/:",
            np.sum(Y == vowel)
        )

    # Survey K

    rows = []

    print("\nK SURVEY")
    print("-" * 65)

    for k in K_VALUES:
        score, _ = create_scorer(
            X, Y, G, k
        )

        result = score(CONFIG)

        rows.append({
            "k": k,
            "n_mfcc": N_MFCC,
            "frame_ms": FRAME_MS,
            "n_init": N_INIT,
            "initialization": "k-means++",
            "distance": "weighted_euclidean",
            "cv_accuracy": result["accuracy"],
            "cv_std": result["std"],
            "sse": result["sse"],
            "iterations": result["iterations"]
        })

        print(
            f"K = {k} | "
            f"Accuracy = {result['accuracy']:.2f}% | "
            f"STD = {result['std']:.4f}",
            flush=True
        )

    # Select best K on TRAIN

    best = min(
        rows,
        key=lambda r: (
            -r["cv_accuracy"],
            r["cv_std"],
            r["k"]
        )
    )

    best_k = best["k"]

    save_csv(
        tables / "k_survey.csv",
        rows
    )

    save_csv(
        tables / "best_config.csv",
        [best]
    )

    plot_k_survey(
        rows,
        figures
    )

    print("\nBEST CONFIGURATION")
    print("-" * 65)

    print("K:", best_k)
    print("MFCC:", N_MFCC)
    print("Frame:", FRAME_MS, "ms")
    print("Initialization: K-means++")
    print("N_INIT:", N_INIT)
    print("Distance: Weighted Euclidean")

    print(
        "CV Accuracy:",
        f"{best['cv_accuracy']:.2f}%"
    )

    print(
        "CV STD:",
        f"{best['cv_std']:.4f}"
    )

    # Train final model

    model = train_model(
        train_X,
        Y,
        CONFIG,
        k=best_k,
        seed=SEED
    )

    print(
        "\nNumber of representative vectors:",
        len(model["centers"])
    )

    # Save model

    np.savez(
        out / "vowel_model.npz",
        centers=model["centers"],
        labels=model["labels"],
        weights=model["weights"],
        k=best_k,
        n_mfcc=N_MFCC,
        frame_ms=FRAME_MS
    )

    # Visualize training data

    for vowel in LABELS:
        record = next(
            r for r in train_records
            if r["label"] == vowel
        )

        plot_signal(record, figures)
        plot_spectrum(record, figures)
        plot_mfcc_steps(record, figures)

    plot_mfcc_2d(
        train_X,
        Y,
        model,
        figures
    )

    plot_templates(
        model,
        best_k,
        figures
    )

    plot_weights(
        train_X,
        figures
    )

    plot_training_convergence(train_X, Y, model, best_k, SEED, figures, tables)

    # Evaluate test data

    if not args.cv_only:
        print("\nTEST EVALUATION")
        print("-" * 65)

        test_records = load_dataset(test_dir)

        TX, TY, TG = extract_dataset(
            test_records,
            [FRAME_MS]
        )

        if set(G) & set(TG):
            raise ValueError(
                "TRAIN and TEST speaker IDs overlap"
            )

        predicted, distances = predict(
            TX[FRAME_MS],
            model
        )

        plot_distance_comparison(TX[FRAME_MS], TY, test_records, model, predicted, figures, tables)

        test_acc = accuracy(
            TY, predicted
        )

        correct = int(
            np.sum(TY == predicted)
        )

        print("TEST files:", len(TY))
        print("TEST speakers:", len(set(TG)))
        print("Correct:", correct, "/", len(TY))

        print(
            "TEST Accuracy:",
            f"{test_acc:.2f}%"
        )

        prediction_rows = []

        for record, p, d in zip(
            test_records,
            predicted,
            distances
        ):
            prediction_rows.append({
                "file": str(
                    record["path"].relative_to(
                        test_dir
                    )
                ),
                "speaker": record["speaker"],
                "actual": record["label"],
                "predicted": p,
                "correct": record["label"] == p,
                "min_distance": float(d.min())
            })

        save_csv(
            tables / "test_predictions.csv",
            prediction_rows
        )

        save_csv(
            tables / "test_result.csv",
            [{
                "k": best_k,
                "cv_accuracy": best["cv_accuracy"],
                "cv_std": best["cv_std"],
                "test_accuracy": test_acc,
                "correct": correct,
                "total": len(TY)
            }]
        )

        cm_rows = plot_confusion(
            TY,
            predicted,
            figures
        )

        save_csv(
            tables / "confusion_matrix.csv",
            cm_rows
        )

    print("\nResults:", out.resolve())
    print("DONE!")


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()