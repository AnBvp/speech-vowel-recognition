import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

from recognition import VOWELS
from segment import stable_region


def save_figure(path):
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def plot_segment(y, sr, start, end,
                 ste, starts, threshold, path):

    s1, s2 = stable_region(start, end)
    time = np.arange(len(y)) / sr

    fig, axes = plt.subplots(3, 1, figsize=(12, 8))

    axes[0].plot(time, y)
    axes[0].axvspan(
        start / sr, end / sr,
        color="green", alpha=0.2
    )
    axes[0].axvspan(
        s1 / sr, s2 / sr,
        color="orange", alpha=0.4
    )
    axes[0].set_title("Original signal and vowel region")

    axes[1].plot(starts / sr, ste)
    axes[1].axhline(
        threshold,
        color="red", linestyle="--"
    )
    axes[1].set_title("Short-Time Energy")

    axes[2].plot(time[s1:s2], y[s1:s2])
    axes[2].set_title("Stable region")

    for ax in axes:
        ax.set_xlabel("Time (s)")
        ax.grid(alpha=0.2)

    save_figure(path)


def plot_templates(templates, path):

    plt.figure(figsize=(10, 5))

    for vowel in VOWELS:

        vector = templates[vowel][0]

        plt.plot(
            range(13),
            vector,
            marker="o",
            label=vowel
        )

    plt.title("Five MFCC templates")
    plt.xlabel("MFCC coefficient")
    plt.ylabel("Value")
    plt.legend()
    plt.grid(alpha=0.2)

    save_figure(path)


def plot_accuracy(scores, path):

    plt.figure(figsize=(8, 5))

    names = [
        "Basic" if k == 1 else f"K={k}"
        for k, acc in scores
    ]

    values = [acc for k, acc in scores]

    bars = plt.bar(names, values)

    for bar, value in zip(bars, values):
        plt.text(
            bar.get_x() + bar.get_width() / 2,
            value + 1,
            f"{value:.2f}%",
            ha="center"
        )

    plt.ylim(0, 110)
    plt.ylabel("Accuracy (%)")
    plt.title("MFCC and K-means accuracy")

    save_figure(path)


def plot_confusion_matrix(cm, k, path):

    plt.figure(figsize=(7, 6))

    plt.imshow(cm, cmap="Blues")
    plt.colorbar()

    plt.xticks(range(5), VOWELS)
    plt.yticks(range(5), VOWELS)

    plt.xlabel("Predicted label")
    plt.ylabel("True label")
    plt.title(f"Confusion Matrix - K={k}")

    off_diagonal = cm.copy()
    np.fill_diagonal(off_diagonal, 0)

    for i in range(5):
        for j in range(5):

            plt.text(
                j, i, cm[i, j],
                ha="center",
                va="center",
                color="white"
                if cm[i, j] > cm.max() / 2
                else "black"
            )

            best_correct = (
                i == j
                and cm[i, i] == np.diag(cm).max()
            )

            worst_error = (
                i != j
                and cm[i, j] == off_diagonal.max()
                and off_diagonal.max() > 0
            )

            if best_correct or worst_error:

                color = "green" if best_correct else "orange"

                plt.gca().add_patch(
                    Rectangle(
                        (j - 0.48, i - 0.48),
                        0.96, 0.96,
                        fill=False,
                        edgecolor=color,
                        linewidth=2.5
                    )
                )

    save_figure(path)


def plot_mfcc_2d(train_data, templates, path):

    plt.figure(figsize=(9, 7))

    for vowel in VOWELS:

        X = np.vstack([
            features
            for label, features in train_data
            if label == vowel
        ])

        plt.scatter(
            X[:, 1],
            X[:, 2],
            s=10,
            alpha=0.3,
            label=vowel
        )

        centers = templates[vowel]

        plt.scatter(
            centers[:, 1],
            centers[:, 2],
            marker="x",
            color="black",
            s=100
        )

    plt.xlabel("MFCC 1")
    plt.ylabel("MFCC 2")
    plt.title("MFCC features in 2D")
    plt.legend()

    save_figure(path)