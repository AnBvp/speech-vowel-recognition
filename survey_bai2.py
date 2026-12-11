import numpy as np
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from pathlib import Path
from threadpoolctl import threadpool_limits

from src.bai2_segment import FS
from src.bai2_kmeans import N_INIT, LABELS
from src.bai2_evaluate import (
    load_dataset,
    extract_dataset,
    create_scorer,
    save_csv
)

ROOT = Path(__file__).resolve().parent

TRAIN_DIR = ROOT / "data" / "NguyenAmHuanLuyen-16k"

OUT = ROOT / "results" / "bai2" / "experiments" / "segmentation_survey"

K = 5

BASELINE = (13, 25, False, "random", False)
ADVANCED = (13, 25, False, "k-means++", True)

CONFIGS = [
    ("S0", "sliding", 0.01, 2),
    ("S1", "sliding", 0.01, 3),
    ("S2", "sliding", 0.10, 2),
    ("S3", "sliding", 0.10, 3),

    ("S4", "ste", 0.01, 2),
    ("S5", "ste", 0.01, 3),
    ("S6", "ste", 0.10, 2),
    ("S7", "ste", 0.10, 3)
]


def segment_audio(x, method, ratio, fraction):
    if method == "sliding":
        win = min(len(x), int(0.01 * FS))

        energy = np.convolve(
            x ** 2,
            np.ones(win) / win,
            mode="same"
        )

        positions = np.arange(len(energy))

        threshold = ratio * energy.max()

        active = np.flatnonzero(
            energy >= threshold
        )

        if len(active) == 0:
            start, end = 0, len(x)
        else:
            start = active[0]
            end = active[-1] + 1

    else:
        frame_length = 400
        hop_length = 160

        starts = np.arange(
            0,
            len(x) - frame_length,
            hop_length
        )

        if len(starts) == 0:
            energy = np.array([np.sum(x ** 2)])
            positions = np.array([len(x) // 2])
            threshold = ratio * energy.max()

            return 0, len(x), energy, positions, threshold

        frames = np.array([
            x[i:i + frame_length]
            for i in starts
        ])

        energy = np.sum(frames ** 2, axis=1)

        positions = starts + frame_length // 2

        threshold = ratio * energy.max()

        active = np.flatnonzero(
            energy > threshold
        )

        if len(active) == 0:
            return 0, len(x), energy, positions, threshold

        start = starts[active[0]]

        end = (
            starts[active[-1]]
            + frame_length
        )

    length = end - start

    if fraction == 2:
        quarter = length // 4

        stable_start = start + quarter
        stable_end = end - quarter

    else:
        third = length // 3

        stable_start = start + third
        stable_end = start + 2 * third

    if stable_end <= stable_start:
        stable_start, stable_end = start, end

    return (
        int(stable_start),
        int(stable_end),
        energy,
        positions,
        threshold
    )


def prepare_records(records, config):
    name, method, ratio, fraction = config

    new_records = []
    segment_rows = []

    for record in records:
        x = record["audio"]

        start, end, _, _, _ = segment_audio(
            x, method, ratio, fraction
        )

        item = record.copy()

        item["start"] = start
        item["end"] = end

        new_records.append(item)

        segment_rows.append({
            "experiment": name,
            "speaker": record["speaker"],
            "vowel": record["label"],
            "file": str(
                record["path"].relative_to(TRAIN_DIR)
            ),
            "start_ms": start / FS * 1000,
            "end_ms": end / FS * 1000,
            "duration_ms": (end - start) / FS * 1000
        })

    return new_records, segment_rows


def plot_accuracy(rows):
    names = [r["experiment"] for r in rows]

    baseline = [
        r["baseline_accuracy"] for r in rows
    ]

    advanced = [
        r["advanced_accuracy"] for r in rows
    ]

    x = np.arange(len(names))
    width = 0.36

    fig, ax = plt.subplots(figsize=(12, 6))

    b1 = ax.bar(
        x - width / 2,
        baseline,
        width,
        label="Baseline"
    )

    b2 = ax.bar(
        x + width / 2,
        advanced,
        width,
        label="Advanced TN6"
    )

    ax.bar_label(b1, fmt="%.2f", padding=3)
    ax.bar_label(b2, fmt="%.2f", padding=3)

    ax.set_xticks(x, names)
    ax.set_ylim(0, 108)
    ax.set_ylabel("CV Accuracy (%)")

    ax.set_title(
        "Comparison of vowel segmentation methods"
    )

    ax.legend()
    ax.grid(axis="y", alpha=0.25)

    fig.tight_layout()

    fig.savefig(
        OUT / "accuracy_comparison.png",
        dpi=180
    )

    plt.close(fig)


def plot_segmentation(record, best_config):
    x = record["audio"]
    vowel = record["label"]

    time = np.arange(len(x)) / FS

    configs = [
        ("Current BT2", CONFIGS[0]),
        ("Original BT1", CONFIGS[7]),
        ("Best method", best_config)
    ]

    fig, axes = plt.subplots(
        3, 2,
        figsize=(14, 9)
    )

    for i, (title, config) in enumerate(configs):
        name, method, ratio, fraction = config

        start, end, energy, positions, threshold = (
            segment_audio(
                x, method, ratio, fraction
            )
        )

        ax = axes[i, 0]

        ax.plot(
            time, x,
            color="steelblue",
            linewidth=0.8
        )

        ax.axvspan(
            start / FS,
            end / FS,
            color="green",
            alpha=0.25,
            label="Stable region"
        )

        ax.set_title(
            f"{title} - {name} | "
            f"Duration: {(end-start)/FS*1000:.1f} ms"
        )

        ax.set_xlabel("Time (s)")
        ax.set_ylabel("Amplitude")
        ax.set_xlim(0, len(x) / FS)
        ax.legend()

        ax = axes[i, 1]

        max_energy = max(
            float(energy.max()), 1e-12
        )

        ax.plot(
            positions / FS,
            energy / max_energy,
            color="darkorange"
        )

        ax.axhline(
            threshold / max_energy,
            color="red",
            linestyle="--",
            label=f"Threshold = {ratio * 100:.0f}%"
        )

        ax.axvspan(
            start / FS,
            end / FS,
            color="green",
            alpha=0.25
        )

        ax.set_title(
            f"{method} | Middle 1/{fraction}"
        )

        ax.set_xlabel("Time (s)")
        ax.set_ylabel("Normalized energy")
        ax.set_xlim(0, len(x) / FS)
        ax.set_ylim(0, 1.1)
        ax.legend()

    fig.suptitle(
        f"Segmentation comparison - vowel /{vowel}/"
    )

    fig.tight_layout()

    fig.savefig(
        OUT / f"segmentation_{vowel}.png",
        dpi=180
    )

    plt.close(fig)


def plot_duration(rows):
    names = [r["experiment"] for r in rows]

    durations = [
        r["mean_duration_ms"] for r in rows
    ]

    fig, ax = plt.subplots(figsize=(10, 5))

    bars = ax.bar(names, durations)

    ax.bar_label(
        bars,
        fmt="%.1f",
        padding=3
    )

    ax.set_ylabel("Mean stable duration (ms)")
    ax.set_title("Average stable vowel duration")

    ax.grid(axis="y", alpha=0.25)

    ax.set_ylim(
        0, max(durations) * 1.15
    )

    fig.tight_layout()

    fig.savefig(
        OUT / "duration_comparison.png",
        dpi=180
    )

    plt.close(fig)


def main():
    OUT.mkdir(
        parents=True,
        exist_ok=True
    )

    print("=" * 65)
    print("VOWEL SEGMENTATION SURVEY")
    print("=" * 65)

    print("K:", K)
    print("N_INIT:", N_INIT)

    if N_INIT != 10:
        raise ValueError(
            "Set N_INIT = 10 in recognition.py"
        )

    records = load_dataset(TRAIN_DIR)

    print("TRAIN files:", len(records))

    print(
        "TRAIN speakers:",
        len({r["speaker"] for r in records})
    )

    rows = []
    all_segments = []

    for config in CONFIGS:
        name, method, ratio, fraction = config

        print("\n" + "-" * 60)

        print(
            f"{name} | {method} | "
            f"Threshold={ratio * 100:.0f}% | "
            f"Middle=1/{fraction}",
            flush=True
        )

        segmented, segment_rows = prepare_records(
            records, config
        )

        all_segments.extend(segment_rows)

        X, Y, G = extract_dataset(
            segmented, [25]
        )

        score, _ = create_scorer(
            X, Y, G, K
        )

        baseline = score(BASELINE)
        advanced = score(ADVANCED)

        duration = np.array([
            r["duration_ms"]
            for r in segment_rows
        ])

        row = {
            "experiment": name,
            "method": method,
            "threshold_percent": ratio * 100,
            "middle": f"1/{fraction}",
            "k": K,
            "n_init": N_INIT,

            "baseline_accuracy": baseline["accuracy"],
            "baseline_std": baseline["std"],

            "advanced_accuracy": advanced["accuracy"],
            "advanced_std": advanced["std"],

            "mean_duration_ms": duration.mean(),
            "min_duration_ms": duration.min(),
            "max_duration_ms": duration.max()
        }

        rows.append(row)

        print(
            f"Baseline: {baseline['accuracy']:.2f}% "
            f"+/- {baseline['std']:.4f}"
        )

        print(
            f"Advanced: {advanced['accuracy']:.2f}% "
            f"+/- {advanced['std']:.4f}"
        )

        print(
            f"Mean duration: {duration.mean():.2f} ms"
        )

    ranked = sorted(
        rows,
        key=lambda r: (
            -r["advanced_accuracy"],
            r["advanced_std"]
        )
    )

    print("\n" + "=" * 85)
    print("FINAL RANKING")
    print("=" * 85)

    print(
        f"{'ID':<5}"
        f"{'Method':<12}"
        f"{'Threshold':>10}"
        f"{'Middle':>10}"
        f"{'Baseline':>12}"
        f"{'Advanced':>12}"
        f"{'STD':>10}"
    )

    for r in ranked:
        print(
            f"{r['experiment']:<5}"
            f"{r['method']:<12}"
            f"{r['threshold_percent']:>9.0f}%"
            f"{r['middle']:>10}"
            f"{r['baseline_accuracy']:>11.2f}%"
            f"{r['advanced_accuracy']:>11.2f}%"
            f"{r['advanced_std']:>10.4f}"
        )

    best = ranked[0]

    best_config = next(
        c for c in CONFIGS
        if c[0] == best["experiment"]
    )

    old = next(
        r for r in rows
        if r["experiment"] == "S0"
    )

    bt1 = next(
        r for r in rows
        if r["experiment"] == "S7"
    )

    print("\nBEST METHOD:", best["experiment"])
    print("Energy method:", best["method"])
    print("Threshold:", best["threshold_percent"], "%")
    print("Middle:", best["middle"])

    print(
        f"Best accuracy: "
        f"{best['advanced_accuracy']:.2f}%"
    )

    print(
        f"BT2 old accuracy: "
        f"{old['advanced_accuracy']:.2f}%"
    )

    print(
        f"BT1 segmentation accuracy: "
        f"{bt1['advanced_accuracy']:.2f}%"
    )

    print(
        f"Improvement over old BT2: "
        f"{best['advanced_accuracy'] - old['advanced_accuracy']:+.2f}"
        " percentage points"
    )

    save_csv(
        OUT / "segmentation_comparison.csv",
        ranked
    )

    save_csv(
        OUT / "segments.csv",
        all_segments
    )

    save_csv(
        OUT / "best_config.csv",
        [best]
    )

    plot_accuracy(rows)
    plot_duration(rows)

    for vowel in LABELS:
        record = next(
            r for r in records
            if r["label"] == vowel
        )

        plot_segmentation(
            record, best_config
        )

    print("\nResults saved to:", OUT)
    print("DONE")


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()