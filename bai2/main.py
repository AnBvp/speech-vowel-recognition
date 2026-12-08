import argparse
import numpy as np

from pathlib import Path
from threadpoolctl import threadpool_limits

from features_mfcc import MFCC_VALUES, FRAME_VALUES

from recognition import train_model, predict, LABELS

from evaluate import (
    load_dataset,
    extract_dataset,
    create_scorer,
    accuracy,
    save_csv
)

from visualization import (
    plot_signal,
    plot_spectrum,
    plot_mfcc_steps,
    plot_mfcc_comparison,
    plot_normalization,
    plot_kmeans_comparison,
    plot_weights,
    plot_distances,
    plot_survey,
    plot_initialization,
    plot_comparison,
    plot_confusion_pair
)

ROOT = Path(__file__).resolve().parents[1]

TRAIN_DIR = ROOT / "data" / "NguyenAmHuanLuyen-16k"
TEST_DIR = ROOT / "data" / "NguyenAmKiemThu-16k"

RESULT_DIR = ROOT / "bai2" / "results" / "advanced"

BASELINE = (13, 25, False, "random", False)


def change(config, index, value):
    result = list(config)
    result[index] = value

    return tuple(result)


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--k", type=int,
        default=5,
        choices=[2, 3, 4, 5]
    )

    parser.add_argument(
        "--test",
        action="store_true"
    )

    args = parser.parse_args()

    K = args.k

    out = RESULT_DIR / f"K_{K}"

    figures = out / "figures"
    tables = out / "tables"

    figures.mkdir(
        parents=True, exist_ok=True
    )

    tables.mkdir(
        parents=True, exist_ok=True
    )

    print("=" * 65)
    print("ADVANCED VOWEL RECOGNITION")
    print("=" * 65)

    print("TRAIN:", TRAIN_DIR)
    print("TEST :", TEST_DIR)
    print("K    :", K)

    train_records = load_dataset(TRAIN_DIR)

    print(
        "\nTraining files:",
        len(train_records)
    )

    print("\nExtracting TRAIN features...")

    X, Y, G = extract_dataset(
        train_records,
        FRAME_VALUES
    )

    print("Training speakers:", len(set(G)))

    for v in LABELS:
        print(
            f"/{v}/:",
            np.sum(Y == v)
        )

    score, cache = create_scorer(
        X, Y, G, K
    )

    def choose(configs):
        return max(
            configs,
            key=lambda c: score(c)["accuracy"]
        )

    def show_result(name, config):
        result = score(config)

        print(
            f"{name:25s} | "
            f"Accuracy: {result['accuracy']:6.2f}% | "
            f"STD: {result['std']:.2f}",
            flush=True
        )

    # TN0: Baseline

    print("\nTN0 - Baseline")

    show_result("Baseline", BASELINE)

    # TN1: MFCC count

    print("\nTN1 - MFCC count")

    mfcc_configs = []

    for n in MFCC_VALUES:
        c = change(BASELINE, 0, n)

        mfcc_configs.append(c)

        show_result(f"MFCC = {n}", c)

    best_mfcc = choose(
        [BASELINE] + mfcc_configs
    )

    # TN2: Z-score

    print("\nTN2 - Z-score normalization")

    norm = change(BASELINE, 2, True)

    show_result("Before normalization", BASELINE)
    show_result("After normalization", norm)

    # TN3: K-means++

    print("\nTN3 - K-means initialization")

    plus = change(
        BASELINE, 3, "k-means++"
    )

    show_result("Random", BASELINE)
    show_result("K-means++", plus)

    # TN4: Weighted Euclidean

    print("\nTN4 - Weighted Euclidean")

    weighted = change(
        BASELINE, 4, True
    )

    show_result("Euclidean", BASELINE)

    show_result(
        "Weighted Euclidean", weighted
    )

    # TN5: Frame length

    print("\nTN5 - Frame length")

    frame_configs = []

    for ms in FRAME_VALUES:
        c = change(BASELINE, 1, ms)

        frame_configs.append(c)

        show_result(f"Frame = {ms} ms", c)

    best_frame = choose(
        [BASELINE] + frame_configs
    )

    # TN6: Combined

    print("\nTN6 - Combined improvements")

    combined_configs = []

    for n in sorted({13, best_mfcc[0]}):
        for ms in sorted({25, best_frame[1]}):
            for init in ["random", "k-means++"]:
                for z, w in [
                    (False, False),
                    (True, False),
                    (False, True)
                ]:
                    c = (n, ms, z, init, w)

                    combined_configs.append(c)

    best = choose(
        [BASELINE] + combined_configs
    )

    show_result("Best combined", best)

    experiments = [
        ("TN0", "Baseline", BASELINE),
        ("TN1", "MFCC count", best_mfcc),
        ("TN2", "Z-score", norm),
        ("TN3", "K-means++", plus),
        ("TN4", "Weighted Euclidean", weighted),
        ("TN5", "Frame length", best_frame),
        ("TN6", "Combined", best)
    ]

    # TEST chỉ sử dụng sau khi chọn cấu hình

    test_records = None
    TX = None
    TY = None

    if args.test:
        test_records = load_dataset(TEST_DIR)

        test_speakers = {
            r["speaker"]
            for r in test_records
        }

        if set(G) & test_speakers:
            raise ValueError(
                "TRAIN and TEST speaker IDs overlap"
            )

        print(
            "\nTest files:",
            len(test_records)
        )

        print("\nExtracting TEST features...")

        TX, TY, TG = extract_dataset(
            test_records,
            FRAME_VALUES
        )

    # Comparison table

    rows = []
    prediction_rows = []

    predictions = {}

    base_accuracy = score(
        BASELINE
    )["accuracy"]

    print("\n" + "=" * 75)
    print("FINAL COMPARISON")
    print("=" * 75)

    print(
        f"{'Method':25s}"
        f"{'CV (%)':>10s}"
        f"{'Delta':>10s}"
        f"{'TEST (%)':>12s}"
    )

    for code, name, config in experiments:
        n, ms, z, init, w = config

        result = score(config)

        row = {
            "experiment": code,
            "method": name,
            "k": K,
            "n_mfcc": n,
            "frame_ms": ms,
            "zscore": z,
            "initialization": init,
            "weighted": w,
            "cv_accuracy": round(
                result["accuracy"], 4
            ),
            "cv_std": round(
                result["std"], 4
            ),
            "delta_pp": round(
                result["accuracy"] - base_accuracy,
                4
            ),
            "test_accuracy": ""
        }

        if TX is not None:
            model = train_model(
                X[ms],
                Y,
                config,
                K,
                seed=42
            )

            pred, _ = predict(
                TX[ms], model
            )

            predictions[code] = pred

            row["test_accuracy"] = round(
                accuracy(TY, pred), 4
            )

            for record, p in zip(
                test_records, pred
            ):
                prediction_rows.append({
                    "experiment": code,
                    "file": str(
                        record["path"].relative_to(
                            TEST_DIR
                        )
                    ),
                    "speaker": record["speaker"],
                    "actual": record["label"],
                    "predicted": p,
                    "correct": record["label"] == p
                })

        rows.append(row)

        test_text = (
            f"{row['test_accuracy']:.2f}"
            if row["test_accuracy"] != ""
            else "-"
        )

        print(
            f"{code + ' ' + name:25s}"
            f"{row['cv_accuracy']:10.2f}"
            f"{row['delta_pp']:+10.2f}"
            f"{test_text:>12s}"
        )

    save_csv(
        tables / "comparison.csv",
        rows
    )

    if prediction_rows:
        save_csv(
            tables / "test_predictions.csv",
            prediction_rows
        )

    # Save survey results

    survey_rows = []

    for c, result in cache.items():
        survey_rows.append({
            "n_mfcc": c[0],
            "frame_ms": c[1],
            "zscore": c[2],
            "initialization": c[3],
            "weighted": c[4],
            "accuracy": result["accuracy"],
            "std": result["std"],
            "sse": result["sse"],
            "iterations": result["iterations"]
        })

    save_csv(
        tables / "parameter_survey.csv",
        survey_rows
    )

    init_rows = []

    for c in [BASELINE, plus]:
        result = score(c)

        init_rows.append({
            "initialization": c[3],
            "accuracy": result["accuracy"],
            "std": result["std"],
            "sse": result["sse"],
            "iterations": result["iterations"]
        })

    save_csv(
        tables / "initialization.csv",
        init_rows
    )

    # Intermediate figures

    print("\nSaving intermediate figures...")

    for v in LABELS:
        record = next(
            r for r in train_records
            if r["label"] == v
        )

        plot_signal(record, figures)

        plot_spectrum(record, figures)

        plot_mfcc_steps(record, figures)

        plot_mfcc_comparison(
            record,
            best_mfcc[0],
            figures
        )

    # TN1 figures

    plot_survey(
        MFCC_VALUES,
        [
            score(c)["accuracy"]
            for c in mfcc_configs
        ],
        "Number of MFCC coefficients",
        "TN1_mfcc_survey",
        figures
    )

    # TN2 figures

    plot_normalization(
        X[25], Y, figures
    )

    # TN3 figures

    plot_kmeans_comparison(
        X[25], Y, K, figures
    )

    plot_initialization(
        score(BASELINE),
        score(plus),
        figures
    )

    # TN4 figures

    plot_weights(
        X[25], figures
    )

    if TX is not None:
        plot_distances(
            X[25],
            Y,
            TX[25],
            TY,
            K,
            figures
        )

    # TN5 figures

    plot_survey(
        FRAME_VALUES,
        [
            score(c)["accuracy"]
            for c in frame_configs
        ],
        "Frame length (ms)",
        "TN5_frame_survey",
        figures
    )

    # TN6 figures

    plot_comparison(rows, figures)

    if TY is not None:
        plot_confusion_pair(
            TY,
            predictions["TN0"],
            predictions["TN6"],
            figures
        )

    print("\nBest configuration:")

    print("MFCC        :", best[0])
    print("Frame length:", best[1], "ms")
    print("Z-score     :", best[2])
    print("K-means init:", best[3])
    print("Weighted    :", best[4])

    print("\nResults saved to:")

    print(out.resolve())

    print("\nDONE!")


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()