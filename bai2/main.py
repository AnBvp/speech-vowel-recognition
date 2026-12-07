from pathlib import Path
from collections import Counter

from io_data import get_audio_files, load_audio
from segment import segment_audio, stable_region
from features_mfcc import extract_mfcc
from recognition import train_basic, train_kmeans, VOWELS
from evaluate import evaluate, save_csv

from visualization import (
    plot_segment,
    plot_templates,
    plot_accuracy,
    plot_confusion_matrix,
    plot_mfcc_2d
)


ROOT = Path(__file__).resolve().parent.parent

TRAIN_DIR = ROOT / "data/NguyenAmHuanLuyen-16k"
TEST_DIR = ROOT / "data/NguyenAmKiemThu-16k"

OUT = ROOT / "bai2/results"


def read_dataset(folder, name, visualize=False):

    paths, labels = get_audio_files(folder)

    if not paths:
        raise ValueError(f"Khong tim thay du lieu: {folder}")

    if set(labels) != set(VOWELS):
        raise ValueError(f"Dataset thieu nhan: {folder}")

    data = []
    segment_rows = []
    plotted = set()

    for path, label in zip(paths, labels):

        y, sr = load_audio(path)

        start, end, ste, starts, threshold = segment_audio(
            y, sr
        )

        s1, s2 = stable_region(start, end)

        features = extract_mfcc(y[s1:s2], sr)

        relative_path = str(
            Path(path).relative_to(ROOT / "data")
        )

        data.append((
            relative_path,
            label,
            features
        ))

        segment_rows.append([
            relative_path,
            label,
            start / sr,
            end / sr,
            s1 / sr,
            s2 / sr,
            len(features)
        ])

        if visualize and label not in plotted:

            plot_segment(
                y, sr, start, end,
                ste, starts, threshold,
                OUT / f"segment_{label}.png"
            )

            plotted.add(label)

    save_csv(
        OUT / f"segments_{name}.csv",
        [
            "File", "Label",
            "Start", "End",
            "Stable start", "Stable end",
            "Number of frames"
        ],
        segment_rows
    )

    print("\nDataset:", folder.name)
    print("So luong file:", len(data))
    print("Phan bo nhan:", dict(Counter(labels)))

    return data


def main():

    OUT.mkdir(parents=True, exist_ok=True)

    print("===== BT2: MFCC + K-MEANS =====")

    train_records = read_dataset(
        TRAIN_DIR, "train", visualize=True
    )

    test_records = read_dataset(
        TEST_DIR, "test"
    )

    train_data = [
        (label, features)
        for path, label, features in train_records
    ]

    scores = []
    models = {}
    matrices = {}

    for k in range(1, 6):

        if k == 1:
            templates = train_basic(train_data)
        else:
            templates = train_kmeans(train_data, k)

        accuracy, cm, results = evaluate(
            test_records, templates
        )

        scores.append((k, accuracy))
        models[k] = templates
        matrices[k] = cm

        save_csv(
            OUT / f"predictions_k{k}.csv",
            [
                "File", "True label",
                "Predicted label", "Correct",
                "Distance"
            ],
            results
        )

        correct = sum(row[3] for row in results)

        print(f"\nK = {k}")
        print(f"Correct: {correct}/{len(results)}")
        print(f"Accuracy: {accuracy:.2f}%")

    best_k, best_acc = max(
        scores[1:],
        key=lambda item: item[1]
    )

    best_cm = matrices[best_k]

    print("\n===== FINAL RESULT =====")

    for k, accuracy in scores:
        print(f"K = {k}: {accuracy:.2f}%")

    print("\nBest K among 2-5:", best_k)
    print(f"Best accuracy: {best_acc:.2f}%")
    print("Confusion Matrix:")
    print(best_cm)

    save_csv(
        OUT / "accuracy.csv",
        ["K", "Accuracy (%)"],
        scores
    )

    save_csv(
        OUT / "confusion_matrix.csv",
        ["True/Predicted"] + VOWELS,
        [
            [vowel] + list(row)
            for vowel, row in zip(VOWELS, best_cm)
        ]
    )

    plot_templates(
        models[1],
        OUT / "mfcc_templates.png"
    )

    plot_accuracy(
        scores,
        OUT / "accuracy.png"
    )

    plot_confusion_matrix(
        best_cm,
        best_k,
        OUT / "confusion_matrix.png"
    )

    plot_mfcc_2d(
        train_data,
        models[best_k],
        OUT / "mfcc_2d.png"
    )

    print("\nResults saved to:", OUT)


if __name__ == "__main__":
    main()