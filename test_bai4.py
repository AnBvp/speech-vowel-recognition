
import os
import csv
import json
import random
import argparse
import warnings

import numpy as np
import joblib
import matplotlib.pyplot as plt

from collections import Counter
from sklearn.model_selection import GroupKFold
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report, ConfusionMatrixDisplay

from src.bai4_hmm import (
    load_text_labels,
    load_dataset,
    load_test_dataset,
    extract_features,
    train_word_models,
    predict
)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Bai 4 - Speaker-independent isolated-word recognition"
    )

    parser.add_argument(
        "--data",
        type=str,
        default="Dataset_NhanDangTuRoiRac"
    )

    parser.add_argument(
        "--test",
        type=str,
        default=None
    )

    parser.add_argument(
        "--out",
        type=str,
        default="results/bai4"
    )

    parser.add_argument(
        "--folds",
        type=int,
        default=5
    )

    parser.add_argument(
        "--states",
        type=str,
        default="3,5,7,9"
    )

    parser.add_argument(
        "--mixes",
        type=str,
        default="1,2,3"
    )

    parser.add_argument(
        "--n-iter",
        type=int,
        default=30
    )

    parser.add_argument(
        "--test-only",
        action="store_true"
    )

    return parser.parse_args()


def parse_int_list(value):
    return [
        int(x.strip())
        for x in value.split(",")
        if x.strip()
    ]


def extract_all_features(records):
    features = []

    for i, (path, code, speaker) in enumerate(records):
        try:
            X = extract_features(path)
            features.append(X)
        except Exception as exc:
            raise RuntimeError(
                f"Loi trich xuat MFCC: {path}: {exc}"
            ) from exc

        if (i + 1) % 100 == 0 or i + 1 == len(records):
            print(
                f"Da trich xuat {i + 1}/{len(records)} mau"
            )

    return features


def evaluate_cv(
    features,
    labels,
    groups,
    word_codes,
    states_list,
    mixes_list,
    folds,
    n_iter
):
    unique_groups = np.unique(groups)

    if folds > len(unique_groups):
        folds = len(unique_groups)

    if folds < 2:
        raise ValueError(
            "Can it nhat 2 speaker de GroupKFold"
        )

    splitter = GroupKFold(n_splits=folds)

    results = []
    best_score = -1
    best_config = None

    total_configs = len(states_list) * len(mixes_list)
    config_index = 0

    for n_states in states_list:
        for n_mix in mixes_list:
            config_index += 1

            fold_scores = []

            print(
                f"\n[{config_index}/{total_configs}] "
                f"states={n_states}, mixes={n_mix}"
            )

            for fold_index, (train_idx, val_idx) in enumerate(
                splitter.split(
                    features,
                    labels,
                    groups
                ),
                start=1
            ):
                print(
                    f"  Fold {fold_index}/{folds}: "
                    f"train={len(train_idx)}, "
                    f"validation={len(val_idx)}"
                )

                train_features = [
                    features[i] for i in train_idx
                ]

                train_labels = [
                    labels[i] for i in train_idx
                ]

                val_features = [
                    features[i] for i in val_idx
                ]

                val_labels = [
                    labels[i] for i in val_idx
                ]

                models, _ = train_word_models(
                    train_features,
                    train_labels,
                    word_codes,
                    n_states,
                    n_mix,
                    n_iter
                )

                predictions = []

                for X in val_features:
                    pred, _ = predict(models, X)
                    predictions.append(pred)

                score = accuracy_score(
                    val_labels,
                    predictions
                )

                fold_scores.append(score)

                print(
                    f"    Accuracy = {score * 100:.2f}%"
                )

            mean_score = float(np.mean(fold_scores))
            std_score = float(np.std(fold_scores))

            print(
                f"  => CV accuracy = "
                f"{mean_score * 100:.2f}% "
                f"+/- {std_score * 100:.2f}%"
            )

            results.append({
                "n_states": n_states,
                "n_mix": n_mix,
                "cv_accuracy": mean_score,
                "cv_std": std_score
            })

            if mean_score > best_score:
                best_score = mean_score
                best_config = {
                    "n_states": n_states,
                    "n_mix": n_mix,
                    "cv_accuracy": mean_score,
                    "cv_std": std_score
                }

    return results, best_config


def save_grid_results(results, out_dir):
    csv_path = os.path.join(
        out_dir,
        "grid_cv.csv"
    )

    with open(
        csv_path,
        "w",
        newline="",
        encoding="utf-8"
    ) as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "n_states",
                "n_mix",
                "cv_accuracy",
                "cv_std"
            ]
        )

        writer.writeheader()
        writer.writerows(results)

    print(f"Da luu Grid Search: {csv_path}")

    plt.figure(figsize=(10, 6))

    for n_mix in sorted(
        set(r["n_mix"] for r in results)
    ):
        subset = [
            r for r in results
            if r["n_mix"] == n_mix
        ]

        subset.sort(
            key=lambda x: x["n_states"]
        )

        plt.plot(
            [r["n_states"] for r in subset],
            [r["cv_accuracy"] * 100 for r in subset],
            marker="o",
            label=f"{n_mix} mixture"
        )

    plt.xlabel("Number of HMM states")
    plt.ylabel("CV Accuracy (%)")
    plt.title("Grid Search - GMM-HMM")
    plt.xticks(sorted(
        set(r["n_states"] for r in results)
    ))
    plt.grid(True)
    plt.legend()
    plt.tight_layout()

    path = os.path.join(
        out_dir,
        "1_grid_cv.png"
    )

    plt.savefig(path, dpi=200)
    plt.close()

    print(f"Da luu bieu do: {path}")


def save_histories(histories, out_dir):
    plt.figure(figsize=(10, 6))

    count = 0

    for code, history in histories.items():
        if history:
            plt.plot(
                history,
                alpha=0.25
            )
            count += 1

    plt.xlabel("EM iteration")
    plt.ylabel("Log likelihood")
    plt.title("GMM-HMM EM convergence")
    plt.grid(True)
    plt.tight_layout()

    path = os.path.join(
        out_dir,
        "2_em_convergence.png"
    )

    plt.savefig(path, dpi=200)
    plt.close()

    print(f"Da luu bieu do hoi tu: {path}")


def save_predictions(
    records,
    y_true,
    y_pred,
    code_to_word,
    out_dir
):
    path = os.path.join(
        out_dir,
        "test_predictions.csv"
    )

    with open(
        path,
        "w",
        newline="",
        encoding="utf-8-sig"
    ) as f:
        writer = csv.writer(f)

        writer.writerow([
            "file",
            "speaker",
            "true_code",
            "true_word",
            "predicted_code",
            "predicted_word",
            "correct"
        ])

        for record, true, pred in zip(
            records,
            y_true,
            y_pred
        ):
            wav_path, _, speaker = record

            writer.writerow([
                wav_path,
                speaker,
                true,
                code_to_word.get(true, ""),
                pred,
                code_to_word.get(pred, ""),
                true == pred
            ])

    print(f"Da luu du doan: {path}")


def save_confusion_matrix(
    y_true,
    y_pred,
    word_codes,
    code_to_word,
    out_dir
):
    cm = confusion_matrix(
        y_true,
        y_pred,
        labels=word_codes
    )

    fig, ax = plt.subplots(
        figsize=(18, 16)
    )

    display = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=[
            code_to_word.get(c, c)
            for c in word_codes
        ]
    )

    display.plot(
        ax=ax,
        xticks_rotation=90,
        cmap="Blues",
        colorbar=False
    )

    ax.set_title("Confusion Matrix - Test Set")

    plt.tight_layout()

    path = os.path.join(
        out_dir,
        "3_confusion_matrix.png"
    )

    plt.savefig(path, dpi=200)
    plt.close()

    print(f"Da luu confusion matrix: {path}")


def save_viterbi_examples(
    models,
    records,
    features,
    y_true,
    y_pred,
    out_dir
):
    indices = random.Random(42).sample(
        range(len(records)),
        min(5, len(records))
    )

    for number, idx in enumerate(indices, start=1):
        path, _, speaker = records[idx]
        X = features[idx]
        pred = y_pred[idx]

        model = models[pred]

        try:
            logprob, states = model.decode(
                X,
                algorithm="viterbi"
            )

            plt.figure(figsize=(12, 3))

            plt.plot(
                states,
                drawstyle="steps-post"
            )

            plt.xlabel("Frame")
            plt.ylabel("HMM state")

            plt.title(
                f"Viterbi sample {number} | "
                f"True={y_true[idx]} | "
                f"Predicted={pred} | "
                f"Speaker={speaker}"
            )

            plt.grid(True)
            plt.tight_layout()

            output = os.path.join(
                out_dir,
                f"4_viterbi_sample_{number}.png"
            )

            plt.savefig(
                output,
                dpi=200
            )

            plt.close()

        except Exception as exc:
            print(
                f"Khong ve duoc Viterbi cho {path}: {exc}"
            )


def evaluate_test(
    models,
    records,
    code_to_word,
    word_codes,
    out_dir
):
    print("\nDang trich xuat MFCC tap test...")

    features = extract_all_features(records)

    y_true = [
        code for _, code, _ in records
    ]

    y_pred = []

    print("\nDang du doan tap test...")

    for i, X in enumerate(features):
        pred, _ = predict(models, X)
        y_pred.append(pred)

        if (i + 1) % 50 == 0 or i + 1 == len(features):
            print(
                f"Da du doan {i + 1}/{len(features)}"
            )

    accuracy = accuracy_score(
        y_true,
        y_pred
    )

    print("\n========== TEST RESULT ==========")

    print(
        f"Accuracy: {accuracy * 100:.2f}%"
    )

    print("\nClassification report:")

    print(
        classification_report(
            y_true,
            y_pred,
            labels=word_codes,
            target_names=[
                code_to_word[c]
                for c in word_codes
            ],
            zero_division=0
        )
    )

    save_predictions(
        records,
        y_true,
        y_pred,
        code_to_word,
        out_dir
    )

    save_confusion_matrix(
        y_true,
        y_pred,
        word_codes,
        code_to_word,
        out_dir
    )

    save_viterbi_examples(
        models,
        records,
        features,
        y_true,
        y_pred,
        out_dir
    )

    result_path = os.path.join(
        out_dir,
        "test_accuracy.json"
    )

    with open(
        result_path,
        "w",
        encoding="utf-8"
    ) as f:
        json.dump(
            {
                "accuracy": accuracy,
                "total_samples": len(y_true),
                "correct_samples": int(
                    sum(
                        a == b
                        for a, b in zip(y_true, y_pred)
                    )
                )
            },
            f,
            ensure_ascii=False,
            indent=4
        )

    print(f"Da luu ket qua: {result_path}")


def main():
    args = parse_args()

    os.makedirs(
        args.out,
        exist_ok=True
    )

    model_path = os.path.join(
        args.out,
        "models.joblib"
    )

    config_path = os.path.join(
        args.out,
        "model_config.json"
    )

    # TEST ONLY: load existing models and skip training.
    if args.test_only:
        if not args.test:
            raise ValueError(
                "Can cung cap --test khi su dung --test-only"
            )

        if not os.path.isfile(model_path):
            raise FileNotFoundError(
                f"Khong tim thay model: {model_path}. "
                "Hay train truoc."
            )

        if not os.path.isfile(config_path):
            raise FileNotFoundError(
                f"Khong tim thay config: {config_path}"
            )

        print("Dang nap mo hinh HMM...")

        models = joblib.load(model_path)

        with open(
            config_path,
            "r",
            encoding="utf-8"
        ) as f:
            config = json.load(f)

        code_to_word = config["code_to_word"]
        word_codes = config["word_codes"]

        records = load_test_dataset(
            args.test,
            code_to_word
        )

        print(
            f"So mau test: {len(records)}"
        )

        evaluate_test(
            models,
            records,
            code_to_word,
            word_codes,
            args.out
        )

        return

    # TRAINING MODE
    label_path = os.path.join(
        args.data,
        "TextLabels.docx"
    )

    print("Dang doc nhan tu...")

    code_to_word = load_text_labels(
        label_path
    )

    word_codes = sorted(
        code_to_word.keys()
    )

    print(
        f"So tu: {len(word_codes)}"
    )

    records = load_dataset(
        args.data,
        code_to_word,
        split="train"
    )

    print(
        f"So file train: {len(records)}"
    )

    labels = [
        code for _, code, _ in records
    ]

    groups = [
        speaker for _, _, speaker in records
    ]

    print(
        f"So speaker: {len(set(groups))}"
    )

    print(
        "So mau moi tu:",
        Counter(labels)
    )

    print("\nDang trich xuat MFCC 39 chieu...")

    features = extract_all_features(
        records
    )

    print(
        f"Da trich xuat {len(features)} chuoi dac trung; "
        f"so chieu = {features[0].shape[1]}"
    )

    states_list = parse_int_list(
        args.states
    )

    mixes_list = parse_int_list(
        args.mixes
    )

    print(
        f"\nGrid Search: "
        f"{len(states_list) * len(mixes_list)} cau hinh"
    )

    results, best_config = evaluate_cv(
        features,
        labels,
        groups,
        word_codes,
        states_list,
        mixes_list,
        args.folds,
        args.n_iter
    )

    save_grid_results(
        results,
        args.out
    )

    print("\n========== BEST CONFIGURATION ==========")

    print(
        json.dumps(
            best_config,
            indent=4,
            ensure_ascii=False
        )
    )

    print("\nDang huan luyen lai tren toan bo tap train...")

    models, histories = train_word_models(
        features,
        labels,
        word_codes,
        best_config["n_states"],
        best_config["n_mix"],
        args.n_iter
    )

    print("Dang luu mo hinh...")

    joblib.dump(
        models,
        model_path
    )

    print(
        f"Da luu {len(models)} mo hinh: {model_path}"
    )

    save_histories(
        histories,
        args.out
    )

    config = {
        "n_states": best_config["n_states"],
        "n_mix": best_config["n_mix"],
        "cv_accuracy": best_config["cv_accuracy"],
        "cv_std": best_config["cv_std"],
        "word_codes": word_codes,
        "code_to_word": code_to_word,
        "sample_rate": 16000,
        "n_mfcc": 13,
        "n_features": 39
    }

    with open(
        config_path,
        "w",
        encoding="utf-8"
    ) as f:
        json.dump(
            config,
            f,
            ensure_ascii=False,
            indent=4
        )

    print(
        f"Da luu cau hinh: {config_path}"
    )

    if args.test:
        records_test = load_test_dataset(
            args.test,
            code_to_word
        )

        evaluate_test(
            models,
            records_test,
            code_to_word,
            word_codes,
            args.out
        )
    else:
        print(
            "\nChua co tap test. "
            "Da hoan tat CV va re-train tren toan bo train."
        )


if __name__ == "__main__":
    main()
