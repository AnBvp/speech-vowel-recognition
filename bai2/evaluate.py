import csv
import numpy as np
from sklearn.metrics import confusion_matrix

from recognition import predict, VOWELS


def evaluate(test_data, templates):

    results = []

    for path, label, features in test_data:

        predicted, distance = predict(
            features, templates
        )

        correct = int(predicted == label)

        results.append([
            path,
            label,
            predicted,
            correct,
            distance
        ])

    accuracy = np.mean([
        row[3] for row in results
    ]) * 100

    cm = confusion_matrix(
        [row[1] for row in results],
        [row[2] for row in results],
        labels=VOWELS
    )

    return accuracy, cm, results


def save_csv(path, header, rows):

    with open(
        path, "w",
        newline="",
        encoding="utf-8-sig"
    ) as f:

        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)