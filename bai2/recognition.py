import numpy as np
from sklearn.cluster import KMeans
from features_mfcc import mean_mfcc


VOWELS = ["a", "e", "i", "o", "u"]


def train_basic(train_data):
    templates = {}

    for vowel in VOWELS:

        vectors = [
            mean_mfcc(features)
            for label, features in train_data
            if label == vowel
        ]

        templates[vowel] = np.array([
            np.mean(vectors, axis=0)
        ])

    return templates


def train_kmeans(train_data, k):
    templates = {}

    for vowel in VOWELS:

        frames = [
            features
            for label, features in train_data
            if label == vowel
        ]

        X = np.vstack(frames)

        model = KMeans(
            n_clusters=k,
            random_state=42,
            n_init=10
        )

        model.fit(X)

        templates[vowel] = model.cluster_centers_

    return templates


def euclidean(x, y):
    return np.sqrt(np.sum((x - y) ** 2))


def predict(features, templates):
    vector = mean_mfcc(features)

    min_distance = float("inf")
    predicted = None

    for vowel, centers in templates.items():

        for center in centers:

            distance = euclidean(vector, center)

            if distance < min_distance:
                min_distance = distance
                predicted = vowel

    return predicted, min_distance