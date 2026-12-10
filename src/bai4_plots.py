"""Plots and diagnostics for Assignment 4."""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA


def plot_grid(results, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    labels = [f"S{r['n_states']}-M{r['n_mix']}" for r in results]
    vals = [r["acc"] * 100 for r in results]
    plt.figure(figsize=(11, 5))
    plt.bar(range(len(vals)), vals)
    plt.xticks(range(len(vals)), labels, rotation=45)
    plt.ylabel("Accuracy CV (%)")
    plt.xlabel("nStates - nMixes (MFCC = 39)")
    plt.title("Grid Search - GroupKFold theo speaker")
    plt.grid(axis="y", alpha=.25)
    plt.tight_layout(); plt.savefig(path, dpi=160); plt.close()


def plot_training_history(histories, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    plt.figure(figsize=(10, 5))
    shown = 0
    for code, hist in histories.items():
        if hist:
            # Per-class log likelihoods have different sequence counts; show selected examples.
            if shown < 8:
                plt.plot(range(1, len(hist) + 1), hist, alpha=.75, label=code)
                shown += 1
    plt.xlabel("Vong lap EM"); plt.ylabel("Log-likelihood")
    plt.title("Qua trinh hoi tu EM (8 lop tu dau tien)")
    if shown: plt.legend(ncol=4)
    plt.grid(alpha=.25); plt.tight_layout(); plt.savefig(path, dpi=160); plt.close()


def plot_confusion(cm, class_names, accuracy, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    n = len(class_names)
    fig, ax = plt.subplots(figsize=(16, 14))
    im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    ax.set_title(f"Confusion Matrix - Accuracy: {accuracy*100:.2f}%")
    fig.colorbar(im, ax=ax, fraction=.046, pad=.04)
    ax.set_xticks(range(n)); ax.set_yticks(range(n))
    ax.set_xticklabels(class_names, rotation=90, fontsize=7)
    ax.set_yticklabels(class_names, fontsize=7)
    ax.set_xlabel("Nhan du doan"); ax.set_ylabel("Nhan thuc te")
    # Annotate only nonzero cells to keep the 52x52 chart readable.
    for i in range(n):
        for j in range(n):
            if cm[i, j] > 0:
                ax.text(j, i, str(cm[i, j]), ha="center", va="center", fontsize=5)
    fig.tight_layout(); fig.savefig(path, dpi=180); plt.close(fig)


def plot_viterbi(models, samples, code_to_word, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    count = len(samples)
    fig, axes = plt.subplots(count, 1, figsize=(13, max(3, count * 2.2)))
    if count == 1: axes = [axes]
    for ax, sample in zip(axes, samples):
        wav_name, true_code, X, pred_code = sample
        model = models[pred_code]
        try:
            states = model.predict(X, algorithm="viterbi")
            ax.step(np.arange(len(states)), states + 1, where="mid")
            ax.set_yticks(range(1, model.n_components + 1))
        except Exception as exc:
            ax.text(.02, .5, f"Khong tinh duoc Viterbi: {exc}", transform=ax.transAxes)
        ax.set_ylabel("State")
        ax.set_title(f"{wav_name} | that: {code_to_word[true_code]} | du doan: {code_to_word[pred_code]}", fontsize=9)
        ax.grid(alpha=.2)
    axes[-1].set_xlabel("MFCC frame")
    fig.tight_layout(); fig.savefig(path, dpi=160); plt.close(fig)


def plot_pca(features, labels, code_to_word, path, max_points=18000):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    # Average each utterance over time, then PCA gives one point per recording.
    X = np.vstack([f.mean(axis=0) for f in features])
    y = np.asarray(labels)
    if len(X) > max_points:
        rng = np.random.default_rng(42)
        idx = rng.choice(len(X), max_points, replace=False)
        X, y = X[idx], y[idx]
    Z = PCA(n_components=2, random_state=42).fit_transform(X)
    classes = sorted(set(y))
    plt.figure(figsize=(12, 9))
    cmap = plt.get_cmap("turbo", len(classes))
    for i, code in enumerate(classes):
        mask = y == code
        plt.scatter(Z[mask, 0], Z[mask, 1], s=24, alpha=.75,
                    color=cmap(i), label=f"{code}: {code_to_word[code]}")
    plt.xlabel("PCA 1"); plt.ylabel("PCA 2")
    plt.title("PCA 2D - vector trung binh moi file (MFCC 39D)")
    plt.legend(fontsize=6, ncol=3, bbox_to_anchor=(1.02, 1), loc="upper left")
    plt.tight_layout(); plt.savefig(path, dpi=160, bbox_inches="tight"); plt.close()
