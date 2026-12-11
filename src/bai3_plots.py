import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA

from src.hmm import VOWELS, N_ITER, TOL, FullHistoryMonitor, predict, make_model, init_model, fix_transmat


def plot_grid(results, path):
    n_mfcc = sorted(set(r["n_mfcc"] for r in results))
    n_states = sorted(set(r["n_states"] for r in results))
    n_mix = sorted(set(r["n_mix"] for r in results))
    acc = {(r["n_mfcc"], r["n_states"], r["n_mix"]): r["acc"] * 100 for r in results}

    fig, axes = plt.subplots(1, len(n_mfcc), figsize=(12, 4))
    for ax, d in zip(axes, n_mfcc):
        M = np.array([[acc[(d, s, m)] for m in n_mix] for s in n_states])
        ax.imshow(M, cmap="Blues")
        for i in range(len(n_states)):
            for j in range(len(n_mix)):
                ax.text(j, i, "%.1f" % M[i, j], ha="center", va="center")
        ax.set_xticks(range(len(n_mix)))
        ax.set_xticklabels(n_mix)
        ax.set_yticks(range(len(n_states)))
        ax.set_yticklabels(n_states)
        ax.set_xlabel("nMixes")
        ax.set_ylabel("nStates")
        ax.set_title("N_MFCC = %d" % d)
    fig.suptitle("Do chinh xac CV (%)")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_loglik(models, path):
    plt.figure(figsize=(8, 5))
    for v in VOWELS:
        h = models[v].monitor_.full_history
        plt.plot(range(1, len(h) + 1), h, label=v)
    plt.xlabel("Vong lap EM")
    plt.ylabel("Log-likelihood")
    plt.title("Hoi tu cua EM")
    plt.legend()
    plt.grid(alpha=.3)
    plt.savefig(path, dpi=150)
    plt.close()


def track_states(seqs, n_states, n_mix):
    # train tung vong EM mot, luu tam cac trang thai sau moi vong
    X = np.vstack(seqs)
    lengths = [len(s) for s in seqs]
    m = init_model(make_model(n_states, n_mix), seqs)
    m.n_iter = 1
    track = [np.einsum("sm,smd->sd", m.weights_, m.means_)]
    prev = None
    for _ in range(N_ITER):
        m.monitor_ = FullHistoryMonitor(TOL, 1, False)
        m.fit(X, lengths)
        fix_transmat(m)
        track.append(np.einsum("sm,smd->sd", m.weights_, m.means_))
        ll = m.monitor_.full_history[-1]
        if prev is not None and ll - prev < TOL:
            break
        prev = ll
    return np.array(track)


def plot_state_convergence(feats_by_vowel, n_states, n_mix, path):
    pca = PCA(2).fit(np.vstack([np.vstack(feats_by_vowel[v]) for v in VOWELS]))
    fig, axes = plt.subplots(1, 5, figsize=(17, 3.8))
    for ax, v in zip(axes, VOWELS):
        track = track_states(feats_by_vowel[v], n_states, n_mix)
        for s in range(n_states):
            P = pca.transform(track[:, s, :])
            ax.plot(P[:, 0], P[:, 1], ".-", label="S%d" % (s + 1))
        ax.set_title(v)
        ax.legend()
    fig.suptitle("Tam cac trang thai GMM qua cac vong EM (PCA 2D)")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_confusion(cm, acc, title, path):
    plt.figure(figsize=(6, 5))
    plt.imshow(cm, cmap="Blues")
    for i in range(5):
        for j in range(5):
            plt.text(j, i, cm[i, j], ha="center", va="center")
    plt.xticks(range(5), VOWELS)
    plt.yticks(range(5), VOWELS)
    plt.xlabel("Nhan du doan")
    plt.ylabel("Nhan dung")
    plt.title("%s - acc = %.2f%%" % (title, acc * 100))
    plt.colorbar()
    plt.savefig(path, dpi=150)
    plt.close()


def plot_viterbi(models, samples, path):
    fig, axes = plt.subplots(len(samples), 1, figsize=(8, 2 * len(samples)))
    for ax, (wav, true, X) in zip(axes, samples):
        pred, _ = predict(models, X)
        _, states = models[pred].decode(X, algorithm="viterbi")
        ax.step(range(len(states)), states + 1, where="post")
        ax.set_yticks(range(1, models[pred].n_components + 1))
        ax.set_ylabel("trang thai")
        name = os.path.basename(os.path.dirname(wav)) + "/" + os.path.basename(wav)
        ax.set_title("%s - nhan %s, du doan %s" % (name, true, pred), fontsize=10)
    axes[-1].set_xlabel("khung (10 ms)")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_pca(feats, labels, path):
    Z = PCA(2).fit_transform(np.array([X.mean(axis=0) for X in feats]))
    labels = np.array(labels)
    plt.figure(figsize=(7, 5))
    for v in VOWELS:
        plt.scatter(Z[labels == v, 0], Z[labels == v, 1], label=v)
    plt.xlabel("PC1")
    plt.ylabel("PC2")
    plt.title("Nguyen am tren khong gian 2D (PCA)")
    plt.legend()
    plt.grid(alpha=.3)
    plt.savefig(path, dpi=150)
    plt.close()
