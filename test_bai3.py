"""Bài 3: Nhận dạng nguyên âm không phụ thuộc người nói dùng MFCC + GMM-HMM.

Chạy:  python test_bai3.py [--data data] [--out results/bai3] [--folds 5]
Thư mục dữ liệu cần có: <data>/NguyenAmHuanLuyen-16k và <data>/NguyenAmKiemThu-16k
"""
import argparse
import csv
import os
import random

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.metrics import confusion_matrix

from src.hmm import (VOWELS, GRID_N_MFCC, GRID_N_STATES, GRID_N_MIXES, SEED,
                     load_dataset, extract_features, train_vowel_models, predict,
                     grid_search_cv, _group)


def plot_grid(results, path):
    """Heatmap độ chính xác CV: mỗi ô là (nStates, nMixes), mỗi hình con là 1 N_MFCC."""
    fig, axes = plt.subplots(1, len(GRID_N_MFCC), figsize=(4.2 * len(GRID_N_MFCC), 3.8))
    for ax, d in zip(axes, GRID_N_MFCC):
        M = np.array([[next(r["acc"] for r in results if r["n_mfcc"] == d and
                            r["n_states"] == s and r["n_mix"] == m) * 100
                       for m in GRID_N_MIXES] for s in GRID_N_STATES])
        ax.imshow(M, cmap="Blues", vmin=min(r["acc"] for r in results) * 100 - 5, vmax=100)
        for i in range(M.shape[0]):
            for j in range(M.shape[1]):
                ax.text(j, i, f"{M[i, j]:.1f}", ha="center", va="center")
        ax.set_xticks(range(len(GRID_N_MIXES)), GRID_N_MIXES)
        ax.set_yticks(range(len(GRID_N_STATES)), GRID_N_STATES)
        ax.set_xlabel("nMixes"); ax.set_ylabel("nStates"); ax.set_title(f"N_MFCC = {d}")
    fig.suptitle("Độ chính xác cross-validation (%) trên tập huấn luyện")
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def plot_loglik(models, path):
    """Đường hội tụ log-likelihood của EM (Baum-Welch) cho HMM của từng nguyên âm."""
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for v in VOWELS:
        h = models[v].monitor_.full_history
        ax.plot(range(1, len(h) + 1), h, marker="o", ms=3, label=f"/{v}/ ({len(h)} vòng)")
    ax.set_xlabel("Vòng lặp EM"); ax.set_ylabel("Log-likelihood tập huấn luyện")
    ax.set_title("Hội tụ của thuật toán EM khi huấn luyện HMM mỗi nguyên âm")
    ax.grid(alpha=.3); ax.legend()
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def plot_confusion(cm, acc, title, path):
    """Ma trận nhầm lẫn: viền xanh = nguyên âm nhận dạng đúng nhiều nhất,
    viền đỏ = cặp bị nhận dạng sai nhiều nhất."""
    fig, ax = plt.subplots(figsize=(6, 5.2))
    ax.imshow(cm, cmap="Blues")
    for i in range(5):
        for j in range(5):
            ax.text(j, i, cm[i, j], ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black", fontsize=13)
    best = int(np.argmax(np.diag(cm)))
    off = cm.copy(); np.fill_diagonal(off, -1)
    wi, wj = np.unravel_index(np.argmax(off), off.shape)
    ax.add_patch(plt.Rectangle((best - .5, best - .5), 1, 1, fill=False, ec="green", lw=3))
    if off[wi, wj] > 0:
        ax.add_patch(plt.Rectangle((wj - .5, wi - .5), 1, 1, fill=False, ec="red", lw=3))
    lbl = [f"/{v}/" for v in VOWELS]
    ax.set_xticks(range(5), lbl); ax.set_yticks(range(5), lbl)
    ax.set_xlabel("Nhãn dự đoán"); ax.set_ylabel("Nhãn đúng")
    ax.set_title(f"{title}\nĐộ chính xác: {acc * 100:.2f}%  "
                 f"(xanh: đúng nhiều nhất, đỏ: sai nhiều nhất)", fontsize=10)
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)
    return VOWELS[best], (VOWELS[wi], VOWELS[wj], int(off[wi, wj]))


def plot_viterbi(models, samples, path):
    """Mỗi hàng: MFCC (13 hệ số tĩnh) của 1 mẫu test + chuỗi trạng thái Viterbi
    do HMM của nguyên âm thắng cuộc giải mã."""
    fig, axes = plt.subplots(len(samples), 1, figsize=(9, 2.3 * len(samples)), squeeze=False)
    for ax, (path_wav, true, X) in zip(axes[:, 0], samples):
        pred, _ = predict(models, X)
        logp, states = models[pred].decode(X, algorithm="viterbi")
        C = X[:, :13].T
        C = (C - C.mean(axis=1, keepdims=True)) / (C.std(axis=1, keepdims=True) + 1e-9)
        ax.imshow(C, aspect="auto", origin="lower", cmap="magma",   # chuẩn hoá từng hệ số
                  extent=[0, len(X), 0, 13])
        ax2 = ax.twinx()
        ax2.step(np.arange(len(states)) + .5, states, where="mid", color="cyan", lw=2.5)
        ax2.set_ylim(-.5, models[pred].n_components - .5)
        ax2.set_yticks(range(models[pred].n_components)); ax2.set_ylabel("Trạng thái")
        ok = "ĐÚNG" if pred == true else "SAI"
        spk = os.path.basename(os.path.dirname(path_wav))
        ax.set_title(f"{spk}/{os.path.basename(path_wav)}  nhãn /{true}/ -> dự đoán /{pred}/ "
                     f"({ok}), log P = {logp:.1f}", fontsize=9)
        ax.set_ylabel("MFCC")
    axes[-1, 0].set_xlabel("Khung (10 ms)")
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def plot_pca(feats, labels, path):
    """Vector MFCC trung bình của mỗi file chiếu xuống 2D bằng PCA."""
    Z = PCA(2).fit_transform(np.array([X.mean(axis=0) for X in feats]))
    fig, ax = plt.subplots(figsize=(6, 5))
    for v in VOWELS:
        idx = [i for i, l in enumerate(labels) if l == v]
        ax.scatter(Z[idx, 0], Z[idx, 1], label=f"/{v}/", alpha=.8)
    ax.set_xlabel("PC1"); ax.set_ylabel("PC2"); ax.legend(); ax.grid(alpha=.3)
    ax.set_title("5 nguyên âm (tập kiểm thử) trên không gian 2D (PCA của MFCC)")
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default=os.path.join("results", "bai3"))
    ap.add_argument("--folds", type=int, default=5)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    train = load_dataset(os.path.join(args.data, "NguyenAmHuanLuyen-16k"))
    test = load_dataset(os.path.join(args.data, "NguyenAmKiemThu-16k"))
    print(f"Tập huấn luyện: {len(train)} file, {len({s for _, _, s in train})} người nói")
    print(f"Tập kiểm thử : {len(test)} file, {len({s for _, _, s in test})} người nói")

    tr_labels = [l for _, l, _ in train]
    tr_speakers = [s for _, _, s in train]

    # ---- 1) Lựa chọn mô hình bằng k-fold CV theo người nói ----
    tr_feats = {d: [extract_features(p, d) for p, _, _ in train] for d in GRID_N_MFCC}
    print(f"\nDò lưới {len(GRID_N_MFCC) * len(GRID_N_STATES) * len(GRID_N_MIXES)} bộ "
          f"siêu tham số với {args.folds}-fold CV (chia theo người nói)...")
    results = grid_search_cv(tr_feats, tr_labels, tr_speakers, n_splits=args.folds)
    results.sort(key=lambda r: (r["n_mfcc"], r["n_states"], r["n_mix"]))
    with open(os.path.join(args.out, "grid_cv.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["n_mfcc", "n_states", "n_mix", "acc"])
        w.writeheader(); w.writerows(results)
    print(f"{'N_MFCC':>7} {'nStates':>8} {'nMixes':>7} {'CV acc':>8}")
    for r in results:
        print(f"{r['n_mfcc']:>7} {r['n_states']:>8} {r['n_mix']:>7} {r['acc'] * 100:>7.2f}%")
    plot_grid(results, os.path.join(args.out, "grid_cv.png"))

    # Chọn bộ tốt nhất; hoà thì ưu tiên mô hình đơn giản hơn (ít tham số hơn)
    best = max(results, key=lambda r: (r["acc"], -r["n_mfcc"], -r["n_states"], -r["n_mix"]))
    print(f"\n=> Mô hình tối ưu: N_MFCC={best['n_mfcc']}, nStates={best['n_states']}, "
          f"nMixes={best['n_mix']} (CV acc {best['acc'] * 100:.2f}%)")

    # ---- 2) Huấn luyện lại mô hình tối ưu trên TOÀN BỘ tập huấn luyện ----
    d = best["n_mfcc"]
    models = train_vowel_models(_group(tr_feats[d], tr_labels), best["n_states"], best["n_mix"])
    plot_loglik(models, os.path.join(args.out, "em_loglik.png"))

    # ---- 3) Kiểm thử ----
    te_feats = [extract_features(p, d) for p, _, _ in test]
    y_true, y_pred, rows = [], [], []
    for (p, lab, spk), X in zip(test, te_feats):
        pred, scores = predict(models, X)
        y_true.append(lab); y_pred.append(pred)
        rows.append([spk, os.path.basename(p), lab, pred, "Đúng" if pred == lab else "Sai"]
                    + [f"{scores[v]:.2f}" for v in VOWELS])
    with open(os.path.join(args.out, "test_predictions.csv"), "w", newline="",
              encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["speaker", "file", "nhan_dung", "du_doan", "ket_qua"]
                   + [f"logL_{v}" for v in VOWELS])
        w.writerows(rows)
    acc = np.mean(np.array(y_true) == np.array(y_pred))
    cm = confusion_matrix(y_true, y_pred, labels=VOWELS)
    title = f"GMM-HMM (N_MFCC={d}, nStates={best['n_states']}, nMixes={best['n_mix']})"
    best_v, worst = plot_confusion(cm, acc, title, os.path.join(args.out, "confusion_matrix.png"))
    print(f"\nĐộ chính xác trên tập kiểm thử: {acc * 100:.2f}% "
          f"({sum(t == p for t, p in zip(y_true, y_pred))}/{len(y_true)})")
    print("Ma trận nhầm lẫn (hàng = nhãn đúng, cột = dự đoán):")
    print("      " + "  ".join(f"/{v}/" for v in VOWELS))
    for v, row in zip(VOWELS, cm):
        print(f"/{v}/ " + "".join(f"{x:5d}" for x in row))
    print(f"Nhận dạng đúng nhiều nhất: /{best_v}/; "
          f"sai nhiều nhất: /{worst[0]}/ -> /{worst[1]}/ ({worst[2]} lần)")

    # ---- 4) Trực quan hoá Viterbi trên 5 mẫu test ngẫu nhiên + PCA ----
    rnd = random.Random(SEED)
    idx = rnd.sample(range(len(test)), 5)
    plot_viterbi(models, [(test[i][0], test[i][1], te_feats[i]) for i in idx],
                 os.path.join(args.out, "viterbi_5_samples.png"))
    plot_pca(te_feats, y_true, os.path.join(args.out, "pca_2d.png"))
    print(f"\nĐã lưu kết quả và hình vào: {args.out}/")


if __name__ == "__main__":
    main()
