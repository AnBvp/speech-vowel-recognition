# Bai 3: nhan dang nguyen am dung MFCC + GMM-HMM
# chay: python test_bai3.py
# du lieu lay trong data/NguyenAmHuanLuyen-16k va data/NguyenAmKiemThu-16k

import os
import csv
import random
import argparse
import numpy as np
from sklearn.metrics import confusion_matrix

from src.hmm import (VOWELS, GRID_N_MFCC, SEED, load_dataset, extract_features,
                     train_vowel_models, predict, grid_search_cv, group_by_vowel)
from src.bai3_plots import plot_grid, plot_loglik, plot_state_convergence, plot_confusion, plot_viterbi, plot_pca

ROOT = os.path.dirname(os.path.abspath(__file__))

parser = argparse.ArgumentParser()
parser.add_argument("--data", default=os.path.join(ROOT, "data"))
parser.add_argument("--out", default=os.path.join(ROOT, "results", "bai3"))
parser.add_argument("--folds", type=int, default=5)
args = parser.parse_args()
os.makedirs(args.out, exist_ok=True)

train = load_dataset(os.path.join(args.data, "NguyenAmHuanLuyen-16k"))
test = load_dataset(os.path.join(args.data, "NguyenAmKiemThu-16k"))
print("Train:", len(train), "file")
print("Test :", len(test), "file")

tr_labels = [lab for _, lab, _ in train]
tr_speakers = [spk for _, _, spk in train]

# 1. chon sieu tham so bang k-fold CV tren tap train
tr_feats = {}
for d in GRID_N_MFCC:
    tr_feats[d] = [extract_features(p, d) for p, _, _ in train]

print("\nDang chay grid search + %d-fold CV ..." % args.folds)
results = grid_search_cv(tr_feats, tr_labels, tr_speakers, n_splits=args.folds)
results.sort(key=lambda r: (r["n_mfcc"], r["n_states"], r["n_mix"]))

print("N_MFCC  nStates  nMixes  acc")
for r in results:
    print("%6d  %7d  %6d  %.2f%%" % (r["n_mfcc"], r["n_states"], r["n_mix"], r["acc"] * 100))

with open(os.path.join(args.out, "grid_cv.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=["n_mfcc", "n_states", "n_mix", "acc"])
    w.writeheader()
    w.writerows(results)

# neu bang nhau thi lay model it tham so hon
best = max(results, key=lambda r: (r["acc"], -r["n_mfcc"], -r["n_states"], -r["n_mix"]))
d, S, M = best["n_mfcc"], best["n_states"], best["n_mix"]
print("\nBo tot nhat: N_MFCC=%d nStates=%d nMixes=%d (acc CV = %.2f%%)" % (d, S, M, best["acc"] * 100))
plot_grid(results, os.path.join(args.out, "1_grid_cv.png"))

# 2. train lai bo tot nhat tren toan bo tap train
tr_by_vowel = group_by_vowel(tr_feats[d], tr_labels)
models = train_vowel_models(tr_by_vowel, S, M)
plot_loglik(models, os.path.join(args.out, "2_em_loglik.png"))
plot_state_convergence(tr_by_vowel, S, M, os.path.join(args.out, "3_gmm_states.png"))

# 3. test
te_feats = [extract_features(p, d) for p, _, _ in test]
y_true, y_pred = [], []
rows = []
print("\nKet qua tung file test:")
for (p, lab, spk), X in zip(test, te_feats):
    pred, scores = predict(models, X)
    y_true.append(lab)
    y_pred.append(pred)
    kq = "Dung" if pred == lab else "Sai"
    print("%s/%s  nhan: %s  du doan: %s  %s" % (spk, os.path.basename(p), lab, pred, kq))
    rows.append([spk, os.path.basename(p), lab, pred, kq] + ["%.2f" % scores[v] for v in VOWELS])

with open(os.path.join(args.out, "test_predictions.csv"), "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["speaker", "file", "nhan", "du_doan", "ket_qua"] + ["logL_" + v for v in VOWELS])
    w.writerows(rows)

acc = np.mean(np.array(y_true) == np.array(y_pred))
cm = confusion_matrix(y_true, y_pred, labels=VOWELS)
print("\nDo chinh xac tren tap test: %.2f%%" % (acc * 100))
print("Ma tran nham lan (hang = nhan dung, cot = du doan):")
print("    " + "   ".join(VOWELS))
for v, row in zip(VOWELS, cm):
    print(v, row)

title = "N_MFCC=%d, nStates=%d, nMixes=%d" % (d, S, M)
plot_confusion(cm, acc, title, os.path.join(args.out, "4_confusion_matrix.png"))

# nguyen am nhan dung nhieu nhat va cap bi nhan sai nhieu nhat
diag = np.diag(cm)
off = cm.copy()
np.fill_diagonal(off, 0)
i, j = np.unravel_index(np.argmax(off), off.shape)
print("Nhan dung nhieu nhat: %s (%d lan)" % (VOWELS[np.argmax(diag)], diag.max()))
print("Nhan sai nhieu nhat: %s -> %s (%d lan)" % (VOWELS[i], VOWELS[j], off[i, j]))

# 4. viterbi tren 5 mau test ngau nhien
random.seed(SEED)
idx = random.sample(range(len(test)), 5)
samples = [(test[i][0], test[i][1], te_feats[i]) for i in idx]
plot_viterbi(models, samples, os.path.join(args.out, "5_viterbi.png"))
plot_pca(te_feats, y_true, os.path.join(args.out, "6_pca_2d.png"))

print("\nDa luu ket qua vao", args.out)
