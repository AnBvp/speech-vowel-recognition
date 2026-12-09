import os
import glob
import numpy as np
import librosa
from hmmlearn import hmm
from hmmlearn.base import ConvergenceMonitor
from sklearn.model_selection import GroupKFold
from sklearn.cluster import KMeans
from joblib import Parallel, delayed


VOWELS = ["a", "e", "i", "o", "u"]
SR = 16000
FRAME_LEN = 0.025   # 25 ms
FRAME_HOP = 0.010   # 10 ms
N_FFT = 512

# luoi sieu tham so theo de bai
GRID_N_MFCC = [13, 26, 39]
GRID_N_STATES = [3, 4, 5]
GRID_N_MIXES = [1, 2, 3]

N_ITER = 50
TOL = 1e-2
SEED = 42


# ---------------- doc du lieu ----------------

def label_from_filename(path):
    # nhan = ky tu dau cua ten file (a.wav -> 'a')
    name = os.path.splitext(os.path.basename(path))[0].lower()
    return name[0] if name and name[0] in VOWELS else None


def load_dataset(root):
    # tra ve list (duong dan, nhan, nguoi noi)
    # cau truc: root/<ma nguoi noi>/a.wav, e.wav, ...
    files = sorted(glob.glob(os.path.join(root, "**", "*.wav"), recursive=True))
    items = []
    for f in files:
        lab = label_from_filename(f)
        if lab is None:
            continue
        speaker = os.path.basename(os.path.dirname(f))
        items.append((f, lab, speaker))
    if not items:
        raise FileNotFoundError("Khong tim thay file wav trong " + root)
    return items


# ---------------- phan doan + dac trung ----------------

def segment_vowel(y, sr=SR, thr=0.08, min_sil_frames=5):
    # tinh nang luong ngan han (STE) moi khung, khung nao > thr la nguyen am
    # loc trung vi cho muot roi lay doan nguyen am dai nhat
    flen, hop = int(FRAME_LEN * sr), int(FRAME_HOP * sr)
    frames = librosa.util.frame(np.pad(y, (0, flen)), frame_length=flen, hop_length=hop)
    ste = np.sum(frames.astype(np.float64) ** 2, axis=0)
    ste = ste / (ste.max() + 1e-12)
    voiced = ste > thr

    k = min_sil_frames | 1
    pad = np.pad(voiced.astype(int), (k // 2, k // 2), mode="edge")
    voiced = np.array([np.median(pad[i:i + k]) for i in range(len(voiced))]) > 0.5

    best, cur_start, best_seg = 0, None, (0, len(voiced))
    for i, v in enumerate(np.append(voiced, False)):
        if v and cur_start is None:
            cur_start = i
        elif not v and cur_start is not None:
            if i - cur_start > best:
                best, best_seg = i - cur_start, (cur_start, i)
            cur_start = None
    s, e = best_seg
    return s * hop, min(len(y), e * hop + flen), ste, voiced


_feat_cache = {}

def extract_features(path, n_mfcc_total=39, use_middle_third=False, cmn=False):
    # tra ve ma tran (so khung, n_mfcc_total)
    # 13 = mfcc, 26 = mfcc + delta, 39 = mfcc + delta + delta-delta
    # cmn mac dinh tat: moi file chi co 1 nguyen am nen tru trung binh
    # se mat luon thong tin cua nguyen am (thu roi, acc giam tu 91% xuong 73%)
    key = (path, n_mfcc_total, use_middle_third, cmn)
    if key in _feat_cache:
        return _feat_cache[key]

    y, _ = librosa.load(path, sr=SR)
    s, e, _, _ = segment_vowel(y)
    seg = y[s:e]
    if use_middle_third:
        L = len(seg)
        seg = seg[L // 3: 2 * L // 3]

    mfcc = librosa.feature.mfcc(y=seg, sr=SR, n_mfcc=13, n_fft=N_FFT,
                                win_length=int(FRAME_LEN * SR),
                                hop_length=int(FRAME_HOP * SR), window="hamming")
    feats = [mfcc]
    if n_mfcc_total >= 26:
        w = min(9, mfcc.shape[1] if mfcc.shape[1] % 2 else mfcc.shape[1] - 1)
        w = max(w, 3)
        feats.append(librosa.feature.delta(mfcc, width=w, order=1, mode="nearest"))
    if n_mfcc_total >= 39:
        feats.append(librosa.feature.delta(mfcc, width=w, order=2, mode="nearest"))

    X = np.vstack(feats).T
    if cmn:
        X = X - X.mean(axis=0, keepdims=True)
    _feat_cache[key] = X
    return X


# ---------------- GMM-HMM ----------------

class FullHistoryMonitor(ConvergenceMonitor):
    # hmmlearn chi luu 2 gia tri log-likelihood cuoi, can luu het de ve do thi
    def _reset(self):
        super()._reset()
        self.full_history = []

    def report(self, log_prob):
        self.full_history.append(log_prob)
        super().report(log_prob)


def make_model(n_states, n_mix):
    # HMM trai-phai, covariance diag
    # init_params="" vi minh tu khoi tao (ham init_model ben duoi)
    model = hmm.GMMHMM(n_components=n_states, n_mix=n_mix, covariance_type="diag",
                       n_iter=N_ITER, tol=TOL, random_state=SEED,
                       init_params="", params="stmcw")
    start = np.zeros(n_states)
    start[0] = 1.0
    trans = np.zeros((n_states, n_states))
    for i in range(n_states - 1):
        trans[i, i] = 0.5
        trans[i, i + 1] = 0.5
    trans[-1, -1] = 1.0
    model.startprob_ = start
    model.transmat_ = trans
    model.monitor_ = FullHistoryMonitor(TOL, N_ITER, False)
    return model


def init_model(model, seqs):
    # chia deu moi chuoi thanh n_states doan theo thoi gian,
    # doan thu k dung de khoi tao gmm cua trang thai k (kmeans voi n_mix cum).
    # neu de hmmlearn tu khoi tao thi thu tu trang thai bi lon xon,
    # co trang thai khong bao gio duoc dung va bi loi NaN
    S, M = model.n_components, model.n_mix
    D = seqs[0].shape[1]
    parts = [[] for _ in range(S)]
    for X in seqs:
        for k, chunk in enumerate(np.array_split(X, S)):
            parts[k].append(chunk)

    var_all = np.vstack(seqs).var(axis=0)
    means = np.zeros((S, M, D))
    covars = np.zeros((S, M, D))
    weights = np.zeros((S, M))
    for k in range(S):
        F = np.vstack(parts[k])
        if M > 1:
            lab = KMeans(M, n_init=5, random_state=SEED).fit_predict(F)
        else:
            lab = np.zeros(len(F), dtype=int)
        for j in range(M):
            Fj = F[lab == j]
            if len(Fj) < 2:
                Fj = F
            means[k, j] = Fj.mean(axis=0)
            covars[k, j] = np.maximum(Fj.var(axis=0), 0.01 * var_all)
            weights[k, j] = len(Fj)
        weights[k] /= weights[k].sum()

    model.means_ = means
    model.covars_ = covars
    model.weights_ = weights
    return model


def fix_transmat(model):
    # trang thai nao khong duoc gan khung nao thi hang transmat = 0 -> loi
    # cho no tu lap lai chinh no
    T = model.transmat_.copy()
    for i in range(len(T)):
        if T[i].sum() == 0:
            T[i, i] = 1.0
    model.transmat_ = T


def train_vowel_models(feats_by_vowel, n_states, n_mix):
    # moi nguyen am 1 HMM, train bang EM (Baum-Welch)
    models = {}
    for v in VOWELS:
        seqs = feats_by_vowel[v]
        X = np.vstack(seqs)
        lengths = [len(s) for s in seqs]
        m = init_model(make_model(n_states, n_mix), seqs)
        m.fit(X, lengths)
        fix_transmat(m)
        models[v] = m
    return models


def predict(models, X):
    # tinh log-likelihood tren 5 model, lay model cao nhat
    scores = {v: models[v].score(X) for v in VOWELS}
    pred = max(scores, key=scores.get)
    return pred, scores


def group_by_vowel(feats, labels):
    d = {v: [] for v in VOWELS}
    for X, lab in zip(feats, labels):
        d[lab].append(X)
    return d


# ---------------- cross validation ----------------

def cv_one_fold(feats, labels, train_idx, val_idx, n_states, n_mix):
    tr = group_by_vowel([feats[i] for i in train_idx], [labels[i] for i in train_idx])
    models = train_vowel_models(tr, n_states, n_mix)
    correct = 0
    for i in val_idx:
        if predict(models, feats[i])[0] == labels[i]:
            correct += 1
    return correct, len(val_idx)


def grid_search_cv(feats_by_dim, labels, speakers, n_splits=5):
    # chia fold theo nguoi noi (GroupKFold) de nguoi o tap val khong co trong tap train
    folds = list(GroupKFold(n_splits=n_splits).split(labels, labels, groups=speakers))

    jobs = []
    for d in GRID_N_MFCC:
        for s in GRID_N_STATES:
            for m in GRID_N_MIXES:
                for tr, va in folds:
                    jobs.append((d, s, m, tr, va))

    out = Parallel(n_jobs=-1)(
        delayed(cv_one_fold)(feats_by_dim[d], labels, tr, va, s, m)
        for d, s, m, tr, va in jobs)

    total = {}
    for (d, s, m, _, _), (corr, n) in zip(jobs, out):
        if (d, s, m) not in total:
            total[(d, s, m)] = [0, 0]
        total[(d, s, m)][0] += corr
        total[(d, s, m)][1] += n

    results = []
    for (d, s, m), (corr, n) in total.items():
        results.append({"n_mfcc": d, "n_states": s, "n_mix": m, "acc": corr / n})
    return results
