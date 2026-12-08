import os
import glob
import numpy as np
import librosa
import matplotlib
matplotlib.use("Agg")                     # vẽ hình ra file, không cần màn hình
import matplotlib.pyplot as plt
from hmmlearn import hmm
from sklearn.model_selection import GroupKFold
from sklearn.metrics import confusion_matrix
from sklearn.decomposition import PCA
from joblib import Parallel, delayed



VOWELS = ["a", "e", "i", "o", "u"]       
SR = 16000                                
FRAME_LEN = 0.025                         
FRAME_HOP = 0.010                        
N_FFT = 512                              

# Lưới siêu tham số theo đề bài
GRID_N_MFCC = [13, 26, 39]
GRID_N_STATES = [3, 4, 5]
GRID_N_MIXES = [1, 2, 3]

N_ITER = 50                              
TOL = 1e-2                                
SEED = 42


def label_from_filename(path):
    """Nhãn nguyên âm = ký tự đầu của tên file (vd: a.wav, A_01.wav -> 'a')."""
    name = os.path.splitext(os.path.basename(path))[0].lower()
    return name[0] if name and name[0] in VOWELS else None

def load_dataset(root):
    """Duyệt đệ quy thư mục dữ liệu, trả về danh sách (đường dẫn, nhãn, người nói).
    Cấu trúc mong đợi: root/<MãNgườiNói>/a.wav, e.wav, i.wav, o.wav, u.wav"""
    files = sorted(glob.glob(os.path.join(root, "**", "*.wav"), recursive=True))
    items = []
    for f in files:
        lab = label_from_filename(f)
        if lab is None:
            continue
        speaker = os.path.basename(os.path.dirname(f))
        items.append((f, lab, speaker))
    if not items:
        raise FileNotFoundError(f"Không tìm thấy file .wav hợp lệ trong '{root}'")
    return items


def segment_vowel(y, sr=SR, thr=0.08, min_sil_frames=5):
    """Trả về (start, end) theo mẫu của vùng nguyên âm.
    - Chia khung 25 ms, bước 10 ms; tính STE của mỗi khung, chuẩn hoá về [0,1].
    - Khung có STE > thr là 'nguyên âm', ngược lại là 'khoảng lặng'.
    - Làm mượt nhãn bằng lọc trung vị, chọn đoạn nguyên âm dài nhất."""
    flen, hop = int(FRAME_LEN * sr), int(FRAME_HOP * sr)
    frames = librosa.util.frame(np.pad(y, (0, flen)), frame_length=flen, hop_length=hop)
    ste = np.sum(frames.astype(np.float64) ** 2, axis=0)
    ste = ste / (ste.max() + 1e-12)
    voiced = ste > thr
    # lọc trung vị để bỏ các khung lẻ bị gán sai
    k = min_sil_frames | 1
    pad = np.pad(voiced.astype(int), (k // 2, k // 2), mode="edge")
    voiced = np.array([np.median(pad[i:i + k]) for i in range(len(voiced))]) > 0.5
    # tìm đoạn True liên tiếp dài nhất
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
    """Trả về ma trận đặc trưng kích thước (T khung, n_mfcc_total).
    13 = MFCC tĩnh; 26 = + delta (đặc trưng động bậc 1);
    39 = + delta-delta (bậc 2).
    cmn=True: chuẩn hoá trung bình cepstral (CMN) theo từng file. Mặc định TẮT vì
    mỗi file chỉ chứa 1 nguyên âm -> trung bình MFCC của file chính là đường bao
    phổ của nguyên âm, trừ đi sẽ làm mất thông tin phân biệt (CV giảm rõ rệt).
    (Mô tả cũ:) Có chuẩn hoá trung bình cepstral (CMN)
    theo từng file để giảm ảnh hưởng của người nói / kênh thu."""
    key = (path, n_mfcc_total, use_middle_third, cmn)
    if key in _feat_cache:
        return _feat_cache[key]
    y, _ = librosa.load(path, sr=SR)
    s, e, _, _ = segment_vowel(y)
    seg = y[s:e]
    if use_middle_third:                          # lấy 1/3 giữa (vùng ổn định) như BT1-2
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
    X = np.vstack(feats).T                        # (T, D)
    if cmn:
        X = X - X.mean(axis=0, keepdims=True)     # CMN
    _feat_cache[key] = X
    return X

# ============================================================
# Huấn luyện / nhận dạng bằng GMM-HMM (Bài 3)
# ============================================================
from hmmlearn.base import ConvergenceMonitor


class FullHistoryMonitor(ConvergenceMonitor):
    """Giống ConvergenceMonitor nhưng lưu lại log-likelihood của MỌI vòng lặp EM
    (mặc định hmmlearn chỉ giữ 2 giá trị cuối) để vẽ đường hội tụ."""

    def _reset(self):
        super()._reset()
        self.full_history = []

    def report(self, log_prob):
        self.full_history.append(log_prob)
        super().report(log_prob)


def make_model(n_states, n_mix, seed=SEED):
    """GMM-HMM trái-phải (left-to-right), hiệp phương sai đường chéo (diag).
    - Bắt đầu luôn ở trạng thái 0; mỗi trạng thái chỉ ở lại hoặc sang trạng thái kế.
    - Các phần tử 0 của startprob/transmat luôn là 0 qua các vòng lặp Baum-Welch
      nên cấu trúc trái-phải được giữ nguyên.
    - Tham số phát xạ (means/covars/weights) KHÔNG để hmmlearn tự khởi tạo
      (init_params=""), mà khởi tạo bằng init_uniform_segmentation()."""
    model = hmm.GMMHMM(n_components=n_states, n_mix=n_mix, covariance_type="diag",
                       n_iter=N_ITER, tol=TOL, random_state=seed,
                       init_params="", params="stmcw")
    start = np.zeros(n_states); start[0] = 1.0
    trans = np.zeros((n_states, n_states))
    for i in range(n_states):
        if i == n_states - 1:
            trans[i, i] = 1.0
        else:
            trans[i, i] = trans[i, i + 1] = 0.5
    model.startprob_, model.transmat_ = start, trans
    model.monitor_ = FullHistoryMonitor(TOL, N_ITER, False)
    return model


def init_uniform_segmentation(model, seqs, seed=SEED, var_floor=1e-2):
    """Khởi tạo 'flat start' theo thời gian: chia đều mỗi chuỗi thành nStates đoạn,
    khung thuộc đoạn thứ k dùng để khởi tạo GMM của trạng thái k (k-means với
    nMixes cụm). Nhờ vậy trạng thái k ứng với phần thứ k của nguyên âm, khớp với
    topo trái-phải (nếu để k-means trên toàn bộ khung, thứ tự trạng thái là ngẫu
    nhiên -> có trạng thái không bao giờ được dùng và EM dễ suy biến ra NaN)."""
    from sklearn.cluster import KMeans
    S, M = model.n_components, model.n_mix
    D = seqs[0].shape[1]
    parts = [[] for _ in range(S)]
    for X in seqs:
        for k, chunk in enumerate(np.array_split(X, S)):
            parts[k].append(chunk)
    gvar = np.vstack(seqs).var(axis=0)
    means = np.zeros((S, M, D)); covars = np.zeros((S, M, D)); weights = np.zeros((S, M))
    for k in range(S):
        F = np.vstack(parts[k])
        lab = KMeans(M, n_init=5, random_state=seed).fit_predict(F) if M > 1 else np.zeros(len(F), int)
        for j in range(M):
            Fj = F[lab == j]
            if len(Fj) < 2:
                Fj = F
            means[k, j] = Fj.mean(axis=0)
            covars[k, j] = np.maximum(Fj.var(axis=0), var_floor * gvar)
            weights[k, j] = max(len(Fj), 1)
        weights[k] /= weights[k].sum()
    model.means_, model.covars_, model.weights_ = means, covars, weights
    return model


def train_vowel_models(feats_by_vowel, n_states, n_mix, seed=SEED):
    """feats_by_vowel: {nguyên âm: [ma trận (T, D), ...]} -> {nguyên âm: model đã huấn luyện}."""
    models = {}
    for v in VOWELS:
        seqs = feats_by_vowel[v]
        X = np.vstack(seqs)
        lengths = [len(s) for s in seqs]
        m = init_uniform_segmentation(make_model(n_states, n_mix, seed), seqs, seed)
        m.fit(X, lengths)
        # Nếu EM không gán khung nào cho 1 trạng thái, hàng tương ứng của transmat_
        # thành toàn 0 -> sửa lại thành tự lặp (giữ cấu trúc trái-phải).
        T = m.transmat_.copy()
        for i in np.where(T.sum(axis=1) == 0)[0]:
            T[i, i] = 1.0
        m.transmat_ = T
        models[v] = m
    return models


def predict(models, X):
    """Trả về (nhãn dự đoán, dict log-likelihood của 5 mô hình)."""
    scores = {v: models[v].score(X) for v in VOWELS}
    return max(scores, key=scores.get), scores


def _group(feats, labels):
    d = {v: [] for v in VOWELS}
    for X, lab in zip(feats, labels):
        d[lab].append(X)
    return d


def _cv_one(feats, labels, train_idx, val_idx, n_states, n_mix):
    models = train_vowel_models(_group([feats[i] for i in train_idx],
                                       [labels[i] for i in train_idx]), n_states, n_mix)
    correct = sum(predict(models, feats[i])[0] == labels[i] for i in val_idx)
    return correct, len(val_idx)


def grid_search_cv(feats_by_dim, labels, speakers, n_splits=5, n_jobs=-1):
    """k-fold CV chia theo NGƯỜI NÓI (GroupKFold): người nói ở tập validation không
    xuất hiện ở tập train -> đánh giá đúng tính 'không phụ thuộc người nói'.
    feats_by_dim: {n_mfcc: [ma trận đặc trưng của từng file]}.
    Trả về list dict {n_mfcc, n_states, n_mix, acc}."""
    folds = list(GroupKFold(n_splits=n_splits).split(labels, labels, groups=speakers))
    combos = [(d, s, m) for d in GRID_N_MFCC for s in GRID_N_STATES for m in GRID_N_MIXES]
    jobs = [(c, tr, va) for c in combos for tr, va in folds]
    out = Parallel(n_jobs=n_jobs)(
        delayed(_cv_one)(feats_by_dim[c[0]], labels, tr, va, c[1], c[2]) for c, tr, va in jobs)
    res = {}
    for (c, _, _), (corr, n) in zip(jobs, out):
        a = res.setdefault(c, [0, 0]); a[0] += corr; a[1] += n
    return [dict(n_mfcc=c[0], n_states=c[1], n_mix=c[2], acc=v[0] / v[1])
            for c, v in res.items()]
