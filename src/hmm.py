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

def extract_features(path, n_mfcc_total=39, use_middle_third=False):
    """Trả về ma trận đặc trưng kích thước (T khung, n_mfcc_total).
    13 = MFCC tĩnh; 26 = + delta (đặc trưng động bậc 1);
    39 = + delta-delta (bậc 2). Có chuẩn hoá trung bình cepstral (CMN)
    theo từng file để giảm ảnh hưởng của người nói / kênh thu."""
    key = (path, n_mfcc_total, use_middle_third)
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
    X = X - X.mean(axis=0, keepdims=True)         # CMN
    _feat_cache[key] = X
    return X