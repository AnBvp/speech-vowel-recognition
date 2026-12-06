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