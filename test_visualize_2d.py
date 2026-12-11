import librosa
import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from src.io_data import get_audio_files
from src.segment import cat_lay_nguyen_am_on_dinh
from src.features_fft import trich_xuat_fft

VOWELS = ['a', 'e', 'i', 'o', 'u']
COLORS = {'a': 'red', 'e': 'green', 'i': 'blue', 'o': 'orange', 'u': 'purple'}
N_FFT = 512

def get_2d_features_pca(data_dir):
    files, labels = get_audio_files(data_dir)
    X = [] # เก็บ特徴ทั้งหมด
    y = [] # เก็บ label
    
    for file_path, label in zip(files, labels):
        if label in VOWELS:
            y_audio, sr = librosa.load(file_path, sr=16000)
            stable_y = cat_lay_nguyen_am_on_dinh(y_audio)
            fft_vec = trich_xuat_fft(stable_y, n_fft=N_FFT)
            
            X.append(fft_vec)
            y.append(label)
            
    X = np.array(X)
    y = np.array(y)
    
    # ใช้ PCA ลดมิติเหลือ 2 มิติ
    pca = PCA(n_components=2)
    X_2d = pca.fit_transform(X)
    
    return X_2d, y

# --- MAIN ---
if __name__ == "__main__":
    print("Đang chạy PCA để trực quan hóa...")
    X_2d, y = get_2d_features_pca('data/NguyenAmKiemThu-16k')
    
    plt.figure(figsize=(10, 8))
    plt.title(f"Trực quan hóa 2D bằng PCA (N_FFT={N_FFT})")
    
    for v in VOWELS:
        # ดึงเฉพาะจุดของสระนั้นๆ
        idx = np.where(y == v)
        plt.scatter(X_2d[idx, 0], X_2d[idx, 1], label=f'/{v}/', color=COLORS[v], alpha=0.8, s=100)
        
    plt.xlabel("Principal Component 1")
    plt.ylabel("Principal Component 2")
    plt.legend()
    plt.grid(True)
    plt.show()