import numpy as np
import librosa
import matplotlib.pyplot as plt
import os
from src.segment import cat_lay_nguyen_am_on_dinh
from src.features_fft import trich_xuat_fft

# 1. Đọc file âm thanh
file_path = 'data/NguyenAmKiemThu-16k/45MDV/a.wav' 
y, sr = librosa.load(file_path, sr=16000)
stable_y = cat_lay_nguyen_am_on_dinh(y)

n_fft_list = [512, 1024, 2048]

# Tạo figure với 3 biểu đồ con xếp dọc
fig, axes = plt.subplots(3, 1, figsize=(10, 10))
fig.suptitle("So sánh độ phân giải phổ FFT với N_FFT khác nhau", fontsize=14)

for i, n_fft in enumerate(n_fft_list):
    fft_vector = trich_xuat_fft(stable_y, n_fft=n_fft)
    freqs = np.fft.rfftfreq(n_fft, 1/sr)
    
    # Vẽ lên từng biểu đồ con (axes[i])
    axes[i].plot(freqs, fft_vector, color='blue')
    axes[i].set_title(f'N_FFT = {n_fft}')
    axes[i].set_ylabel("Biên độ")
    axes[i].set_xlim(0, 4000) # Chỉ xem dải tần số giọng nói (0-4000Hz)
    axes[i].grid(True)

axes[2].set_xlabel("Tần số (Hz)")
plt.tight_layout()

# Lưu ảnh vào thư mục
os.makedirs('results/figures/bai1', exist_ok=True)
plt.savefig('results/figures/bai1/fft_compare.png', dpi=300, bbox_inches='tight')
plt.show()