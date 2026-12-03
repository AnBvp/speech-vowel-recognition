import numpy as np
import librosa
import matplotlib.pyplot as plt
from src.segment import cat_lay_nguyen_am_on_dinh
from src.features_fft import trich_xuat_fft

# 1. Đọc file âm thanh
file_path = 'data/NguyenAmKiemThu-16k/45MDV/a.wav' 
y, sr = librosa.load(file_path, sr=16000)

# 2. Cắt lấy đoạn ổn định
stable_y = cat_lay_nguyen_am_on_dinh(y)

# 3. Trích xuất đặc trưng FFT với các kích thước khác nhau
n_fft_list = [512, 1024, 2048]
colors = ['red', 'green', 'blue']

plt.figure(figsize=(10, 6))
plt.title("So sánh đặc trưng FFT với N_FFT = 512, 1024, 2048")

for n_fft, color in zip(n_fft_list, colors):
    fft_vector = trich_xuat_fft(stable_y, n_fft=n_fft)
    
    # Vẽ đồ thị
    freqs = np.fft.rfftfreq(n_fft, 1/sr)
    plt.plot(freqs, fft_vector, label=f'N_FFT={n_fft}', color=color, alpha=0.7)

plt.xlabel("Tần số (Hz)")
plt.ylabel("Biên độ trung bình")
plt.legend()
plt.grid(True)
plt.show()