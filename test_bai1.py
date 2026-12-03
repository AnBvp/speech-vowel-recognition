import librosa
import numpy as np
import matplotlib.pyplot as plt
from src.io_data import get_audio_files
from src.segment import cat_lay_nguyen_am_on_dinh
from src.features_fft import trich_xuat_fft
from src.evaluate import danh_gia_mo_hinh, tinh_khoang_cach_euclidean

# Các tham số
N_FFT_LIST = [512, 1024, 2048]
VOWELS = ['a', 'e', 'i', 'o', 'u']

def train_vectors_fft(n_fft):
    """Huấn luyện: Tính vector FFT trung bình cho 5 nguyên âm từ tập Train"""
    train_dir = 'data/NguyenAmHuanLuyen-16k'
    files, labels = get_audio_files(train_dir)
    
    # Từ điển chứa list các vector của từng nguyên âm
    vectors_dict = {v: [] for v in VOWELS}
    
    print(f"Đang trích xuất đặc trưng FFT (N_FFT={n_fft}) cho tập Train...")
    for file_path, label in zip(files, labels):
        if label in VOWELS:
            y, sr = librosa.load(file_path, sr=16000)
            stable_y = cat_lay_nguyen_am_on_dinh(y)
            fft_vec = trich_xuat_fft(stable_y, n_fft=n_fft)
            vectors_dict[label].append(fft_vec)
            
    # Tính vector trung bình cho từng nguyên âm
    ref_vectors = {}
    for v in VOWELS:
        # Trung bình cộng các vector của 28 người (hoặc 14 người tùy data thực tế)
        ref_vectors[v] = np.mean(vectors_dict[v], axis=0) 
        
    return ref_vectors

def test_bai1(n_fft):
    """Kiểm thử: Nhận dạng nguyên âm trên tập Test"""
    # 1. Lấy vector đại diện từ tập Train
    ref_vectors = train_vectors_fft(n_fft)
    
    # 2. Đọc tập Test
    test_dir = 'data/NguyenAmKiemThu-16k'
    test_files, test_labels = get_audio_files(test_dir)
    
    y_true = []
    y_pred = []
    
    print(f"Đang test trên tập Test (N_FFT={n_fft})...")
    for file_path, true_label in zip(test_files, test_labels):
        if true_label in VOWELS:
            y, sr = librosa.load(file_path, sr=16000)
            stable_y = cat_lay_nguyen_am_on_dinh(y)
            fft_vec = trich_xuat_fft(stable_y, n_fft=n_fft)
            
            # Tính khoảng cách tới 5 vector đại diện
            distances = {}
            for v in VOWELS:
                distances[v] = tinh_khoang_cach_euclidean(fft_vec, ref_vectors[v])
                
            # Lấy nguyên âm có khoảng cách nhỏ nhất
            predicted_label = min(distances, key=distances.get)
            
            y_true.append(true_label)
            y_pred.append(predicted_label)
            
    return y_true, y_pred, ref_vectors

# --- CHẠY CHƯƠNG TRÌNH CHÍNH ---
if __name__ == "__main__":
    ket_qua_tot_nhat = {"acc": 0, "n_fft": None}
    
    for n_fft in N_FFT_LIST:
        print(f"\n{'='*40}")
        print(f"ĐANG CHẠY VỚI N_FFT = {n_fft}")
        print(f"{'='*40}")
        
        y_true, y_pred, ref_vectors = test_bai1(n_fft)
        
        # Đánh giá
        acc, cm = danh_gia_mo_hinh(y_true, y_pred, title=f"Confusion Matrix (N_FFT={n_fft})")
        
        # Lưu lại kết quả tốt nhất
        if acc > ket_qua_tot_nhat["acc"]:
            ket_qua_tot_nhat["acc"] = acc
            ket_qua_tot_nhat["n_fft"] = n_fft
            best_ref_vectors = ref_vectors

    print(f"\n{'='*40}")
    print(f"KẾT QUẢ TỐT NHẤT: N_FFT = {ket_qua_tot_nhat['n_fft']} với độ chính xác {ket_qua_tot_nhat['acc']*100:.2f}%")
    print(f"{'='*40}")
    
    # Vẽ đồ thị 5 vector đặc trưng của 5 nguyên âm (Theo yêu cầu đề bài)
    print("\nĐang vẽ đồ thị 5 vector đặc trưng (N_FFT tốt nhất)...")
    plt.figure(figsize=(10, 6))
    colors = ['red', 'green', 'blue', 'orange', 'purple']
    
    for v, color in zip(VOWELS, colors):
        # Trục X là tần số
        freqs = np.fft.rfftfreq(ket_qua_tot_nhat['n_fft'], 1/16000)
        plt.plot(freqs, best_ref_vectors[v], label=f'Nguyên âm /{v}/', color=color, alpha=0.8)
        
    plt.title(f"5 Vector đặc trưng FFT (N_FFT={ket_qua_tot_nhat['n_fft']})")
    plt.xlabel("Tần số (Hz)")
    plt.ylabel("Biên độ trung bình")
    plt.legend()
    plt.grid(True)
    plt.show()