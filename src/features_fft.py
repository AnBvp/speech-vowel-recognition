import numpy as np

def trich_xuat_fft(y, n_fft=1024, frame_length=400, hop_length=160):
    """
    Hàm trích xuất vector đặc trưng FFT từ tín hiệu nguyên âm ổn định.
    
    Tham số:
        y: Tín hiệu âm thanh đã được cắt (chỉ chứa nguyên âm ổn định)
        n_fft: Số điểm FFT (512, 1024, hoặc 2048)
        frame_length: Độ dài mỗi frame (VD: 400 mẫu)
        hop_length: Bước nhảy (VD: 160 mẫu)
        
    Trả về:
        vector_fft_trung_binh: Vector FFT trung bình của các frame (độ dài n_fft//2 + 1)
    """
    # 1. Chia tín hiệu thành các frame
    frames = []
    for i in range(0, len(y) - frame_length, hop_length):
        frame = y[i:i+frame_length]
        # Áp dụng cửa sổ Hamming để giảm rò rỉ phổ (spectral leakage)
        frame = frame * np.hamming(frame_length) 
        frames.append(frame)
        
    frames = np.array(frames)
    
    # 2. Tính FFT cho từng frame
    # np.fft.rfft dùng cho tín hiệu thực, chỉ lấy nửa phổ dương
    fft_matrix = np.fft.rfft(frames, n=n_fft, axis=1)
    
    # 3. Lấy biên độ (Magnitude) của phổ
    magnitude_spectrum = np.abs(fft_matrix)
    
    # 4. Tính vector đặc trưng = Trung bình cộng các vector FFT của các frame
    vector_fft_trung_binh = np.mean(magnitude_spectrum, axis=0)
    
    return vector_fft_trung_binh