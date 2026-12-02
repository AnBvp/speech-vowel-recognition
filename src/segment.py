import numpy as np

def cat_lay_nguyen_am_on_dinh(y, frame_length=400, hop_length=160, threshold_ratio=0.1):
    """
    Hàm cắt bỏ khoảng lặng và lấy phần giữa (ổn định) của nguyên âm.
    
    Tham số:
        y: Mảng tín hiệu âm thanh (numpy array)
        frame_length: Kích thước mỗi frame (VD: 25ms * 16000Hz = 400)
        hop_length: Bước nhảy (VD: 10ms * 16000Hz = 160)
        threshold_ratio: Tỷ lệ để xác định ngưỡng năng lượng (loại bỏ tạp âm)
        
    Trả về:
        stable_signal: Tín hiệu chỉ chứa 1/3 đoạn giữa của nguyên âm
    """
    # 1. Tính năng lượng âm thanh (Short-Time Energy) cho từng frame
    frames = np.array([y[i:i+frame_length] for i in range(0, len(y)-frame_length, hop_length)])
    energy = np.sum(frames**2, axis=1)
    
    # 2. Tìm ngưỡng (Threshold) để phân biệt tiếng nói và khoảng lặng
    max_energy = np.max(energy)
    threshold = max_energy * threshold_ratio
    
    # 3. Tìm các frame có năng lượng lớn hơn ngưỡng (tức là có tiếng nói)
    active_frames = np.where(energy > threshold)[0]
    
    if len(active_frames) == 0:
        return y # Nếu không tìm thấy tiếng, trả về tín hiệu gốc
        
    # Chuyển đổi index của frame về index của mẫu (sample) trong tín hiệu gốc
    start_sample = active_frames[0] * hop_length
    end_sample = (active_frames[-1] * hop_length) + frame_length
    
    # Cắt lấy đoạn có chứa nguyên âm (bỏ 2 đầu khoảng lặng)
    vowel_signal = y[start_sample:end_sample]
    
    # 4. Theo yêu cầu đề bài: Chia thành 3 đoạn bằng nhau và lấy đoạn ở giữa
    length = len(vowel_signal)
    one_third = length // 3
    stable_signal = vowel_signal[one_third : 2*one_third]
    
    return stable_signal