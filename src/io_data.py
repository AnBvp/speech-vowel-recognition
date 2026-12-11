import os
import librosa

def get_audio_files(data_dir):
    """Lấy danh sách tất cả file .wav và nhãn tương ứng"""
    file_paths = []
    labels = []
    
    for root, dirs, files in os.walk(data_dir):
        for file in files:
            if file.endswith('.wav'):
                file_path = os.path.join(root, file)
                file_paths.append(file_path)
                
                # Lấy tên file không có đuôi .wav (VD: 'a.wav' -> 'a')
                filename = os.path.splitext(file)[0].lower()
                
                # Chỉ lấy nhãn nếu tên file chính xác là a, e, i, o, u
                if filename in ['a', 'e', 'i', 'o', 'u']:
                    labels.append(filename)
                
    return file_paths, labels

def load_audio(file_path, sr=16000):
    """Đọc file âm thanh"""
    y, sr = librosa.load(file_path, sr=sr)
    return y, sr