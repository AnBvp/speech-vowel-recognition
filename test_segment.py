import librosa
import matplotlib.pyplot as plt
from src.segment import cat_lay_nguyen_am_on_dinh

# 1. Đọc file âm thanh thử nghiệm (Chọn 1 file bất kỳ)
# Nhớ đổi tên thư mục và tên file cho đúng với máy bạn
file_path = 'data/NguyenAmKiemThu-16k/45MDV/a.wav' 
y, sr = librosa.load(file_path, sr=16000)

print(f"Độ dài tín hiệu ban đầu: {len(y)} mẫu")

# 2. Gọi hàm cắt khoảng lặng
stable_y = cat_lay_nguyen_am_on_dinh(y, frame_length=400, hop_length=160)

print(f"Độ dài tín hiệu sau khi cắt (chỉ lấy 1/3 ở giữa): {len(stable_y)} mẫu")

# 3. Vẽ đồ thị để so sánh trực quan
plt.figure(figsize=(12, 6))

# Đồ thị tín hiệu gốc (có khoảng lặng)
plt.subplot(2, 1, 1)
plt.plot(y, color='blue')
plt.title("Tin hieu goc (co khoang lang o 2 dau)")

# Đồ thị tín hiệu đã cắt (chỉ lấy đoạn giữa)
plt.subplot(2, 1, 2)
plt.plot(stable_y, color='green')
plt.title("Tin hieu sau khi cat (chi lay 1/3 doan giua cua nguyen am)")

plt.tight_layout()
plt.show()