# Đồ án cuối kỳ: Phân tích phổ và nhận dạng tiếng nói

**Tên học phần:** Phân tích phổ và nhận dạng tiếng nói (K23KTMT)
**Lớp HP:** [Điền tên lớp của bạn vào đây, VD: K23KTMT-A]
**Tên đề tài:** Nhận dạng nguyên âm và từ đơn không phụ thuộc người nói

## 1. Danh sách thành viên nhóm
| STT | Họ và Tên | MSSV | GitHub ID | Phân công công việc |
|---|---|---|---|---|
| 1 | Lasabundid Bovonephak | 102230391 | `AnBvp` | Bài 1 (FFT) & Core (IO, Segment, Evaluate) |
| 2 | Nguyễn Văn Lý| 102220114 | `lynguyen111` | Bài 2 (MFCC & K-means) |
| 3 | Nguyễn Thanh Phong | 102210179 | `perseids03` | Bài 3 & 4 (HMM) |

## 2. Cấu trúc thư mục
- `src/`: Chứa toàn bộ mã nguồn (io_data, segment, features, evaluate...)
- `data/`: Chứa dataset (Không push lên Git)
- `report/`: Chứa file báo cáo PDF
- `slides/`: Chứa slide thuyết trình

## 3. Hướng dẫn sử dụng (Usage Instructions)
Để chạy dự án này, làm theo các bước sau:

1. Cài đặt các thư viện cần thiết:
   ```bash
   pip install -r requirements.txt