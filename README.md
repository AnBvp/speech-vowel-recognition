# Đồ án cuối kỳ: Phân tích phổ và nhận dạng tiếng nói

**Tên học phần:** Phân tích phổ và nhận dạng tiếng nói (K23KTMT)
**Lớp HP:** [Điền tên lớp của bạn vào đây, VD: K23KTMT-A]
**Tên đề tài:** Nhận dạng nguyên âm và từ đơn không phụ thuộc người nói

## 1. Danh sách thành viên nhóm
| STT | Họ và Tên | MSSV | GitHub ID | Phân công công việc |
|---|---|---|---|---|
| 1 | Lasabundid Bovonephak | 102230391 | `AnBvp` | Bài 1 (FFT) & Core (IO, Segment, Evaluate) |
| 2 | Nguyễn Thanh Phong | 102210179 | `perseids03` | Bài 2 (MFCC & K-means) |
| 3 | Nguyễn Văn Lý| 102220114 | `lynguyen111` | Bài 3 & 4 (HMM) |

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
   ```

2. Đặt dữ liệu vào thư mục `data/` (hoặc truyền đường dẫn bằng `--data`):
   ```text
   data/
   ├── NguyenAmHuanLuyen-16k/<MãNgườiNói>/{a,e,i,o,u}.wav
   └── NguyenAmKiemThu-16k/<MãNgườiNói>/{a,e,i,o,u}.wav
   ```

3. Bài 3 – Nhận dạng nguyên âm bằng MFCC + GMM-HMM:
   ```bash
   python test_bai3.py --data data --out results/bai3 --folds 5
   ```
   Chương trình dò lưới 27 bộ {N_MFCC ∈ 13/26/39, nStates ∈ 3/4/5, nMixes ∈ 1/2/3}
   bằng 5-fold cross-validation chia theo người nói, huấn luyện lại mô hình tối ưu trên
   toàn bộ tập huấn luyện rồi kiểm thử. Kết quả lưu trong `results/bai3/`:
   - `grid_cv.csv`, `grid_cv.png`: độ chính xác CV theo từng bộ siêu tham số
   - `em_loglik.png`: hội tụ log-likelihood của EM cho HMM mỗi nguyên âm
   - `test_predictions.csv`: nhãn dự đoán, Đúng/Sai và log-likelihood từng file test
   - `confusion_matrix.png`: ma trận nhầm lẫn (xanh: đúng nhiều nhất, đỏ: sai nhiều nhất)
   - `viterbi_5_samples.png`: chuỗi trạng thái Viterbi trên 5 mẫu test ngẫu nhiên
   - `pca_2d.png`: 5 nguyên âm trên không gian 2D (PCA)
