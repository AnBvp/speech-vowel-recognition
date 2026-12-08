# Đồ án cuối kỳ: Phân tích phổ và nhận dạng tiếng nói

**Tên lớp học phần: Xử lý tiếng nói**
**Mã lớp học phần:1021693.2610.23.14** 
**Tên đề tài:Nhận dạng nguyên âm và từ đơn không phụ thuộc người nói** 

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

2. Dataset đã có sẵn trong thư mục `data/` của repo (chương trình đọc mặc định từ đây;
   muốn dùng thư mục khác thì truyền `--data <đường dẫn>`):
   ```text
   data/
   ├── NguyenAmHuanLuyen-16k/<MãNgườiNói>/{a,e,i,o,u}.wav
   └── NguyenAmKiemThu-16k/<MãNgườiNói>/{a,e,i,o,u}.wav
   ```

3. Bài 3 – Nhận dạng nguyên âm bằng MFCC + GMM-HMM:
   ```bash
   python test_bai3.py
   ```
   Chương trình dò lưới 27 bộ {N_MFCC ∈ 13/26/39, nStates ∈ 3/4/5, nMixes ∈ 1/2/3}
   bằng 5-fold cross-validation chia theo người nói, huấn luyện lại mô hình tối ưu trên
   toàn bộ tập huấn luyện rồi kiểm thử. Kết quả lưu trong `results/bai3/`:
   - `grid_cv.csv`, `1_grid_cv.png`: do chinh xac CV theo tung bo sieu tham so
   - `2_em_loglik.png`: hoi tu log-likelihood cua EM
   - `3_gmm_states.png`: tam cac trang thai GMM qua cac vong EM
   - `test_predictions.csv`: nhan du doan, Dung/Sai cua tung file test
   - `4_confusion_matrix.png`: ma tran nham lan
   - `5_viterbi.png`: chuoi trang thai Viterbi tren 5 mau test ngau nhien
   - `6_pca_2d.png`: 5 nguyen am tren khong gian 2D
