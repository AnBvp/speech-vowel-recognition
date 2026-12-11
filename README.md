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
3. Bài 1 – Nhận dạng nguyên âm dùng đặc trưng FFT:
   ```bash
   python test_bai1.py
   ```

   Chương trình tự động đọc dữ liệu, phân đoạn tín hiệu (cắt khoảng lặng), trích xuất đặc trưng FFT với 3 kích thước (N_FFT = 512, 1024, 2048), tính khoảng cách Euclidean và đánh giá độ chính xác.
   Kết quả và biểu đồ được lưu tự động trong thư mục results/figures/bai1/:

   - `segment_result.png`: đồ thị tín hiệu gốc và sau khi cắt khoảng lặng (1/3 đoạn giữa)
   - `fft_compare.png`: so sánh phổ FFT với 3 kích thước N_FFT
   - `confusion_matrix_*.png`: ma trận nhầm lẫn cho từng trường hợp N_FFT
   - `5 Vector FFT.png`: đồ thị 5 vector đặc trưng FFT của 5 nguyên âm
   - `pca_2d.png`: trực quan hóa 2D không gian đặc trưng FFT bằng PCA
4. Bài 2 – Nhận dạng nguyên âm bằng MFCC + K-means:

   python test_bai2.py

   Chương trình phân đoạn tín hiệu bằng STE với ngưỡng năng lượng 1%, giữ lại 1/2 đoạn giữa của nguyên âm. Trích xuất 13 hệ số MFCC với khung 25 ms, bước dịch 10 ms.

   Sử dụng K-means++ với 10 lần khởi tạo, khảo sát K = 2, 3, 4, 5 bằng 5-fold cross-validation chia theo người nói. Nhận dạng bằng khoảng cách Weighted Euclidean với trọng số nghịch đảo phương sai.

   Huấn luyện lại mô hình tối ưu trên toàn bộ tập huấn luyện và đánh giá trên tập kiểm thử. Kết quả lưu trong results/bai2/:

   k_survey.csv, k_survey.png: kết quả khảo sát số cụm K.

   *_01_signal.png: tín hiệu gốc và vùng nguyên âm ổn định.

   *_02_spectrum.png: so sánh phổ hẹp và phổ rộng.

   *_03_mfcc_steps.png: các bước trích xuất MFCC.

   mfcc_2d.png: phân bố nguyên âm và tâm cụm trên hai hệ số MFCC C1, C2.

   mfcc_templates.png: các vector MFCC đại diện.

   TN4_weights.png: trọng số của Weighted Euclidean.

   sse_convergence.png, convergence.csv: so sánh quá trình hội tụ SSE của Random và K-means++.

   centroid_trajectory.png: quỹ đạo dịch chuyển tâm cụm.

   clustering_iterations.png: quá trình phân cụm qua các vòng lặp.

   distance_comparison.png, distance_comparison.csv: so sánh Euclidean và Weighted Euclidean.

   confusion_matrix.png: ma trận nhầm lẫn.

   test_predictions.csv: kết quả nhận dạng từng file kiểm thử.

   best_config.csv, test_result.csv: cấu hình tối ưu và kết quả đánh giá.

   vowel_model.npz: các vector đại diện và trọng số của mô hình.

   Khảo sát phương pháp phân đoạn nguyên âm:

   python survey_bai2.py

   Chương trình khảo sát 8 cấu hình phân đoạn S0–S7. Kết quả lưu trong results/bai2/experiments/segmentation_survey/.

   Kết quả tốt nhất với K = 5:

   Accuracy CV: 88.00%.

   Accuracy TEST: 87.14% (61/70 mẫu).
5. Bài 3 – Nhận dạng nguyên âm bằng MFCC + GMM-HMM:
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
