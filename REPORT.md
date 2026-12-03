# Báo cáo Day 19 · Active learning

Giữ các đề mục và điền nội dung vào từng chỗ trống. Nếu chưa có dữ liệu, điền `N/A` và lý do. Giữ thông tin cá nhân ngoài báo cáo.

## 1. Dữ liệu

- **Weight khởi tạo:** `yolo26n.pt` (pretrained COCO). Huấn luyện trên Kaggle GPU, sử dụng Ultralytics 8.4.215, epochs = 50, imgsz = 640, batch = 8, freeze = 23 và seed = 19. Các vòng đều sử dụng cùng cấu hình huấn luyện.
- **Số ảnh test và số box theo từng lớp:** 30 ảnh, tổng cộng 88 bounding box, gồm 71 `car`, 8 `truck` và 9 `pedestrian`. SHA-256 của nhãn test không thay đổi giữa các phase.
- **Cách tôi chọn 20 ảnh vòng 0 và lý do:** Sử dụng danh sách 20 ảnh trong `selections/round0.txt` để xây dựng tập train ban đầu, gồm 35 box `car`, 6 box `truck` và 6 box `pedestrian`. Mục tiêu là tạo tập dữ liệu khởi đầu có đủ ba lớp trước khi áp dụng Uncertainty Sampling. Seed và phương thức chọn cụ thể: N/A (chưa có log khởi tạo).
- **Quy ước tôi tự thêm khi gán nhãn:** N/A (chưa ghi nhận quy ước bổ sung ngoài guideline của bài lab).

## 2. Kết quả từng phase

Dán bảng từ `results/summary.md` sau khi chạy `python3 tools/al.py summary`.

**AP50** đo chất lượng phát hiện của từng lớp ở ngưỡng [IoU](docs/GUIDELINE.md#2-cách-vẽ-box) 0,50. **mAP50** là trung bình AP50 của các lớp có nhãn trong bộ test. Dấu `–` nghĩa là chỉ số chưa xác định, chẳng hạn AP50 của một lớp không có nhãn test.

| Model | Ảnh train | mAP50 | Precision | Recall | F1 | AP50 car | AP50 truck | AP50 pedestrian |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline | 0 | 0.741 | 0.776 | 0.864 | 0.817 | 0.904 | 0.550 | 0.769 |
| round0 | 20 | 0.758 | 0.823 | 0.898 | 0.859 | 0.928 | 0.689 | 0.656 |
| round1 | 35 | 0.704 | 0.784 | 0.864 | 0.822 | 0.888 | 0.539 | 0.685 |
| round2 | 50 | 0.735 | 0.772 | 0.886 | 0.825 | 0.903 | 0.540 | 0.762 |

## 3. Từng vòng active learning

Dùng số ảnh trong `selections/roundN.txt` làm mẫu số. Lấy số box từ `labels/roundN.edits.json`. Nếu còn ảnh chưa duyệt, ghi lý do.

## 3. Từng vòng active learning

| Vòng | Số ảnh đã duyệt / số ảnh được chọn | Số box giữ / chỉnh / đổi lớp / thêm / xóa | ID ảnh bất định tiêu biểu và vì sao model phân vân |
|---|---:|---|---|
| round1 | 15/15 | 55 / 6 / 1 / 10 / 10 | `d19_086.jpg`: uncertainty = 0.9473, có 9 box dự đoán ở ngưỡng confidence 0.05. Model chưa tự tin với một số đối tượng, có thể do mật độ phương tiện cao hoặc đối tượng khó phân biệt. |
| round2 | 15/15 | 38 / 4 / 0 / 3 / 1 | `d19_117.jpg`: uncertainty = 0.7375, có 6 box dự đoán ở ngưỡng confidence 0.05. Một số dự đoán còn bất định nên ảnh được ưu tiên review. |

Round1 bổ sung 72 box và round2 bổ sung 45 box sau khi review. Số box cần thêm giảm từ 10 xuống 3, số box cần xóa giảm từ 10 xuống 1 và không còn box cần đổi lớp ở round2. Khối lượng chỉnh sửa pre-label trên nhóm ảnh được chọn giảm, nhưng chất lượng model trên tập test chưa tăng liên tục.

Nếu đã hoàn thành vòng 3, thêm một dòng vào bảng.

## 4. Phân tích

- **So sánh model sau train với baseline COCO:** Round0 đạt kết quả tốt nhất với mAP50 = 0.758, tăng khoảng 1.7 điểm phần trăm so với baseline. Round1 giảm xuống 0.704, sau đó round2 phục hồi lên 0.735. Mặc dù round2 chưa vượt baseline về mAP50, Recall tăng từ 0.864 lên 0.886 và F1 tăng từ 0.817 lên 0.825. Điều này cho thấy Active Learning không đảm bảo mọi chỉ số đều tăng sau mỗi vòng.

- **Lớp nào cải thiện nhiều nhất, lớp nào kém nhất và vì sao?** Lớp `truck` cải thiện mạnh nhất tại round0, AP50 tăng từ 0.550 lên 0.689, nhưng giảm xuống 0.540 ở round2 và trở thành lớp có AP50 thấp nhất. Lớp `car` duy trì AP50 cao nhất (0.903), còn `pedestrian` phục hồi từ 0.656 ở round0 lên 0.762 ở round2. Nguyên nhân có thể do mất cân bằng dữ liệu train: 137 box `car`, 16 box `truck` và 11 box `pedestrian`. Cả ba lớp ở round2 đều có AP50 thấp hơn nhẹ so với baseline.

- **Lỗi theo ID ảnh:**
  - **Bỏ sót (FN):** Ảnh `d19_042.jpg`, model bỏ sót một `pedestrian` tại tọa độ `(369, 132, 379, 165)`. Đối tượng có kích thước 10 × 33 pixel, giả thuyết nguyên nhân là đối tượng nhỏ, ít đặc trưng và số mẫu `pedestrian` trong tập train còn hạn chế.
  - **Nhận nhầm (FP):** Ảnh `d19_253.jpg`, model nhận một `truck` thành `car` với confidence = 0.9142. Box dự đoán gần trùng với box Ground Truth của `truck`. Giả thuyết nguyên nhân là model chưa phân biệt tốt đặc trưng giữa hai loại phương tiện và dữ liệu train thiên về lớp `car`.
  - Tổng cộng round2 có 10 FN (2 `car`, 4 `truck`, 4 `pedestrian`) và 23 FP (19 `car`, 3 `truck`, 1 `pedestrian`). Kết quả đối chiếu Ground Truth và Prediction tại IoU ≥ 0.5 khớp với `metrics.json`.

- **Ảnh model chọn khác gì so với ảnh tôi tự chọn ở vòng 0?** Round0 là tập dữ liệu khởi đầu, trong khi round1 và round2 ưu tiên ảnh có độ bất định cao. Số box trung bình trên mỗi ảnh lần lượt là 2.35, 4.80 và 3.00. Các vòng Active Learning chọn được nhóm ảnh có mật độ đối tượng trung bình cao hơn round0, nhưng chưa giải quyết tốt sự mất cân bằng lớp. Riêng round2 có 42/45 box mới thuộc lớp `car`.

Tìm dự đoán theo ID trong `results/roundN/test_predictions.csv`. Trong `preview.jpg`, box xanh là nhãn test và box đỏ là dự đoán. CSV và preview chỉ hiện dự đoán có độ tin cậy từ 0,25. AP50 còn tính dự đoán dưới ngưỡng này.

Nếu `fn = 0` (bỏ sót) hoặc `fp = 0` (nhận nhầm) trong `metrics.json`, ghi `N/A` cho loại lỗi tương ứng, ví dụ `N/A (FP = 0)`.

## 5. Giới hạn

**- Bộ test 30 ảnh từ ba đoạn ghi giới hạn cách tôi diễn giải kết quả như thế nào?**

Bộ test chỉ gồm 30 ảnh từ ba đoạn ghi nên còn hạn chế về độ đa dạng của môi trường, ánh sáng, mật độ giao thông và kích thước đối tượng. Đặc biệt, chỉ có 8 box `truck` và 9 box `pedestrian`, khiến kết quả của hai lớp này dễ biến động khi model nhận sai hoặc bỏ sót một vài đối tượng. Vì vậy, chưa thể khẳng định khả năng tổng quát hóa của model trên các môi trường giao thông khác.

**- Tôi dừng ở vòng nào, vì sao và sẽ làm gì nếu có thêm hai giờ?**

Tôi dừng ở round2 sau khi hoàn thành ba vòng huấn luyện với tổng cộng 50 ảnh train, đáp ứng phạm vi chính của bài lab. Nếu có thêm hai giờ, tôi sẽ review 15 ảnh đã được chọn cho round3, phân tích sự mất cân bằng dữ liệu, ưu tiên cải thiện khả năng nhận diện `truck` và `pedestrian`, sau đó train lại và đánh giá trên bộ test đã chốt.
