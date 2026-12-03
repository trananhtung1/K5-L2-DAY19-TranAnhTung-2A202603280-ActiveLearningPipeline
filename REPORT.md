# Báo cáo Day 19 · Active learning

Giữ các đề mục và điền nội dung vào từng chỗ trống. Nếu chưa có dữ liệu, điền `N/A` và lý do. Giữ thông tin cá nhân ngoài báo cáo.

## 1. Dữ liệu

- **Weight khởi tạo** `yolo26n.pt`. Tất cả các vòng dùng cùng cấu hình 50 epoch, kích thước ảnh 640 và `freeze=23`.
- **Số ảnh test và số box theo từng lớp** (`car`, `truck`, `pedestrian`): 30 ảnh, gồm 87 box `car`, 6 box `truck` và 11 box `pedestrian` (tổng 104 box).
- **Cách tôi chọn 20 ảnh vòng 0 và lý do**: tôi dùng `python3 tools/al.py init --seed 42` để việc chọn có thể tái lập. Danh sách gồm ảnh từ 7 đoạn ghi (mỗi đoạn 2-3 ảnh), đồng thời tuân thủ khoảng cách tối thiểu ba giây giữa hai ảnh cùng đoạn. Cách chọn này giúp tập khởi đầu bao phủ nhiều đoạn và bối cảnh hơn, thay vì tập trung vào các khung hình gần nhau.
- **Quy ước tôi tự thêm khi gán nhãn** (kèm ID ảnh nếu có): N/A. Tôi không thêm quy ước riêng mà áp dụng thống nhất guideline của bài cho test và cả ba vòng train.

## 2. Kết quả từng phase

Dán bảng từ `results/summary.md` sau khi chạy `python3 tools/al.py summary`.

**AP50** đo chất lượng phát hiện của từng lớp ở ngưỡng [IoU](docs/GUIDELINE.md#2-cách-vẽ-box) 0,50. **mAP50** là trung bình AP50 của các lớp có nhãn trong bộ test. Dấu `–` nghĩa là chỉ số chưa xác định, chẳng hạn AP50 của một lớp không có nhãn test.

| Model | Ảnh train | mAP50 | Precision | Recall | F1 | AP50 car | AP50 truck | AP50 pedestrian |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline | 0 | 0.552 | 0.802 | 0.740 | 0.770 | 0.838 | 0.273 | 0.545 |
| round0 | 20 | 0.646 | 0.847 | 0.798 | 0.822 | 0.917 | 0.465 | 0.557 |
| round1 | 35 | 0.790 | 0.871 | 0.846 | 0.859 | 0.906 | 0.793 | 0.670 |
| round2 | 50 | 0.744 | 0.881 | 0.856 | 0.868 | 0.930 | 0.704 | 0.597 |

## 3. Từng vòng active learning

Dùng số ảnh trong `selections/roundN.txt` làm mẫu số. Lấy số box từ `labels/roundN.edits.json`. Nếu còn ảnh chưa duyệt, ghi lý do.

| Vòng | Số ảnh đã duyệt / số ảnh được chọn | Số box giữ / chỉnh / đổi lớp / thêm / xóa | ID ảnh bất định tiêu biểu và vì sao model phân vân |
|---|---:|---|---|
| round1 | 15 / 15 | 54 / 10 / 1 / 11 / 8 | `d19_271.jpg` có uncertainty 0.9350, cao nhất vòng. Các xe nằm xa và tập trung ở mép phải dưới bóng cây nên nhỏ, tối và có phần chồng lấn; model có 5 dự đoán từ ngưỡng 0.05 và các confidence gần vùng phân vân. Bốn pre-label từ ngưỡng 0.25 đều đúng và được giữ lại sau khi duyệt. |
| round2 | 15 / 15 | 34 / 10 / 1 / 8 / 7 | `d19_153.jpg` có uncertainty 0.7718, cao nhất vòng. Đây là giao lộ đông xe, có xe ở nhiều khoảng cách và một xe chuyên dụng ở phía xa bên phải; model tạo 9 dự đoán từ ngưỡng 0.05 và nhầm lẫn giữa `car` với `truck`. Khi duyệt, tôi đã bỏ các box thừa/chồng lấn và sửa vùng xe chuyên dụng thành `truck`. |

Nếu đã hoàn thành vòng 3, thêm một dòng vào bảng.

## 4. Phân tích

- **So sánh model sau train với baseline COCO**: model round2 đạt mAP50 0.744, tăng 0.192 so với baseline 0.552. AP50 `car` tăng từ 0.838 lên 0.930, `truck` tăng từ 0.273 lên 0.704 và `pedestrian` tăng từ 0.545 lên 0.597. Precision tổng tăng từ 0.802 lên 0.881, recall tăng từ 0.740 lên 0.856 và F1 tăng từ 0.770 lên 0.868. Round1 đạt mAP50 cao nhất là 0.790; sang round2, mAP50 giảm 0.046 dù precision, recall và F1 tổng vẫn tăng.
- Lớp cải thiện nhiều nhất so với baseline là `truck`, tăng 0.431 AP50. Điều này cho thấy nhãn theo đúng định nghĩa riêng của bài giúp giảm sự lệch giữa lớp COCO và cách phân biệt `car`/`truck` trong dữ liệu. Lớp kém nhất ở round2 là `pedestrian` với AP50 0.597, recall 0.455 và 6 FN trên 11 box thật. Người đi bộ thường nhỏ, xa, hẹp hoặc nằm trong vùng tối, trong khi dữ liệu train vẫn thiên mạnh về xe. Mức giảm từ round1 sang round2 chủ yếu đến từ `truck` (0.793 xuống 0.704) và `pedestrian` (0.670 xuống 0.597), dù `car` tăng từ 0.906 lên 0.930. Round2 chỉ thêm 4 box `truck` và 5 box `pedestrian` nhưng thêm 44 box `car`; với test chỉ có 6 truck và 11 pedestrian, AP của hai lớp hiếm cũng dễ dao động do một vài dự đoán hoặc thứ tự confidence.
- **Lỗi theo ID ảnh**: ví dụ bỏ sót là `d19_042.jpg`, trong đó round2 bỏ sót người đi bộ ở phía phải ảnh (box thật xấp xỉ `(368,132)-(380,167)`). Người này nhỏ, hẹp, ở xa và hòa vào vùng cây tối nên model khó tách khỏi nền. Ví dụ nhận nhầm là `d19_267.jpg`: model dự đoán một `truck` với confidence 0.6797 tại vùng `(383.6,151.6)-(453.3,212.0)`, nhưng đó là cụm thùng rác ở lề phải. Giả thuyết là các khối chữ nhật tối, sát nhau và bị che một phần tạo hình dáng giống phần sau của xe tải.
- Ảnh model chọn khác với ảnh tôi tự chọn ở vòng 0 ở chỗ model ưu tiên các trường hợp có confidence gần 0.5, nhiều vật nhỏ/che nhau, bối cảnh tối hoặc thậm chí không có box dự đoán. Chẳng hạn `d19_048.jpg` được chọn cho round2 với uncertainty 0.5 vì model không tạo box nào; sau khi kiểm tra, ảnh này đúng là không có vật đạt tiêu chí. Vòng 0 dùng seed cố định để tạo tập khởi đầu phân bố trên nhiều đoạn ghi, nên mục tiêu chính là độ phủ dữ liệu chứ chưa tập trung trực tiếp vào các điểm model đang yếu.

Tìm dự đoán theo ID trong `results/roundN/test_predictions.csv`. Trong `preview.jpg`, box xanh là nhãn test và box đỏ là dự đoán. CSV và preview chỉ hiện dự đoán có độ tin cậy từ 0,25. AP50 còn tính dự đoán dưới ngưỡng này.

Nếu `fn = 0` (bỏ sót) hoặc `fp = 0` (nhận nhầm) trong `metrics.json`, ghi `N/A` cho loại lỗi tương ứng, ví dụ `N/A (FP = 0)`.

## 5. Giới hạn

- Bộ test chỉ có 30 ảnh từ ba đoạn ghi nên các khung hình có thể tương quan về tuyến đường, ánh sáng và góc camera; kết quả chưa đại diện cho mọi điều kiện giao thông. Phân bố lớp cũng mất cân bằng mạnh: 87 `car`, 6 `truck` và 11 `pedestrian`. Vì vậy mAP và đặc biệt AP50 của `truck`/`pedestrian` có thể thay đổi đáng kể chỉ bởi một vài box. Tôi chỉ dùng bộ test cố định để so sánh tương đối các vòng trong bài, không xem kết quả này là ước lượng chắc chắn cho dữ liệu ngoài ba đoạn ghi.
- Tôi dừng ở round2 vì đã hoàn thành hai vòng active learning bắt buộc và có đủ baseline, round0, round1, round2 để so sánh; round3 là phần tự chọn. Nếu có thêm hai giờ, tôi sẽ duyệt 15 ảnh trong `selections/round3.txt`, train round3 với cùng weight và cấu hình, rồi phân tích riêng lỗi ở các lớp hiếm. Tôi cũng sẽ kiểm tra thêm các trường hợp người đi bộ nhỏ/vùng tối và vật thể ven đường giống xe tải, nhưng vẫn giữ nguyên bộ test đã chốt và báo cáo cả kết quả nếu điểm giảm.
