# Báo cáo Day 18

Giữ đúng bốn mục dưới đây. Mỗi mục cần ít nhất 80 ký tự văn xuôi. Bảng, tiêu đề và dòng gợi ý không được tính. Thay các dấu `…` ở chỗ cần điền.

Mã số: 2A202603067
Link fork GitHub: https://github.com/devdanqtuan/K5-L2-DAY18-DangGiaTuan-2A202603067-DomainGapAugmentation
Nơi train và thiết bị (CPU/GPU): Google Colab (GPU, device 0)

## 1. Dữ liệu và rà nhãn

> Ghi số box giữ, chỉnh, thêm và xóa từ lệnh `labels`. Nêu lỗi gán nhãn và một trường hợp khó quyết định. Dẫn ít nhất hai tên ảnh.

Kết quả từ lệnh `python scripts/lab.py labels` sau khi rà nhãn:
- Tập `test_real` (24 ảnh): còn 100 `car` và 22 `person` (so với nhãn gán sẵn: giữ nguyên 121, chỉnh 0, thêm 1, xóa 22).
- Tập `real_train` (30 ảnh): còn 133 `car` và 14 `person` (so với nhãn gán sẵn: giữ nguyên 142, chỉnh 2, thêm 3, xóa 33).

Khi kiểm tra từng ảnh, nhãn gán sẵn của YOLO26x mắc một số lỗi lặp lại:
- Gán nhầm phần nắp capo của chính xe gắn camera ở sát mép dưới khung hình thành `car` (xuất hiện ở hàng loạt ảnh như `r019.jpg`, `r030.jpg`, `r045.jpg`, `r047.jpg`, `r058.jpg`, ...).
- Gán nhầm người đang đi xe đạp thành `person` (ví dụ ở `r012.jpg`, `r029.jpg`, `r031.jpg`, `r034.jpg`), cần xóa theo quy tắc của bài lab.
- Cắt thiếu hoặc bỏ sót đối tượng trong điều kiện ngược sáng, vùng tối hoặc đông người: ở `r058.jpg`, model chỉ khoanh nửa dưới một người đi bộ và bỏ sót các người đi bộ đứng cạnh bên phải vỉa hè; ở `r012.jpg` và `r075.jpg`, box `car` ban đầu chỉ ôm một phần thân xe nên phải chỉnh rộng ra cho sát phần nhìn thấy; ngoài ra ở `r028.jpg` và `r077.jpg` có các box thừa/rất nhỏ ở xa hoặc sát mép ảnh.

Trường hợp khó quyết định là các ảnh có nhiều xe đỗ nối đuôi nhau hoặc người đi bộ đi sát nhau ở xa/vùng tối (như `r028.jpg`, `r058.jpg`): rất khó tách chính xác ranh giới từng phần nhìn thấy bị che khuất và ước lượng xem vật thể ở xa có đạt ngưỡng tối thiểu khoảng 12×12 pixel để giữ lại hay bỏ đi.

## 2. Baseline và domain gap

> Lấy số liệu từ hàng `synth_only` trong `compare`. Điền AP50 synth trừ AP50 thật vào dòng dưới, làm tròn đến một chữ số thập phân. Dẫn tên ảnh có vật bị bỏ sót và nêu một khác biệt giữa ảnh thật với ảnh mô phỏng.

Domain gap (điểm AP50): 58.3

| Baseline | AP50 thật | AP50 car (ảnh thật) | AP50 person (ảnh thật) | AP50 synth |
|---|---:|---:|---:|---:|
| real_only | 51.9 | 63.0 | 40.8 | 83.2 |
| synth_only | 41.7 | 54.7 | 28.7 | 100.0 |

Model `synth_only` đạt tuyệt đối 100.0 AP50 trên `test_synth` nhưng tụt xuống chỉ còn 41.7 AP50 trên `test_real` (chênh lệch domain gap lên tới 58.3 điểm AP50, đặc biệt lớp `person` chỉ đạt 28.7 AP50 và recall chung chỉ đạt 37.7%). Quan sát `results/synth_only_misses.jpg`, model bỏ sót rất nhiều đối tượng thực tế: ở `r011.jpg`, model bỏ sót hoàn toàn xe tải thùng FedEx lớn ở giữa làn đường cùng các xe/người phía xa và dự đoán nhầm nắp capo xe gắn camera ở mép dưới bên trái; ở `r028.jpg` và `r020.jpg`, hàng loạt xe đỗ nối đuôi bị che khuất một phần và người đi bộ trong vùng tối bị bỏ sót; ở `r026.jpg`, nhiều người đi bộ ở xa bị sót hoặc khung dự đoán quá nhỏ không đạt IoU 0.5.

Nguyên nhân đến từ sự khác biệt rõ rệt giữa hai miền dữ liệu: ảnh mô phỏng CARLA có đồ họa 3D sạch, bề mặt mịn, ánh sáng và sương/mưa đồng nhất, ít nhiễu, chủ yếu chứa ít vật thể đứng tách biệt (thậm chí một số ảnh như `train-s-04-0058.jpg` có xe buýt lớn chiếm khung hình không thuộc 2 lớp cần tìm); ngược lại ảnh thật từ camera hành trình có bóng đổ gắt dưới tán cây, phản chiếu kính lái, vùng tối thiếu sáng, vật thể kích thước nhỏ xếp chồng dày đặc và chủng loại phương tiện đa dạng ngoài thực tế (như xe tải thùng) chưa từng xuất hiện trong ảnh mô phỏng.

## 3. Quá trình thử nghiệm

> Với mỗi lượt, ghi giả thuyết, thay đổi, kết quả và quyết định cho lượt sau. Nêu cách lọc và số ảnh mô phỏng đã dùng. Dẫn ảnh để nhận xét vật thể và box sau biến đổi.

…

## 4. Kết quả và kết luận

> Dán bảng từ `python scripts/lab.py compare`. Ghi cấu hình đã chọn, chênh lệch AP50 so với `real_only` và một giới hạn của việc chọn cấu hình trên cùng 24 ảnh thật.

…
