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

Trong các lượt thử nghiệm, toàn bộ ảnh thật `real_train` (30 ảnh) được giữ cố định (`real: 1`), lấy ảnh mô phỏng từ `data/images/synth/` theo thứ tự cố định của `seed=0` (chưa dùng tệp loại `synth_exclude.txt` hay bộ lọc thời tiết để quan sát thuần tác động của tỷ lệ trộn và phép biến đổi):

1. **`thu1` (30 ảnh thật + 200 ảnh synth, không augmentation):**
   - *Giả thuyết:* Bổ sung 200 ảnh mô phỏng giúp tăng số lượng mẫu xe và người đa dạng, từ đó nâng AP50 trên ảnh thật so với `real_only` (51.9).
   - *Thay đổi:* Thêm `"synth": {"count": 200}` so với `real_only`.
   - *Kết quả:* AP50 thật tăng nhẹ lên 53.5 (+1.6 điểm), trong đó `car` tăng mạnh từ 63.0 lên 70.6 nhưng `person` lại tụt từ 40.8 xuống 36.5.
   - *Quyết định:* Lượng 200 ảnh synth gấp gần 7 lần ảnh thật khiến model thiên lệch theo phân bố synth đối với lớp `person`, nên ở lượt sau giảm số lượng synth xuống 100.

2. **`thu2` (30 ảnh thật + 100 ảnh synth, không augmentation):**
   - *Giả thuyết:* Giảm số ảnh mô phỏng từ 200 xuống 100 giúp giảm độ lệch miền và giúp AP50 lớp `person` phục hồi.
   - *Thay đổi:* Đổi `synth.count` từ `200` xuống `100`.
   - *Kết quả:* AP50 `person` nhích nhẹ từ 36.5 lên 38.0 nhưng `car` giảm từ 70.6 xuống 67.7, làm AP50 thật tổng thể còn 52.9 (thấp hơn `thu1` 0.6 điểm). Quan sát `results/thu2_batch.jpg`, các box vẫn bám đúng đối tượng trên cả ảnh thật (`r059.jpg`, `r046.jpg`) lẫn synth, nhưng nhiều ảnh CARLA có xe buýt lớn chiếm khung hình và ít người/xe nhỏ.
   - *Quyết định:* Giữ mốc trộn `30+100` làm nền và bắt đầu thử các phép augmentation để tăng tính đa dạng mà không tăng thêm độ lệch miền.

3. **`thu3` (30 ảnh thật + 100 ảnh synth + augmentation đơn giản `fliplr=0.5`):**
   - *Giả thuyết:* Bật lật ngang ngẫu nhiên (`fliplr: 0.5`) phù hợp với hình học đường phố đối xứng trái-phải, giúp tăng đa dạng góc nhìn cho cả ảnh thật lẫn synth mà không làm méo đặc trưng ảnh thật.
   - *Thay đổi:* Từ `thu2`, chỉ bật `"augment": {"fliplr": 0.5}`.
   - *Kết quả:* AP50 thật tăng vọt lên **59.0** (+6.1 so với `thu2`, +7.1 so với `real_only`); `car` đạt 69.3, `person` nhảy từ 38.0 lên **48.6** và Recall tăng từ 55.7 lên **63.1**. Kiểm tra `results/thu3_batch.jpg` (ví dụ `train-s-01-0056.jpg`, `train-s-01-0030.jpg`, `val-s-02-0004.jpg`, chữ CARLA lật ngược) cho thấy vật thể rõ nét và box lật theo chính xác; trên `results/thu3_misses.jpg`, người đi bộ rõ và xe trung bình được phát hiện tốt, chỉ còn sót một số xe quá nhỏ ở xa hoặc bị che khuất (`r028.jpg`, `r029.jpg`).
   - *Quyết định:* Xác nhận `fliplr=0.5` rất hiệu quả; tiếp tục thử thêm một nhánh augmentation nâng cao từ nền `thu2` để so sánh riêng hiệu quả chuyển phong cách và dán vật thể.

4. **`thu4` (30 ảnh thật + 100 ảnh synth + 100 ảnh `offline` nâng cao: `fda` + `paste_car: 2` + `paste_person: 3`):**
   - *Giả thuyết:* Áp dụng `style: "fda"` lên 100 ảnh synth (`apply_to: "synth"`, `copies: 1`) để mượn phân bố màu/ánh sáng từ `real_train`, kết hợp dán thêm xe và người cỡ nhỏ sẽ thu hẹp domain gap và cải thiện khả năng bắt vật thể nhỏ.
   - *Thay đổi:* Từ `thu2`, thêm cấu hình `"offline"` tạo thêm 100 bản sao biến đổi từ 100 ảnh synth (tổng 230 ảnh train).
   - *Kết quả:* AP50 thật đạt 54.7 (+1.8 so với `thu2`), trong đó `car` đạt mức cao nhất cả đợt là **71.5**, nhưng `person` chỉ đạt 37.9 (kém xa `thu3`). Soát `results/thu4_augmented.jpg` và `results/thu4_batch.jpg` (`train-s-02-0007_c1.jpg`, `train-s-01-0009_c1.jpg`, `train-s-03-0020_c1.jpg`), các xe và người dán thêm có box khớp đúng vị trí trên mặt đường; tuy nhiên ở các ảnh CARLA ban đêm hoặc sương mù, phép `fda` ghép tần số thấp từ ảnh thật ban ngày tạo ra các quầng sáng/mảng màu loang lổ làm giảm độ tương phản quanh đối tượng `person` nhỏ.
   - *Quyết định:* Không giữ `fda` toàn phần cho ảnh đêm/sương mù; nếu mở rộng thêm lượt mới nên giữ `fliplr=0.5` của `thu3` làm nền và kết hợp lọc bỏ ảnh synth chỉ có xe buýt hoặc chỉ dán vật thể không dùng `fda`.

## 4. Kết quả và kết luận

> Dán bảng từ `python scripts/lab.py compare`. Ghi cấu hình đã chọn, chênh lệch AP50 so với `real_only` và một giới hạn của việc chọn cấu hình trên cùng 24 ảnh thật.

| Thử nghiệm | Thật+Synth+Aug | Bước | imgsz | freeze | AP50 thật | car | person | Recall | Precision | AP50 synth |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| real_only | 30+0+0 | 400 | 480 | 10 | 51.9 | 63.0 | 40.8 | 58.2 | 74.0 | 83.2 |
| synth_only | 0+448+0 | 400 | 480 | 10 | 41.7 | 54.7 | 28.7 | 37.7 | 83.6 | 100.0 |
| thu3 | 30+100+0 | 400 | 480 | 10 | 59.0 | 69.3 | 48.6 | 63.1 | 73.3 | 98.1 |
| thu4 | 30+100+100 | 400 | 480 | 10 | 54.7 | 71.5 | 37.9 | 59.8 | 76.8 | 100.0 |
| thu1 | 30+200+0 | 400 | 480 | 10 | 53.5 | 70.6 | 36.5 | 59.0 | 75.8 | 100.0 |
| thu2 | 30+100+0 | 400 | 480 | 10 | 52.9 | 67.7 | 38.0 | 55.7 | 73.1 | 98.1 |

Dựa trên AP50 trên 24 ảnh thật `test_real`, cấu hình được chọn là **`thu3`** (`experiments/thu3.json`: `real=1`, `synth.count=100`, `augment.fliplr=0.5`) với AP50 thật đạt **59.0** (`car` 69.3, `person` 48.6, Recall 63.1%, Precision 73.3%). So với baseline `real_only` (AP50 thật 51.9), **`thu3` cải thiện +7.1 điểm AP50** (tăng đồng đều ở cả hai lớp: `car` +6.3 điểm và `person` +7.8 điểm), chứng tỏ việc trộn lượng vừa phải ảnh mô phỏng (100 ảnh) kết hợp phép lật ngang bảo toàn phân bố ảnh thật hiệu quả hơn hẳn việc dùng thuần ảnh mô phỏng hoặc biến đổi màu gây nhiễu nhân tạo.

**Giới hạn của bằng chứng:** Việc đánh giá và chọn cấu hình lặp đi lặp lại trên cùng một tập `test_real` chỉ gồm 24 ảnh (tổng 122 đối tượng, riêng lớp `person` chỉ có 22 mẫu) khiến kết quả dễ chịu ảnh hưởng của phương sai lấy mẫu nhỏ và có nguy cơ chọn quá khớp (overfit) vào đặc thù của 24 ảnh này. Do đó mức tăng +7.1 điểm AP50 trên `test_real` chưa đảm bảo giữ nguyên biên độ khi đánh giá trên tập chấm riêng có bối cảnh, điều kiện ánh sáng và tỷ lệ người/xe khác biệt.
