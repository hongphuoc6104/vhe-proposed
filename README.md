# Nhuộm H&E ảo sinh thiết tiêu hóa: mô hình đề xuất

Gói này train mô hình đề xuất, một trong bốn mô hình của đề tài (Virtual H&E GI). Mỗi mô hình có một repo riêng.

## Mô hình

Mô hình chuyển ảnh chưa nhuộm (`tho`) thành ảnh H&E ảo (`he`), học từ ảnh không ghép cặp. Khi train, mô hình dùng thêm mạng Kaiko ViT-B/8 đã học sẵn để chấm ảnh; mạng này được giữ cố định.

Mỗi fold train từ đầu, gồm ba phần chạy nối tiếp trong cùng một lệnh:

| Phần | Số bước | Batch |
|---|---|---|
| `step1_base` | 5.000 | 16 |
| `step2_start` | 5.000 | 12 |
| `step3_cons` | 2.000 | 12 |

Ảnh 384 × 384, float32. Mọi thiết lập đã khóa cho cả 5 fold. Xin đừng đổi, kể cả khi thiếu bộ nhớ, vì bốn mô hình phải được so sánh công bằng.

## Máy cần có

- Mac Studio chip Apple, macOS 14 trở lên, Python 3.12 bản arm64. Máy Linux có GPU NVIDIA cũng chạy được.
- Bộ nhớ: ước tính cao nhất khoảng 80 GB ở phần đầu, chưa đo trên Mac; `kiem_tra.py` sẽ đo. Máy 256 GB đủ chạy cùng lúc cả bốn mô hình với batch gốc, không cần bật chế độ tiết kiệm bộ nhớ nào.
- Đĩa trống khoảng 150 GB cho dữ liệu 5 fold, tính cả tệp tải về (bốn gói dùng chung), cộng 10 GB cho gói này.
- Mạng Internet ở lần chạy đầu để tải trọng số Kaiko (343 MB). Sau đó chạy không cần mạng.

Trên GPU A100, mỗi fold mất 2,9 giờ. Thời gian trên Mac chưa đo; `kiem_tra.py` sẽ ước tính.

Máy Mac ít bộ nhớ (16 đến 24 GB) chỉ dùng để thử mã: làm theo [THU_TREN_MAC_IT_BO_NHO.md](THU_TREN_MAC_IT_BO_NHO.md), không theo các bước dưới đây.

## Cài đặt

Đặt bốn repo cạnh nhau trong cùng một thư mục. Mở Terminal trong thư mục `vhe-proposed`:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.lock
```

Nếu chưa có Python 3.12: `brew install python@3.12`. Mỗi lần mở Terminal mới, chạy lại `source .venv/bin/activate`.

## Kiểm tra máy

Chạy được ngay, chưa cần dữ liệu:

```bash
python kiem_tra.py --gia-lap
```

Lệnh này tải và kiểm tra trọng số Kaiko, so kết quả GPU với CPU, train thử vài bước, lưu, chạy tiếp, rồi đo cả ba phần để ước tính thời gian. Chỉ train khi thấy `KẾT LUẬN: ĐẠT`. Nếu chưa đạt, gửi lại tệp `logs/kiem_tra.json`.

Muốn biết thời gian khi chạy cả bốn mô hình, chạy lệnh này ở bốn cửa sổ cùng lúc.

## Tải dữ liệu

1. Mở Google Drive bằng tài khoản Google đã nhận chia sẻ, vào **Được chia sẻ với tôi**, mở thư mục `Virtual_HE_GI`.
2. Tải cả thư mục về máy. Google có thể tách thành nhiều tệp zip: tải hết, không cần giải nén, để nguyên trong `Downloads`.
3. Khi tải xong, chạy:

```bash
python tai_du_lieu.py
python kiem_tra.py
```

Lệnh đầu tự tìm dữ liệu trong `Downloads` hoặc trong Google Drive cài trên máy, đối chiếu với `SHA256SUMS.txt`, rồi giải nén vào `../vhe-data`. Bốn gói dùng chung thư mục này nên chỉ làm một lần, mỗi fold mất vài phút. Nếu còn thiếu, lệnh in rõ thiếu fold nào; tải thêm rồi chạy lại. Nếu để dữ liệu ở chỗ khác: `python tai_du_lieu.py --tu ĐƯỜNG_DẪN`.

Tệp tải về không bị sửa hay xóa; khi cả 5 fold đã `ĐẠT` có thể tự xóa để lấy lại đĩa. Dữ liệu chỉ có phần train và val, không có ảnh test. Xin không chia sẻ dữ liệu.

## Train

Cả 5 fold, lần lượt:

```bash
python chay_tat_ca.py
```

Hoặc chỉ một fold (0 đến 4):

```bash
python train.py --fold 0
```

Để train bốn mô hình cùng lúc, mở bốn cửa sổ Terminal, mỗi cửa sổ một gói, và chạy `python chay_tat_ca.py` trong từng cửa sổ. Bốn mô hình chia nhau một GPU nên mỗi mô hình chậm hơn khi chạy riêng.

Kết quả nằm trong `runs/fold_0` đến `runs/fold_4`. Xem tiến độ: `tail -f runs/fold_0/log.jsonl`.

## Chạy tiếp khi bị ngắt

Chạy lại đúng lệnh cũ. Fold đã xong được bỏ qua, fold dở chạy tiếp từ lần lưu gần nhất.

Chương trình lưu sau mỗi 250 bước hoặc 20 phút, tùy cái nào đến trước. Muốn dừng, nhấn `Ctrl+C` một lần và chờ dòng báo đã lưu.

Khi đang train dở, xin đừng sửa mã, cập nhật repo, đổi dữ liệu hoặc xóa tệp trong `runs`.

## Gửi kết quả về

Sau khi một fold xong:

```bash
python dong_goi_ket_qua.py --fold 0
```

Làm tương tự với fold 1, 2, 3, 4, rồi gửi các tệp trong thư mục `results`, gồm cả tệp `.sha256`. Mỗi fold có 5 mạng sinh:

- `step1_base/gen_005000.pt`
- `step2_start/gen_005000.pt`
- `step3_cons/gen_001000.pt`, `gen_001500.pt`, `gen_002000.pt`

## Lỗi thường gặp

| Thông báo | Cách xử lý |
|---|---|
| Python chạy qua Rosetta, hoặc không tìm thấy GPU | Cài Python 3.12 bản arm64, xóa `.venv`, cài lại |
| Sai phiên bản thư viện | Chạy lại `python -m pip install -r requirements.lock` |
| Không lấy được trọng số Kaiko | Kiểm tra mạng tới huggingface.co rồi chạy lại |
| Trọng số Kaiko không đúng | Xóa thư mục `weights/kaiko` rồi chạy lại |
| Phép tính không đạt | Cập nhật macOS, gửi `logs/kiem_tra.json` |
| Hết bộ nhớ GPU | Đóng ứng dụng khác hoặc chạy ít mô hình hơn cùng lúc, rồi chạy lại lệnh cũ. Không giảm batch |
| Xuất hiện NaN/Inf | Không đổi gì, gửi `log.jsonl` và `non_finite.json` trong thư mục của fold. Bản lưu tốt gần nhất vẫn còn |
| Thiết lập hoặc mã nguồn đã thay đổi | Khôi phục mã gốc của gói rồi chạy lại |
