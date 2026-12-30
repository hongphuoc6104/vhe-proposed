# Nhuộm H&E ảo sinh thiết tiêu hóa: mô hình đề xuất

Gói `vhe-proposed` train mô hình đề xuất, một trong bốn mô hình của đề tài (Virtual H&E GI). Mỗi mô hình có một kho mã nguồn (repo) riêng.

## Mô hình

Mô hình đề xuất chuyển ảnh mô chưa nhuộm (ký hiệu trong dữ liệu là `tho`) thành ảnh nhuộm H&E ảo (Hematoxylin và Eosin, ký hiệu là `he`), học từ hai tập ảnh không ghép cặp (không cần chụp trùng vị trí). Trong lúc train, phần chấm ảnh dùng thêm mạng trích đặc trưng Kaiko ViT-B/8 đã học sẵn (giữ cố định trọng số, không cập nhật); nguồn và giấy phép xem [THIRD_PARTY.md](THIRD_PARTY.md).

Mỗi fold gồm ba giai đoạn tự chạy nối tiếp trong cùng một lệnh (tổng 12.000 bước; cỡ lô — batch — là số ảnh xử lý mỗi bước, xuất 5 tệp mạng sinh bản trung bình trượt `ema` làm mượt trọng số qua các bước):

| Giai đoạn | Số bước | Batch | Tốc độ học | Mốc xuất mạng sinh (`ema`) |
|---|---|---|---|---|
| `step1_base` | 5.000 | 16 | 2e-4 | bước 5.000 (1 tệp) |
| `step2_start` | 5.000 | 12 | 5e-5 | bước 5.000 (1 tệp) |
| `step3_cons` | 2.000 | 12 | 5e-5 | bước 1.000, 1.500 và 2.000 (3 tệp) |

Cả bốn mô hình trong đề tài đều train từ đầu trên cùng 5 phần dữ liệu chia theo bệnh nhân (5 fold, từ 0 đến 4), cùng bộ ảnh 384 × 384 điểm ảnh và số thực 32-bit (`float32`). Mọi thiết lập đã khóa giống nhau ở cả 5 fold để phép so sánh giữa bốn mô hình được công bằng; xin đừng sửa thiết lập hay giảm batch kể cả khi thiếu bộ nhớ.

## Máy cần có

- Máy Mac chip Apple (như Mac Studio), macOS 14.0 trở lên, Python 3.12 bản `arm64` (chạy gốc trên chip Apple, không qua trình giả lập Intel Rosetta). Máy Linux có GPU NVIDIA (CUDA) cũng chạy được.
- Bộ nhớ riêng của gói này: ở chế độ `float32` ước tính dùng cao nhất khoảng 80 GB trong giai đoạn đầu (`kiem_tra.py` yêu cầu tối thiểu 85 GB bộ nhớ GPU khả dụng và sẽ đo trực tiếp trên Mac).
- Bộ nhớ khi chạy chung: cả bốn mô hình chạy cùng lúc cần tổng cộng khoảng 170 GB bộ nhớ GPU (ước tính; macOS chỉ cấp cho GPU một phần RAM của máy). Nếu `kiem_tra.py` hoặc nhật ký `log.jsonl` cho thấy thiếu bộ nhớ, hãy đóng bớt ứng dụng khác hoặc chạy ít mô hình hơn cùng lúc, tuyệt đối không giảm batch.
- Ổ đĩa trống: dữ liệu 5 fold sau giải nén vào `../vhe-data` chiếm khoảng 95 GB (88,3 GiB, bốn gói dùng chung). Khi giải nén, `tai_du_lieu.py` yêu cầu ổ chứa `../vhe-data` còn trống ít nhất 5 lần tổng dung lượng các tệp `.tar` chưa giải nén (hoặc 6 lần một tệp `.tar` khi đọc từ `.zip`), tính theo GiB (`1 GiB = 1024³ byte`); khi train, mỗi gói cần thêm ít nhất 10 GiB trống cho `runs` và `results` (bốn gói là 40 GiB, cộng bốn thư mục `.venv`, tổng cộng nên có từ 200 GB trống trở lên trước khi tải).
- Mạng Internet: cần khi cài thư viện, tải dữ liệu, và ở lần chạy đầu của gói này để tự tải trọng số Kaiko ViT-B/8 (khoảng 343 MB từ `huggingface.co` vào `weights/kaiko`); sau đó train không cần mạng.
- Nguồn điện và cập nhật: giữ máy Mac cắm điện liên tục và tắt chế độ tự khởi động lại để cập nhật macOS trong suốt thời gian giải nén và train.
- Thời gian tham khảo: trên GPU A100, mỗi fold của gói này mất 2,9 giờ khi chạy riêng; thời gian trên Mac chưa đo, `kiem_tra.py` sẽ ước tính trực tiếp trên máy.

## Cài đặt

Cần Python 3.12 bản `arm64` cho chip Apple (tải bộ cài macOS từ `python.org` hoặc chạy `brew install python@3.12`). Mở Terminal tại một thư mục cha chung và tải cả bốn repo đặt cạnh nhau (chỉ làm một lần để dùng chung `../vhe-data`):

```bash
git clone https://github.com/hongphuoc6104/vhe-cyclegan
git clone https://github.com/hongphuoc6104/vhe-cut
git clone https://github.com/hongphuoc6104/vhe-gcgan
git clone https://github.com/hongphuoc6104/vhe-proposed
```

Mỗi gói có môi trường ảo (`.venv`, thư mục thư viện Python riêng). Bốn gói dùng chung cùng một `requirements.lock`, nên có thể tùy chọn tái sử dụng một `.venv` chung thay vì tạo bốn thư mục riêng. Vào thư mục `vhe-proposed` để tạo môi trường và cài thư viện:

```bash
cd vhe-proposed
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.lock
```

Mỗi lần mở cửa sổ Terminal mới, đều phải `cd` vào thư mục `vhe-proposed` và chạy `source .venv/bin/activate` trước khi gõ lệnh `python`.

## Kiểm tra máy

Chạy được ngay sau khi cài đặt, chưa cần tải dữ liệu:

```bash
python kiem_tra.py --gia-lap
```

Lệnh này kiểm tra thư viện, đối chiếu kết quả GPU với CPU, train thử 12 bước bằng ảnh giả lập, kiểm tra lưu và chạy tiếp, ước tính thời gian rồi ghi `logs/kiem_tra.json`. Chỉ train thật khi thấy dòng `KẾT LUẬN: ĐẠT, có thể train.` Xin gửi lại tệp `logs/kiem_tra.json` của cả bốn gói (đặt kèm tên gói) cho nhóm trước khi train thật.

## Tải dữ liệu

1. Mở Google Drive bằng tài khoản đã nhận chia sẻ, vào **Được chia sẻ với tôi**, mở thư mục `Virtual_HE_GI`.
2. Tải toàn bộ thư mục về máy (gồm `fold_0_trainval.tar` đến `fold_4_trainval.tar` và `SHA256SUMS.txt`). Nếu Google tách thành nhiều tệp `.zip` có tên bắt đầu bằng `Virtual_HE_GI`, tải hết và để nguyên trực tiếp trong `Downloads` (không cần giải nén, không đổi tên).
3. Ở một gói bất kỳ (đã bật `source .venv/bin/activate`), chạy một lần cho cả bốn gói:

```bash
python tai_du_lieu.py
```

Lệnh này tự tìm dữ liệu trong `Downloads` hoặc Google Drive cài trên máy, kiểm tra mã toàn vẹn `SHA-256` từ `SHA256SUMS.txt` rồi giải nén cả 5 fold vào `../vhe-data` (mỗi fold vài phút; nếu thiếu fold sẽ báo rõ, nếu đặt tệp ở nơi khác thì thêm `--tu ĐƯỜNG_DẪN`, nếu muốn lưu sang ổ đĩa khác thì đặt `"data_dir"` trong `config.json` theo `config.example.json`). Muốn kiểm tra thêm gói hiện tại trên dữ liệu thật của fold 0, có thể chạy `python kiem_tra.py`. Khi cả 5 fold đã báo `ĐẠT: dữ liệu fold ... đã sẵn sàng.`, có thể xóa thủ công các tệp `.zip`/`.tar` trong `Downloads` (giữ nguyên `../vhe-data`). Dữ liệu chỉ có tập train và val, không có ảnh test; xin không chia sẻ dữ liệu.

## Train

Train lần lượt cả 5 fold (lệnh sẽ kiểm tra đủ dữ liệu 5 fold trước khi bắt đầu):

```bash
python chay_tat_ca.py
```

Hoặc chỉ train một fold (0 đến 4):

```bash
python train.py --fold 0
```

Để train bốn mô hình cùng lúc, mở bốn cửa sổ Terminal; ở mỗi cửa sổ `cd` vào một gói, chạy `source .venv/bin/activate`, rồi chạy `python chay_tat_ca.py`. Bốn mô hình chia nhau cùng một GPU nên mỗi mô hình chạy chậm hơn khi chạy riêng.

Kết quả nằm trong `runs/fold_0` đến `runs/fold_4`; nhật ký ghi vào `runs/fold_k/log.jsonl` sau mỗi 50 bước (xem tiến độ fold 0 khi đã chạy: `tail -f runs/fold_0/log.jsonl`).

## Chạy tiếp khi bị ngắt

Khi bị ngắt hoặc sau khi máy khởi động lại, mở Terminal, `cd` vào thư mục `vhe-proposed`, chạy `source .venv/bin/activate`, rồi chạy lại đúng lệnh cũ (`python chay_tat_ca.py` hoặc `python train.py --fold ...`). Fold đã xong được bỏ qua, fold đang dở tự chạy tiếp từ bản lưu tạm (checkpoint) gần nhất.

Chương trình tự lưu checkpoint (`latest.pt` và bản dự phòng `latest_truoc.pt`) sau mỗi 250 bước hoặc 20 phút, tùy mốc nào đến trước.

Muốn dừng chủ động, nhấn `Ctrl+C` đúng một lần và chờ dòng báo đã lưu xong. Khi đang train dở, xin đừng sửa mã nguồn, cập nhật repo, đổi dữ liệu hoặc xóa tệp trong `runs`.

## Gửi kết quả về

Chỉ đóng gói những fold đã train xong hoàn toàn (màn hình đã báo `HOÀN TẤT: fold ...` hoặc `XONG CẢ 5 FOLD`, và trong `runs/fold_k` đã có `TRAIN_DONE.json`; nếu chạy sớm trên fold còn dở, lệnh sẽ tự báo lỗi và dừng trừ khi thêm --chua-xong):

```bash
python dong_goi_ket_qua.py --fold 0
```

Làm tương tự cho các fold đã hoàn tất khác (`1`, `2`, `3`, `4`), rồi gửi về các cặp tệp `vhe-proposed_fold<k>_ket_qua.tar.gz` và `.tar.gz.sha256` (mã kiểm tra toàn vẹn) tương ứng trong thư mục `results`. Gói kết quả không chứa ảnh bệnh nhân; xin giữ thư mục `runs` đến khi nhóm xác nhận đã nhận đủ.

Bên trong mỗi gói `.tar.gz` hoàn tất có 5 tệp mạng sinh: `step1_base/gen_005000.pt`, `step2_start/gen_005000.pt`, `step3_cons/gen_001000.pt`, `step3_cons/gen_001500.pt`, `step3_cons/gen_002000.pt`.

## Lỗi thường gặp

| Thông báo | Cách xử lý |
|---|---|
| `command not found: python` hoặc `cần 3.12.x` | `cd` vào thư mục gói và chạy `source .venv/bin/activate`; nếu tạo nhầm bản Python thì xóa `.venv` và tạo lại bằng `python3.12` |
| `Python đang chạy qua Rosetta` hoặc `Không tìm thấy GPU` | Cài Python 3.12 bản `arm64` từ `python.org` hoặc `brew install python@3.12`, xóa `.venv` rồi cài lại |
| `Sai phiên bản thư viện` | Bật `source .venv/bin/activate` rồi chạy `python -m pip install -r requirements.lock` |
| `Biến PYTORCH_ENABLE_MPS_FALLBACK đang bật` | Chạy `unset PYTORCH_ENABLE_MPS_FALLBACK` rồi chạy lại lệnh |
| `Không lấy được trọng số Kaiko ViT-B/8` | Kiểm tra mạng tới `huggingface.co` rồi chạy lại |
| `Trọng số Kaiko không đúng` | Xóa thư mục `weights/kaiko` rồi chạy lại |
| `Phép tính không đạt` hoặc `Mô hình trên mps khác CPU` | Cập nhật macOS, cài đúng `requirements.lock`, chạy lại; nếu vẫn lỗi thì gửi `logs/kiem_tra.json` |
| `THIẾU DỮ LIỆU`, `sai SHA-256` hoặc `Không đủ đĩa trống` | Để nguyên tệp tải từ `Virtual_HE_GI` (gồm `SHA256SUMS.txt`) trong `Downloads` hoặc dùng `--tu`; nếu thiếu đĩa thì dọn đĩa hoặc đổi `data_dir` trong `config.json` |
| Thiếu bộ nhớ GPU (`Bộ nhớ GPU dùng được là ...`, `out of memory`) | Đóng ứng dụng khác hoặc chạy ít mô hình hơn cùng lúc, rồi chạy lại lệnh cũ. Không giảm batch |
| `Fold ... đang được train ở một cửa sổ khác.` | Lệnh vừa gõ đã tự thoát; không đóng mù quáng cửa sổ khác. Xem tiêu đề các cửa sổ Terminal hoặc chạy `lsof runs/fold_0/.lock` (đổi `0` thành số fold) và `ps -p PID -o pid,tty,command` để biết cửa sổ (`ttys...`) đang train và để chạy tiếp |
| `DỪNG: xuất hiện NaN/Inf` | Không đổi thiết lập; bản lưu tốt gần nhất vẫn còn trong `latest.pt`. Gửi `log.jsonl` và `non_finite.json` trong `runs/fold_k` |
| `Không chạy tiếp vì dữ liệu hoặc thiết lập khác` / `Từ chối chạy tiếp` | Khôi phục đúng thiết lập và dữ liệu gốc của gói, không sửa tệp trong `runs`, rồi chạy lại |
| `Mọi checkpoint đều hỏng` | Giữ nguyên thư mục `runs` của fold đó, không xóa tệp và báo cho nhóm |
