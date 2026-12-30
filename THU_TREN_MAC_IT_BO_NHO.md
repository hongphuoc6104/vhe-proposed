# Thử mã trên máy Mac ít bộ nhớ (16 đến 24 GB)

Phần này chỉ để thử mã, không phải để train thật. Muốn train thật, làm theo [README.md](README.md).

Quy tắc khi thử:

- Không sửa mã và không đổi thiết lập. Gặp lỗi thì ghi lại nguyên văn rồi chạy bước tiếp theo.
- Không chạy `kiem_tra.py`, `train.py` và `chay_tat_ca.py`. Các lệnh này cần từ 28 GB bộ nhớ GPU trở lên nên sẽ dừng với thông báo thiếu bộ nhớ.
- Không cần tải dữ liệu.
- Thử lần lượt từng repo, không chạy nhiều repo cùng lúc.

Máy cần có: chip Apple, macOS 14 trở lên, Python 3.12 bản arm64, đĩa trống khoảng 5 GB cho mỗi repo, có mạng.

Mở Terminal trong thư mục của repo rồi làm bốn bước sau.

## Bước 1. Cài đặt

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.lock
mkdir -p logs
```

## Bước 2. Ghi thông tin máy

```bash
{ git rev-parse HEAD; sw_vers; uname -m; sysctl -n machdep.cpu.brand_string hw.memsize; python -V; python -m pip list; } > logs/may.txt 2>&1
```

## Bước 3. Chạy bộ kiểm thử

```bash
python -m unittest discover -s tests -v > logs/kiem_thu.txt 2>&1
tail -n 30 logs/kiem_thu.txt
```

Đạt khi dòng cuối là `OK`. Một số kiểm thử so với mã gốc sẽ ghi `skipped`, vì mã gốc không có trong repo.

## Bước 4. So GPU của Mac với CPU

```bash
python - > logs/gpu.txt 2>&1 <<'EOF'
from pathlib import Path
from model_pkg import adapter
from shared.device import pick_device
from shared.device_ops import check_operations
from shared.kiem_tra import check_parity
device = pick_device()
print("device:", device)
differences, errors = check_operations(device)
print("operations:", differences)
print("errors:", errors)
print("model:", check_parity(adapter, device, Path("weights")))
print("XONG")
EOF
tail -n 30 logs/gpu.txt
```

Đạt khi có `device: mps`, `errors: []` và dòng cuối là `XONG`. Ở repo `vhe-proposed`, bước này tải thêm trọng số Kaiko (343 MB) và cần nhiều bộ nhớ hơn. Nếu báo thiếu bộ nhớ thì chỉ cần ghi lại.

## Kết quả cần gửi lại

Với mỗi repo, gửi ba tệp `logs/may.txt`, `logs/kiem_thu.txt`, `logs/gpu.txt`, kèm bảng sau:

| Repo | Cài đặt | Bộ kiểm thử (đạt / lỗi / bỏ qua) | GPU so với CPU | Lỗi nguyên văn |
|---|---|---|---|---|
