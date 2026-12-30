import argparse
import signal
import subprocess
import sys
from pathlib import Path

from shared.env_check import keep_awake


def run_child(command: list[str], root: Path) -> int:
    child = subprocess.Popen(command, cwd=root)
    old_int = signal.signal(signal.SIGINT, lambda *_: None)
    old_term = signal.signal(signal.SIGTERM, lambda *_: child.terminate())
    try:
        return child.wait()
    finally:
        signal.signal(signal.SIGINT, old_int)
        signal.signal(signal.SIGTERM, old_term)


def main(argv: list[str] | None = None, repo_root: Path | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Chuẩn bị dữ liệu rồi train lần lượt fold 0 đến 4: bỏ qua fold đã xong, tiếp tục fold dở. "
        "Các tùy chọn khác được chuyển cho train.py.",
        allow_abbrev=False,
    )
    ap.add_argument("--tu", help="thư mục hoặc tệp chứa dữ liệu đã tải")
    ap.add_argument("--config")
    ap.add_argument("--data-dir")
    args, train_options = ap.parse_known_args(argv)
    common = [x for flag, v in (("--config", args.config), ("--data-dir", args.data_dir)) if v for x in (flag, v)]
    source = ["--tu", args.tu] if args.tu else []
    root = Path(repo_root or Path(__file__).resolve().parent.parent)
    awake = keep_awake()
    try:
        code = run_child([sys.executable, "tai_du_lieu.py", *common, *source], root)
        if code != 0:
            print("Chưa train vì dữ liệu chưa đủ.", file=sys.stderr)
            return code if code > 0 else 1
        for fold in range(5):
            print(f"=== FOLD {fold} ===", flush=True)
            code = run_child([sys.executable, "train.py", "--fold", str(fold), *common, *train_options], root)
            if code != 0:
                reason = "Đã dừng" if code == 130 else f"DỪNG VÌ LỖI (mã {code}, xem thông báo phía trên)"
                print(f"{reason} ở fold {fold}. Chạy lại python chay_tat_ca.py để tiếp tục đúng chỗ.", file=sys.stderr)
                return code if code > 0 else 1
    finally:
        if awake is not None:
            awake.terminate()
    print("XONG CẢ 5 FOLD. Bước tiếp theo: python dong_goi_ket_qua.py --fold 0 (rồi 1, 2, 3, 4).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
