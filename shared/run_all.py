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
        description="Prepare data and train folds 0..4 sequentially, resuming partial folds.",
        allow_abbrev=False,
    )
    ap.add_argument("--source", help="directory or archive containing downloaded data")
    ap.add_argument("--config")
    ap.add_argument("--data-dir")
    args, train_options = ap.parse_known_args(argv)
    common = [x for flag, v in (("--config", args.config), ("--data-dir", args.data_dir)) if v for x in (flag, v)]
    source = ["--source", args.source] if args.source else []
    root = Path(repo_root or Path(__file__).resolve().parent.parent)
    awake = keep_awake()
    try:
        code = run_child([sys.executable, "prepare_data.py", *common, "--skip-test", *source], root)
        if code != 0:
            print("Training skipped because data preparation failed.", file=sys.stderr)
            return code if code > 0 else 1
        for fold in range(5):
            print(f"=== FOLD {fold} ===", flush=True)
            code = run_child([sys.executable, "train.py", "--fold", str(fold), *common, *train_options], root)
            if code != 0:
                reason = "Stopped" if code == 130 else f"FAILED (exit {code})"
                print(f"{reason} on fold {fold}. Re-run python run_all.py to resume.", file=sys.stderr)
                return code if code > 0 else 1
    finally:
        if awake is not None:
            awake.terminate()
    print("ALL 5 FOLDS COMPLETED.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
