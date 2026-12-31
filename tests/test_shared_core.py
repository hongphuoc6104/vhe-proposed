import contextlib
import hashlib
import io
import json
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
import threading
import unittest
import zipfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest import mock

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from shared.linear import SafeLinear, use_safe_linear
from shared import (
    data_pack,
    device,
    device_ops,
    find_data,
    pack_results,
    prepare_data,
    run_all,
    train_cli,
    verify_env,
)
from shared.atomic_io import (
    atomic_torch_save,
    atomic_write_bytes,
    atomic_write_json,
    parse_sha256_sidecar,
    sha256_bytes,
    sha256_file,
    verify_sha256_sidecar,
    write_sha256_sidecar,
)
from shared.config_io import fold_sha256, fold_url, resolve_dir
from shared.data_pack import (
    CROP,
    TEST_ARRAYS,
    TEST_FORMAT,
    TEST_REQUIRED_SMALL,
    encode_crop,
    npy_header,
    read_pack,
    read_test_pack,
    write_pack,
)
from shared.device_ops import worst_difference
from shared.env_check import hardware_errors, version_errors
from shared.leak_check import check_fold_bank, check_folds_public, check_test_bank, is_forbidden_test_relpath
from shared.manifest import SettingsChangedError, compute_data_hash, write_or_verify_run_manifest
from shared.pack_results import bundle_fold_results
from shared.synthetic_data import make_bank, make_test_bank

CPU = torch.device("cpu")
torch.set_num_threads(2)


def _make_fake_crop(seed_val: int, crop: int = 32) -> np.ndarray:
    rng = np.random.default_rng(seed_val)
    return rng.integers(0, 256, size=(crop, crop, 3), dtype=np.uint8)


def _make_md5(label: str) -> str:
    return hashlib.md5(label.encode("utf-8")).hexdigest()


def _create_synthetic_bank(
    bank_dir: Path,
    folds_data: dict,
    fold: int = 0,
    crop: int = 32,
) -> dict[str, Path]:
    fold_entry = [f for f in folds_data["folds"] if f["fold"] == fold][0]
    train_pids = sorted(fold_entry["train"])
    val_pids = sorted(fold_entry["val"])
    full_dir = bank_dir / "10X_full"
    full_dir.mkdir(parents=True, exist_ok=True)
    p10 = folds_data["patients_10x"]
    train_tho_pid = next(p for p in train_pids if p10[str(p)]["tho_unique_frames"] > 0)
    train_he_pid = next(p for p in train_pids if p10[str(p)]["he_unique_frames"] > 0)
    val_tho_pid = val_pids[0]
    val_he_pid = val_pids[1]

    specs = [
        ("train", "tho", train_tho_pid, 100),
        ("train", "he", train_he_pid, 200),
        ("val", "tho", val_tho_pid, 300),
        ("val", "he", val_he_pid, 400),
    ]
    paths: dict[str, Path] = {}
    for sp, dom, pid, seed_base in specs:
        crops = np.stack([_make_fake_crop(seed_base, crop), _make_fake_crop(seed_base + 1, crop)], axis=0)
        npy_p = full_dir / f"{sp}_{dom}.npy"
        np.save(str(npy_p), crops)
        write_sha256_sidecar(npy_p)
        recs = []
        for idx in range(crops.shape[0]):
            cbytes = np.ascontiguousarray(crops[idx]).tobytes()
            recs.append(
                {
                    "patient_id": int(pid),
                    "image_md5": _make_md5(f"{sp}_{dom}_{idx}"),
                    "crop_sha256": sha256_bytes(cbytes),
                }
            )
        rec_p = full_dir / f"{sp}_{dom}_records.json"
        atomic_write_json(rec_p, recs)
        write_sha256_sidecar(rec_p)
        paths[f"{sp}_{dom}_npy"] = npy_p
        paths[f"{sp}_{dom}_rec"] = rec_p

    for sp in ("train", "val"):
        meta_p = full_dir / f"{sp}_meta.json"
        atomic_write_json(meta_p, {"split": sp, "he_blur_drop_pct": 10.0, "crop": crop})
        write_sha256_sidecar(meta_p)
        paths[f"{sp}_meta"] = meta_p
    return paths


def _write_test_pack(bank_dir: Path, fold: int, out_tar: Path) -> None:
    prefix = f"fold_{int(fold)}_test/"
    index = {"format": TEST_FORMAT, "project": "Virtual H&E GI", "fold": int(fold), "crop": CROP, "arrays": {}, "files": {}}
    members: list[tuple[str, bytes]] = []
    for rel in TEST_REQUIRED_SMALL:
        raw = (bank_dir / rel).read_bytes()
        index["files"][rel] = sha256_bytes(raw)
        members.append((rel, raw))
    for name in TEST_ARRAYS:
        arr = np.load(str(bank_dir / "10X_test" / f"{name}.npy"))
        digest = hashlib.sha256(npy_header(arr.shape[0]))
        blobs = []
        for i in range(arr.shape[0]):
            crop = np.ascontiguousarray(arr[i])
            digest.update(crop.tobytes())
            blobs.append(encode_crop(crop))
        index["arrays"][name] = {"n": int(arr.shape[0]), "sizes": [len(b) for b in blobs], "npy_sha256": digest.hexdigest()}
        members.append((f"10X_test/{name}.webps", b"".join(blobs)))
    pack_bytes = json.dumps(index, separators=(",", ":")).encode("utf-8")
    with tarfile.open(str(out_tar), "w", format=tarfile.USTAR_FORMAT) as tf:
        for rel, data in [("pack.json", pack_bytes), *members]:
            info = tarfile.TarInfo(prefix + rel)
            info.size = len(data)
            info.mode = 0o644
            tf.addfile(info, io.BytesIO(data))


class _RangeServerState:
    def __init__(self, payload: bytes, drop_first_request_at: int | None = None):
        self.payload = payload
        self.drop_first_request_at = drop_first_request_at
        self.request_count = 0
        self.seen_ranges: list[str] = []


def _start_range_server(state: _RangeServerState):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            return

        def do_GET(self):
            state.request_count += 1
            rng_hdr = self.headers.get("Range")
            total = len(state.payload)
            if rng_hdr and rng_hdr.startswith("bytes="):
                state.seen_ranges.append(rng_hdr)
                spec = rng_hdr[len("bytes="):].split("-", 1)
                start = int(spec[0]) if spec[0] else 0
                end = int(spec[1]) if len(spec) > 1 and spec[1] else total - 1
                end = min(end, total - 1)
                if start >= total:
                    self.send_response(416)
                    self.send_header("Content-Range", f"bytes */{total}")
                    self.end_headers()
                    return
                body = state.payload[start:end + 1]
                self.send_response(206)
                self.send_header("Content-Range", f"bytes {start}-{end}/{total}")
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Accept-Ranges", "bytes")
                self.end_headers()
                self.wfile.write(body)
                return

            if state.drop_first_request_at is not None and state.request_count == 1:
                cut = state.drop_first_request_at
                self.send_response(200)
                self.send_header("Content-Length", str(total))
                self.send_header("Accept-Ranges", "bytes")
                self.end_headers()
                self.wfile.write(state.payload[:cut])
                self.wfile.flush()
                return

            self.send_response(200)
            self.send_header("Content-Length", str(total))
            self.send_header("Accept-Ranges", "bytes")
            self.end_headers()
            self.wfile.write(state.payload)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, f"http://127.0.0.1:{port}", thread


class _FakeAdapter:
    total = 20

    def __init__(self, broken_resume=False):
        self.broken_resume = broken_resume

    def get_model_spec(self):
        return {
            "package_name": "vhe-fake",
            "model_family": "fake_family",
            "precision": "float32",
            "min_vram_gb_default": 24.0,
            "min_disk_gb": 1.0,
        }

    def get_protocol_config(self, fold, grad_ckpt=0):
        return {"fold": fold, "seed": 2026 + fold, "crop": 384, "lr": 1e-3, "batch_size": 4}

    def preflight_check(self, **kwargs):
        return {"ok": True, "messages": []}

    def run_training(self, fold, data_dir, run_dir, weights_dir, device_str="auto", stop_after_steps=0):
        data = np.load(Path(data_dir) / "10X_full" / "train_tho.npy", mmap_mode="r")
        device.seed_all(2026 + fold, CPU)
        net = torch.nn.Linear(3, 3)
        opt = torch.optim.Adam(net.parameters(), lr=1e-3)
        latest = Path(run_dir) / "latest.pt"
        step = 0
        if latest.is_file():
            state = torch.load(latest, weights_only=False)
            net.load_state_dict(state["net"])
            step = state["step"]
            if not self.broken_resume:
                opt.load_state_dict(state["opt"])
                device.set_rng_state(state["rng"], CPU)
        end = stop_after_steps or self.total
        for step in range(step + 1, end + 1):
            crop = data[int(torch.randint(len(data), (1,)))]
            x = torch.from_numpy(crop[::48, ::48].reshape(-1, 3) / 255.0).float()
            loss = net(x).square().mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        state = {"step": step, "net": net.state_dict(), "opt": opt.state_dict(), "rng": device.rng_state(CPU)}
        atomic_torch_save(latest, state)
        (Path(run_dir) / "gen_000010.pt").write_bytes(b"weights")
        return {
            "final_step": step,
            "total_steps": self.total,
            "sec_per_step": 0.01,
            "peak_vram_gb": 0.1,
            "milestone_files": ["gen_000010.pt"],
            "last_losses": {"g": float(loss)},
            "completed": step >= self.total,
        }

    def list_return_artifacts(self, run_dir, include_latest=False):
        names = ["gen_000010.pt", "config.json", "data/secret.npy", "test_tho.npy"]
        return [run_dir / n for n in names + (["latest.pt"] if include_latest else [])]


GOOD_ENV = {
    "machine": {
        "system": "Darwin", "macos": "15.0", "chip": "Apple", "device": "mps", "gpu_name": "Apple", "python": "3.12.1",
        "ram_gb": 256, "available_ram_gb": 200, "gpu_memory_gb": 190, "free_disk_gb": 500, "torch": "2.14.1",
    },
    "packages": {},
    "version_errors": [],
    "hardware_errors": [],
}


class _DriveServer(BaseHTTPRequestHandler):
    payload = b""

    def log_message(self, format, *args):
        return

    def do_GET(self):
        page = b'''<html><form id="download-form" action="/download" method="get">
<input type="hidden" name="id" value="x"><input type="hidden" name="uuid" value="u1"></form></html>'''
        body = self.payload if "uuid=u1" in self.path else page
        self.send_response(200)
        self.send_header("Content-Type", "application/octet-stream" if body is self.payload else "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


@contextlib.contextmanager
def _serve(state):
    server, url, _ = _start_range_server(state)
    try:
        yield url
    finally:
        server.shutdown()
        server.server_close()


@contextlib.contextmanager
def _quiet():
    with contextlib.redirect_stdout(io.StringIO()) as out, contextlib.redirect_stderr(out):
        yield out


class TestSharedCore(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        ok, errs, cls.folds_data = check_folds_public(REPO_ROOT / "folds_public.json")
        assert ok, errs
        cls.packs = Path(tempfile.mkdtemp())
        cls.addClassCleanup(shutil.rmtree, cls.packs, ignore_errors=True)

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        self.downloads = self.tmp / "home" / "Downloads"
        self.downloads.mkdir(parents=True)
        home = mock.patch.dict(os.environ, {"HOME": str(self.tmp / "home")})
        home.start()
        self.addCleanup(home.stop)

    def test_folds_public_schema_and_anonymization(self):
        ok, errs, data = check_folds_public(REPO_ROOT / "folds_public.json")
        self.assertTrue(ok, errs)
        self.assertIsNotNone(data)
        self.assertNotIn("manifest_path", data)
        self.assertEqual(data["patient_id_format"], "neutral_int_1_to_43")
        self.assertEqual(data["n_patients"], 43)
        self.assertEqual(data["n_folds"], 5)
        self.assertEqual(set(data["patients_10x"].keys()), {str(i) for i in range(1, 44)})
        test_union = set()
        for f in data["folds"]:
            self.assertEqual(f["train_seed"], 2026 + f["fold"])
            tr, va, te = set(f["train"]), set(f["val"]), set(f["test"])
            self.assertEqual(len(va), 5)
            self.assertFalse(tr & va)
            self.assertFalse(tr & te)
            self.assertFalse(va & te)
            self.assertEqual(tr | va | te, set(range(1, 44)))
            self.assertFalse(test_union & te)
            test_union.update(te)
        self.assertEqual(test_union, set(range(1, 44)))

    def test_atomic_io_and_sidecar(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "sample.bin"
            atomic_write_bytes(p, b"abc123")
            sc = write_sha256_sidecar(p)
            self.assertEqual(parse_sha256_sidecar(sc), sha256_bytes(b"abc123"))
            ok, _ = verify_sha256_sidecar(p)
            self.assertTrue(ok)
            p.write_bytes(b"tampered")
            ok2, msg2 = verify_sha256_sidecar(p)
            self.assertFalse(ok2)
            self.assertIn("SHA-256", msg2)

    def test_config(self):
        with self.assertRaises(ValueError):
            fold_url({"fold_urls": {"0": "REPLACE_WITH_LINK"}}, 0)
        with self.assertRaises(ValueError):
            fold_url({"fold_urls": {"0": "http://example.com/a"}}, 0)
        with self.assertRaises(ValueError):
            fold_sha256({"fold_sha256": {"0": "abc"}}, 0)
        shared = {resolve_dir("data_dir", None, {}, self.tmp / name) for name in ("vhe-cut", "vhe-gcgan")}
        self.assertEqual(shared, {(self.tmp / "vhe-data").resolve()})

    def test_drive_links(self):
        file_id = "A" * 33
        for url in (
            f"https://drive.google.com/file/d/{file_id}/view?usp=sharing",
            f"https://drive.google.com/open?id={file_id}",
            f"https://drive.google.com/uc?export=download&id={file_id}",
        ):
            self.assertIn(f"id={file_id}", prepare_data.direct_url(url))
        with self.assertRaises(RuntimeError):
            prepare_data.direct_url(f"https://drive.google.com/drive/folders/{file_id}")
        self.assertEqual(prepare_data.direct_url("https://example.com/a.tar"), "https://example.com/a.tar")

    def test_drive_confirmation_page(self):
        _DriveServer.payload = os.urandom(5000)
        server = ThreadingHTTPServer(("127.0.0.1", 0), _DriveServer)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        try:
            part = self.tmp / "a.part"
            prepare_data.download(f"http://127.0.0.1:{server.server_address[1]}/start", part, 10, 2)
            self.assertEqual(part.read_bytes(), _DriveServer.payload)
        finally:
            server.shutdown()
            server.server_close()

    def _pack(self, fold=0):
        bank = self.packs / f"bank_{fold}"
        name = f"fold_{fold}_trainval.tar"
        if not (self.packs / name).is_file():
            make_bank(bank, self.folds_data, fold, counts={"train": 30, "val": 5})
            write_pack(bank, fold, self.packs / name)
        out = self.tmp / "packs" / name
        out.parent.mkdir(exist_ok=True)
        shutil.copy(self.packs / name, out)
        return bank, out

    def _test_pack(self, fold=0):
        bank = self.packs / f"test_bank_{fold}"
        name = f"fold_{fold}_test.tar"
        if not (self.packs / name).is_file():
            count = len(self.folds_data["folds"][fold]["test"])
            make_test_bank(bank, self.folds_data, fold, count=count)
            _write_test_pack(bank, fold, self.packs / name)
        out = self.tmp / "packs" / name
        out.parent.mkdir(exist_ok=True)
        shutil.copy(self.packs / name, out)
        return bank, out

    def _sums(self, *tars):
        return "".join(f"{sha256_file(t)}  {t.name}\n" for t in tars)

    def _prepare(self, *args):
        with _quiet() as out:
            code = prepare_data.main(["--data-dir", str(self.tmp / "vhe-data"), *map(str, args)], repo_root=REPO_ROOT)
        return code, out.getvalue()

    def _snapshot(self, folder):
        return {p.relative_to(folder): sha256_file(p) for p in folder.rglob("*") if p.is_file()}

    def test_downloaded_tars(self):
        _, tar0 = self._pack(0)
        _, tar1 = self._pack(1)
        folder = self.downloads / "Virtual_HE_GI"
        folder.mkdir()
        shutil.copy(tar0, folder / tar0.name)
        shutil.copy(tar1, self.downloads / "fold_1_trainval (1).tar")
        (folder / "SHA256SUMS.txt").write_text(self._sums(tar0, tar1), encoding="utf-8")
        (self.downloads / "fold_2_trainval.tar.crdownload").write_bytes(b"x")
        before = self._snapshot(self.downloads)
        code, out = self._prepare()
        self.assertEqual(code, 1)
        self.assertIn("fold 2, 3, 4", out)
        self.assertIn("Google", out)
        self.assertIn("fold_2_trainval.tar.crdownload", out)
        for fold in (0, 1):
            self.assertTrue(prepare_data.fold_ready(self.tmp / "vhe-data" / f"fold_{fold}", fold))
        self.assertEqual(self._snapshot(self.downloads), before)
        self.assertEqual(self._prepare("--fold", 0)[0], 0)

    def test_split_zips(self):
        tars = [self._pack(fold)[1] for fold in range(2)]
        for number, tar in enumerate(tars, 1):
            with zipfile.ZipFile(self.downloads / f"Virtual_HE_GI-20261230T1-3-00{number}.zip", "w") as zf:
                zf.write(tar, f"Virtual_HE_GI/{tar.name}")
                zf.writestr("Virtual_HE_GI/../../evil.txt", "x")
                if number == 2:
                    zf.writestr("Virtual_HE_GI/SHA256SUMS.txt", self._sums(*tars))
        (self.downloads / "Virtual_HE_GI-20261230T1-3-003.zip").write_bytes(b"PK broken")
        before = self._snapshot(self.downloads)
        code, out = self._prepare()
        self.assertEqual(code, 1)
        self.assertIn("fold 2, 3, 4", out)
        self.assertIn("003.zip", out)
        names = sorted(p.name for p in (self.tmp / "vhe-data").iterdir() if not p.name.endswith(".lock"))
        self.assertEqual(names, ["fold_0", "fold_1"])
        self.assertEqual(self._snapshot(self.downloads), before)
        self.assertEqual(list(self.tmp.rglob("evil.txt")), [])

    def test_wrong_hash_and_missing_list(self):
        _, tar = self._pack()
        code, out = self._prepare("--fold", 0, "--source", tar)
        self.assertEqual(code, 1)
        self.assertIn("SHA256SUMS.txt", out)
        (tar.parent / "SHA256SUMS.txt").write_text(f"{'0' * 64}  {tar.name}\n", encoding="utf-8")
        code, out = self._prepare("--fold", 0, "--source", tar.parent)
        self.assertEqual(code, 1)
        self.assertIn("SHA-256 mismatch", out)
        self.assertTrue(tar.is_file())
        self.assertFalse((self.tmp / "vhe-data" / "fold_0").exists())
        (tar.parent / "SHA256SUMS.txt").write_text(self._sums(tar), encoding="utf-8")
        self.assertEqual(self._prepare("--fold", 0, "--source", tar)[0], 0)

    def test_google_drive_folder_with_shortcut(self):
        _, tar = self._pack()
        drive = self.tmp / "home" / "Library" / "CloudStorage" / "GoogleDrive-x"
        target = drive / ".shortcut-targets-by-id" / "abc" / "Virtual_HE_GI"
        target.mkdir(parents=True)
        shutil.copy(tar, target)
        (target / "SHA256SUMS.txt").write_text(self._sums(tar), encoding="utf-8")
        (drive / "My Drive").mkdir()
        (drive / "My Drive" / "Virtual_HE_GI").symlink_to(target)
        (target / "loop").symlink_to(drive)
        self.assertEqual(self._prepare("--fold", 0)[0], 0)
        self.assertEqual(len(find_data.find_archives(self.tmp / "vhe-data").sources), 1)

    def test_four_packages_import_once(self):
        _, tar = self._pack()
        shutil.copy(tar, self.downloads)
        (self.downloads / "SHA256SUMS.txt").write_text(self._sums(tar), encoding="utf-8")
        code = "import sys; from shared.prepare_data import main; sys.exit(main(sys.argv[1:]))"
        command = [sys.executable, "-c", code, "--fold", "0", "--data-dir", str(self.tmp / "vhe-data")]
        jobs = [subprocess.Popen(command, cwd=REPO_ROOT, stdout=subprocess.PIPE, text=True) for _ in range(4)]
        outputs = [job.communicate()[0] for job in jobs]
        self.assertEqual([job.returncode for job in jobs], [0] * 4)
        self.assertEqual(sum("unpack train_tho" in out for out in outputs), 1)

    def test_pack_is_lossless_and_refuses_damage(self):
        bank, tar = self._pack()
        files = read_pack(tar, 0, self.tmp / "out")
        for rel, digest in files.items():
            self.assertEqual(digest, sha256_file(bank / rel))
        with self.assertRaises(ValueError):
            read_pack(tar, 1, self.tmp / "wrong_fold")
        for member, kind in (
            ("fold_0/../evil", tarfile.REGTYPE),
            ("fold_0/10X_full/a", tarfile.SYMTYPE),
            ("fold_0/10X_test/test_he.npy", tarfile.REGTYPE),
        ):
            bad = self.tmp / "bad.tar"
            shutil.copy(tar, bad)
            with tarfile.open(bad, "a") as tf:
                info = tarfile.TarInfo(member)
                info.type = kind
                tf.addfile(info)
            with self.assertRaises(ValueError):
                read_pack(bad, 0, self.tmp / "refused")
        data = bytearray(tar.read_bytes())
        data[len(data) // 2] ^= 255
        (self.tmp / "flip.tar").write_bytes(data)
        with self.assertRaises((ValueError, OSError)):
            read_pack(self.tmp / "flip.tar", 0, self.tmp / "flip")

    def test_test_pack_round_trip_and_prepare(self):
        _, tv_tar = self._pack(0)
        te_bank, te_tar = self._test_pack(0)
        out_dir = self.tmp / "test_out"
        files = read_test_pack(te_tar, 0, out_dir)
        self.assertEqual(set(files), {*TEST_REQUIRED_SMALL, "10X_test/test_tho.npy", "10X_test/test_he.npy"})
        for rel, digest in files.items():
            self.assertEqual(digest, sha256_file(te_bank / rel))
            ok, _ = verify_sha256_sidecar(out_dir / rel)
            self.assertTrue(ok)
        self.assertGreater(data_pack.unpacked_test_bytes(te_tar, 0), 0)
        with self.assertRaises(ValueError):
            read_test_pack(te_tar, 1, self.tmp / "wrong_test_fold")

        bad_tar = self.tmp / "bad_test.tar"
        shutil.copy(te_tar, bad_tar)
        with tarfile.open(bad_tar, "a") as tf:
            info = tarfile.TarInfo("fold_0_test/10X_test/test_patient_hashes.json")
            info.size = 2
            tf.addfile(info, io.BytesIO(b"{}"))
        with self.assertRaises(ValueError):
            read_test_pack(bad_tar, 0, self.tmp / "bad_test_out")

        bad_crop_bank = self.tmp / "bad_crop_bank"
        make_test_bank(bad_crop_bank, self.folds_data, 0, count=2)
        recs = json.loads((bad_crop_bank / "10X_test" / "test_tho_records.json").read_text(encoding="utf-8"))
        recs[0]["crop_sha256"] = "0" * 64
        atomic_write_json(bad_crop_bank / "10X_test" / "test_tho_records.json", recs)
        bad_crop_tar = self.tmp / "bad_crop_test.tar"
        _write_test_pack(bad_crop_bank, 0, bad_crop_tar)
        with self.assertRaises(ValueError):
            read_test_pack(bad_crop_tar, 0, self.tmp / "bad_crop_out")

        folder = self.downloads / "Virtual_HE_GI"
        folder.mkdir()
        shutil.copy(tv_tar, folder / tv_tar.name)
        shutil.copy(te_tar, folder / te_tar.name)
        (folder / "SHA256SUMS.txt").write_text(self._sums(tv_tar, te_tar), encoding="utf-8")

        found = find_data.find_archives(self.tmp / "vhe-data")
        self.assertEqual(sorted((s.kind, s.fold) for s in found.sources), [("test", 0), ("trainval", 0)])

        code, out = self._prepare("--fold", 0, "--skip-test")
        self.assertEqual(code, 0, out)
        self.assertIn("READY: fold 0 (trainval)", out)
        fold_dir = self.tmp / "vhe-data" / "fold_0"
        self.assertTrue(prepare_data.fold_ready(fold_dir, 0))
        self.assertFalse(prepare_data.test_fold_ready(fold_dir, 0))
        ready = json.loads((fold_dir / "fold_0_ready.json").read_text(encoding="utf-8"))
        self.assertTrue(all(rel.startswith("10X_full/") for rel in ready["files"]))
        before_hash = compute_data_hash(fold_dir, 0)

        code, out = self._prepare("--fold", 0)
        self.assertEqual(code, 0, out)
        self.assertIn("READY: fold 0 (trainval + test)", out)
        self.assertTrue(prepare_data.fold_ready(fold_dir, 0))
        self.assertTrue(prepare_data.test_fold_ready(fold_dir, 0))
        self.assertEqual(compute_data_hash(fold_dir, 0), before_hash)
        test_ready = json.loads((fold_dir / "fold_0_test_ready.json").read_text(encoding="utf-8"))
        self.assertTrue(all(rel.startswith("10X_test/") for rel in test_ready["files"]))

        (folder / te_tar.name).unlink()
        _, tv1 = self._pack(1)
        shutil.copy(tv1, folder / tv1.name)
        (folder / "SHA256SUMS.txt").write_text(self._sums(tv_tar, tv1), encoding="utf-8")
        code, out = self._prepare("--fold", 1)
        self.assertEqual(code, 0, out)
        self.assertIn("READY: fold 1 (trainval)", out)

    def test_prepare_fold_resumes_and_is_shared(self):
        _, tar = self._pack()
        payload = tar.read_bytes()
        state = _RangeServerState(payload, drop_first_request_at=len(payload) // 2)
        data_dir = self.tmp / "vhe-data"
        with _serve(state) as url, _quiet():
            cfg = {"fold_urls": {"0": f"{url}/f"}, "fold_sha256": {"0": sha256_file(tar)}}
            errors = []

            def work():
                try:
                    prepare_data.prepare_fold(0, cfg, data_dir, REPO_ROOT)
                except Exception as exc:
                    errors.append(exc)

            threads = [threading.Thread(target=work) for _ in range(4)]
            [t.start() for t in threads]
            [t.join() for t in threads]
        self.assertEqual(errors, [])
        self.assertEqual(state.request_count, 2)
        self.assertTrue(state.seen_ranges[0].startswith("bytes="))
        self.assertTrue(prepare_data.fold_ready(data_dir / "fold_0", 0))
        self.assertEqual(sorted(p.name for p in data_dir.iterdir()), [".fold_0.lock", "fold_0"])
        self.assertEqual(prepare_data.prepare_fold(0, {}, data_dir, REPO_ROOT), data_dir / "fold_0")

    def test_wrong_archive_is_refused(self):
        with _serve(_RangeServerState(b"not an archive")) as url, _quiet():
            cfg = {"fold_urls": {"0": url}, "fold_sha256": {"0": "0" * 64}}
            with self.assertRaises(RuntimeError):
                prepare_data.prepare_fold(0, cfg, self.tmp / "d", REPO_ROOT)
        self.assertFalse((self.tmp / "d" / ".fold_0.tar.part").exists())
        self.assertFalse((self.tmp / "d" / "fold_0").exists())

    def test_manifest(self):
        base = {
            "fold": 0, "seed": 2026, "model_family": "demo", "data_sha256": "1", "code_sha256": "2",
            "protocol_settings": {"lr": 2e-4, "batch_size": 4},
        }
        run = self.tmp / "run"
        self.assertTrue(write_or_verify_run_manifest(run, base)[1])
        self.assertFalse(write_or_verify_run_manifest(run, base)[1])
        for change in ({"data_sha256": "9"}, {"seed": 2027}, {"code_sha256": "3"}, {"protocol_settings": {"lr": 1e-4, "batch_size": 4}}):
            with self.assertRaises(SettingsChangedError):
                write_or_verify_run_manifest(run, {**base, **change})
        self.assertEqual(write_or_verify_run_manifest(run, {**base, "code_sha256": "3"}, finished=True)[0]["code_sha256"], "2")
        saved, _ = write_or_verify_run_manifest(run, {**base, "environment": {"macos": "26.1"}})
        self.assertEqual(len(saved["sessions"]), 2)

    def test_environment_rules(self):
        spec = {"min_vram_gb_default": 34, "min_disk_gb": 10}
        mac = {"system": "Darwin", "arch": "arm64", "macos": "15.1", "device": "mps", "gpu_memory_gb": 190, "free_disk_gb": 500}
        with mock.patch.dict(os.environ, {"PYTORCH_ENABLE_MPS_FALLBACK": "0"}):
            self.assertEqual(hardware_errors(mac, spec, "14.0"), [])
            for change in ({"arch": "x86_64"}, {"macos": "13.6"}, {"device": "cpu"}, {"gpu_memory_gb": 20}, {"free_disk_gb": 1}):
                self.assertEqual(len(hardware_errors({**mac, **change}, spec, "14.0")), 1, change)
        with mock.patch.dict(os.environ, {"PYTORCH_ENABLE_MPS_FALLBACK": "1"}):
            self.assertEqual(len(hardware_errors(mac, spec, "14.0")), 1)
        env = {"python": "3.12", "packages": {"torch": "2.14.1"}}
        self.assertEqual(version_errors(env, "3.12.9", {"torch": "2.14.1+cu130"}), [])
        self.assertEqual(len(version_errors(env, "3.13.0", {"torch": None})), 2)

    def test_lock_matches_env_spec(self):
        env = json.loads((REPO_ROOT / "env_spec.json").read_text(encoding="utf-8"))
        lines = (REPO_ROOT / "requirements.lock").read_text(encoding="utf-8").splitlines()
        self.assertTrue(all("==" in line for line in lines))
        pinned = dict(line.split(" ")[0].lower().split("==") for line in lines)
        for name, version in env["packages"].items():
            self.assertEqual(pinned[name.lower()], version)

    def test_nan_is_never_hidden(self):
        good, bad = torch.ones(3), torch.full((3,), float("nan"))
        self.assertTrue(np.isnan(worst_difference([good, bad, good], [good, good, good])))
        self.assertEqual(len(device_ops.check_operations(CPU, {"bad_op": (lambda x: x * float("nan"), ())})[1]), 1)

    def test_safe_linear_equals_linear(self):
        plain = torch.nn.Linear(16, 32)
        safe = use_safe_linear(torch.nn.Sequential(torch.nn.Linear(16, 32)))
        safe[0].load_state_dict(plain.state_dict())
        x = torch.randn(4, 16)
        self.assertIsInstance(safe[0], SafeLinear)
        self.assertTrue(torch.allclose(safe(x), plain(x), atol=1e-6))

    def test_operations_accept_rounding_and_refuse_faults(self):
        operations = {**device_ops.OPERATIONS, **device_ops.UNUSED_OPERATIONS}
        self.assertEqual(device_ops.check_operations(CPU, operations)[1], [])
        exact = {name: device_ops._run(operation, CPU) for name, operation in operations.items()}
        plain, generator = device_ops._random, torch.Generator().manual_seed(4)

        def rounded(seed, *shape):
            value = plain(seed, *shape)
            return value if seed == 3 else value * (1 + 1e-6 * torch.randn(shape, generator=generator))

        with mock.patch.object(device_ops, "_random", rounded):
            for name, value in exact.items():
                self.assertGreater(min(float(gradient.norm()) for gradient in value[1:]), 1e-3, name)
                self.assertLess(worst_difference(device_ops._run(operations[name], CPU), value), 1e-4, name)

        conv = torch.nn.functional.conv2d
        cases = {
            "weight gradient": lambda x, w, **k: conv(x, 2 * w.detach() - w, **k),
            "scale": lambda x, w, **k: conv(x, w, **k) * 1.01,
        }
        for label, wrong in cases.items():
            with self.subTest(label), mock.patch.object(torch.nn.functional, "conv2d", wrong):
                got = device_ops._run(operations["conv2d"], CPU)
                self.assertGreater(worst_difference(got, exact["conv2d"]), device_ops.FLOAT32_LIMIT)

    def test_parity_limits(self):
        nan = float("nan")
        cases = [
            ([1.003, 1.003, 1.003], True),
            ([1.02, 1.0, 1.0], True),
            ([1.0, 1.0, 5.0], True),
            ([1.2, 1.2, 1.2], False),
            ([1.0, 1.3, 1.0], False),
            ([1.0, 1.0, nan], False),
        ]
        norms = torch.tensor([100.0, 2.0, 1e-7])
        for factors, accepted in cases:
            results = {"cpu": {"norms": norms, "loss": torch.tensor(2.0)}}
            results["mps"] = {**results["cpu"], "norms": norms * torch.tensor(factors)}
            adapter = mock.Mock(parity_tensors=lambda where, _: results[where.type])
            with self.subTest(factors), _quiet(), contextlib.nullcontext() if accepted else self.assertRaises(RuntimeError):
                verify_env.check_parity(adapter, torch.device("mps"), self.tmp)
        for broken in (nan, float("inf")):
            both = {"loss": torch.tensor(broken)}
            with _quiet(), self.assertRaises(RuntimeError):
                verify_env.check_parity(mock.Mock(parity_tensors=lambda *_: both), torch.device("mps"), self.tmp)

    def test_rng_state(self):
        device.seed_all(5, CPU)
        state = device.rng_state(CPU)
        first = (torch.rand(3).tolist(), np.random.rand())
        device.set_rng_state(state, CPU)
        self.assertEqual(first, (torch.rand(3).tolist(), np.random.rand()))
        with self.assertRaises(RuntimeError):
            device.set_rng_state({**state, "device_type": "mps"}, CPU)

    def _train(self, *extra, adapter=None):
        dirs = ["--data-dir", str(self.tmp / "vhe-data"), "--runs-dir", str(self.tmp / "runs"), "--weights-dir", str(self.tmp / "w")]
        with _quiet() as out, mock.patch.object(train_cli, "check_environment", return_value=GOOD_ENV):
            code = train_cli.main(["--fold", "0", *dirs, *extra], adapter=adapter or _FakeAdapter(), repo_root=REPO_ROOT)
        return code, out.getvalue()

    def test_train_once_then_skip(self):
        _, tar = self._pack()
        fold_dir = self.tmp / "vhe-data" / "fold_0"
        files = read_pack(tar, 0, fold_dir)
        atomic_write_json(
            fold_dir / "fold_0_ready.json",
            {"files": files, "sizes": {rel: (fold_dir / rel).stat().st_size for rel in files}},
        )
        for flag in ("--lr", "--batch-size", "--steps", "--settings-override"):
            self.assertEqual(self._train(flag, "1")[0], 2)
        code, out = self._train()
        self.assertEqual(code, 0, out)
        done = json.loads((self.tmp / "runs" / "fold_0" / "TRAIN_DONE.json").read_text(encoding="utf-8"))
        self.assertEqual(done["final_step"], 20)
        adapter = _FakeAdapter()
        adapter.run_training = mock.Mock(side_effect=AssertionError)
        self.assertEqual(self._train(adapter=adapter)[0], 0)
        with mock.patch.object(train_cli, "compute_code_hash", return_value="new"):
            self.assertEqual(self._train(adapter=adapter)[0], 0)
            (self.tmp / "runs" / "fold_0" / "TRAIN_DONE.json").rename(self.tmp / "done.json")
            code, out = self._train(adapter=adapter)
            self.assertEqual(code, 1)
            self.assertIn("source code changed", out)
        (self.tmp / "done.json").rename(self.tmp / "runs" / "fold_0" / "TRAIN_DONE.json")
        (self.tmp / "runs" / "fold_0" / "TRAIN_DONE.json").unlink()
        for error, code in ((KeyboardInterrupt(), 130), (FloatingPointError("NaN"), 1)):
            adapter.run_training = mock.Mock(side_effect=error)
            self.assertEqual(self._train(adapter=adapter)[0], code)

    def test_run_all_stops_and_continues(self):
        (self.tmp / "train.py").write_text(
            "import pathlib, sys\n"
            "fold = sys.argv[sys.argv.index('--fold') + 1]\n"
            "with open('order.txt', 'a') as f:\n"
            "    f.write(fold)\n"
            "sys.exit(7 if fold == '2' and pathlib.Path('fail').exists() else 0)\n",
            encoding="utf-8",
        )
        (self.tmp / "prepare_data.py").write_text(
            "import pathlib, sys\n"
            "assert '--skip-test' in sys.argv\n"
            "sys.exit(int(pathlib.Path('no_data').exists()))\n",
            encoding="utf-8",
        )
        (self.tmp / "no_data").touch()
        (self.tmp / "fail").touch()
        with _quiet():
            self.assertEqual(run_all.main([], repo_root=self.tmp), 1)
            self.assertFalse((self.tmp / "order.txt").exists())
            (self.tmp / "no_data").unlink()
            self.assertEqual(run_all.main([], repo_root=self.tmp), 7)
            (self.tmp / "fail").unlink()
            self.assertEqual(run_all.main([], repo_root=self.tmp), 0)
        self.assertEqual((self.tmp / "order.txt").read_text(), "01201234")

    def test_verify_env_command(self):
        root = self.tmp / "vhe-fake"
        root.mkdir()
        for name in ("env_spec.json", "folds_public.json"):
            shutil.copy(REPO_ROOT / name, root / name)
        for broken in (False, True):
            with _quiet() as out:
                code = verify_env.main(["--synthetic", "--allow-cpu"], adapter=_FakeAdapter(broken), repo_root=root)
            report = json.loads((root / "logs" / "verify_env.json").read_text(encoding="utf-8"))
            self.assertEqual((code, report["ok"]), (int(broken), not broken), out.getvalue())
            self.assertNotIn(str(self.tmp), json.dumps(report))
        self.assertFalse((root / "runs" / "_verify_env").exists())
        no_gpu = {**GOOD_ENV, "hardware_errors": ["no GPU"]}
        with _quiet(), mock.patch.object(verify_env, "check_environment", return_value=no_gpu):
            self.assertEqual(verify_env.main(["--synthetic"], adapter=_FakeAdapter(), repo_root=root), 1)
        report = json.loads((root / "logs" / "verify_env.json").read_text(encoding="utf-8"))
        self.assertEqual(report["environment"], no_gpu)

    def test_leak_check_pass_and_injections(self):
        self.assertTrue(is_forbidden_test_relpath("10X_test/test_patient_ids.json"))
        self.assertTrue(is_forbidden_test_relpath("10X_test/test_patient_hashes.json"))
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            bank_ok = root / "ok"
            _create_synthetic_bank(bank_ok, self.folds_data, fold=0, crop=32)
            ok, errs, _ = check_fold_bank(
                bank_ok, self.folds_data, fold=0, expected_crop=32, allow_partial_patients=True, check_d4=True
            )
            self.assertTrue(ok, errs)

            bank_p_ov = root / "p_ov"
            paths = _create_synthetic_bank(bank_p_ov, self.folds_data, fold=0, crop=32)
            val_pid = self.folds_data["folds"][0]["val"][0]
            recs = json.loads(paths["train_tho_rec"].read_text(encoding="utf-8"))
            recs[0]["patient_id"] = val_pid
            atomic_write_json(paths["train_tho_rec"], recs)
            write_sha256_sidecar(paths["train_tho_rec"])
            ok, errs, _ = check_fold_bank(
                bank_p_ov, self.folds_data, fold=0, expected_crop=32, allow_partial_patients=True, check_d4=True
            )
            self.assertFalse(ok)
            self.assertTrue(any("LEAKAGE" in e or "does not belong" in e for e in errs))

            bank_te_ov = root / "te_ov"
            paths = _create_synthetic_bank(bank_te_ov, self.folds_data, fold=0, crop=32)
            test_pid = self.folds_data["folds"][0]["test"][0]
            recs = json.loads(paths["train_tho_rec"].read_text(encoding="utf-8"))
            recs[0]["patient_id"] = test_pid
            atomic_write_json(paths["train_tho_rec"], recs)
            write_sha256_sidecar(paths["train_tho_rec"])
            ok, errs, _ = check_fold_bank(
                bank_te_ov, self.folds_data, fold=0, expected_crop=32, allow_partial_patients=True, check_d4=True
            )
            self.assertFalse(ok)
            self.assertTrue(any("test" in e.lower() for e in errs))

            bank_test_file = root / "test_file"
            _create_synthetic_bank(bank_test_file, self.folds_data, fold=0, crop=32)
            (bank_test_file / "10X_test").mkdir(parents=True, exist_ok=True)
            (bank_test_file / "10X_test" / "test_tho.npy").write_bytes(b"bad")
            ok, errs, _ = check_fold_bank(
                bank_test_file, self.folds_data, fold=0, expected_crop=32, allow_partial_patients=True, check_d4=True
            )
            self.assertFalse(ok)
            self.assertTrue(any("10X_test" in e for e in errs))

            bank_md5 = root / "md5_ov"
            paths = _create_synthetic_bank(bank_md5, self.folds_data, fold=0, crop=32)
            tr_recs = json.loads(paths["train_tho_rec"].read_text(encoding="utf-8"))
            va_recs = json.loads(paths["val_tho_rec"].read_text(encoding="utf-8"))
            va_recs[0]["image_md5"] = tr_recs[0]["image_md5"]
            atomic_write_json(paths["val_tho_rec"], va_recs)
            write_sha256_sidecar(paths["val_tho_rec"])
            ok, errs, _ = check_fold_bank(
                bank_md5, self.folds_data, fold=0, expected_crop=32, allow_partial_patients=True, check_d4=True
            )
            self.assertFalse(ok)
            self.assertTrue(any("image_md5" in e for e in errs))

            bank_d4 = root / "d4_ov"
            paths = _create_synthetic_bank(bank_d4, self.folds_data, fold=0, crop=32)
            tr_arr = np.load(str(paths["train_tho_npy"]))
            va_arr = np.load(str(paths["val_tho_npy"])).copy()
            va_arr[0] = np.rot90(tr_arr[0], 1)
            np.save(str(paths["val_tho_npy"]), va_arr)
            write_sha256_sidecar(paths["val_tho_npy"])
            va_recs = json.loads(paths["val_tho_rec"].read_text(encoding="utf-8"))
            va_recs[0]["crop_sha256"] = sha256_bytes(np.ascontiguousarray(va_arr[0]).tobytes())
            atomic_write_json(paths["val_tho_rec"], va_recs)
            write_sha256_sidecar(paths["val_tho_rec"])
            ok, errs, _ = check_fold_bank(
                bank_d4, self.folds_data, fold=0, expected_crop=32, allow_partial_patients=True, check_d4=True
            )
            self.assertFalse(ok)
            self.assertTrue(any("D4" in e for e in errs))

            bank_bad_sc = root / "bad_sc"
            paths = _create_synthetic_bank(bank_bad_sc, self.folds_data, fold=0, crop=32)
            sc_p = Path(str(paths["train_tho_npy"]) + ".sha256")
            sc_p.write_text(("f" * 64) + "  train_tho.npy\n", encoding="utf-8")
            ok, errs, _ = check_fold_bank(
                bank_bad_sc, self.folds_data, fold=0, expected_crop=32, allow_partial_patients=True, check_d4=True
            )
            self.assertFalse(ok)
            self.assertTrue(any("SHA-256" in e for e in errs))

            bank_hex12 = root / "hex12"
            paths = _create_synthetic_bank(bank_hex12, self.folds_data, fold=0, crop=32)
            recs = json.loads(paths["train_tho_rec"].read_text(encoding="utf-8"))
            recs[0]["patient_hash"] = "000000000000"
            atomic_write_json(paths["train_tho_rec"], recs)
            write_sha256_sidecar(paths["train_tho_rec"])
            ok, errs, _ = check_fold_bank(
                bank_hex12, self.folds_data, fold=0, expected_crop=32, allow_partial_patients=True, check_d4=True
            )
            self.assertFalse(ok)
            self.assertTrue(any("patient_hash" in e for e in errs))

    def test_test_bank_cross_split_leak_checks(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            combined = root / "combined"
            make_bank(combined, self.folds_data, fold=0, size=32, counts={"train": 6, "val": 4})
            make_test_bank(combined, self.folds_data, fold=0, size=32, count=4)
            ok, errs, _ = check_test_bank(combined, self.folds_data, fold=0, expected_crop=32, allow_partial_patients=True)
            self.assertTrue(ok, errs)

            ov_md5 = root / "ov_md5"
            shutil.copytree(combined, ov_md5)
            tr_recs = json.loads((ov_md5 / "10X_full" / "train_tho_records.json").read_text(encoding="utf-8"))
            te_rec_p = ov_md5 / "10X_test" / "test_tho_records.json"
            te_recs = json.loads(te_rec_p.read_text(encoding="utf-8"))
            te_recs[0]["image_md5"] = tr_recs[0]["image_md5"]
            atomic_write_json(te_rec_p, te_recs)
            write_sha256_sidecar(te_rec_p)
            ok, errs, _ = check_test_bank(ov_md5, self.folds_data, fold=0, expected_crop=32, allow_partial_patients=True)
            self.assertFalse(ok)
            self.assertTrue(any("CROSS-SPLIT IMAGE LEAKAGE" in e for e in errs))

            ov_crop = root / "ov_crop"
            shutil.copytree(combined, ov_crop)
            tr_arr = np.load(str(ov_crop / "10X_full" / "train_tho.npy"))
            te_npy = ov_crop / "10X_test" / "test_tho.npy"
            te_arr = np.load(str(te_npy)).copy()
            te_arr[0] = tr_arr[0]
            np.save(str(te_npy), te_arr)
            write_sha256_sidecar(te_npy)
            te_rec_p = ov_crop / "10X_test" / "test_tho_records.json"
            te_recs = json.loads(te_rec_p.read_text(encoding="utf-8"))
            te_recs[0]["crop_sha256"] = sha256_bytes(np.ascontiguousarray(te_arr[0]).tobytes())
            atomic_write_json(te_rec_p, te_recs)
            write_sha256_sidecar(te_rec_p)
            ok, errs, _ = check_test_bank(ov_crop, self.folds_data, fold=0, expected_crop=32, allow_partial_patients=True)
            self.assertFalse(ok)
            self.assertTrue(any("CROSS-SPLIT CROP LEAKAGE" in e for e in errs))

            ov_pid = root / "ov_pid"
            shutil.copytree(combined, ov_pid)
            te_rec_p = ov_pid / "10X_test" / "test_tho_records.json"
            te_recs = json.loads(te_rec_p.read_text(encoding="utf-8"))
            te_recs[0]["patient_id"] = self.folds_data["folds"][0]["train"][0]
            atomic_write_json(te_rec_p, te_recs)
            write_sha256_sidecar(te_rec_p)
            ok, errs, _ = check_test_bank(ov_pid, self.folds_data, fold=0, expected_crop=32, allow_partial_patients=True)
            self.assertFalse(ok)
            self.assertTrue(any("LEAKAGE" in e for e in errs))

            bad_native = root / "bad_native"
            shutil.copytree(combined, bad_native)
            native_p = bad_native / "10X_test" / "test_he_is_native.npy"
            np.save(str(native_p), np.ones(2, dtype=bool))
            write_sha256_sidecar(native_p)
            ok, errs, _ = check_test_bank(bad_native, self.folds_data, fold=0, expected_crop=32, allow_partial_patients=True)
            self.assertFalse(ok)
            self.assertTrue(any("test_he_is_native.npy" in e for e in errs))

            bad_pids = root / "bad_pids"
            shutil.copytree(combined, bad_pids)
            pids_p = bad_pids / "10X_test" / "test_patient_ids.json"
            pids_obj = json.loads(pids_p.read_text(encoding="utf-8"))
            pids_obj["tho"] = list(reversed(pids_obj["tho"]))
            atomic_write_json(pids_p, pids_obj)
            write_sha256_sidecar(pids_p)
            ok, errs, _ = check_test_bank(bad_pids, self.folds_data, fold=0, expected_crop=32, allow_partial_patients=True)
            self.assertFalse(ok)
            self.assertTrue(any("per-crop patient_id order" in e for e in errs))

            dup_pids = root / "dup_pids"
            make_bank(dup_pids, self.folds_data, fold=0, size=32, counts={"train": 6, "val": 4})
            make_test_bank(dup_pids, self.folds_data, fold=0, size=32, count=len(self.folds_data["folds"][0]["test"]) + 2)
            ok, errs, _ = check_test_bank(dup_pids, self.folds_data, fold=0, expected_crop=32, allow_partial_patients=True)
            self.assertTrue(ok, errs)

    def test_pack_results_and_exclusions(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            run_dir = root / "runs" / "fold_0"
            run_dir.mkdir(parents=True)
            (run_dir / "data").mkdir()
            (root / "logs").mkdir()
            (run_dir / "gen_000010.pt").write_bytes(b"weights-demo")
            (run_dir / "latest.pt").write_bytes(b"latest-demo")
            (run_dir / "config.json").write_text('{"data_base_url":"secret"}\n', encoding="utf-8")
            (run_dir / "data" / "secret.npy").write_bytes(b"nope")
            (run_dir / "test_tho.npy").write_bytes(b"nope")
            atomic_write_json(run_dir / "run_manifest.json", {"fold": 0})
            command = ["--fold", "0", "--runs-dir", str(root / "runs"), "--results-dir", str(root / "results")]
            done = {"fold": 0, "milestone_files": ["gen_000010.pt"]}
            for record in (None, {"fold": 0}, {**done, "milestone_files": ["gen_000010.pt", "gen_000020.pt"]}):
                if record:
                    atomic_write_json(run_dir / "TRAIN_DONE.json", record)
                with _quiet() as out:
                    self.assertEqual(pack_results.main(command, _FakeAdapter(), root), 1)
                self.assertIn("missing", out.getvalue())
                self.assertFalse((root / "results").exists())
            with _quiet() as out:
                self.assertEqual(pack_results.main([*command, "--allow-incomplete"], _FakeAdapter(), root), 0)
            self.assertIn("gen_000020.pt", out.getvalue())
            self.assertTrue((root / "results" / "vhe-fake_fold0_incomplete.tar.gz").is_file())
            atomic_write_json(run_dir / "TRAIN_DONE.json", done)
            atomic_write_json(root / "logs" / "verify_env.json", {"ok": True})

            res = bundle_fold_results(
                fold=0,
                adapter=_FakeAdapter(),
                repo_root=root,
                runs_dir=root / "runs",
                results_dir=root / "results",
                include_latest=False,
            )
            self.assertTrue(res["ok"])
            self.assertTrue(str(res["archive_path"]).endswith("vhe-fake_fold0_results.tar.gz"))
            ok_sc, _ = verify_sha256_sidecar(res["archive_path"], res["sidecar_path"])
            self.assertTrue(ok_sc)
            with tarfile.open(res["archive_path"], "r:gz") as tf:
                names = set(tf.getnames())
                self.assertIn("SHA256SUMS.txt", names)
                self.assertIn("bundle_manifest.json", names)
                self.assertIn("fold_0/gen_000010.pt", names)
                self.assertIn("fold_0/run_manifest.json", names)
                self.assertIn("fold_0/TRAIN_DONE.json", names)
                self.assertIn("logs/verify_env.json", names)
                self.assertNotIn("fold_0/latest.pt", names)
                self.assertNotIn("fold_0/config.json", names)
                self.assertNotIn("fold_0/data/secret.npy", names)
                self.assertNotIn("fold_0/test_tho.npy", names)
                sha_lines = tf.extractfile("SHA256SUMS.txt").read().decode("utf-8").strip().splitlines()
                self.assertEqual(len(sha_lines), res["file_count"])
                for line in sha_lines:
                    exp_sha, arc = line.split("  ", 1)
                    got_sha = sha256_bytes(tf.extractfile(arc).read())
                    self.assertEqual(got_sha, exp_sha)

    def test_compare_resume_pool_images_and_strict_checks(self):
        middle = {
            "/w": torch.tensor([0.0]),
            "/fake_A_pool/num_imgs": 1,
            "/fake_A_pool/images/0": torch.tensor([0.0, 0.0]),
        }
        straight = {
            "/w": torch.tensor([1.0]),
            "/fake_A_pool/num_imgs": 2,
            "/fake_A_pool/images/0": torch.tensor([0.1, 0.2]),
            "/fake_A_pool/images/1": torch.tensor([0.3, 0.4]),
            "/pools/fake_B_pool/images/0": torch.tensor([0.5, 0.6]),
        }
        resumed = {
            "/w": torch.tensor([1.0]),
            "/fake_A_pool/num_imgs": 2,
            "/fake_A_pool/images/0": torch.tensor([9.0, -9.0]),
            "/fake_A_pool/images/1": torch.tensor([8.0, -8.0]),
            "/pools/fake_B_pool/images/0": torch.tensor([-7.0, 7.0]),
        }
        self.assertEqual(verify_env.compare_resume(middle, straight, resumed), 0.0)
        self.assertEqual(verify_env.compare_resume({}, straight, resumed), 0.0)

        missing_slot = {k: v for k, v in resumed.items() if k != "/fake_A_pool/images/1"}
        with self.assertRaises(RuntimeError):
            verify_env.compare_resume(middle, straight, missing_slot)

        bad_num = {**resumed, "/fake_A_pool/num_imgs": 3}
        with self.assertRaises(RuntimeError):
            verify_env.compare_resume(middle, straight, bad_num)

        bool_num = {**resumed, "/fake_A_pool/num_imgs": True}
        straight_one = {**straight, "/fake_A_pool/num_imgs": 1}
        with self.assertRaises(RuntimeError):
            verify_env.compare_resume(middle, straight_one, bool_num)

        nan_pool = {**resumed, "/fake_A_pool/images/0": torch.tensor([float("nan"), 0.0])}
        with self.assertRaises(RuntimeError):
            verify_env.compare_resume(middle, straight, nan_pool)

    def test_trial_training_nondeterminism_baseline(self):
        class _NondetAdapter:
            def __init__(self, values):
                self.values = values

            def run_training(self, fold, data_dir, run_dir, weights_dir, device_str="auto", stop_after_steps=0):
                out = Path(run_dir)
                out.mkdir(parents=True, exist_ok=True)
                key = out.name if stop_after_steps == 12 else "middle"
                atomic_torch_save(out / "latest.pt", {"w": torch.tensor([self.values[key]])})
                return {
                    "final_step": stop_after_steps,
                    "total_steps": 100,
                    "sec_per_step": 0.1,
                    "peak_vram_gb": 1.0,
                    "last_losses": {"g": 0.5},
                }

        ok_work = self.tmp / "nd_ok"
        res = verify_env.trial_training(
            _NondetAdapter({"middle": 0.0, "straight": 1.0, "resume": 1.85, "straight2": 1.8}),
            0,
            self.tmp,
            ok_work,
            self.tmp,
            "auto",
            6,
        )
        self.assertAlmostEqual(res["resume_difference"], 0.85, places=6)
        self.assertAlmostEqual(res["nondeterminism_baseline"], 0.8, places=6)

        with self.assertRaises(RuntimeError):
            verify_env.trial_training(
                _NondetAdapter({"middle": 0.0, "straight": 1.0, "resume": 2.7, "straight2": 1.8}),
                0,
                self.tmp,
                self.tmp / "nd_high_ratio",
                self.tmp,
                "auto",
                6,
            )

        with self.assertRaises(RuntimeError):
            verify_env.trial_training(
                _NondetAdapter({"middle": 0.0, "straight": 1.0, "resume": 3.8, "straight2": 3.6}),
                0,
                self.tmp,
                self.tmp / "nd_high_base",
                self.tmp,
                "auto",
                6,
            )

        with self.assertRaises(RuntimeError):
            verify_env.trial_training(
                _NondetAdapter({"middle": 0.0, "straight": 1.0, "resume": 1.85, "straight2": 1.8}),
                0,
                self.tmp,
                self.tmp / "nd_cpu",
                self.tmp,
                "cpu",
                6,
            )


if __name__ == "__main__":
    unittest.main()
