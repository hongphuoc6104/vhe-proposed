import hashlib
import json
import os
import re
from pathlib import Path
from typing import Any

import numpy as np

from shared.atomic_io import sha256_file, verify_sha256_sidecar

HEX12_RE = re.compile(r"^[0-9a-f]{12}$")
HEX32_RE = re.compile(r"^[0-9a-f]{32}$")
HEX64_RE = re.compile(r"^[0-9a-f]{64}$")

REQUIRED_SPLITS = ("train", "val")
REQUIRED_DOMAINS = ("tho", "he")
FORBIDDEN_TEST_NAMES = {
    "10x_test",
    "test_patient_hashes.json",
    "test_he_is_native.npy",
    "test_meta.json",
}
REQUIRED_BANK_FILES = [
    "10X_full/train_tho.npy",
    "10X_full/train_he.npy",
    "10X_full/val_tho.npy",
    "10X_full/val_he.npy",
    "10X_full/train_tho_records.json",
    "10X_full/train_he_records.json",
    "10X_full/val_tho_records.json",
    "10X_full/val_he_records.json",
    "10X_full/train_meta.json",
    "10X_full/val_meta.json",
]


def is_hash12(value: Any) -> bool:
    return isinstance(value, str) and bool(HEX12_RE.match(value))


def is_md5(value: Any) -> bool:
    return isinstance(value, str) and bool(HEX32_RE.match(value))


def is_sha256(value: Any) -> bool:
    return isinstance(value, str) and bool(HEX64_RE.match(value))


def is_neutral_patient_id(value: Any) -> bool:
    return type(value) is int and 1 <= value <= 43


def is_forbidden_test_relpath(rel_path: str) -> bool:
    norm = rel_path.replace("\\", "/").lstrip("./")
    parts = [p.lower() for p in norm.split("/") if p]
    for p in parts:
        if p in FORBIDDEN_TEST_NAMES or p == "test" or p.startswith("test_"):
            return True
        if any(
            tok in p
            for tok in (
                "10x_test",
                "test_tho",
                "test_he",
                "test_meta",
                "test_patient_hashes",
                "test_he_is_native",
            )
        ):
            return True
    return False


def _scan_hex12_in_obj(obj: Any, path: str, found: list[str]) -> None:
    if isinstance(obj, dict):
        for k, v in obj.items():
            ks = str(k)
            if HEX12_RE.match(ks):
                found.append(f"{path}.<key>")
            _scan_hex12_in_obj(v, f"{path}.{ks}", found)
    elif isinstance(obj, list):
        for idx, item in enumerate(obj):
            _scan_hex12_in_obj(item, f"{path}[{idx}]", found)
    elif isinstance(obj, str):
        if HEX12_RE.match(obj):
            found.append(path)


def _compute_expected_summary(pids: list[int], pat_info: dict[str, dict[str, Any]]) -> dict[str, int]:
    n_pat = len(pids)
    n_tho_pos = sum(1 for p in pids if pat_info[str(p)]["tho_unique_frames"] > 0)
    n_he_pos = sum(1 for p in pids if pat_info[str(p)]["he_unique_frames"] > 0)
    n_bilat = sum(
        1
        for p in pids
        if pat_info[str(p)]["tho_unique_frames"] > 0 and pat_info[str(p)]["he_unique_frames"] > 0
    )
    n_tho_only = sum(
        1
        for p in pids
        if pat_info[str(p)]["tho_unique_frames"] > 0 and pat_info[str(p)]["he_unique_frames"] == 0
    )
    n_he_only = sum(
        1
        for p in pids
        if pat_info[str(p)]["tho_unique_frames"] == 0 and pat_info[str(p)]["he_unique_frames"] > 0
    )
    tho_sum = sum(pat_info[str(p)]["tho_unique_frames"] for p in pids)
    he_sum = sum(pat_info[str(p)]["he_unique_frames"] for p in pids)
    r2688 = sum(1 for p in pids if pat_info[str(p)]["rescaled_2688_10x"])
    return {
        "n_patients": n_pat,
        "n_bilateral": n_bilat,
        "n_tho_only": n_tho_only,
        "n_he_only": n_he_only,
        "n_tho_pos": n_tho_pos,
        "n_he_pos": n_he_pos,
        "tho_unique_frames": tho_sum,
        "he_unique_frames": he_sum,
        "total_unique_frames": tho_sum + he_sum,
        "rescaled_2688_patients": r2688,
    }


def check_folds_public(folds_path: Path | str) -> tuple[bool, list[str], dict[str, Any] | None]:
    fp = Path(folds_path)
    errors: list[str] = []
    if not fp.is_file():
        return False, [f"Thiếu tệp chia fold công khai: {fp}"], None
    try:
        data = json.loads(fp.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        return False, [f"Tệp '{fp}' không phải JSON hợp lệ: {exc}"], None
    if not isinstance(data, dict):
        return False, [f"Tệp '{fp}' phải là đối tượng JSON."], None

    if "manifest_path" in data:
        errors.append("folds_public.json không được phép chứa 'manifest_path'.")
    if data.get("patient_id_format") != "neutral_int_1_to_43":
        errors.append("folds_public.json thiếu hoặc sai 'patient_id_format' (mong đợi 'neutral_int_1_to_43').")

    hex12_hits: list[str] = []
    _scan_hex12_in_obj(data, "root", hex12_hits)
    if hex12_hits:
        errors.append(
            f"folds_public.json chứa {len(hex12_hits)} giá trị/khóa dạng mã băm 12 ký tự hex (nghi lộ mã bệnh nhân)."
        )

    n_folds = data.get("n_folds")
    folds = data.get("folds")
    if n_folds != 5 or not isinstance(folds, list) or len(folds) != 5:
        errors.append(f"Số lượng fold phải là 5, nhận n_folds={n_folds!r}.")
        return False, errors, data

    p10 = data.get("patients_10x")
    expected_keys = {str(i) for i in range(1, 44)}
    if not isinstance(p10, dict) or set(p10.keys()) != expected_keys:
        errors.append("patients_10x phải chứa đúng 43 khóa trung tính '1'..'43'.")
        return False, errors, data

    pat_info: dict[str, dict[str, Any]] = {}
    for pk, entry in p10.items():
        if not isinstance(entry, dict):
            errors.append(f"patients_10x['{pk}'] phải là đối tượng JSON.")
            continue
        pat_info[pk] = {
            "tho_unique_frames": int(entry.get("tho_unique_frames", -1)),
            "he_unique_frames": int(entry.get("he_unique_frames", -1)),
            "rescaled_2688_10x": bool(entry.get("rescaled_2688_10x", False)),
        }

    single_stain = data.get("single_stain_patients")
    if isinstance(single_stain, dict):
        for grp, plist in single_stain.items():
            if not isinstance(plist, list) or not all(is_neutral_patient_id(x) for x in plist):
                errors.append(f"single_stain_patients.{grp} chứa ID bệnh nhân không hợp lệ.")
    else:
        errors.append("folds_public.json thiếu 'single_stain_patients'.")

    fold_seeds = data.get("fold_seeds")
    if not isinstance(fold_seeds, dict):
        errors.append("folds_public.json thiếu 'fold_seeds'.")
    else:
        for fi in range(5):
            if fold_seeds.get(str(fi)) != 2026 + fi:
                errors.append(f"fold_seeds['{fi}'] phải bằng {2026 + fi}.")

    expected_all = set(range(1, 44))
    test_sets: list[tuple[int, set[int]]] = []
    seen_fold_ids: set[int] = set()
    for f in folds:
        if not isinstance(f, dict):
            errors.append("Phần tử trong 'folds' phải là đối tượng JSON.")
            continue
        fi = f.get("fold")
        if type(fi) is not int or fi < 0 or fi > 4:
            errors.append(f"Chỉ số fold không hợp lệ: {fi!r}")
            continue
        seen_fold_ids.add(fi)
        if f.get("train_seed") != 2026 + fi:
            errors.append(f"Fold {fi}: train_seed phải bằng {2026 + fi}, nhận {f.get('train_seed')!r}.")

        split_sets: dict[str, set[int]] = {}
        f_summary = f.get("summary", {})
        for sp in ("train", "val", "test"):
            vals = f.get(sp)
            if not isinstance(vals, list) or not vals:
                errors.append(f"Fold {fi} tập {sp} rỗng hoặc sai định dạng.")
                split_sets[sp] = set()
                continue
            bad_ids = [x for x in vals if not is_neutral_patient_id(x)]
            if bad_ids:
                errors.append(f"Fold {fi} tập {sp} chứa {len(bad_ids)} ID bệnh nhân không phải số nguyên 1..43.")
            if len(vals) != len(set(vals)):
                errors.append(f"Fold {fi} tập {sp} có ID bệnh nhân bị trùng lặp.")
            split_sets[sp] = {x for x in vals if is_neutral_patient_id(x)}

            if sp == "val":
                if len(split_sets[sp]) != 5:
                    errors.append(f"Fold {fi}: tập val phải có đúng 5 bệnh nhân, nhận {len(split_sets[sp])}.")
                for pid in sorted(split_sets[sp]):
                    info = pat_info.get(str(pid), {})
                    if info.get("tho_unique_frames", 0) <= 0 or info.get("he_unique_frames", 0) <= 0:
                        errors.append(f"Fold {fi}: tập val chứa bệnh nhân đơn miền ID={pid}.")

            if isinstance(f_summary, dict) and isinstance(f_summary.get(sp), dict) and len(split_sets[sp]) == len(vals):
                exp_sum = _compute_expected_summary(sorted(split_sets[sp]), pat_info)
                got_sum = f_summary[sp]
                for sk, sv in exp_sum.items():
                    if sk not in got_sum:
                        errors.append(f"Fold {fi} summary.{sp} thiếu khóa '{sk}'.")
                    elif got_sum[sk] != sv:
                        errors.append(
                            f"Fold {fi} summary.{sp}.{sk} sai lệch: tệp={got_sum[sk]}, kỳ vọng={sv}."
                        )

        for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
            ov = sorted(split_sets[a] & split_sets[b])
            if ov:
                errors.append(f"Fold {fi}: rò rỉ bệnh nhân giữa {a} và {b}: {ov}.")
        union = split_sets["train"] | split_sets["val"] | split_sets["test"]
        if union != expected_all:
            errors.append(
                f"Fold {fi}: không phân hoạch đủ 43 bệnh nhân (thiếu={len(expected_all - union)}, thừa={len(union - expected_all)})."
            )
        test_sets.append((fi, split_sets["test"]))

    if seen_fold_ids != set(range(5)):
        errors.append(f"Danh sách fold không đủ 0..4: {sorted(seen_fold_ids)}")

    seen_test: set[int] = set()
    for i in range(len(test_sets)):
        fi, si = test_sets[i]
        for j in range(i + 1, len(test_sets)):
            fj, sj = test_sets[j]
            ov = sorted(si & sj)
            if ov:
                errors.append(f"Tập test của fold {fi} và fold {fj} bị trùng bệnh nhân: {ov}.")
        seen_test.update(si)
    if seen_test != expected_all:
        errors.append(
            f"Hợp 5 tập test không phủ đúng 43 bệnh nhân (thiếu={len(expected_all - seen_test)}, thừa={len(seen_test - expected_all)})."
        )

    return len(errors) == 0, errors, data


def d4_canonical_sha256(crop: np.ndarray) -> str:
    views = []
    for k in range(4):
        r = np.rot90(crop, k)
        views.append(r)
        views.append(r[:, ::-1])
    best_sig = None
    cands = []
    for v in views:
        sig = (v.shape, v[::32, ::32].tobytes())
        if best_sig is None or sig < best_sig:
            best_sig = sig
            cands = [v]
        elif sig == best_sig:
            cands.append(v)
    return min(hashlib.sha256(np.ascontiguousarray(v).tobytes()).hexdigest() for v in cands)


def hash_crops_in_npy(
    npy_path: Path | str,
    expected_crop: int | None = 384,
    check_d4: bool = True,
) -> tuple[list[str], list[str], tuple[int, ...]]:
    arr = np.load(str(npy_path), mmap_mode="r")
    if arr.ndim != 4 or arr.shape[3] != 3 or arr.dtype != np.uint8:
        raise ValueError(f"Mảng ảnh sai shape/dtype tại {npy_path}: shape={arr.shape}, dtype={arr.dtype}")
    if expected_crop is not None and (arr.shape[1] != expected_crop or arr.shape[2] != expected_crop):
        raise ValueError(
            f"Kích thước mảnh không đúng tại {npy_path}: nhận {arr.shape[1:3]}, mong đợi ({expected_crop}, {expected_crop})"
        )
    raw_hashes: list[str] = []
    d4_hashes: list[str] = []
    for i in range(int(arr.shape[0])):
        crop = np.ascontiguousarray(arr[i])
        raw_hashes.append(hashlib.sha256(crop.tobytes()).hexdigest())
        if check_d4:
            d4_hashes.append(d4_canonical_sha256(crop))
    return raw_hashes, d4_hashes, tuple(int(x) for x in arr.shape)


def _check_no_test_files(root: Path, errors: list[str]) -> None:
    for dirpath, dirnames, filenames in os.walk(str(root)):
        cur = Path(dirpath)
        for dname in sorted(dirnames):
            rel = (cur / dname).relative_to(root).as_posix()
            if is_forbidden_test_relpath(rel):
                errors.append(f"PHÁT HIỆN THƯ MỤC KIỂM THỬ (CẤM CÓ TRONG GÓI): {rel}")
        for fname in sorted(filenames):
            rel = (cur / fname).relative_to(root).as_posix()
            if is_forbidden_test_relpath(rel):
                errors.append(f"PHÁT HIỆN TỆP KIỂM THỬ (CẤM CÓ TRONG GÓI): {rel}")


def check_fold_bank(
    bank_dir: Path | str,
    folds_data: dict[str, Any],
    fold: int,
    expected_crop: int = 384,
    allow_partial_patients: bool = False,
    check_d4: bool = True,
) -> tuple[bool, list[str], dict[str, Any]]:
    root = Path(bank_dir)
    errors: list[str] = []
    summary: dict[str, Any] = {
        "fold": int(fold),
        "counts": {},
        "patients": {},
        "check_d4": bool(check_d4),
    }
    if not root.is_dir():
        return False, [f"Không tìm thấy thư mục dữ liệu fold {fold}: {root}"], summary

    _check_no_test_files(root, errors)

    matches = [f for f in folds_data.get("folds", []) if int(f.get("fold", -1)) == int(fold)]
    if len(matches) != 1:
        errors.append(f"Không tìm thấy định nghĩa fold {fold} trong folds_public.json.")
        return False, errors, summary
    fold_entry = matches[0]
    p10 = folds_data.get("patients_10x", {})
    allowed_map = {
        "train": set(fold_entry.get("train", [])),
        "val": set(fold_entry.get("val", [])),
    }
    test_patients = set(fold_entry.get("test", []))

    full_dir = root / "10X_full"
    if not full_dir.is_dir():
        errors.append(f"Thiếu thư mục '10X_full' trong {root}.")
        return False, errors, summary

    for rel in REQUIRED_BANK_FILES:
        fp = root / rel
        if not fp.is_file():
            errors.append(f"Thiếu tệp dữ liệu bắt buộc: {rel}")

    for meta_sp in REQUIRED_SPLITS:
        mp = full_dir / f"{meta_sp}_meta.json"
        if mp.is_file() and (mp.parent / f"{mp.name}.sha256").is_file():
            ok_m, msg_m = verify_sha256_sidecar(mp)
            if not ok_m:
                errors.append(msg_m)

    split_patients: dict[str, set[int]] = {"train": set(), "val": set()}
    split_images: dict[str, set[str]] = {"train": set(), "val": set()}
    split_crops: dict[str, set[str]] = {"train": set(), "val": set()}
    split_d4: dict[str, set[str]] = {"train": set(), "val": set()}
    md5_to_patients: dict[str, set[int]] = {}
    md5_to_domains: dict[str, set[str]] = {}

    for sp in REQUIRED_SPLITS:
        for dom in REQUIRED_DOMAINS:
            npy_p = full_dir / f"{sp}_{dom}.npy"
            rec_p = full_dir / f"{sp}_{dom}_records.json"
            if not npy_p.is_file():
                continue
            ok_sc, msg_sc = verify_sha256_sidecar(npy_p)
            if not ok_sc:
                errors.append(msg_sc)
            if rec_p.is_file() and (rec_p.parent / f"{rec_p.name}.sha256").is_file():
                ok_rsc, msg_rsc = verify_sha256_sidecar(rec_p)
                if not ok_rsc:
                    errors.append(msg_rsc)

            try:
                npy_hashes, d4_hashes, shape = hash_crops_in_npy(
                    npy_p,
                    expected_crop=expected_crop,
                    check_d4=check_d4,
                )
            except Exception as exc:
                errors.append(f"Không đọc được {npy_p.name}: {exc}")
                continue
            if shape[0] <= 0:
                errors.append(f"Tệp ảnh rỗng: {npy_p.name}")
                continue
            summary["counts"][f"{sp}_{dom}"] = shape[0]
            split_crops[sp].update(npy_hashes)
            if check_d4:
                split_d4[sp].update(d4_hashes)

            if not rec_p.is_file():
                continue
            try:
                recs = json.loads(rec_p.read_text(encoding="utf-8"))
            except json.JSONDecodeError as exc:
                errors.append(f"Tệp hồ sơ {rec_p.name} lỗi JSON: {exc}")
                continue
            if not isinstance(recs, list) or len(recs) != shape[0]:
                errors.append(
                    f"Số dòng {rec_p.name} ({len(recs) if isinstance(recs, list) else -1}) "
                    f"không khớp số mảnh trong {npy_p.name} ({shape[0]})."
                )
                continue

            seen_dom_pats: set[int] = set()
            for idx, rec in enumerate(recs):
                if not isinstance(rec, dict):
                    errors.append(f"Bản ghi {rec_p.name}[{idx}] không phải đối tượng JSON.")
                    continue
                if "patient_hash" in rec:
                    errors.append(
                        f"Bản ghi {rec_p.name}[{idx}] chứa khóa 'patient_hash' bị cấm; chỉ được dùng 'patient_id' số nguyên 1..43."
                    )
                    continue
                pid = rec.get("patient_id")
                if not is_neutral_patient_id(pid):
                    errors.append(
                        f"Bản ghi {rec_p.name}[{idx}] có 'patient_id' không hợp lệ (phải là số nguyên 1..43): {pid!r}"
                    )
                    continue
                if pid in test_patients:
                    errors.append(
                        f"RÒ RỈ NGHIÊM TRỌNG: bệnh nhân test ID={pid} xuất hiện trong {sp}_{dom}[{idx}]."
                    )
                elif pid not in allowed_map[sp]:
                    errors.append(
                        f"Bệnh nhân ID={pid} không thuộc tập {sp} của fold {fold} trong {sp}_{dom}[{idx}]."
                    )
                split_patients[sp].add(pid)
                seen_dom_pats.add(pid)

                imd5 = rec.get("image_md5")
                if not is_md5(imd5):
                    errors.append(f"image_md5 không hợp lệ trong {rec_p.name}[{idx}]: {imd5!r}")
                else:
                    split_images[sp].add(imd5)
                    md5_to_patients.setdefault(imd5, set()).add(pid)
                    md5_to_domains.setdefault(imd5, set()).add(dom)

                csha = rec.get("crop_sha256")
                if not is_sha256(csha):
                    errors.append(f"Thiếu hoặc sai định dạng crop_sha256 trong {rec_p.name}[{idx}].")
                elif csha.lower() != npy_hashes[idx]:
                    errors.append(f"crop_sha256 không khớp dữ liệu ảnh tại {sp}_{dom}[{idx}].")

            summary["patients"][f"{sp}_{dom}"] = len(seen_dom_pats)
            if not allow_partial_patients and p10:
                key_frames = "tho_unique_frames" if dom == "tho" else "he_unique_frames"
                req_pats = {pid for pid in allowed_map[sp] if p10.get(str(pid), {}).get(key_frames, 0) > 0}
                miss_pats = sorted(req_pats - seen_dom_pats)
                if miss_pats:
                    errors.append(
                        f"Thiếu bệnh nhân trong {sp}_{dom}: thiếu {len(miss_pats)} bệnh nhân ({miss_pats[:5]})."
                    )

    for imd5, pats in sorted(md5_to_patients.items()):
        if len(pats) > 1:
            errors.append(f"image_md5 trùng giữa nhiều bệnh nhân: {imd5} -> {sorted(pats)[:5]}")
    for imd5, doms in sorted(md5_to_domains.items()):
        if len(doms) > 1:
            errors.append(f"image_md5 xuất hiện ở cả hai miền: {imd5} -> {sorted(doms)}")

    ov_p = sorted(split_patients["train"] & split_patients["val"])
    if ov_p:
        errors.append(f"RÒ RỈ BỆNH NHÂN giữa train và val: {ov_p}")
    ov_i = sorted(split_images["train"] & split_images["val"])
    if ov_i:
        errors.append(f"RÒ RỈ ẢNH (image_md5) giữa train và val: {len(ov_i)} ảnh trùng.")
    ov_c = sorted(split_crops["train"] & split_crops["val"])
    if ov_c:
        errors.append(f"RÒ RỈ MẢNH (crop_sha256) giữa train và val: {len(ov_c)} mảnh trùng.")
    if check_d4:
        ov_d4 = sorted(split_d4["train"] & split_d4["val"])
        if ov_d4:
            errors.append(f"RÒ RỈ MẢNH ĐỐI XỨNG D4 giữa train và val: {len(ov_d4)} mảnh trùng.")

    return len(errors) == 0, errors, summary
