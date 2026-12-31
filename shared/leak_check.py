import hashlib
import json
import os
import re
from pathlib import Path
from typing import Any

import numpy as np

from shared.atomic_io import verify_sha256_sidecar

HEX12_RE = re.compile(r"^[0-9a-f]{12}$")
HEX32_RE = re.compile(r"^[0-9a-f]{32}$")
HEX64_RE = re.compile(r"^[0-9a-f]{64}$")

REQUIRED_SPLITS = ("train", "val")
REQUIRED_DOMAINS = ("tho", "he")
FORBIDDEN_TEST_NAMES = {
    "10x_test",
    "test_patient_hashes.json",
    "test_patient_ids.json",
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
REQUIRED_TEST_FILES = [
    "10X_test/test_tho.npy",
    "10X_test/test_he.npy",
    "10X_test/test_tho_records.json",
    "10X_test/test_he_records.json",
    "10X_test/test_meta.json",
    "10X_test/test_patient_ids.json",
    "10X_test/test_he_is_native.npy",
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
                "test_patient_ids",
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
        return False, [f"Missing public fold split file: {fp}"], None
    try:
        data = json.loads(fp.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        return False, [f"File '{fp}' is not valid JSON: {exc}"], None
    if not isinstance(data, dict):
        return False, [f"File '{fp}' must be a JSON object."], None

    if "manifest_path" in data:
        errors.append("folds_public.json must not contain 'manifest_path'.")
    if data.get("patient_id_format") != "neutral_int_1_to_43":
        errors.append("folds_public.json is missing or has invalid 'patient_id_format'.")

    hex12_hits: list[str] = []
    _scan_hex12_in_obj(data, "root", hex12_hits)
    if hex12_hits:
        errors.append(f"folds_public.json contains {len(hex12_hits)} 12-hex hash-like entries.")

    n_folds = data.get("n_folds")
    folds = data.get("folds")
    if n_folds != 5 or not isinstance(folds, list) or len(folds) != 5:
        errors.append(f"Expected 5 folds, got n_folds={n_folds!r}.")
        return False, errors, data

    p10 = data.get("patients_10x")
    expected_keys = {str(i) for i in range(1, 44)}
    if not isinstance(p10, dict) or set(p10.keys()) != expected_keys:
        errors.append("patients_10x must contain exact neutral keys '1'..'43'.")
        return False, errors, data

    pat_info: dict[str, dict[str, Any]] = {}
    for pk, entry in p10.items():
        if not isinstance(entry, dict):
            errors.append(f"patients_10x['{pk}'] must be a JSON object.")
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
                errors.append(f"single_stain_patients.{grp} contains invalid patient IDs.")
    else:
        errors.append("folds_public.json is missing 'single_stain_patients'.")

    fold_seeds = data.get("fold_seeds")
    if not isinstance(fold_seeds, dict):
        errors.append("folds_public.json is missing 'fold_seeds'.")
    else:
        for fi in range(5):
            if fold_seeds.get(str(fi)) != 2026 + fi:
                errors.append(f"fold_seeds['{fi}'] must equal {2026 + fi}.")

    expected_all = set(range(1, 44))
    test_sets: list[tuple[int, set[int]]] = []
    seen_fold_ids: set[int] = set()
    for f in folds:
        if not isinstance(f, dict):
            errors.append("Entries in 'folds' must be JSON objects.")
            continue
        fi = f.get("fold")
        if type(fi) is not int or fi < 0 or fi > 4:
            errors.append(f"Invalid fold index: {fi!r}")
            continue
        seen_fold_ids.add(fi)
        if f.get("train_seed") != 2026 + fi:
            errors.append(f"Fold {fi}: train_seed must equal {2026 + fi}, got {f.get('train_seed')!r}.")

        split_sets: dict[str, set[int]] = {}
        f_summary = f.get("summary", {})
        for sp in ("train", "val", "test"):
            vals = f.get(sp)
            if not isinstance(vals, list) or not vals:
                errors.append(f"Fold {fi} split '{sp}' is empty or invalid.")
                split_sets[sp] = set()
                continue
            bad_ids = [x for x in vals if not is_neutral_patient_id(x)]
            if bad_ids:
                errors.append(f"Fold {fi} split '{sp}' contains {len(bad_ids)} invalid patient IDs.")
            if len(vals) != len(set(vals)):
                errors.append(f"Fold {fi} split '{sp}' contains duplicate patient IDs.")
            split_sets[sp] = {x for x in vals if is_neutral_patient_id(x)}

            if sp == "val":
                if len(split_sets[sp]) != 5:
                    errors.append(f"Fold {fi}: val split must have 5 patients, got {len(split_sets[sp])}.")
                for pid in sorted(split_sets[sp]):
                    info = pat_info.get(str(pid), {})
                    if info.get("tho_unique_frames", 0) <= 0 or info.get("he_unique_frames", 0) <= 0:
                        errors.append(f"Fold {fi}: val split contains single-domain patient ID={pid}.")

            if isinstance(f_summary, dict) and isinstance(f_summary.get(sp), dict) and len(split_sets[sp]) == len(vals):
                exp_sum = _compute_expected_summary(sorted(split_sets[sp]), pat_info)
                got_sum = f_summary[sp]
                for sk, sv in exp_sum.items():
                    if sk not in got_sum:
                        errors.append(f"Fold {fi} summary.{sp} is missing key '{sk}'.")
                    elif got_sum[sk] != sv:
                        errors.append(f"Fold {fi} summary.{sp}.{sk} mismatch: got {got_sum[sk]}, expected {sv}.")

        for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
            ov = sorted(split_sets[a] & split_sets[b])
            if ov:
                errors.append(f"Fold {fi}: patient leakage between {a} and {b}: {ov}.")
        union = split_sets["train"] | split_sets["val"] | split_sets["test"]
        if union != expected_all:
            errors.append(
                f"Fold {fi}: splits do not partition all 43 patients (missing={len(expected_all - union)}, extra={len(union - expected_all)})."
            )
        test_sets.append((fi, split_sets["test"]))

    if seen_fold_ids != set(range(5)):
        errors.append(f"Fold indices do not cover 0..4: {sorted(seen_fold_ids)}")

    seen_test: set[int] = set()
    for i in range(len(test_sets)):
        fi, si = test_sets[i]
        for j in range(i + 1, len(test_sets)):
            fj, sj = test_sets[j]
            ov = sorted(si & sj)
            if ov:
                errors.append(f"Test splits of fold {fi} and fold {fj} overlap: {ov}.")
        seen_test.update(si)
    if seen_test != expected_all:
        errors.append(
            f"Union of 5 test splits does not cover 43 patients (missing={len(expected_all - seen_test)}, extra={len(seen_test - expected_all)})."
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
        raise ValueError(f"Invalid image array shape/dtype at {npy_path}: shape={arr.shape}, dtype={arr.dtype}")
    if expected_crop is not None and (arr.shape[1] != expected_crop or arr.shape[2] != expected_crop):
        raise ValueError(
            f"Invalid crop size at {npy_path}: got {arr.shape[1:3]}, expected ({expected_crop}, {expected_crop})"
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
                errors.append(f"FORBIDDEN TEST DIRECTORY DETECTED: {rel}")
        for fname in sorted(filenames):
            rel = (cur / fname).relative_to(root).as_posix()
            if is_forbidden_test_relpath(rel):
                errors.append(f"FORBIDDEN TEST FILE DETECTED: {rel}")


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
        return False, [f"Fold {fold} data directory not found: {root}"], summary

    _check_no_test_files(root, errors)

    matches = [f for f in folds_data.get("folds", []) if int(f.get("fold", -1)) == int(fold)]
    if len(matches) != 1:
        errors.append(f"Fold {fold} definition not found in folds_public.json.")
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
        errors.append(f"Missing '10X_full' directory in {root}.")
        return False, errors, summary

    for rel in REQUIRED_BANK_FILES:
        if not (root / rel).is_file():
            errors.append(f"Missing required data file: {rel}")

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
                    npy_p, expected_crop=expected_crop, check_d4=check_d4
                )
            except Exception as exc:
                errors.append(f"Failed to read {npy_p.name}: {exc}")
                continue
            if shape[0] <= 0:
                errors.append(f"Empty image array: {npy_p.name}")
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
                errors.append(f"Invalid JSON in {rec_p.name}: {exc}")
                continue
            if not isinstance(recs, list) or len(recs) != shape[0]:
                errors.append(
                    f"Record count in {rec_p.name} ({len(recs) if isinstance(recs, list) else -1}) "
                    f"does not match {npy_p.name} ({shape[0]})."
                )
                continue

            seen_dom_pats: set[int] = set()
            for idx, rec in enumerate(recs):
                if not isinstance(rec, dict):
                    errors.append(f"Record {rec_p.name}[{idx}] must be a JSON object.")
                    continue
                if "patient_hash" in rec:
                    errors.append(f"Record {rec_p.name}[{idx}] contains forbidden key 'patient_hash'.")
                    continue
                pid = rec.get("patient_id")
                if not is_neutral_patient_id(pid):
                    errors.append(f"Record {rec_p.name}[{idx}] has invalid 'patient_id': {pid!r}")
                    continue
                if pid in test_patients:
                    errors.append(f"CRITICAL LEAKAGE: test patient ID={pid} found in {sp}_{dom}[{idx}].")
                elif pid not in allowed_map[sp]:
                    errors.append(f"Patient ID={pid} does not belong to split {sp} of fold {fold} in {sp}_{dom}[{idx}].")
                split_patients[sp].add(pid)
                seen_dom_pats.add(pid)

                imd5 = rec.get("image_md5")
                if not is_md5(imd5):
                    errors.append(f"Invalid image_md5 in {rec_p.name}[{idx}]: {imd5!r}")
                else:
                    split_images[sp].add(imd5)
                    md5_to_patients.setdefault(imd5, set()).add(pid)
                    md5_to_domains.setdefault(imd5, set()).add(dom)

                csha = rec.get("crop_sha256")
                if not is_sha256(csha):
                    errors.append(f"Missing or invalid crop_sha256 in {rec_p.name}[{idx}].")
                elif csha.lower() != npy_hashes[idx]:
                    errors.append(f"crop_sha256 mismatch at {sp}_{dom}[{idx}].")

            summary["patients"][f"{sp}_{dom}"] = len(seen_dom_pats)
            if not allow_partial_patients and p10:
                key_frames = "tho_unique_frames" if dom == "tho" else "he_unique_frames"
                req_pats = {pid for pid in allowed_map[sp] if p10.get(str(pid), {}).get(key_frames, 0) > 0}
                miss_pats = sorted(req_pats - seen_dom_pats)
                if miss_pats:
                    errors.append(
                        f"Missing patients in {sp}_{dom}: {len(miss_pats)} missing ({miss_pats[:5]})."
                    )

    for imd5, pats in sorted(md5_to_patients.items()):
        if len(pats) > 1:
            errors.append(f"Duplicate image_md5 across patients: {imd5} -> {sorted(pats)[:5]}")
    for imd5, doms in sorted(md5_to_domains.items()):
        if len(doms) > 1:
            errors.append(f"image_md5 appears in both domains: {imd5} -> {sorted(doms)}")

    ov_p = sorted(split_patients["train"] & split_patients["val"])
    if ov_p:
        errors.append(f"PATIENT LEAKAGE between train and val: {ov_p}")
    ov_i = sorted(split_images["train"] & split_images["val"])
    if ov_i:
        errors.append(f"IMAGE LEAKAGE (image_md5) between train and val: {len(ov_i)} overlapping images.")
    ov_c = sorted(split_crops["train"] & split_crops["val"])
    if ov_c:
        errors.append(f"CROP LEAKAGE (crop_sha256) between train and val: {len(ov_c)} overlapping crops.")
    if check_d4:
        ov_d4 = sorted(split_d4["train"] & split_d4["val"])
        if ov_d4:
            errors.append(f"D4-SYMMETRIC CROP LEAKAGE between train and val: {len(ov_d4)} overlapping crops.")

    return len(errors) == 0, errors, summary


def check_test_bank(
    bank_dir: Path | str,
    folds_data: dict[str, Any],
    fold: int,
    full_bank_dir: Path | str | None = None,
    expected_crop: int = 384,
    allow_partial_patients: bool = False,
    check_d4: bool = True,
) -> tuple[bool, list[str], dict[str, Any]]:
    root = Path(bank_dir)
    errors: list[str] = []
    summary: dict[str, Any] = {"fold": int(fold), "counts": {}, "patients": {}, "check_d4": bool(check_d4)}
    if not root.is_dir():
        return False, [f"Fold {fold} test directory not found: {root}"], summary

    matches = [f for f in folds_data.get("folds", []) if int(f.get("fold", -1)) == int(fold)]
    if len(matches) != 1:
        errors.append(f"Fold {fold} definition not found in folds_public.json.")
        return False, errors, summary
    fold_entry = matches[0]
    p10 = folds_data.get("patients_10x", {})
    allowed_test = set(fold_entry.get("test", []))
    trainval_patients = set(fold_entry.get("train", [])) | set(fold_entry.get("val", []))

    test_dir = root / "10X_test"
    if not test_dir.is_dir():
        errors.append(f"Missing '10X_test' directory in {root}.")
        return False, errors, summary

    if (test_dir / "test_patient_hashes.json").exists():
        errors.append("Forbidden file detected in 10X_test: test_patient_hashes.json")

    for rel in REQUIRED_TEST_FILES:
        if not (root / rel).is_file():
            errors.append(f"Missing required test file: {rel}")

    for name in ("test_meta.json", "test_patient_ids.json"):
        jp = test_dir / name
        if jp.is_file() and (jp.parent / f"{jp.name}.sha256").is_file():
            ok_j, msg_j = verify_sha256_sidecar(jp)
            if not ok_j:
                errors.append(msg_j)

    pids_data: dict[str, list[int]] | None = None
    pids_path = test_dir / "test_patient_ids.json"
    if pids_path.is_file():
        try:
            loaded_pids = json.loads(pids_path.read_text(encoding="utf-8"))
            hex12_hits: list[str] = []
            _scan_hex12_in_obj(loaded_pids, "test_patient_ids", hex12_hits)
            if hex12_hits:
                errors.append(f"test_patient_ids.json contains {len(hex12_hits)} 12-hex hash-like entries.")
            if not isinstance(loaded_pids, dict) or set(loaded_pids.keys()) != set(REQUIRED_DOMAINS):
                errors.append("test_patient_ids.json must contain exact keys 'tho' and 'he'.")
            else:
                pids_data = {}
                for dom in REQUIRED_DOMAINS:
                    vals = loaded_pids[dom]
                    if not isinstance(vals, list) or not all(is_neutral_patient_id(v) for v in vals):
                        errors.append(f"test_patient_ids.json['{dom}'] contains invalid patient IDs.")
                        continue
                    for pid in set(vals):
                        if pid in trainval_patients or pid not in allowed_test:
                            errors.append(f"Patient ID={pid} in test_patient_ids['{dom}'] is not in fold {fold} test split.")
                    pids_data[dom] = list(vals)
        except json.JSONDecodeError as exc:
            errors.append(f"Invalid JSON in test_patient_ids.json: {exc}")

    meta_path = test_dir / "test_meta.json"
    if meta_path.is_file():
        try:
            meta_obj = json.loads(meta_path.read_text(encoding="utf-8"))
            if not isinstance(meta_obj, dict):
                errors.append("test_meta.json must be a JSON object.")
            else:
                hex12_hits = []
                _scan_hex12_in_obj(meta_obj, "test_meta", hex12_hits)
                if hex12_hits:
                    errors.append(f"test_meta.json contains {len(hex12_hits)} 12-hex hash-like entries.")
        except json.JSONDecodeError as exc:
            errors.append(f"Invalid JSON in test_meta.json: {exc}")

    test_patients: set[int] = set()
    test_images: set[str] = set()
    test_crops: set[str] = set()
    md5_to_patients: dict[str, set[int]] = {}
    md5_to_domains: dict[str, set[str]] = {}
    he_count: int | None = None

    for dom in REQUIRED_DOMAINS:
        npy_p = test_dir / f"test_{dom}.npy"
        rec_p = test_dir / f"test_{dom}_records.json"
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
            npy_hashes, _, shape = hash_crops_in_npy(npy_p, expected_crop=expected_crop, check_d4=check_d4)
        except Exception as exc:
            errors.append(f"Failed to read {npy_p.name}: {exc}")
            continue
        if shape[0] <= 0:
            errors.append(f"Empty image array: {npy_p.name}")
            continue
        summary["counts"][f"test_{dom}"] = shape[0]
        test_crops.update(npy_hashes)
        if dom == "he":
            he_count = shape[0]

        if not rec_p.is_file():
            continue
        try:
            recs = json.loads(rec_p.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            errors.append(f"Invalid JSON in {rec_p.name}: {exc}")
            continue
        if not isinstance(recs, list) or len(recs) != shape[0]:
            errors.append(
                f"Record count in {rec_p.name} ({len(recs) if isinstance(recs, list) else -1}) "
                f"does not match {npy_p.name} ({shape[0]})."
            )
            continue

        seen_dom_pats: set[int] = set()
        record_pids: list[int] = []
        for idx, rec in enumerate(recs):
            if not isinstance(rec, dict):
                errors.append(f"Record {rec_p.name}[{idx}] must be a JSON object.")
                continue
            if "patient_hash" in rec:
                errors.append(f"Record {rec_p.name}[{idx}] contains forbidden key 'patient_hash'.")
                continue
            pid = rec.get("patient_id")
            if not is_neutral_patient_id(pid):
                errors.append(f"Record {rec_p.name}[{idx}] has invalid 'patient_id': {pid!r}")
                continue
            if pid in trainval_patients:
                errors.append(f"CRITICAL LEAKAGE: train/val patient ID={pid} found in test_{dom}[{idx}].")
            elif pid not in allowed_test:
                errors.append(f"Patient ID={pid} does not belong to test split of fold {fold} in test_{dom}[{idx}].")
            test_patients.add(pid)
            seen_dom_pats.add(pid)
            record_pids.append(pid)

            imd5 = rec.get("image_md5")
            if not is_md5(imd5):
                errors.append(f"Invalid image_md5 in {rec_p.name}[{idx}]: {imd5!r}")
            else:
                test_images.add(imd5)
                md5_to_patients.setdefault(imd5, set()).add(pid)
                md5_to_domains.setdefault(imd5, set()).add(dom)

            csha = rec.get("crop_sha256")
            if not is_sha256(csha):
                errors.append(f"Missing or invalid crop_sha256 in {rec_p.name}[{idx}].")
            elif csha.lower() != npy_hashes[idx]:
                errors.append(f"crop_sha256 mismatch at test_{dom}[{idx}].")

        summary["patients"][f"test_{dom}"] = len(seen_dom_pats)
        if pids_data is not None and dom in pids_data:
            vals = pids_data[dom]
            if len(vals) != shape[0]:
                errors.append(f"test_patient_ids['{dom}'] length ({len(vals)}) does not match test_{dom}.npy ({shape[0]}).")
            elif len(record_pids) == shape[0] and vals != record_pids:
                errors.append(f"test_patient_ids['{dom}'] does not match per-crop patient_id order in test_{dom}_records.json.")
        if not allow_partial_patients and p10:
            key_frames = "tho_unique_frames" if dom == "tho" else "he_unique_frames"
            req_pats = {pid for pid in allowed_test if p10.get(str(pid), {}).get(key_frames, 0) > 0}
            miss_pats = sorted(req_pats - seen_dom_pats)
            if miss_pats:
                errors.append(f"Missing patients in test_{dom}: {len(miss_pats)} missing ({miss_pats[:5]}).")

    native_p = test_dir / "test_he_is_native.npy"
    if native_p.is_file():
        ok_n, msg_n = verify_sha256_sidecar(native_p)
        if not ok_n:
            errors.append(msg_n)
        try:
            native = np.load(str(native_p))
            valid_dtype = native.dtype == np.bool_ or (
                np.issubdtype(native.dtype, np.integer) and bool(np.isin(native, [0, 1]).all())
            )
            if native.ndim != 1 or not valid_dtype:
                errors.append(f"Invalid test_he_is_native.npy shape/dtype: {native.shape}, {native.dtype}")
            elif he_count is not None and len(native) != he_count:
                errors.append(f"test_he_is_native.npy length ({len(native)}) does not match test_he.npy ({he_count}).")
        except Exception as exc:
            errors.append(f"Failed to read test_he_is_native.npy: {exc}")

    for imd5, pats in sorted(md5_to_patients.items()):
        if len(pats) > 1:
            errors.append(f"Duplicate image_md5 across test patients: {imd5} -> {sorted(pats)[:5]}")
    for imd5, doms in sorted(md5_to_domains.items()):
        if len(doms) > 1:
            errors.append(f"image_md5 appears in both test domains: {imd5} -> {sorted(doms)}")

    full_root = Path(full_bank_dir) if full_bank_dir is not None else (root if (root / "10X_full").is_dir() else None)
    if full_root is not None and (full_root / "10X_full").is_dir():
        full_patients: set[int] = set()
        full_images: set[str] = set()
        full_crops: set[str] = set()
        for sp in REQUIRED_SPLITS:
            for dom in REQUIRED_DOMAINS:
                rec_p = full_root / "10X_full" / f"{sp}_{dom}_records.json"
                if not rec_p.is_file():
                    errors.append(f"Missing train/val records for cross-split check: {rec_p.name}")
                    continue
                try:
                    recs = json.loads(rec_p.read_text(encoding="utf-8"))
                except json.JSONDecodeError as exc:
                    errors.append(f"Invalid JSON in {rec_p.name}: {exc}")
                    continue
                for rec in recs:
                    if isinstance(rec, dict):
                        if is_neutral_patient_id(rec.get("patient_id")):
                            full_patients.add(rec["patient_id"])
                        if is_md5(rec.get("image_md5")):
                            full_images.add(rec["image_md5"])
                        if is_sha256(rec.get("crop_sha256")):
                            full_crops.add(rec["crop_sha256"].lower())
        ov_p = sorted(test_patients & full_patients)
        if ov_p:
            errors.append(f"CROSS-SPLIT PATIENT LEAKAGE between test and train/val: {ov_p}")
        ov_i = sorted(test_images & full_images)
        if ov_i:
            errors.append(f"CROSS-SPLIT IMAGE LEAKAGE (image_md5) between test and train/val: {len(ov_i)} overlapping.")
        ov_c = sorted(test_crops & full_crops)
        if ov_c:
            errors.append(f"CROSS-SPLIT CROP LEAKAGE (crop_sha256) between test and train/val: {len(ov_c)} overlapping.")

    return len(errors) == 0, errors, summary
