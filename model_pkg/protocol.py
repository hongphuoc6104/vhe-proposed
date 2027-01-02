from copy import deepcopy

PACKAGE_NAME = "vhe-proposed"
MODEL_FAMILY = "proposed"

FROZEN = {
    "crop": 384,
    "precision": "float32",
    "beta1": 0.5,
    "beta2": 0.999,
    "lr_schedule": "constant",
    "ema_decay": 0.999,
    "ngf": 64,
    "n_blocks": 9,
    "ndf": 64,
    "patch_d_scales": 2,
    "encoder": "kaiko_vitb8",
    "encoder_input": 224,
    "encoder_head_channels": 128,
    "encoder_shift": 7,
    "nce_mode": "deep_pool2",
    "nce_tau": 0.07,
    "nce_patches": 256,
    "lambda_gan": 1.0,
    "lambda_lecam": 0.1,
    "lecam_decay": 0.99,
    "tho_gain": [0.85, 1.2],
    "tho_offset": 0.025,
    "augmentation": "random_d4",
    "parts": [
        {
            "name": "step1_base",
            "steps": 5000,
            "export_steps": [5000],
            "batch_size": 16,
            "lr": 0.0002,
            "lambda_nce": 0.18,
            "lambda_idt": 0.1,
            "lambda_glass": 0.5,
            "lambda_equi": 0.0,
            "consistency": False,
        },
        {
            "name": "step2_start",
            "steps": 5000,
            "export_steps": [5000],
            "batch_size": 12,
            "lr": 5e-05,
            "lambda_nce": 0.12,
            "lambda_idt": 0.08,
            "lambda_glass": 0.6,
            "lambda_equi": 0.0,
            "consistency": False,
        },
        {
            "name": "step3_cons",
            "steps": 2000,
            "export_steps": [1000, 1500, 2000],
            "batch_size": 12,
            "lr": 5e-05,
            "lambda_nce": 0.12,
            "lambda_idt": 0.08,
            "lambda_glass": 0.6,
            "lambda_equi": 5.0,
            "equi_warmup": 100,
            "equi_low_weight": 0.3,
            "equi_low_sigma": 6.0,
            "consistency": True,
        },
        {
            "name": "step3_match",
            "steps": 2000,
            "export_steps": [1000, 1500, 2000],
            "batch_size": 12,
            "lr": 5e-05,
            "lambda_nce": 0.12,
            "lambda_idt": 0.08,
            "lambda_glass": 0.6,
            "lambda_equi": 5.0,
            "equi_warmup": 100,
            "equi_low_weight": 0.3,
            "equi_low_sigma": 6.0,
            "consistency": True,
            "start_from": "step2_start",
            "lambda_match": 0.5,
            "match_start": 1000,
            "match_full": 1500,
            "match_lr": 1e-4,
        },
    ],
}

TEST_ONLY_KEYS = ("batch_size", "crop", "part_steps")


def protocol_config(fold, grad_ckpt=0):
    if isinstance(fold, bool) or not isinstance(fold, int) or not 0 <= fold <= 4:
        raise ValueError(f"Fold must be an integer in 0..4, got {fold!r}.")
    if grad_ckpt not in (0, False, None):
        raise ValueError("Refused: this package does not support --grad-ckpt 1.")
    return {"fold": fold, "seed": 2026 + fold, "grad_ckpt": 0, **deepcopy(FROZEN)}


def settings_for_run(fold, grad_ckpt, device_type, test_overrides):
    settings = protocol_config(fold, grad_ckpt)
    if not test_overrides:
        return settings
    if device_type != "cpu":
        raise ValueError("Refused: protocol is frozen; test_overrides is allowed on CPU only.")
    bad = sorted(set(test_overrides) - set(TEST_ONLY_KEYS))
    if bad:
        raise ValueError(f"Refused: cannot override frozen settings {bad}.")
    settings["test_only"] = True
    settings["crop"] = test_overrides.get("crop", settings["crop"])
    for part in settings["parts"]:
        part["batch_size"] = test_overrides.get("batch_size", part["batch_size"])
        if "part_steps" in test_overrides:
            steps = test_overrides["part_steps"]
            if "match_start" in part:
                start = max(0, part["match_start"] * steps // part["steps"])
                full = part["match_full"] * steps // part["steps"]
                part["match_start"] = start
                part["match_full"] = max(start + 1, full)
            part["export_steps"] = sorted({max(1, s * steps // part["steps"]) for s in part["export_steps"]})
            part["steps"] = steps
    return settings


def total_steps(settings):
    return sum(part["steps"] for part in settings["parts"])


def critic_names(settings):
    return [f"{p['name']}/critic_{p['export_steps'][-1]:06d}.pt" for p in settings["parts"] if "lambda_match" in p]


def milestone_names(settings):
    return [f"{p['name']}/gen_{s:06d}.pt" for p in settings["parts"] for s in p["export_steps"]]


def difference(expected, got, prefix=""):
    if isinstance(expected, dict) and isinstance(got, dict):
        out = []
        for key in sorted(set(expected) | set(got)):
            out += difference(expected.get(key), got.get(key), f"{prefix}{key}.")
        return out
    if isinstance(expected, list) and isinstance(got, list) and len(expected) == len(got):
        return [d for i, pair in enumerate(zip(expected, got)) for d in difference(*pair, f"{prefix}{i}.")]
    if expected != got:
        return [f"{prefix.rstrip('.')}: expected {expected!r}, got {got!r}"]
    return []
