import math
from pathlib import Path

import timm
from safetensors.torch import load_file

from shared.linear import use_safe_linear

REPO = "1aurent/vit_base_patch8_224.kaiko_ai_towards_large_pathology_fms"
REVISION = "4830a53292a91a14e7c88e79ca1e1551e4e9f2bd"
FILE_NAME = "model.safetensors"
WEIGHT_NORM = 721.647684
TOLERANCE = 0.001


def weight_norm(state):
    return math.sqrt(sum(float(v.detach().cpu().double().pow(2).sum()) for v in state.values()))


def weights_file(weights_dir, download=True):
    from huggingface_hub import hf_hub_download

    cache = Path(weights_dir) / "kaiko"
    try:
        return hf_hub_download(REPO, FILE_NAME, revision=REVISION, cache_dir=cache, local_files_only=not download)
    except Exception as exc:
        raise RuntimeError(
            "Failed to download Kaiko ViT-B/8 weights (~343 MB from huggingface.co). "
            f"Check network access and retry; refusing random weights. Details: {exc}"
        ) from exc


def check_weight_norm(state):
    norm = weight_norm(state)
    if not abs(norm - WEIGHT_NORM) <= TOLERANCE:
        raise RuntimeError(
            f"Kaiko weight mismatch: L2 norm {norm:.6f}, expected {WEIGHT_NORM}. "
            "Delete weights/kaiko and retry."
        )


def load_encoder(weights_dir, download=True):
    state = load_file(weights_file(weights_dir, download))
    encoder = timm.create_model("vit_base_patch8_224", pretrained=False, num_classes=0)
    encoder.load_state_dict(state, strict=True)
    check_weight_norm(encoder.state_dict())
    return use_safe_linear(encoder).eval().requires_grad_(False)
