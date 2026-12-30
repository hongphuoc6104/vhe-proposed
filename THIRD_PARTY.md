# Third-party work

## Kaiko ViT-B/8 weights (downloaded, not included)

- Downloaded from: https://huggingface.co/1aurent/vit_base_patch8_224.kaiko_ai_towards_large_pathology_fms
- Fixed commit: `4830a53292a91a14e7c88e79ca1e1551e4e9f2bd`, file `model.safetensors`, 343 MB
- Original project: https://github.com/kaiko-ai/towards_large_pathology_fms (Kaiko B.V.)
- License: Kaiko Non-Commercial Public License, version 1. Non-commercial use only. Text:
  https://github.com/kaiko-ai/towards_large_pathology_fms/blob/main/LICENSE
- Use here: a frozen feature extractor inside the discriminator. The weights are not changed, not
  trained, and not stored in checkpoints or result files.
- Paper: kaiko.ai et al., Towards Large-Scale Training of Pathology Foundation Models, arXiv:2404.15217, 2024.

## Python packages (installed from requirements.lock, not included)

| Package | License |
|---|---|
| PyTorch, torchvision | BSD-3-Clause |
| timm (Vision Transformer code) | Apache-2.0 |
| huggingface-hub, safetensors | Apache-2.0 |
| NumPy | BSD-3-Clause |

Other packages in the lock file keep their own licenses.

## Published methods re-implemented in model_pkg

No source file of these projects is included.

| Method | Paper | Where |
|---|---|---|
| CUT: ResNet-9 generator layout, patch contrastive loss, patch sampling | Park et al., ECCV 2020, https://github.com/taesungp/contrastive-unpaired-translation (BSD) | `networks.py`, `losses.py` |
| PatchGAN | Isola et al., CVPR 2017 | `discriminator.py` |
| Projected GAN: fixed channel mixing on frozen features | Sauer et al., NeurIPS 2021 | `discriminator.py` |
| Spectral normalization | Miyato et al., ICLR 2018 | `discriminator.py` |
| Anti-aliased downsampling | Zhang, ICML 2019 | `networks.py` |
| Least-squares GAN loss | Mao et al., ICCV 2017 | `losses.py` |
| LeCam regularization | Tseng et al., CVPR 2021 | `losses.py` |
