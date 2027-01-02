# Virtual H&E Staining of GI Biopsies: Proposed Model

`vhe-proposed` trains the proposed unpaired image-to-image translation model for the Virtual H&E GI benchmark. Each model lives in its own sibling repository sharing a single Python environment and dataset directory.

## Model Overview & Frozen Protocol

The proposed model translates unstained brightfield patches (`tho`) into virtual H&E patches (`he`) using unpaired training data. During training, the discriminator uses a frozen Kaiko ViT-B/8 pathology feature extractor; see [THIRD_PARTY.md](THIRD_PARTY.md) for provenance and license terms.

Each fold runs four stages in a single command (14,000 total steps, exporting 8 EMA generator checkpoints plus `step3_match/critic_002000.pt`):

| Stage | Steps | Batch size | Learning rate | Exported EMA checkpoints |
|---|---|---|---|---|
| `step1_base` | 5,000 | 16 | `2e-4` | `step1_base/gen_005000.pt` |
| `step2_start` | 5,000 | 12 | `5e-5` | `step2_start/gen_005000.pt` |
| `step3_cons` | 2,000 | 12 | `5e-5` | `step3_cons/gen_001000.pt`, `step3_cons/gen_001500.pt`, `step3_cons/gen_002000.pt` |
| `step3_match` | 2,000 | 12 | `5e-5` | `step3_match/gen_001000.pt`, `step3_match/gen_001500.pt`, `step3_match/gen_002000.pt` (also `step3_match/critic_002000.pt`) |

`step3_match` branches from `step2_start/gen_005000.pt` rather than from `step3_cons`, so both `step3_cons` (`proposed_full`, which stays the control) and `step3_match` (`proposed_match`) use 164,000 crops per domain. It adds a source-conditioned `MatchCritic` trained on pseudo unstained sources rendered from real H&E with known local and global edits (alongside clean and sham controls) plus a pairwise ranking loss on the frozen `step2_start` reference output; generated images never receive an absolute match label, and the generator receives only the ranking loss with the critic frozen. The critic trains from the first step of the stage, but its loss reaches the generator only from step 1,000 and at full weight from step 1,500, because on validation patients it separates wrong sources reliably only after about 1,000 steps. This critic measures structural correspondence between source and output, not verified nuclei or diagnosis.

Shared frozen settings across all four models and all five patient-disjoint folds (`0..4`):
- Crop size: `384 x 384`, precision: `float32`, seed: `2026 + fold`, augmentation: random D4 (`random_d4`).
- `grad_ckpt` is disabled (`0`) and unsupported in this package.
- Do not modify frozen hyperparameters, batch size, or crop size even if memory is tight.

## System Requirements

- Apple Silicon Mac (macOS >= 14.0) with native `arm64` Python 3.12 (not Rosetta). Linux machines with CUDA GPUs are also supported.
- Memory: 256 GB unified memory recommended when running all four models concurrently (~170 GB combined VRAM/unified GPU memory estimate; this package alone uses ~80 GB peak in `float32`, and `verify_env.py` requires >= 85 GB available GPU memory). If memory runs low, close other apps or run fewer models concurrently; never reduce batch size.
- Disk: >= 200 GB free space recommended before downloading data (unpacked 5-fold dataset in `../vhe-data` plus archive headroom, ~10 GiB per repo for `runs/` and `results/`, and one shared `.venv`).
- Network: needed for package installation, downloading the dataset, and downloading Kaiko ViT-B/8 weights (~343 MB from `huggingface.co` into `weights/kaiko`) on the first run; training runs offline afterward.
- Power: keep the machine plugged in and disable automatic OS restarts during data unpacking and training.
- Reference speed: ~7.7 hours/fold on a single 80 GB A100 (extrapolated from a short benchmark at the real batch sizes: 2.22, 1.71, 1.89 and 2.17 s/step for the four stages, peak 71 GB); `verify_env.py` estimates it for your machine.

## Setup

Install native `arm64` Python 3.12 (from `python.org` or `brew install python@3.12`). In a common parent directory, clone all five sibling repositories side-by-side:

```bash
git clone https://github.com/hongphuoc6104/vhe-cyclegan
git clone https://github.com/hongphuoc6104/vhe-cut
git clone https://github.com/hongphuoc6104/vhe-gcgan
git clone https://github.com/hongphuoc6104/vhe-proposed
git clone https://github.com/hongphuoc6104/vhe-eval
```

All five repositories share the same `requirements.lock`. Create one shared virtual environment in the parent directory (or inside one repo) and install the locked packages:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r vhe-proposed/requirements.lock
```

Activate `.venv` in every new terminal session before running Python commands.

## Pre-Flight Check

Run the synthetic pre-flight verification before downloading data:

```bash
cd vhe-proposed
python verify_env.py --synthetic
```

This checks locked package versions, verifies GPU-vs-CPU parity, runs a short synthetic train/resume test, estimates speed, and writes `logs/verify_env.json`. Proceed to full training only when the check passes.

## Data Preparation

1. Open the shared `Virtual_HE_GI` folder in Google Drive and download the entire folder to `Downloads` (all 5 `fold_{0..4}_trainval.tar` archives, all 5 `fold_{0..4}_test.tar` archives, and `SHA256SUMS.txt`). If Google Drive splits the download into `.zip` chunks, leave them intact in `Downloads` without renaming or unzipping.
2. Run `prepare_data.py` once from any of the training repos (with `.venv` activated):

```bash
python prepare_data.py
```

This unpacks all 5 folds into `../vhe-data`, verifies SHA-256 checksums against `SHA256SUMS.txt`, and verifies zero patient leakage across train/val/test splits. Training scripts only open `train_tho.npy` and `train_he.npy`; test archives are kept strictly for post-training evaluation in `vhe-eval`. To store data on another drive, set `"data_dir"` in `config.json` (see `config.example.json`). Do not redistribute the dataset.

## Training

Run all 5 folds sequentially (verifies all 5 folds exist before starting):

```bash
python run_all.py
```

Or run a single fold (`0..4`):

```bash
python train.py --fold 0
```

To train all four models concurrently, open four terminals, activate `.venv`, `cd` into each model repo, and run `python run_all.py`.

Outputs are saved under `runs/fold_0` through `runs/fold_4`. `log.jsonl` records metrics every 50 steps (`tail -f runs/fold_0/log.jsonl`), and stdout prints a JSON summary every 500 steps.

## Resuming After Interruption

To pause cleanly, press `Ctrl+C` once and wait until the save message appears. Checkpoints (`latest.pt` and backup `latest_prev.pt`) are written every 250 steps or 20 minutes, whichever comes first.

To resume after interruption or reboot, activate `.venv`, `cd` into `vhe-proposed`, and rerun the exact same command (`python run_all.py` or `python train.py --fold <k>`). Completed folds are skipped and in-progress folds resume from the latest valid checkpoint. Do not edit code, data, or files inside `runs/` while a fold is incomplete.

## Optional Result Bundling

After a fold finishes (once `runs/fold_<k>/TRAIN_DONE.json` exists), you can optionally pack its exported checkpoints and logs:

```bash
python pack_results.py --fold 0
```

Repeat for folds `1..4` to create `results/vhe-proposed_fold<k>_results.tar.gz` and `.tar.gz.sha256`. Bundles contain no patient images.

## Post-Training Evaluation

Once training completes, run the 4-model evaluation and comparison suite from the sibling `vhe-eval` repository:

```bash
cd ../vhe-eval && python evaluate_all.py
```

## Troubleshooting

| Message / Symptom | Action |
|---|---|
| `command not found: python` or wrong Python version | Activate the shared `.venv` created with `arm64` Python 3.12; recreate `.venv` if built with another Python |
| Rosetta detected or no GPU found | Install native `arm64` Python 3.12 (`python.org` or Homebrew), recreate `.venv`, and reinstall `requirements.lock` |
| `PYTORCH_ENABLE_MPS_FALLBACK is set` | Run `unset PYTORCH_ENABLE_MPS_FALLBACK` and rerun |
| `Failed to download Kaiko ViT-B/8 weights` | Verify network access to `huggingface.co` and rerun |
| `Kaiko weight mismatch` | Delete `weights/kaiko` and rerun |
| `Device ... is unavailable` or `CPU training is not allowed` | Verify GPU availability and locked PyTorch installation |
| `out of memory` or insufficient GPU memory | Close other applications or run fewer models concurrently; never reduce batch size |
| `STOP: non-finite values (NaN/Inf)` | Do not change settings; last valid checkpoint stays in `latest.pt`. Preserve `log.jsonl` and `non_finite.json` |
| `Resume refused: settings differ from checkpoint` | Restore the original frozen code and data without altering `runs/` |
| `All checkpoints are corrupted` | Keep `runs/fold_<k>` intact for inspection; do not delete it |
| `Missing generator from previous stage` / missing exported files | Restore the missing `gen_*.pt` files under `runs/fold_<k>` |
| Missing data, SHA-256 mismatch, or insufficient disk space | Keep all `Virtual_HE_GI` archives and `SHA256SUMS.txt` intact in `Downloads`, free disk space, or update `data_dir` in `config.json` |
