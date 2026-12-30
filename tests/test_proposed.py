import copy
import json
import os
import random
import signal
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import torch
from timm.models.vision_transformer import VisionTransformer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from model_pkg import adapter, checkpoint, device_check
from model_pkg.data import make_loader
from model_pkg.discriminator import FeatureDiscriminator
from model_pkg.encoder import check_weight_norm, weight_norm
from model_pkg.fold_runner import FoldRunner
from model_pkg.networks import ResnetGenerator
from model_pkg.part_trainer import TURNS, PartTrainer, turn, turn_back
from model_pkg.protocol import FROZEN, milestone_names, protocol_config, settings_for_run
from shared.device import seed_all
from shared.kiem_tra import compare_resume, flatten

CPU = torch.device("cpu")
ORIGINAL_PATH = os.environ.get("VHE_ORIGINAL_PATH", "")
torch.set_num_threads(2)


def tiny_encoder():
    torch.manual_seed(5)
    net = VisionTransformer(img_size=32, patch_size=8, embed_dim=32, depth=4, num_heads=2, num_classes=0)
    return net.eval().requires_grad_(False)


def tiny_settings(steps=3, batch=4):
    settings = settings_for_run(1, 0, "cpu", {"crop": 64, "batch_size": batch, "part_steps": steps})
    settings.update(ngf=8, ndf=8, encoder_input=32, encoder_head_channels=16)
    return settings


def write_bank(folder, n=12, size=72):
    folder.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(3)
    for name, base in (("train_tho", 215), ("train_he", 170)):
        small = rng.integers(-60, 40, (n, size // 8, size // 8, 3))
        image = base + np.kron(small, np.ones((1, 8, 8, 1), dtype=int))
        image[:, : size // 2] = base
        np.save(folder / f"{name}.npy", np.clip(image, 0, 255).astype(np.uint8))
    return folder


def largest_difference(a, b):
    return max(
        (float((a[k].double() - b[k].double()).abs().max()) for k in a if a[k].is_floating_point()), default=0.0
    )


class TempCase(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.dir = Path(self.temp.name)
        self.bank = write_bank(self.dir / "bank")


class ProtocolTest(unittest.TestCase):
    def test_frozen_values(self):
        parts = FROZEN["parts"]
        self.assertEqual([p["steps"] for p in parts], [5000, 5000, 2000])
        self.assertEqual([p["batch_size"] for p in parts], [16, 12, 12])
        self.assertEqual([p["lr"] for p in parts], [2e-4, 5e-5, 5e-5])
        self.assertEqual([p["lambda_nce"] for p in parts], [0.18, 0.12, 0.12])
        self.assertEqual([p["lambda_idt"] for p in parts], [0.1, 0.08, 0.08])
        self.assertEqual([p["lambda_glass"] for p in parts], [0.5, 0.6, 0.6])
        self.assertEqual([p["lambda_equi"] for p in parts], [0.0, 0.0, 5.0])
        self.assertEqual(protocol_config(4)["seed"], 2030)
        self.assertEqual(sum(p.numel() for p in ResnetGenerator().parameters()), device_check.G_PARAMS)

    def test_changed_settings_refused(self):
        with self.assertRaises(ValueError):
            settings_for_run(0, 0, "mps", {"batch_size": 2})
        with self.assertRaises(ValueError):
            settings_for_run(0, 0, "cpu", {"lambda_equi": 1.0})
        with self.assertRaises(ValueError):
            protocol_config(0, grad_ckpt=1)

    def test_random_encoder_refused(self):
        with self.assertRaises(RuntimeError):
            check_weight_norm(tiny_encoder().state_dict())
        self.assertAlmostEqual(weight_norm({"a": torch.ones(4), "b": torch.zeros(2)}), 2.0)


class TrainingTest(TempCase):
    def runner(self, name, settings=None):
        return FoldRunner(settings or tiny_settings(), self.bank, self.dir / name, CPU, tiny_encoder())

    def test_resume_equals_uninterrupted(self):
        full = self.runner("full").run()
        self.assertTrue(full["completed"])
        for stop in (2, 3, 5, 8, 0):
            result = self.runner("resumed").run(stop)
        self.assertEqual(result["last_losses"], full["last_losses"])
        worst = 0.0
        for name in milestone_names(tiny_settings()):
            a, b = (checkpoint.load_generator(self.dir / d / name) for d in ("full", "resumed"))
            worst = max(worst, largest_difference(a, b))
        a, b = (checkpoint.load_latest(self.dir / d, tiny_settings())["trainer"] for d in ("full", "resumed"))
        for net in ("G", "G_ema", "D", "F"):
            worst = max(worst, largest_difference(a[net], b[net]))
        self.assertEqual(a["lecam"], b["lecam"])
        self.assertEqual(a["rng"]["python"], b["rng"]["python"])
        self.assertTrue(torch.equal(a["rng"]["torch"], b["rng"]["torch"]))
        self.assertEqual(compare_resume({}, flatten(a), flatten(b)), 0.0)
        print(f"\nresume, largest difference: {worst}")
        self.assertEqual(worst, 0.0)
        steps = [json.loads(x)["step"] for x in (self.dir / "resumed/log.jsonl").read_text().splitlines()]
        self.assertEqual(steps, sorted(set(steps)))

    def test_next_part_starts_from_average(self):
        runner = self.runner("chain")
        runner.run(3)
        average = checkpoint.load_generator(self.dir / "chain/step1_base/gen_000003.pt")
        trainer = runner.make_trainer(1)
        for net in (trainer.G, trainer.ema):
            self.assertEqual(largest_difference(average, net.state_dict()), 0.0)
        self.assertTrue(all(not o.state for o in trainer.optimizers.values()))
        self.assertEqual((trainer.step_count, trainer.lecam.real), (0, []))
        before = checkpoint.load_latest(self.dir / "chain", tiny_settings())["trainer"]["D"]
        self.assertGreater(largest_difference(before, trainer.D.state_without_encoder()), 0.0)

    def test_changed_checkpoint_refused(self):
        self.runner("changed").run(1)
        settings = tiny_settings()
        settings["parts"][2]["lambda_equi"] = 4.0
        with self.assertRaises(ValueError):
            self.runner("changed", settings).run(2)

    def test_non_finite_stops_and_keeps_checkpoint(self):
        self.runner("nan").run(1)
        good = (self.dir / "nan/latest.pt").read_bytes()
        original = PartTrainer.step

        def broken(trainer, tho, he):
            return {**original(trainer, tho, he), "nce": float("nan")}

        with mock.patch.object(PartTrainer, "step", broken), self.assertRaises(FloatingPointError):
            self.runner("nan").run()
        self.assertEqual((self.dir / "nan/latest.pt").read_bytes(), good)
        self.assertTrue((self.dir / "nan/non_finite.json").is_file())

    def test_interrupt_saves_then_stops(self):
        original = PartTrainer.step

        def interrupted(trainer, tho, he):
            if trainer.step_count == 1:
                signal.raise_signal(signal.SIGINT)
            return original(trainer, tho, he)

        with mock.patch.object(PartTrainer, "step", interrupted), self.assertRaises(KeyboardInterrupt):
            self.runner("interrupted").run()
        state = checkpoint.load_latest(self.dir / "interrupted", tiny_settings())
        self.assertEqual(state["trainer"]["step"], 2)

    def test_worker_processes_give_same_data(self):
        settings = tiny_settings()
        plain = list(make_loader(self.bank, settings, 4, 1, 3, CPU))
        loader = make_loader(self.bank, settings, 4, 1, 3, torch.device("mps"))
        loader.multiprocessing_context = "spawn"
        for a, b in zip(plain, loader, strict=True):
            self.assertTrue(all(torch.equal(x, y) for x, y in zip(a, b)))

    def test_damaged_latest_uses_previous(self):
        self.runner("damaged").run(1)
        self.runner("damaged").run(2)
        (self.dir / "damaged/latest.pt").write_bytes(b"x")
        state = checkpoint.load_latest(self.dir / "damaged", tiny_settings())
        self.assertEqual(state["trainer"]["step"], 1)

    def test_stop_between_rename_and_write_resumes(self):
        full = self.runner("whole").run()
        self.runner("cut").run(4)
        with (
            mock.patch.object(checkpoint, "atomic_torch_save", side_effect=OSError("power cut")),
            self.assertRaises(OSError),
        ):
            self.runner("cut").run(5)
        self.assertFalse((self.dir / "cut/latest.pt").exists())
        self.assertTrue((self.dir / "cut/latest_truoc.pt").is_file())
        result = self.runner("cut").run()
        self.assertTrue(result["completed"])
        self.assertEqual(result["last_losses"], full["last_losses"])
        a, b = (checkpoint.load_latest(self.dir / d, tiny_settings())["trainer"] for d in ("whole", "cut"))
        self.assertEqual(compare_resume({}, flatten(a), flatten(b)), 0.0)

    def test_views_are_contiguous(self):
        x = torch.rand(2, 3, 48, 48)
        for choice in TURNS:
            turned = turn(x, choice)
            self.assertTrue(turned.is_contiguous())
            self.assertTrue(torch.equal(turn_back(turned, choice), x))
            self.assertTrue(turn_back(turned, choice).is_contiguous())
        critic = FeatureDiscriminator(tiny_encoder(), 16, 32, 7)
        self.assertTrue(critic.native_crop(x).is_contiguous() and critic.random_shift(x).is_contiguous())

    def test_only_training_files_opened(self):
        for name in ("test_tho.npy", "test_he.npy", "val_tho.npy", "val_he.npy"):
            (self.bank / name).write_bytes(b"not an array")
        opened = []
        real_load = np.load

        def spy(path, *args, **kwargs):
            opened.append(Path(path).name)
            return real_load(path, *args, **kwargs)

        with mock.patch.object(np, "load", spy):
            self.runner("files").run()
        self.assertEqual(set(opened), {"train_tho.npy", "train_he.npy"})

    def test_norm_statistics_updated_once_per_step(self):
        settings = tiny_settings()
        for index, updates in ((0, 2), (2, 0)):
            trainer = PartTrainer(settings, settings["parts"][index], CPU, tiny_encoder())
            for tho, he in make_loader(self.bank, settings, 4, 0, 2, CPU):
                trainer.step(tho, he)
            counts = {int(v) for k, v in trainer.G.state_dict().items() if k.endswith("num_batches_tracked")}
            self.assertEqual(counts, {updates})

    def test_bf16_close_to_float32(self):
        results = []
        for precision in ("float32", "bf16"):
            settings = {**tiny_settings(), "precision": precision}
            seed_all(1, CPU)
            trainer = PartTrainer(settings, settings["parts"][2], CPU, tiny_encoder())
            tho, he = next(iter(make_loader(self.bank, settings, 4, 0, 1, CPU)))
            results.append(trainer.step(tho, he))
            self.assertTrue(all(p.grad is not None for p in trainer.F.parameters()))
        for key, value in results[0].items():
            self.assertAlmostEqual(value, results[1][key], delta=0.05 * max(1.0, abs(value)))

    def test_adapter_runs_and_lists_results(self):
        data = self.dir / "fold"
        write_bank(data / "10X_full", size=240)
        encoder = VisionTransformer(img_size=224, patch_size=32, embed_dim=32, depth=4, num_heads=2, num_classes=0)
        overrides = {"crop": 232, "batch_size": 1, "part_steps": 1}
        with mock.patch.object(adapter, "load_encoder", lambda _dir: encoder.eval().requires_grad_(False)):
            result = adapter.run_training(0, data, self.dir / "run", device_str="cpu", test_overrides=overrides)
        self.assertTrue(result["completed"])
        self.assertEqual(result["final_step"], 3)
        self.assertIn(self.dir / "run/log.jsonl", adapter.list_return_artifacts(self.dir / "run"))

    def test_parity_tensors(self):
        encoder = VisionTransformer(img_size=224, patch_size=32, embed_dim=32, depth=4, num_heads=2, num_classes=0)
        with mock.patch.object(adapter, "load_encoder", lambda _dir: encoder.eval().requires_grad_(False)):
            first, second = (adapter.parity_tensors(CPU, self.dir) for _ in range(2))
        kinds = {key.split("_", 1)[0] for key in first}
        self.assertEqual(kinds, {"loss", "gradient", "output"})
        for part in ("step1_base", "step3_cons"):
            self.assertEqual(first[f"gradient_norms_{part}_G"].numel(), len(list(ResnetGenerator().parameters())))
        for key, value in first.items():
            self.assertTrue(torch.isfinite(value).all() and torch.equal(value, second[key]), key)

    def test_preflight_and_benchmark(self):
        write_bank(self.dir / "fold/10X_full")
        with (
            mock.patch.object(adapter, "load_encoder", lambda *_args, **_kwargs: tiny_encoder()),
            mock.patch.object(adapter, "protocol_config", lambda *_args: tiny_settings()),
        ):
            check = adapter.preflight_check(ROOT, self.dir, device="cpu", allow_cpu_test=True)
            refused = adapter.preflight_check(ROOT, self.dir, device="cpu")
            phases = adapter.benchmark_phases(0, self.dir / "fold", self.dir, self.dir, "cpu")
        self.assertTrue(check["ok"], check["messages"])
        self.assertFalse(refused["ok"])
        self.assertEqual([p["name"] for p in phases], [p["name"] for p in FROZEN["parts"]])
        self.assertTrue(all(p["sec_per_step"] > 0 and p["peak_gb"] > 0 for p in phases))


@unittest.skipUnless(ORIGINAL_PATH, "cần VHE_ORIGINAL_PATH trỏ tới mã gốc")
class OriginalTrainerTest(TempCase):
    STEPS = 4

    def original_args(self, module, part, settings, start):
        common = {
            "mag": "10X", "ngf": 8, "ndf": 8, "d-type": "both", "proj-backbone": "kaiko_vitb8",
            "proj-head-ch": 16, "proj-input-size": 32, "proj-dual-scale": 1, "proj-shift-jitter": 7,
            "nce-mode": "deep_pool2", "crop": 64, "decay-start": 1.0, "workers": 0, "eval-every": 0,
            "panel-every": 0, "ckpt-every": 0, "grad-ratio-every": 1, "seed": settings["seed"],
            "bank-dir": self.bank, "run-dir": self.dir / f"original_{part['name']}", "iters": self.STEPS,
            "batch": part["batch_size"], "lr": part["lr"], "lambda-nce": part["lambda_nce"],
            "lambda-idt": part["lambda_idt"], "lambda-glass": part["lambda_glass"],
            "lambda-equi": part["lambda_equi"],
        }
        if part["consistency"]:
            common.update({
                "equi-warmup": 100, "equi-mode": "bp_lum_sg_lf", "equi-lf-weight": 0.3, "equi-lf-sigma": 6.0,
                "freeze-bn": 1, "split-backward": 1, "d-chunk-size": 12,
            })
        if start is not None:
            path = self.dir / f"start_{part['name']}.pt"
            torch.save({"G_ema": start}, path)
            common.update({"init-ckpt": path, "init-state-key": "G_ema"})
        return module.build_argparser().parse_args([str(x) for k, v in common.items() for x in (f"--{k}", v)])

    def run_original(self, part, settings, start, noise=0.0):
        import train_fid
        from tools.vs_methods.he_cut import proj_disc

        adapted = proj_disc.ViTBlockHookAdapter(tiny_encoder(), "kaiko-test", True)
        args = self.original_args(train_fid, part, settings, start)
        with mock.patch.object(proj_disc, "_load_encoder_adapter", lambda *a, **k: adapted):
            trainer = train_fid.FidTrainer(args)
        with torch.no_grad():
            for p in trainer.G.parameters():
                p.mul_(1.0 + noise)
        first = copy.deepcopy(trainer.G.state_dict())
        crops = train_fid.BankDataset(self.bank, "train", 64, augment=True, seed=settings["seed"])
        losses = []
        for step in range(self.STEPS):
            items = [crops[step * 4 + i] for i in range(4)]
            losses.append(trainer.step(*(torch.stack([x[k] for x in items]) for k in "AB")))
        return trainer, first, losses, (random.random(), torch.rand(1))

    def test_same_as_original(self):
        sys.path[:0] = ORIGINAL_PATH.split(os.pathsep)
        renamed = {"glass": "glass_reg"}
        settings = tiny_settings(self.STEPS)
        start = None
        for part in settings["parts"]:
            old, first, old_losses, old_random = self.run_original(part, settings, start)
            shaken = self.run_original(part, settings, start, noise=1e-7)[0]
            encoder = tiny_encoder()
            seed_all(settings["seed"], CPU)
            new = PartTrainer(settings, part, CPU, encoder, start)
            self.assertEqual(largest_difference(first, new.G.state_dict()), 0.0)
            loss_by_step = []
            for old_values, (tho, he) in zip(old_losses, make_loader(self.bank, settings, 4, 0, self.STEPS, CPU)):
                values = new.step(tho, he)
                loss_by_step.append(max(abs(v - old_values[renamed.get(k, k)]) for k, v in values.items()))
            self.assertEqual(old_random, (random.random(), torch.rand(1)))
            old_d = {
                k.replace("patch_disc.", "patch.").replace("proj_disc.", "feature.").replace(".ccm.", ".mix."): v
                for k, v in old.D.state_dict().items()
            }
            difference = {
                "G": largest_difference(old.G.state_dict(), new.G.state_dict()),
                "G_ema": largest_difference(old.G_ema.state_dict(), new.ema.state_dict()),
                "D": largest_difference(new.D.state_without_encoder(), old_d),
                "F": largest_difference(old.Fm.state_dict(), new.F.state_dict()),
            }
            rounding = largest_difference(old.G.state_dict(), shaken.G.state_dict())
            moved = largest_difference(first, new.G.state_dict())
            print(f"\n{part['name']}: loss difference by step {loss_by_step}; weights {difference}; "
                  f"original against itself with 1e-7 noise {rounding}; weights moved {moved}; losses {sorted(values)}")
            self.assertLess(loss_by_step[0], 5e-6)
            self.assertLess(max(difference.values()), 1e-4)
            self.assertLess(difference["G"], 0.01 * moved)
            start = {k: v.clone() for k, v in new.ema.state_dict().items()}


if __name__ == "__main__":
    unittest.main()
