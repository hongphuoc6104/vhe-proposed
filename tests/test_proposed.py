import copy
import json
import os
import random
import signal
import sys
import tempfile
import time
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
from model_pkg.match_critic import (
    MatchCritic,
    anchor_loss,
    build_critic,
    choose_anchor_kinds,
    conc_to_rgb,
    make_anchors,
    new_critic_generator,
    perturb,
    rank_loss,
    source_from_tho,
)
from model_pkg.networks import ResnetGenerator
from model_pkg.part_trainer import TURNS, PartTrainer, turn, turn_back
from model_pkg.protocol import FROZEN, milestone_names, protocol_config, settings_for_run, total_steps
from shared.device import seed_all
from shared.verify_env import compare_resume, flatten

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


def synthetic_he(n, size, seed):
    gen = torch.Generator(device="cpu").manual_seed(seed)
    yy = torch.linspace(0.0, 1.0, size).view(1, size, 1)
    xx = torch.linspace(0.0, 1.0, size).view(1, 1, size)
    imgs = []
    for _ in range(n):
        c_h = torch.zeros((size, size), dtype=torch.float32)
        c_e = 0.25 + 0.20 * torch.rand((), generator=gen).item() * torch.ones((size, size))
        for _ in range(18):
            cy = torch.rand((), generator=gen).item()
            cx = torch.rand((), generator=gen).item()
            rad = 0.04 + 0.05 * torch.rand((), generator=gen).item()
            amp = 0.7 + 0.8 * torch.rand((), generator=gen).item()
            blob = torch.exp(-((yy[0] - cy) ** 2 + (xx[0] - cx) ** 2) / (2.0 * rad * rad))
            c_h = c_h + amp * blob
        freq = 3.0 + 4.0 * torch.rand((), generator=gen).item()
        phase = 6.283185 * torch.rand((), generator=gen).item()
        c_e = c_e + 0.18 * torch.sin(freq * 6.283185 * xx[0] + phase) * torch.cos(freq * 3.141592 * yy[0])
        c_h = c_h.clamp(0.0, 1.8)
        c_e = c_e.clamp(0.05, 1.2)
        c = torch.stack([c_h, c_e, torch.zeros_like(c_h)], dim=-1).unsqueeze(0)
        imgs.append(conc_to_rgb(c)[0])
    return torch.stack(imgs, dim=0)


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
        self.assertEqual([p["name"] for p in parts], ["step1_base", "step2_start", "step3_cons", "step3_match"])
        self.assertEqual([p["steps"] for p in parts], [5000, 5000, 2000, 2000])
        self.assertEqual([p["batch_size"] for p in parts], [16, 12, 12, 12])
        self.assertEqual([p["lr"] for p in parts], [2e-4, 5e-5, 5e-5, 5e-5])
        self.assertEqual([p["lambda_nce"] for p in parts], [0.18, 0.12, 0.12, 0.12])
        self.assertEqual([p["lambda_idt"] for p in parts], [0.1, 0.08, 0.08, 0.08])
        self.assertEqual([p["lambda_glass"] for p in parts], [0.5, 0.6, 0.6, 0.6])
        self.assertEqual([p["lambda_equi"] for p in parts], [0.0, 0.0, 5.0, 5.0])
        expected_match = {
            **parts[2],
            "name": "step3_match",
            "start_from": "step2_start",
            "lambda_match": 0.5,
            "match_start": 1000,
            "match_full": 1500,
            "match_lr": 1e-4,
        }
        self.assertEqual(parts[3], expected_match)
        self.assertEqual(total_steps(FROZEN), 14000)
        names = milestone_names(FROZEN)
        self.assertTrue(all(Path(n).name.startswith("gen_") for n in names))
        self.assertEqual(len(names), 8)
        for steps in (1, 3, 4, 6, 2000):
            scaled = settings_for_run(0, 0, "cpu", {"part_steps": steps})["parts"][3]
            self.assertGreaterEqual(scaled["match_start"], 0)
            self.assertGreater(scaled["match_full"], scaled["match_start"])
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
        for stop in (2, 3, 5, 8, 10, 0):
            result = self.runner("resumed").run(stop)
        self.assertEqual(result["last_losses"], full["last_losses"])
        worst = 0.0
        for name in milestone_names(tiny_settings()):
            a, b = (checkpoint.load_generator(self.dir / d / name) for d in ("full", "resumed"))
            worst = max(worst, largest_difference(a, b))
        a, b = (checkpoint.load_latest(self.dir / d, tiny_settings())["trainer"] for d in ("full", "resumed"))
        for net in ("G", "G_ema", "D", "F", "C"):
            worst = max(worst, largest_difference(a[net], b[net]))
        self.assertEqual(a["lecam"], b["lecam"])
        self.assertEqual(a["rng"]["python"], b["rng"]["python"])
        self.assertTrue(torch.equal(a["rng"]["torch"], b["rng"]["torch"]))
        self.assertTrue(torch.equal(a["critic_rng"], b["critic_rng"]))
        self.assertEqual(compare_resume({}, flatten(a), flatten(b)), 0.0)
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
        self.assertTrue((self.dir / "cut/latest_prev.pt").is_file())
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
        self.assertEqual(result["final_step"], 4)
        self.assertTrue((self.dir / "run/step3_match/critic_000001.pt").is_file())
        self.assertIn(self.dir / "run/log.jsonl", adapter.list_return_artifacts(self.dir / "run"))
        critic_frozen = self.dir / "run/step3_match/critic_002000.pt"
        critic_frozen.write_bytes(b"placeholder")
        self.assertIn(critic_frozen, adapter.list_return_artifacts(self.dir / "run"))

    def test_parity_tensors(self):
        encoder = VisionTransformer(img_size=224, patch_size=32, embed_dim=32, depth=4, num_heads=2, num_classes=0)
        with mock.patch.object(adapter, "load_encoder", lambda _dir: encoder.eval().requires_grad_(False)):
            first, second = (adapter.parity_tensors(CPU, self.dir) for _ in range(2))
        kinds = {key.split("_", 1)[0] for key in first}
        self.assertEqual(kinds, {"loss", "gradient", "output"})
        for part in ("step1_base", "step3_cons", "step3_match"):
            self.assertEqual(first[f"gradient_norms_{part}_G"].numel(), len(list(ResnetGenerator().parameters())))
        self.assertEqual(first["gradient_norms_step3_match_C"].numel(), len(list(MatchCritic().parameters())))
        self.assertGreater(float(first["gradient_norms_step3_match_C"].norm()), 0.0)
        for key in ("c_anchor", "c_rank", "match", "match_grad_ratio"):
            self.assertGreater(float(first[f"loss_step3_match_{key}"]), 0.0)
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


class MatchCriticTest(TempCase):
    def runner(self, name, settings):
        return FoldRunner(settings, self.bank, self.dir / name, CPU, tiny_encoder())

    def test_step3_cons_unchanged_with_step3_match_present(self):
        with_match = tiny_settings(steps=3)
        without_match = copy.deepcopy(with_match)
        without_match["parts"] = without_match["parts"][:3]
        res_with = self.runner("with_match", with_match).run(9)
        res_without = self.runner("without_match", without_match).run()
        self.assertEqual(res_with["last_losses"], res_without["last_losses"])
        for name in milestone_names(without_match):
            a = checkpoint.load_generator(self.dir / "with_match" / name)
            b = checkpoint.load_generator(self.dir / "without_match" / name)
            self.assertEqual(largest_difference(a, b), 0.0)
        a = checkpoint.load_latest(self.dir / "with_match", with_match)["trainer"]
        b = checkpoint.load_latest(self.dir / "without_match", without_match)["trainer"]
        self.assertNotIn("C", a)
        self.assertNotIn("C", a["optimizers"])
        self.assertNotIn("critic_rng", a)
        self.assertEqual(compare_resume({}, flatten(a), flatten(b)), 0.0)

    def test_step3_match_branches_from_step2_start(self):
        settings = tiny_settings(steps=3)
        runner = self.runner("branch", settings)
        runner.run(9)
        step2 = checkpoint.load_generator(self.dir / "branch/step2_start/gen_000003.pt")
        step3 = checkpoint.load_generator(self.dir / "branch/step3_cons/gen_000003.pt")
        trainer = runner.make_trainer(3)
        for net in (trainer.G, trainer.ema, trainer.reference):
            self.assertEqual(largest_difference(step2, net.state_dict()), 0.0)
        self.assertGreater(largest_difference(step3, trainer.G.state_dict()), 0.0)

    def test_rng_isolation_when_ramp_is_zero(self):
        settings = tiny_settings(steps=4)
        part_cons = copy.deepcopy(settings["parts"][2])
        part_match = copy.deepcopy(settings["parts"][3])
        part_match["match_start"] = 100
        part_match["match_full"] = 200
        seed_all(settings["seed"], CPU)
        start = ResnetGenerator(settings["ngf"], settings["n_blocks"]).state_dict()
        encoder = tiny_encoder()
        batches = list(make_loader(self.bank, settings, 4, 0, 4, CPU))
        seed_all(settings["seed"], CPU)
        cons = PartTrainer(settings, part_cons, CPU, encoder, copy.deepcopy(start))
        cons_rng_init = (random.getstate(), np.random.get_state(), torch.get_rng_state())
        cons_losses = [cons.step(tho, he) for tho, he in batches]
        cons_rng_end = (random.getstate(), np.random.get_state(), torch.get_rng_state())
        seed_all(settings["seed"], CPU)
        match = PartTrainer(settings, part_match, CPU, encoder, copy.deepcopy(start))
        match_rng_init = (random.getstate(), np.random.get_state(), torch.get_rng_state())
        self.assertEqual(cons_rng_init[0], match_rng_init[0])
        self.assertTrue(np.array_equal(cons_rng_init[1][1], match_rng_init[1][1]))
        self.assertTrue(torch.equal(cons_rng_init[2], match_rng_init[2]))
        critic_init = {k: v.clone() for k, v in match.critic.state_dict().items()}
        match_losses = [match.step(tho, he) for tho, he in batches]
        match_rng_end = (random.getstate(), np.random.get_state(), torch.get_rng_state())
        self.assertEqual(cons_rng_end[0], match_rng_end[0])
        self.assertTrue(np.array_equal(cons_rng_end[1][1], match_rng_end[1][1]))
        self.assertTrue(torch.equal(cons_rng_end[2], match_rng_end[2]))
        for l_cons, l_match in zip(cons_losses, match_losses, strict=True):
            for key, val in l_cons.items():
                self.assertEqual(l_match[key], val)
            self.assertEqual(l_match["match_grad_ratio"], 0.0)
            self.assertIn("c_anchor", l_match)
            self.assertIn("c_rank", l_match)
            self.assertIn("match", l_match)
        self.assertEqual(largest_difference(cons.G.state_dict(), match.G.state_dict()), 0.0)
        self.assertEqual(largest_difference(cons.ema.state_dict(), match.ema.state_dict()), 0.0)
        self.assertEqual(largest_difference(cons.D.state_without_encoder(), match.D.state_without_encoder()), 0.0)
        self.assertEqual(largest_difference(cons.F.state_dict(), match.F.state_dict()), 0.0)
        self.assertGreater(largest_difference(critic_init, match.critic.state_dict()), 0.0)

    def test_resume_step3_match_active_ramp(self):
        settings = tiny_settings(steps=6)
        self.assertEqual(settings["parts"][3]["match_start"], 3)
        self.assertEqual(settings["parts"][3]["match_full"], 4)
        full = self.runner("match_full", settings).run()
        self.runner("match_resumed", settings).run(20)
        resumed = self.runner("match_resumed", settings).run()
        self.assertTrue(full["completed"] and resumed["completed"])
        self.assertEqual(resumed["last_losses"], full["last_losses"])
        a, b = (checkpoint.load_latest(self.dir / d, settings)["trainer"] for d in ("match_full", "match_resumed"))
        self.assertEqual(compare_resume({}, flatten(a), flatten(b)), 0.0)
        self.assertEqual(largest_difference(a["C"], b["C"]), 0.0)
        self.assertTrue(torch.equal(a["critic_rng"], b["critic_rng"]))
        ca = torch.load(self.dir / "match_full/step3_match/critic_000006.pt", map_location="cpu", weights_only=False)
        cb = torch.load(self.dir / "match_resumed/step3_match/critic_000006.pt", map_location="cpu", weights_only=False)
        self.assertEqual(largest_difference(ca["critic"], cb["critic"]), 0.0)

    def test_anchors_labels_and_unedited_pixels(self):
        y = synthetic_he(7, 96, seed=19)
        kinds = ["clean", "sham", "splice", "roll", "erase_h", "add_h", "wrong_source"]
        gen = new_critic_generator(11)
        src, out, tgt, val, weight, details = make_anchors(y, gen, kinds=kinds, return_details=True)
        self.assertEqual(tuple(src.shape), (len(kinds), 2, 96, 96))
        self.assertEqual(tuple(out.shape), (len(kinds), 3, 96, 96))
        self.assertEqual(tuple(tgt.shape), (len(kinds), 1, 12, 12))
        self.assertEqual(tuple(val.shape), (len(kinds), 1, 12, 12))
        self.assertEqual(tuple(weight.shape), (len(kinds), 1, 12, 12))
        masks = details["masks"]
        y_rt = details["y_rt"]
        for i, kind in enumerate(kinds):
            cov = torch.nn.functional.avg_pool2d(masks[i : i + 1], 8, stride=8)[0]
            if kind in ("clean", "sham"):
                self.assertTrue((val[i] == 1.0).all(), kind)
                self.assertTrue((tgt[i] == 0.0).all(), kind)
                if kind == "clean":
                    self.assertTrue(torch.equal(out[i], y_rt[i]))
                else:
                    outside = (masks[i] == 0.0).expand_as(out[i])
                    self.assertTrue(outside.any())
                    self.assertTrue(torch.equal(out[i][outside], y_rt[i][outside]))
            elif kind == "wrong_source":
                self.assertTrue((val[i] == 1.0).all())
                self.assertTrue((tgt[i] == 1.0).all())
                self.assertTrue(torch.equal(out[i], y_rt[i]))
                self.assertFalse(torch.equal(src[i], details["sources"][i]))
            else:
                pos = tgt[i] == 1.0
                self.assertTrue(pos.any(), f"no positive cells for {kind}")
                hidden = kind in ("erase_h", "add_h") and float(details["h_visibility"][i]) < 0.2
                self.assertTrue((val[i][pos] == (0.0 if hidden else 1.0)).all(), kind)
                self.assertTrue((cov[pos] >= 0.25).all(), kind)
                self.assertTrue((tgt[i][cov == 0.0] == 0.0).all(), kind)
                outside = (masks[i] == 0.0).expand_as(out[i])
                self.assertTrue(outside.any(), kind)
                self.assertTrue(torch.equal(out[i][outside], y_rt[i][outside]), kind)
        for batch in (2, 4, 6, 12):
            chosen = choose_anchor_kinds(batch, new_critic_generator(batch))
            safe = sum(k in ("clean", "sham") for k in chosen)
            self.assertGreaterEqual(safe * 2, batch)

    def test_match_loss_gradients_and_edge_cases(self):
        settings = tiny_settings(steps=4)
        part = copy.deepcopy(settings["parts"][3])
        part["match_start"] = 0
        part["match_full"] = 1
        trainer = PartTrainer(settings, part, CPU, tiny_encoder())
        tho = synthetic_he(4, 64, seed=21)
        he = synthetic_he(4, 64, seed=22)
        leaf = synthetic_he(4, 64, seed=23).requires_grad_(True)
        trainer.set_critic_trainable(False)
        gen = new_critic_generator(99)
        loss = rank_loss(trainer.critic, perturb(leaf, gen), tho, gen)
        self.assertIsNotNone(loss)
        loss.backward()
        self.assertTrue(torch.isfinite(leaf.grad).all())
        self.assertGreater(float(leaf.grad.norm()), 0.0)
        self.assertTrue(all(p.grad is None for p in trainer.critic.parameters()))
        self.assertIsNone(rank_loss(trainer.critic, perturb(leaf.detach(), gen), tho[:1], gen))
        glass = torch.ones((2, 3, 64, 64), dtype=torch.float32)
        self.assertIsNone(rank_loss(trainer.critic, glass, glass, gen))
        trainer.step(tho, he)
        self.assertTrue(all(p.grad is None for p in trainer.reference.parameters()))

    def test_critic_params_shape_and_export_reload(self):
        critic = MatchCritic()
        self.assertEqual(sum(p.numel() for p in critic.parameters()), 987841)
        out = critic(torch.zeros(1, 2, 384, 384), torch.zeros(1, 3, 384, 384))
        self.assertEqual(tuple(out.shape), (1, 1, 48, 48))
        settings = tiny_settings(steps=2)
        self.runner("export", settings).run()
        path = self.dir / "export/step3_match/critic_000002.pt"
        self.assertTrue(path.is_file())
        payload = torch.load(path, map_location="cpu", weights_only=False)
        self.assertEqual(set(payload.keys()), {"critic", "step", "stage", "args"})
        self.assertEqual(payload["step"], 2)
        self.assertEqual(payload["stage"], "step3_match")
        self.assertEqual(payload["args"], {"seed": settings["seed"], "fold": settings["fold"], **settings["parts"][3]})
        self.assertTrue(all(v.device.type == "cpu" for v in payload["critic"].values()))
        fresh = MatchCritic()
        fresh.load_state_dict(payload["critic"], strict=True)

    def critic_pairing_loss(self, blank_source, steps=140):
        images = synthetic_he(4, 64, seed=5)
        kinds = ["clean"] * 4 + ["wrong_source"] * 4
        src, out, tgt, val, weight = make_anchors(
            torch.cat([images, images]), new_critic_generator(5), kinds=kinds, sign=torch.ones(8)
        )
        if blank_source:
            src = torch.zeros_like(src)
        critic = build_critic(5, CPU)
        opt = torch.optim.Adam(critic.parameters(), lr=3e-4, betas=(0.5, 0.999))
        for _ in range(steps):
            loss = anchor_loss(critic(src, out), tgt, val, weight)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        return float(loss.detach())

    def test_critic_needs_the_source_to_separate_matched_and_wrong_pairs(self):
        self.assertLess(self.critic_pairing_loss(False), 0.35)
        self.assertGreater(self.critic_pairing_loss(True), 0.68)

    def test_hidden_hematoxylin_edits_are_ignored(self):
        images = synthetic_he(8, 96, seed=23)
        seen = {True: 0, False: 0}
        for seed in range(6):
            _, _, tgt, val, _, details = make_anchors(
                images, new_critic_generator(seed), kinds=["erase_h", "add_h"] * 4, return_details=True
            )
            for i, visible in enumerate((details["h_visibility"] >= 0.2).tolist()):
                counted = bool((tgt[i] * val[i]).sum() > 0)
                seen[visible] += int(counted)
        self.assertGreater(seen[True], 0)
        self.assertEqual(seen[False], 0)

    def test_finished_run_without_critic_file_is_refused(self):
        settings = tiny_settings(steps=2)
        runner = FoldRunner(settings, self.bank, self.dir / "missing_critic", CPU, None)
        for name in milestone_names(settings):
            path = runner.run_dir / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"x")
        with self.assertRaisesRegex(RuntimeError, "critic"):
            runner.result(total_steps(settings), total_steps(settings))


@unittest.skipUnless(ORIGINAL_PATH, "VHE_ORIGINAL_PATH not set")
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
        for part in settings["parts"][:3]:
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
            self.assertLess(loss_by_step[0], 5e-6)
            self.assertLess(max(difference.values()), 1e-4)
            self.assertLess(difference["G"], 0.01 * moved)
            start = {k: v.clone() for k, v in new.ema.state_dict().items()}


if __name__ == "__main__":
    unittest.main()
