import copy
import random

import torch
import torch.nn.functional as F

from model_pkg.discriminator import Discriminator
from model_pkg.losses import LeCam, consistency_loss, d_loss, g_loss, glass_loss, nce_loss
from model_pkg.match_critic import (
    anchor_loss,
    build_critic,
    make_anchors,
    match_ramp,
    new_critic_generator,
    perturb,
    rank_loss,
)
from model_pkg.networks import PatchSampleMLP, ResnetGenerator, batch_norms, running_stats_untouched, update_ema
from shared.device import autocast, rng_state, set_rng_state

TURNS = ((1, False), (2, False), (3, False), (0, True), (1, True), (2, True), (3, True))


def turn(x, choice):
    k, flip = choice
    x = torch.rot90(x, k, (-2, -1))
    return (torch.flip(x, (-1,)) if flip else x).contiguous()


def turn_back(x, choice):
    k, flip = choice
    x = torch.flip(x, (-1,)) if flip else x
    return torch.rot90(x, -k, (-2, -1)).contiguous()


def frozen_copy(net):
    return copy.deepcopy(net).eval().requires_grad_(False)


class PartTrainer:
    def __init__(self, settings, part, device, encoder, start_state=None):
        self.settings = settings
        self.part = part
        self.device = device
        self.warm = start_state is not None
        gen = ResnetGenerator(settings["ngf"], settings["n_blocks"])
        if self.warm:
            gen.load_state_dict(start_state)
        self.G = gen.to(device)
        self.D = Discriminator(settings, encoder).to(device)
        self.F = PatchSampleMLP(self.G.nce_channels).to(device)
        self.ema = frozen_copy(self.G)
        self.reference = frozen_copy(self.G) if part["consistency"] else None
        self.lecam = LeCam(settings["lecam_decay"])
        self.optimizers = {
            name: torch.optim.Adam(params, lr=part["lr"], betas=(settings["beta1"], settings["beta2"]))
            for name, params in (
                ("G", self.G.parameters()),
                ("D", self.D.trainable()),
                ("F", self.F.parameters()),
            )
        }
        self.critic = None
        self.match_rng = None
        if "lambda_match" in part:
            if self.reference is None:
                raise ValueError(f"Match stage {part['name']} requires consistency=True.")
            self.critic = build_critic(settings["seed"], device)
            self.match_rng = new_critic_generator(settings["seed"])
            self.set_critic_trainable(False)
            self.optimizers["C"] = torch.optim.Adam(
                self.critic.parameters(), lr=part["match_lr"], betas=(settings["beta1"], settings["beta2"])
            )
        self.step_count = 0

    def autocast(self):
        return autocast(self.device, torch.bfloat16, self.settings["precision"] == "bf16")

    def step(self, tho, he):
        self.G.train()
        if self.part["consistency"]:
            for m in batch_norms(self.G):
                m.eval()
            losses = self.step_consistency(tho, he)
        else:
            losses = self.step_joint(tho, he)
        decay = self.settings["ema_decay"]
        if not self.warm:
            decay = min(decay, (1.0 + self.step_count) / (10.0 + self.step_count))
        update_ema(self.ema, self.G, decay)
        self.step_count += 1
        return {k: float(v.detach()) for k, v in losses.items()}

    def step_joint(self, tho, he):
        part = self.part
        with self.autocast():
            fake, tho_feats = self.G.forward_with_feats(tho)
            with running_stats_untouched(self.G):
                same, he_feats = self.G.forward_with_feats(he)
        losses = self.train_discriminator(he, fake.detach())
        with self.autocast():
            losses["g_gan"] = g_loss(self.D(fake))
            losses["nce"] = self.nce(fake, tho_feats)
            losses["nce_idt"] = self.nce(same, he_feats)
        total = (
            self.settings["lambda_gan"] * losses["g_gan"]
            + part["lambda_nce"] * losses["nce"]
            + part["lambda_idt"] * losses["nce_idt"]
        )
        glass = glass_loss(fake, tho)
        if glass is not None:
            losses["glass"] = glass
            total = total + part["lambda_glass"] * glass
        self.clear_gradients("G", "F")
        total.backward()
        self.optimizers["G"].step()
        self.optimizers["F"].step()
        return losses

    def step_consistency(self, tho, he):
        part = self.part
        choice = TURNS[random.randrange(len(TURNS))]
        self.clear_gradients("G", "F")
        with torch.no_grad(), self.autocast():
            fake, tho_feats = self.G.forward_with_feats(tho)
        losses = self.train_discriminator(he, fake)
        if self.critic is not None:
            losses.update(self.train_critic(tho, he))
        leaf = fake.float().requires_grad_(True)
        with self.autocast():
            losses["g_gan"] = g_loss(self.D(leaf))
        (self.settings["lambda_gan"] * losses["g_gan"]).backward()
        with self.autocast():
            losses["nce"] = self.nce(leaf, tho_feats)
        if self.critic is not None:
            before_nce = leaf.grad.detach().clone()
        (part["lambda_nce"] * losses["nce"]).backward()
        if self.critic is not None:
            nce_grad_norm = (leaf.grad - before_nce).norm()
        glass = glass_loss(leaf, tho)
        if glass is not None:
            losses["glass"] = glass
            (part["lambda_glass"] * glass).backward()
        equi = self.consistency(leaf, tho, choice)
        if equi is not None:
            losses["equi"] = equi
            ramp = min(1.0, (self.step_count + 1) / part["equi_warmup"])
            (part["lambda_equi"] * ramp * equi).backward()
        if self.critic is not None:
            match_loss, match_ratio = self.match_step(leaf, tho, nce_grad_norm)
            losses["match"] = match_loss
            losses["match_grad_ratio"] = match_ratio
        self.backward_through_generator(tho, leaf.grad)

        with torch.no_grad(), self.autocast():
            same, he_feats = self.G.forward_with_feats(he)
        leaf = same.float().requires_grad_(True)
        with self.autocast():
            losses["nce_idt"] = self.nce(leaf, he_feats)
        (part["lambda_idt"] * losses["nce_idt"]).backward()
        self.backward_through_generator(he, leaf.grad)
        self.optimizers["G"].step()
        self.optimizers["F"].step()
        return losses

    def train_discriminator(self, he, fake):
        n = he.shape[0]
        self.D.set_trainable(True)
        with self.autocast():
            outs = [o.float() for o in self.D(torch.cat([he, fake.to(he.dtype)]))]
        real, fake = [o[:n] for o in outs], [o[n:] for o in outs]
        losses = {"d": d_loss(real, fake), "lecam": self.lecam(real, fake)}
        self.clear_gradients("D")
        (losses["d"] + self.settings["lambda_lecam"] * losses["lecam"]).backward()
        self.optimizers["D"].step()
        self.D.set_trainable(False)
        return losses

    def set_critic_trainable(self, flag):
        self.critic.train(flag)
        for p in self.critic.parameters():
            p.requires_grad_(flag)

    def train_critic(self, tho, he):
        self.set_critic_trainable(True)
        anchor_src, anchor_out, target, valid, weight = make_anchors(he.float(), self.match_rng)
        anchor_logits = self.critic(anchor_src, perturb(anchor_out, self.match_rng))
        c_anchor = anchor_loss(anchor_logits, target, valid, weight)
        with torch.no_grad(), self.autocast():
            ref_out = self.reference(tho)
        c_rank = rank_loss(self.critic, perturb(ref_out.float(), self.match_rng), tho.float(), self.match_rng)
        terms = []
        if c_anchor is not None:
            terms.append(c_anchor)
        if c_rank is not None:
            terms.append(0.5 * c_rank)
        self.clear_gradients("C")
        if terms:
            sum(terms).backward()
            self.optimizers["C"].step()
        self.set_critic_trainable(False)
        zero = torch.zeros((), device=self.device)
        return {
            "c_anchor": c_anchor if c_anchor is not None else zero,
            "c_rank": c_rank if c_rank is not None else zero,
        }

    def match_step(self, leaf, tho, nce_grad_norm):
        self.set_critic_trainable(False)
        ramp = match_ramp(self.step_count, self.part)
        zero = torch.zeros((), device=self.device)
        if ramp == 0.0:
            with torch.no_grad():
                loss = rank_loss(self.critic, perturb(leaf.detach(), self.match_rng), tho.float(), self.match_rng)
            return (loss if loss is not None else zero), zero
        loss = rank_loss(self.critic, perturb(leaf, self.match_rng), tho.float(), self.match_rng)
        if loss is None:
            return zero, zero
        before = leaf.grad.detach().clone()
        (self.part["lambda_match"] * ramp * loss).backward()
        match_norm = (leaf.grad - before).norm()
        ratio = match_norm / nce_grad_norm if float(nce_grad_norm) > 0.0 else zero
        return loss, ratio

    def nce(self, image, source_feats):
        with running_stats_untouched(self.G):
            feats = self.G.encode(image)
        count = self.settings["nce_patches"]
        with torch.no_grad():
            keys, ids = self.F([F.avg_pool2d(f.detach(), 2) for f in source_feats], count)
        queries, _ = self.F([F.avg_pool2d(f, 2) for f in feats], count, ids)
        return nce_loss(queries, keys, image.shape[0], self.settings["nce_tau"])

    def consistency(self, fake, tho, choice):
        n = min(len(tho), max(2, len(tho) // 4))
        with torch.no_grad(), self.autocast():
            turned_back = turn_back(self.G(turn(tho[:n], choice)), choice)
            reference = self.reference(tho[:n])
        return consistency_loss(
            fake[:n], turned_back, reference, tho[:n], self.part["equi_low_weight"], self.part["equi_low_sigma"]
        )

    def backward_through_generator(self, image, gradient):
        with self.autocast():
            out = self.G(image)
        out.backward(gradient.to(out.dtype))

    def clear_gradients(self, *names):
        for name in names:
            self.optimizers[name].zero_grad(set_to_none=True)

    def state(self):
        out = {
            "step": self.step_count,
            "G": self.G.state_dict(),
            "G_ema": self.ema.state_dict(),
            "D": self.D.state_without_encoder(),
            "F": self.F.state_dict(),
            "optimizers": {k: o.state_dict() for k, o in self.optimizers.items()},
            "lecam": {"real": self.lecam.real, "fake": self.lecam.fake},
            "rng": rng_state(self.device),
        }
        if self.critic is not None:
            out["C"] = self.critic.state_dict()
            out["critic_rng"] = self.match_rng.get_state()
        return out

    def restore(self, state):
        self.G.load_state_dict(state["G"])
        self.ema.load_state_dict(state["G_ema"])
        self.D.load_without_encoder(state["D"])
        self.F.load_state_dict(state["F"])
        if self.critic is not None:
            self.critic.load_state_dict(state["C"])
            self.match_rng.set_state(state["critic_rng"].cpu())
        for name, optimizer in self.optimizers.items():
            optimizer.load_state_dict(state["optimizers"][name])
        self.lecam.real, self.lecam.fake = list(state["lecam"]["real"]), list(state["lecam"]["fake"])
        self.step_count = state["step"]
        set_rng_state(state["rng"], self.device)
