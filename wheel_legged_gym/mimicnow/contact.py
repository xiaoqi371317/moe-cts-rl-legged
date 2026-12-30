"""One short, teacher-free calibration for the 0bug's deeply intersecting resets.

Model gradients are useful in rolling contact but cannot reliably differentiate
which side of a triangle mesh PhysX will push a wheel to. Search for a symmetric
feedback law in real resets, then infer its activation from ordinary observations.
Neither a clock nor a privileged input is needed to deploy the controller.
"""

import time

import torch
from torch import nn
from torch.nn import functional as F

from .dynamics import observe, stance, tracking_error
from .policy import ContactRecovery

LENGTH = 88


def wheel_height(s, context):
    """Approximate centre height relative to the same local surface as the reward."""
    _, support = stance(s, context)
    return 0.2 * s[:, 19:20] - support + 0.06


def advance(sim, action, command, history, noise):
    s, context = sim._physics(action)
    obs = observe(s, command, action) + noise
    return s, context, torch.cat((history[:, 25:], obs), 1)


def sensor_noise(sim):
    noise = torch.rand((LENGTH, sim.n, 25), device=sim.device)
    return (noise * 2.0 - 1.0) * sim.noise


@torch.no_grad()
def search(sim, policy, recovery, rounds, limit):
    """Cross-entropy method on ten feedback gains, with stratified assignments."""
    device = sim.device
    groups = max(4, min(32, sim.n // 64))
    mean = sim.command.new_tensor([1.0, 4.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    sigma = sim.command.new_tensor([1.5, 1.7, 2.0, 2.8, 3.0, 2.8, 3.0, 3.0, 3.0, 3.0])
    bound = sim.command.new_tensor([3.4, 5.8, 5.8, 7.0, 7.0, 7.0, 7.0, 9.0, 9.0, 9.0])
    stats = []
    for epoch in range(rounds):
        samples = (torch.randn(groups, 10, device=device) * sigma + mean).clamp(-bound, bound)
        samples[0] = mean
        # Neighbours belong to the same terrain column. Randomly permute all
        # candidates within each block, even when the last block is incomplete.
        blocks = (sim.n + groups - 1) // groups
        assignment = torch.rand(blocks, groups, device=device).argsort(1).flatten()[: sim.n]
        gains = samples[assignment]
        s, xi, cmd, hist = sim.standing_start(0.94)
        score = torch.zeros(sim.n, device=device)
        live = torch.ones_like(score, dtype=torch.bool)
        for tick, noise in enumerate(sensor_noise(sim).unbind(0)):
            obs = hist[:, -25:]
            z = wheel_height(s, xi)
            target = ((limit - z) * 290.0).sigmoid()
            action = recovery.blend(obs, policy(obs, hist), target, gains)
            live &= (s[:, 5] < -0.6) & (s[:, 19] < 2.1) & (s[:, 19] > -0.15)
            if tick > 10:
                track = (-tracking_error(s, cmd).square() * sim.precision).exp().mean(-1)
                balance = (-(1.0 + s[:, 5]) * 65.0).exp()
                planted = ((z - 0.024) * 126.0).sigmoid()
                upright = ((s[:, 19] * 0.2 - 0.091) * 145.0).sigmoid()
                quality = planted.amin(1) + planted.mean(1) + 1.4 * balance + 2.2 * track + 1.25 * upright
                quality -= 0.35 * s[:, 18].square().clamp_max(1.0) + 0.003 * action.square().sum(1)
                quality -= 0.005 * (action - obs[:, -6:]).square().sum(1)
                score += torch.where(live, quality, -4.0) / (LENGTH - 11)
            s, xi, hist = advance(sim, action, cmd, hist, noise)
        quality = score.new_zeros(groups).scatter_reduce_(0, assignment, score, "mean", include_self=False)
        elite = samples[quality.topk(max(2, groups // 5)).indices]
        mean.lerp_(elite.mean(0), 0.65)
        sigma.lerp_(elite.std(0).clamp_min(0.07), 0.6)
        stats.append(torch.stack((quality[0], quality.max())))
        if epoch % 4 == 0:
            print(f"Contact search {epoch + 1}/{rounds} | mean return {quality[0].item():.3f}", flush=True)
    recovery.gains.copy_(mean.reshape(1, 10))
    return torch.stack(stats).tolist()


@torch.no_grad()
def gather(sim, policy, recovery, limit, mix, frames, labels):
    s, xi, cmd, hist = sim.standing_start(0.88)
    stats = sim.command.new_zeros(3)
    for tick, noise in enumerate(sensor_noise(sim).unbind(0)):
        z = wheel_height(s, xi)
        target = ((limit - z) * 290.0).sigmoid()
        obs = hist[:, -25:]
        paired = policy.paired(obs, hist)
        logit = recovery.logits(paired)
        probability = recovery.activation(logit).lerp(target, mix)
        action = recovery.blend(obs, policy.predict(obs, paired), probability, recovery.gains)
        frames[tick].copy_(hist)
        labels[tick].copy_(target)
        if tick >= LENGTH - 15:
            stats[0] += (logit.sigmoid() - target).abs().mean()
            stats[1] += (z.amin(1) < 0.005).float().mean()
            stats[2] += (s[:, 5] > -0.5).float().mean()
        s, xi, hist = advance(sim, action, cmd, hist, noise)
    return stats / 15.0


def fit_gate(sim, policy, recovery, rounds, limit, updates=64, batch=1024):
    """Aggregate four recent batches, annealing away the geometry oracle."""
    device = sim.device
    optimizer = torch.optim.Adam(recovery.gate.parameters(), lr=0.002)
    capacity = min(4, rounds)
    data = torch.empty((capacity, LENGTH, sim.n, 125), device=device)
    labels = torch.empty((capacity, LENGTH, sim.n, 2), device=device)
    values = []
    for epoch in range(rounds):
        mix = max(0.0, 1.0 - epoch / max(1, rounds // 3))
        slot = epoch % capacity
        stats = gather(sim, policy, recovery, limit, mix, data[slot], labels[slot])
        count = min(capacity, epoch + 1) * LENGTH * sim.n
        optimizer.param_groups[0]["lr"] = 0.002 * (1.0 - 0.85 * epoch / rounds)
        running = torch.zeros((), device=device)
        for _ in range(updates):
            ids = torch.randint(count, (batch,), device=device)
            hist = data.view(-1, 125)[ids]
            paired = policy.paired(hist[:, -25:], hist)
            logits = recovery.logits(paired)
            loss = F.binary_cross_entropy_with_logits(logits, labels.view(-1, 2)[ids])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(recovery.gate.parameters(), 2.0)
            optimizer.step()
            running += loss.detach()
        values.append(torch.cat((stats, (running / updates).reshape(1))))
        if (epoch + 1) % 5 == 0 or epoch + 1 == rounds:
            print(
                f"Contact fit {epoch + 1}/{rounds} | mix {mix:.2f} | "
                f"gate MAE {stats[0].item():.3f} | low wheel {stats[1].item():.3f}",
                flush=True,
            )
    metrics = torch.stack(values)
    if not torch.isfinite(metrics).all():
        raise FloatingPointError("Invalid contact fit")
    return metrics.tolist()


def calibrate(sim, policy, *, search_rounds=16, fit_rounds=22, limit=0.01, threshold=1.5):
    start = time.perf_counter()
    recovery = ContactRecovery().to(sim.device)
    recovery.threshold.fill_(threshold)
    search_metrics = search(sim, policy, recovery, search_rounds, limit)
    fit_metrics = fit_gate(sim, policy, recovery, fit_rounds, limit)
    return recovery.eval().requires_grad_(False), {
        "gains": recovery.gains.flatten().tolist(),
        "search_return_mean_best": search_metrics,
        "fit_mae_low_wheel_tip_bce": fit_metrics,
        "physical_steps": (1 + LENGTH) * (search_rounds + fit_rounds) * sim.n,
        "seconds": time.perf_counter() - start,
    }
