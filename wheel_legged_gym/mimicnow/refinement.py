"""Optional on-policy correction in PhysX for imperfect world-model contact derivatives.

Roll out only the student's own controller. Its frozen initial EMA is a weak
anchor. Neither the old CTS controller nor any evaluation trajectories enter
this module. The value function receives training-only simulator features.
"""

import math
from copy import deepcopy
from dataclasses import asdict, dataclass

import torch
from torch import nn

from .dynamics import CONTEXT, STATE, features, observe, tracking_error
from .learner import Update
from .policy import from_checkpoint


@dataclass
class RefinementConfig:
    length: int = 20
    minibatches: int = 3
    epochs: int = 3
    warmup: int = 6
    gamma: float = 0.99
    lam: float = 0.96
    noise: float = 0.86
    leg_noise: float = 1.0
    balance: float = 1.17
    acceleration: float = 0.88
    vertical: float = 0.0
    level: float = 0.0
    anchor: float = 0.001
    kl: float = 0.010
    lr: float = 0.000045
    ema: float = 0.10
    paired: bool = True
    contrast: float = 0.92
    motion: float = 1.0
    speed: float = 1.65
    parallel_pairs: bool = False
    wheel_range: float = 2.5
    leg_range: float = 2.5
    drive_bias: float = 0.0
    travel: bool = False
    batch_resets: bool = False
    tune_contact: bool = False
    obstacles: bool = False


def advantages(reward, value, last, done, failed, valid, gamma, lam, contrast=0.0):
    """Reset GAE at trial boundaries. A time limit isn't a zero-value failure."""
    future = torch.cat((value[1:], last.unsqueeze(0)))
    # A time-limit reset overwrites the next observation with a fresh start.
    # Bootstrap from the last valid state's estimate at this one boundary.
    future = torch.where(done, value, future)
    delta = reward + gamma * (~failed) * future - value
    adv = torch.empty_like(delta)
    acc = 0.0
    for t in reversed(range(len(reward))):
        acc = delta[t] + (gamma * lam) * (~done[t]) * acc
        adv[t] = acc
    targets = adv + value
    if contrast:
        # For each pair, compare returns only as long as both members are
        # still on the same trial. Value regression uses the separate targets.
        a, b = adv.chunk(2, 1)
        left, right = done.chunk(2, 1)
        same = ~(left | right)
        same = torch.cat((torch.ones_like(same[:1]), same[:-1]), 0).float().cumprod(0)
        adv = adv - contrast * torch.cat((same * b, same * a), 1)
    weight = valid.float()
    count = weight.sum().clamp_min(1.0)
    adv = (adv - (adv * weight).sum() / count) * weight
    adv = adv / (adv.square().sum() / count).sqrt().clamp_min(1e-5)
    return targets, adv.clamp(-4.0, 4.0)


def rollout_rewards(states, after, context, commands, history, action, torque, failed, precision, cfg):
    """Dense proxy in the original physical units. Final scoring always uses LeggedRobot."""
    error = tracking_error(after, commands).square()
    track = (-error * precision).exp()
    tilt = (100.0 * after[..., 3:5].square().sum(-1)).clamp_max(1.0)
    spin = (3.2 * after[..., :2].square().sum(-1)).clamp_max(1.0)
    vz = after[..., 18].square().clamp_max(1.0)
    prev, prev2 = history[..., -6:], history[..., -31:-25]
    rate = 0.01 * (action - prev).square().sum(-1)
    jerk = action - 2 * prev + prev2
    smooth = 0.01 * (jerk[..., :2].square() + jerk[..., 3:5].square()).sum(-1)
    # At dt=.01 and velocity scale .05, the stock acceleration cost has unit gain here.
    change = (after[..., 10:16] - states[..., 10:16]).square().sum(-1).clamp_max(1.0)
    q = after[..., 6:10] + context[..., :4]
    hip = torch.stack((q[..., 0], -q[..., 2]), -1) + 0.2
    knee = torch.stack((q[..., 1], -q[..., 3]), -1) + 0.4 + math.pi * 0.5
    phi = hip + torch.atan2(0.208 * knee.sin(), 0.175 + 0.208 * knee.cos())
    stance = (phi[..., 0] - phi[..., 1]).square().clamp_max(1.0)
    raw = 1.15 * track.sum(-1) + (-0.4 * error[..., :2]).exp().sum(-1) - 2.0
    if cfg.motion:
        follow, turn, height = track.unbind(-1)
        cost_v, cost_w = error[..., :2].unbind(-1)
        more = cfg.speed * follow + 1.48 * turn + 1.2 * height
        more += 1.42 * ((-0.58 * cost_v).exp() - 1.0) + 1.12 * ((-0.45 * cost_w).exp() - 1.0)
        more += 0.30 * follow * turn * height
        raw = raw.lerp(more, cfg.motion)
    raw -= cfg.balance * (tilt + spin + vz)
    raw -= stance + 0.0001 * torque.square().sum(-1) + cfg.acceleration * change
    if cfg.vertical or cfg.level:
        raw -= cfg.vertical * vz + cfg.level * (1.0 - (-2.4 * tilt).exp())
    raw -= rate.clamp_max(1.0) + smooth.clamp_max(1.0)
    metrics = torch.cat(
        (
            track.mean((0, 1)),
            torch.stack((raw.mean(), tilt.mean(), spin.mean(), failed.float().mean(), change.mean())),
        )
    )
    value = 0.025 * (raw + 0.5) - 0.45 * failed
    if cfg.obstacles:
        # Retain sensitivity to large changes beyond the capped balance costs.
        excursion = after[..., 3:5].square().sum(-1)
        risk = ((excursion - 0.02).clamp_min(0.0) * 4.0).clamp_max(2.0)
        rate = after[..., :2].square().sum(-1)
        risk += 0.28 * (rate - 0.35).clamp(0, 1)
        target = 0.5 * commands[..., 0]
        forward = -after[..., 16] * target.sign()
        gap = (target.abs() - forward).clamp(0, 1.6) * (target.abs() > 0.25)
        value = value - 0.025 * (1.35 * risk + 0.62 * gap) - 0.32 * failed
    return value, metrics


def cached_prediction(policy, history, tune_contact=False):
    """Cache frozen inputs and gate once per real transition, outside PPO epochs.

    When the gate is active, the new mean minus the old mean is exactly the
    difference in unblended means multiplied by the unblocked fraction.
    """
    obs, pair = policy.inputs(history[:, -25:], history)
    raw = policy.predict(obs, pair)
    gate = policy.recovery
    if gate is None:
        applied = raw
        available = torch.ones_like(raw)
    else:
        activation = gate.activation(gate.logits(pair))
        applied = gate.blend(obs, raw, activation, gate.gains)
        if tune_contact:
            # When the gate may move, the likelihood ratio must use the
            # complete old and new Gaussian means, including the blend.
            raw = applied
            available = torch.ones_like(raw)
        else:
            available = (1.0 - activation).unsqueeze(-1).expand(-1, -1, 3).flatten(1)
    paired = pair.reshape(2, len(history), 125).transpose(0, 1).flatten(1)
    return torch.cat((obs, paired, raw, available, applied), 1)


def cached_raw(policy, obs, pair, tune_contact=False):
    paired = pair.reshape(-1, 2, 125).transpose(0, 1).reshape(-1, 5, 25)
    action = policy.predict(obs, paired)
    return policy.recovery(obs, action, paired) if tune_contact else action


class Rollout:
    def __init__(self, sim, policy, world, cfg, capture):
        if cfg.parallel_pairs and (not cfg.paired or sim.n % 2):
            raise ValueError("Parallel pairs require paired returns and an even robot count")
        self.sim, self.policy, self.world, self.cfg = sim, policy, world, cfg
        self.trial_length = (28 if cfg.travel else 20) * cfg.length
        self.command_length = (10 if cfg.travel else 8) * cfg.length
        if cfg.travel:
            e = sim.env
            rough = e.terrain_family_names.index("rough_slope")
            self.rough = torch.unique(e.terrain_types[sim.family == rough])
            self.stairs = None
            if cfg.obstacles:
                family = e.terrain_family_names.index("stairs_up")
                self.stairs = torch.unique(e.terrain_types[sim.family == family])
        self.s, self.xi, self.cmd, self.h = sim.standing_start(0.88)
        self.age = torch.randint(0, 20, (sim.n,), device=sim.device) * cfg.length
        self.low = torch.zeros_like(self.age)
        self.neutral = torch.zeros_like(self.age, dtype=torch.bool)
        leg = cfg.leg_noise
        self.std = sim.command.new_tensor([0.09 * leg, 0.115 * leg, 0.30] * 2) * cfg.noise
        self.command_scale = sim.command.new_tensor([8.0, 1.0, 0.5])
        self.steps = 1
        self.predict = Update(lambda h: cached_prediction(policy, h, cfg.tune_contact), capture)
        self.capture_ticks = capture and cfg.batch_resets and hasattr(sim, "substep")
        if self.capture_ticks:
            self.control = Update(self._control, True)
            self.feedback = Update(self._feedback, True)
            self.transition = Update(self._transition, True)

    def critic_input(self, s, xi, h, cmd):
        f = features(s, xi, h[..., -6:], self.world.center, self.world.scale)
        e = tracking_error(s, cmd)
        err = torch.stack(
            [s[..., 3].abs() * 25, s[..., 4].abs() * 25, s[..., 0].abs() * 6, s[..., 1].abs() * 6], -1
        )
        avg = h.unflatten(-1, (5, 25))[..., :19].mean(-2)
        return torch.cat([f, cmd, e, (-e.square() * self.sim.precision).exp(), err, avg], -1).clamp(-6, 6)

    def current_input(self):
        return self.critic_input(self.s, self.xi, self.h, self.cmd)

    def _align(self):
        """The odd member carries the trial forward and seeds both signs."""
        sim = self.sim
        e = sim.env
        dofs = e.dof_state.view(sim.n, 6, 2)
        sim._place(sim.ids[::2], e.root_states[1::2], dofs[1::2])
        for x in (
            sim.qvel,
            sim.level,
            e.env_origins,
            self.s,
            self.xi,
            self.cmd,
            self.h,
            self.age,
            self.low,
            self.neutral,
        ):
            x[::2].copy_(x[1::2])

    def _parallel(self, sigma, noise, sensor, requests, switches):
        noise = torch.stack((noise, -noise), 2).flatten(1, 2)
        shared = (x.repeat_interleave(2, 1) for x in (sensor, requests, switches))
        samples = self._branch(sigma, noise, *shared)

        # advantages() expects the two signs in separate halves. Only the
        # bootstrap inputs lack a time axis. The logging summary is scalar per metric.
        def halves(x, dim):
            return x.unflatten(dim, (-1, 2)).transpose(dim, dim + 1).flatten(dim, dim + 1)

        batch = [halves(x, 0 if i == 3 else 1) for i, x in enumerate(samples[:-1])]
        return (*batch, samples[-1])

    @torch.no_grad()
    def collect(self, sigma):
        sim, length = self.sim, self.cfg.length
        if self.cfg.parallel_pairs:
            self._align()
        shape = (length, sim.n // 2 if self.cfg.parallel_pairs else sim.n)
        noise = torch.randn(*shape, 6, device=sim.device)
        sensor = (2 * torch.rand(*shape, 25, device=sim.device) - 1) * sim.noise
        requests = (torch.rand(*shape, 3, device=sim.device) - 0.5) * self.command_scale
        requests[:, :, 2] += 0.75
        drop_v = 0.215 if self.cfg.travel else 0.34 - 0.12 * self.cfg.motion
        drop_yaw = 0.54 if self.cfg.travel else 0.34 + 0.08 * self.cfg.motion
        frequency = 0.38 if self.cfg.travel else 0.66
        if self.cfg.obstacles:
            drop_v, drop_yaw, frequency = 0.18, 0.39, 0.58
        requests[:, :, 0] *= torch.rand_like(requests[:, :, 0]) > drop_v
        requests[:, :, 1] *= torch.rand_like(requests[:, :, 1]) > drop_yaw
        switches = torch.rand(*shape, device=sim.device) < frequency
        if self.cfg.parallel_pairs:
            return self._parallel(sigma, noise, sensor, requests, switches)
        if not self.cfg.paired:
            return self._branch(sigma, noise, sensor, requests, switches)
        # Pair both signs on the same randomized robot and terrain. Restore
        # its root, joint buffers, history and simulation bookkeeping. The
        # internal contact solver is still stochastic.
        e = sim.env
        root, dof = e.root_states.clone(), e.dof_state.view(sim.n, 6, 2).clone()
        qvel = sim.qvel.clone()
        level, origin = sim.level.clone(), e.env_origins.clone()
        state = self.s, self.xi, self.cmd, self.h, self.age.clone(), self.low, self.neutral
        plus = self._branch(sigma, noise, sensor, requests, switches)
        sim._place(sim.ids, root, dof)
        sim.qvel.copy_(qvel)
        sim.level.copy_(level)
        e.env_origins.copy_(origin)
        self.s, self.xi, self.cmd, self.h, self.age, self.low, self.neutral = state
        minus = self._branch(sigma, -noise, sensor, requests, switches)
        # Only the end-state value input has no time axis.
        batch = [
            torch.cat((a, b), 0 if i == 3 else 1) for i, (a, b) in enumerate(zip(plus[:-1], minus[:-1]))
        ]
        return (*batch, (plus[-1] + minus[-1]) * 0.5)

    def _control(self, history, noise, sigma, neutral):
        packet = cached_prediction(self.policy, history, self.cfg.tune_contact)
        action = (packet[:, -6:] + noise * sigma).clamp(-self.policy.bound, self.policy.bound)
        action.masked_fill_(neutral[:, None], 0.0)
        torque = self.sim._torques(self.sim.action_gain * action)
        return torch.cat((packet[:, :-6], action, torque), 1)

    def _feedback(self, action):
        self.sim.measure_joints()
        return self.sim._torques(self.sim.action_gain * action)

    def _transition(self, action, age, low, command, neutral, history, sensor, request, switch, retired):
        self.sim.measure_joints()
        after, xi = self.sim.measure_body()
        state = self._advance(
            after, action, age, low, command, neutral, history, sensor, request, switch, retired
        )
        h, cmd, age, low, failed, done = state
        flags = torch.stack((age, low, failed, done), 1).float()
        return torch.cat((after, xi, h, cmd, flags), 1)

    def _advance(self, after, action, age, low, command, neutral, history, sensor, request, switch, retired):
        age = age + 1
        low = (low + 1) * (after[:, 19] < 0.42)
        failed = (after[:, 5] > -0.65) | (after[:, 19] < -0.15) | (after[:, 19] > 2.25) | (low >= 65)
        done = (age >= self.trial_length) | failed | retired
        change = (age % self.command_length == 0) & switch
        cmd = torch.where((done | change)[:, None], request, command)
        ob = observe(after, cmd, action) + sensor
        h = torch.where(neutral[:, None], ob.repeat(1, 5), torch.cat((history[:, 25:], ob), 1))
        return h, cmd, age, low, failed, done

    def _branch(self, sigma, noise, sensor, requests, switches):
        sim, length = self.sim, self.cfg.length
        data = []
        initial = self.s
        retired = torch.zeros_like(self.neutral)
        for t in range(length):
            inputs = (
                self.age,
                self.low,
                self.cmd,
                self.neutral,
                self.h,
                sensor[t],
                requests[t],
                switches[t],
                retired,
            )
            if self.capture_ticks:
                # Fuse tensor operations before, between and after the two
                # PD substeps. Only contiguous torque arrays reach Isaac Gym.
                packet = self.control(self.h, noise[t], sigma, self.neutral)
                action = packet[:, -12:-6].contiguous()
                torque = packet[:, -6:].contiguous()
                cache = packet[:, :-12]
                sim.substep(torque)
                sim.substep(self.feedback(action))
                sim.env.gym.refresh_actor_root_state_tensor(sim.env.sim)
                out = self.transition(action, *inputs)
                after, xi, h, cmd, flags = out.split((STATE, CONTEXT, 125, 3, 4), 1)
                self.age, self.low, failed, done = flags.long().unbind(1)
                failed, done = failed.bool(), done.bool()
            else:
                packed = self.predict(self.h)
                cache = packed[:, :-6]
                action = (packed[:, -6:] + noise[t] * sigma).clamp(-self.policy.bound, self.policy.bound)
                action.masked_fill_(self.neutral[:, None], 0.0)
                torque = sim._torques(sim.action_gain * action)
                after, xi = sim._physics(action)
                h, cmd, self.age, self.low, failed, done = self._advance(after, action, *inputs)
            self.steps += 1
            data.append(
                (cache, self.h, self.xi, self.cmd, after, torque, action, failed, done, ~self.neutral)
            )
            self.h, self.cmd, self.s, self.xi, self.neutral = h, cmd, after, xi, done
            if self.cfg.batch_resets and t + 1 < length:
                # Do not synchronize for a variable-length ID list on every
                # tick. Failed robots run neutral actions until the boundary.
                # Mask those ticks out of both objectives and truncate GAE.
                retired = done
                continue
            ids = done.nonzero().flatten()
            if len(ids):
                if self.cfg.travel:
                    sim.place_standing(ids, 0.88, self.rough, self.cmd[ids, 0], self.stairs)
                else:
                    sim.place_standing(ids, 0.88)
                self.age[ids] = 0
                self.low[ids] = 0
        cached, h, xi, c, sp, tau, u, failed, done, valid = (torch.stack(items) for items in zip(*data))
        states = torch.cat((initial[None], sp[:-1]))
        values = self.critic_input(states, xi, h, c)
        r, stats = rollout_rewards(states, sp, xi, c, h, u, tau, failed, sim.precision, self.cfg)
        return cached, noise, values, self.current_input(), r, done, failed, valid, stats


class PhysicalRefinement:
    """Use clipped PPO updates and paired returns to refine this run’s EMA in PhysX."""

    def __init__(self, sim, world, initial, cfg, graphs):
        self.cfg = cfg
        self.device = sim.command.device
        gpu = self.device.type == "cuda"
        capture = gpu and graphs
        self.policy_config = dict(
            initial["policy_config"],
            wheel_range=cfg.wheel_range,
            leg_range=cfg.leg_range,
            drive_bias=cfg.drive_bias,
        )
        self.actor, _ = from_checkpoint({**initial, "policy_config": self.policy_config}, self.device)
        # The response transform stays frozen. By default only the residual MLP learns.
        self.actor.requires_grad_(False)
        self.actor.net.requires_grad_(True)
        self.ema = deepcopy(self.actor).requires_grad_(False)
        self.reference = deepcopy(self.actor).requires_grad_(False)
        if cfg.tune_contact and self.actor.recovery is None:
            raise ValueError("--refine-contact requires calibrated starting weights. Specify --contact-at.")
        self.bank = Rollout(sim, self.actor, world, cfg, capture)
        dim = self.bank.current_input().shape[-1]
        self.value = nn.Sequential(
            nn.Linear(dim, 256),
            nn.ELU(),
            nn.Linear(256, 192),
            nn.ELU(),
            nn.Linear(192, 128),
            nn.ELU(),
            nn.Linear(128, 1),
        ).to(self.device)
        self.lr = cfg.lr
        self.rate = sim.command.new_tensor(cfg.lr) if gpu else cfg.lr
        opts = {"fused": True, "capturable": True} if gpu else {}
        self.policy_opt = torch.optim.Adam(self.actor.net.parameters(), lr=self.rate, **opts)
        if cfg.tune_contact:
            gate = self.actor.recovery
            self.gate_rate = self.rate * 0.24
            self.policy_opt.add_param_group(
                {"params": gate.gate.requires_grad_(True).parameters(), "lr": self.gate_rate}
            )
            # Keep gains registered as a buffer for compatibility with the deployment format.
            self.policy_opt.add_param_group({"params": [gate.gains.requires_grad_(True)], "lr": 0.001})
        self.value_opt = torch.optim.Adam(self.value.parameters(), lr=0.0015, **opts)
        self.fit = Update(self._fit, capture)
        self.iteration = 0

    def weights(self):
        # The gate and command response remain separate fields in the deployment format.
        def core(model):
            return {
                k: v for k, v in model.state_dict().items() if not k.startswith(("recovery.", "response."))
            }

        data = {"policy": core(self.actor), "ema": core(self.ema), "policy_config": self.policy_config}
        if self.cfg.tune_contact:
            data.update(
                contact=self.ema.recovery.state_dict(), live_contact=self.actor.recovery.state_dict()
            )
        return data

    def state(self):
        return {
            "config": asdict(self.cfg),
            "iteration": self.iteration,
            "lr": self.lr,
            "reference": self.reference.net.state_dict(),
            "reference_contact": self.reference.recovery.state_dict() if self.cfg.tune_contact else None,
            "value": self.value.state_dict(),
            "policy_opt": self.policy_opt.state_dict(),
            "value_opt": self.value_opt.state_dict(),
        }

    def restore(self, checkpoint):
        saved = checkpoint["refinement"]
        if self.cfg != RefinementConfig(**saved["config"]):
            raise ValueError("Resume with the same physics refinement settings")
        self.iteration = saved["iteration"]
        # EMA was initialized from the averaged weights. Restore the live state separately.
        live, _ = from_checkpoint(checkpoint, self.device, live=True)
        self.actor.net.load_state_dict(live.net.state_dict())
        self.reference.net.load_state_dict(saved["reference"])
        if self.cfg.tune_contact:
            self.actor.recovery.load_state_dict(live.recovery.state_dict())
            self.reference.recovery.load_state_dict(saved["reference_contact"])
        self.value.load_state_dict(saved["value"])
        self.policy_opt.load_state_dict(saved["policy_opt"])
        self.value_opt.load_state_dict(saved["value_opt"])
        self._rate(saved["lr"])

    def _rate(self, value):
        self.lr = value
        if self.device.type == "cuda":
            self.rate.fill_(value)
            self.policy_opt.param_groups[0]["lr"] = self.rate
        else:
            self.policy_opt.param_groups[0]["lr"] = value
        if self.cfg.tune_contact:
            if torch.is_tensor(self.gate_rate):
                self.gate_rate.fill_(0.24 * value)
            else:
                self.gate_rate = 0.24 * value
            self.policy_opt.param_groups[1]["lr"] = self.gate_rate

    def _fit(self, cache, z, x, valid, advantages, returns, sigma, learn=True):
        cfg = self.cfg
        inputs = [v.flatten(0, 1) for v in (cache, z, x, valid, advantages, returns)]
        if cfg.anchor:
            with torch.no_grad():
                ref = cached_raw(self.reference, inputs[0][:, :25], inputs[0][:, 25:275], cfg.tune_contact)
        stat = cache.new_zeros(4)
        for _ in range(cfg.epochs):
            order = torch.randperm(len(inputs[0]), device=self.device)
            for ids in order.chunk(cfg.minibatches):
                packed, noise, f, ok, adv, target = (y[ids] for y in inputs)
                ob, pair, old, available = packed.split((25, 250, 6, 6), 1)
                new = cached_raw(self.actor, ob, pair, cfg.tune_contact)
                # Ratio of two Gaussian densities with fixed diagonal covariance,
                # evaluated on the sampled pre-clamp action.
                move = (new - old) * available / sigma
                kl = 0.5 * move.square().sum(-1)
                ratio = ((move * noise).sum(-1) - kl).clamp(-10.0, 10.0).exp()
                pi = -torch.minimum(ratio * adv, ratio.clamp(0.8, 1.2) * adv).mean()
                if cfg.anchor:
                    pi += cfg.anchor * (((new - ref[ids]) * available).square().sum(1) * ok).mean()
                loss = ((self.value(f).squeeze(-1) - target).square() * ok).mean()
                self.policy_opt.zero_grad(set_to_none=True)
                self.value_opt.zero_grad(set_to_none=True)
                (pi + loss).backward()
                norm = nn.utils.clip_grad_norm_(self.actor.net.parameters(), 0.5)
                nn.utils.clip_grad_norm_(self.value.parameters(), 1.0)
                if cfg.tune_contact:
                    nn.utils.clip_grad_norm_(self.actor.recovery.gate.parameters(), 0.045)
                    nn.utils.clip_grad_norm_([self.actor.recovery.gains], 0.12)
                if learn:
                    self.policy_opt.step()
                self.value_opt.step()
                stat += torch.stack((pi.detach(), loss.detach(), kl.mean().detach(), norm))
        return stat / (cfg.epochs * cfg.minibatches)

    def update(self, progress):
        cfg = self.cfg
        sigma = self.bank.std * (1.0 - 0.28 * progress)
        cached, noise, x, end, r, done, failed, ok, info = self.bank.collect(sigma)
        with torch.no_grad():
            v = self.value(x).squeeze(-1)
            boot = self.value(end).squeeze(-1)
            targets, adv = advantages(
                r, v, boot, done, failed, ok, cfg.gamma, cfg.lam, cfg.contrast if cfg.paired else 0.0
            )
        args = cached, noise, x, ok, adv, targets, sigma
        if self.iteration < cfg.warmup:
            stat = self._fit(*args, learn=False)
        else:
            stat = self.fit(*args)
            kl = stat[2].item()
            if not math.isfinite(kl):
                raise FloatingPointError("Non-finite KL in physical refinement")
            if kl > 1.4 * cfg.kl:
                self._rate(max(2.0e-6, self.lr * 0.78))
            elif kl < 0.65 * cfg.kl:
                self._rate(min(cfg.lr * 12, self.lr * 1.2))
        with torch.no_grad():
            torch._foreach_lerp_(list(self.ema.net.parameters()), list(self.actor.net.parameters()), cfg.ema)
            if cfg.tune_contact:
                contact = self.actor.recovery
                target = self.ema.recovery
                contact.gains.clamp_(-8.0, 8.0)
                torch._foreach_lerp_(
                    list(target.gate.parameters()), list(contact.gate.parameters()), cfg.ema
                )
                target.gains.lerp_(contact.gains, cfg.ema)
        self.iteration += 1
        return torch.cat((info, stat))
