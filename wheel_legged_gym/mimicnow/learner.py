"""Multi-step system identification and closed-loop policy improvement in imagination."""

import math
from copy import deepcopy
from dataclasses import asdict, dataclass

import torch
from torch import nn

from .dynamics import (
    TwinValue,
    World,
    balanced_tracking,
    features,
    objective,
    observe,
    smooth_tracking,
    stance,
    upright_tracking,
)
from .policy import FORMAT, Policy


@dataclass
class Config:
    width: int = 256
    prior: bool = True
    wheel_feedback: str = "off"
    wheel_range: float = 2.5
    leg_range: float = 2.5
    world_width: int = 384
    window: int = 5
    horizon: int = 24
    model_batch: int = 2048
    policy_batch: int = 1024
    gamma: float = 0.99
    lam: float = 0.95
    world_lr: float = 0.0008
    policy_lr: float = 0.0006
    value_lr: float = 0.001
    ema_half_life: float = 100.0
    recovery_weight: float = 0.0
    smooth: bool = False
    smooth_critic: bool = False
    balanced: bool = False
    upright: bool = False
    state_loss_weight: float = 0.0
    amp: bool = False
    graphs: bool = True


def lambda_returns(reward, continuation, next_value, gamma, lam):
    """Time-major TD(lambda), with the last step bootstrapped exactly once."""
    result = []
    last = next_value[-1]
    for i in reversed(range(len(reward))):
        last = reward[i] + gamma * continuation[i] * ((1.0 - lam) * next_value[i] + lam * last)
        result.append(last)
    return torch.stack(result[::-1])


class Update:
    """Warm up on real batches, then replay the same operations with new inputs.

    CUDA capture records (but does not execute) the operations. In particular
    the first replay is required on the capture call too. No dummy Adam steps.
    """

    def __init__(self, fn, capture):
        self.fn = fn
        self.warmups = 3 if capture else None
        self.graph = None

    def __call__(self, *batch):
        if self.warmups is None:
            return self.fn(*batch)
        if self.warmups:
            self.warmups -= 1
            return self.fn(*batch)
        if self.graph is None:
            self.static = tuple(x.clone() for x in batch)
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph):
                self.out = self.fn(*self.static)
        else:
            for dst, src in zip(self.static, batch):
                dst.copy_(src)
        self.graph.replay()
        return self.out.clone()


def step(module, optimizer, loss):
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    norm = nn.utils.clip_grad_norm_(module.parameters(), 1.0)
    # Do not contaminate Adam moments if an imagined adjoint overflowed.
    for p in module.parameters():
        # A second derivative through a scalar critic head can return a
        # contiguous [1, K] gradient with strides (1, 1). Torch 2.4 fused
        # Adam requires (K, 1) exactly, even for a size-one dimension.
        if p.grad.stride() != p.stride():
            p.grad = torch.empty_like(p).copy_(p.grad)
        p.grad.nan_to_num_(nan=0.0, posinf=0.0, neginf=0.0)
    optimizer.step()
    return norm.detach()


def bound_adjoint(grad):
    # Only shrink outliers within a batch, preserving typical gradients.
    norm = torch.linalg.vector_norm(grad, dim=-1, keepdim=True)
    median = norm.median(dim=0).values
    return grad * ((3.0 * median.clamp_min(1e-9)) / norm.clamp_min(1e-9)).clamp_max(1.0)


class Learner:
    def __init__(self, cfg, device, noise, guide=None):
        self.cfg, self.device = cfg, torch.device(device)
        gpu = self.device.type == "cuda"
        self.capture = gpu and cfg.graphs
        self.noise = noise.to(device).clone()
        self.guide = guide
        self.guide_weight = torch.ones((), device=device)
        self.policy_config = {
            "width": cfg.width,
            "prior": cfg.prior,
            "wheel_feedback": cfg.wheel_feedback != "off",
            "wheel_range": cfg.wheel_range,
            "leg_range": cfg.leg_range,
        }
        self.policy = Policy(**{**self.policy_config, "wheel_feedback": cfg.wheel_feedback == "train"}).to(
            device
        )
        self.ema = deepcopy(self.policy).requires_grad_(False)
        self.world = World(cfg.world_width).to(device)
        self.value = TwinValue().to(device)
        self.target = deepcopy(self.value).requires_grad_(False)
        self.modules = {
            "policy": self.policy,
            "ema": self.ema,
            "world": self.world,
            "value": self.value,
            "target": self.target,
        }
        self.actor_modules = self.policy
        if cfg.state_loss_weight:
            # Supervise the shared hidden features only on real initial states.
            # The auxiliary head is never queried by the controller at rollout.
            self.observer = nn.Linear(cfg.width, 6).to(device)
            self.modules["observer"] = self.observer
            self.trunk = self.policy.net[:4]
            self.actor_modules = nn.ModuleList([self.policy, self.observer])
            self.state_sign = torch.tensor([1.0, -1.0, 1.0, 1.0, 1.0, 1.0], device=device)
            self.state_mirror = torch.tensor([0, 1, 2, 3, 5, 4], device=device)
        self.optimizers = {}
        self.rates = {"policy": cfg.policy_lr, "world": cfg.world_lr, "value": cfg.value_lr}
        for key, lr in self.rates.items():
            options = {"fused": True, "capturable": True} if gpu else {}
            self.optimizers[key] = torch.optim.Adam(
                (self.actor_modules if key == "policy" else self.modules[key]).parameters(),
                lr=torch.tensor(lr, device=device) if gpu else lr,
                betas=(0.9, 0.95 if key == "policy" else 0.999),
                **options,
            )
        self.model_update = Update(self._fit_model, self.capture)
        self.policy_update = Update(self._fit_controller, self.capture)
        self.clone_update = Update(self._clone_guide, self.capture)
        self.ema_alpha = torch.ones((), device=device)

    def schedule(self, progress, policy_steps):
        # Tensor LRs keep a captured update valid when the schedule changes.
        for key, rate in self.rates.items():
            group = self.optimizers[key].param_groups[0]
            floor = 0.3 if key == "world" else 0.1
            lr = rate * (floor + (1.0 - floor) * 0.5 * (1.0 + math.cos(math.pi * progress)))
            if torch.is_tensor(group["lr"]):
                group["lr"].fill_(lr)
            else:
                group["lr"] = lr
        self.ema_alpha.fill_(
            max(1.0 - 0.5 ** (1.0 / self.cfg.ema_half_life), 1.0 / (1.0 + 0.1 * policy_steps))
        )
        self.guide_weight.fill_(0.05 + 0.45 * math.exp(-policy_steps / 2500.0))

    def _clone_guide(self, history, action):
        loss = (self.policy(history[:, -25:], history) - action).square().mean()
        step(self.policy, self.optimizers["policy"], loss)
        return loss.detach()

    def imitate(self, replay):
        # During guided warm-up every stored action was issued by the CTS student.
        rows = torch.randint(replay.size, (self.cfg.model_batch,), device=self.device)
        cols = torch.randint(replay.envs, rows.shape, device=self.device)
        return self.clone_update(replay.history[rows, cols], replay.action[rows, cols])

    def _autocast(self):
        return torch.autocast(
            device_type=self.device.type, enabled=self.cfg.amp, dtype=torch.bfloat16, cache_enabled=False
        )

    def _fit_model(self, s, xi, u, y, mask):
        with self._autocast():
            loss, mae = self.world.window_loss(s, xi, u, y, mask)
        norm = step(self.world, self.optimizers["world"], loss)
        return torch.stack((loss.detach(), mae, norm))

    def _state_loss(self, s, xi, hist):
        paired = self.policy.paired(hist[:, -25:], hist).flatten(1)
        estimate = self.observer(self.trunk(paired))
        z = 0.2 * s[:, 19:20] + 0.06 - stance(s, xi)[1]
        target = torch.cat(
            (
                0.65 * s[:, 16:17],
                2.5 * s[:, 17:18],
                s[:, 18:19],
                3.5 * (s[:, 19:20] - 0.75),
                15.0 * (z - 0.06),
            ),
            1,
        )
        reflected = target.index_select(1, self.state_mirror) * self.state_sign
        return (estimate - torch.cat((target, reflected)).clamp(-3.0, 3.0)).square().mean()

    def _fit_controller(self, s, xi, hist):
        cfg = self.cfg
        # No world/value parameter gradients during BPTT. Gradients through
        # their inputs remain necessary for actions at all times, including t=0.
        self.world.requires_grad_(False)
        cmd, last = hist[:, -19:-16], hist[:, -6:]
        if self.guide is not None:
            reference = self.guide(hist[:, -25:], hist).clamp(-self.policy.bound, self.policy.bound)
        state_loss = self._state_loss(s, xi, hist) if cfg.state_loss_weight else s.new_zeros(())
        states, actions = [s], [last]
        noise = (torch.rand((cfg.horizon, len(s), 25), device=s.device) * 2.0 - 1.0) * self.noise
        with self._autocast():
            for eps in noise.unbind(0):
                action = self.policy(hist[:, -25:], hist)
                action.register_hook(bound_adjoint)
                s = self.world(s, xi, action)
                s.register_hook(bound_adjoint)
                states.append(s)
                actions.append(action)
                hist = torch.cat((hist[:, 25:], observe(s, cmd, action) + eps), -1)
            # Vectorize all non-recursive work over the time dimension.
            states, actions = torch.stack(states), torch.stack(actions)
            params = xi.unsqueeze(0).expand(cfg.horizon + 1, -1, -1)
            commands = cmd.unsqueeze(0).expand(cfg.horizon + 1, -1, -1)
            r, keep, cost = objective(
                states[1:], commands[1:], actions[:-1], actions[1:], params[1:], cfg.recovery_weight
            )
            if cfg.upright:
                r = upright_tracking(r, states, commands, actions)
            elif cfg.smooth:
                r = smooth_tracking(r, states, commands, actions)
            elif cfg.balanced:
                r = balanced_tracking(r, states[1:], commands[1:])
            if self.cfg.prior and self.guide is None:
                # Learned dynamics extrapolate poorly if the wheels spin freely
                # or both legs are folded. Anchor imagined controls to the
                # static support solution, without regularizing critic targets.
                nominal = self.policy.nominal(hist[:, -25:])
                delta = (actions[1:] - nominal).reshape(cfg.horizon, len(s), 2, 3)
                reg = delta.square().mean(2)
                cost = cost + 0.01 * (0.24 * reg[..., :2].sum(-1) + 0.045 * reg[..., 2])
            x = torch.cat(
                (features(states, params, actions, self.world.center, self.world.scale), commands), -1
            )
            bootstrap = self.target(x[-1]).amin(-1)
            # cumprod's backward can synchronize the host to check for zeros.
            log_keep = (cfg.gamma * keep).clamp_min(1.0e-12).log()
            discount = torch.cat((torch.zeros_like(keep[:1]), log_keep), 0).cumsum(0).exp()
            returns = (discount[:-1] * (r - cost)).sum(0) + discount[-1] * bootstrap
            loss = -returns.mean() + cfg.state_loss_weight * state_loss
            if self.guide is not None:
                # A decaying action anchor at real replay starts. The guide is
                # never queried on imagined inputs and is absent from export.
                loss = loss + self.guide_weight * (actions[1] - reference).square().mean()
        norm = step(self.actor_modules, self.optimizers["policy"], loss)
        self.world.requires_grad_(True)
        with torch.no_grad():
            for avg, p in zip(self.ema.parameters(), self.policy.parameters()):
                avg.lerp_(p, self.ema_alpha)
        x = x.detach()
        with self._autocast():
            with torch.no_grad():
                # In the smooth twin variant the actor stays conservative.
                # Averaging only the TD bootstrap avoids propagating a
                # downward bias along every step of the fitted targets.
                heads = self.target(x[1:])
                next_v = heads.mean(-1) if cfg.smooth_critic else heads.amin(-1)
                targets = lambda_returns(r.detach(), keep.detach(), next_v, cfg.gamma, cfg.lam)
            value_loss = self.value.loss(x[:-1], targets, cfg.smooth_critic)
        vnorm = step(self.value, self.optimizers["value"], value_loss)
        with torch.no_grad():
            torch._foreach_lerp_(list(self.target.parameters()), list(self.value.parameters()), 0.01)
        return torch.stack(
            (
                loss.detach(),
                norm,
                value_loss.detach(),
                vnorm,
                r.detach().mean(),
                cost.detach().mean(),
                keep.detach().mean(),
                state_loss.detach(),
            )
        )

    def train_world(self, replay):
        return self.model_update(*replay.windows(self.cfg.model_batch, self.cfg.window))

    def train_policy(self, replay, priority):
        return self.policy_update(*replay.starts(self.cfg.policy_batch, priority))

    def checkpoint(self, iteration, full=True):
        data = {
            "format": FORMAT,
            "iteration": iteration,
            "policy_config": self.policy_config,
            "lin_vel_x_sign": -1.0,
            "config": asdict(self.cfg),
        }
        for key, module in self.modules.items():
            if full or key in {"policy", "ema"}:
                data[key] = module.state_dict()
        if full:
            data["optimizers"] = {k: opt.state_dict() for k, opt in self.optimizers.items()}
        return data

    def restore(self, data):
        if data.get("format") != FORMAT or "optimizers" not in data:
            raise ValueError("Resume needs a full MimicNow checkpoint (latest.pt)")
        if self.cfg != Config(**data["config"]):
            raise ValueError("Resume with the same learner settings")
        for key, module in self.modules.items():
            module.load_state_dict(data[key])
        for key, opt in self.optimizers.items():
            opt.load_state_dict(data["optimizers"][key])
            if self.device.type == "cuda":
                opt.param_groups[0]["lr"] = torch.as_tensor(self.rates[key], device=self.device)
