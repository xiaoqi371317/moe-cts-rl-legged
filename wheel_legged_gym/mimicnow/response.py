"""Estimate persistent speed, yaw and height bias from unperturbed real rollouts."""

import torch
from torch import nn


def normalize(cmd):
    """Map the policy's scaled command ranges to [-1, 1]."""
    v, yaw, h = cmd.unbind(-1)
    return torch.stack((0.25 * v, 2.0 * yaw, 4.0 * h - 3.0), -1)


def basis(x):
    v, yaw, h = x.unbind(-1)
    return torch.stack((torch.ones_like(v), v, yaw, h, v * v, yaw * yaw, h * h, v * yaw, v * h, yaw * h), -1)


class Response(nn.Module):
    """Small bounded inverse of the estimated response. Needs commands only."""

    def __init__(self, strength=1.0):
        super().__init__()
        self.register_buffer("weight", torch.zeros(10, 3))
        self.register_buffer("strength", torch.tensor(float(strength)))
        self.register_buffer("limit", torch.tensor([0.16, 0.18, 0.44]))
        self.register_buffer("bounds", torch.tensor([1.12, 1.12, 1.34]))

    def forward(self, cmd):
        goal = normalize(cmd)
        requested = goal
        for _ in range(2):
            bias = (basis(requested) @ self.weight).clamp(-self.limit, self.limit)
            requested = (goal - bias).clamp(-self.bounds, self.bounds)
        v, yaw, h = (goal + (requested - goal) * self.strength).unbind(-1)
        return torch.stack((4.0 * v, 0.5 * yaw, 0.75 + 0.25 * h), -1)


def fit_response(command, measured):
    """Fit response minus input. A reflection changes only the yaw sign."""
    sign = command.new_tensor([1.0, -1.0, 1.0])
    cmd = torch.cat((command, command * sign))
    residual = torch.cat((measured, measured * sign)) - cmd
    x = basis(cmd)
    width = cmd.new_tensor([0.07, 0.07, 0.16])
    penalty = torch.diag(
        cmd.new_tensor([0.001, 0.003, 0.003, 0.004, 0.025, 0.025, 0.02, 0.015, 0.012, 0.012])
    )
    weight = cmd.new_zeros(10, 3)
    for _ in range(5):
        error = ((residual - x @ weight) / width).square().mean(1)
        confidence = 1.0 / (1.0 + 0.5 * error)
        lhs = x.T * confidence
        weight = torch.linalg.solve(lhs @ x + penalty * confidence.sum().clamp_min(100.0), lhs @ residual)
    # Remove even sub-ulp symmetry errors. In particular a zero yaw request
    # always stays zero, including in the exported model.
    odd = torch.tensor([2, 7, 9], device=cmd.device)
    weight[odd, 0] = weight[odd, 2] = 0.0
    weight[[0, 1, 3, 4, 5, 6, 8], 1] = 0.0
    return weight


@torch.no_grad()
def estimate_response(replay, explore, strength):
    """Use up to six recent windows per robot, without consuming any RNG.

    Require a constant command over a settling and measurement period, no
    teleports, nearly flat ground and no action exploration. Work only at
    checkpoint time; neither the training policy nor the task command changes.
    """
    measure, settle = 24, 60
    count = min(6, (replay.size - settle) // measure)
    if not strength or count < 1:
        return None, 0
    device = explore.device
    times = torch.linspace(settle, replay.size - measure, count, device=device).long()
    t = (times + replay.write - replay.size) % replay.capacity
    rows = (t[None] + torch.arange(-settle, measure, device=device)[:, None]) % replay.capacity
    x = replay.s[rows[settle:]]
    avg = x.mean(0)
    measured = torch.stack((-2.0 * avg[..., 16], avg[..., 2], avg[..., 19]), -1)
    cmd = replay.history[t, :, -19:-16]
    same = (replay.history[rows[0], :, -19:-16] == cmd).all(-1)
    same &= (replay.history[rows[-1], :, -19:-16] == cmd).all(-1)
    flat = replay.context[t, :, 28:].abs().amax(-1) < 0.11
    flat &= replay.context[rows[-1], :, 28:].abs().amax(-1) < 0.11
    stable = (x[..., 5].amax(0) < -0.985) & (x[..., 19].amin(0) > 0.40) & (x[..., 19].amax(0) < 1.21)
    valid = flat & stable & same & (explore[:, 0] == 0) & ~replay.done[rows].any(0)
    samples = int(valid.sum())
    if samples < 64:
        return None, samples
    # The normal equations are tiny. Double precision avoids cancellation
    # and keeping the solve on CPU also works without a CUDA solver library.
    data = torch.stack((cmd[valid], measured[valid])).cpu().double()
    weight = fit_response(*normalize(data).unbind(0))
    if not torch.isfinite(weight).all():
        raise FloatingPointError("Invalid response fit")
    response = Response(strength)
    response.weight.copy_(weight)
    return response.state_dict(), samples
