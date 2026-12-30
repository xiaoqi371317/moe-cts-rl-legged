"""Deployable 100 Hz controller. No simulator state enters the policy."""

import torch
from torch import nn

from .response import Response

FORMAT = "0bug-mimicnow-v1"
ACT_PERM = (3, 4, 5, 0, 1, 2)
OBS_PERM = (*range(9), 11, 12, 9, 10, 16, 17, 18, 13, 14, 15, 22, 23, 24, 19, 20, 21)
# Angular velocity is axial. Both legs (including wheel axes) have opposite URDF signs.
OBS_SIGN = (-1.0, 1.0, -1.0, 1.0, -1.0, 1.0, 1.0, -1.0, 1.0) + (-1.0,) * 16


class ContactRecovery(nn.Module):
    """Infer a trapped wheel from proprioception, sharing the two leg frames.

    The ten coefficients describe three biases, four joint angle feedback
    gains, and three velocity gains. The geometry used to train the gate is
    deliberately unavailable at inference.
    """

    def __init__(self):
        super().__init__()
        self.gate = nn.Sequential(
            nn.Linear(125, 160), nn.ELU(), nn.Linear(160, 96), nn.ELU(), nn.Linear(96, 1)
        )
        self.register_buffer("gains", torch.zeros((1, 10)))
        self.register_buffer("threshold", torch.tensor(1.5))
        self.register_buffer("side", torch.tensor([1.0, -1.0]).reshape(1, 2, 1))

    def logits(self, paired):
        return torch.cat(self.gate(paired.flatten(1)).chunk(2, dim=0), dim=-1)

    def activation(self, logits):
        return ((logits - self.threshold) * 1.45).sigmoid()

    def feedback(self, obs, gains):
        angles = obs[:, 9:13].reshape(-1, 2, 2)
        velocities = obs[:, 13:19].reshape(-1, 2, 3)
        k = gains.unsqueeze(1)
        pos = k[:, :, 3:5] * angles + k[:, :, 5:7] * angles.flip(-1)
        action = k[:, :, :3] * self.side + k[:, :, 7:] * velocities
        return torch.cat((action[:, :, :2] + pos, action[:, :, 2:]), 2).clamp(-5.8, 5.8).flatten(1)

    def blend(self, obs, action, activation, gains):
        alpha = activation.unsqueeze(-1).expand(-1, -1, 3).flatten(1)
        return action + (self.feedback(obs, gains) - action) * alpha

    def forward(self, obs, action, paired):
        return self.blend(obs, action, self.activation(self.logits(paired)), self.gains)


class Policy(nn.Module):
    """The two halves of a batch use the same weights in opposite body frames."""

    def __init__(
        self, width=256, prior=True, wheel_feedback=False, wheel_range=2.5, leg_range=2.5, drive_bias=0.0
    ):
        super().__init__()
        self.prior = prior
        self.wheel_feedback = wheel_feedback
        self.wheel_range = float(wheel_range)
        self.leg_range = float(leg_range)
        self.drive_bias = float(drive_bias)
        self.bound = max(6.0, self.wheel_range + 2.5)
        self.register_buffer(
            "residual_limits",
            torch.tensor([self.leg_range, self.leg_range, self.wheel_range] * 2),
            persistent=False,
        )
        self.recovery = None
        self.response = None
        self.register_buffer("perm", torch.tensor(OBS_PERM))
        self.register_buffer("sign", torch.tensor(OBS_SIGN))
        self.register_buffer("swap", torch.tensor(ACT_PERM))
        self.register_buffer(
            "scale",
            torch.tensor(
                [2.0] * 3
                + [5.0, 5.0, 1.0, 0.25, 2.0, 2.0]
                + [2.0] * 4
                + [1.0, 1.0, 0.5] * 2
                + [1.0, 0.5, 0.33] * 2
            ),
        )
        self.register_buffer("center", torch.tensor([0.0] * 5 + [-1.0, 0.0, 0.0, 0.75] + [0.0] * 16))
        self.net = nn.Sequential(
            nn.Linear(125, width),
            nn.ELU(),
            nn.Linear(width, width),
            nn.ELU(),
            nn.Linear(width, width // 2),
            nn.ELU(),
            nn.Linear(width // 2, 6),
        )
        with torch.no_grad():
            self.net[-1].weight.mul_(0.01)
            self.net[-1].bias.zero_()

    def mirror(self, obs):
        return obs.index_select(-1, self.perm) * self.sign

    def nominal(self, obs):
        # Linearized support pose around h=.15 m. The knee target includes the
        # static load on a 0.208 m shank. 0.06 m wheel, velocity scale 10.
        dh = obs[:, 8] - 0.75
        hip = 0.21 + 1.7 * dh
        knee = -1.19 - 2.0 * dh
        drive = -obs[:, 6] * (1.0 / 1.2)
        turn = -obs[:, 7] * 1.45
        return torch.stack((hip, knee, drive + turn, -hip, -knee, -drive + turn), -1)

    def paired(self, obs, obs_history):
        # The caller appends obs before inference. Replace the final slot so a
        # new command applied at inference also takes effect on the current tick.
        frames = torch.cat((obs_history[:, :100], obs), 1).reshape(-1, 5, 25)
        frames = ((frames - self.center) * self.scale).clamp(-5.0, 5.0)
        return torch.cat((frames, self.mirror(frames)), 0)

    def predict(self, obs, pair):
        direct, reflected = self.net(pair.flatten(1)).float().chunk(2, dim=0)
        residual = 0.5 * (direct - reflected.index_select(1, self.swap))
        # Wheel velocity targets and leg position targets have different
        # action scales. Neither limit changes the physical torque bounds.
        if self.prior:
            if self.wheel_range == 2.5 and self.leg_range == 2.5:
                correction = 2.5 * (residual * 0.4).tanh()
            else:
                correction = self.residual_limits * (residual / self.residual_limits).tanh()
            action = self.nominal(obs) + correction
        else:
            action = residual
        action = action.clamp(-self.bound, self.bound)
        if self.wheel_feedback:
            # One common drive correction and one differential steering term.
            # On a step in requested speed, briefly unload the wheels to let
            # the body pitch before applying the full velocity feed-forward.
            # Paired inputs have speed * .5 and measured yaw rate * .5.
            frames = pair.chunk(2, dim=0)[0]
            step = 0.5 * obs[:, 6] - 2.0 * frames[:, 0, 6]
            yaw_error = 4.0 * obs[:, 7] - frames[:, -2, 2] - frames[:, -1, 2]
            drive = (1.6 * step).clamp(-4.0, 4.0)
            if self.drive_bias:
                drive = drive - self.drive_bias * obs[:, 6] * 0.5
            turn = 0.4 * yaw_error.clamp(-2.5, 2.5)
            z = torch.zeros_like(drive)
            action = action + torch.stack((z, z, drive - turn, z, z, -drive - turn), 1)
            action = action.clamp(-self.bound, self.bound)
        return action

    def inputs(self, obs, obs_history):
        if self.response is not None:
            frames = torch.cat((obs_history[:, :100], obs), 1).reshape(-1, 5, 25)
            adjusted = self.response(frames[:, :, 6:9])
            obs_history = torch.cat((frames[:, :, :6], adjusted, frames[:, :, 9:]), -1).flatten(1)
            obs = obs_history[:, -25:]
        return obs, self.paired(obs, obs_history)

    def forward(self, obs, obs_history):
        obs, pair = self.inputs(obs, obs_history)
        action = self.predict(obs, pair)
        if self.recovery is not None:
            action = self.recovery(obs, action, pair)
        return action


def from_checkpoint(checkpoint, device="cpu", *, live=False):
    if checkpoint.get("format") != FORMAT:
        raise ValueError("Expected a 0bug MimicNow checkpoint")
    policy = Policy(**checkpoint["policy_config"])
    policy.load_state_dict(checkpoint["policy" if live else "ema"])
    policy.training_seconds = checkpoint.get("elapsed")
    policy.physical_steps = checkpoint.get("physical_steps")
    policy.phase = checkpoint.get("phase", "world")
    policy.world_iteration = checkpoint.get("world_iteration", checkpoint["iteration"])
    policy.refine_iteration = checkpoint.get("refine_iteration", 0)
    policy.world_physical_steps = checkpoint.get("world_physical_steps", policy.physical_steps)
    settings = checkpoint.get("settings", {})
    policy.training_seed = settings.get("seed")
    policy.guided = bool(settings["guide"]) if "guide" in settings else None
    policy.resumed = bool(settings["resume"]) if "resume" in settings else None
    if "contact" in checkpoint:
        policy.recovery = ContactRecovery()
        gate = checkpoint.get("live_contact", checkpoint["contact"]) if live else checkpoint["contact"]
        policy.recovery.load_state_dict(gate)
    if "response" in checkpoint:
        policy.response = Response()
        policy.response.load_state_dict(checkpoint["response"])
    return policy.to(device).eval(), checkpoint["iteration"]


def load_policy(path, device="cpu", *, live=False):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    return from_checkpoint(checkpoint, device, live=live)
