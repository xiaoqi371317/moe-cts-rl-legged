"""Robot-specific world model. Physical state uses no global xy, yaw or wheel angles.

s = [omega*.25, gravity, leg position errors, qdot*.05, velocity, height*5].
All velocities are in the body frame except the six joint velocities. Context
holds randomized plant parameters and a local relief patch, never policy inputs.
"""

import torch
from torch import nn
from torch.nn import functional as F

STATE = 20
CONTEXT = 4 + 6 + 18 + 15  # joint zero offsets, mass/COM/friction/bounce, gains and 5x3 terrain


def observe(s, command, last_action):
    """command is already scaled as in the original 25-vector."""
    return torch.cat((s[..., :6], command, s[..., 6:16], last_action), -1)


def reference_pose(cmd):
    """An upright rolling reference with both wheels under the hip axes."""
    height = cmd[:, 2] * 0.2
    span = height + 0.08725 - 0.06
    a, b = 0.17472, 0.208
    knee = ((a * a + b * b - span.square()) / (2.0 * a * b)).clamp(-1.0, 1.0).asin()
    hip = torch.atan2(a - b * knee.sin(), b * knee.cos())
    zero = torch.zeros_like(hip)
    pos = torch.stack((hip, knee, zero, -hip, -knee, zero), 1)
    vx, yaw = -0.5 * cmd[:, 0], cmd[:, 1] * 4.0
    vel = torch.stack((zero, zero, (vx - 0.223 * yaw) / 0.06, zero, zero, -(vx + 0.223 * yaw) / 0.06), 1)
    return pos, vel


def joints(s, context):
    # Absolute joint angles in a common left-leg frame.
    q = s[..., 6:10] + context[..., :4]
    return torch.stack((q[..., 0], -q[..., 2]), -1) + 0.2, torch.stack((q[..., 1], -q[..., 3]), -1) + 0.4


def wheel_centers(s, context):
    """Sagittal forward kinematics in the base frame, from assets/0bug/urdf."""
    hip, knee = joints(s, context)
    x = 0.17472 * hip.cos() - 0.208 * (hip + knee).sin()
    z = 0.08725 - 0.17472 * hip.sin() - 0.208 * (hip + knee).cos()
    return torch.cat((x, z), -1)


def stance(s, context):
    """Body height implied by each wheel touching the local tangent plane."""
    x, z = wheel_centers(s, context).chunk(2, dim=-1)
    gx, gy, gz = s[..., 3:6].unbind(-1)
    lateral = 0.223 * torch.stack((gy, -gy), -1)
    h = 0.06 + gx.unsqueeze(-1) * x + lateral + gz.unsqueeze(-1) * z
    return x, h


def features(s, context, action, center, scale):
    # Measured offsets in rad are kept as-is for kinematics, standardized here.
    return torch.cat(
        (
            (s - center) * scale,
            action * 0.5,
            context[..., :4] * 10.0,
            context[..., 4:28] * 0.25,
            context[..., 28:],
        ),
        -1,
    ).clamp(-8.0, 8.0)


class World(nn.Module):
    def __init__(self, width=384):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(STATE + 6 + CONTEXT + 10, width),
            nn.LayerNorm(width),
            nn.SiLU(),
            nn.Linear(width, width),
            nn.LayerNorm(width),
            nn.SiLU(),
            nn.Linear(width, width),
            nn.SiLU(),
            nn.Linear(width, 17),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)
        self.register_buffer("center", torch.tensor([0.0] * 5 + [-1.0] + [0.0] * 13 + [0.75]))
        self.register_buffer(
            "scale",
            torch.tensor(
                [2.0, 2.0, 3.0, 5.0, 5.0, 1.0] + [2.0] * 4 + [2.0, 2.0, 0.75] * 2 + [1.0, 3.0, 2.0, 4.0]
            ),
        )
        # Fixed physical scales keep rare tumbles from dominating normalization.
        self.register_buffer(
            "increment",
            torch.tensor(
                [0.05, 0.04, 0.045] + [0.25, 0.35, 0.65] * 2 + [0.08, 0.07, 0.15] + [0.012] * 4 + [0.01]
            ),
        )
        self.register_buffer(
            "error_scale",
            torch.tensor(
                [0.06, 0.055, 0.065]
                + [0.01] * 3
                + [0.04] * 4
                + [0.22, 0.3, 0.5] * 2
                + [0.09, 0.08, 0.15, 0.035]
            ),
        )
        self.register_buffer("legs", torch.tensor([0, 1, 3, 4]))
        self.register_buffer("leg_map", torch.tensor([0, 1, 0, 2, 3, 0]))
        self.register_buffer("p", torch.tensor([2.0, 2.0, 0.0, 2.0, 2.0, 0.0]))
        self.register_buffer("d", torch.tensor([2.0, 2.0, 0.4, 2.0, 2.0, 0.4]))
        self.register_buffer("gain", torch.tensor([1.0, 1.0, 0.2, 1.0, 1.0, 0.2]))

    def forward(self, s, context, action):
        # Contact and PD features expose the sharp changes at wheel touchdown
        # and motor saturation to the learned model, including their derivatives.
        x, supported = stance(s, context)
        gap = (s[..., 19:20] * 0.2 - supported) * 50.0
        effort = (
            action * self.gain
            - self.p * s[..., 6:10].index_select(-1, self.leg_map)
            - self.d * s[..., 10:16]
        ).clamp(-5.0, 5.0)
        data = features(s, context, action, self.center, self.scale)
        raw = self.net(torch.cat((data, x * 8.0, gap.clamp(-3.0, 3.0), effort), -1)).float()
        dw, dqdot, dv, dq, dh = (raw * self.increment).split((3, 6, 3, 4, 1), -1)
        omega, gravity, q, qdot, vel, height = s.split((3, 3, 4, 6, 3, 1), -1)
        omega1 = omega + dw
        qdot1 = 0.65 * qdot + dqdot
        vel1 = vel + dv
        # Integrate predicted velocities, including an estimated substep residual.
        q1 = q + 0.2 * (0.25 * qdot + 0.75 * qdot1).index_select(-1, self.legs) + dq
        g1 = F.normalize(gravity + torch.linalg.cross(gravity, omega + 0.75 * dw) * 0.04, dim=-1)
        height1 = height - 0.05 * (g1 * vel1).sum(-1, keepdim=True) + dh
        return torch.cat((omega1, g1, q1, qdot1, vel1, height1), -1)

    def window_loss(self, initial, context, actions, targets, mask):
        """Time-major windows. A terminal target is the state BEFORE reset."""
        pred, history = initial, []
        for xi, u in zip(context.unbind(0), actions.unbind(0)):
            pred = self(pred, xi, u)
            history.append(pred)
        prediction = torch.stack(history)
        error = (prediction - targets) / self.error_scale
        feet = (wheel_centers(prediction, context) - wheel_centers(targets, context)) / 0.01
        loss = error.square().mean(-1) + 0.25 * feet.square().mean(-1)
        last = error[-1].detach().abs().mean(-1)
        mae = (last * mask[-1]).sum() / mask[-1].sum().clamp_min(1.0)
        return (loss * mask).sum() / mask.sum().clamp_min(1.0), mae


def tracking_error(s, cmd):
    # +forward is base_link -X for this project. cmd scales are (2, .25, 5).
    return torch.stack(
        (s[..., 16] + 0.5 * cmd[..., 0], 4.0 * (s[..., 2] - cmd[..., 1]), 0.2 * (s[..., 19] - cmd[..., 2])),
        -1,
    )


def objective(s, cmd, previous, action, context, recovery_weight=0.0):
    """Smooth proxy for command tracking, balance and actuation; barrier is actor-only."""
    error = tracking_error(s, cmd)
    v, yaw, h = error.unbind(-1)
    speed = v.square() + 0.5 * yaw.square()
    tilt = s[..., 3:5].square().sum(-1)
    w = s[..., :2].square().sum(-1)
    du = (action - previous).square().sum(-1)
    reward = (
        3.8
        + (-4.0 * v.square()).exp()
        + 0.7 * (-4.0 * yaw.square()).exp()
        + 0.8 * (-1000.0 * h.square()).exp()
        - 0.65 * (speed + 0.1).sqrt()
        - 12.0 * (h.square() + 0.0001).sqrt()
        - 25.0 * tilt
        - 1.5 * w
        - 0.4 * s[..., 18].square()
        - 0.02 * du
        - 0.002 * action.square().sum(-1)
    )
    # This URDF disables self-collision. Protect the model near knee stops and
    # chassis-ground contact instead. Use a conservative base mesh bounding box
    # (metres), not a signed-distance model of the G1 or a hardware safety limit.
    _, knee = joints(s, context)
    limits = (F.relu(knee - 1.03).square() + F.relu(-0.58 - knee).square()).sum(-1)
    x, supported = stance(s, context)
    # Tracking body height alone permits crawling with the base on the floor.
    # Prefer a posture where wheel contact can support the requested height.
    support_err = (supported - 0.2 * cmd[..., 2:3]).square().mean(-1)
    reward = reward - 10.0 * (support_err + 0.0001).sqrt() - 8.0 * x.mean(-1).square()
    clearance = 0.2 * s[..., 19] + 0.059 * s[..., 5] - 0.278 * s[..., 3].abs() - 0.298 * s[..., 4].abs()
    barrier = 18.0 * limits + 350.0 * F.relu(0.012 - clearance).square()
    survival = torch.sigmoid((-s[..., 5] - 0.75) * 35.0) * torch.sigmoid((s[..., 19] - 0.27) * 30.0)
    # With soft termination, a negative continuation value would encourage
    # an early crash. Softplus retains gradients when initial tracking is poor.
    barrier = barrier.clamp_max(3.0)
    if recovery_weight:
        # The stock low spawn can put a wheel center below the triangle mesh.
        # Don't let a good chassis pose hide an unsupported leg. Allow relief
        # and contact compliance before penalizing the estimated penetration.
        relief = context[..., 28:].abs().mean(-1, keepdim=True) * 0.05
        depth = F.relu(supported - 0.2 * s[..., 19:20] - 0.018 - relief)
        penetration = ((depth / 0.06).square() + 0.04).sqrt() - 0.2
        barrier = barrier + recovery_weight * penetration.sum(-1).clamp_max(4.0)
    return F.softplus(reward) * 0.01, survival, barrier * 0.01


def balanced_tracking(reward, s, commands):
    """Increase the local slope of the balance and tracking rewards near upright."""
    v, yaw, h = tracking_error(s, commands).unbind(-1)
    tilt = s[..., 3:5].square().sum(-1)
    omega = s[..., :2].square().sum(-1)
    bonus = (
        (-88.0 * tilt).exp()
        + 0.3 * (-7.0 * omega).exp()
        + 0.35 * (-4.0 * v.square()).exp()
        + 0.4 * (-4.0 * yaw.square()).exp()
        + 0.15 * (-1000.0 * h.square()).exp()
    )
    return 0.82 * reward + 0.01 * bonus


def smooth_tracking(reward, states, commands, actions):
    """Additional precision and motion-quality terms for a time-major rollout.

    The six velocities use 0.05 scaling. At 100 Hz the original acceleration
    penalty is exactly the squared change of these scaled velocities. Bound
    its influence around impacts and include a second difference on actions.
    """
    s = states[1:]
    v, yaw, h = tracking_error(s, commands[1:]).unbind(-1)
    velocity = (-4.0 * v.square()).exp()
    turning = (-4.0 * yaw.square()).exp()
    height = (-1000.0 * h.square()).exp()
    motion = 0.45 * (velocity + turning + height) + 0.4 * velocity * turning * height
    tilt = s[..., 3:5].square().sum(-1)
    omega = s[..., :2].square().sum(-1)
    change = actions[1:] - actions[:-1]
    rate = change.square().sum(-1)
    jerk = (change[1:] - change[:-1]).square().sum(-1)
    jerk = torch.cat((rate[:1], jerk), 0)
    acceleration = (s[..., 10:16] - states[:-1, ..., 10:16]).square().sum(-1)
    smooth = (-0.65 * acceleration).exp() + (-0.1 * rate).exp() + (-0.05 * jerk).exp()
    bonus = 0.9 * (-80.0 * tilt).exp() + 0.3 * (-6.0 * omega).exp() + 0.16 * smooth + motion
    return 0.67 * reward + 0.01 * bonus


def upright_tracking(reward, states, commands, actions):
    """Sharpen posture near the upright position, especially during acceleration."""
    base = smooth_tracking(reward, states, commands, actions)
    s = states[1:]
    roll_pitch = s[..., 3:5].square().sum(-1)
    gyro = s[..., :2].square().sum(-1)
    v, yaw, h = tracking_error(s, commands[1:]).unbind(-1)
    level = (-205.0 * roll_pitch).exp()
    cruise = (-4.0 * v.square()).exp()
    turn = (-4.0 * yaw.square()).exp()
    follow = (-1000.0 * h.square()).exp()
    bonus = (
        1.4 * level
        + 0.45 * (-10.0 * gyro).exp()
        + 0.18 * (-5.0 * s[..., 18].square()).exp()
        + 0.68 * cruise
        + 0.80 * turn
        + 0.32 * follow
        + 0.35 * cruise * turn * follow * level
        - 0.34 * (v.square() + 0.5 * yaw.square() + 0.12).sqrt()
    )
    return 0.658 * base + 0.009 * bonus


class TwinValue(nn.Module):
    def __init__(self):
        super().__init__()

        def head():
            return nn.Sequential(
                nn.Linear(STATE + CONTEXT + 9, 192),
                nn.ELU(),
                nn.Linear(192, 128),
                nn.ELU(),
                nn.Linear(128, 1),
            )

        self.a, self.b = head(), head()

    def forward(self, x):
        return torch.cat((self.a(x), self.b(x)), dim=-1).float()

    def loss(self, x, targets, smooth):
        # Only critic parameters are optimized here. Bound the slope of each
        # head independently so opposite input gradients cannot cancel.
        inputs = x.detach().requires_grad_(smooth)
        values = self(inputs)
        loss = (values - targets.unsqueeze(-1)).square().mean()
        if smooth:
            for head in values.unbind(-1):
                (grad,) = torch.autograd.grad(head.sum(), inputs, create_graph=True)
                # Average over the two heads as in the squared-error term.
                loss = loss + 0.5e-3 * grad.square().sum(-1).mean()
        return loss
