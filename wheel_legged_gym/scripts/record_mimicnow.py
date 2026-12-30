"""Record matched rigid-body trajectories in the stock 0bug simulation, without a viewer."""

import argparse
import json
from pathlib import Path

import isaacgym  # noqa: F401  # Preview 4 must initialize before torch.
import numpy as np
import torch
from isaacgym import gymtorch

from wheel_legged_gym.mimicnow.matched import MatchedStart

from .evaluate_mimicnow import controller, make_env, seed_trial

# Simulation ticks, initial terrain, approach direction and physical commands are
# fixed before either policy is run. The 20 columns supply paired robot variants.
SCENES = (
    (
        "flat",
        0,
        900,
        -2.55,
        (
            (0, 0.0, 0.0, 0.15),
            (60, 0.9, 0.0, 0.15),
            (320, 0.5, 0.9, 0.18),
            (480, 0.0, 0.0, 0.12),
            (620, -0.7, 0.0, 0.16),
            (820, 0.0, 0.0, 0.15),
        ),
    ),
    ("smooth_slope", 4, 560, -3.2, ((0, 0.0, 0.0, 0.15), (50, 0.85, 0.0, 0.16), (470, 0.0, 0.0, 0.18))),
    ("rough_slope", 2, 560, -3.2, ((0, 0.0, 0.0, 0.15), (50, 0.75, 0.0, 0.16), (470, 0.0, 0.0, 0.16))),
    ("stairs_down", 2, 560, -3.2, ((0, 0.0, 0.0, 0.15), (50, 0.8, 0.0, 0.15), (470, 0.0, 0.0, 0.15))),
    ("stairs_up", 0, 560, -3.2, ((0, 0.0, 0.0, 0.15), (50, 0.8, 0.0, 0.16), (470, 0.0, 0.0, 0.16))),
)


# Same shot lengths, independent high-speed trials. The 1.5 m/s approach
# lasts 2.4 s, so even perfect tracking would put the body within the tile.
STRESS = (
    (
        "flat",
        0,
        900,
        -1.6,
        (
            (0, 0.0, 0.0, 0.15),
            (50, 1.5, 0.0, 0.16),
            (290, -1.5, 0.0, 0.16),
            (530, 0.0, 1.8, 0.13),
            (650, 0.9, -1.2, 0.18),
            (820, 0.0, 0.0, 0.15),
        ),
    ),
    *(
        (name, level, 560, -3.2, ((0, 0.0, 0.0, 0.15), (50, 1.5, 0.0, 0.16), (290, 0.0, 0.0, 0.16)))
        for name, level in (("smooth_slope", 9), ("rough_slope", 9), ("stairs_down", 5), ("stairs_up", 2))
    ),
)


def program(env, scenes=SCENES):
    assert tuple(env.terrain_family_names) == tuple(s[0] for s in scenes)
    family = env.terrain_family_ids
    table = env.commands.new_zeros(max(s[2] for s in scenes), len(scenes), 3)
    for i, (_, _, _, _, changes) in enumerate(scenes):
        for tick, v, w, h in changes:
            table[tick:, i] = table.new_tensor([v, w, h])
    env.terrain_levels[:] = family.new_tensor([s[1] for s in scenes])[family]
    env.env_origins[:] = env.terrain_origins[env.terrain_levels, env.terrain_types]
    env.cfg.commands.resampling_time = 20.0
    x = env.commands.new_tensor([s[3] for s in scenes])[family]
    return table[:, family].contiguous(), x


@torch.no_grad()
def record(env, rigid, spec, commands, x, seed, matched, save_controls=False):
    policy, iteration, sign = controller(spec, env.device)
    seed_trial(env, seed)
    ids = torch.arange(env.num_envs, device=env.device)
    env.cfg.commands.lin_vel_x_sign = -float(sign)
    env.actions.zero_()
    env.action_fifo.zero_()
    env.dof_state[:, 1].zero_()
    env.dof_vel.zero_()
    env._reset_dofs(ids)
    env.last_dof_pos.copy_(env.dof_pos)
    env.last_dof_vel.zero_()
    env.last_actions.zero_()
    env.fail_buf.zero_()
    env.episode_length_buf.zero_()
    env.envs_steps_buf.zero_()
    root = env.root_states
    root[:, :2] = env.env_origins[:, :2]
    root[:, 0] += x
    terrain = env.cfg.terrain
    ij = ((root[:, :2] + terrain.border_size) / terrain.horizontal_scale).round().long()
    root[:, 2] = env.height_samples[ij[:, 0], ij[:, 1]] * terrain.vertical_scale + env.base_init_state[2]
    root[:, 3:7] = root.new_tensor([0.0, 0.0, 1.0, 0.0])
    root[:, 7:] = 0.0
    env.last_base_position.copy_(env.base_position)
    env.gym.set_actor_root_state_tensor(env.sim, gymtorch.unwrap_tensor(root))
    start = torch.cat((root, env.dof_pos), 1).clone()
    direction = commands.new_tensor([sign, 1.0, 1.0])
    env.commands[:, :3] = commands[0] * direction
    obs, _, _, _, _, history = env.step(torch.zeros_like(env.actions))
    history.copy_(obs.repeat(1, 5))
    matched.restore(env, obs, history, sign)
    poses = root.new_empty((len(commands), env.num_envs, rigid.shape[1], 7))
    samples = root.new_empty((len(commands), env.num_envs, 10))
    controls = root.new_empty((len(commands), env.num_envs, 156)) if save_controls else None
    for tick, command in enumerate(commands.unbind(0)):
        env.commands[:, :3] = command * direction
        obs[:, 6:9] = env.commands[:, :3] * env.commands_scale
        history[:, -19:-16] = obs[:, 6:9]
        action = policy(obs, history)
        if controls is not None:
            # Save before stepping. PhysX and the task can mutate aliased buffers.
            controls[tick] = torch.cat((obs, history, action), 1)
        obs, _, _, done, _, history = env.step(action)
        poses[tick].copy_(rigid[:, :, :7])
        samples[tick] = torch.cat(
            (
                command,
                -env.base_lin_vel[:, :1],
                env.base_ang_vel[:, 2:3],
                env.base_height[:, None],
                env.projected_gravity,
                done[:, None].float(),
            ),
            1,
        )
    poses[..., :3] -= env.env_origins[None, :, None, :]
    print(f"Recorded {spec} (iteration {iteration})", flush=True)
    return start, poses, samples, int(iteration), getattr(policy, "source_sha256", None), controls


def choose(data, ids):
    """Pick the pair nearest both population medians. No post-reset jumps in the movie."""
    err = data[..., 3:6] - data[..., :3]
    tracking = (-err.square() * err.new_tensor([4.0, 4.0, 1000.0])).exp().mean(-1)
    valid = (data[..., 8] < -0.5) & (data[..., 9] == 0.0) & (data[..., 5] >= -0.2) & (data[..., 5] <= 1.0)
    scores = (tracking * valid.float().cumprod(1)).mean(1)
    med = scores.quantile(0.5, dim=1)
    distance = (scores - med[:, None]).abs().sum(0)
    eligible = (data[..., 9] == 0.0).all(0).all(0) & torch.isfinite(distance)
    if not eligible.any():
        raise RuntimeError("No uninterrupted example. Increase --repeats.")
    pick = distance.masked_fill(~eligible, float("inf")).argmin()
    return int(ids[pick]), med.tolist(), scores[:, pick].tolist(), int(eligible.sum())


def terrain_patch(env, level, col):
    t = env.terrain
    # Include neighboring tiles in the camera frustum. Coordinates are the
    # original post-slope-correction vertices, relative to the tile origin.
    pad = min(90, t.border - 1)
    r = t.border + level * t.length_per_env_pixels
    c = t.border + col * t.width_per_env_pixels
    mesh = t.vertices.reshape(t.tot_rows, t.tot_cols, 3)
    patch = mesh[
        r - pad : r + t.length_per_env_pixels + pad + 1, c - pad : c + t.width_per_env_pixels + pad + 1
    ].copy()
    patch[:, :, :2] -= t.cfg.border_size
    patch -= t.env_origins[level, col]
    return patch


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("left")
    p.add_argument("right")
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--seed", type=int, default=720)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--repeats", type=int, default=20, help="Robots per terrain column")
    p.add_argument("--stress", action="store_true", help="Faster commands, steeper slopes, higher steps")
    p.add_argument(
        "--save-controls", action="store_true", help="Save observed inputs and actions for ONNX replay"
    )
    p.add_argument(
        "--save-population",
        action="store_true",
        help="Include every candidate's telemetry so the median-pair selection can be audited",
    )
    args = p.parse_args()
    if args.left == args.right or args.repeats < 1 or args.output.suffix != ".npz":
        p.error("Use two different policies, positive repeats and an .npz output")
    env = make_env(20 * args.repeats, args.device, args.seed)
    names = env.gym.get_actor_rigid_body_names(env.envs[0], env.actor_handles[0])
    rigid = gymtorch.wrap_tensor(env.gym.acquire_rigid_body_state_tensor(env.sim))
    rigid = rigid.view(env.num_envs, len(names), 13)
    scenes = STRESS if args.stress else SCENES
    commands, x = program(env, scenes)
    matched = MatchedStart()
    results = [
        record(env, rigid, spec, commands, x, args.seed, matched, args.save_controls)
        for spec in (args.left, args.right)
    ]
    torch.testing.assert_close(results[0][0], results[1][0], atol=0.0, rtol=0.0)
    info = {
        "seed": args.seed,
        "sensor_noise_seed": args.seed + 3,
        "matched_contact": True,
        "stress": args.stress,
        "dt": env.dt,
        "policies": [args.left, args.right],
        "sha256": [row[4] for row in results],
        "hardware": torch.cuda.get_device_name(args.device) if args.device.startswith("cuda") else "CPU",
        "iterations": [row[3] for row in results],
        "scenes": [],
    }
    arrays = {"names": np.array(names)}
    for i, (name, level, length, offset, _) in enumerate(scenes):
        selected = env.terrain_family_ids == i
        if name in {"smooth_slope", "rough_slope"}:
            selected &= env.env_origins[:, 2] > 0.0  # uphill columns
        ids = selected.nonzero().flatten()
        data = torch.stack([row[2][:length, ids] for row in results])
        j, medians, scores, eligible = choose(data, ids)
        col = int(env.terrain_types[j])
        info["scenes"].append(
            {
                "name": name,
                "level": level,
                "column": col,
                "index": j,
                "x0": offset,
                "length": length,
                "n": len(ids),
                "uninterrupted": eligible,
                "medians": medians,
                "scores": scores,
            }
        )
        arrays[f"poses_{i}"] = torch.stack([row[1][:length, j] for row in results]).cpu().numpy()
        arrays[f"samples_{i}"] = torch.stack([row[2][:length, j] for row in results]).cpu().numpy()
        if args.save_controls:
            arrays[f"controls_{i}"] = torch.stack([row[5][:length, j] for row in results]).cpu().numpy()
        if args.save_population:
            arrays[f"population_{i}"] = data.cpu().numpy()
            arrays[f"ids_{i}"] = ids.cpu().numpy()
        arrays[f"mesh_{i}"] = terrain_patch(env, level, col)
        print(info["scenes"][-1], flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output, info=json.dumps(info), **arrays)


if __name__ == "__main__":
    main()
