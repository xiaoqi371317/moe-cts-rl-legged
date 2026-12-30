"""Matched closed-loop tests via the original LeggedRobot.step, without the world model."""

import argparse
import hashlib
import json
import time
from pathlib import Path

import isaacgym  # noqa: F401  # Preview 4 must initialize before torch.
import numpy as np
import torch
from isaacgym import gymtorch

from wheel_legged_gym.mimicnow.env import make_env
from wheel_legged_gym.mimicnow.matched import MatchedStart, release_contacts
from wheel_legged_gym.mimicnow.policy import Policy, load_policy
from wheel_legged_gym.rsl_rl.modules.actor_critic_moe_cts import ActorCriticMoECTS

# (forward m/s along -X, yaw rad/s, height m). Include stop, reverse and turns.
COMMANDS = (
    (0.0, 0.0, 0.15),
    (0.75, 0.0, 0.12),
    (-0.75, 0.0, 0.18),
    (1.5, 0.0, 0.16),
    (-1.5, 0.0, 0.16),
    (0.0, 1.5, 0.13),
    (0.0, -1.5, 0.19),
    (1.0, 1.0, 0.15),
    (-1.0, -1.0, 0.15),
    (0.5, -0.5, 0.2),
)
COURSE = tuple((v, 0.0, h) for v in (0.6, 1.0) for h in (0.11, 0.13, 0.15, 0.17, 0.19))
RANGES = ((-2.0, 2.0), (-2.0, 2.0), (0.10, 0.20))


def seed_trial(env, seed):
    torch.manual_seed(seed + 1)
    env.observation_noise_generator = torch.Generator(device=env.device).manual_seed(seed + 3)


def checksum(path):
    value = hashlib.sha256()
    with open(path, "rb") as f:
        for data in iter(lambda: f.read(1 << 20), b""):
            value.update(data)
    return value.hexdigest()


def controller(spec, device):
    # Explicit prefix avoids guessing the sign of a legacy checkpoint by filename.
    if spec == "prior":
        model = Policy().to(device)
        with torch.no_grad():
            model.net[-1].weight.zero_()
        return model.eval(), 0, 1
    kind, _, path = spec.partition(":")
    if kind in {"cts", "legacy"}:
        data = torch.load(path, map_location="cpu", weights_only=True)
        if data["format"] != "moectswheel-cts-v1":
            raise ValueError("Expected a CTS checkpoint")
        model = ActorCriticMoECTS(**data["model_cfg"])
        model.load_state_dict(data["model_state_dict"])
        model.source_sha256 = checksum(path)
        return model.to(device).eval(), data["iter"], -1 if kind == "legacy" else 1
    filename = path if kind == "live" else spec
    policy, iteration = load_policy(filename, device, live=kind == "live")
    policy.source_sha256 = checksum(filename)
    return policy, iteration, 1


@torch.no_grad()
def evaluate(env, spec, args, trials=None, matched=None):
    policy, iteration, sign = controller(spec, env.device)
    seed_trial(env, args.seed)
    n, device = env.num_envs, env.device
    ids = torch.arange(n, device=device)
    levels = torch.tensor(args.levels, device=device)
    commands = COURSE if args.course else COMMANDS
    env.terrain_levels[:] = levels[(ids // len(commands)) % len(levels)]
    env.env_origins[:] = env.terrain_origins[env.terrain_levels, env.terrain_types]
    command_table = torch.tensor(commands, device=device)
    precision = command_table.new_tensor([4.0, 4.0, 1000.0])
    tolerance = command_table.new_tensor([0.25, 0.35, 0.03])
    command_rng = torch.Generator(device="cpu").manual_seed(args.seed + 2)
    lo, hi = torch.tensor(RANGES).unbind(-1)
    env.cfg.commands.lin_vel_x_sign = -float(sign)

    def set_command(phase):
        if args.random_commands:
            # Keep the command stream independent of resets and observation noise.
            cmd = (lo + (hi - lo) * torch.rand((n, 3), generator=command_rng)).to(device)
        else:
            cmd = command_table[(ids + phase * 3) % len(commands)]
        env.commands[:, :3] = cmd
        env.commands[:, 0] *= sign
        return cmd

    env.cfg.commands.resampling_time = (args.steps + 10) * env.dt
    env.max_episode_length = args.steps + 10
    if getattr(args, "native_contact", False):
        release_contacts(env)
    env.actions.zero_()
    env.dof_state[:, 1].zero_()
    env.dof_vel.zero_()
    if args.course:
        # Follow the web teleop approach to a pyramid from its outer edge.
        # An idle robot on the central plateau cannot pass this distance test.
        env._reset_dofs(ids)
        env.last_dof_pos.copy_(env.dof_pos)
        env.last_dof_vel.zero_()
        env.last_actions.zero_()
        env.episode_length_buf.zero_()
        env.fail_buf.zero_()
        env.envs_steps_buf.zero_()
        env.root_states[:, :2] = env.env_origins[:, :2]
        env.root_states[:, 0] -= 3.2
        pixels = (
            ((env.root_states[:, :2] + env.cfg.terrain.border_size) / env.cfg.terrain.horizontal_scale)
            .round()
            .long()
        )
        ground = env.height_samples[pixels[:, 0], pixels[:, 1]] * env.cfg.terrain.vertical_scale
        env.root_states[:, 2] = ground + env.base_init_state[2]
        env.root_states[:, 3:7] = env.root_states.new_tensor([0.0, 0.0, 1.0, 0.0])
        env.root_states[:, 7:] = 0.0
        env.last_base_position.copy_(env.base_position)
        gym_ids = ids.int()
        env.gym.set_actor_root_state_tensor_indexed(
            env.sim, gymtorch.unwrap_tensor(env.root_states), gymtorch.unwrap_tensor(gym_ids), n
        )
    else:
        env.reset_idx(ids)
    initial = env.base_position.clone()
    if trials is not None:
        trials["init"] = torch.cat((env.root_states, env.dof_pos, env.dof_state.view(n, 6, 2)[:, :, 1]), 1)
        trials["plant"] = torch.cat(
            (
                env.base_mass.view(n, 1),
                env.base_com,
                env.friction_coef.view(n, 1),
                env.restitution_coef.view(n, 1),
                env.default_dof_pos,
                env.p_gains,
                env.d_gains,
                env.torques_scale,
            ),
            1,
        )
        trials["column"] = env.terrain_types
        trials["level"] = env.terrain_levels
        trials["family"] = env.terrain_family_ids
    command = set_command(0)
    cold_history = getattr(args, "cold_history", False)
    if cold_history:
        # Reconstruct BaseTask.reset on a fresh simulator with the selected
        # command. Do not leak the preceding controller's last observation.
        env.base_ang_vel.zero_()
        env.projected_gravity.copy_(env.gravity_vec)
        before_contact = env.compute_proprioception_observations()
        env.obs_history.copy_(before_contact.repeat(1, env.obs_history_length))
    obs, _, _, _, _, history = env.step(torch.zeros_like(env.actions))
    if not cold_history:
        history.copy_(obs.repeat(1, 5))
    if matched is not None:
        matched.restore(env, obs, history, sign)
    if trials is not None:
        if matched is not None:
            trials["post_contact"] = torch.cat((env.root_states, env.dof_state.view(n, -1), env.dof_vel), 1)
        # Preserve the actual first input, in common physical command units.
        trials["first_obs"] = obs.clone()
        trials["first_obs"][:, 6] *= sign
    alive = torch.ones(n, device=device, dtype=torch.bool)
    sums = torch.zeros((n, 15), device=device)
    max_tilt = torch.zeros(n, device=device)
    outside = torch.zeros_like(alive)
    net = torch.zeros(n, device=device)
    reached = torch.zeros_like(alive)
    trace = []
    intervals = []
    previous_tick, previous_sum = 0, torch.zeros(sums.size(1), device=device, dtype=torch.float64)
    start = time.perf_counter()
    for tick in range(args.steps):
        if args.switch and tick and tick % args.switch == 0:
            command = set_command(tick // args.switch)
            obs[:, 6:9] = env.commands[:, :3] * env.commands_scale
            history[:, -19:-16] = obs[:, 6:9]
        previous = env.actions
        action = policy(obs, history)
        obs, _, reward, done, _, history = env.step(action)
        vx = -env.base_lin_vel[:, 0]
        wz = env.base_ang_vel[:, 2]
        height = env.base_height
        tilt = (1.0 + env.projected_gravity[:, 2]).clamp(0.0, 2.0)
        # Count the first 60 degree tip as a failure even before the original
        # env's grace period. No free restarts or censored high-error trials.
        max_tilt = torch.where(alive, torch.maximum(tilt, max_tilt), max_tilt)
        # A mesh with missing contacts can let a robot fall vertically while
        # remaining upright. Flag it explicitly and never count it as success.
        outside |= alive & ((height < -0.2) | (height > 1.0) | ~torch.isfinite(height))
        alive &= (tilt < 0.5) & ~done.bool() & ~outside & torch.isfinite(obs).all(1)
        if args.course:
            reached |= (env.base_position[:, 0] - initial[:, 0] >= 2.0) & alive
        error = (torch.stack((vx, wz, height), 1) - command).abs()
        tracking = torch.exp(-error.square() * precision)
        diagnostics = torch.stack(
            (
                reward,
                torch.ones_like(vx),
                (error <= tolerance).all(1),
                env.torques.square().mean(1),
                (env.actions - previous).square().mean(1),
                height < 0.08,
                torch.rad2deg(torch.acos(1.0 - tilt)),
                env.base_ang_vel[:, :2].square().sum(1),
                env.base_lin_vel[:, 2].square(),
            ),
            1,
        )
        stats = torch.cat((tracking, error, diagnostics), 1)
        sums += torch.where(alive[:, None], stats, 0.0)
        net += torch.where(alive, vx * command[:, 0].sign(), 0.0)
        if tick + 1 in (25, 100, 200, args.steps):
            total = sums.sum(0, dtype=torch.float64)
            intervals.append((previous_tick, tick + 1, (total - previous_sum) / n))
            previous_tick, previous_sum = tick + 1, total
        if args.trace and tick % 10 == 0:
            trace.append(
                torch.cat(
                    (command[:5], vx[:5, None], wz[:5, None], height[:5, None], obs[:5, 3:6], action[:5]),
                    dim=1,
                )
            )
    if trace:
        print(
            "trace [cmd(3), forward, yaw, height, gravity(3), action(6)]",
            torch.stack(trace)[:, 1].cpu().numpy().round(3),
        )
    sums = sums.double()
    if not torch.isfinite(sums).all():
        raise FloatingPointError("Invalid evaluation metrics")
    if trials is not None:
        trials["score"] = sums[:, :3].mean(1) / args.steps
        trials["tracking"] = sums[:, :3] / args.steps
        trials["reward_per_s"] = sums[:, 6] / (args.steps * env.dt)
        trials["on_target_fraction"] = sums[:, 8] / args.steps
        trials["success"] = alive.float()
        # Keep additive numerators and exposure. This lets the paired
        # bootstrap recompute RMS over actual surviving ticks in each draw.
        trials["alive_ticks"] = sums[:, 7]
        trials["torque_square_sum"] = sums[:, 9]
        trials["delta_square_sum"] = sums[:, 10]
        trials["low_ticks"] = sums[:, 11]
        trials["absolute_error_sum"] = sums[:, 3:6]
        trials["body_moments"] = sums[:, 12:15]
        if args.course:
            trials["reached_2m_upright"] = (reached & alive).float()
        for key in trials:
            trials[key] = trials[key].cpu().numpy().copy()

    def summary(mask):
        group = sums[mask]
        live = group[:, 7].sum().clamp_min(1)
        scores = group[:, :3].mean(0) / args.steps
        errors = group[:, 3:6].sum(0) / live
        result = {
            "n": len(group),
            "success": alive[mask].float().mean().item(),
            "score": scores.mean().item(),
            "tracking": scores.tolist(),
            "mae_alive": errors.tolist(),
            "alive_fraction": group[:, 7].mean().item() / args.steps,
            "reward_per_s": group[:, 6].mean().item() / (args.steps * env.dt),
            "on_target_fraction": group[:, 8].mean().item() / args.steps,
            "torque_rms_alive": (group[:, 9].sum() / live).sqrt().item(),
            "action_delta_rms_alive": (group[:, 10].sum() / live).sqrt().item(),
            "low_fraction_alive": (group[:, 11].sum() / live).item(),
            "mean_tilt_deg_alive": (group[:, 12].sum() / live).item(),
            "roll_pitch_rate_rms_alive": (group[:, 13].sum() / live).sqrt().item(),
            "vertical_speed_rms_alive": (group[:, 14].sum() / live).sqrt().item(),
            "outside_height": outside[mask].float().mean().item(),
            "directed_speed": (net[mask].mean() / args.steps).item(),
            "tilt_p95_deg": torch.rad2deg(torch.acos(1 - max_tilt[mask].quantile(0.95))).item(),
        }
        if args.course:
            result["reached_2m_upright"] = (reached[mask] & alive[mask]).float().mean().item()
        return result

    metrics = summary(ids >= 0)
    phases = []
    for a, b, values in intervals:
        live = values[7].clamp_min(1.0 / n)
        phases.append(
            {
                "from_s": a * env.dt,
                "to_s": b * env.dt,
                "alive_fraction": values[7].item() / (b - a),
                "score": values[:3].mean().item() / (b - a),
                "tracking": (values[:3] / (b - a)).tolist(),
                "reward_per_s": values[6].item() / ((b - a) * env.dt),
                "on_target_fraction": values[8].item() / (b - a),
                "torque_rms_alive": (values[9].clamp_min(0.0) / live).sqrt().item(),
                "action_delta_rms_alive": (values[10].clamp_min(0.0) / live).sqrt().item(),
                "mean_tilt_deg_alive": (values[12] / live).item(),
                "roll_pitch_rate_rms_alive": (values[13].clamp_min(0.0) / live).sqrt().item(),
                "vertical_speed_rms_alive": (values[14].clamp_min(0.0) / live).sqrt().item(),
            }
        )
    result = {
        "checkpoint": spec,
        "sha256": getattr(policy, "source_sha256", None),
        "device": str(device),
        "hardware": torch.cuda.get_device_name(device) if str(device).startswith("cuda") else "CPU",
        "origin_height": float(env.base_init_state[2]),
        "cold_history": cold_history,
        "matched_contact": matched is not None,
        "dt": float(env.dt),
        "iteration": iteration,
        "training_seconds": getattr(policy, "training_seconds", None),
        "phase": getattr(policy, "phase", None),
        "world_iteration": getattr(policy, "world_iteration", None),
        "refine_iteration": getattr(policy, "refine_iteration", None),
        "world_physical_steps": getattr(policy, "world_physical_steps", None),
        "training_seed": getattr(policy, "training_seed", None),
        "guided": getattr(policy, "guided", None),
        "resumed": getattr(policy, "resumed", None),
        "physical_steps": getattr(policy, "physical_steps", None),
        "contact": getattr(policy, "recovery", None) is not None,
        "response": getattr(policy, "response", None) is not None,
        "wheel_feedback": getattr(policy, "wheel_feedback", False),
        "seed": args.seed,
        "sensor_noise_seed": args.seed + 3,
        "steps": args.steps,
        "switch": args.switch,
        "levels": args.levels,
        "course": args.course,
        "overall": metrics,
        "phases": phases,
        "commands": commands if not args.random_commands else {"uniform": RANGES, "seed": args.seed + 2},
        "terrain": {
            name: summary(env.terrain_family_ids == i) for i, name in enumerate(env.terrain_family_names)
        },
        "level": {str(k): summary(env.terrain_levels == k) for k in args.levels},
        "command": {}
        if args.random_commands
        else {str(i): summary(ids % len(commands) == i) for i in range(len(commands))},
        "seconds": time.perf_counter() - start,
    }
    print(spec, json.dumps(metrics), flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "checkpoints", nargs="+", help="MimicNow path, live:path, cts:path, legacy:path or prior"
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=730)
    parser.add_argument("--levels", type=int, nargs="+", default=[0, 2, 5, 9])
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--steps", type=int, default=500)
    parser.add_argument(
        "--switch", type=int, default=0, help="Change commands every N ticks, 0 for constant"
    )
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--trace", action="store_true")
    parser.add_argument("--paired", action="store_true", help="Save a companion NPZ with per-trial results")
    parser.add_argument(
        "--native-contact",
        action="store_true",
        help="Diagnostic: resolve initial contacts separately, without reloading the shared post-contact state",
    )
    parser.add_argument(
        "--cold-history",
        action="store_true",
        help="Pre-fill history before the neutral tick as on a fresh training env",
    )
    parser.add_argument(
        "--start-height", type=float, help="Diagnostic only. Default is the original URDF spawn height"
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--course", action="store_true", help="Drive toward the center from x=-3.2 m")
    mode.add_argument(
        "--random-commands", action="store_true", help="Uniform commands over the training ranges"
    )
    args = parser.parse_args()
    if args.output.suffix.lower() != ".json":
        parser.error("Expected a .json output file")
    if args.start_height is not None and not 0.1 <= args.start_height <= 0.25:
        parser.error("Expected a spawn height in [0.1, 0.25] metres")
    if not (
        0 <= min(args.levels) <= max(args.levels) <= 9
        and args.repeats > 0
        and args.steps > 0
        and args.switch >= 0
        and len(set(args.levels)) == len(args.levels)
    ):
        parser.error("Expected unique levels 0..9, positive repeats/steps and nonnegative switch")
    commands = COURSE if args.course else COMMANDS
    env = make_env(20 * len(args.levels) * len(commands) * args.repeats, args.device, args.seed)
    if args.start_height is not None:
        env.base_init_state[2] = args.start_height
    args.output.parent.mkdir(parents=True, exist_ok=True)
    results = []
    paired = {}
    matched = MatchedStart() if args.paired and not args.native_contact else None
    for spec in args.checkpoints:
        rows = {} if args.paired else None
        results.append(evaluate(env, spec, args, rows, matched))
        if rows is not None:
            for key, values in rows.items():
                if key in {"init", "post_contact", "plant", "column", "level", "family"}:
                    np.testing.assert_array_equal(paired.setdefault(key, values), values)
                else:
                    paired.setdefault(key, []).append(values)
            distance = np.abs(rows["first_obs"] - paired["first_obs"][0]).max(axis=1)
            if matched is not None and distance.max() != 0.0:
                raise ValueError("Unexpected controller input difference at the shared start")
            results[-1]["neutral_step_difference"] = {
                "max_abs_obs": float(distance.max()),
                "fraction_above_1e-4": float((distance > 1.0e-4).mean()),
            }
            paired.setdefault("checkpoints", []).append(spec)
            companion = args.output.with_suffix(".npz")
            with companion.with_suffix(".part").open("wb") as f:
                np.savez_compressed(f, **paired)
            companion.with_suffix(".part").replace(companion)
            results[-1]["trials"] = companion.name
        temporary = args.output.with_suffix(".tmp")
        temporary.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")
        temporary.replace(args.output)


if __name__ == "__main__":
    main()
