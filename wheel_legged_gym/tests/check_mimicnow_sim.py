"""Optional integration checks using the installed Isaac Gym, outside pytest."""

import argparse
from pathlib import Path

import isaacgym  # noqa: F401  # Preview 4 must initialize before torch.
import numpy as np
import torch
from isaacgym.torch_utils import quat_rotate_inverse

from wheel_legged_gym.mimicnow.dynamics import observe
from wheel_legged_gym.mimicnow.env import make_env
from wheel_legged_gym.mimicnow.policy import Policy
from wheel_legged_gym.mimicnow.replay import Replay
from wheel_legged_gym.mimicnow.sim import Collector


@torch.no_grad()
def check_placements(sim):
    """Check that both indexed writes reach the solver on the very next tick.

    A tensor equality assertion before simulate() cannot detect a dropped
    root or DOF setter. Use free flight so position errors reflect only the
    requested placement, not a correction of interpenetrating contacts.
    """
    e, ids = sim.env, sim.ids
    neutral = torch.zeros_like(sim.qvel)
    for kind in ("disjoint", "overlapping", "paired"):
        root = e.base_init_state.repeat(sim.n, 1)
        root[:, :3] += e.terrain_origins[e.terrain_levels, e.terrain_types]
        root[:, 2] += 5.0
        root[:, 7:] = 0
        dofs = torch.stack((e.default_dof_pos, neutral), -1)
        sim._place(ids, root, dofs)
        sim._physics(neutral)
        root[:, :2] += 2.5
        root[:, 2] += 1.0
        dofs[:, :, 0] += 0.25
        if kind == "disjoint":
            for group in (ids[1::2], ids[::2]):
                sim._place(group, root[group], dofs[group])
        elif kind == "overlapping":
            sim._place(ids, root, dofs)
            root[::4, 0] -= 0.5
            sim._place(ids[::4], root[::4], dofs[::4])
        else:
            # Reset a subset on the last step, then copy the negative
            # exploration branch immediately before the next segment.
            group = ids[1::8]
            sim._place(group, root[group], dofs[group])
            sim._place(ids[:-1:2], e.root_states[1::2], e.dof_state.view(sim.n, 6, 2)[1::2])
        xyz, positions = e.base_position.clone(), e.dof_pos.clone()
        sim._physics(neutral)
        displacement = (xyz - e.base_position).norm(dim=1)
        angle = (positions - e.dof_pos).abs().amax(1)
        bad = ((displacement > 0.1) | (angle > 0.15)).sum().item()
        print(f"{kind}: stale placements {bad}/{sim.n}, max displacement {displacement.max().item():.6f}m")
        assert torch.isfinite(displacement).all() and torch.isfinite(angle).all()
        assert bad == 0


@torch.no_grad()
def check(device, n, skip_visuals=False, trace=None, parallel_pairs=False):
    env = make_env(n, device, 141, skip_visuals=skip_visuals, parallel_pairs=parallel_pairs)
    c = Collector(env, carry_share=1.0)
    if parallel_pairs:
        for x in (c.family, c.plant, c.action_gain, env.terrain_types):
            torch.testing.assert_close(x[::2], x[1::2], atol=0, rtol=0)

        def bodies(i):
            props = env.gym.get_actor_rigid_body_properties(env.envs[i], env.actor_handles[i])
            return [
                (
                    p.mass,
                    p.com.x,
                    p.com.y,
                    p.com.z,
                    p.inertia.x.x,
                    p.inertia.y.y,
                    p.inertia.z.z,
                    p.inertia.x.y,
                    p.inertia.x.z,
                    p.inertia.y.z,
                )
                for p in props
            ]

        def shapes(i):
            props = env.gym.get_actor_rigid_shape_properties(env.envs[i], env.actor_handles[i])
            return [(p.friction, p.restitution) for p in props]

        for i in range(0, n, 2):
            assert bodies(i) == bodies(i + 1) and shapes(i) == shapes(i + 1)
        print(f"Matched all links and contact properties of {n // 2} physical pairs")
    policy = Policy().to(device)
    replay = Replay(16, n, device)
    maximum_torque = maximum_height = maximum_obs = 0.0
    path = []
    for tick in range(60):
        c.step(policy, replay, 0.2)
        if trace is not None:
            path.append(c.state.clone())
        if tick % 5:
            continue
        old = env.dof_vel
        env.dof_vel = c.qvel
        action = torch.randn_like(c.qvel)
        baseline = env._compute_torques(action)
        accelerated = c._torques(c.action_gain * action)
        maximum_torque = max(maximum_torque, (accelerated - baseline).abs().amax().item())
        torch.testing.assert_close(accelerated, baseline, atol=1e-5, rtol=1e-5)
        height = (env.root_states[:, 2:3] - env._get_heights()).mean(1)
        maximum_height = max(maximum_height, (height - 0.2 * c.state[:, 19]).abs().amax().item())
        # A near-boundary sample can move by one heightfield pixel due to yaw
        # transform rounding. Check both typical and worst-case differences.
        assert (height - 0.2 * c.state[:, 19]).abs().mean() < 1e-4 and maximum_height < 0.015
        env.commands[:, :3] = c.command / env.commands_scale
        env.base_ang_vel = quat_rotate_inverse(env.base_quat, env.root_states[:, 10:13])
        env.projected_gravity = quat_rotate_inverse(env.base_quat, env.gravity_vec)
        env.actions = c.history[:, -6:]
        expected = env.compute_proprioception_observations()
        actual = observe(c.state, c.command, env.actions)
        torch.testing.assert_close(expected, actual, atol=1e-5, rtol=1e-5)
        maximum_obs = max(maximum_obs, (expected - actual).abs().amax().item())
        env.dof_vel = old

    carry = c.previous
    ids = carry["valid"].nonzero().flatten()
    assert len(ids)
    c._reset(ids, torch.ones_like(ids, dtype=torch.bool))
    torch.testing.assert_close(c.state[ids], carry["s"][ids])
    torch.testing.assert_close(c.history[ids], carry["history"][ids])
    torch.testing.assert_close(env.root_states[ids], carry["root"][ids])
    torch.testing.assert_close(env.dof_state.view(n, 6, 2)[ids], carry["dofs"][ids])
    assert not carry["valid"][ids].any()
    c.step(policy, replay, 0.0)
    assert torch.isfinite(c.state).all()
    print(
        f"{device}: max PD error={maximum_torque:g} Nm, height error={maximum_height:g} m, "
        f"obs error={maximum_obs:g}, restored={len(ids)}"
    )

    # Probe actual collision geometry, not just the height query. At least
    # 200 environments cover all 20 columns and all ten difficulty levels.
    env.terrain_levels[:] = c.ids % env.max_terrain_level
    env.env_origins[:] = env.terrain_origins[env.terrain_levels, env.terrain_types]
    env.actions.zero_()
    env.dof_state[:, 1].zero_()
    env.dof_vel.zero_()
    env.reset_idx(c.ids)
    neutral = torch.zeros_like(env.actions)
    for _ in range(75):
        env.step(neutral)
    through = int((env.base_height < -0.2).sum())
    print(f"{device}: free falls below terrain at 0.75 s = {through}/{n}")
    assert torch.isfinite(env.base_height).all() and through == 0
    if trace is not None:
        np.savez_compressed(
            trace, states=torch.stack(path).cpu().numpy(), final_height=env.base_height.cpu().numpy()
        )
    check_placements(c)
    if n >= 200:
        terrain = env.terrain_types

        def columns(name):
            return torch.unique(terrain[c.family == env.terrain_family_names.index(name)])

        speed = torch.where(c.ids % 2 == 0, 1.0, -1.0)
        c.place_standing(c.ids, 0.88, columns("rough_slope"), speed, columns("stairs_up"))
        x = env.root_states[:, 0] - env.env_origins[:, 0]
        edge = x.abs() > 1.05
        assert 0.19 < edge.float().mean().item() < 0.53
        assert (x[edge].abs() >= 1.099).all() and (x[edge].abs() <= 3.401).all()
        assert (x[edge] * speed[edge] > 0).float().mean() > 0.5
        pixels = (
            ((env.root_states[:, :2] + env.cfg.terrain.border_size) / env.cfg.terrain.horizontal_scale)
            .round()
            .long()
        )
        ground = env.height_samples[pixels[:, 0], pixels[:, 1]] * env.cfg.terrain.vertical_scale
        clearance = (env.root_states[:, 2] - ground)[edge]
        assert (clearance >= 0.0999).all() and (clearance <= 0.2057).all()
        assert torch.isfinite(c._physics(neutral)[0]).all()
        print(f"{device}: verified {int(edge.sum())} edge starts above the local terrain")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--num-envs", type=int, default=400)
    parser.add_argument("--skip-visuals", action="store_true")
    parser.add_argument("--parallel-pairs", action="store_true")
    parser.add_argument("--trace", type=Path, help="Save a short trajectory for paired asset checks")
    args = parser.parse_args()
    check(args.device, args.num_envs, args.skip_visuals, args.trace, args.parallel_pairs)
