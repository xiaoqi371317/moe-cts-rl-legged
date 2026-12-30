"""Batched PhysX collection. Retain 0bug assets, PD, randomization, sensors and terrain."""

from isaacgym import gymtorch
from isaacgym.torch_utils import quat_rotate_inverse

# isort: split
import torch

from .curriculum import Curriculum
from .dynamics import observe, reference_pose, tracking_error


class Collector:
    def __init__(self, env, carry_share=0.3, reference_share=0.5):
        self.env = e = env
        self.device, self.n = e.device, e.num_envs
        self.ids = torch.arange(self.n, device=e.device)
        self.family, self.level = e.terrain_family_ids, e.terrain_levels
        self.curriculum = Curriculum(len(e.terrain_family_names), e.max_terrain_level, e.device)
        self.cell = torch.zeros_like(self.ids)
        self.command = torch.zeros_like(e.commands[:, :3])
        self.history = torch.zeros_like(e.obs_history)
        self.age = torch.zeros_like(self.ids)
        self.grounded = torch.zeros_like(self.ids)
        self.neutral = torch.zeros_like(self.ids, dtype=torch.bool)
        self.ticks = torch.zeros_like(self.ids)
        self.total = torch.zeros(self.n, device=e.device)
        self.duration = int(e.cfg.commands.resampling_time / e.dt)
        self.carry_share = carry_share
        self.reference_share = reference_share
        self.previous = self.current = None
        self.steps = 0
        self.legs = torch.tensor([0, 1, 3, 4], device=e.device)
        self.noise = e.noise_scale_vec if e.add_noise else e.noise_scale_vec * 0.0
        self.explore = (torch.rand((self.n, 1), device=e.device) < 0.5).float()
        self.precision = torch.tensor([4.0, 4.0, 1000.0], device=e.device)
        self.counters = torch.zeros(10, device=e.device)
        self.patch = torch.tensor([7 * i + j for i in (1, 3, 5, 7, 9) for j in (1, 3, 5)], device=e.device)
        self.plant = torch.cat(
            (
                (e.default_dof_pos - e.raw_default_dof_pos).index_select(1, self.legs),
                (e.base_mass.view(-1, 1) - 17.4) / 1.5,
                e.base_com * 50.0,
                (e.friction_coef.view(-1, 1) - 1.0) * 2.5,
                (e.restitution_coef.view(-1, 1) - 0.8) * 5.0,
                (e.p_gains / e.p_gains.mean(0).clamp_min(1.0) - (e.p_gains > 0.0).float()) * 20.0,
                (e.d_gains / e.d_gains.mean(0) - 1.0) * 20.0,
                (e.torques_scale - 1.0) * 20.0,
            ),
            1,
        )
        # Algebraically the same PD as LeggedRobot._compute_torques, with action delay off.
        wheel = torch.tensor([0.0, 0.0, 1.0, 0.0, 0.0, 1.0], device=e.device)
        self.action_gain = (
            e.cfg.control.pos_action_scale * e.p_gains + e.cfg.control.vel_action_scale * e.d_gains * wheel
        )
        self.qvel = torch.zeros_like(e.dof_pos)
        self.qprev = torch.zeros_like(self.qvel)
        self.root_prev = torch.zeros_like(e.base_position)
        self._pending_placements = None
        self.restart()

    def restart(self):
        self.previous = self.current = None
        self._reset(self.ids, torch.zeros_like(self.ids, dtype=torch.bool))
        # Stagger command changes; do not treat these partial trials as complete.
        self.age.random_(0, self.duration // 25).mul_(25)

    def _heights(self, ids=None):
        # Same yaw-only transform and min-of-three lookup as LeggedRobot._get_heights.
        e = self.env
        root = e.root_states if ids is None else e.root_states[ids]
        z, w = root[:, 5:6], root[:, 6:7]
        den = (z.square() + w.square()).clamp_min(1.0e-8)
        c, sn = (w.square() - z.square()) / den, 2 * w * z / den
        x, y = e.height_points[0, :, 0], e.height_points[0, :, 1]
        cfg, grid = e.cfg.terrain, e.height_samples
        px = ((root[:, :1] + c * x - sn * y + cfg.border_size) / cfg.horizontal_scale).long()
        py = ((root[:, 1:2] + sn * x + c * y + cfg.border_size) / cfg.horizontal_scale).long()
        px.clamp_(0, grid.size(0) - 2)
        py.clamp_(0, grid.size(1) - 2)
        h = torch.minimum(grid[px, py], torch.minimum(grid[px + 1, py], grid[px, py + 1]))
        return h * cfg.vertical_scale

    def _measure(self, velocity, ids=None):
        e = self.env
        take = slice(None) if ids is None else ids
        root = e.root_states[take]
        quat = root[:, 3:7]
        grid = self._heights(ids)
        ground = grid.mean(1, keepdim=True)
        state = torch.cat(
            (
                0.25 * quat_rotate_inverse(quat, root[:, 10:13]),
                quat_rotate_inverse(quat, e.gravity_vec[take]),
                (e.dof_pos[take] - e.default_dof_pos[take]).index_select(1, self.legs),
                0.05 * self.qvel[take],
                quat_rotate_inverse(quat, velocity),
                5.0 * (root[:, 2:3] - ground),
            ),
            1,
        )
        context = torch.cat((self.plant[take], (grid.index_select(1, self.patch) - ground) * 20.0), 1)
        return state, context

    def _cache(self):
        e = self.env
        self.previous = self.current
        self.current = {
            "root": e.root_states.clone(),
            "dofs": e.dof_state.view(self.n, 6, 2).clone(),
            "s": self.state.clone(),
            "history": self.history.clone(),
            "cell": self.cell.clone(),
            "age": self.age.clone(),
            "valid": (self.state[:, 5] < -0.95) & (self.age > 10),
        }

    def _reset(self, ids, failed):
        """Restore at most one run-up per failure from this same randomized robot."""
        e = self.env
        c = self.previous
        if c is not None:
            can_restore = (
                failed
                & c["valid"][ids]
                & (c["cell"][ids] == self.cell[ids])
                & (torch.rand(len(ids), device=e.device) < self.carry_share)
            )
        else:
            can_restore = torch.zeros_like(failed)
        cell, command = self.curriculum.sample(self.family[ids])
        old = self.cell[ids]
        cell = torch.where(can_restore, old, cell)
        self.cell[ids] = cell
        self.command[ids] = torch.where(can_restore[:, None], self.command[ids], command)
        self.level[ids] = self.curriculum.level[cell]
        origins = e.terrain_origins[self.level[ids], e.terrain_types[ids]]
        e.env_origins[ids] = origins
        root = e.base_init_state.repeat(len(ids), 1)
        root[:, :3] += origins
        # The nominal wheel bottom is ~0.18 m below the body origin. Mix the
        # original 0.10 m start with less interpenetration, as in a free reset.
        root[:, 2] += 0.08 * (torch.rand(len(ids), device=e.device) < 0.5)
        root[:, :2] += torch.rand_like(root[:, :2]) * 2.0 - 1.0
        root[:, 7:] = torch.rand_like(root[:, 7:]) - 0.5
        dofs = torch.stack((e.default_dof_pos[ids], torch.zeros_like(self.qvel[ids])), -1)
        # Replace a fraction of starts by a physically attainable rolling
        # reference. This gives the model on-contact examples from step one.
        ref = (torch.rand(len(ids), device=e.device) < self.reference_share) & ~can_restore
        self.neutral[ids] = ~ref & ~can_restore
        goal = self.command[ids]
        pos, vel = reference_pose(goal)
        dofs = torch.where(ref[:, None, None], torch.stack((pos, vel), -1), dofs)
        root[:, 2] = torch.where(ref, origins[:, 2] + goal[:, 2] * 0.2 + 0.003, root[:, 2])
        root[:, 7] -= ref * goal[:, 0] * 0.5
        root[:, 12] += ref * goal[:, 1] * 4.0
        self.age[ids] = 0
        if c is not None:
            root = torch.where(can_restore[:, None], c["root"][ids], root)
            dofs = torch.where(can_restore[:, None, None], c["dofs"][ids], dofs)
            self.age[ids] = torch.where(can_restore, c["age"][ids], self.age[ids])
        self._place(ids, root, dofs)
        s, xi = self._measure(root[:, 7:10], ids)
        obs = observe(s, self.command[ids], torch.zeros_like(self.qvel[ids]))
        obs += (torch.rand_like(obs) * 2.0 - 1.0) * self.noise
        hist = obs.repeat(1, 5)
        if c is not None:
            s = torch.where(can_restore[:, None], c["s"][ids], s)
            hist = torch.where(can_restore[:, None], c["history"][ids], hist)
            self.qvel[ids] = s[:, 10:16] * 20.0
        self.history[ids] = hist
        if not hasattr(self, "state"):
            self.state, self.context = s, xi
        else:
            self.state[ids], self.context[ids] = s, xi
        self.ticks[ids], self.total[ids], self.grounded[ids] = 0, 0.0, 0
        self.counters[6] += can_restore.float().sum()
        for cache in (self.current, self.previous):
            if cache is not None:
                cache["valid"][ids] = False

    def _place(self, ids, root, dofs):
        e = self.env
        e.root_states[ids] = root
        e.dof_state.view(self.n, 6, 2)[ids] = dofs
        self.qprev[ids] = dofs[:, :, 0]
        self.qvel[ids] = dofs[:, :, 1]
        self.root_prev[ids] = root[:, :3]
        # The GPU pipeline consumes only the last indexed write for each
        # state tensor before simulate(). A reset at the end of a segment
        # and a paired restore at its start must be submitted together.
        pending = self._pending_placements
        if pending is None or len(ids) == self.n:
            self._pending_placements = ids
        elif len(pending) < self.n:
            self._pending_placements = torch.unique(torch.cat((pending, ids)))

    def flush_placements(self):
        ids = self._pending_placements
        if ids is None:
            return
        e = self.env
        self._pending_placements = None
        self._gym_ids = gym_ids = ids.int().contiguous()
        e.gym.set_dof_state_tensor_indexed(
            e.sim, gymtorch.unwrap_tensor(e.dof_state), gymtorch.unwrap_tensor(gym_ids), len(ids)
        )
        e.gym.set_actor_root_state_tensor_indexed(
            e.sim, gymtorch.unwrap_tensor(e.root_states), gymtorch.unwrap_tensor(gym_ids), len(ids)
        )

    def place_standing(self, ids, low_share, rough=None, speed=None, stairs=None):
        """Place selected robots. The caller provides one neutral control tick."""
        e = self.env
        n = len(ids)
        levels = torch.randint(e.max_terrain_level, (n,), device=self.device)
        self.level[ids] = levels
        columns = e.terrain_types[ids]
        if rough is not None:
            # Sample all columns. Extra rough patches for 24% of trials.
            columns = torch.randint(e.terrain_origins.size(1), (n,), device=self.device)
            hard = rough[torch.randint(len(rough), (n,), device=self.device)]
            if stairs is not None:
                up = stairs[torch.randint(len(stairs), (n,), device=self.device)]
                pick = torch.rand(n, device=self.device)
                columns = torch.where(pick < 0.14, up, torch.where(pick < 0.30, hard, columns))
            else:
                columns = torch.where(torch.rand(n, device=self.device) < 0.24, hard, columns)
        origins = e.terrain_origins[levels, columns]
        e.env_origins[ids] = origins
        root = e.base_init_state.repeat(n, 1)
        root[:, :3] += origins
        root[:, 2] += 0.09 * (torch.rand(n, device=self.device) >= low_share)
        root[:, :2] += 2.0 * torch.rand_like(root[:, :2]) - 1.0
        root[:, 7:] = torch.rand_like(root[:, 7:]) - 0.5
        positions = e.default_dof_pos[ids]
        if speed is not None:
            # Occasionally start directly on the approach or departure slope.
            cfg = e.cfg.terrain
            u = torch.rand(n, 4, device=self.device)
            side = speed.sign() * torch.where(u[:, 1] > 0.75, -1.0, 1.0)
            share = 0.36 if stairs is not None else 0.18
            move = (u[:, 0] < share) & (side != 0)
            x = origins[:, 0] + side * (1.1 + 2.3 * u[:, 2])
            root[:, 0] = torch.where(move, x, root[:, 0])
            pixels = ((root[:, :2] + cfg.border_size) / cfg.horizontal_scale).round().long()
            ground = e.height_samples[pixels[:, 0], pixels[:, 1]] * cfg.vertical_scale
            if stairs is not None:
                h = 0.1 + (u[:, 3] - 0.34).clamp_min(0.0) * 0.16
                root[:, 2] = torch.where(move, ground + h, root[:, 2])
                still = move & (torch.rand_like(h) < 0.33)
                root[:, 7:] *= (~still).float()[:, None]
            else:
                root[:, 2] = torch.where(move, ground + 0.117 + 0.085 * u[:, 3], root[:, 2])
        dofs = torch.stack((positions, torch.zeros_like(positions)), -1)
        self._place(ids, root, dofs)

    @torch.no_grad()
    def standing_start(self, low_share):
        """Independent trials with the stock neutral first step. Do not add to replay."""
        self.place_standing(self.ids, low_share)
        command = (torch.rand_like(self.command) - 0.5) * self.command.new_tensor([8.0, 1.0, 0.5])
        command[:, 2] += 0.75
        command[:, :2] *= torch.rand_like(command[:, :2]) > 0.3
        neutral = torch.zeros_like(self.qvel)
        s, xi = self._physics(neutral)
        obs = observe(s, command, neutral)
        obs += (2 * torch.rand_like(obs) - 1) * self.noise
        return s, xi, command, obs.repeat(1, 5)

    def _torques(self, target):
        e = self.env
        effort = target + e.p_gains * (e.default_dof_pos - e.dof_pos) - e.d_gains * self.qvel
        return (effort * e.torques_scale).clamp(-e.torque_limits, e.torque_limits)

    def substep(self, torque):
        """Advance PhysX once. Simulator calls stay outside CUDA graphs."""
        e = self.env
        self.flush_placements()
        e.gym.set_dof_actuation_force_tensor(e.sim, gymtorch.unwrap_tensor(torque))
        e.gym.simulate(e.sim)
        if e.device == "cpu":
            e.gym.fetch_results(e.sim, True)
        e.gym.refresh_dof_state_tensor(e.sim)

    def measure_joints(self):
        # The feedback graph keeps references to these buffers across updates.
        e = self.env
        self.qvel.copy_(((e.dof_pos - self.qprev + e.pi).remainder(2.0 * e.pi) - e.pi) / e.sim_params.dt)
        self.qprev.copy_(e.dof_pos)

    def measure_body(self):
        e = self.env
        velocity = (e.base_position - self.root_prev) / e.dt
        self.root_prev.copy_(e.base_position)
        return self._measure(velocity)

    def _physics(self, action):
        target = self.action_gain * action
        for _ in range(2):
            self.substep(self._torques(target))
            self.measure_joints()
        self.env.gym.refresh_actor_root_state_tensor(self.env.sim)
        return self.measure_body()

    @torch.no_grad()
    def step(self, policy, replay, noise):
        action = policy(self.history[:, -25:], self.history)
        bound = getattr(policy, "bound", 6.0)
        action = (action + torch.randn_like(action) * noise * self.explore).clamp(-bound, bound)
        if replay.startup_share:
            # Reproduce the first unactuated target in the original env.reset().
            action.masked_fill_(self.neutral[:, None], 0.0)
        nxt, context = self._physics(action)
        self.age.add_(1)
        self.ticks.add_(1)
        self.steps += 1
        # Stop failed trials early; never train on a transition back to the spawn.
        finite = torch.isfinite(nxt).all(1)
        fallen = (nxt[:, 5] > -0.5) | (nxt[:, 19] < -0.2) | (nxt[:, 19] > 2.5) | ~finite
        # A robot resting on the chassis can be nearly upright but immobile.
        # Rehearse the approach instead of collecting seconds of that fixed point.
        self.grounded.add_(1).mul_((nxt[:, 19] < 0.44) | (nxt[:, 5] > -0.925))
        stalled = self.grounded >= 30
        done = fallen | stalled | (self.age >= self.env.max_episode_length)
        nxt = torch.where(finite[:, None], nxt, self.state)
        replay.add(self.state, self.context, action, nxt, done, self.history, self.cell, self.neutral)
        self.state, self.context = nxt, context
        score = (-tracking_error(nxt, self.command).square() * self.precision).exp()
        self.total.add_(score.mean(1))
        change = (self.age % self.duration == 0) & ~done
        end = change | done
        ids = end.nonzero().flatten()
        self.counters[:3] += score.mean(0)
        self.counters[3] += (nxt[:, 5] < -0.94).float().mean()
        self.counters[4] += fallen.float().sum()
        self.counters[5] += end.float().sum()
        self.counters[7] += (~finite).float().sum()
        self.counters[8] += stalled.float().sum()
        self.counters[9] += 1
        if len(ids):
            # Very short partial windows contain no meaningful success evidence.
            review = end & ((self.ticks >= min(self.duration, 100)) | fallen | stalled)
            finished = review.nonzero().flatten()
            failed = (
                fallen[finished] | stalled[finished] | (self.total[finished] / self.ticks[finished] < 0.45)
            )
            self.curriculum.record(self.cell[finished], failed)
            changing = change.nonzero().flatten()
            if len(changing):
                cells, commands = self.curriculum.sample(self.family[changing], self.level[changing])
                self.cell[changing], self.command[changing] = cells, commands
                self.total[changing], self.ticks[changing] = 0.0, 0
                for cache in (self.previous, self.current):
                    if cache is not None:
                        cache["valid"][changing] = False
        obs = observe(nxt, self.command, action)
        obs += self.noise * (2.0 * torch.rand_like(obs) - 1.0)
        self.history = torch.cat((self.history[:, 25:], obs), 1)
        if replay.startup_share:
            self.history = torch.where(self.neutral[:, None], obs.repeat(1, 5), self.history)
        self.neutral.zero_()
        if len(ids):
            reset = done.nonzero().flatten()
            if len(reset):
                self._reset(reset, fallen[reset] | stalled[reset])
        if self.carry_share and self.steps % 25 == 0:
            self._cache()
