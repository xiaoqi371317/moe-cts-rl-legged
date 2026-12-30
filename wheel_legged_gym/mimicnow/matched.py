"""Share the post-contact physical state, kinematic history and noise in a paired test."""

import torch
from isaacgym import gymtorch


@torch.no_grad()
def release_contacts(env):
    """Break persistent PhysX contact pairs between independent trials.

    These unscored substeps occur outside the episode. No env.step, command
    resampling, observation noise or controller calls are made in this gap.
    """
    gym, sim = env.gym, env.sim
    env.root_states[:] = env.base_init_state
    env.root_states[:, :3] += env.terrain_origins[0, env.terrain_types]
    env.root_states[:, 2] += 2.0
    dofs = env.dof_state.view(env.num_envs, env.num_actions, 2)
    dofs[:, :, 0] = env.default_dof_pos
    dofs[:, :, 1] = 0.0
    force = torch.zeros_like(env.actions)
    gym.set_actor_root_state_tensor(sim, gymtorch.unwrap_tensor(env.root_states))
    gym.set_dof_state_tensor(sim, gymtorch.unwrap_tensor(env.dof_state))
    for _ in range(4):
        gym.set_dof_actuation_force_tensor(sim, gymtorch.unwrap_tensor(force))
        gym.simulate(sim)
        if env.device == "cpu":
            gym.fetch_results(sim, True)
    gym.refresh_dof_state_tensor(sim)
    gym.refresh_actor_root_state_tensor(sim)
    gym.refresh_net_contact_force_tensor(sim)
    if env.contact_forces.abs().max().item() != 0.0:
        raise RuntimeError("Unexpected contact between trials")


class MatchedStart:
    """One untouched zero-action step supplies the common start for all policies.

    The original 0.1 m spawn intersects the mesh. Parallel GPU narrow-phase
    contacts can differ even with identical pre-contact states. Take the
    *first* outcome, never select by performance, and load that state afresh
    for every controller, including the first. The solver can still diverge
    afterwards, just as in repeated trials of the same policy.
    """

    buffers = (
        "root_states",
        "dof_state",
        "dof_vel",
        "last_dof_pos",
        "last_dof_vel",
        "last_root_vel",
        "last_base_position",
        "base_lin_vel",
        "base_ang_vel",
        "projected_gravity",
        "actions",
        "last_actions",
        "action_fifo",
        "episode_length_buf",
        "envs_steps_buf",
        "fail_buf",
    )

    def __init__(self):
        self.snapshot = None

    @torch.no_grad()
    def restore(self, env, obs, history, sign):
        generator = env.observation_noise_generator
        if self.snapshot is None:
            self.snapshot = {name: getattr(env, name).clone() for name in self.buffers}
            self.commands = env.commands[:, :3].clone()
            self.commands[:, 0] *= sign
            self.obs = obs.clone()
            self.obs[:, 6] *= sign
            self.history = history.clone()
            self.history[:, 6::25] *= sign
            self.noise = generator.get_state()
        else:
            cmd = env.commands[:, :3].clone()
            cmd[:, 0] *= sign
            torch.testing.assert_close(cmd, self.commands, atol=0.0, rtol=0.0)
        # Always clear solver contact caches before applying the snapshot,
        # even on the baseline's own first trial.
        release_contacts(env)
        for name, value in self.snapshot.items():
            getattr(env, name).copy_(value)
        env.gym.set_actor_root_state_tensor(env.sim, gymtorch.unwrap_tensor(env.root_states))
        env.gym.set_dof_state_tensor(env.sim, gymtorch.unwrap_tensor(env.dof_state))
        obs.copy_(self.obs)
        history.copy_(self.history)
        obs[:, 6] *= sign
        history[:, 6::25] *= sign
        generator.set_state(self.noise)
