import os
import time

import torch

from wheel_legged_gym.rsl_rl.algorithms.moe_cts import MoECTS
from wheel_legged_gym.rsl_rl.modules.actor_critic_moe_cts import ActorCriticMoECTS


class OnPolicyRunnerCTS:
    checkpoint_format = "moectswheel-cts-v1"

    def __init__(self, env, train_cfg, log_dir=None, device="cpu"):
        self.env, self.device, self.log_dir = env, device, log_dir
        self.cfg = train_cfg["runner"]
        self.steps = self.cfg["num_steps_per_env"]
        self.iteration = 0
        self.model_cfg = {
            "obs_dim": env.num_obs,
            "history_dim": env.num_obs * env.obs_history_length,
            "privileged_dim": env.num_privileged_obs,
            "action_dim": env.num_actions,
            **train_cfg["moe_policy"],
        }
        if env.num_privileged_obs is None:
            raise ValueError("MoE-CTS requires privileged observations for the teacher.")
        self.policy = ActorCriticMoECTS(**self.model_cfg).to(device)
        terrain_ids = env.terrain_family_ids.to(device)
        if terrain_ids.unique().numel() != len(env.terrain_family_names):
            raise ValueError("Not all configured terrain families have environments; increase --num_envs.")
        self.alg = MoECTS(self.policy, terrain_ids, train_cfg["moe_algorithm"])
        for name, indices in (("teacher", self.alg.teacher_ids), ("student", self.alg.student_ids)):
            counts = torch.bincount(terrain_ids[indices], minlength=len(env.terrain_family_names)).tolist()
            print("CTS {} environments: {}".format(name, dict(zip(env.terrain_family_names, counts))))
        self.terrain_ids = terrain_ids
        self.env.reset()

    def _rollout_buffer(self, obs, history, privileged):
        prefix = (self.steps, self.env.num_envs)
        shapes = {"obs": obs.shape[1:], "history": history.shape[1:], "privileged": privileged.shape[1:]}
        shapes.update({name: (self.env.num_actions,) for name in ("actions", "mean", "std")})
        shapes.update({name: () for name in ("values", "log_probs", "rewards", "returns", "advantages")})
        rollout = {name: obs.new_empty(prefix + tuple(shape)) for name, shape in shapes.items()}
        rollout["dones"] = torch.empty(prefix, device=self.device, dtype=torch.bool)
        return rollout

    @torch.no_grad()
    def _collect(self, rollout, obs, history, privileged):
        for step in range(self.steps):
            for name, value in (("obs", obs), ("history", history), ("privileged", privileged)):
                rollout[name][step].copy_(value)
            transition = self.alg.act(obs, history, privileged)
            for name, value in transition.items():
                rollout[name][step].copy_(value)
            obs, privileged, rewards, dones, infos, history = self.env.step(
                transition["actions"].to(self.env.device)
            )
            obs, history, privileged = (value.to(self.device) for value in (obs, history, privileged))
            rewards = rewards.to(self.device).reshape(-1)
            dones = dones.to(self.device).reshape(-1).bool()
            if "time_outs" in infos:
                timeout = infos["time_outs"].to(self.device).reshape(-1).bool() & dones
                rewards = rewards + self.alg.cfg["gamma"] * transition["values"] * timeout
            rollout["rewards"][step].copy_(rewards)
            rollout["dones"][step].copy_(dones)
        self.alg.compute_returns(rollout, self.alg.act(obs, history, privileged, sample=False))
        return obs, history, privileged

    def learn(self, num_learning_iterations, init_at_random_ep_len=False):
        if init_at_random_ep_len:
            self.env.episode_length_buf.random_(0, int(self.env.max_episode_length))
        obs, history = self.env.get_observations()
        privileged = self.env.get_privileged_observations()
        obs, history, privileged = (value.to(self.device) for value in (obs, history, privileged))
        if tuple(value.shape[-1] for value in (obs, history, privileged)) != tuple(
            self.model_cfg[key] for key in ("obs_dim", "history_dim", "privileged_dim")
        ):
            raise ValueError("Environment observation dimensions do not match the CTS model.")
        rollout = self._rollout_buffer(obs, history, privileged)

        if self.log_dir is not None:
            from torch.utils.tensorboard import SummaryWriter

            writer = SummaryWriter(self.log_dir)
        else:
            writer = None
        self.policy.train()
        try:
            for _ in range(num_learning_iterations):
                start = time.perf_counter()
                obs, history, privileged = self._collect(rollout, obs, history, privileged)
                metrics = self.alg.update(rollout)
                self.iteration += 1
                fps = int(self.steps * self.env.num_envs / (time.perf_counter() - start))
                print("CTS iteration {} | {} steps/s | policy {:.4f} | value {:.4f} | latent {:.4f}".format(
                    self.iteration, fps, metrics["policy"], metrics["value"], metrics["latent"]
                ))
                if writer is not None:
                    for name, value in metrics.items():
                        writer.add_scalar("CTS/" + name, value, self.iteration)
                    writer.add_scalar("Perf/steps_per_second", fps, self.iteration)
                    self._log_terrain(writer, rollout)
                    if self.iteration % self.cfg["save_interval"] == 0:
                        self._save_iteration()
            if writer is not None and num_learning_iterations:
                self._save_iteration()
        finally:
            if writer is not None:
                writer.close()

    @torch.no_grad()
    def _log_terrain(self, writer, rollout):
        if self.iteration % self.cfg["terrain_log_interval"] != 0:
            return
        student_ids = self.alg.student_ids
        for terrain_id, name in enumerate(self.env.terrain_family_names):
            indices = student_ids[self.terrain_ids[student_ids] == terrain_id]
            writer.add_scalar("Terrain/" + name + "/student_reward", rollout["rewards"][:, indices].mean(), self.iteration)
            if hasattr(self.env, "terrain_levels"):
                levels = self.env.terrain_levels.to(self.device)[indices]
                writer.add_scalar("Terrain/" + name + "/student_level", levels.float().mean(), self.iteration)
            _, weights = self.policy.student_encoder(rollout["history"][-1, indices])
            for expert, usage in enumerate(weights.mean(dim=0).tolist()):
                writer.add_scalar("Terrain/" + name + "/expert_" + str(expert), usage, self.iteration)

    def _save_iteration(self):
        self.save(os.path.join(self.log_dir, "model_{}.pt".format(self.iteration)))

    def save(self, path):
        temporary = os.fspath(path) + ".tmp"
        torch.save({
            "format": self.checkpoint_format,
            "model_cfg": self.model_cfg,
            "model_state_dict": self.policy.state_dict(),
            "optimizer_state_dict": self.alg.optimizer.state_dict(),
            "student_optimizer_state_dict": self.alg.student_optimizer.state_dict(),
            "iter": self.iteration,
        }, temporary)
        os.replace(temporary, path)

    def load(self, path, load_optimizer=True):
        checkpoint = torch.load(path, map_location=self.device)
        if checkpoint.get("format") != self.checkpoint_format:
            raise ValueError("This checkpoint is not a moectswheel MoE-CTS checkpoint.")
        if checkpoint["model_cfg"] != self.model_cfg:
            raise ValueError("Checkpoint model configuration does not match the current CTS task.")
        self.policy.load_state_dict(checkpoint["model_state_dict"])
        if load_optimizer:
            self.alg.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
            self.alg.student_optimizer.load_state_dict(checkpoint["student_optimizer_state_dict"])
        self.iteration = checkpoint["iter"]

    def get_inference_policy(self, device=None):
        self.policy.eval()
        if device is not None:
            self.policy.to(device)
        return self.policy
