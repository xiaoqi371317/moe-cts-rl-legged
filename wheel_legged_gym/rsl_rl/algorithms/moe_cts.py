import torch
from torch import nn


def split_terrain_envs(terrain_ids, teacher_ratio):
    if terrain_ids.ndim != 1 or not 0 < teacher_ratio < 1:
        raise ValueError("CTS requires one terrain label per environment and a teacher ratio in (0, 1).")
    teachers, students = [], []
    for terrain_id in terrain_ids.unique():
        indices = (terrain_ids == terrain_id).nonzero(as_tuple=False).flatten()
        count = indices.numel()
        if count < 2:
            raise ValueError("Each terrain requires at least two environments for CTS.")
        student_count = count - min(max(int(count * teacher_ratio), 1), count - 1)
        mask = torch.ones(count, dtype=torch.bool, device=terrain_ids.device)
        positions = torch.arange(student_count, device=terrain_ids.device) * count // student_count
        mask[positions] = False
        students.append(indices[~mask])
        teachers.append(indices[mask])
    return torch.cat(teachers), torch.cat(students)


class MoECTS:
    def __init__(self, policy, terrain_ids, cfg):
        self.policy = policy
        self.cfg = cfg
        self.teacher_ids, self.student_ids = split_terrain_envs(terrain_ids, cfg["teacher_env_ratio"])
        self.ppo_parameters = [
            *policy.teacher_encoder.parameters(), *policy.actor.parameters(),
            *policy.critic.parameters(), policy.log_std,
        ]
        self.optimizer = torch.optim.Adam(self.ppo_parameters, lr=cfg["learning_rate"])
        self.student_optimizer = torch.optim.Adam(
            policy.student_encoder.parameters(), lr=cfg["student_encoder_learning_rate"]
        )

    @torch.no_grad()
    def act(self, obs, history, privileged_obs, sample=True):
        action_dim = self.policy.log_std.numel()
        actions = obs.new_empty((obs.shape[0], action_dim))
        mean, std = torch.empty_like(actions), torch.empty_like(actions)
        values, log_probs = obs.new_empty(obs.shape[0]), obs.new_empty(obs.shape[0])
        for ids, teacher in ((self.teacher_ids, True), (self.student_ids, False)):
            distribution, value = self.policy.policy_value(
                obs[ids], history[ids], privileged_obs[ids], teacher
            )
            values[ids] = value
            if sample:
                sampled = distribution.sample()
                actions[ids] = sampled
                mean[ids], std[ids] = distribution.mean, distribution.stddev
                log_probs[ids] = distribution.log_prob(sampled).sum(dim=-1)
        if not sample:
            return values
        return {"actions": actions, "mean": mean, "std": std, "values": values, "log_probs": log_probs}

    @torch.no_grad()
    def compute_returns(self, rollout, last_values):
        advantages = torch.empty_like(rollout["values"])
        advantage = torch.zeros_like(last_values)
        gamma, lam = self.cfg["gamma"], self.cfg["lam"]
        for step in reversed(range(advantages.shape[0])):
            nonterminal = ~rollout["dones"][step]
            values = rollout["values"][step]
            delta = rollout["rewards"][step] + gamma * last_values * nonterminal - values
            advantage = delta + gamma * lam * nonterminal * advantage
            advantages[step] = advantage
            last_values = values
        rollout["returns"].copy_(advantages + rollout["values"])
        rollout["advantages"].copy_((advantages - advantages.mean()) / (advantages.std(unbiased=False) + 1e-8))

    def _minibatches(self, steps, num_envs):
        num_batches = self.cfg["num_mini_batches"]
        device = self.teacher_ids.device
        offsets = torch.arange(steps, device=device).unsqueeze(-1) * num_envs
        groups = []
        for ids in (self.teacher_ids, self.student_ids):
            indices = (offsets + ids).flatten()
            if indices.numel() < num_batches:
                raise ValueError("Not enough teacher or student samples for the configured minibatches.")
            groups.append(indices)
        for _ in range(self.cfg["num_learning_epochs"]):
            shuffled = [group[torch.randperm(group.numel(), device=device)] for group in groups]
            yield from zip(*(indices.tensor_split(num_batches) for indices in shuffled))

    def _ppo_loss(self, batch, teacher_indices, student_indices):
        indices = torch.cat((teacher_indices, student_indices))
        results = []
        for ids, teacher in ((teacher_indices, True), (student_indices, False)):
            distribution, value = self.policy.policy_value(
                batch["obs"][ids], batch["history"][ids], batch["privileged"][ids], teacher
            )
            results.append((distribution.log_prob(batch["actions"][ids]).sum(dim=-1), value,
                            distribution.entropy().sum(dim=-1), distribution.mean, distribution.stddev))
        log_prob, values, entropy, mean, std = (torch.cat(parts) for parts in zip(*results))
        clip = self.cfg["clip_param"]
        ratio = (log_prob - batch["log_probs"][indices]).exp()
        advantages = batch["advantages"][indices]
        surrogate = -torch.minimum(ratio * advantages, ratio.clamp(1 - clip, 1 + clip) * advantages)
        teacher_count = teacher_indices.numel()
        policy_loss = surrogate[:teacher_count].mean() + surrogate[teacher_count:].mean()
        old_values, returns = batch["values"][indices], batch["returns"][indices]
        clipped_values = old_values + (values - old_values).clamp(-clip, clip)
        value_loss = torch.maximum((values - returns).square(), (clipped_values - returns).square()).mean()
        with torch.no_grad():
            old_mean, old_std = batch["mean"][indices], batch["std"][indices]
            kl = ((std / old_std).log() + (old_std.square() + (old_mean - mean).square())
                  / (2 * std.square()) - 0.5).sum(dim=-1).mean()
            target = self.cfg["desired_kl"]
            if target is not None:
                rate = self.optimizer.param_groups[0]["lr"]
                measured = kl.item()
                if measured > 2 * target:
                    rate = max(1e-5, rate / 1.5)
                elif 0 < measured < target / 2:
                    rate = min(1e-2, rate * 1.5)
                for group in self.optimizer.param_groups:
                    group["lr"] = rate
        loss = policy_loss + self.cfg["value_loss_coef"] * value_loss - self.cfg["entropy_coef"] * entropy.mean()
        return loss, torch.stack((policy_loss.detach(), value_loss.detach(), kl))

    def update(self, rollout):
        steps, num_envs = rollout["values"].shape
        batch = {name: value.flatten(0, 1) for name, value in rollout.items()}
        ppo_metrics, student_metrics = [], []
        for teacher_indices, student_indices in self._minibatches(steps, num_envs):
            loss, metrics = self._ppo_loss(batch, teacher_indices, student_indices)
            self.optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(self.ppo_parameters, self.cfg["max_grad_norm"], error_if_nonfinite=True)
            self.optimizer.step()
            ppo_metrics.append(metrics)
        for _, student_indices in self._minibatches(steps, num_envs):
            latent, weights = self.policy.student_encoder(batch["history"][student_indices])
            with torch.no_grad():
                target = self.policy.encode_teacher(batch["privileged"][student_indices])
            latent_loss = (latent - target).square().mean()
            usage = weights.mean(dim=0)
            balance_loss = (usage - 1 / usage.numel()).square().mean()
            self.student_optimizer.zero_grad(set_to_none=True)
            (latent_loss + self.cfg["load_balance_coef"] * balance_loss).backward()
            nn.utils.clip_grad_norm_(
                self.policy.student_encoder.parameters(), self.cfg["max_grad_norm"], error_if_nonfinite=True
            )
            self.student_optimizer.step()
            student_metrics.append(torch.cat((latent_loss.detach().view(1), balance_loss.detach().view(1), usage.detach())))
        ppo = torch.stack(ppo_metrics).mean(dim=0).tolist()
        student = torch.stack(student_metrics).mean(dim=0).tolist()
        metrics = dict(zip(("policy", "value", "kl", "latent", "load_balance"), ppo + student[:2]))
        metrics.update({"expert/{}".format(index): usage for index, usage in enumerate(student[2:])})
        return metrics
