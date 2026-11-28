import torch
from torch import nn
from torch.nn import functional as F
from torch.distributions import Normal


def mlp(input_dim, hidden_dims, output_dim):
    layers = []
    for width in hidden_dims:
        layers.extend((nn.Linear(input_dim, width), nn.ELU()))
        input_dim = width
    return nn.Sequential(*layers, nn.Linear(input_dim, output_dim))


class StudentMoEEncoder(nn.Module):
    def __init__(self, history_dim, latent_dim, expert_num, hidden_dims):
        super().__init__()
        self.expert_num = expert_num
        self.latent_dim = latent_dim
        expert_width = hidden_dims[-1]
        self.backbone = nn.Sequential(
            mlp(history_dim, hidden_dims[:-1], expert_num * expert_width), nn.ELU()
        )
        self.experts = nn.Conv1d(
            expert_num * expert_width, expert_num * latent_dim, 1, groups=expert_num
        )
        self.gate = nn.Sequential(mlp(history_dim, hidden_dims, expert_num), nn.Softmax(dim=-1))

    def forward(self, history):
        weights = self.gate(history)
        features = self.backbone(history).unsqueeze(-1)
        latents = self.experts(features).reshape(-1, self.expert_num, self.latent_dim)
        return F.normalize((weights.unsqueeze(-1) * latents).sum(dim=1), dim=-1), weights


class ActorCriticMoECTS(nn.Module):
    def __init__(
        self, obs_dim, history_dim, privileged_dim, action_dim,
        expert_num=8, latent_dim=32, init_noise_std=1.0,
        teacher_hidden_dims=(512, 256), student_hidden_dims=(512, 256, 256),
        actor_hidden_dims=(512, 256, 128), critic_hidden_dims=(512, 256, 128),
    ):
        super().__init__()
        self.teacher_encoder = mlp(privileged_dim, teacher_hidden_dims, latent_dim)
        self.student_encoder = StudentMoEEncoder(
            history_dim, latent_dim, expert_num, student_hidden_dims
        )
        self.actor = mlp(latent_dim + obs_dim, actor_hidden_dims, action_dim)
        self.critic = mlp(latent_dim + privileged_dim, critic_hidden_dims, 1)
        self.log_std = nn.Parameter(torch.full((action_dim,), float(init_noise_std)).log())

    def encode_teacher(self, privileged_obs):
        return F.normalize(self.teacher_encoder(privileged_obs), dim=-1)

    def policy_value(self, obs, history, privileged_obs, is_teacher):
        if is_teacher:
            latent = self.encode_teacher(privileged_obs)
        else:
            with torch.no_grad():
                latent, _ = self.student_encoder(history)
        mean = self.actor(torch.cat((latent, obs), dim=-1))
        std = self.log_std.clamp(-8.0, 2.0).exp().expand_as(mean)
        value = self.critic(torch.cat((latent.detach(), privileged_obs), dim=-1)).squeeze(-1)
        return Normal(mean, std, validate_args=False), value

    def forward(self, obs, obs_history):
        latent, _ = self.student_encoder(obs_history)
        return self.actor(torch.cat((latent, obs), dim=-1))
