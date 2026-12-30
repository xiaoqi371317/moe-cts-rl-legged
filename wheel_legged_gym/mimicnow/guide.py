"""Optional transfer from an existing CTS student. Disabled for scratch runs."""

import torch
from torch import nn


class CTSGuide(nn.Module):
    def __init__(self, model, legacy):
        super().__init__()
        self.model = model.eval().requires_grad_(False)
        signs = torch.ones(25)
        if legacy:
            signs[6] = -1.0  # +X of bundled checkpoint vs vehicle-forward -X
        self.register_buffer("signs", signs)

    @torch.no_grad()
    def forward(self, obs, hist):
        return self.model(obs * self.signs, (hist.view(-1, 5, 25) * self.signs).flatten(1))


def load_guide(spec, device):
    from wheel_legged_gym.rsl_rl.modules.actor_critic_moe_cts import ActorCriticMoECTS

    kind, _, path = spec.partition(":")
    if not path or kind not in {"cts", "legacy"}:
        raise ValueError("Choose legacy:model_50000.pt for +X or cts:path for vehicle-forward")
    state = torch.load(path, map_location="cpu", weights_only=True)
    if state.get("format") != "moectswheel-cts-v1":
        raise ValueError("Expected a CTS checkpoint")
    policy = ActorCriticMoECTS(**state["model_cfg"])
    policy.load_state_dict(state["model_state_dict"])
    return CTSGuide(policy, kind == "legacy").to(device)
