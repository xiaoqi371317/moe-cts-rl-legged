import argparse
import inspect
from pathlib import Path

import torch
from torch import nn

from wheel_legged_gym.rsl_rl.modules.actor_critic_moe_cts import ActorCriticMoECTS
from wheel_legged_gym.rsl_rl.runners.on_policy_runner_cts import OnPolicyRunnerCTS


class StudentPolicy(nn.Module):
    def __init__(self, policy):
        super().__init__()
        self.encoder = policy.student_encoder
        self.actor = policy.actor

    def forward(self, obs, obs_history):
        latent, _ = self.encoder(obs_history)
        return self.actor(torch.cat((latent, obs), dim=-1))


def export(checkpoint_path, output_path):
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    if checkpoint.get("format") != OnPolicyRunnerCTS.checkpoint_format:
        raise ValueError("Expected a moectswheel MoE-CTS checkpoint.")
    config = checkpoint["model_cfg"]
    policy = ActorCriticMoECTS(**config)
    policy.load_state_dict(checkpoint["model_state_dict"])
    student = StudentPolicy(policy).eval()
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    exporter_options = {}
    if "dynamo" in inspect.signature(torch.onnx.export).parameters:
        exporter_options["dynamo"] = False
    torch.onnx.export(
        student,
        (torch.zeros(1, config["obs_dim"]), torch.zeros(1, config["history_dim"])),
        str(output_path),
        input_names=["obs", "obs_history"],
        output_names=["actions"],
        dynamic_axes={name: {0: "batch"} for name in ("obs", "obs_history", "actions")},
        opset_version=17,
        **exporter_options,
    )
    print("Exported student policy to {}".format(output_path))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Export only the MoE-CTS student and shared actor.")
    parser.add_argument("checkpoint")
    parser.add_argument("output")
    args = parser.parse_args()
    export(args.checkpoint, args.output)
