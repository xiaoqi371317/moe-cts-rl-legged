import tempfile
import unittest
from pathlib import Path

import torch

from wheel_legged_gym.rsl_rl.algorithms.moe_cts import split_terrain_envs
from wheel_legged_gym.rsl_rl.runners.on_policy_runner_cts import OnPolicyRunnerCTS
from wheel_legged_gym.scripts.export_moe_cts_onnx import StudentPolicy


class DummyEnv:
    device = "cpu"
    num_obs, num_privileged_obs, num_actions, obs_history_length = 25, 141, 6, 5
    terrain_family_names = ("flat", "smooth_slope", "rough_slope", "stairs_down", "stairs_up")
    terrain_family_ids = torch.arange(5).repeat_interleave(4)
    num_envs = len(terrain_family_ids)

    def reset(self):
        self.obs = torch.randn(self.num_envs, self.num_obs)
        self.history = torch.randn(self.num_envs, self.num_obs * self.obs_history_length)
        self.privileged = torch.randn(self.num_envs, self.num_privileged_obs)

    def get_observations(self):
        return self.obs, self.history

    def get_privileged_observations(self):
        return self.privileged

    def step(self, actions):
        rewards = -actions.square().mean(dim=1)
        self.obs.normal_()
        self.history.normal_()
        self.privileged.normal_()
        dones = torch.arange(self.num_envs) % 4 == 0
        return self.obs, self.privileged, rewards, dones, {"time_outs": dones}, self.history


TRAIN_CONFIG = {
    "runner": {"num_steps_per_env": 3, "save_interval": 10, "terrain_log_interval": 10},
    "moe_policy": {
        "teacher_hidden_dims": (16,), "student_hidden_dims": (16, 8),
        "actor_hidden_dims": (16,), "critic_hidden_dims": (16,),
    },
    "moe_algorithm": {
        "teacher_env_ratio": 0.75, "learning_rate": 1e-3, "student_encoder_learning_rate": 1e-3,
        "num_learning_epochs": 2, "num_mini_batches": 2, "gamma": 0.99, "lam": 0.95,
        "clip_param": 0.2, "value_loss_coef": 1.0, "entropy_coef": 0.01,
        "load_balance_coef": 0.01, "desired_kl": 0.01, "max_grad_norm": 1.0,
    },
}


class MoECTSTest(unittest.TestCase):
    def test_split_covers_all_terrains(self):
        labels = DummyEnv.terrain_family_ids
        teachers, students = split_terrain_envs(labels, 0.75)
        torch.testing.assert_close(labels[teachers].bincount(), torch.full((5,), 3))
        torch.testing.assert_close(labels[students].bincount(), torch.ones(5, dtype=torch.long))
        torch.testing.assert_close(torch.cat((teachers, students)).sort().values, torch.arange(len(labels)))
        with self.assertRaises(ValueError):
            split_terrain_envs(torch.arange(5), 0.75)

    def test_update_save_resume_and_student_inference(self):
        torch.manual_seed(7)
        env = DummyEnv()
        runner = OnPolicyRunnerCTS(env, TRAIN_CONFIG)
        encoder_weights = [
            list(encoder.parameters())[0]
            for encoder in (runner.policy.teacher_encoder, runner.policy.student_encoder)
        ]
        old_weights = [weights.detach().clone() for weights in encoder_weights]
        runner.learn(1)
        self.assertTrue(all(torch.isfinite(weights).all() for weights in encoder_weights))
        self.assertTrue(all(not torch.equal(old, new) for old, new in zip(old_weights, encoder_weights)))

        obs, history = env.get_observations()
        expected = runner.get_inference_policy()(obs, history)
        torch.testing.assert_close(StudentPolicy(runner.policy)(obs, history), expected)
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "model_1.pt"
            runner.save(checkpoint)
            resumed = OnPolicyRunnerCTS(DummyEnv(), TRAIN_CONFIG)
            resumed.load(checkpoint)
            self.assertEqual(resumed.iteration, 1)
            self.assertTrue(resumed.alg.optimizer.state)
            self.assertTrue(resumed.alg.student_optimizer.state)
            torch.testing.assert_close(resumed.get_inference_policy()(obs, history), expected)
            resumed.learn(1)
            self.assertEqual(resumed.iteration, 2)


if __name__ == "__main__":
    unittest.main()
