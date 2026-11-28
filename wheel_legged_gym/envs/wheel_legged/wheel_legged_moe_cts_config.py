from .wheel_legged_config import WheelLeggedCfg, WheelLeggedCfgPPO


class WheelLeggedMoECTSCfg(WheelLeggedCfg):
    class env(WheelLeggedCfg.env):
        num_envs = 4096

    class terrain(WheelLeggedCfg.terrain):
        mesh_type = "trimesh"
        use_generated_families = True
        curriculum = True
        max_init_terrain_level = 1
        terrain_proportions = [0.20, 0.20, 0.20, 0.20, 0.20, 0.0]

    class asset(WheelLeggedCfg.asset):
        file = "{WHEEL_LEGGED_GYM_ROOT_DIR}/assets/0bug/urdf/0bug.urdf"


class WheelLeggedMoECTSTrainCfg(WheelLeggedCfgPPO):
    class runner(WheelLeggedCfgPPO.runner):
        runner_class_name = "OnPolicyRunnerCTS"
        policy_class_name = "ActorCriticMoECTS"
        algorithm_class_name = "MoECTS"
        experiment_name = "wheel_legged_moe_cts"
        num_steps_per_env = 24
        save_interval = 50
        terrain_log_interval = 10

    class moe_policy:
        expert_num = 8
        latent_dim = 32
        init_noise_std = 1.0
        teacher_hidden_dims = (512, 256)
        student_hidden_dims = (512, 256, 256)
        actor_hidden_dims = (512, 256, 128)
        critic_hidden_dims = (512, 256, 128)

    class moe_algorithm:
        teacher_env_ratio = 0.75
        value_loss_coef = 1.0
        entropy_coef = 0.01
        load_balance_coef = 0.01
        clip_param = 0.2
        num_learning_epochs = 5
        num_mini_batches = 4
        learning_rate = 1e-3
        student_encoder_learning_rate = 1e-3
        desired_kl = 0.01
        gamma = 0.99
        lam = 0.95
        max_grad_norm = 1.0
