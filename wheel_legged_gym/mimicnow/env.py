"""Create the original 0bug environment with the physical forward convention."""

import tempfile
import xml.etree.ElementTree as ET
from contextlib import contextmanager
from copy import copy, deepcopy
from pathlib import Path
from types import SimpleNamespace

from isaacgym import gymapi

from wheel_legged_gym import WHEEL_LEGGED_GYM_ROOT_DIR
from wheel_legged_gym.envs import task_registry

JOINTS = ("lf0_Joint", "lf1_Joint", "l_wheel_Joint", "rf0_Joint", "rf1_Joint", "r_wheel_Joint")


@contextmanager
def training_asset(cfg, skip_visuals):
    """Avoid a second import of 90 MB of STL data during headless training.

    Preserve every collision element and the original mesh files. Isaac Gym
    consumes this temporary URDF synchronously in make_env. Never write into
    the source asset directory, which can be shared by multiple trainings.
    """
    if not skip_visuals:
        yield
        return
    filename = cfg.asset.file
    original = Path(filename.format(WHEEL_LEGGED_GYM_ROOT_DIR=WHEEL_LEGGED_GYM_ROOT_DIR))
    tree = ET.parse(original)
    for link in tree.findall("link"):
        for visual in link.findall("visual"):
            link.remove(visual)
    with tempfile.TemporaryDirectory(prefix="0bug_") as directory:
        root = Path(directory)
        (root / "meshes").symlink_to(original.parent.parent / "meshes", target_is_directory=True)
        asset = root / "urdf" / original.name
        asset.parent.mkdir()
        tree.write(asset, encoding="utf-8")
        cfg.asset.file = str(asset)
        try:
            yield
        finally:
            cfg.asset.file = filename


def paired_registry(registry, name):
    """Build two physical copies of each randomized robot, in separate collision groups.

    Installing a class on a private copy keeps subsequent evaluations and
    CTS training in this process independent of the pairing convention.
    """
    parent = registry.get_task_class(name)

    class PairedRobot(parent):
        def _process_rigid_shape_props(self, props, env_id):
            result = super()._process_rigid_shape_props(props, env_id)
            # The parent samples all coefficients on the first actor.
            if env_id == 0:
                for x in (self.friction_coef, self.restitution_coef):
                    x[1::2].copy_(x[::2])
            return result

        def _process_rigid_body_props(self, props, env_id):
            # Reuse the actual per-link properties, including the sampled
            # inertias which are not recoverable from the actor observations.
            if env_id % 2 == 0:
                self._paired_bodies = super()._process_rigid_body_props(props, env_id)
                if env_id == 0:
                    for x in (self.base_mass, self.base_com):
                        x[1::2].copy_(x[::2])
            return self._paired_bodies

    local = copy(registry)
    local.task_classes = {**registry.task_classes, name: PairedRobot}
    return local


def make_env(count, device, seed, *, skip_visuals=False, parallel_pairs=False):
    name = "wheel_legged_moe_cts"
    cfg = deepcopy(task_registry.get_cfgs(name)[0])
    cfg.commands.lin_vel_x_sign = -1.0
    # Avoid thousands of per-actor debug lines in the training and evaluation logs.
    cfg.quiet_armature = True
    cuda = device.startswith("cuda")
    args = SimpleNamespace(
        num_envs=count,
        sim_device=device,
        seed=seed,
        headless=True,
        physics_engine=gymapi.SIM_PHYSX,
        use_gpu=cuda,
        use_gpu_pipeline=cuda,
        subscenes=0,
        num_threads=0 if cuda else 2,
    )
    if parallel_pairs and count % 2:
        raise ValueError("Parallel pairs require an even number of robots")
    registry = paired_registry(task_registry, name) if parallel_pairs else task_registry
    with training_asset(cfg, skip_visuals):
        env, _ = registry.make_env(name, args=args, env_cfg=cfg)
    if parallel_pairs:
        # The last pair in a column can straddle a terrain boundary.
        for key in (
            "default_dof_pos",
            "p_gains",
            "d_gains",
            "torques_scale",
            "terrain_types",
            "terrain_family_ids",
        ):
            x = getattr(env, key)
            x[1::2].copy_(x[::2])
        env.env_origins[:] = env.terrain_origins[env.terrain_levels, env.terrain_types]
    if (
        tuple(env.dof_names) != JOINTS
        or env.num_obs != 25
        or env.obs_history_length != 5
        or abs(env.dt - 0.01) > 1e-8
        or cfg.control.decimation != 2
        or cfg.domain_rand.randomize_action_delay
        or cfg.domain_rand.push_robots
    ):
        raise ValueError("Expected 0bug joint order, 100 Hz, two substeps and no action delay or pushes")
    # Terrain generation requires curriculum=True. From here the sampler
    # (or the fixed evaluation protocol) owns level selection and commands.
    cfg.terrain.curriculum = False
    cfg.commands.curriculum = False
    return env
