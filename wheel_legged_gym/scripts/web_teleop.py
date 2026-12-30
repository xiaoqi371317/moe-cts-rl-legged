"""Drive the 0bug student policy in Isaac Gym through a loopback-only web UI."""

import argparse
import json
import signal
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import parse_qs, urlsplit
from xml.etree import ElementTree

from isaacgym import gymapi, gymtorch
import torch

import wheel_legged_gym.envs
from wheel_legged_gym import WHEEL_LEGGED_GYM_ROOT_DIR
from wheel_legged_gym.mimicnow.policy import FORMAT, from_checkpoint
from wheel_legged_gym.rsl_rl.modules.actor_critic_moe_cts import ActorCriticMoECTS
from wheel_legged_gym.utils import task_registry


SCENES = ("flat", "smooth_slope", "rough_slope", "stairs_up", "stairs_down")
HEIGHTS = (0.12, 0.16, 0.20)
WATCHDOG_S = 0.35
COMMAND_OBS = slice(6, 9)
PAGE = Path(__file__).with_name("web_teleop.html")


def model_geometry(names):
    path = Path(WHEEL_LEGGED_GYM_ROOT_DIR) / "assets/0bug/urdf/0bug.urdf"
    root = ElementTree.parse(path).getroot()
    joints = []
    for joint in root.findall("joint"):
        origin = joint.find("origin")
        joints.append({
            "child": joint.find("child").get("link"),
            "parent": joint.find("parent").get("link"),
            "xyz": [float(value) for value in origin.get("xyz").split()],
            "rpy": [float(value) for value in origin.get("rpy").split()],
            "axis": [float(value) for value in joint.find("axis").get("xyz").split()],
            "index": names.index(joint.get("name")),
        })
    return joints


class Teleop:
    def __init__(self, checkpoint_path, device, current_cts=False):
        task = "wheel_legged_moe_cts"
        cfg, _ = task_registry.get_cfgs(task)
        cfg.env.num_envs = cfg.terrain.num_cols
        cfg.env.episode_length_s = 24 * 3600
        cfg.terrain.max_init_terrain_level = 0
        cfg.commands.curriculum = False
        cfg.commands.heading_command = False
        cfg.domain_rand.push_robots = False
        cfg.quiet_armature = True
        args = SimpleNamespace(num_envs=cfg.env.num_envs, seed=42, physics_engine=gymapi.SIM_PHYSX,
            use_gpu=True, use_gpu_pipeline=True, subscenes=0, num_threads=0,
            sim_device=device, headless=True)
        self.env, _ = task_registry.make_env(task, args=args, env_cfg=cfg)
        cfg.terrain.curriculum = False
        self.cfg = cfg
        env = self.env
        self.ids = []
        for name in SCENES:
            matching = (env.terrain_family_ids == env.terrain_family_names.index(name)).nonzero().flatten()
            self.ids.append(int(matching[1]))
        self.cols = env.terrain_types[self.ids].cpu().tolist()
        self.meta = {"levels": cfg.terrain.num_rows, "heights": HEIGHTS, "joints": model_geometry(env.dof_names)}
        self.terrains = {}
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        if checkpoint.get("format") == FORMAT:
            self.policy, self.meta["iteration"] = from_checkpoint(checkpoint, env.device)
            self.forward_sign = 1.  # +command means -X on the 0bug.
            cfg.commands.lin_vel_x_sign = -1.
        elif checkpoint.get("format") == "moectswheel-cts-v1":
            self.meta["iteration"] = checkpoint["iter"]
            self.policy = ActorCriticMoECTS(**checkpoint["model_cfg"]).to(env.device).eval()
            self.policy.load_state_dict(checkpoint["model_state_dict"])
            self.forward_sign = 1. if current_cts else -1.  # Bundled model_50000.pt uses +X.
            cfg.commands.lin_vel_x_sign = -self.forward_sign
        else:
            raise ValueError("Expected a MoE-CTS or 0bug MimicNow checkpoint")
        self.ids_tensor = torch.as_tensor(self.ids, device=env.device)
        self.neutral = torch.zeros((env.num_envs, env.num_actions), device=env.device)
        self.heading = torch.tensor([0., 0., 1., 0.], device=env.device)
        env._reset_root_states = self.reset_root
        self.scene, self.level, self.serial, self.resets = 0, 3, 0, 0
        self.state = {}
        self.lock = threading.Lock()
        self.command = (0, 0, 1)
        self.updated = float("-inf")
        self.last_owner = None
        self.pending = None
        for key, value in (("lin_vel_x", 0.), ("ang_vel_yaw", 0.), ("height", HEIGHTS[1])):
            env.command_ranges[key][:] = value
        env.reset()
        self.select(self.scene, self.level)

    def reset_root(self, env_ids):
        env = self.env
        env.root_states[env_ids] = env.base_init_state
        env.root_states[env_ids, :3] += env.env_origins[env_ids]
        selected = self.ids[self.scene]
        if (env_ids == selected).any():
            env.root_states[selected, 0] += (-2.55, 0., 0., -3.2, -3.2)[self.scene]
            pixels = ((env.root_states[selected, :2] + self.cfg.terrain.border_size)
                / self.cfg.terrain.horizontal_scale).round().long()
            env.root_states[selected, 2] = (env.height_samples[pixels[0], pixels[1]]
                * self.cfg.terrain.vertical_scale + env.base_init_state[2])
            env.root_states[selected, 3:7] = self.heading
            env.root_states[selected, 7:] = 0
        gym_ids = env_ids.int()
        env.gym.set_actor_root_state_tensor_indexed(env.sim, gymtorch.unwrap_tensor(env.root_states),
            gymtorch.unwrap_tensor(gym_ids), len(env_ids))

    @torch.inference_mode()
    def select(self, scene, level):
        self.scene, self.level = scene, level
        self.serial += 1
        self.resets = 0
        env_id = self.ids[scene]
        env = self.env
        env.terrain_levels[env_id] = level
        env.env_origins[env_id] = env.terrain_origins[level, self.cols[scene]]
        self.center = env.terrain.env_origins[level, self.cols[scene]].tolist()
        mesh = env.terrain
        row = mesh.border + level * mesh.length_per_env_pixels
        col = mesh.border + self.cols[scene] * mesh.width_per_env_pixels
        vertices = mesh.vertices.reshape(mesh.tot_rows, mesh.tot_cols, 3)
        patch = vertices[row:row+mesh.length_per_env_pixels, col:col+mesh.width_per_env_pixels].copy()
        patch[..., :2] -= mesh.cfg.border_size
        patch -= mesh.env_origins[level, self.cols[scene]]
        with self.lock:
            self.terrains[(scene, level)] = json.dumps(patch.astype(float).round(4).tolist(), separators=(",", ":")).encode()
        # Revisiting a tile must not import its last speed/turn request into
        # the new five-frame starting history.
        for key, value in (("lin_vel_x", 0.), ("ang_vel_yaw", 0.), ("height", HEIGHTS[1])):
            env.command_ranges[key][env_id] = value
        self.restart_selected()
        self.publish(0, 0, HEIGHTS[1])

    def restart_selected(self):
        # dof_vel is a finite difference after the first substep. Clear the
        # simulator velocities too, and never carry history from the previous tile.
        env = self.env
        env_id = self.ids[self.scene]
        env.dof_state.view(env.num_envs, env.num_actions, 2)[env_id, :, 1] = 0.
        env.actions[env_id] = 0.
        env.action_fifo[env_id] = 0.
        env.reset_idx(self.ids_tensor[self.scene:self.scene+1])
        self.obs, _, _, _, _, self.history = env.step(self.neutral)
        self.history[env_id] = self.obs[env_id].repeat(env.obs_history_length)

    def publish(self, drive, turn, height):
        env = self.env
        env_id = self.ids[self.scene]
        values = torch.cat((env.root_states[env_id, :7], env.dof_pos[env_id],
                            -env.base_lin_vel[env_id, :1], env.base_height[env_id:env_id+1])).tolist()
        state = {"scene": self.scene, "level": self.level, "serial": self.serial, "resets": self.resets,
                 "center": self.center, "pose": values[:-2], "speed": values[-2], "actualHeight": values[-1],
                 "drive": drive, "turn": turn, "height": height}
        with self.lock:
            self.state = state

    def submit(self, data):
        if not isinstance(data, dict):
            raise ValueError("Expected an object")
        drive, turn, height = (data[key] for key in ("drive", "turn", "height"))
        if any(type(value) is not int for value in (drive, turn, height)):
            raise ValueError("Invalid control")
        if drive not in (-1, 0, 1) or turn not in (-1, 0, 1) or height not in range(len(HEIGHTS)):
            raise ValueError("Invalid control")
        owner = data.get("owner")
        if not isinstance(owner, str) or not (1 <= len(owner) <= 80):
            raise ValueError("Invalid controller")
        change = data.get("select")
        if change is not None:
            if (not isinstance(change, list) or len(change) != 2 or any(type(value) is not int for value in change)
                    or change[0] not in range(len(SCENES)) or change[1] not in range(self.meta["levels"])):
                raise ValueError("Invalid terrain")
        with self.lock:
            current = time.monotonic()
            if owner != self.last_owner and current - self.updated < WATCHDOG_S:
                return None
            self.last_owner = owner
            self.updated = current
            self.command = (drive, turn, height)
            if change is not None:
                self.pending = tuple(change)
            return self.state

    @torch.inference_mode()
    def run(self, stop):
        env = self.env
        next_tick = time.monotonic()
        frame_no = 0
        while not stop.is_set():
            now = time.monotonic()
            with self.lock:
                since = now - self.updated
                drive, turn, height_index = self.command
                change, self.pending = self.pending, None
            if change is not None:
                self.select(*change)
            if since > WATCHDOG_S:
                drive = turn = 0
            if since > 1.5:
                next_tick = now
                stop.wait(.05)
                continue
            speed, yaw, height = drive * .75, turn * .85, HEIGHTS[height_index]
            env_id = self.ids[self.scene]
            policy_speed = self.forward_sign * speed
            for key, value in (("lin_vel_x", policy_speed), ("ang_vel_yaw", yaw), ("height", height)):
                env.command_ranges[key][env_id] = value
            env.commands[env_id, :3] = env.commands.new_tensor([policy_speed, yaw, height])
            self.obs[env_id, COMMAND_OBS] = env.commands[env_id, :3] * env.commands_scale
            self.history[env_id, -19:-16] = self.obs[env_id, COMMAND_OBS]
            self.obs, _, _, done, _, self.history = env.step(self.policy(self.obs, self.history))
            frame_no += 1
            if done[env_id].item():
                self.restart_selected()
                self.resets += 1
            if frame_no % 4 == 0:
                inside = (env.root_states[env_id, :2] - env.env_origins[env_id, :2]).abs().max().item() < 3.75
                if not inside:
                    self.restart_selected()
                    self.resets += 1
                self.publish(speed, yaw, height)
            next_tick = max(next_tick + env.dt, now)
            stop.wait(max(0, next_tick - time.monotonic()))


def make_handler(sim, port):
    class Handler(BaseHTTPRequestHandler):
        def setup(self):
            super().setup()
            self.request.settimeout(3)

        def log_message(self, *_):
            pass

        def reply(self, status, data, content_type="application/json"):
            if not isinstance(data, bytes):
                data = json.dumps(data, allow_nan=False).encode()
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Content-Security-Policy", "default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; connect-src 'self'; frame-ancestors 'none'; base-uri 'none'")
            self.end_headers()
            self.wfile.write(data)

        def valid_host(self):
            return self.headers.get("Host") in (f"127.0.0.1:{port}", f"localhost:{port}")

        def do_GET(self):
            if not self.valid_host():
                return self.reply(403, {"error": "loopback only"})
            path = urlsplit(self.path)
            if path.path == "/":
                return self.reply(200, PAGE.read_bytes(), "text/html; charset=utf-8")
            if path.path == "/meta":
                return self.reply(200, sim.meta)
            if path.path == "/state":
                with sim.lock:
                    state = sim.state
                return self.reply(200, state)
            if path.path == "/terrain":
                try:
                    query = parse_qs(path.query)
                    key = (int(query["scene"][0]), int(query["level"][0]))
                    with sim.lock:
                        terrain = sim.terrains[key]
                    return self.reply(200, terrain)
                except (KeyError, ValueError):
                    return self.reply(404, {"error": "terrain not loaded yet"})
            return self.reply(404, {"error": "not found"})

        def do_POST(self):
            if not self.valid_host() or self.headers.get("Origin") != "http://" + self.headers.get("Host", ""):
                return self.reply(403, {"error": "same-origin controller required"})
            if self.path != "/control":
                return self.reply(404, {"error": "not found"})
            if self.headers.get_content_type() != "application/json":
                return self.reply(415, {"error": "expected JSON"})
            try:
                length = int(self.headers.get("Content-Length", 0))
                if not 1 <= length <= 1024:
                    raise ValueError("invalid size")
                state = sim.submit(json.loads(self.rfile.read(length)))
            except (KeyError, ValueError):
                return self.reply(400, {"error": "invalid command"})
            if state is None:
                return self.reply(409, {"error": "another tab is controlling"})
            return self.reply(200, state)

    return Handler


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--port", type=int, default=18765)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--current-cts", action="store_true", help="For CTS trained with forward along -X")
    args = parser.parse_args()
    stop = threading.Event()
    signal.signal(signal.SIGTERM, lambda *_: stop.set())
    signal.signal(signal.SIGHUP, lambda *_: stop.set())
    sim = Teleop(args.checkpoint, args.device, current_cts=args.current_cts)
    with ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(sim, args.port)) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        print(f"0bug web teleop ready on 127.0.0.1:{args.port}", flush=True)
        try:
            sim.run(stop)
        except KeyboardInterrupt:
            pass
        finally:
            server.shutdown()


if __name__ == "__main__":
    main()
