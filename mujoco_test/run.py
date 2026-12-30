"""0bug interactive MuJoCo and ONNX Runtime playback, CPU only."""

import argparse
import time
from pathlib import Path

import mujoco as mj
import numpy as np
import onnxruntime as ort

ROOT = Path(__file__).resolve().parent
MODELS = {
    "best": "mimicnow_best",
    "fast": "mimicnow_fast",
    "terrain": "mimicnow_terrain",
    "original": "model_15000",
}
REST = np.array([0.2, 0.4, 0, -0.2, -0.4, 0])
KP = np.array([20, 20, 0] * 2)
KD = np.array([1, 1, 0.2] * 2)
LEGS = [0, 1, 3, 4]
WHEELS = [2, 5]


def demo(t):
    for end, v, w, h in [
        (1, 0, 0, 0.16),
        (4, 0.8, 0, 0.16),
        (6, 0.5, 0.9, 0.16),
        (8, 0, 0, 0.12),
        (10, -0.6, 0, 0.17),
        (12, 0, 0, 0.16),
    ]:
        if t % 12 < end:
            return (v, w, h)


class Robot:
    def __init__(self, model):
        self.m = mj.MjModel.from_xml_path(str(ROOT / "robot.xml"))
        self.d = mj.MjData(self.m)
        opt = ort.SessionOptions()
        opt.intra_op_num_threads = 1
        opt.inter_op_num_threads = 1
        self.session = ort.InferenceSession(
            str(ROOT / "weights" / (MODELS[model] + ".onnx")),
            opt,
            providers=["CPUExecutionProvider"],
        )
        self.reset()

    def reset(self):
        mj.mj_resetData(self.m, self.d)
        self.d.qpos[7:] = REST
        self.prev = np.zeros(6)
        self.hist = None
        mj.mj_forward(self.m, self.d)

    def rot(self):
        R = np.empty(9)
        mj.mju_quat2Mat(R, self.d.qpos[3:7])
        return R.reshape(3, 3)

    def state(self):
        R = self.rot()
        return np.array(
            [-self.d.qvel[:3] @ R[:, 0], self.d.qvel[5], self.d.qpos[2], R[2, 2]]
        )

    def step(self, cmd):
        d = self.d
        obs = np.concatenate(
            (
                d.qvel[3:6] * 0.25,
                -self.rot()[2],
                np.multiply(cmd, [2, 0.25, 5]),
                (d.qpos[7:] - REST)[LEGS],
                d.qvel[6:] * 0.05,
                self.prev,
            )
        ).astype(np.float32)
        if self.hist is None:
            self.hist = np.tile(obs, (5, 1))
        else:
            self.hist[:-1] = self.hist[1:]
            self.hist[-1] = obs
        self.prev = self.session.run(
            None,
            {
                "obs": obs.clip(-100, 100)[None],
                "obs_history": self.hist.reshape(1, 125),
            },
        )[0][0].clip(-100, 100)
        if not np.isfinite(self.prev).all():
            raise ValueError("Nonfinite policy output")
        vel = np.zeros(6)
        vel[WHEELS] = 10 * self.prev[WHEELS]
        for _ in range(2):
            d.ctrl[:] = np.clip(
                KP * (REST + 0.5 * self.prev - d.qpos[7:]) + KD * (vel - d.qvel[6:]),
                -50,
                50,
            )
            mj.mj_step(self.m, d)
        return self.state()


def check(name):
    bot = Robot(name)
    rows = []
    for i in range(1200):
        rows.append(bot.step(demo(i / 100)))
    a = np.array(rows)
    means = [a[i - 65 : i].mean(0) for i in (100, 400, 600, 800, 1000, 1200)]
    print(name, "min upright", round(a[:, 3].min(), 3), "mean v, yaw, height, upright")
    print(np.round(means, 3))
    passed = (
        np.isfinite(a).all()
        and a[:, 3].min() > 0.5
        and means[1][0] > 0.35
        and means[2][1] > 0.35
        and means[4][0] < -0.25
        and means[3][2] < means[4][2] - 0.015
    )
    print("PASS" if passed else "Tracking threshold missed", name)
    return passed


def play(name, auto, seconds=0):
    import mujoco.viewer

    bot = Robot(name)
    cmd = np.array([0.0, 0.0, 0.16])
    keys = []
    print("W/S speed, A/D yaw, F height, X stop, R reset, M demo, P pause", flush=True)
    with mujoco.viewer.launch_passive(
        bot.m, bot.d, key_callback=keys.append, show_left_ui=False, show_right_ui=False
    ) as window:
        window.cam.distance = 1.65
        window.cam.azimuth = 65
        window.cam.elevation = -16
        paused = False
        tick = 0
        deadline = time.perf_counter()
        end = deadline + seconds if seconds else float("inf")
        while window.is_running() and time.perf_counter() < end:
            while keys:
                k = chr(keys.pop(0))
                if k == "R":
                    bot.reset()
                    tick = 0
                    cmd[:] = [0, 0, 0.16]
                if k == "P":
                    paused = not paused
                if k == "M":
                    auto = not auto
                    tick = 0
                if k in "WSADFX":
                    auto = False
                    if k == "X":
                        cmd[:2] = 0
                    if k == "F":
                        cmd[2] = next(
                            (h for h in (0.12, 0.16, 0.20) if h > cmd[2] + 0.001), 0.12
                        )
                    if k in "WS":
                        cmd[0] += 0.25 if k == "W" else -0.25
                    if k in "AD":
                        cmd[1] += 0.25 if k == "A" else -0.25
                    cmd[:2] = np.clip(cmd[:2], -2, 2)
                print("demo", auto, "pause", paused, "commands", cmd, flush=True)
            if not paused:
                if auto:
                    cmd[:] = demo(tick / 100)
                bot.step(cmd)
                tick += 1
            with window.lock():
                window.cam.lookat[:] = bot.d.qpos[:3]
                window.cam.lookat[2] += 0.09
            if tick % 5 == 0 or paused:
                mode = "PAUSED" if paused else "DEMO" if auto else "MANUAL"
                values = "\n".join(
                    f"{c:+.2f}  /  {s:+.2f}" for c, s in zip(cmd, bot.state())
                )
                window.set_texts(
                    [
                        (
                            None,
                            None,
                            f"0bug  {name}  {mode}\nSpeed m/s\nYaw rad/s\nHeight m",
                            "Target / Actual\n" + values,
                        ),
                        (
                            None,
                            mj.mjtGridPos.mjGRID_BOTTOMLEFT,
                            "W/S speed   A/D yaw   F height   X stop   R reset   P pause   M demo",
                            "",
                        ),
                    ]
                )
            window.sync()
            deadline = max(deadline + 0.01, time.perf_counter() - 0.03)
            time.sleep(max(0, deadline - time.perf_counter()))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", choices=MODELS, default="best")
    p.add_argument("--demo", action="store_true")
    p.add_argument(
        "--seconds", type=float, default=0, help="Close viewer after this many seconds"
    )
    p.add_argument("--check", action="store_true")
    p.add_argument("--all", action="store_true")
    args = p.parse_args()
    if args.check or args.all:
        status = {k: check(k) for k in (MODELS if args.all else [args.model])}
        raise SystemExit(int(not all(status.values())))
    play(args.model, args.demo, args.seconds)
