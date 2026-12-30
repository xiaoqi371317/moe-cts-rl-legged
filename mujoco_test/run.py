"""0bug interactive MuJoCo and ONNX Runtime playback, CPU only."""

import argparse
import itertools
import time
from pathlib import Path

import glfw
import mujoco as mj
import numpy as np
import onnxruntime as ort

TRACKS = ("flat", "ramp", "stairs", "rough", "mixed")
ROOT = Path(__file__).resolve().parent
MODELS = {
    "best": "mimicnow_best",
    "5min": "mimicnow_5min",
    "early": "mimicnow_early",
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


def make_model(track):
    """A 2.4 m wide course along the physical front (-X)."""
    spec = mj.MjSpec.from_file(str(ROOT / "robot.xml"))

    def slab(x0, x1, z0, z1):
        # Specify the top edge, then offset the box centre along its normal.
        a = np.arctan2(z1 - z0, x1 - x0)
        half = 0.10
        spec.worldbody.add_geom(
            type=mj.mjtGeom.mjGEOM_BOX,
            size=[np.hypot(x1 - x0, z1 - z0) / 2, 1.2, half],
            pos=[
                -(x0 + x1) / 2 - half * np.sin(a),
                0,
                (z0 + z1) / 2 - half * np.cos(a),
            ],
            quat=[np.cos(a / 2), 0, np.sin(a / 2), 0],
            contype=1,
            conaffinity=2,
            friction=[0.9, 0.005, 0.0001],
            rgba=[0.35 + z1, 0.46 + z0, 0.56, 1],
        )

    for x0, x1, z0, z1 in surfaces(track):
        slab(x0, x1, z0, z1)
    return spec.compile()


def surfaces(track):
    if track in ("ramp", "mixed"):
        yield from [(1, 2.6, 0, 0.16), (2.6, 3.8, 0.16, 0.16), (3.8, 5.4, 0.16, 0)]
    if track in ("stairs", "mixed"):
        start = 6 if track == "mixed" else 1
        for i, h in enumerate([1, 2, 3, 4, 4, 4, 4, 3, 2, 1]):
            yield start + 0.44 * i, start + 0.44 * (i + 1), 0.025 * h, 0.025 * h
    if track in ("rough", "mixed"):
        start = 11 if track == "mixed" else 1
        heights = [0, 1, 2, 1, 3, 2, 2, 1, 0, 2, 1, 2, 3, 2, 1, 1, 0]
        for i, (a, b) in enumerate(itertools.pairwise(heights)):
            yield start + i * 0.275, start + (i + 1) * 0.275, a * 0.019, b * 0.019


def duration(track):
    return {"flat": 1200, "mixed": 3300}.get(track, 1400)


def program(track, tick):
    if track == "flat":
        return demo(tick / 100)
    if track == "mixed":
        return (0.6 if 100 <= tick < 3100 else 0, 0, 0.16)
    return drive(tick / 100)


def drive(t):
    return (0.60 if 1 <= t < 12 else 0.0, 0.0, 0.16)


class Robot:
    def __init__(self, model, track="flat"):
        self.track = track
        self.surfaces = list(surfaces(track))
        self.m = make_model(track)
        order = [self.m.joint(j).name for j in range(1, self.m.njnt)]
        if (
            order
            != [
                "lf0_Joint",
                "lf1_Joint",
                "l_wheel_Joint",
                "rf0_Joint",
                "rf1_Joint",
                "r_wheel_Joint",
            ]
            or [self.m.actuator(i).name for i in range(self.m.nu)] != order
        ):
            raise ValueError("Unexpected 0bug joint or motor order")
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
        # Report height over the top surface under the base origin.
        x = -self.d.qpos[0]
        z = 0.0
        if abs(self.d.qpos[1]) <= 1.2:
            for x0, x1, z0, z1 in self.surfaces:
                if x0 <= x < x1:
                    z = z0 + (z1 - z0) * (x - x0) / (x1 - x0)
                    break
        return np.array(
            [-self.d.qvel[:3] @ R[:, 0], self.d.qvel[5], self.d.qpos[2] - z, R[2, 2]]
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


def check(name, track="flat"):
    bot = Robot(name, track)
    rows = []
    for i in range(duration(track)):
        rows.append(bot.step(program(track, i)))
    a = np.array(rows)
    if track != "flat":
        passed = (
            np.isfinite(a).all()
            and a[:, 3].min() > 0.5
            and -bot.d.qpos[0] > (15.4 if track == "mixed" else 5.4)
            and abs(bot.d.qpos[1]) < 0.9
        )
        print(
            name,
            track,
            "forward m",
            round(-bot.d.qpos[0], 3),
            "lateral m",
            round(bot.d.qpos[1], 3),
            "min upright",
            round(a[:, 3].min(), 3),
            "PASS" if passed else "Threshold missed",
        )
        return passed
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


class Controls:
    """Own every key event. No native Simulate shortcuts are registered."""

    def __init__(self, name, track, auto):
        self.name = name
        self.track = track
        self.auto = auto
        self.paused = False
        self.reset = False
        self.held = set()
        self.speed = 0.8
        self.height = 0.16
        self.cmd = np.array([0.0, 0.0, self.height])

    def stop(self):
        self.auto = False
        self.held.clear()
        self.cmd[:2] = 0

    def key(self, window, key, scan, action, mods):
        if action == glfw.RELEASE:
            self.held.discard(key)
            return
        if action != glfw.PRESS:
            return
        if key == glfw.KEY_ESCAPE:
            glfw.set_window_should_close(window, True)
        if key in (glfw.KEY_W, glfw.KEY_S, glfw.KEY_A, glfw.KEY_D):
            self.auto = False
            self.held.add(key)
        elif key == glfw.KEY_SPACE or key == glfw.KEY_X:
            self.stop()
        elif key == glfw.KEY_P:
            self.stop()
            self.paused = not self.paused
        elif key == glfw.KEY_F:
            self.auto = False
            self.height = next(
                (v for v in (0.12, 0.16, 0.20) if v > self.height + 0.001), 0.12
            )
        elif key in (glfw.KEY_Q, glfw.KEY_E):
            self.speed = round(
                float(
                    np.clip(self.speed + (0.2 if key == glfw.KEY_E else -0.2), 0.2, 2)
                ),
                1,
            )
        elif (
            key == glfw.KEY_TAB
            or key == glfw.KEY_R
            or glfw.KEY_1 <= key <= glfw.KEY_5
            or key == glfw.KEY_M
        ):
            auto = key == glfw.KEY_M and not self.auto
            self.stop()
            self.paused = False
            self.auto = auto
            self.reset = True
            self.height = 0.16
            self.cmd[2] = self.height
            if key == glfw.KEY_TAB:
                names = [
                    n
                    for n, f in MODELS.items()
                    if (ROOT / "weights" / (f + ".onnx")).exists()
                ]
                self.name = names[(names.index(self.name) + 1) % len(names)]
            elif glfw.KEY_1 <= key <= glfw.KEY_5:
                self.track = TRACKS[key - glfw.KEY_1]

    def update(self, tick):
        if self.auto:
            self.cmd[:] = program(self.track, tick)
        else:
            v = self.speed * ((glfw.KEY_W in self.held) - (glfw.KEY_S in self.held))
            w = 1.15 * ((glfw.KEY_A in self.held) - (glfw.KEY_D in self.held))
            self.cmd[:2] += np.clip(
                [v - self.cmd[0], w - self.cmd[1]], [-0.04, -0.07], [0.04, 0.07]
            )
            self.cmd[2] = self.height
        return self.cmd


def play(name, auto, seconds=0, track="flat"):
    if not glfw.init():
        raise RuntimeError("GLFW initialization failed")
    window = glfw.create_window(1280, 800, "0bug | MuJoCo", None, None)
    if not window:
        glfw.terminate()
        raise RuntimeError("Cannot create OpenGL window")
    models_hint = (
        "Tab model   "
        if sum((ROOT / "weights" / (f + ".onnx")).is_file() for f in MODELS.values())
        > 1
        else ""
    )
    context = None
    try:
        glfw.make_context_current(window)
        glfw.swap_interval(1)
        control = Controls(name, track, auto)
        glfw.set_key_callback(window, control.key)
        glfw.set_window_focus_callback(
            window, lambda win, focus: None if focus else control.stop()
        )
        cam = mj.MjvCamera()
        mj.mjv_defaultCamera(cam)
        cam.azimuth = 65
        cam.elevation = -18
        cam.distance = 2.05

        def zoom(win, x, y):
            cam.distance = float(np.clip(cam.distance * 0.9**y, 0.75, 8))

        last = glfw.get_cursor_pos(window)

        def orbit(win, x, y):
            nonlocal last
            if glfw.get_mouse_button(win, glfw.MOUSE_BUTTON_LEFT) == glfw.PRESS:
                cam.azimuth -= 0.35 * (x - last[0])
                cam.elevation = float(
                    np.clip(cam.elevation - 0.25 * (y - last[1]), -85, -3)
                )
            last = x, y

        glfw.set_cursor_pos_callback(window, orbit)
        glfw.set_scroll_callback(window, zoom)
        opt = mj.MjvOption()
        current = None
        end = time.perf_counter() + seconds if seconds else float("inf")
        while not glfw.window_should_close(window) and time.perf_counter() < end:
            glfw.poll_events()
            if current != (control.name, control.track):
                bot = Robot(control.name, control.track)
                if context:
                    context.free()
                scene = mj.MjvScene(bot.m, maxgeom=4000)
                context = mj.MjrContext(bot.m, mj.mjtFontScale.mjFONTSCALE_150)
                current = control.name, control.track
                control.reset = True
                glfw.set_window_title(
                    window, f"0bug | {control.name} | {control.track}"
                )
            if control.reset:
                bot.reset()
                tick = 0
                control.reset = False
                deadline = time.perf_counter()
            now = time.perf_counter()
            deadline = max(now - 0.08, deadline)
            if control.paused:
                deadline = now
            while not control.paused and deadline <= now:
                if control.auto and tick >= duration(control.track):
                    bot.reset()
                    tick = 0
                bot.step(control.update(tick))
                tick += 1
                deadline += 0.01
            width, height = glfw.get_framebuffer_size(window)
            if not width or not height:
                glfw.wait_events_timeout(0.05)
                continue
            cam.lookat[:] = bot.d.qpos[:3]
            cam.lookat[2] += 0.09
            rect = mj.MjrRect(0, 0, width, height)
            mj.mj_forward(bot.m, bot.d)
            mj.mjv_updateScene(
                bot.m, bot.d, opt, None, cam, mj.mjtCatBit.mjCAT_ALL, scene
            )
            mj.mjr_render(rect, scene, context)
            mode = "PAUSED" if control.paused else "DEMO" if control.auto else "MANUAL"
            values = "\n".join(
                f"{c:+.2f}   /   {s:+.2f}" for c, s in zip(control.cmd, bot.state())
            )

            def hud(position, a, b="", rect=rect, context=context):
                mj.mjr_overlay(mj.mjtFont.mjFONT_NORMAL, position, rect, a, b, context)

            hud(
                mj.mjtGridPos.mjGRID_TOPLEFT,
                f"0bug   {control.name}    {mode}\nSpeed m/s\nYaw rad/s\nHeight m",
                "Target / Actual\n" + values,
            )
            hud(
                mj.mjtGridPos.mjGRID_TOPRIGHT,
                "\n".join(
                    f"{'>' if control.track == v else ' '} {i + 1}   {v.upper()}"
                    for i, v in enumerate(TRACKS)
                ),
            )
            hud(
                mj.mjtGridPos.mjGRID_BOTTOMLEFT,
                f"W/S drive   A/D turn   Q/E speed {control.speed:.1f} m/s   F height   Space stop\n1-5 track   {models_hint}R reset   P pause   M demo   Esc quit",
            )
            glfw.swap_buffers(window)
            time.sleep(0.001)
    finally:
        if context:
            context.free()
        glfw.destroy_window(window)
        glfw.terminate()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", choices=MODELS, default="best")
    p.add_argument("--track", choices=TRACKS, default="flat")
    p.add_argument("--demo", action="store_true")
    p.add_argument(
        "--seconds", type=float, default=0, help="Close viewer after this many seconds"
    )
    p.add_argument("--check", action="store_true")
    p.add_argument("--all", action="store_true")
    args = p.parse_args()
    if args.check or args.all:
        status = {
            k: check(k, args.track) for k in (MODELS if args.all else [args.model])
        }
        raise SystemExit(int(not all(status.values())))
    play(args.model, args.demo, args.seconds, args.track)
