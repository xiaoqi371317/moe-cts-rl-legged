"""Test the existing simulation controls offline, without starting any network service."""

import argparse

import isaacgym  # noqa: F401  # Must be imported before torch.
import numpy as np
import torch

from wheel_legged_gym.scripts.web_teleop import HEIGHTS, SCENES, Teleop


class Driver:
    """Supply the control-loop clock and commands, one tick per iteration."""

    inputs = ((1, 0, 1), (0, 1, 2), (-1, 0, 0))

    def __init__(self, app):
        self.app, self.log = app, []

    def is_set(self):
        phase = len(self.log) // 200
        if phase == len(self.inputs):
            return True
        drive, turn, height = self.inputs[phase]
        self.app.submit({"owner": "simulation", "drive": drive, "turn": turn, "height": height})
        return False

    def wait(self, _timeout):
        env, i = self.app.env, self.app.ids[self.app.scene]
        self.log.append(torch.stack((-env.base_lin_vel[i, 0], env.base_ang_vel[i, 2], env.base_height[i])))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--current-cts", action="store_true", help="Use -X as forward on current CTS weights")
    args = p.parse_args()
    app = Teleop(args.checkpoint, args.device, args.current_cts)
    driver = Driver(app)
    app.run(driver)
    samples = torch.stack(driver.log).cpu().numpy()
    assert samples.shape == (600, 3) and np.isfinite(samples).all()
    means = samples.reshape(3, 200, 3)[:, -65:, :].mean(1)
    print("iteration", app.meta["iteration"], "sign", app.forward_sign, "resets", app.resets)
    print("terminal means for forward, turn, reverse (m/s, rad/s, m)", means.tolist())
    assert means[0, 0] > 0.1 and means[2, 0] < -0.1 and means[1, 1] > 0.1
    for scene, name in enumerate(SCENES):
        app.select(scene, 3)
        assert app.state["scene"] == scene and app.state["level"] == 3
        assert np.isfinite(app.state["pose"]).all()
        frames = app.history[app.ids[scene]].view(5, 25)
        torch.testing.assert_close(frames, frames[0].expand_as(frames))
        target = frames.new_tensor([0.0, 0.0, HEIGHTS[1]]) * app.env.commands_scale
        torch.testing.assert_close(frames[0, 6:9], target)
        print("neutral scene start", name)
    print("Teleop OK")


if __name__ == "__main__":
    main()
