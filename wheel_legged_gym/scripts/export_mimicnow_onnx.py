"""Export only the deployable 0bug controller. Optionally check CPU runtime parity."""

import argparse
import hashlib
import inspect
import json
from pathlib import Path

import torch

from wheel_legged_gym.mimicnow.policy import load_policy


def recording_controls(path, digest):
    """Read only the recorded policy with this exact weight file."""
    import numpy as np

    with np.load(path, allow_pickle=False) as data:
        info = json.loads(data["info"].item())
        if digest not in info["sha256"]:
            raise ValueError("The recording does not include this checkpoint")
        side = info["sha256"].index(digest)
        batches = []
        for i, scene in enumerate(info["scenes"]):
            key = f"controls_{i}"
            if key not in data:
                raise ValueError("Record with --save-controls for trajectory verification")
            x = data[key][side]
            if x.shape != (scene["length"], 156) or not np.isfinite(x).all():
                raise ValueError("Malformed or non-finite recording")
            batches.append(x)
    return np.concatenate(batches, axis=0)


def export(checkpoint, output, verify=False, recording=None):
    import onnx

    model, iteration = load_policy(checkpoint)
    digest = hashlib.sha256(Path(checkpoint).read_bytes()).hexdigest()
    path = Path(output)
    path.parent.mkdir(parents=True, exist_ok=True)
    options = {"dynamo": False} if "dynamo" in inspect.signature(torch.onnx.export).parameters else {}
    torch.onnx.export(
        model,
        (torch.zeros(1, 25), torch.zeros(1, 125)),
        str(path),
        input_names=["obs", "obs_history"],
        output_names=["actions"],
        dynamic_axes={name: {0: "batch"} for name in ("obs", "obs_history", "actions")},
        opset_version=17,
        **options,
    )
    proto = onnx.load(str(path))
    onnx.helper.set_model_props(
        proto,
        {
            "robot": "0bug",
            "iteration": str(iteration),
            "checkpoint_sha256": digest,
            "forward_axis": "-X",
            "policy": "MimicNow EMA",
            "training_phase": model.phase,
            "world_iteration": str(model.world_iteration),
            "refine_iteration": str(model.refine_iteration),
            "rate_hz": "100",
            "obs_history": "oldest through current",
        },
    )
    onnx.checker.check_model(proto)
    onnx.save(proto, str(path))
    if verify or recording:
        import numpy as np
        import onnxruntime as ort

        session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        rng = torch.Generator().manual_seed(7)
        for n in (1, 7, 128):
            inputs = torch.randn(n, 5, 25, generator=rng) * 0.3
            inputs[:, :, 5] = -1.0
            inputs[:, :, 8] = 0.75
            obs, hist = inputs[:, -1].contiguous(), inputs.flatten(1)
            ref = model(obs, hist).detach().numpy()
            pred = session.run(["actions"], {"obs": obs.numpy(), "obs_history": hist.numpy()})[0]
            np.testing.assert_allclose(ref, pred, atol=2e-5, rtol=2e-5)
            print(f"batch={n} maximum absolute error={np.max(np.abs(ref - pred)):.3g}")
        if recording:
            x = recording_controls(recording, digest)
            obs = np.ascontiguousarray(x[:, :25])
            hist = np.ascontiguousarray(x[:, 25:150])
            with torch.no_grad():
                ref = model(torch.from_numpy(obs), torch.from_numpy(hist)).numpy()
            pred = session.run(["actions"], {"obs": obs, "obs_history": hist})[0]
            np.testing.assert_allclose(pred, ref, atol=2e-5, rtol=2e-5)
            np.testing.assert_allclose(pred, x[:, 150:], atol=1e-4, rtol=1e-4)
            print(
                f"recorded ticks={len(x)} max ONNX vs CPU={np.abs(pred - ref).max():.3g} "
                f"max ONNX vs recorded={np.abs(pred - x[:, 150:]).max():.3g}"
            )
    print(f"0bug EMA policy {iteration} -> {path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint")
    parser.add_argument("output")
    parser.add_argument("--verify", action="store_true")
    parser.add_argument(
        "--recording", type=Path, help="Also verify every 100 Hz action in an NPZ from record_mimicnow"
    )
    args = parser.parse_args()
    export(args.checkpoint, args.output, args.verify, args.recording)
