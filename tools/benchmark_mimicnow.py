"""Reproduce a fixed-command training curve or a held-out 0bug benchmark on one device.

Run from the project root. A fresh training curve uses --recipe. Use --run for
a completed training with timing.json, or --policies for already selected models.
The held-out suite never changes the selected policy or the crossing time.
"""

import argparse
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

DEV = (730, 731)
CONFIRM = (1830, 1930, 2030, 2130, 2230)
# Name, independent seeds, extra arguments to evaluate_mimicnow
SUITE = (
    ("fixed", (870, 970, 1070, 1170, 1270), ()),
    ("switch", (880, 980, 1080), ("--steps", "1000", "--switch", "200")),
    ("random", (890, 990, 1090), ("--steps", "1000", "--switch", "200", "--random-commands")),
    ("course", (900, 1000, 1100), ("--course",)),
    ("long", (910, 1010), ("--steps", "2000", "--switch", "500", "--random-commands")),
    ("cold", (920, 1020, 1120), ("--cold-history",)),
    ("native", (940, 1040, 1140), ("--native-contact",)),
)


def prefix(folder, through=None):
    clock = json.loads((folder / "timing.json").read_text(encoding="utf-8"))
    if clock.get("started") is None or any(clock["config"].get(k) for k in ("guide", "resume")):
        raise ValueError("Need an externally timed run from scratch, without a teacher")
    chosen = []
    last = 0
    for item in clock["checkpoints"]:
        if item["iteration"] <= last:
            raise ValueError("Out-of-order checkpoints")
        if through is not None and item["iteration"] > through:
            break
        last = item["iteration"]
        path = folder / item["file"]
        if hashlib.sha256(path.read_bytes()).hexdigest() != item["sha256"]:
            raise ValueError(f"Training clock does not match {path}")
        chosen.append(path)
    if not chosen or (through is not None and last != through):
        raise ValueError("Need a nonempty prefix ending at a saved iteration")
    return chosen


def execute(argv, log):
    command = [sys.executable, "-u", *map(str, argv)]
    print("+", *command, flush=True)
    with log.open("w", encoding="utf-8") as stream:
        print(f"start={time.time():.9f}", file=stream, flush=True)
        with subprocess.Popen(
            command,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
        ) as process:
            for line in process.stdout:
                stream.write(line)
                if len(line) < 500:
                    print(line, end="", flush=True)
            if process.wait():
                raise RuntimeError(f"Command failed with exit code {process.returncode}. See {log}")


def evaluate(folder, models, clocks, group, device):
    name, seeds, extra = group
    reports = []
    for seed in seeds:
        dest = folder / f"{name}{seed}.json"
        execute(
            [
                "-m",
                "wheel_legged_gym.scripts.evaluate_mimicnow",
                *models,
                "--paired",
                "--device",
                device,
                "--seed",
                seed,
                "--output",
                dest,
                *extra,
            ],
            dest.with_suffix(".log"),
        )
        reports.append(dest)
    timing = [arg for path in clocks for arg in ("--timing", path)]
    result = folder / f"{name}_stats.json"
    execute(["tools/compare_mimicnow.py", *reports, "--output", result, *timing], result.with_suffix(".log"))
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--baseline", type=Path, required=True, help="Original MoE-CTS model_15000.pt, current -X convention"
    )
    p.add_argument("--output", type=Path, required=True, help="New destination for logs and paired trials")
    p.add_argument("--device", default="cuda:0")
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--recipe", type=Path, help="Fresh training from an exported argument file")
    mode.add_argument("--run", type=Path, help="Completed run with original policy files and timing.json")
    mode.add_argument(
        "--policies", type=Path, nargs="+", help="Independent validation of fixed selections, best last"
    )
    p.add_argument(
        "--timing",
        type=Path,
        action="append",
        default=[],
        help="With --policies, add each source training clock",
    )
    p.add_argument("--through", type=int, help="Evaluate a complete curve up to this saved iteration")
    p.add_argument(
        "--confirm-curve",
        action="store_true",
        help="With --run, evaluate all saved policies on five held-out seeds",
    )
    p.add_argument(
        "--fixed-only", action="store_true", help="With --policies, run only fixed-command holdouts"
    )
    a = p.parse_args()
    if a.confirm_curve and not a.run:
        p.error("--confirm-curve requires an existing run")
    if a.policies and a.through is not None or not a.policies and (a.fixed_only or a.timing):
        p.error("--through is for curves. --fixed-only and --timing are for --policies")
    inputs = [a.baseline, *(a.policies or ()), *a.timing]
    if a.recipe:
        inputs.append(a.recipe)
    for path in inputs:
        if not path.is_file():
            p.error(f"Missing file {path}")
    dest = a.output
    dest.mkdir(parents=True, exist_ok=False)
    if a.recipe:
        a.run = dest / "train"
        log = dest / "train.log"
        execute(
            [
                "-m",
                "wheel_legged_gym.scripts.train_mimicnow",
                "@" + str(a.recipe),
                "--run-dir",
                a.run,
                "--device",
                a.device,
            ],
            log,
        )
        execute(
            [
                "tools/time_mimicnow.py",
                a.run,
                "--training-log",
                log,
                "--output",
                a.run / "timing.json",
                "--recipe",
                a.run / "recipe.txt",
            ],
            dest / "time.log",
        )
    if a.run:
        models = prefix(a.run, a.through)
        clocks = [a.run / "timing.json"]
        groups = (("confirmation", CONFIRM, ()),) if a.confirm_curve else (("curve", DEV, ()),)
    else:
        models = a.policies
        clocks = a.timing
        groups = SUITE[:1] if a.fixed_only else SUITE
    for g in groups:
        result = evaluate(dest, ["cts:" + str(a.baseline), *models], clocks, g, a.device)
        print("Saved", result, flush=True)


if __name__ == "__main__":
    main()
