"""Summarize actual wall-clock time and PhysX steps in one fresh training run."""

import argparse
import hashlib
import json
import re
import statistics
from pathlib import Path


def read_clock(log):
    lines = log.read_text(encoding="utf-8").splitlines()
    if not lines or not lines[0].startswith("start="):
        raise ValueError("Record start=$(date +%s.%N) on line one, before starting the trainer")
    start = float(lines[0].split("=")[1])
    return start, lines


def recipe(settings):
    """Argparse @file. Always leave the device and new destination up to the caller."""
    if settings.get("resume") or settings.get("guide"):
        raise ValueError("Only fresh unguided training has a self-contained recipe")
    lines = []
    for key, value in settings.items():
        if key in {"run_dir", "device", "guide", "resume"} or value is None or value is False:
            continue
        flag = "--" + key.replace("_", "-")
        lines.append(flag if value is True else f"{flag}={value}")
    return "\n".join(lines) + "\n"


def original(path, log, envs, rollout):
    """Run this on the original files, before copying or modifying checkpoints."""
    start, lines = read_clock(log)
    rates = {}
    for line in lines:
        m = re.match(r"CTS iteration (\d+) \| (\d+) steps/s", line)
        if m:
            rates[int(m[1])] = int(m[2])
    clocks = {int(p.stem.split("_")[1]): p.stat().st_mtime for p in path.glob("model_[0-9]*.pt")}
    if not clocks or set(rates) != set(range(1, max(clocks) + 1)):
        raise ValueError("Need a complete log for a fresh CTS run and matching checkpoint directory")
    entries = []
    last = 0.0
    for n, stamp in sorted(clocks.items()):
        if stamp <= start + last:
            raise ValueError("Unexpected save times. Use the original training directory")
        last = stamp - start
        entries.append(
            {
                "iteration": n,
                "elapsed": round(last, 3),
                "physical_steps": n * envs * rollout,
                "sha256": hashlib.sha256((path / f"model_{n}.pt").read_bytes()).hexdigest(),
                "median_sps": statistics.median(rates[i] for i in range(max(1, n - 49), n + 1)),
            }
        )
    return {
        "source": log.name,
        "folder": path.name,
        "started": start,
        "envs": envs,
        "rollout": rollout,
        "checkpoints": entries,
        "total_s": last,
        "total_physics": entries[-1]["physical_steps"],
        "median_sps": statistics.median(list(rates.values())[10:] or rates.values()),
        "whole_sps": entries[-1]["physical_steps"] / last,
    }


def accelerated(path, log=None):
    metrics = [json.loads(line) for line in (path / "metrics.jsonl").read_text().splitlines()]
    settings = json.loads((path / "args.json").read_text())
    if not metrics or not (path / "final.pt").exists():
        raise ValueError("Need a finished MimicNow run")
    if settings.get("resume"):
        raise ValueError("Compare fresh trainings only. Resume combines different wall clocks.")
    start = read_clock(log)[0] if log is not None else None
    stable = [row for row in metrics if row["updates"] >= 200]
    last = metrics[-1]
    entries = []
    for row in metrics:
        checkpoint = path / f"policy_{row['iteration']}.pt"
        if not checkpoint.exists() and row is last:
            checkpoint = path / "final.pt"
        if checkpoint.exists():
            entry = {k: row[k] for k in ("iteration", "elapsed", "physical_steps", "updates", "real_sps")}
            for k in (
                "phase",
                "world_iteration",
                "world_updates",
                "world_physical_steps",
                "refine_iteration",
                "refine_actor_steps",
                "refine_physical_steps",
            ):
                if k in row:
                    entry[k] = row[k]
            entry["optimizer_steps"] = row["updates"]
            entry["file"] = checkpoint.name
            entry["sha256"] = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
            if start is not None:
                # External timestamps include Python startup and checkpoint I/O.
                # Keep the internal measurement to make the difference auditable.
                elapsed = checkpoint.stat().st_mtime - start
                if elapsed < row["elapsed"] - 0.1 or (entries and elapsed <= entries[-1]["elapsed"]):
                    raise ValueError(
                        "Unexpected checkpoint times. Check the log and use the original files."
                    )
                entry["before_save_s"] = row["elapsed"]
                entry["elapsed"] = elapsed
            if entry.get("phase") == "refine":
                end_world = next(e for e in entries if e["iteration"] == entry["world_iteration"])
                entry["optimizer_steps"] = end_world["updates"] + row["refine_actor_steps"]
                entry["world_seconds"] = end_world["elapsed"]
                entry["refine_seconds"] = entry["elapsed"] - entry["world_seconds"]
            entries.append(entry)
    total = (path / "final.pt").stat().st_mtime - start if start is not None else last["elapsed"]
    if total < entries[-1]["elapsed"]:
        raise ValueError("Final checkpoint predates the last policy")
    return {
        "run": path.name,
        "started": start,
        "source": log.name if log is not None else "metrics.jsonl",
        "config": settings,
        "checkpoints": entries,
        "median_sps": statistics.median(m["real_sps"] for m in (stable or metrics)),
        "whole_sps": last["physical_steps"] / total,
        "total_s": total,
        "total_physics": last["physical_steps"],
        "optimizer_steps": entries[-1]["optimizer_steps"],
        "max_pytorch_gb": max(m["peak_gb"] for m in metrics),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    source = p.add_mutually_exclusive_group()
    source.add_argument(
        "--cts-log", type=Path, help="For MoE-CTS only. Include a first line start=<Unix time>"
    )
    source.add_argument("--training-log", type=Path, help="Optional external clock for fresh MimicNow runs")
    p.add_argument("--envs", type=int, default=4096, help="CTS environment count")
    p.add_argument("--rollout", type=int, default=24, help="CTS steps per iteration and environment")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--recipe", type=Path, help="Also write a reusable @file for a fresh unguided training")
    args = p.parse_args()
    if args.recipe and args.cts_log:
        p.error("Recipes are only available for MimicNow runs")
    result = (
        original(args.run, args.cts_log, args.envs, args.rollout)
        if args.cts_log
        else accelerated(args.run, args.training_log)
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    if args.recipe:
        args.recipe.parent.mkdir(parents=True, exist_ok=True)
        args.recipe.write_text(recipe(result["config"]), encoding="utf-8")
    print(
        f"{result['total_s']:.2f} s, {result['total_physics']:,} steps, {result['whole_sps']:,.0f} PhysX steps/s"
    )


if __name__ == "__main__":
    main()
