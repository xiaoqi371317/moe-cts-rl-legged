"""Verify repeat runs and write per-seed time-to-target brackets."""

import argparse
import csv
import json
from pathlib import Path
from statistics import median

if __package__:
    from .verify_mimicnow import rebuild
else:
    from verify_mimicnow import rebuild

METHODS = ("first_mean", "first_sustained", "first_sustained_interval", "first_sustained_simultaneous")


def row(curve, method, seed, run):
    records = curve["controllers"]
    base = records[0]
    result = {
        "seed": seed,
        "run": run,
        "criterion": method,
        "evaluated_to_s": records[-1]["training_seconds"],
        "baseline_score": base["score"]["mean"],
        "baseline_reward": base["reward_per_s"]["mean"],
    }
    hit = curve[method]
    if hit:
        i = next(i for i, p in enumerate(records) if p["checkpoint"] == hit["checkpoint"])
        best = records[i]
        count = 1 if method == "first_mean" else curve["consecutive"]
        result.update(
            iteration=best["iteration"],
            physical_steps=best.get("physical_steps"),
            world_seconds=best.get("world_seconds"),
            refine_seconds=best.get("refine_seconds"),
            preceding_s=records[i - 1]["training_seconds"] if i > 1 else 0,
            saved_s=best["training_seconds"],
            confirmed_s=records[i + count - 1]["training_seconds"],
            score=best["score"]["mean"],
            reward=best["reward_per_s"]["mean"],
            phase=best.get("phase", "world"),
        )
    return result


def summarize(folder, prefixes):
    protocol = None
    seen = set()
    rows = []
    for prefix in prefixes:
        curve = rebuild(folder, prefix + "_stats", prefix)
        if curve.get("missing_iterations") or "first_sustained" not in curve:
            raise ValueError(f"{prefix} is not a complete timeline")
        (run,) = curve["training_clock"]
        clock = json.loads((folder / "training" / run / "timing.json").read_text(encoding="utf-8"))
        args = dict(clock["config"])
        args.setdefault("refine_obstacles", False)
        seed = args.pop("seed")
        for key in ("run_dir", "log_every"):
            args.pop(key, None)
        current = [
            args,
            curve["protocol"],
            curve["evaluation_seeds"],
            curve["consecutive"],
            curve["controllers"][0]["sha256"],
        ]
        if protocol is not None and protocol != current:
            raise ValueError(f"Incompatible recipe or evaluation in {prefix}")
        protocol = current
        if seed in seen:
            raise ValueError(f"Repeated training seed {seed}")
        seen.add(seed)
        rows.extend(row(curve, method, seed, run) for method in METHODS)
    return rows


def panel(rows, curve):
    """Compact, verified per-training times. Leave failed runs in the denominator."""
    (main,) = curve["training_clock"]
    groups = {}
    for row in rows:
        group = groups.setdefault(row["run"], {"seed": row["seed"], "through": row["evaluated_to_s"]})
        key = row["criterion"]
        if key in group or row["seed"] != group["seed"] or group["through"] != row["evaluated_to_s"]:
            raise ValueError("Inconsistent training summary")
        group[key] = row.get("saved_s")
        if key == "first_sustained":
            group["confirmed"] = row.get("confirmed_s")
    reference = groups.get(main, {})
    if main not in groups or any(key not in record for record in groups.values() for key in METHODS):
        raise ValueError("Expected the main training and all criteria")
    for key in METHODS:
        mark = curve[key]
        if reference[key] != (mark["training_seconds"] if mark else None):
            raise ValueError("Different main curve and training summary")
    times = [r["first_sustained"] for r in groups.values() if r["first_sustained"] is not None]
    return {
        "runs": list(groups.values()),
        "crossed": len(times),
        "median": median(times) if len(times) == len(groups) else None,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("prefixes", nargs="+")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    rows = summarize(args.folder, args.prefixes)
    names = [
        "seed",
        "run",
        "criterion",
        "evaluated_to_s",
        "baseline_score",
        "baseline_reward",
        "iteration",
        "physical_steps",
        "world_seconds",
        "refine_seconds",
        "preceding_s",
        "saved_s",
        "confirmed_s",
        "score",
        "reward",
        "phase",
    ]
    if args.output:
        with args.output.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, names)
            writer.writeheader()
            writer.writerows(rows)
    for m in METHODS:
        times = [r["saved_s"] for r in rows if r["criterion"] == m and r.get("saved_s")]
        print(m, len(times), "/", len(args.prefixes), "crossed")
        if len(times) == len(args.prefixes):
            print(f"median {median(times):.2f}s, min {min(times):.2f}s, max {max(times):.2f}s")


if __name__ == "__main__":
    main()
