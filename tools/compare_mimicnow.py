"""Compare matched runs, with the first controller as baseline.

Use evaluate_mimicnow --paired for each independent evaluation seed, keeping
the same test protocol and checkpoints in the same order. This tool needs only
NumPy. A confidence interval describes test conditions for the given weights.
It does not estimate variation between different trainings.
"""

import argparse
import json
from pathlib import Path

import numpy as np

PRIMARY = ("score", "reward_per_s")
METRICS = (*PRIMARY, "success", "on_target_fraction", "reached_2m_upright")
MOTION = (
    "alive_fraction",
    "torque_rms_alive",
    "action_delta_rms_alive",
    "low_fraction_alive",
    "speed_mae_alive",
    "yaw_mae_alive",
    "height_mae_alive",
)
POSTURE = ("mean_tilt_deg_alive", "roll_pitch_rate_rms_alive", "vertical_speed_rms_alive")


def aggregate(total, count, metrics):
    """Aggregate raw moments. Never average per-robot RMS or ignore exposure."""
    mean = total / count
    if MOTION[0] in metrics:
        idx = metrics.index(MOTION[0])
        alive = total[..., idx : idx + 1]
        sums = total[..., idx + 1 :]
        mean[..., idx + 1 :] = np.divide(sums, alive, where=alive > 0, out=np.zeros_like(sums))
        mean[..., idx + 1 : idx + 3] **= 0.5
        if POSTURE[0] in metrics:
            i = metrics.index(POSTURE[1])
            mean[..., i : i + 2] **= 0.5
    return mean


def blocks(path):
    results = json.loads(path.read_text(encoding="utf-8"))
    if len(results) < 2 or not results[0].get("trials"):
        raise ValueError(f"{path} needs at least two controllers and --paired data")
    # Reject a partially written or manually combined results file.
    for key in (
        "trials",
        "seed",
        "sensor_noise_seed",
        "steps",
        "switch",
        "levels",
        "course",
        "hardware",
        "origin_height",
        "cold_history",
        "matched_contact",
        "dt",
        "commands",
    ):
        if any(r.get(key) != results[0].get(key) for r in results):
            raise ValueError(f"Mixed {key} values in {path}")
    rows = []
    names = [entry["checkpoint"] for entry in results]
    metrics = [k for k in METRICS if k in results[0]["overall"]]
    with np.load(path.with_name(results[0]["trials"]), allow_pickle=False) as trial:
        if trial["checkpoints"].tolist() != names:
            raise ValueError(f"Inconsistent trial and summary files for {path}")
        if results[0].get("matched_contact"):
            if "post_contact" not in trial:
                raise ValueError("Missing shared contact state")
            obs = trial["first_obs"]
            np.testing.assert_array_equal(obs, np.broadcast_to(obs[0], obs.shape))
        x = np.stack([trial[name] for name in metrics], axis=-1).astype(np.float64)
        reported = np.array([[entry["overall"][k] for k in metrics] for entry in results])
        np.testing.assert_allclose(x.mean(1), reported, rtol=1.0e-5, atol=1.0e-6)
        if "tracking" in trial:
            parts = trial["tracking"].astype(np.float64)
            np.testing.assert_allclose(parts.mean(-1), x[..., 0], rtol=1.0e-5, atol=1.0e-6)
            x = np.concatenate((x, parts), axis=-1)
            metrics.extend(("speed_score", "yaw_score", "height_score"))
        if "alive_ticks" in trial:
            moments = np.stack(
                [trial[k] for k in ("alive_ticks", "torque_square_sum", "delta_square_sum", "low_ticks")],
                axis=-1,
            )
            motion = np.concatenate((moments, trial["absolute_error_sum"]), axis=-1) / results[0]["steps"]
            reported = np.array(
                [[*(r["overall"][k] for k in MOTION[:4]), *r["overall"]["mae_alive"]] for r in results]
            )
            names = MOTION
            if "body_moments" in trial:
                names = (*MOTION, *POSTURE)
                motion = np.concatenate((motion, trial["body_moments"] / results[0]["steps"]), axis=-1)
                body = np.array([[r["overall"][k] for k in POSTURE] for r in results])
                reported = np.concatenate((reported, body), axis=-1)
            measured = aggregate(motion.sum(1), motion.shape[1], names)
            np.testing.assert_allclose(measured, reported, rtol=1e-5, atol=1e-6)
            metrics.extend(names)
            x = np.concatenate((x, motion), axis=-1)
        # Retain all commands, repeat robots and both controllers within a
        # terrain tile. Resample tiles separately in each terrain family.
        labels = list(results[0].get("terrain", {}))
        for family in np.unique(trial["family"]):
            inside = trial["family"] == family
            label = labels[int(family)] if labels else f"terrain_{int(family)}"
            if labels:
                # Confirm the family index before attaching the human-readable label.
                check = np.array([[entry["terrain"][label][key] for key in PRIMARY] for entry in results])
                np.testing.assert_allclose(x[:, inside, :2].mean(1), check, rtol=1.0e-5, atol=1.0e-6)
            values = []
            for col in np.unique(trial["column"][inside]):
                for level in np.unique(trial["level"][inside]):
                    ids = inside & (trial["column"] == col) & (trial["level"] == level)
                    if ids.any():
                        values.append((x[:, ids].sum(1), int(ids.sum())))
            sums, counts = zip(*values)
            rows.append((label, np.stack(sums), np.array(counts)))
    return results, metrics, rows


def simultaneous_bounds(difference, draws):
    """Two-sided 95% bootstrap band over all candidates and both primary metrics.

    Each draw preserves the paired errors across checkpoints. Use one common
    critical value so that inspecting multiple times does not treat every
    pointwise interval as an independent confirmation. This is conditional on
    the trained weights and resamples terrain tiles, not training runs.
    """
    if draws.ndim != 3 or draws.shape[1:] != difference.shape or difference.shape[1] != 2:
        raise ValueError("Expected resampled differences for both primary metrics")
    se = draws.std(axis=0)
    scaled = np.divide(draws - difference, se, out=np.zeros_like(draws), where=se > 1e-12)
    critical = float(np.quantile(np.abs(scaled).max(axis=(1, 2)), 0.95))
    return difference - critical * se, difference + critical * se, critical


def first_streak(rows, length, key):
    for start in range(1, len(rows) - length + 1):
        if all(row[key] for row in rows[start : start + length]):
            return {
                field: rows[start][field]
                for field in (
                    "checkpoint",
                    "iteration",
                    "training_seconds",
                    "phase",
                    "world_iteration",
                    "refine_iteration",
                    "world_seconds",
                    "refine_seconds",
                )
                if rows[start].get(field) is not None
            }
    return None


def compare(paths, draws=5000, seed=10, consecutive=3, timing=None, *, cts_reference=None):
    if draws < 1 or consecutive < 1:
        raise ValueError("Expected positive resampling and streak lengths")
    rng = np.random.default_rng(seed)
    reference, names, strata, seeds = None, None, [], []
    for path in paths:
        result, metrics, rows = blocks(path)
        current = result[0]["seed"]
        if current in seeds:
            raise ValueError("Duplicate evaluation seed")
        seeds.append(current)
        if reference is not None:
            for field in (
                "checkpoint",
                "sha256",
                "iteration",
                "phase",
                "world_iteration",
                "refine_iteration",
                "world_physical_steps",
                "training_seed",
                "guided",
                "resumed",
                "steps",
                "switch",
                "levels",
                "course",
                "hardware",
                "origin_height",
                "cold_history",
                "matched_contact",
                "dt",
            ):
                if [r.get(field) for r in result] != [r.get(field) for r in reference] or metrics != names:
                    raise ValueError("Evaluation protocols or checkpoints differ")

            def commands(r):
                data = r[0]["commands"]
                return data["uniform"] if isinstance(data, dict) else data

            if commands(result) != commands(reference):
                raise ValueError("Command distributions differ")
        reference, names = result, metrics
        strata.extend(rows)

    if cts_reference is not None:
        # A secondary benchmark can evaluate multiple independently trained
        # originals in one simulator, preserving the exact post-contact state
        # across all comparisons. Keep *every* accelerated snapshot in order.
        stock = [i for i, r in enumerate(reference) if r["checkpoint"].startswith("cts:")]
        chosen = [i for i in stock if reference[i]["sha256"] == cts_reference]
        keep = chosen + [i for i in range(len(reference)) if i not in stock]
        if len(chosen) != 1 or len(keep) < 2:
            raise ValueError("Expected one matching CTS digest and at least one accelerated policy")
        reference = [reference[i] for i in keep]
        strata = [(label, values[:, keep], counts) for label, values, counts in strata]

    # One multinomial draw per stratum is equivalent to sampling with
    # replacement. All model differences use exactly the same draw.
    total, n = np.zeros((len(reference), len(names))), 0
    resample = np.zeros((draws, *total.shape))
    sample_n = np.zeros(draws)
    terrain = {}
    fields = [k for k in METRICS if k in names]
    for label, values, counts in strata:
        k = len(counts)
        multiplicity = rng.multinomial(k, np.full(k, 1.0 / k), size=draws)
        total += values.sum(0)
        n += int(counts.sum())
        # A direct contraction avoids platform-specific errors from BLAS on
        # wide, mixed integer/float matrices. Keep tile order explicit.
        batch = np.einsum("dt,tcm->dcm", multiplicity.astype(np.float64), values, optimize=False)
        weights = multiplicity @ counts
        resample += batch
        sample_n += weights
        # Reuse the same draws. Subgroup intervals do not influence the
        # aggregate pass criteria, the checkpoint ranking or sample weights.
        if label not in terrain:
            terrain[label] = [
                np.zeros_like(total[:, : len(fields)]),
                0,
                np.zeros_like(batch[:, :, : len(fields)]),
                np.zeros_like(sample_n),
            ]
        group = terrain[label]
        group[0] += values.sum(0)[:, : len(fields)]
        group[1] += int(counts.sum())
        group[2] += batch[:, :, : len(fields)]
        group[3] += weights
    mean = aggregate(total, n, names)
    estimates = aggregate(resample, sample_n[:, None, None], names)
    delta = estimates - estimates[:, :1]
    lo, hi = np.quantile(delta, [0.025, 0.975], axis=0)
    lower, upper, critical = simultaneous_bounds(mean[:, :2] - mean[:1, :2], delta[:, :, :2])
    external, clock_names, clocks = {}, [], {}
    for source in [timing] if isinstance(timing, Path) else timing or []:
        clock = json.loads(source.read_text(encoding="utf-8"))
        if clock.get("started") is None:
            raise ValueError("An external comparison clock needs time_mimicnow.py --training-log")
        clock_names.append(clock.get("run", source.name))
        for entry in clock["checkpoints"]:
            if entry["sha256"] in external:
                raise ValueError("Repeated checkpoint in external timing files")
            external[entry["sha256"]] = entry
            clocks[entry["sha256"]] = clock
    rows = []
    for i, item in enumerate(reference):
        row = {
            key: item.get(key)
            for key in (
                "checkpoint",
                "sha256",
                "iteration",
                "phase",
                "world_iteration",
                "refine_iteration",
                "world_physical_steps",
                "training_seconds",
                "physical_steps",
                "training_seed",
                "guided",
                "resumed",
            )
        }
        if timing and i:
            stamp = external.get(row["sha256"])
            if not stamp or any(stamp[k] != item[k] for k in ("iteration", "physical_steps")):
                raise ValueError(f"Timing file does not match {row['checkpoint']}")
            row["training_seconds"] = stamp["elapsed"]
            for field in ("phase", "world_iteration", "refine_iteration", "world_physical_steps"):
                if field in stamp and stamp[field] != item.get(field):
                    raise ValueError(f"Mismatch in {field} for {row['checkpoint']}")
            for field in ("world_seconds", "refine_seconds", "optimizer_steps"):
                if field in stamp:
                    row[field] = stamp[field]
        row["beats_mean"] = bool(np.all(mean[i, :2] > mean[0, :2]))
        row["beats_interval"] = bool(np.all(lo[i, :2] > 0))
        row["beats_simultaneous"] = bool(np.all(lower[i] > 0))
        for j, key in enumerate(names):
            row[key] = {
                "mean": float(mean[i, j]),
                "difference": float(mean[i, j] - mean[0, j]),
                "paired_95": [float(lo[i, j]), float(hi[i, j])],
            }
            if j < 2:
                row[key]["simultaneous_95"] = [float(lower[i, j]), float(upper[i, j])]
        rows.append(row)
    for label, (sums, count, draw_values, draw_counts) in terrain.items():
        averages = sums / count
        differences = (draw_values - draw_values[:, :1]) / draw_counts[:, None, None]
        intervals = np.quantile(differences, [0.025, 0.975], axis=0)
        for i, row in enumerate(rows):
            column = {"paired_trials": count}
            for j, name in enumerate(fields):
                column[name] = {
                    "mean": float(averages[i, j]),
                    "difference": float(averages[i, j] - averages[0, j]),
                    "paired_95": intervals[:, i, j].tolist(),
                }
            row.setdefault("terrain", {})[label] = column
    # Streaks make sense only for chronological snapshots of a single run.
    times = [row["training_seconds"] for row in rows[1:]]
    folders = {Path(row["checkpoint"]).parent for row in rows[1:]}
    timeline = len(folders) == 1 and all(t is not None for t in times) and np.all(np.diff(times) > 0)
    missing = []
    if timeline and timing:
        # Omitting a bad checkpoint must not create a streak. When external
        # clocks are available, require a complete prefix of the training.
        clock = clocks[rows[1]["sha256"]]
        seen = {row["sha256"] for row in rows[1:]}
        missing = [
            entry["iteration"]
            for entry in clock["checkpoints"]
            if entry["elapsed"] <= times[-1] and entry["sha256"] not in seen
        ]
        timeline = not missing and all(clocks[key] is clock for key in seen)
    protocol = {
        key: reference[0].get(key)
        for key in (
            "hardware",
            "dt",
            "levels",
            "steps",
            "switch",
            "origin_height",
            "cold_history",
            "course",
            "matched_contact",
        )
    }
    protocol["random_commands"] = isinstance(reference[0]["commands"], dict)
    summary = {
        "evaluation_seeds": seeds,
        "protocol": protocol,
        "training_clock": clock_names or "checkpoint",
        "paired_trials": n,
        "bootstrap_draws": draws,
        "bootstrap_seed": seed,
        "simultaneous_critical": critical,
        "consecutive": consecutive,
        "missing_iterations": missing,
        "controllers": rows,
    }
    if cts_reference is not None:
        summary["cts_reference"] = cts_reference
    if timeline:
        summary.update(
            first_mean=first_streak(rows, 1, "beats_mean"),
            first_sustained=first_streak(rows, consecutive, "beats_mean"),
            first_sustained_interval=first_streak(rows, consecutive, "beats_interval"),
            first_sustained_simultaneous=first_streak(rows, consecutive, "beats_simultaneous"),
        )
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("runs", type=Path, nargs="+")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--draws", type=int, default=5000)
    p.add_argument("--seed", type=int, default=10)
    p.add_argument("--consecutive", type=int, default=3)
    p.add_argument(
        "--cts-reference",
        help="SHA256 of the CTS reference in a multi-baseline evaluation. Retains all non-CTS snapshots.",
    )
    p.add_argument(
        "--timing",
        type=Path,
        action="append",
        help="External clock from time_mimicnow.py, repeat for multiple trainings",
    )
    args = p.parse_args()
    result = compare(
        args.runs, args.draws, args.seed, args.consecutive, args.timing, cts_reference=args.cts_reference
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print("   iter    time/s    score    delta  reward/s    delta   success  checkpoint")
    for row in result["controllers"]:
        seconds = row["training_seconds"]
        stamp = f"{seconds:.1f}" if seconds is not None else "-"
        s, r = row["score"], row["reward_per_s"]
        print(
            f"{row['iteration']:7} {stamp:>9} {s['mean']:8.4f} {s['difference']:+8.4f} "
            f"{r['mean']:9.4f} {r['difference']:+8.4f} {row['success']['mean']:9.4f}  {row['checkpoint']}"
        )
    for key in ("first_mean", "first_sustained", "first_sustained_interval", "first_sustained_simultaneous"):
        if key in result:
            print(key, result[key])


if __name__ == "__main__":
    main()
