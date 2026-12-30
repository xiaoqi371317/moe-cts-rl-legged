"""Build a local HTML comparison viewer from paired results. No server needed."""

import argparse
import json
import os
from pathlib import Path


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def timeline(curve):
    return {
        "baseline": curve["controllers"][0],
        "curve": curve["controllers"][1:],
        "streak": curve["consecutive"],
        "first_mean": curve.get("first_mean"),
        "first": curve["first_sustained"],
        "first_interval": curve.get("first_sustained_interval"),
        "first_simultaneous": curve.get("first_sustained_simultaneous"),
        "dev_count": curve["paired_trials"],
    }


def confirm(curve, held, excluded):
    """Re-evaluate the same chronological list on untouched conditions alone."""
    if not held["evaluation_seeds"] or set(held["evaluation_seeds"]) & set(excluded):
        raise ValueError("Use fresh seeds to confirm the full curve")
    for key in ("protocol", "training_clock", "consecutive"):
        if held[key] != curve[key]:
            raise ValueError("Different confirmation run or protocol")

    def identities(r):
        return [(p["sha256"], p.get("training_seconds")) for p in r["controllers"]]

    if (
        held.get("missing_iterations")
        or "first_sustained" not in held
        or identities(curve) != identities(held)
    ):
        raise ValueError("Use the same checkpoints and times for both curves")
    return timeline(held)


def pack(curve, tests, baseline, selection=None, confirmation=None):
    base = curve["controllers"][0]
    mark = next(c for c in baseline["checkpoints"] if c["iteration"] == base["iteration"])
    if mark.get("sha256") and mark["sha256"] != base["sha256"]:
        raise ValueError("Different baseline file in the clock and the curve")
    if "first_sustained" not in curve:
        raise ValueError("Expected a timeline of one training run")
    best = tests["固定指令"]["controllers"][-1]
    dev = set(curve["evaluation_seeds"])
    if selection:
        if (
            selection["ranking"][0]["sha256"] != best["sha256"]
            or selection["baseline"]["sha256"] != base["sha256"]
        ):
            raise ValueError("The video models must match the development ranking")
        dev.update(selection["evaluation_seeds"])
    first = curve["first_sustained"]
    first_hash = next(
        (r["sha256"] for r in curve["controllers"] if first and r["checkpoint"] == first["checkpoint"]), None
    )
    expected = {
        "固定指令": (500, 0, False, False, False),
        "定时切换": (1000, 200, False, False, False),
        "随机切换": (1000, 200, True, False, False),
        "越障": (500, 0, False, True, False),
        "长回合": (2000, 500, True, False, False),
        "冷启动": (500, 0, False, False, True),
        "独立接地": (500, 0, False, False, False),
    }
    keys = ("steps", "switch", "random_commands", "course", "cold_history")
    hardware = curve.get("protocol", {}).get("hardware")
    panels = []
    for title, data in tests.items():
        if set(data["evaluation_seeds"]) & dev:
            raise ValueError("Use held-out evaluation seeds in all comparison panels")
        candidates = data["controllers"]
        if candidates[0]["sha256"] != base["sha256"] or candidates[-1]["sha256"] != best["sha256"]:
            raise ValueError(f"Wrong baseline or best controller in {title}")
        if data.get("protocol"):
            protocol = data["protocol"]
            if curve["protocol"].get("matched_contact") and protocol.get("matched_contact") != (
                title != "独立接地"
            ):
                raise ValueError(f"Unexpected contact initialization for {title}")
            if tuple(protocol[k] for k in keys) != expected[title] or protocol.get("hardware") != hardware:
                raise ValueError(f"Unexpected evaluation protocol for {title}")
            if abs(protocol["origin_height"] - 0.1) > 1e-5 or abs(protocol["dt"] - 0.01) > 1e-5:
                raise ValueError("Expected the stock 0.10 m start and 100 Hz control")
        panels.append(
            {
                "title": title,
                "count": data["paired_trials"],
                "seeds": len(data["evaluation_seeds"]),
                "old": candidates[0],
                "new": candidates[-1],
                "early": next(
                    (r for r in candidates[1:-1] if first_hash and r["sha256"] == first_hash), None
                ),
            }
        )
    result = timeline(curve)
    result.update(original=mark["elapsed"], best=best, hardware=hardware, panels=panels)
    if confirmation is not None:
        excluded = dev.union(*(r["evaluation_seeds"] for r in tests.values()))
        result["confirmation"] = confirm(curve, confirmation, excluded)
        hit = result["confirmation"]["first"]
        if hit:
            digest = next(r["sha256"] for r in result["curve"] if r["checkpoint"] == hit["checkpoint"])
            if digest not in (first_hash, best["sha256"]):
                for panel in panels:
                    candidates = tests[panel["title"]]["controllers"]
                    panel["confirmed"] = next((r for r in candidates[1:-1] if r["sha256"] == digest), None)
    return result


def attach_video_curve(data, movie, confirmation, panels):
    """Keep the time of the video model separate from a faster training run."""
    if (
        confirmation is None
        or movie.get("missing_iterations")
        or "first_sustained" not in movie
        or len(movie["training_clock"]) != 1
        or movie["training_clock"] == confirmation["training_clock"]
        or any(
            movie[k] != confirmation[k]
            for k in ("evaluation_seeds", "protocol", "paired_trials", "consecutive")
        )
        or movie["controllers"][0]["sha256"] != data["baseline"]["sha256"]
    ):
        raise ValueError("Expected a separate complete video training curve under the confirmation protocol")
    rows = movie["controllers"][1:]
    best = data["best"]
    chosen = [i for i, r in enumerate(rows) if r["sha256"] == best["sha256"]]
    if len(chosen) != 1 or any(
        rows[chosen[0]][k] != best[k] for k in ("checkpoint", "iteration", "training_seconds")
    ):
        raise ValueError("Video checkpoint or timing missing from the selected training")
    data["video_curve"] = dict(timeline(movie), selected=chosen[0])
    hit = movie["first_sustained"]
    if not hit or hit["checkpoint"] == best["checkpoint"]:
        return
    mark = next(r for r in rows if r["checkpoint"] == hit["checkpoint"])
    for panel in data["panels"]:
        matches = [p for p in panels[panel["title"]]["controllers"][1:-1] if p["sha256"] == mark["sha256"]]
        if len(matches) != 1 or matches[0]["training_seconds"] != mark["training_seconds"]:
            raise ValueError(f"Missing first sustained video training weights in {panel['title']}")
        panel["moviefirst"] = matches[0]


def running_score(samples):
    """Time axis 1. Failed ticks and the remainder of each trial earn zero."""
    import numpy as np

    error = samples[..., 3:6].astype(np.float64) - samples[..., :3]
    scores = np.exp(-np.square(error) * [4.0, 4.0, 1000.0]).mean(-1)
    valid = (
        (samples[..., 8] < -0.5)
        & (samples[..., 9] == 0.0)
        & (samples[..., 5] >= -0.2)
        & (samples[..., 5] <= 1.0)
    )
    scores *= np.cumprod(valid, axis=1)
    ticks = np.arange(1, scores.shape[1] + 1, dtype=np.float64).reshape(1, -1, *([1] * (scores.ndim - 2)))
    return np.cumsum(scores, axis=1) / ticks


def check_population(samples, population, ids, scene):
    """Reproduce the median-based pair choice, including failed trial scores."""
    import numpy as np

    if population.shape != (2, len(samples[0]), scene["n"], 10) or ids.shape != (scene["n"],):
        raise ValueError("Incorrect recording population dimensions")
    if not np.isfinite(population).all() or len(set(ids.tolist())) != len(ids):
        raise ValueError("Corrupt recording population")
    np.testing.assert_array_equal(population[0, ..., :3], population[1, ..., :3])
    indices = np.flatnonzero(ids == scene["index"])
    if len(indices) != 1:
        raise ValueError("Scene doesn't reference a member of its recorded population")
    index = indices.item()
    np.testing.assert_array_equal(samples, population[:, :, index])
    scores = running_score(population)[:, -1]
    med = np.median(scores, axis=1)
    np.testing.assert_allclose(med, scene["medians"], atol=1e-6)
    eligible = (population[..., 9] == 0.0).all((0, 1))
    distance = np.abs(scores - med[:, None]).sum(0)
    if eligible.sum() != scene["uninterrupted"] or not eligible[index]:
        raise ValueError("Incorrect count of uninterrupted pairs")
    if distance[index] > distance[eligible].min() + 1e-6:
        raise ValueError("The chosen example is not a nearest pair to both medians")


def telemetry(samples):
    """Export unsmoothed 100 Hz samples in the physical units used in the viewer."""
    import numpy as np

    values = samples.astype(np.float64)
    tilt = np.rad2deg(np.arccos(np.clip(-values[..., 8], -1.0, 1.0)))
    paths = [
        np.stack((values[0, :, i], *values[..., i + 3])) * scale for i, scale in enumerate((1.0, 1.0, 100.0))
    ]
    paths.extend((tilt, running_score(values)))
    return [x.round(5).tolist() for x in paths]


def check_recording(path, data, *, include_telemetry=False, stress=False):
    """Verify the models, time base and displayed scores against the raw capture."""
    import numpy as np

    with np.load(path, allow_pickle=False) as trajectory:
        meta = json.loads(str(trajectory["info"]))
        if bool(meta.get("stress")) != stress:
            raise ValueError("Expected the matching recording program for this video")
        if meta["sha256"] != [data[k]["sha256"] for k in ("baseline", "best")]:
            raise ValueError("The recording uses different policy files")
        if abs(meta["dt"] - 0.01) > 1e-6 or meta["hardware"] != data["hardware"]:
            raise ValueError("The recording and evaluation need matching hardware and control frequency")
        names = ["flat", "smooth_slope", "rough_slope", "stairs_down", "stairs_up"]
        if [s["name"] for s in meta["scenes"]] != names:
            raise ValueError("Expected the five standard scenes")
        for i, scene in enumerate(meta["scenes"]):
            length = 560 if i else 900
            samples = trajectory[f"samples_{i}"]
            poses = trajectory[f"poses_{i}"]
            if (
                scene["length"] != length
                or samples.shape != (2, length, 10)
                or poses.shape != (2, length, 7, 7)
            ):
                raise ValueError("Unexpected trajectory dimensions")
            if not np.isfinite(poses).all() or not np.isfinite(samples).all() or np.any(samples[..., 9]):
                raise ValueError("Expected a finite, uninterrupted pair")
            np.testing.assert_array_equal(samples[0, :, :3], samples[1, :, :3])
            np.testing.assert_allclose(running_score(samples)[:, -1], scene["scores"], atol=1e-6)
            if f"population_{i}" in trajectory:
                check_population(samples, trajectory[f"population_{i}"], trajectory[f"ids_{i}"], scene)
            if include_telemetry:
                scene["traces"] = telemetry(samples)
        return meta["scenes"]


def ablation_panel(curve, control):
    """Compare the last pre-PPO weights and the matched final PPO interval."""

    def compact(summary):
        rows = summary["controllers"][1:]
        before = next(i for i, r in enumerate(rows) if r.get("phase") == "refine") - 1
        if before < 0:
            raise ValueError("Missing pre-correction weights")

        def point(r):
            return [r["score"]["mean"], r["reward_per_s"]["mean"], r["training_seconds"]]

        hit = summary.get("first_sustained")
        return {
            "before": point(rows[before]),
            "end": point(rows[-1]),
            "crossed": hit["training_seconds"] if hit else None,
            "updates": rows[-1]["refine_iteration"],
        }

    a, b = compact(curve), compact(control)
    if a["updates"] != b["updates"]:
        raise ValueError("Different number of correction updates")
    return [a, b]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("curve", type=Path)
    p.add_argument("validation", type=Path)
    p.add_argument("baseline_time", type=Path)
    p.add_argument("video", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--poster", type=Path)
    p.add_argument("--paths", type=Path, help="Optional comparison of both training runs from plot_mimicnow")
    p.add_argument("--selection", type=Path, help="Ranking from rank_mimicnow.py")
    p.add_argument("--confirmation", type=Path, help="Full curve repeated on independent evaluation seeds")
    p.add_argument(
        "--video-curve",
        type=Path,
        help="Complete independent timeline for a separate training that produced the best video weights",
    )
    p.add_argument("--trajectory", type=Path, help="Raw NPZ from record_mimicnow.py")
    p.add_argument(
        "--stress-video", type=Path, help="Additional high-speed comparison, with the same closing card"
    )
    p.add_argument("--stress-trajectory", type=Path, help="Second recording made using --stress")
    p.add_argument(
        "--early-video", type=Path, help="Standard program using the first sustained confirmed point"
    )
    p.add_argument("--early-trajectory", type=Path, help="Paired trajectory for --early-video")
    p.add_argument("--switch", type=Path)
    p.add_argument("--random", type=Path)
    p.add_argument("--course", type=Path)
    p.add_argument("--long", type=Path)
    p.add_argument("--cold", type=Path)
    p.add_argument("--native", type=Path)
    p.add_argument(
        "--original-repeats",
        action="store_true",
        help="Verify three independently trained MoE-CTS references on a fresh set of matched trials",
    )
    p.add_argument(
        "--world",
        action="store_true",
        help="Compare a separate training run with no PPO from worldcurve_stats.json",
    )
    p.add_argument(
        "--ablation",
        action="store_true",
        help="Include verified ablation_stats.json from the results folder",
    )
    p.add_argument(
        "--repeats",
        nargs="+",
        help="Verified full-curve prefixes alongside the main curve, including its own prefix",
    )
    args = p.parse_args()
    if bool(args.stress_video) != bool(args.stress_trajectory) or (
        args.stress_video and not args.trajectory
    ):
        p.error("The high-speed comparison needs both recordings and --stress-video")
    if bool(args.early_video) != bool(args.early_trajectory) or (
        args.early_video and not (args.trajectory and args.confirmation)
    ):
        p.error(
            "The early comparison needs --early-video, --early-trajectory, --trajectory and --confirmation"
        )
    tests = {"固定指令": read(args.validation)}
    for name, source in (
        ("定时切换", args.switch),
        ("随机切换", args.random),
        ("越障", args.course),
        ("长回合", args.long),
        ("冷启动", args.cold),
        ("独立接地", args.native),
    ):
        if source:
            tests[name] = read(source)
    curve = read(args.curve)
    data = pack(
        curve,
        tests,
        read(args.baseline_time),
        read(args.selection) if args.selection else None,
        read(args.confirmation) if args.confirmation else None,
    )
    if args.video_curve:
        attach_video_curve(
            data, read(args.video_curve), read(args.confirmation) if args.confirmation else None, tests
        )
    if args.repeats:
        if __package__:
            from .repeats_mimicnow import panel, summarize
        else:
            from repeats_mimicnow import panel, summarize
        data["repeats"] = panel(summarize(args.curve.parent, args.repeats), curve)
    if args.original_repeats:
        if __package__:
            from .verify_mimicnow import check_original_repeats
        else:
            from verify_mimicnow import check_original_repeats
        data["originals"] = check_original_repeats(
            args.curve.parent, curve, read(args.baseline_time), data["best"]
        )
    if args.ablation:
        if __package__:
            from .verify_mimicnow import ablation_series, check_ablation
        else:
            from verify_mimicnow import ablation_series, check_ablation
        alternative = check_ablation(args.curve.parent, curve)
        if alternative is None:
            p.error("Need ablation_stats.json and its paired trials for --ablation")
        data["ablation"] = ablation_panel(curve, alternative)
        data["controls"] = ablation_series(args.curve.parent, args.repeats, curve, alternative)
    if args.world:
        if __package__:
            from .verify_mimicnow import check_world_curve
        else:
            from verify_mimicnow import check_world_curve
        data["world"] = timeline(check_world_curve(args.curve.parent, curve))
    if args.trajectory:
        data["scenes"] = check_recording(args.trajectory, data, include_telemetry=True)
    if args.stress_trajectory:
        data["stress_scenes"] = check_recording(
            args.stress_trajectory, data, include_telemetry=True, stress=True
        )
    if args.early_trajectory:
        confirmed = data["confirmation"]["first"]
        if not confirmed:
            p.error("No sustained crossing in the independent confirmation curve")
        chosen = next(r for r in data["confirmation"]["curve"] if r["checkpoint"] == confirmed["checkpoint"])
        data["early_scenes"] = check_recording(
            args.early_trajectory, {**data, "best": chosen}, include_telemetry=True
        )
    for key in ("video", "poster", "paths", "stress_video", "early_video"):
        path = getattr(args, key)
        if path:
            if not path.is_file():
                raise FileNotFoundError(path)
            data[key] = Path(os.path.relpath(path, args.output.parent)).as_posix()
    template = Path(__file__).with_name("mimicnow_report.html").read_text(encoding="utf-8")
    safe = json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":")).replace(
        "<", "\\u003c"
    )
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(template.replace("%%TRIALS%%", safe), encoding="utf-8")


if __name__ == "__main__":
    main()
