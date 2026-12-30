"""Offline audit of the bundled 0bug benchmark. Needs NumPy only.

Recompute the paired statistics, timing joins and ranking from the trial
archives. Check the two recorded policies against the supplied PT files and
the recorded scores against the 100 Hz telemetry, without running PhysX.
"""

import argparse
import csv
import hashlib
import json
import re
import statistics
from pathlib import Path

import numpy as np

if __package__:
    from .compare_mimicnow import compare
    from .rank_mimicnow import WEIGHTS, rank
    from .report_mimicnow import (
        ablation_panel,
        attach_video_curve,
        check_recording,
        pack,
        read,
    )
else:
    from compare_mimicnow import compare
    from rank_mimicnow import WEIGHTS, rank
    from report_mimicnow import (
        ablation_panel,
        attach_video_curve,
        check_recording,
        pack,
        read,
    )


PANELS = {
    "fixed": "固定指令",
    "switch": "定时切换",
    "random": "随机切换",
    "course": "越障",
    "long": "长回合",
    "cold": "冷启动",
    "native": "独立接地",
}


def verify_equal(actual, expected, key="result"):
    """JSON exact match except for cross-platform numeric roundoff."""
    if isinstance(expected, dict):
        if actual.keys() != expected.keys():
            raise ValueError(f"Key mismatch in {key}")
        for k, v in expected.items():
            verify_equal(actual[k], v, f"{key}.{k}")
    elif isinstance(expected, list):
        if len(actual) != len(expected):
            raise ValueError(f"Length mismatch in {key}")
        for i, v in enumerate(expected):
            verify_equal(actual[i], v, f"{key}[{i}]")
    elif isinstance(expected, float):
        if not np.isclose(actual, expected, rtol=1e-8, atol=1e-9):
            raise ValueError(f"Numeric mismatch in {key}: {actual} vs {expected}")
    elif actual != expected:
        raise ValueError(f"Mismatch in {key}: {actual} vs {expected}")


def check_baseline(clock, log):
    """Check the uninterrupted CTS process, sample counts and throughput."""
    lines = log.read_text(encoding="utf-8").splitlines()
    if not lines or not lines[0].startswith("start=") or float(lines[0][6:]) != clock["started"]:
        raise ValueError("CTS process start does not match the clock")
    matches = [re.match(r"CTS iteration (\d+) \| (\d+) steps/s", line) for line in lines]
    rows = [(int(m[1]), int(m[2])) for m in matches if m]
    n = clock["checkpoints"][-1]["iteration"]
    if [k for k, v in rows] != list(range(1, n + 1)):
        raise ValueError("Missing or duplicate CTS iteration")
    rates = [v for k, v in rows]
    previous = 0.0
    count = 0
    for r in clock["checkpoints"]:
        k = r["iteration"]
        if not count < k or not previous < r["elapsed"]:
            raise ValueError("Non-monotonic CTS checkpoint sequence")
        if r["physical_steps"] != k * clock["envs"] * clock["rollout"]:
            raise ValueError("CTS simulator step count mismatch")
        if r["median_sps"] != statistics.median(rates[max(0, k - 50) : k]):
            raise ValueError("CTS checkpoint rate mismatch")
        previous, count = r["elapsed"], k
    if (
        clock["total_physics"] != n * clock["envs"] * clock["rollout"]
        or abs(previous - clock["total_s"]) > 0.001
    ):
        raise ValueError("CTS total time or step count mismatch")
    if clock["median_sps"] != statistics.median(rates[10:] or rates) or not np.isclose(
        clock["whole_sps"], clock["total_physics"] / clock["total_s"]
    ):
        raise ValueError("CTS aggregate rate mismatch")
    # The external timer surrounds Python and retains whole seconds only.
    finish = re.fullmatch(r"elapsed=(\d+) rc=0", lines[-1])
    if not finish or not -1 <= int(finish[1]) - clock["total_s"] <= 10:
        raise ValueError("Unexpected CTS exit or final checkpoint time")


def check_clock(path):
    """Cross-check save times and physical samples against the original logs."""
    clock = read(path)
    root = path.parent
    cfg = read(root / "args.json")
    if cfg != clock["config"] or cfg["resume"] or cfg["guide"]:
        raise ValueError(f"Expected a fresh, unguided training in {path}")
    with (root / clock["source"]).open(encoding="utf-8") as stream:
        if float(stream.readline().split("start=")[1]) != clock["started"]:
            raise ValueError(f"Clock origin mismatch for {path}")
    metrics = {
        r["iteration"]: r
        for r in (json.loads(line) for line in (root / "metrics.jsonl").read_text().splitlines())
    }
    contact = read(root / "contact.json") if (root / "contact.json").exists() else None
    previous = 0.0
    for record in clock["checkpoints"]:
        n = record["iteration"]
        m = metrics[n]
        if (
            not previous < record["elapsed"] <= clock["total_s"]
            or abs(m["elapsed"] - record["before_save_s"]) > 1e-5
        ):
            raise ValueError(f"Bad time at {path}, iteration {n}")
        previous = record["elapsed"]
        steps = (cfg["window"] + m.get("world_iteration", n) * cfg["collect"]) * cfg["num_envs"]
        if contact and contact["iteration"] <= n:
            steps += contact["physical_steps"]
        if m.get("phase") == "refine":
            ticks = cfg.get("refine_length", 20) * (1 if cfg.get("parallel_pairs") else 2)
            steps += (1 + ticks * m["refine_iteration"]) * cfg["num_envs"]
        if record["physical_steps"] != steps or m["physical_steps"] != steps:
            raise ValueError(f"Bad simulator step count at {path}, iteration {n}")
    if clock["total_physics"] != clock["checkpoints"][-1]["physical_steps"]:
        raise ValueError(f"Bad total steps in {path}")


def rebuild(folder, summary, prefix):
    saved = read(folder / (summary + ".json"))
    paired = [folder / "data" / f"{prefix}{seed}.json" for seed in saved["evaluation_seeds"]]
    clocks = []
    if saved["training_clock"] != "checkpoint":
        clocks = [folder / "training" / run / "timing.json" for run in saved["training_clock"]]
    elif summary != "original_stats":
        raise ValueError("Use external clocks for accelerated runs")
    for p in clocks:
        check_clock(p)
    actual = compare(
        paired,
        saved["bootstrap_draws"],
        saved["bootstrap_seed"],
        saved["consecutive"],
        clocks,
        cts_reference=saved.get("cts_reference"),
    )
    verify_equal(actual, saved, summary)
    if re.fullmatch(r"(curve|repeat\d+|worldcurve|ablation\d*|bestpath|confirmation|stock\d*)", prefix):
        if len(clocks) != 1:
            raise ValueError(f"Expected a single training clock for {prefix}")
        complete = [r["sha256"] for r in read(clocks[0])["checkpoints"]]
        if [r["sha256"] for r in actual["controllers"][1:]] != complete:
            raise ValueError(f"Missing a saved policy in {prefix}")
    print(f"OK {summary} ({saved['paired_trials']:,} matched trials per policy)")
    return actual


def joint_crossing(curves):
    """The *same* consecutive snapshots must beat every original in both means."""
    if not curves:
        raise ValueError("No alternate comparisons")
    count = curves[0]["consecutive"]
    rows = curves[0]["controllers"][1:]

    def identities(data):
        return [
            (p["sha256"], p["training_seconds"], p["score"]["mean"], p["reward_per_s"]["mean"])
            for p in data["controllers"][1:]
        ]

    common = identities(curves[0])
    if count < 1 or any(p["consecutive"] != count or identities(p) != common for p in curves):
        raise ValueError("Expected identical new policies, clocks and trials across original comparisons")
    streak = 0
    for j, point in enumerate(rows):
        passed = all(c["controllers"][j + 1]["beats_mean"] for c in curves)
        streak = streak + 1 if passed else 0
        if streak == count:
            idx = j + 1 - count
            return {
                "iteration": rows[idx]["iteration"],
                "previous": rows[idx - 1]["training_seconds"] if idx else 0,
                "saved": rows[idx]["training_seconds"],
                "confirmed": point["training_seconds"],
            }
    return None


def check_original_repeats(folder, curve, baseline, best):
    """Rebuild alternate 15k comparisons without changing the main reference."""
    models, curves = [], []
    lock_file = folder / "selection_lock.json"
    lock = read(lock_file) if lock_file.is_file() else {}
    digests = [r["sha256"] for r in curve["controllers"][1:]]
    fixed = ("protocol", "evaluation_seeds", "paired_trials", "consecutive")
    reference = None
    seen = set()
    for seed in (1, 7, 42):
        clock = baseline if seed == 1 else read(folder / f"old{seed}_time.json")
        check_baseline(clock, folder / "training" / clock["source"])
        last = clock["checkpoints"][-1]
        digest = last["sha256"]
        if (
            digest in seen
            or last["iteration"] != 15000
            or clock["total_physics"] != baseline["total_physics"]
        ):
            raise ValueError("Expected distinct full 15k CTS runs")
        seen.add(digest)
        filename = "model_15000.pt" if seed == 1 else f"model_15000_seed{seed}.pt"
        if hashlib.sha256((folder / "weights" / filename).read_bytes()).hexdigest() != digest:
            raise ValueError("Wrong original weights")
        result = {"seed": seed, "elapsed": clock["total_s"]}
        for prefix in ("stock", "stockbest"):
            alt = rebuild(folder, f"{prefix}{seed}_stats", prefix)
            conditions = [alt[k] for k in fixed]
            if reference is None:
                reference = conditions
            if conditions != reference or curve["protocol"] != alt["protocol"]:
                raise ValueError("Inconsistent repeated original evaluation")
            if "cts_alternates" in lock and alt["evaluation_seeds"] != lock["cts_alternates"]:
                raise ValueError("Original comparisons used different seeds from the selection lock")
            if alt.get("cts_reference") != digest or alt["controllers"][0]["sha256"] != digest:
                raise ValueError("Original clock and alternate comparison disagree")
            actual = [r["sha256"] for r in alt["controllers"][1:]]
            if prefix == "stock" and (actual != digests or alt["missing_iterations"]):
                raise ValueError("Incomplete alternate learning curve")
            if prefix == "stock":
                curves.append(alt)
                old = alt["controllers"][0]
                hit = alt["first_sustained"]
                result.update(
                    score=old["score"]["mean"],
                    reward=old["reward_per_s"]["mean"],
                    saved=hit["training_seconds"] if hit else None,
                )
            else:
                if actual.count(best["sha256"]) != 1:
                    raise ValueError("Missing selected model in alternate comparisons")
                chosen = alt["controllers"][1 + actual.index(best["sha256"])]
                result.update(
                    best_score_delta=chosen["score"]["difference"],
                    best_reward_delta=chosen["reward_per_s"]["difference"],
                )
        models.append(result)
    middle = statistics.median(r["elapsed"] for r in models)
    hit = joint_crossing(curves)
    print("OK independent CTS runs, median seconds", middle, "joint sustained crossing", hit)
    return {
        "median": middle,
        "runs": models,
        "joint": hit,
        "count": curves[0]["paired_trials"],
        "consecutive": curves[0]["consecutive"],
    }


def check_times(folder, prefixes, curve):
    """Check the displayed training-seed table against every saved trial."""
    if __package__:
        from .repeats_mimicnow import panel, summarize
    else:
        from repeats_mimicnow import panel, summarize
    rows = summarize(folder, prefixes)
    stats = panel(rows, curve)
    with (folder / "times.csv").open(encoding="utf-8", newline="") as f:
        saved = list(csv.DictReader(f))
    if len(saved) != len(rows):
        raise ValueError("Missing trials in times.csv")
    for i, (source, values) in enumerate(zip(rows, saved)):
        for k, expected in source.items():
            x = values.get(k)
            if expected is None:
                if x != "":
                    raise ValueError(f"Missing value expected in times.csv row {i}, {k}")
            else:
                verify_equal(type(expected)(x), expected, f"times.csv row {i}, {k}")
        if any(v != "" for k, v in values.items() if k not in source):
            raise ValueError("Unexpected result for a missed threshold in times.csv")
    print("OK repeat training times, sustained crossings", stats["crossed"], "of", len(stats["runs"]))


def check_selection_lock(folder, curve, selection, confirmation, tests):
    """Check the development decisions saved before the independent trials."""
    path = folder / "selection_lock.json"
    if not path.is_file():
        return
    lock = read(path)
    (run,) = curve["training_clock"]
    if lock["fast_run"] != run or not confirmation or not curve["first_sustained"]:
        raise ValueError("Missing the locked training or its confirmation")
    first = next(
        r for r in curve["controllers"] if r["checkpoint"] == curve["first_sustained"]["checkpoint"]
    )
    for name, row in (("first", first), ("best", selection["ranking"][0])):
        for k in ("checkpoint", "training_seconds", "sha256"):
            if row[k] != lock[name][k]:
                raise ValueError(f"Changed {name} model after selection")
    names = ("selection.json", "curve_stats.json", f"training/{run}/timing.json")
    video_run = lock.get("video_run", run)
    if video_run != run:
        if (
            video_run != Path(lock["best"]["checkpoint"]).parent.name
            or not (folder / "bestpath_stats.json").is_file()
        ):
            raise ValueError("Missing locked video training curve")
        names += (f"training/{video_run}/timing.json",)
    hashes = {k: hashlib.sha256((folder / k).read_bytes()).hexdigest() for k in names}
    if lock["source_sha256"] != hashes:
        raise ValueError("Changed development data after selection")
    seeds = {key: tests[label]["evaluation_seeds"] for key, label in PANELS.items()}
    if confirmation["evaluation_seeds"] != lock["curve_eval"] or seeds != lock["tests"]:
        raise ValueError("Different independent evaluation seeds")
    if "repeat_curves" in lock:
        check_times(folder, lock["repeat_curves"], curve)
    print("OK development selection recorded", lock["recorded_utc"])


def check_world_curve(folder, curve):
    """A separate, timed experiment with the imagined actor only, plus contact calibration."""
    reference = rebuild(folder, "worldcurve_stats", "worldcurve")
    (run,) = reference["training_clock"]
    cfg = read(folder / "training" / run / "timing.json")["config"]
    if (
        reference.get("missing_iterations")
        or "first_sustained" not in reference
        or any(
            reference[k] != curve[k]
            for k in ("protocol", "evaluation_seeds", "paired_trials", "consecutive")
        )
        or reference["controllers"][0]["sha256"] != curve["controllers"][0]["sha256"]
    ):
        raise ValueError("World-only experiment requires the entire curve on the same development set")
    if (
        cfg["refine_updates"]
        or cfg["contact_at"] <= cfg["warmup"]
        or not all(
            read(folder / "data" / f"worldcurve{seed}.json")[-1].get("contact")
            for seed in reference["evaluation_seeds"]
        )
        or any(p.get("phase") != "world" for p in reference["controllers"][1:])
    ):
        raise ValueError("Expected world model and contact calibration only")
    return reference


def check_ablation(folder, curve, prefix="ablation"):
    """Match the random-actor control experiment to the timed training recipe."""
    if not (folder / f"{prefix}_stats.json").exists():
        return
    control = rebuild(folder, prefix + "_stats", prefix)
    if control.get("missing_iterations") or "first_sustained" not in control:
        raise ValueError("Incomplete ablation curve")
    if control["controllers"][0]["sha256"] != curve["controllers"][0]["sha256"] or any(
        control[k] != curve[k] for k in ("evaluation_seeds", "protocol", "consecutive")
    ):
        raise ValueError("Ablation uses a different baseline or test")

    def train(summary):
        (run,) = summary["training_clock"]
        return read(folder / "training" / run / "timing.json")

    full, alternative = train(curve), train(control)
    expected = dict(full["config"], warmup=1, stop_after=1, contact_at=1, response_gain=0.0, screen_every=0)
    expected["run_dir"] = alternative["config"]["run_dir"]
    expected.setdefault("refine_obstacles", False)
    alternative["config"].setdefault("refine_obstacles", False)
    first = alternative["checkpoints"][0]
    if (
        expected != alternative["config"]
        or first["iteration"] != 1
        or first["updates"] != 0
        or any(c.get("world_updates") != 0 for c in alternative["checkpoints"][1:])
    ):
        raise ValueError("Expected zero imagined actor updates followed by the same physical refinement")

    def steps(x):
        return [r["refine_iteration"] for r in x["checkpoints"] if r["phase"] == "refine"]

    if not steps(full) or steps(full) != steps(alternative):
        raise ValueError("Different correction intervals in the ablation")
    print("OK ablation with zero policy updates in the world model")
    return control


def ablation_series(folder, prefixes, curve, control):
    """Pair every accelerated training with its own no-imagination control."""
    if not prefixes or not any(folder.glob("ablation[0-9]*_stats.json")):
        return []
    pairs = []
    seen = set()
    for prefix in prefixes:
        full = curve if prefix == "curve" else rebuild(folder, prefix + "_stats", prefix)
        seed = full["controllers"][-1]["training_seed"]
        if seed in seen or seed is None:
            raise ValueError("Expected distinct training seeds in the ablation")
        seen.add(seed)
        alternative = control if prefix == "curve" else check_ablation(folder, full, f"ablation{seed}")
        if not alternative or alternative["controllers"][-1]["training_seed"] != seed:
            raise ValueError(f"Missing matched control for seed {seed}")
        active, skipped = ablation_panel(full, alternative)
        pairs.append(
            {
                "seed": seed,
                "full": active["crossed"],
                "skipped": skipped["crossed"],
                "score_delta": active["end"][0] - skipped["end"][0],
                "reward_delta": active["end"][1] - skipped["end"][1],
            }
        )
    return pairs


def check_encoded_videos(folder):
    """Bind encoding checks to the supplied media, raw physics and closing chart."""
    media = {"0bug_comparison": "comparison", "stress": "stress", "early": "early"}
    if not any((folder / (key + ".checks.json")).is_file() for key in media):
        return
    for name, source in media.items():
        if not (folder / (source + ".npz")).is_file():
            continue
        report = read(folder / (name + ".checks.json"))
        if (
            report["codec"] != "h264"
            or report["size"] != [1920, 1080]
            or report["fps"] != 25
            or report["frames"] != 935
            or report["grid_pixels_per_frame"] != 14400
            or not (0 <= report["mean_rgb_mae"] <= report["max_frame_rgb_mae"] <= 8)
        ):
            raise ValueError(f"Invalid encoding check for {name}")
        files = [source + ".npz", name + ".mp4", "summary.png"]
        if {n: hashlib.sha256((folder / n).read_bytes()).hexdigest() for n in files} != report["sha256"]:
            raise ValueError(f"Video, trajectory or closing chart changed for {name}")
        print(f"OK {name}.mp4 matches the 935-frame encoding check")


def verify(folder, curve_prefix, dev_prefix, test_prefix):
    curve = rebuild(folder, "curve_stats", curve_prefix)
    if curve.get("missing_iterations") or "first_sustained" not in curve:
        raise ValueError("Incomplete training curve")
    dev = [rebuild(folder, "dev" + task + "_stats", dev_prefix + task) for task in WEIGHTS]
    selection = rank(*dev)
    verify_equal(selection, read(folder / "selection.json"), "selection")
    tests = {}
    for task, name in PANELS.items():
        label = "validation" if task == "fixed" else task
        tests[name] = rebuild(folder, label + "_stats", test_prefix + task)
    baseline = read(folder / "baseline15_time.json")
    check_baseline(baseline, folder / "training" / baseline["source"])
    if (folder / "original_stats.json").is_file():
        old = rebuild(folder, "original_stats", "original")
        digests = {r["iteration"]: r["sha256"] for r in baseline["checkpoints"]}
        if any(old[k] != curve[k] for k in ("protocol", "evaluation_seeds", "paired_trials")) or any(
            digests[r["iteration"]] != r["sha256"] for r in old["controllers"]
        ):
            raise ValueError("CTS training curve disagrees with the baseline clock or the development set")
    confirmation = None
    if (folder / "confirmation_stats.json").is_file():
        confirmation = rebuild(folder, "confirmation_stats", "confirmation")
    evidence = pack(curve, tests, baseline, selection, confirmation)
    if (folder / "bestpath_stats.json").is_file():
        movie = rebuild(folder, "bestpath_stats", "bestpath")
        (video_run,) = movie["training_clock"]
        if video_run != Path(evidence["best"]["checkpoint"]).parent.name:
            raise ValueError("Mismatched video training clock")
        attach_video_curve(evidence, movie, confirmation, tests)
    check_selection_lock(folder, curve, selection, confirmation, tests)
    control = check_ablation(folder, curve)
    if (folder / "selection_lock.json").is_file():
        prefixes = read(folder / "selection_lock.json").get("repeat_curves")
        pairs = ablation_series(folder, prefixes, curve, control)
        if pairs:
            print("OK controls paired by training seed", len(pairs))
    if (folder / "worldcurve_stats.json").is_file():
        check_world_curve(folder, curve)
    if (folder / "stock1_stats.json").is_file():
        check_original_repeats(folder, curve, baseline, evidence["best"])
    if evidence["baseline"]["iteration"] != 15000 or baseline["checkpoints"][-1]["iteration"] != 15000:
        raise ValueError("Expected an original 15,000 iteration baseline")
    scenes = check_recording(folder / "comparison.npz", evidence)
    check_encoded_videos(folder)
    stress = folder / "stress.npz"
    if stress.is_file():
        scenes.extend(check_recording(stress, evidence, stress=True))
    files = {"model_15000.pt": evidence["baseline"], "mimicnow_best.pt": evidence["best"]}
    if evidence["first"]:
        files["mimicnow_first.pt"] = next(
            r for r in evidence["curve"] if r["checkpoint"] == evidence["first"]["checkpoint"]
        )
    if all(panel.get("confirmed") for panel in evidence["panels"]):
        files["mimicnow_confirmed.pt"] = evidence["panels"][0]["confirmed"]
    if all(panel.get("moviefirst") for panel in evidence["panels"]):
        files["mimicnow_moviefirst.pt"] = evidence["panels"][0]["moviefirst"]
    early = folder / "early.npz"
    if early.is_file():
        chosen = files[early_filename(evidence)]
        if evidence["confirmation"]["first"]["checkpoint"] != chosen["checkpoint"]:
            raise ValueError("Use the confirmed checkpoint for the early movie")
        scenes.extend(check_recording(early, {**evidence, "best": chosen}))
    for name, record in files.items():
        digest = hashlib.sha256((folder / "weights" / name).read_bytes()).hexdigest()
        if record["sha256"] != digest:
            raise ValueError(f"Policy file mismatch for {name}")
    print("OK policy checksums, development ranking and", sum(r["length"] for r in scenes), "recorded ticks")
    for item in (
        "first_mean",
        "first_sustained",
        "first_sustained_interval",
        "first_sustained_simultaneous",
    ):
        print(item, curve[item])
    return evidence


def early_filename(evidence):
    """The optional early movie uses the first sustained point of the independent curve."""
    hit = evidence.get("confirmation", {}).get("first")
    if not hit:
        raise ValueError("An early recording requires a confirmed crossing")
    if hit["checkpoint"] == evidence["best"]["checkpoint"]:
        return "mimicnow_best.pt"
    if evidence.get("first") and hit["checkpoint"] == evidence["first"]["checkpoint"]:
        return "mimicnow_first.pt"
    return "mimicnow_confirmed.pt"


def verify_actions(recording, original, new, *, check_onnx=False):
    """Replay both policies offline using every recorded observation pair."""
    import torch

    from wheel_legged_gym.mimicnow.policy import load_policy
    from wheel_legged_gym.rsl_rl.modules.actor_critic_moe_cts import ActorCriticMoECTS
    from wheel_legged_gym.scripts.export_mimicnow_onnx import recording_controls

    saved = torch.load(original, map_location="cpu", weights_only=True)
    if saved["format"] != "moectswheel-cts-v1":
        raise ValueError("The left policy must be the original CTS student")
    baseline = ActorCriticMoECTS(**saved["model_cfg"])
    baseline.load_state_dict(saved["model_state_dict"])
    current, _ = load_policy(new)
    with np.load(recording, allow_pickle=False) as captured:
        meta = json.loads(captured["info"].item())
        commands = np.concatenate([captured[f"samples_{i}"][0, :, :3] for i in range(len(meta["scenes"]))])
    errors = []
    for i, (path, model) in enumerate(((original, baseline), (new, current))):
        digest = hashlib.sha256(Path(path).read_bytes()).hexdigest()
        if digest != meta["sha256"][i]:
            raise ValueError("Recording and supplied weights disagree")
        samples = recording_controls(recording, digest)
        obs = samples[:, :25].copy()
        history = samples[:, 25:150].copy()
        np.testing.assert_allclose(obs[:, 6:9], commands * [2.0, 0.25, 5.0], rtol=1.0e-5, atol=1.0e-6)
        np.testing.assert_allclose(history[:, -25:], obs, rtol=1.0e-5, atol=1.0e-6)
        with torch.inference_mode():
            actual = model.eval()(torch.from_numpy(obs), torch.from_numpy(history)).numpy()
        np.testing.assert_allclose(actual, samples[:, 150:], rtol=1.0e-4, atol=1.0e-4)
        errors.append(float(np.abs(actual - samples[:, 150:]).max()))
        print(f"OK {path.name}, {len(samples)} recorded actions, maximum error {errors[-1]:.5g}")
        if check_onnx:
            import onnxruntime as ort

            filename = path.with_suffix(".onnx")
            session = ort.InferenceSession(str(filename), providers=["CPUExecutionProvider"])
            actions = session.run(["actions"], {"obs": obs, "obs_history": history})[0]
            np.testing.assert_allclose(actions, actual, rtol=2.0e-5, atol=2.0e-5)
            np.testing.assert_allclose(actions, samples[:, 150:], rtol=1.0e-4, atol=1.0e-4)
            diff = np.max(np.abs(actions - samples[:, 150:]))
            print(f"OK {filename.name}, {len(samples)} recorded actions, maximum error {diff:.5g}")
    return errors


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path, nargs="?", default=Path("results"))
    p.add_argument("--curve-prefix", default="curve")
    p.add_argument("--dev-prefix", default="dev")
    p.add_argument("--test-prefix", default="val")
    p.add_argument(
        "--verify-actions",
        action="store_true",
        help="Also run both PT models on all recorded controls (needs PyTorch)",
    )
    p.add_argument(
        "--verify-onnx",
        action="store_true",
        help="Verify both PyTorch and ONNX actions against the recording",
    )
    args = p.parse_args()
    evidence = verify(args.folder, args.curve_prefix, args.dev_prefix, args.test_prefix)
    if args.verify_actions or args.verify_onnx:
        weights = args.folder / "weights"
        for name in ("comparison.npz", "stress.npz", "early.npz"):
            if (args.folder / name).is_file():
                print("Checking", name)
                verify_actions(
                    args.folder / name,
                    weights / "model_15000.pt",
                    weights / (early_filename(evidence) if name == "early.npz" else "mimicnow_best.pt"),
                    check_onnx=args.verify_onnx,
                )


if __name__ == "__main__":
    main()
