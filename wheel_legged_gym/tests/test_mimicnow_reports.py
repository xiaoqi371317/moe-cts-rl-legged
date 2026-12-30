"""Regression tests for paired evaluations and the two wall clocks."""

import hashlib
import json
import os
from copy import deepcopy

import numpy as np
import pytest

from tools.compare_mimicnow import MOTION, aggregate, compare
from tools.rank_mimicnow import rank
from tools.repeats_mimicnow import row as repeat_row
from tools.report_mimicnow import check_population, check_recording, running_score
from tools.time_mimicnow import accelerated, original, recipe
from tools.verify_mimicnow import early_filename, verify_equal


def test_joint_original_threshold_requires_the_same_three_checkpoints():
    from tools.verify_mimicnow import joint_crossing

    def series(passed):
        rows = [{}]
        for i, ok in enumerate(passed, 1):
            rows.append(
                {
                    "sha256": str(i),
                    "iteration": i,
                    "training_seconds": 15.0 * i,
                    "beats_mean": bool(ok),
                    "score": {"mean": 0.7 + i / 50},
                    "reward_per_s": {"mean": 1.5 + i / 20},
                }
            )
        return {"controllers": rows, "consecutive": 3}

    a = series([1, 1, 1, 0, 1, 1, 1])
    b = series([0, 1, 1, 1, 1, 1, 1])
    c = series([1, 1, 1, 1, 1, 0, 1])
    assert joint_crossing([a, b]) == {"iteration": 5, "previous": 60, "saved": 75, "confirmed": 105}
    assert joint_crossing([a, b, c]) is None
    assert joint_crossing([a])["previous"] == 0
    c["controllers"][1]["score"]["mean"] = 0.99
    with pytest.raises(ValueError, match="identical"):
        joint_crossing([a, b, c])


def test_encoding_report_is_bound_to_movie_trajectory_and_chart(tmp_path):
    from tools.verify_mimicnow import check_encoded_videos

    report = {
        "codec": "h264",
        "fps": 25,
        "size": [1920, 1080],
        "frames": 935,
        "grid_pixels_per_frame": 14400,
        "mean_rgb_mae": 1.25,
        "max_frame_rgb_mae": 2.75,
        "sha256": {},
    }
    for name in ("comparison.npz", "0bug_comparison.mp4", "summary.png"):
        (tmp_path / name).write_bytes(name.encode())
        report["sha256"][name] = hashlib.sha256(name.encode()).hexdigest()
    sidecar = tmp_path / "0bug_comparison.checks.json"
    sidecar.write_text(json.dumps(report))
    check_encoded_videos(tmp_path)
    (tmp_path / "summary.png").write_bytes(b"modified")
    with pytest.raises(ValueError, match="changed"):
        check_encoded_videos(tmp_path)
    sidecar.write_text(json.dumps(dict(report, frames=912)))
    with pytest.raises(ValueError, match="encoding"):
        check_encoded_videos(tmp_path)


def test_reported_training_times_do_not_fill_missed_thresholds(tmp_path, monkeypatch):
    from tools import repeats_mimicnow as repeats
    from tools.verify_mimicnow import check_times

    records = [
        {"seed": 1, "run": "quick", "criterion": key, "evaluated_to_s": 145.0} for key in repeats.METHODS
    ]
    records[0]["saved_s"] = 95.0
    curve = {key: None for key in repeats.METHODS}
    curve.update(training_clock=["quick"], first_mean={"training_seconds": 95.0})
    monkeypatch.setattr(repeats, "summarize", lambda *args: records)
    data = "seed,run,criterion,evaluated_to_s,saved_s\n" + "".join(
        f"1,quick,{key},145.0,{'95' if not i else ''}\n" for i, key in enumerate(repeats.METHODS)
    )
    out = tmp_path / "times.csv"
    out.write_text(data)
    check_times(tmp_path, ["curve"], curve)
    out.write_text(data.rstrip() + "96\n")
    with pytest.raises(ValueError, match="missed threshold"):
        check_times(tmp_path, ["curve"], curve)


def test_video_training_must_have_its_own_clock_and_the_locked_weights():
    from tools.report_mimicnow import attach_video_curve

    base = {"sha256": "stock"}
    a = {
        "checkpoint": "../runs/long/policy_41.pt",
        "iteration": 41,
        "training_seconds": 20,
        "sha256": "first",
    }
    b = {
        "checkpoint": "../runs/long/policy_68.pt",
        "iteration": 68,
        "training_seconds": 34,
        "sha256": "winner",
    }
    panel = {"fixed": {"controllers": [base, a, b]}}
    logs = {
        "evaluation_seeds": [400],
        "paired_trials": 24,
        "consecutive": 3,
        "protocol": {},
        "training_clock": ["fast"],
    }
    video = dict(logs, training_clock=["long"], first_sustained=a, controllers=[base, a, b])
    data = {"best": b, "baseline": base, "panels": [{"title": "fixed"}]}
    attach_video_curve(data, video, logs, panel)
    assert data["video_curve"]["selected"] == 1 and data["panels"][0]["moviefirst"] == a
    for key, val in [
        ("controllers", [base, a]),
        ("evaluation_seeds", [123]),
        ("training_clock", ["fast"]),
        ("missing_iterations", [50]),
    ]:
        with pytest.raises(ValueError):
            attach_video_curve(data, {**video, key: val}, logs, panel)
    panel["fixed"]["controllers"] = [base, b]
    with pytest.raises(ValueError, match="Missing first sustained"):
        attach_video_curve(data, video, logs, panel)


def test_independent_world_training_has_no_refinement(tmp_path, monkeypatch):
    from tools import verify_mimicnow as audit

    folder = tmp_path / "training" / "separate"
    folder.mkdir(parents=True)
    cfg = {"contact_at": 400, "warmup": 60, "refine_updates": 0}
    (folder / "timing.json").write_text(json.dumps({"config": cfg}))
    (tmp_path / "data").mkdir()
    (tmp_path / "data" / "worldcurve7.json").write_text(json.dumps([{}, {"contact": True}]))
    primary = {
        "controllers": [{"sha256": "old"}],
        "protocol": {},
        "evaluation_seeds": [7],
        "paired_trials": 100,
        "consecutive": 3,
    }
    reference = deepcopy(primary)
    reference.update(training_clock=["separate"], first_sustained=None)
    reference["controllers"].append({"phase": "world"})
    monkeypatch.setattr(audit, "rebuild", lambda *a: reference)
    assert audit.check_world_curve(tmp_path, primary) is reference
    reference["controllers"][-1]["phase"] = "refine"
    with pytest.raises(ValueError, match="calibration only"):
        audit.check_world_curve(tmp_path, primary)
    reference["missing_iterations"] = [3]
    with pytest.raises(ValueError, match="entire curve"):
        audit.check_world_curve(tmp_path, primary)


def test_report_uses_end_of_world_stage_and_includes_unsuccessful_control():
    from tools.report_mimicnow import ablation_panel

    def item(elapsed, score, steps=0):
        return {
            "training_seconds": elapsed,
            "score": {"mean": score},
            "reward_per_s": {"mean": score * 2},
            "phase": "refine" if steps else "world",
            "refine_iteration": steps,
        }

    full = {
        "controllers": [{}, item(20, 0.3), item(30, 0.6), item(40, 0.8, 30), item(50, 0.79, 60)],
        "first_sustained": {"training_seconds": 40},
    }
    control = {
        "controllers": [{}, item(8, 0.1), item(18, 0.4, 30), item(28, 0.5, 60)],
        "first_sustained": None,
    }
    a, b = ablation_panel(full, control)
    assert a["before"] == [0.6, 1.2, 30] and a["end"] == [0.79, 1.58, 50]
    assert a["crossed"] == 40 and b["crossed"] is None
    assert b["end"] == [0.5, 1, 28]
    control["controllers"].pop()
    with pytest.raises(ValueError, match="number of correction updates"):
        ablation_panel(full, control)


def test_ablation_series_preserves_misses_and_pairs_the_training_seed(tmp_path, monkeypatch):
    from tools import verify_mimicnow as audit

    def curve(seed, score, passed=False):
        record = {
            "phase": "world",
            "training_seed": seed,
            "training_seconds": 23,
            "score": {"mean": score},
            "reward_per_s": {"mean": score * 2},
        }
        end = dict(record, phase="refine", training_seconds=90, refine_iteration=20)
        return {"controllers": [{}, record, end], "first_sustained": end if passed else None}

    curves = ["curve", "repeat7"]
    a, b = curve(1, 0.85, True), curve(1, 0.79)
    assert not audit.ablation_series(tmp_path, curves, a, b)
    (tmp_path / "ablation7_stats.json").touch()
    monkeypatch.setattr(audit, "rebuild", lambda *args: curve(7, 0.82, True))
    monkeypatch.setattr(audit, "check_ablation", lambda *args: curve(7, 0.85, True))
    one, two = audit.ablation_series(tmp_path, curves, a, b)
    assert one["skipped"] is None and one["full"] == 90
    assert two["seed"] == 7 and two["reward_delta"] == pytest.approx(-0.06)
    monkeypatch.setattr(audit, "check_ablation", lambda *args: curve(42, 0.8))
    with pytest.raises(ValueError, match="matched control"):
        audit.ablation_series(tmp_path, curves, a, b)


def test_ablation_rejects_tuned_settings_or_imagined_updates(tmp_path, monkeypatch):
    from tools import verify_mimicnow as audit

    protocol = {
        "evaluation_seeds": [7],
        "protocol": {},
        "controllers": [{"sha256": "old"}],
        "consecutive": 3,
        "first_sustained": None,
    }
    full = dict(protocol, training_clock=["main"])
    control = dict(protocol, training_clock=["without"])
    original = {"refine_kl": 0.01, "run_dir": "main", "stop_after": 300, "warmup": 10}
    settings = dict(
        original, warmup=1, stop_after=1, contact_at=1, response_gain=0.0, screen_every=0, run_dir="without"
    )
    model = {"iteration": 1, "updates": 0, "phase": "world"}
    sample = {"phase": "refine", "refine_iteration": 5, "world_updates": 0}

    def save(cfg):
        dest = tmp_path / "training" / cfg["run_dir"]
        dest.mkdir(parents=True, exist_ok=True)
        (dest / "timing.json").write_text(json.dumps({"config": cfg, "checkpoints": [model, sample]}))

    save(original)
    save(settings)
    (tmp_path / "ablation_stats.json").touch()
    monkeypatch.setattr(audit, "rebuild", lambda *args: control)
    audit.check_ablation(tmp_path, full)
    save(dict(settings, refine_kl=0.1))
    with pytest.raises(ValueError, match="same physical"):
        audit.check_ablation(tmp_path, full)
    sample["world_updates"] = 1
    save(settings)
    with pytest.raises(ValueError, match="zero imagined"):
        audit.check_ablation(tmp_path, full)


def test_selection_lock_detects_changed_inputs(tmp_path):
    from tools.verify_mimicnow import PANELS, check_selection_lock

    first = {"checkpoint": "policy_80.pt", "training_seconds": 54.3, "sha256": "first"}
    best = {"checkpoint": "policy_210.pt", "training_seconds": 85.1, "sha256": "best"}
    curve = {"training_clock": ["fast"], "controllers": [first], "first_sustained": first}
    selection = {"ranking": [best]}
    tests = {k: {"evaluation_seeds": [i]} for i, k in enumerate(PANELS.values())}
    seeds = {k: tests[v]["evaluation_seeds"] for k, v in PANELS.items()}
    confirmation = {"evaluation_seeds": [500]}
    lock = {
        "fast_run": "fast",
        "first": first,
        "best": best,
        "tests": seeds,
        "curve_eval": [500],
        "source_sha256": {},
        "recorded_utc": "2026-12-29T15:21:00Z",
    }
    for name in ("selection.json", "curve_stats.json", "training/fast/timing.json"):
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"{}")
        lock["source_sha256"][name] = hashlib.sha256(path.read_bytes()).hexdigest()
    (tmp_path / "selection_lock.json").write_text(json.dumps(lock), encoding="utf-8")
    args = tmp_path, curve, selection, confirmation, tests
    check_selection_lock(*args)
    confirmation["evaluation_seeds"].append(501)
    with pytest.raises(ValueError, match="seeds"):
        check_selection_lock(*args)
    confirmation["evaluation_seeds"].pop()
    best["sha256"] = "replacement"
    with pytest.raises(ValueError, match="best model"):
        check_selection_lock(*args)
    best["sha256"] = "best"
    (tmp_path / "curve_stats.json").write_bytes(b"[]")
    with pytest.raises(ValueError, match="development data"):
        check_selection_lock(*args)


def test_early_movie_always_uses_the_confirmation_curve():
    data = {"best": {"checkpoint": "b.pt"}, "first": {"checkpoint": "f.pt"}}
    with pytest.raises(ValueError, match="confirmed crossing"):
        early_filename(data)
    for point, name in (("c.pt", "confirmed"), ("f.pt", "first"), ("b.pt", "best")):
        data["confirmation"] = {"first": {"checkpoint": point}}
        assert early_filename(data) == "mimicnow_" + name + ".pt"


def test_check_both_recorded_actions_and_detect_changes(tmp_path):
    import hashlib

    import torch

    from tools.verify_mimicnow import verify_actions
    from wheel_legged_gym.mimicnow.policy import FORMAT, Policy
    from wheel_legged_gym.rsl_rl.modules.actor_critic_moe_cts import ActorCriticMoECTS

    config = {
        "obs_dim": 25,
        "history_dim": 125,
        "privileged_dim": 141,
        "action_dim": 6,
        "expert_num": 2,
        "teacher_hidden_dims": (16,),
        "student_hidden_dims": (16,),
        "actor_hidden_dims": (16,),
        "critic_hidden_dims": (16,),
    }
    old = ActorCriticMoECTS(**config)
    new = Policy(width=32)
    a, b, video = (tmp_path / name for name in ("old.pt", "new.pt", "pair.npz"))
    torch.save(
        {"format": "moectswheel-cts-v1", "model_cfg": config, "model_state_dict": old.state_dict()}, a
    )
    torch.save(
        {"format": FORMAT, "iteration": 3, "policy_config": {"width": 32}, "ema": new.state_dict()}, b
    )
    meta = {
        "sha256": [hashlib.sha256(p.read_bytes()).hexdigest() for p in (a, b)],
        "scenes": [{"length": 32}],
    }
    histories = torch.randn(32, 125)
    obs = histories[:, -25:]
    commands = obs[:, 6:9].numpy() / [2.0, 0.25, 5.0]
    with torch.inference_mode():
        rows = torch.stack(
            [torch.cat((obs, histories, m.eval()(obs, histories)), 1) for m in (old, new)]
        ).numpy()
    np.savez(video, info=json.dumps(meta), controls_0=rows, samples_0=np.stack((commands, commands)))
    assert max(verify_actions(video, a, b)) < 1.0e-5
    rows[0, 2, -1] += 0.35
    np.savez(video, info=json.dumps(meta), controls_0=rows, samples_0=np.stack((commands, commands)))
    with pytest.raises(AssertionError):
        verify_actions(video, a, b)


def test_audit_detects_changed_scores_and_policy_order():
    saved = [{"score": 0.42, "sha256": "a"}, {"score": 0.47, "sha256": "b"}]
    value = deepcopy(saved)
    value[0]["score"] += 1e-13
    verify_equal(value, saved)
    with pytest.raises(ValueError, match="Mismatch|mismatch"):
        verify_equal(value[::-1], saved)
    value[0]["score"] += 0.0001
    with pytest.raises(ValueError, match="score"):
        verify_equal(value, saved)


def test_recording_population_includes_failed_pairs_before_choosing():
    population = np.zeros((2, 10, 5, 10), np.float32)
    population[..., 8] = -1.0
    population[..., 3] = np.array([0.0, 0.1, 0.2, 0.3, 0.4])
    # Robot 3 resets at tick zero. Robot 4 tilts after one perfect tick.
    population[:, :, 3, 9] = 1.0
    population[:, :, 4, 3] = 0.0
    population[:, 1:, 4, 8] = 0.0
    scores = running_score(population)
    np.testing.assert_allclose(scores[:, -1, 4], 0.1)
    assert scores[:, -1, 3].sum() == 0.0
    ids = np.arange(100, 105)
    scene = {"n": 5, "index": 102, "uninterrupted": 4, "medians": np.median(scores[:, -1], axis=1)}
    check_population(population[:, :, 2], population, ids, scene)
    scene["index"] = 100
    with pytest.raises(ValueError, match="nearest"):
        check_population(population[:, :, 0], population, ids, scene)


def test_benchmark_prefix_and_holdouts(tmp_path):
    from tools.benchmark_mimicnow import DEV, SUITE, prefix

    trials = [s for _, seeds, _ in SUITE for s in seeds]
    assert len(set(trials)) == len(trials)
    assert set(trials).isdisjoint(DEV)
    entries = []
    for i in (20, 25, 40):
        file = tmp_path / f"policy_{i}.pt"
        entries.append({"iteration": i, "file": file.name, "sha256": timed_file(file, 10000 + i)})
    timing = tmp_path / "timing.json"
    clock = {"started": 10000, "config": {}, "checkpoints": entries}
    timing.write_text(json.dumps(clock))
    assert prefix(tmp_path, 25) == [tmp_path / "policy_20.pt", tmp_path / "policy_25.pt"]
    with pytest.raises(ValueError):
        prefix(tmp_path, 30)
    (tmp_path / "policy_40.pt").write_bytes(b"modified")
    with pytest.raises(ValueError, match="does not match"):
        prefix(tmp_path)
    clock["config"]["guide"] = "cts:any"
    timing.write_text(json.dumps(clock))
    with pytest.raises(ValueError, match="teacher"):
        prefix(tmp_path, 20)


def timed_file(path, instant):
    path.write_bytes(path.name.encode())
    os.utime(path, (instant, instant))
    return hashlib.sha256(path.read_bytes()).hexdigest()


def sample(tmp_path, seed, scores, rewards, *, mismatch=False):
    """Two levels per terrain family, two robots in each tile."""
    stem = f"paired_{seed}"
    path = tmp_path / f"{stem}.json"
    policies = ["cts:stock/model_15000.pt"] + [f"logs/fast/policy_{i}.pt" for i in range(1, len(scores))]
    offset = np.tile(np.array([-0.2, 0.2, 0.1, -0.1]), 2)
    tracking = np.array(scores)[:, None] + offset
    reward = np.array(rewards)[:, None] + offset
    np.savez_compressed(
        tmp_path / f"{stem}.npz",
        checkpoints=policies,
        family=np.repeat([0, 1], 4),
        level=np.tile([0, 0, 1, 1], 2),
        column=np.repeat([0, 1], 4),
        score=tracking,
        reward_per_s=reward,
        success=np.ones_like(reward),
        tracking=np.repeat(tracking[..., None], 3, axis=-1),
    )
    rows = []
    for i, policy in enumerate(policies):
        rows.append(
            {
                "checkpoint": policy,
                "iteration": i or 15000,
                "physical_steps": i * 100,
                "sha256": hashlib.sha256(policy.split("/")[-1].encode()).hexdigest(),
                "training_seconds": i * 2 if i else None,
                "commands": [[1, 0, 0.15]],
                "seed": seed,
                "trials": f"{stem}.npz",
                "steps": 12 if mismatch and i == 0 else 500,
                "overall": {"score": scores[i], "reward_per_s": rewards[i], "success": 1.0},
            }
        )
    path.write_text(json.dumps(rows))
    return path


def test_wide_curve_bootstrap_preserves_paired_differences(tmp_path):
    # Over forty checkpoints exercise wide products on the training server.
    # Each tile has a strong common effect, but all paired gains are constant.
    scores = np.linspace(0.4, 0.6, 141)
    path = sample(tmp_path, 405, scores, scores * 2)
    with np.load(path.with_suffix(".npz")) as data:
        fields = dict(data)
    shift = np.tile([-0.1, -0.1, 0.1, 0.1], 2)
    fields["score"] += shift
    fields["tracking"] += shift[:, None]
    fields["reward_per_s"] -= shift
    np.savez_compressed(path.with_suffix(".npz"), **fields)
    result = compare([path], draws=512)
    for value, row in zip(scores, result["controllers"]):
        delta = value - scores[0]
        np.testing.assert_allclose(row["score"]["paired_95"], delta, atol=1e-10)
        np.testing.assert_allclose(row["reward_per_s"]["paired_95"], 2 * delta, atol=1e-10)


def test_training_repeat_panel_preserves_missing_thresholds():
    from tools.repeats_mimicnow import METHODS, panel

    main = {k: {"training_seconds": 500} for k in METHODS}
    main["training_clock"] = ["r1"]
    rows = [
        {
            "seed": seed,
            "run": f"r{seed}",
            "criterion": k,
            "evaluated_to_s": 950,
            "saved_s": 400 + seed * 100,
            "confirmed_s": 450 + seed * 100,
        }
        for seed in [1, 2, 3]
        for k in METHODS
    ]
    assert panel(rows, main)["median"] == 600
    row = next(r for r in rows if r["seed"] == 3 and r["criterion"] == "first_sustained")
    del row["saved_s"], row["confirmed_s"]
    result = panel(rows, main)
    assert result["median"] is None and result["crossed"] == 2
    assert len(result["runs"]) == 3 and result["runs"][-1]["confirmed"] is None
    rows[0]["saved_s"] = 333
    with pytest.raises(ValueError, match="main curve"):
        panel(rows, main)


def test_confirm_same_weights_on_other_seeds():
    from tools.report_mimicnow import confirm

    data = {
        "protocol": {"steps": 500},
        "consecutive": 3,
        "training_clock": ["example"],
        "paired_trials": 1600,
        "controllers": [{"sha256": "A"}, {"sha256": "B", "training_seconds": 110}],
        "evaluation_seeds": [730],
        "first_sustained": None,
    }
    other = {**data, "evaluation_seeds": [1830]}
    assert confirm(data, other, [730])["first"] is None
    with pytest.raises(ValueError, match="fresh seeds"):
        confirm(data, other, [730, 1830])
    with pytest.raises(ValueError, match="checkpoints"):
        confirm(data, dict(other, controllers=other["controllers"][::-1]), [730])
    with pytest.raises(ValueError, match="protocol"):
        confirm(data, dict(other, protocol={"steps": 600}), [730])


def test_shared_confidence_band_covers_two_metrics_and_all_snapshots():
    from tools.compare_mimicnow import simultaneous_bounds

    rng = np.random.default_rng(15)
    differences = np.zeros((8, 2))
    differences[1:] = [0.01, 0.04]
    changes = rng.normal(size=(2500, 8, 2)) * [0.004, 0.012]
    changes[:, 0] = 0
    low, high, critical = simultaneous_bounds(differences, differences + changes)
    assert 2.6 < critical < 3.4
    np.testing.assert_array_equal(low[0], [0.0, 0.0])
    np.testing.assert_allclose((low + high) * 0.5, differences)
    joint = ((differences + changes >= low) & (differences + changes <= high)).all((1, 2))
    assert abs(joint.mean() - 0.95) < 0.002
    assert low[1, 0] < 0 < low[1, 1]


def test_joint_threshold_three_consecutive_and_block_intervals(tmp_path):
    paths = [
        sample(tmp_path, n, [0.5, 0.6, 0.4, 0.59, 0.6, 0.7], [1.0, 1.1, 1.2, 1.3, 1.4, 1.5])
        for n in (41, 87)
    ]
    result = compare(paths, draws=100)
    assert result["first_mean"]["iteration"] == 1
    assert result["first_sustained"]["training_seconds"] == 6
    assert result["first_sustained_interval"] == result["first_sustained"]
    entry = repeat_row(result, "first_sustained", 7, "sample")
    assert (entry["preceding_s"], entry["saved_s"], entry["confirmed_s"]) == (4, 6, 10)
    single = repeat_row(result, "first_mean", 7, "sample")
    assert (single["preceding_s"], single["saved_s"], single["confirmed_s"]) == (0, 2, 2)
    assert result["paired_trials"] == 16
    groups = result["controllers"][1]["terrain"]
    assert [g["paired_trials"] for g in groups.values()] == [8, 8]
    np.testing.assert_allclose(groups["terrain_0"]["score"]["paired_95"], [0.1, 0.1])
    assert groups["terrain_1"]["reward_per_s"]["mean"] == pytest.approx(1.1)
    np.testing.assert_allclose(result["controllers"][1]["speed_score"]["paired_95"], [0.1, 0.1])
    other = sample(tmp_path, 1, [0.5, 0.5, 0.7, 0.6], [1.0, 1.3, 1.0, 0.1])
    assert compare([other], draws=40)["first_mean"] is None
    assert "saved_s" not in repeat_row(compare([other], draws=40), "first_mean", 7, "sample")
    with pytest.raises(ValueError, match="Duplicate"):
        compare([other, other])
    with pytest.raises(ValueError, match="Mixed steps"):
        compare([sample(tmp_path, 2, [0.4, 0.6], [0.1, 0.3], mismatch=True)])


def test_repeat_original_uses_same_trials_and_all_new_snapshots(tmp_path):
    paths = []
    for n in (41, 87):
        path = sample(tmp_path, n, [0.6, 0.7, 0.65, 0.68, 0.75], [1.0, 1.2, 1.1, 1.25, 1.3])
        rows = json.loads(path.read_text())
        rows[1].update(checkpoint="cts:second/model_15000.pt", iteration=15000, training_seconds=None)
        path.write_text(json.dumps(rows))
        with np.load(path.with_suffix(".npz")) as trial:
            data = dict(trial)
        data["checkpoints"] = [r["checkpoint"] for r in rows]
        np.savez_compressed(path.with_suffix(".npz"), **data)
        paths.append(path)
    a, b = [compare(paths, draws=100, cts_reference=rows[i]["sha256"]) for i in (0, 1)]
    assert a["first_sustained"]["iteration"] == 2
    assert b["first_sustained"] is None
    assert b["first_mean"]["iteration"] == 4
    assert a["paired_trials"] == b["paired_trials"] == 16
    assert len(b["controllers"]) == 4
    assert b["controllers"][0]["sha256"] == b["cts_reference"]
    assert a["controllers"][2]["score"]["mean"] == b["controllers"][2]["score"]["mean"]
    with pytest.raises(ValueError, match="matching CTS"):
        compare(paths, draws=20, cts_reference=rows[-1]["sha256"])


def test_bootstrap_uses_exposure_for_rms_and_alive_errors(tmp_path):
    path = sample(tmp_path, 51, [0.4, 0.6], [1.0, 1.2])
    runs = json.loads(path.read_text())
    arrays = path.with_suffix(".npz")
    with np.load(arrays) as archive:
        fields = dict(archive)
    ticks = np.tile([500.0, 250.0], (2, 4))
    effort = np.tile([1.0, 4.0], (2, 4))
    fields.update(
        alive_ticks=ticks,
        torque_square_sum=effort**2 * ticks,
        delta_square_sum=4 * ticks,
        low_ticks=0.1 * ticks,
        absolute_error_sum=ticks[..., None] * [0.3, 0.4, 0.02],
    )
    for run in runs:
        run["overall"].update(
            alive_fraction=0.75,
            torque_rms_alive=np.sqrt(6.0),
            action_delta_rms_alive=2.0,
            low_fraction_alive=0.1,
            mae_alive=[0.3, 0.4, 0.02],
        )
    np.savez(arrays, **fields)
    path.write_text(json.dumps(runs))
    paired = compare([path], draws=100)
    row = paired["controllers"][1]
    assert row["torque_rms_alive"]["mean"] == pytest.approx(np.sqrt(6.0))
    assert row["torque_rms_alive"]["paired_95"] == [0.0, 0.0]
    assert row["height_mae_alive"]["mean"] == pytest.approx(0.02)
    fields["body_moments"] = np.stack((ticks * effort, ticks * effort**2, 9 * ticks), -1)
    for run in runs:
        run["overall"].update(
            mean_tilt_deg_alive=2.0, roll_pitch_rate_rms_alive=np.sqrt(6.0), vertical_speed_rms_alive=3.0
        )
    np.savez(arrays, **fields)
    path.write_text(json.dumps(runs))
    row = compare([path], draws=100)["controllers"][1]
    assert row["mean_tilt_deg_alive"]["mean"] == pytest.approx(2.0)
    assert row["roll_pitch_rate_rms_alive"]["mean"] == pytest.approx(np.sqrt(6.0))
    assert row["vertical_speed_rms_alive"]["mean"] == pytest.approx(3.0)
    assert not aggregate(np.zeros((2, 7)), 5, MOTION).any()


def test_recipe_excludes_machine_paths_and_preserves_zero():
    args = {
        "run_dir": "/another",
        "device": "cuda:3",
        "guide": None,
        "resume": None,
        "stop_after": None,
        "max_wall_seconds": 0,
        "smooth": True,
        "no_prior": False,
        "seed": 42,
        "wheel_feedback": "deploy",
    }
    assert recipe(args) == "--max-wall-seconds=0\n--smooth\n--seed=42\n--wheel-feedback=deploy\n"
    with pytest.raises(ValueError, match="unguided"):
        recipe({"guide": "legacy:file.pt"})


def test_matched_summary_rejects_different_first_inputs(tmp_path):
    path = sample(tmp_path, 6, [0.5, 0.52], [1.1, 1.2])
    runs = json.loads(path.read_text())
    for row in runs:
        row["matched_contact"] = True
    path.write_text(json.dumps(runs))
    archive = path.with_suffix(".npz")
    with np.load(archive) as f:
        fields = dict(f)
    fields.update(post_contact=np.zeros((8, 31)), first_obs=np.zeros((2, 8, 25)))
    np.savez(archive, **fields)
    assert compare([path], draws=5)["protocol"]["matched_contact"]
    fields["first_obs"][1, 0, 14] += 1.0
    np.savez(archive, **fields)
    with pytest.raises(AssertionError):
        compare([path], draws=5)


def test_file_clock_binds_to_content(tmp_path):
    log = tmp_path / "run.log"
    log.write_text("start=1700000000.500\nCTS iteration 1 | 33 steps/s\nCTS iteration 2 | 31 steps/s\n")
    expected = timed_file(tmp_path / "model_2.pt", 1700000010.5)
    base = original(tmp_path, log, 40, 2)
    assert base["total_s"] == 10.0 and base["total_physics"] == 160
    assert base["checkpoints"][-1]["sha256"] == expected
    (tmp_path / "args.json").write_text("{}")
    stats = []
    for idx in (1, 2, 3):
        timed_file(tmp_path / f"policy_{idx}.pt", 1700000000.625 + idx * 2)
        stats.append(
            {
                "iteration": idx,
                "elapsed": idx * 2.0,
                "physical_steps": idx * 100,
                "updates": idx,
                "real_sps": 50.0,
                "peak_gb": 1.0,
            }
        )
    timed_file(tmp_path / "final.pt", 1700000007.0)
    (tmp_path / "metrics.jsonl").write_text("\n".join(json.dumps(row) for row in stats))
    metrics = accelerated(tmp_path, log)
    assert metrics["total_s"] == 6.5
    assert accelerated(tmp_path)["total_s"] == 6.0
    timing = tmp_path / "wall.json"
    timing.write_text(json.dumps(metrics))
    paths = [sample(tmp_path, 17, [0.3, 0.4, 0.5, 0.6], [0.5, 0.6, 0.7, 0.8])]
    comparison = compare(paths, draws=50, timing=timing)
    assert comparison["first_sustained_interval"]["training_seconds"] == 2.125
    skipped = deepcopy(metrics)
    skipped["checkpoints"].insert(0, {"sha256": "omitted", "iteration": 0, "elapsed": 1.0})
    timing.write_text(json.dumps(skipped))
    incomplete = compare(paths, draws=50, timing=timing)
    assert incomplete["missing_iterations"] == [0]
    assert "first_sustained" not in incomplete
    metrics["checkpoints"][1]["sha256"] = "wrong"
    timing.write_text(json.dumps(metrics))
    with pytest.raises(ValueError, match="does not match"):
        compare(paths, timing=timing)


def test_refinement_wall_clock_includes_world_and_search(tmp_path):
    (tmp_path / "args.json").write_text("{}")
    log = tmp_path / "train.log"
    log.write_text("start=1700000000.000\n")
    stats = []
    for i in (1, 2):
        timed_file(tmp_path / f"policy_{i}.pt", 1700000000.0 + i * 3.0)
        stats.append(
            {
                "iteration": i,
                "elapsed": i * 3.0 - 0.1,
                "updates": i,
                "real_sps": 50.0,
                "peak_gb": 1.0,
                "physical_steps": 100 * i,
                "phase": "world",
            }
        )
    stats[-1].update(
        phase="refine",
        world_updates=1,
        world_iteration=1,
        world_physical_steps=100,
        refine_iteration=1,
        refine_physical_steps=100,
        refine_actor_steps=9,
    )
    timed_file(tmp_path / "final.pt", 1700000007.0)
    (tmp_path / "metrics.jsonl").write_text("\n".join(json.dumps(s) for s in stats))
    result = accelerated(tmp_path, log)
    left, right = result["checkpoints"]
    assert right["world_seconds"] == left["elapsed"] == 3.0
    assert right["refine_seconds"] == 3.0
    assert right["elapsed"] == 6.0
    assert result["optimizer_steps"] == 10 and result["total_physics"] == 200


def test_rank_only_fresh_ema_on_matched_development_sets(tmp_path):
    fixed = compare([sample(tmp_path, 77, [0.5, 0.8, 0.7], [1, 2.4, 2.1])], draws=5)
    for row in fixed["controllers"][1:]:
        row.update(guided=False, resumed=False, training_seed=1)
    fixed["protocol"].update(dt=0.01, origin_height=0.1, switch=0, course=False, cold_history=False)
    random, course = deepcopy(fixed), deepcopy(fixed)
    random["protocol"].update(steps=1000, switch=200, random_commands=True)
    course["protocol"]["course"] = True
    random["controllers"][1]["reward_per_s"]["mean"] = -0.6
    result = rank(fixed, random, course)
    assert result["ranking"][0]["iteration"] == 2
    assert result["ranking"][0]["weighted"] == pytest.approx(0.7)
    assert result["ranking"][1]["weighted"] == pytest.approx(0.65)
    random["evaluation_seeds"] = [20]
    with pytest.raises(ValueError, match="evaluation seeds"):
        rank(fixed, random, course)
    fixed["controllers"][1]["guided"] = True
    with pytest.raises(ValueError, match="unguided"):
        rank(fixed, random, course)


def test_cts_clock_checks_against_original_log(tmp_path):
    from tools.verify_mimicnow import check_baseline

    path = tmp_path / "baseline.log"
    log = "start=101\nCTS iteration 1 | 95 steps/s\nCTS iteration 2 | 105 steps/s\nelapsed=2 rc=0\n"
    path.write_text(log)
    c = {
        "started": 101,
        "total_s": 2.0,
        "envs": 5,
        "rollout": 20,
        "whole_sps": 100,
        "total_physics": 200,
        "median_sps": 100,
        "checkpoints": [{"iteration": 2, "elapsed": 2.0, "physical_steps": 200, "median_sps": 100}],
    }
    check_baseline(c, path)
    with pytest.raises(ValueError, match="step count"):
        check_baseline(dict(c, envs=10), path)
    path.write_text(log.replace("iteration 1", "iteration 2"))
    with pytest.raises(ValueError, match="duplicate"):
        check_baseline(c, path)
    path.write_text(log.replace("elapsed=2", "elapsed=0"))
    with pytest.raises(ValueError, match="final checkpoint"):
        check_baseline(c, path)


def test_movie_checks_source_and_raw_scores(tmp_path):
    motion = tmp_path / "capture.npz"
    meta = {"sha256": ["A", "B"], "hardware": "CPU", "dt": 0.01, "scenes": []}
    data = {"baseline": {"sha256": "A"}, "best": {"sha256": "B"}, "hardware": "CPU"}
    capture = {}
    for i, name in enumerate(("flat", "smooth_slope", "rough_slope", "stairs_down", "stairs_up")):
        steps = 560 if i else 900
        meta["scenes"].append({"length": steps, "name": name, "scores": [1, 1]})
        capture[f"poses_{i}"] = np.zeros((2, steps, 7, 7))
        samples = capture[f"samples_{i}"] = np.zeros((2, steps, 10))
        samples[..., 8] = -1.0
    np.savez(motion, info=json.dumps(meta), **capture)
    assert check_recording(motion, data) == meta["scenes"]
    with pytest.raises(ValueError, match="recording program"):
        check_recording(motion, data, stress=True)
    other = tmp_path / "stress.npz"
    np.savez(other, info=json.dumps({**meta, "stress": True}), **capture)
    assert check_recording(other, data, stress=True) == meta["scenes"]
    with pytest.raises(ValueError, match="recording program"):
        check_recording(other, data)
    first = check_recording(motion, data, include_telemetry=True)[0]["traces"]
    assert len(first[0]) == 3 and len(first[0][0]) == 900
    assert first[3][0][-1] == 0 and first[4][1][-1] == 1
    from tools.report_mimicnow import telemetry

    actual = capture["samples_0"].copy()
    actual[0, :, 2] = 0.15
    actual[1, :, 5] = 0.17
    actual[1, 4, 8] = -0.5
    series = telemetry(actual)
    assert series[2][0][30] == 15 and series[2][2][30] == 17
    assert series[3][1][4] == 60
    with pytest.raises(ValueError, match="different policy"):
        check_recording(motion, dict(data, best={"sha256": "C"}))
    capture["samples_1"][0, :, 3] = 0.5
    np.savez(motion, info=json.dumps(meta), **capture)
    with pytest.raises(AssertionError):
        check_recording(motion, data)
