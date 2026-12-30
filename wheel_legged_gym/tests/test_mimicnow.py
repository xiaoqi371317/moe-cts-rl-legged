"""Small simulator-independent tests. Run from the project root with pytest."""

from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from wheel_legged_gym.mimicnow.curriculum import Curriculum
from wheel_legged_gym.mimicnow.dynamics import (
    CONTEXT,
    STATE,
    TwinValue,
    World,
    objective,
    observe,
    reference_pose,
    smooth_tracking,
    stance,
    tracking_error,
    wheel_centers,
)
from wheel_legged_gym.mimicnow.guide import CTSGuide
from wheel_legged_gym.mimicnow.learner import Config, Learner, lambda_returns
from wheel_legged_gym.mimicnow.policy import (
    ContactRecovery,
    Policy,
    from_checkpoint,
    load_policy,
)
from wheel_legged_gym.mimicnow.replay import Replay
from wheel_legged_gym.mimicnow.response import Response, estimate_response, fit_response


@pytest.fixture(autouse=True)
def seeded():
    torch.manual_seed(123)


def upright(n, device="cpu"):
    x = torch.zeros(n, STATE, device=device)
    x[:, 5], x[:, 19] = -1.0, 0.75
    return x


def test_physical_command_and_layout():
    s = upright(7)
    s[:, 2] = 0.3
    s[:, 16] = -0.8
    s[:, 10:16] = torch.arange(6) + 1.0
    u = torch.randn(7, 6)
    cmd = torch.tensor([[1.6, 0.3, 0.75]]).repeat(7, 1)
    obs = observe(s, cmd, u)
    torch.testing.assert_close(tracking_error(s, cmd), torch.zeros(7, 3))
    torch.testing.assert_close(obs[:, :6], s[:, :6])
    torch.testing.assert_close(obs[:, 6:9], cmd)
    torch.testing.assert_close(obs[:, 9:19], s[:, 6:16])
    torch.testing.assert_close(obs[:, -6:], u)
    nominal = Policy().nominal(obs)
    assert nominal[0, 2] < 0 < nominal[0, 5]


@pytest.mark.parametrize("calibrated", [False, True])
def test_equivariance(calibrated):
    pi = Policy(width=32, wheel_feedback=calibrated)
    if calibrated:
        pi.recovery = ContactRecovery()
        pi.recovery.gains.normal_()
        cmd = torch.rand(100, 3) * 2 - 1
        pi.response = Response(0.85)
        pi.response.weight.copy_(fit_response(cmd, cmd * 0.9))
    with torch.no_grad():
        pi.net[-1].weight.normal_()
    frames = torch.randn(11, 5, 25)
    mirrored = pi.mirror(frames)
    torch.testing.assert_close(pi.mirror(mirrored), frames)
    torch.testing.assert_close(mirrored[..., 1], frames[..., 1])
    torch.testing.assert_close(mirrored[..., 7], -frames[..., 7])
    torch.testing.assert_close(mirrored[..., 15], -frames[..., 18])
    direct = pi(frames[:, -1], frames.flatten(1))
    opposite = pi(mirrored[:, -1], mirrored.flatten(1))
    torch.testing.assert_close(opposite, -direct[:, [3, 4, 5, 0, 1, 2]])


@pytest.mark.parametrize("mode", ["off", "train", "deploy"])
def test_wheel_feedback_respects_command_units_and_mode(mode):
    cfg = Config(width=32, world_width=48, wheel_feedback=mode)
    learner = Learner(cfg, "cpu", torch.zeros(25))
    assert learner.policy.wheel_feedback == (mode == "train")
    pi, _ = from_checkpoint(learner.checkpoint(3, full=False))
    assert pi.wheel_feedback == (mode != "off")
    history = torch.zeros(2, 5, 25)
    history[:, :, 5], history[:, :, 8] = -1.0, 0.75
    history[1, -1, 6:8] = torch.tensor([2.0, 0.25])
    history[1, -1, 2] = 0.125
    obs = history[:, -1]
    corrected = pi(obs, history.flatten(1))
    pi.wheel_feedback = False
    delta = corrected - pi(obs, history.flatten(1))
    expected = torch.zeros(2, 6)
    if mode != "off":
        expected[1, 2] = 1.6 - 0.4 * 0.75
        expected[1, 5] = -1.6 - 0.4 * 0.75
    torch.testing.assert_close(delta, expected)


def test_rolling_reference():
    cmd = torch.tensor([[1.0, 0.25, 0.5], [2.0, 0.0, 0.75], [-1.0, -0.25, 1.0]])
    pos, vel = reference_pose(cmd)
    s = upright(3)
    s[:, 6:10] = pos[:, [0, 1, 3, 4]] - torch.tensor([0.2, 0.4, -0.2, -0.4])
    x, h = stance(s, torch.zeros(3, CONTEXT))
    torch.testing.assert_close(x, torch.zeros_like(x))
    torch.testing.assert_close(h, cmd[:, 2:3].expand(-1, 2) * 0.2)
    torch.testing.assert_close((vel[:, 2] - vel[:, 5]) * 0.03, -0.5 * cmd[:, 0])
    torch.testing.assert_close(-(vel[:, 2] + vel[:, 5]) * (0.03 / 0.223), 4.0 * cmd[:, 1])


def test_guide_flips_only_longitudinal_command():
    class Echo(torch.nn.Module):
        def forward(self, obs, hist):
            return torch.cat((obs, hist), 1)

    hist = torch.randn(3, 5, 25)
    obs = hist[:, -1].clone()
    direct = CTSGuide(Echo(), False)
    legacy = CTSGuide(Echo(), True)
    expected = torch.cat((obs[:, None], hist), 1)
    torch.testing.assert_close(direct(obs, hist.flatten(1)), expected.flatten(1))
    expected[..., 6].neg_()
    torch.testing.assert_close(legacy(obs, hist.flatten(1)), expected.flatten(1))


def test_world_kinematics_and_barrier():
    s = upright(3)
    xi = torch.zeros(3, CONTEXT)
    u = torch.zeros(3, 6)
    world = World(width=32)
    torch.testing.assert_close(world(s, xi, u), s)
    centers = wheel_centers(s, xi)
    torch.testing.assert_close(centers[:, :2], torch.full((3, 2), 0.0538), atol=0.001, rtol=0.0)
    torch.testing.assert_close(centers[:, 2:], torch.full((3, 2), -0.1191), atol=0.001, rtol=0.0)
    s[1, 7] = 0.71
    s[2, 19] = 0.25
    _, survival, cost = objective(s, torch.zeros(3, 3), u, u, xi)
    assert cost[1] > cost[0] == 0 and cost[2] > 0 and survival[2] < survival[0]
    # Vertical velocity integrates height; world state never passes privileged
    # x velocity or height into the deployable policy.
    s[0, 18] = 1.0
    assert world(s, xi, u)[0, 19].item() == pytest.approx(0.8)


def test_replay_wrap_and_real_terminal_target():
    data = Replay(4, 1, "cpu")
    z = torch.zeros
    with pytest.raises(ValueError):
        data.windows(1, 2)
    for i in range(7):
        data.add(
            z(1, 20) + i,
            z(1, CONTEXT),
            z(1, 6),
            z(1, 20) + i + 0.5,
            torch.tensor([i == 4]),
            z(1, 125) + i,
            torch.tensor([0]),
        )
    s, _, _, y, keep = data.windows(1, 4)
    assert s[0, 0] == 3
    assert y[:, 0, 0].tolist() == [3.5, 4.5, 5.5, 6.5]
    assert keep[:, 0].tolist() == [1.0, 1.0, 0.0, 0.0]
    s, _, h = data.starts(20, torch.ones(1))
    torch.testing.assert_close(s[:, 0], h[:, 0])


def test_archive_retains_chronological_chunks_and_full_history():
    with pytest.raises(ValueError):
        Replay(10, 3, "cpu", startup_share=0.3, archive_share=0.8)
    ring = Replay(10, 3, "cpu", archive_share=1.0, chunk_steps=4)
    for tick in range(1250):
        x = tick + 10000 * torch.arange(3)[:, None]
        ring.add(
            x.expand(-1, 20),
            x.expand(-1, CONTEXT),
            x.expand(-1, 6),
            (x + 1).expand(-1, 20),
            x[:, 0] % 5 == 4,
            x.expand(-1, 125),
            torch.zeros(3, dtype=torch.long),
        )
        if tick in {3, 9, 10, 32, 100, 1050}:
            slots = [slot for q in ring.archive.queues for slot in q]
            assert sorted(slots) == list(range(ring.archive.used))
            ring.windows(15, 3)
    assert ring.archive.used == 24
    series = ring.s[10:, 0, 0].view(-1, 4)
    torch.testing.assert_close(series, series[:, :1] + torch.arange(4))
    assert series.min() < 900 and len(series.unique()) == series.numel()
    s, xi, u, y, mask = ring.windows(256, 4)
    torch.testing.assert_close(s[:, 0], u[0, :, 0])
    torch.testing.assert_close(xi[..., 0], u[..., 0])
    torch.testing.assert_close(y[..., 0], u[..., 0] + 1)
    torch.testing.assert_close(mask[1:], (u[:-1, :, 0] % 5 != 4).float().cumprod(0))
    s, xi, hist = ring.starts(128, torch.ones(1))
    torch.testing.assert_close(s[:, 0], hist[:, 0])
    torch.testing.assert_close(s[:, 0], xi[:, 0])
    assert (s[:, 0] % 10000).max() < 1240


def test_lambda_targets_end_at_terminal():
    r = torch.tensor([[1.0], [2.0], [3.0]])
    c = torch.tensor([[1.0], [0.0], [1.0]])
    v = torch.tensor([[6.0], [10.0], [4.0]])
    assert lambda_returns(r, c, v, 0.5, 1.0).flatten().tolist() == [2.0, 2.0, 5.0]
    assert lambda_returns(r, c, v, 0.5, 0.0).flatten().tolist() == [4.0, 2.0, 5.0]


def test_contact_calibration_separates_replay_and_is_saved():
    learner, replay = training_batch("cpu", False)
    replay.finish_trials()
    assert replay.done[-1].all() and not replay.done[:-1].any()
    recovery = ContactRecovery()
    recovery.gains.normal_()
    frames = torch.randn(9, 5, 25)
    obs, hist = frames[:, -1].clone(), frames.flatten(1)
    obs[:, 6] += 1.0
    state = learner.checkpoint(80, full=False)
    state["contact"] = recovery.state_dict()
    deployed, _ = from_checkpoint(state)
    base = learner.ema(obs, hist)
    action = deployed(obs, hist)
    expected = recovery(obs, base, learner.ema.paired(obs, hist))
    torch.testing.assert_close(expected, action)
    assert not torch.equal(base, action)
    activation = torch.tensor([0.0, 1.0]).expand(9, -1)
    mixed = recovery.blend(obs, base, activation, recovery.gains)
    torch.testing.assert_close(mixed[:, :3], base[:, :3])
    torch.testing.assert_close(mixed[:, 3:], recovery.feedback(obs, recovery.gains)[:, 3:])
    assert learner.ema.recovery is None


def test_response_fit_uses_only_contiguous_quiet_data():
    n, length = 128, 84
    replay = Replay(length, n, "cpu")
    explore = torch.zeros(n, 1)
    explore[:16] = 1.0
    cmd = torch.rand(n, 3) * torch.tensor([8.0, 1.0, 0.5]) - torch.tensor([4.0, 0.5, -0.5])
    s = upright(n)
    s[:, 16] = -0.5 * cmd[:, 0]
    s[:, 2] = cmd[:, 1] * 1.05
    s[:, 19] = cmd[:, 2] - 0.03
    z = torch.zeros(n, 6)
    for i in range(length + 5):
        done = torch.zeros(n, dtype=torch.bool)
        if i == 7:
            done[16:32] = True
        replay.add(
            s,
            torch.zeros(n, CONTEXT),
            z,
            s,
            done,
            observe(s, cmd, z).repeat(1, 5),
            torch.zeros(n, dtype=torch.long),
        )
    rng = torch.random.get_rng_state()
    data, count = estimate_response(replay, explore, 1.0)
    assert count == n - 32
    torch.testing.assert_close(torch.random.get_rng_state(), rng)
    response = Response()
    response.load_state_dict(data)
    corrected = response(cmd)
    torch.testing.assert_close(corrected[:, 1], cmd[:, 1] / 1.05, atol=0.002, rtol=0.0)
    torch.testing.assert_close(corrected[:, 2], cmd[:, 2] + 0.03, atol=0.002, rtol=0.0)
    torch.testing.assert_close(response(torch.zeros_like(cmd))[:, 1], torch.zeros(n))
    replay.finish_trials()
    assert estimate_response(replay, explore, 1.0) == (None, 0)


def test_startup_sampling_excludes_neutral_and_expired_rows():
    replay = Replay(6, 1, "cpu", startup_share=1.0)

    def append(i):
        replay.add(
            torch.full((1, STATE), float(i)),
            torch.zeros(1, CONTEXT),
            torch.zeros(1, 6),
            torch.full((1, STATE), i + 0.5),
            torch.tensor([i == 2]),
            torch.full((1, 125), float(i)),
            torch.zeros(1, dtype=torch.long),
            neutral=torch.tensor([i == 0]),
        )

    for tick in range(6):
        append(tick)
    s, _, hist = replay.starts(64, torch.ones(1))
    assert set(s[:, 0].tolist()) == {1.0, 2.0}
    torch.testing.assert_close(s[:, 0], hist[:, 0])
    states, _, _, _, mask = replay.windows(64, 3)
    assert (mask.sum(0) == 3 - states[:, 0]).all()
    for tick in range(6, 10):
        append(tick)
    states, _, _, y, mask = replay.windows(64, 3)
    assert set(states[:, 0].tolist()) == {4.0, 5.0, 6.0, 7.0}
    assert mask.all()
    torch.testing.assert_close(y[-1, :, 0], states[:, 0] + 2.5)


def test_contact_cost_only_changes_actor_target():
    x = upright(2)
    x[:, 19] = torch.tensor([0.5, 1.0])
    x.requires_grad_()
    u, c, xi = torch.zeros(2, 6), torch.zeros(2, 3), torch.zeros(2, CONTEXT)
    r, keep, cost = objective(x, c, u, u, xi)
    r2, keep2, extra = objective(x, c, u, u, xi, 1.5)
    torch.testing.assert_close(r, r2)
    torch.testing.assert_close(keep, keep2)
    assert extra[0] > cost[0] and extra[1] == cost[1]
    extra.sum().backward()
    assert x.grad[0, 19] < 0 and torch.isfinite(x.grad).all()


def test_curriculum_cells_and_evidence():
    cur = Curriculum(5, 10, "cpu")
    family = torch.arange(5).repeat_interleave(200)
    cells, commands = cur.sample(family)
    torch.testing.assert_close(cur.family[cells], family)
    assert cur.level[cells].max() <= 1
    assert (commands[:, 0].abs() <= 4.0).all() and (commands[:, 1].abs() <= 0.5).all()
    assert ((commands[:, 2] >= 0.5) & (commands[:, 2] <= 1.0)).all()
    cur.record(cells[:8], torch.arange(8) % 2 == 0)
    assert cur.wins.sum() == cur.fails.sum() == 4
    cur.refresh(1.0)
    level = torch.arange(len(family)) % 10
    cells, _ = cur.sample(family, level)
    torch.testing.assert_close(cur.level[cells], level)
    torch.testing.assert_close(cur.family[cells], family)
    # An imagined screen may nominate difficulty, never insert success/failure counts.
    before = cur.fails.clone(), cur.wins.clone()
    sim = SimpleNamespace(
        family=family,
        level=level,
        state=upright(len(level)),
        context=torch.zeros(len(level), CONTEXT),
        history=torch.zeros(len(level), 125),
    )
    coverage, _ = cur.screen(Policy(32), World(32), sim, 2)
    assert coverage == 1.0 and cur.recent.max() == 3.0
    torch.testing.assert_close(cur.fails, before[0])
    torch.testing.assert_close(cur.wins, before[1])


@pytest.mark.parametrize("horizon", [1, 8])
def test_smooth_tracking_is_differentiable_and_batch_independent(horizon):
    states = upright(3).repeat(horizon + 1, 1, 1).requires_grad_(True)
    cmd = torch.tensor([0.0, 0.0, 0.75]).expand(horizon + 1, 3, 3)
    actions = torch.zeros(horizon + 1, 3, 6)
    actions[1::2, 1] = 1.0
    actions.requires_grad_(True)
    result = smooth_tracking(torch.ones(horizon, 3), states, cmd, actions)
    assert result.shape == (horizon, 3)
    torch.testing.assert_close(result[:, 0], result[:, 2])
    assert (result[:, 1] < result[:, 0]).all()
    result.sum().backward()
    assert torch.isfinite(states.grad).all() and torch.isfinite(actions.grad).all()
    assert actions.grad[:, 1].abs().sum() > 0.0


def test_smooth_critic_regularizes_both_heads_independently():
    twin = TwinValue()
    twin.a = torch.nn.Linear(2, 1, bias=False)
    twin.b = torch.nn.Linear(2, 1, bias=False)
    with torch.no_grad():
        twin.a.weight.copy_(torch.tensor([[3.0, 4.0]]))
        twin.b.weight.copy_(-twin.a.weight)
    x = torch.zeros(4, 3, 2, requires_grad=True)
    targets = torch.zeros(4, 3)
    assert twin.loss(x, targets, False).item() == 0.0
    loss = twin.loss(x, targets, True)
    torch.testing.assert_close(loss, torch.tensor(0.025))
    loss.backward()
    assert x.grad is None
    for head in (twin.a, twin.b):
        torch.testing.assert_close(head.weight.grad, 0.001 * head.weight)


def training_batch(device, graphs, auxiliary=False):
    cfg = Config(
        width=32,
        world_width=48,
        model_batch=16,
        policy_batch=16,
        window=3,
        horizon=5,
        graphs=graphs,
        balanced=auxiliary,
        wheel_feedback="train" if auxiliary else "off",
        wheel_range=6.5 if auxiliary else 2.5,
        leg_range=3.0 if auxiliary else 2.5,
        smooth_critic=auxiliary,
        state_loss_weight=0.18 if auxiliary else 0.0,
    )
    n = 16
    learner = Learner(cfg, device, torch.zeros(25, device=device))
    replay = Replay(6, n, device)
    s = upright(n, device)
    cmd = torch.tensor([[1.0, 0.1, 0.75]], device=device).repeat(n, 1)
    for _ in range(6):
        u = torch.randn(n, 6, device=device) * 0.1
        nxt = s + torch.randn_like(s) * 0.01
        replay.add(
            s,
            torch.zeros(n, CONTEXT, device=device),
            u,
            nxt,
            torch.zeros(n, device=device, dtype=torch.bool),
            observe(s, cmd, u).repeat(1, 5),
            torch.zeros(n, device=device, dtype=torch.long),
        )
        s = nxt
    return learner, replay


@pytest.mark.parametrize("auxiliary", [False, True])
def test_update_isolation_and_checkpoint(tmp_path, auxiliary):
    learner, replay = training_batch("cpu", False, auxiliary)
    before = {k: next(m.parameters()).clone() for k, m in learner.modules.items()}
    learner.schedule(0.2, 10)
    assert torch.isfinite(learner.train_world(replay)).all()
    world = [p.clone() for p in learner.world.parameters()]
    old_head = learner.policy.net[-1].weight.clone()
    assert torch.isfinite(learner.train_policy(replay, torch.ones(1))).all()
    assert not torch.equal(old_head, learner.policy.net[-1].weight)
    assert not torch.equal(before["value"], next(learner.value.parameters()))
    assert all(p.grad.stride() == p.stride() for p in learner.value.parameters())
    if auxiliary:
        assert not torch.equal(before["observer"], learner.observer.weight)
        assert "observer" not in learner.checkpoint(77, full=False)
    for p, original in zip(learner.world.parameters(), world):
        torch.testing.assert_close(p, original)
    checkpoint = tmp_path / "latest.pt"
    torch.save(learner.checkpoint(77), checkpoint)
    restored = Learner(learner.cfg, "cpu", learner.noise)
    restored.restore(torch.load(checkpoint, weights_only=True))
    pi, it = load_policy(checkpoint)
    assert it == 77 and all(o.state for o in restored.optimizers.values())
    x = torch.randn(7, 125)
    torch.testing.assert_close(pi(x[:, -25:], x), learner.ema(x[:, -25:], x))
    assert torch.isfinite(restored.train_policy(replay, torch.ones(1))).all()
    with pytest.raises(ValueError):
        restored.restore(learner.checkpoint(77, full=False))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("auxiliary", [False, True])
def test_graph_updates_match_eager(auxiliary):
    with torch.cuda.stream(torch.cuda.Stream()):
        eager, replay = training_batch("cuda", False, auxiliary)
        graph, _ = training_batch("cuda", True, auxiliary)
        for k in eager.modules:
            graph.modules[k].load_state_dict(eager.modules[k].state_dict())
        for i in range(7):
            model_batch = replay.windows(16, 3)
            actor_batch = replay.starts(16, torch.ones(1, device="cuda"))
            for learner in (graph, eager):
                learner.schedule(i / 10.0, i)
                learner.model_update(*model_batch)
                learner.policy_update(*actor_batch)
            for name in eager.modules:
                for a, b in zip(eager.modules[name].parameters(), graph.modules[name].parameters()):
                    torch.testing.assert_close(a, b, atol=2e-5, rtol=2e-4)
        for opt in graph.optimizers.values():
            assert next(iter(opt.state.values()))["step"].item() == 7


@pytest.mark.parametrize("calibrated", [False, True])
def test_dynamic_onnx(tmp_path: Path, calibrated):
    import hashlib
    import json

    import numpy as np

    pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    from wheel_legged_gym.scripts.export_mimicnow_onnx import export, recording_controls

    learner, _ = training_batch("cpu", False)
    checkpoint = tmp_path / "policy.pt"
    state = learner.checkpoint(1, full=False)
    if calibrated:
        recovery = ContactRecovery()
        recovery.gains.normal_()
        state["contact"] = recovery.state_dict()
        response = Response(0.9)
        response.weight.normal_(std=0.035)
        state["response"] = response.state_dict()
        state["policy_config"].update(wheel_feedback=True, wheel_range=6.5, leg_range=3.0)
    torch.save(state, checkpoint)
    path = tmp_path / "record.npz"
    digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    actor, _ = load_policy(checkpoint)
    history = torch.randn(9, 125) * 0.15
    obs = history[:, -25:]
    with torch.no_grad():
        x = torch.cat((obs, history, actor(obs, history)), 1).numpy()
    info = {"sha256": ["stock", digest], "scenes": [{"length": 6}, {"length": 3}]}
    packed = np.stack([np.zeros_like(x), x])
    np.savez_compressed(path, info=json.dumps(info), controls_0=packed[:, :6], controls_1=packed[:, 6:])
    np.testing.assert_array_equal(recording_controls(path, digest), x)
    with pytest.raises(ValueError, match="checkpoint"):
        recording_controls(path, "wrong")
    export(checkpoint, tmp_path / "test.onnx", verify=True, recording=path)
