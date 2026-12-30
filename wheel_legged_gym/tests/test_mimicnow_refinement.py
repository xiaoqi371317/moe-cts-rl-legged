"""Paired on-policy refinement. All tests can run without Isaac Gym."""

from copy import deepcopy
from types import SimpleNamespace

import pytest
import torch

from wheel_legged_gym.mimicnow.dynamics import CONTEXT, STATE, World, observe
from wheel_legged_gym.mimicnow.policy import FORMAT, ContactRecovery, Policy, Response
from wheel_legged_gym.mimicnow.refinement import (
    PhysicalRefinement,
    RefinementConfig,
    Rollout,
    advantages,
    cached_prediction,
    cached_raw,
    rollout_rewards,
)


def test_returns_distinguish_failure_timeout_and_bootstrap():
    rewards = torch.tensor([[1.0, 2.0], [2.0, 3.0], [4.0, 5.0]])
    value = torch.tensor([[1.0, 8.0], [2.0, 6.0], [3.0, 4.0]])
    done = torch.tensor([[False, False], [True, True], [False, False]])
    failed = done.clone()
    failed[1, 1] = False
    valid = torch.ones_like(done)
    valid[2, 0] = False
    last = torch.tensor([10.0, 12.0])
    target, adv = advantages(rewards, value, last, done, failed, valid, 0.5, 1.0)
    # At the timeout, use V=6 instead of the new episode's V=4.
    torch.testing.assert_close(target, torch.tensor([[2.0, 5.0], [2.0, 6.0], [9.0, 11.0]]))
    assert adv[2, 0].item() == 0
    torch.testing.assert_close(adv[valid].mean(), torch.tensor(0.0))
    torch.testing.assert_close(adv[valid].square().mean(), torch.tensor(1.0))


def test_paired_advantage_stops_at_first_divergence():
    r = torch.tensor([[4.0, 6.0], [1.0, 7.0], [8.0, 2.0]])
    v = torch.zeros_like(r)
    done = torch.tensor([[False, False], [False, True], [False, False]])
    valid = torch.ones_like(done)
    target, adv = advantages(r, v, v[0], done, done, valid, 0.0, 0.0, contrast=0.5)
    expected = torch.tensor([[1.0, 4.0], [-2.5, 6.5], [8.0, 2.0]])
    torch.testing.assert_close(target, r)
    torch.testing.assert_close(adv, (expected - expected.mean()) / expected.std(unbiased=False))
    _, masked = advantages(r, v, v[0], done, done, ~valid, 0.99, 0.96, contrast=1.0)
    assert masked.eq(0).all()


@pytest.mark.parametrize("augmented", [True, False])
@torch.no_grad()
def test_policy_cache_and_likelihood_after_shuffling(augmented):
    torch.manual_seed(47)
    pi = Policy(width=32, wheel_feedback=augmented)
    if augmented:
        pi.response = Response(0.55)
        pi.recovery = ContactRecovery()
        pi.recovery.gains.normal_()
        pi.recovery.threshold.zero_()
    h = torch.randn(11, 125)
    packed = cached_prediction(pi, h)
    torch.testing.assert_close(packed[:, -6:], pi(h[:, -25:], h))
    pi.net[-1].weight.normal_(std=0.15)
    ids = torch.tensor([8, 3, 7, 1])
    obs, pair, raw, free, old = packed[ids].split((25, 250, 6, 6, 6), 1)
    predicted = old + (cached_raw(pi, obs, pair) - raw) * free
    torch.testing.assert_close(predicted, pi(h[ids, -25:], h[ids]))
    if augmented:
        packed = cached_prediction(pi, h, tune_contact=True)
        pi.recovery.gains.add_(0.71)
        pi.recovery.gate[-1].bias.add_(0.92)
        obs, pair, raw, free, old = packed[ids].split((25, 250, 6, 6, 6), 1)
        predicted = old + (cached_raw(pi, obs, pair, tune_contact=True) - raw) * free
        torch.testing.assert_close(predicted, pi(h[ids, -25:], h[ids]))


@pytest.mark.parametrize("motion", [0.0, 1.0])
def test_reward_costs_and_failure(motion):
    a = torch.zeros(2, 4, 6)
    x = torch.zeros(2, 4, STATE)
    x[..., 5] = -1.0
    x[..., 19] = 0.75
    xi = torch.zeros(2, 4, CONTEXT)
    cmd = torch.zeros(2, 4, 3)
    cmd[..., 2] = 0.75
    h = torch.zeros(2, 4, 125)
    fail = torch.zeros(2, 4, dtype=torch.bool)
    fail[0, 1] = True
    after = x.clone()
    after[0, 2, 3] = 0.1
    after[0, 3, 16] = 0.5
    cfg = RefinementConfig(motion=motion)
    r, info = rollout_rewards(x, after, xi, cmd, h, a, a, fail, torch.tensor([4, 4, 1000]), cfg)
    torch.testing.assert_close(r[0, 0] - r[0, 1], torch.tensor(0.45))
    torch.testing.assert_close(r[0, 0] - r[0, 2], torch.tensor(0.025 * cfg.balance))
    assert r[0, 3] < r[0, 0]
    torch.testing.assert_close(info[1:3], torch.ones(2))
    assert info[6].item() == 0.125

    after[1, 1, 18] = 0.5
    after[1, 2, 10] = 0.3
    after[1, 3, 10] = 4.0  # Bound a single impact's contribution.
    p = (x, after, xi, cmd, h, a, a, fail, torch.tensor([4, 4, 1000]))
    regular, _ = rollout_rewards(*p, cfg)
    comfort = RefinementConfig(motion=motion, acceleration=1.55, vertical=0.5, level=0.22)
    smoother, _ = rollout_rewards(*p, comfort)
    diff = regular - smoother
    torch.testing.assert_close(diff[1], 0.025 * torch.tensor([0.0, 0.5 * 0.25, 0.67 * 0.09, 0.67]))
    torch.testing.assert_close(diff[0, 2], 0.025 * 0.22 * (1.0 - torch.tensor(-2.4).exp()))


def test_obstacle_cost_has_both_drive_signs_and_a_larger_excursion_penalty():
    s = torch.zeros(2, 4, STATE)
    s[..., 5] = -1
    after = s.clone()
    after[0, :, 16] = torch.tensor([-1.0, 1.0, 0.0, 0.0])
    after[1, :, 3] = torch.tensor([0.0, 0.1, 0.4, 0.0])
    command = torch.zeros(2, 4, 3)
    command[0, :, 0] = torch.tensor([2.0, -2.0, 2.0, -2.0])
    a = torch.zeros(2, 4, 6)
    failure = torch.zeros(2, 4, dtype=torch.bool)
    failure[1, 3] = True
    p = (
        s,
        after,
        torch.zeros(2, 4, CONTEXT),
        command,
        torch.zeros(2, 4, 125),
        a,
        a,
        failure,
        torch.tensor([4, 4, 1000]),
    )
    ref, _ = rollout_rewards(*p, RefinementConfig(travel=True))
    value, _ = rollout_rewards(*p, RefinementConfig(travel=True, obstacles=True))
    torch.testing.assert_close((ref - value)[0], 0.025 * 0.62 * torch.tensor([0.0, 0.0, 1.0, 1.0]))
    torch.testing.assert_close(
        (ref - value)[1], torch.tensor([0.0, 0.0, 0.025 * 1.35 * 4 * (0.16 - 0.02), 0.32])
    )


class TinySim:
    """One deterministic transition with a forced reset on robot zero."""

    def __init__(self, device, n=16):
        self.device = device
        self.n = n

        def zeros(*size):
            return torch.zeros(size, device=device)

        self.ids = torch.arange(n, device=device)
        self.env = SimpleNamespace(
            env_origins=zeros(n, 3), root_states=zeros(n, 13), dof_state=zeros(n, 6, 2)
        )
        self.level = self.ids * 0
        self.command = zeros(n, 3)
        self.command[:, 2] = 0.75
        self.qvel = zeros(n, 6)
        self.action_gain = zeros(n, 6) + 1.0
        self.noise = zeros(25) + 0.015
        self.precision = torch.tensor([4, 4, 1000], device=device)
        self.state = zeros(n, STATE)
        self.state[:, 5] = -1
        self.state[:, 19] = 0.75
        self.xi = zeros(n, CONTEXT)

    def standing_start(self, low):
        obs = observe(self.state, self.command, self.qvel)
        return self.state, self.xi, self.command, obs.repeat(1, 5)

    def _torques(self, t):
        return t

    def _place(self, *args):
        pass

    def place_standing(self, ids, low):
        pass

    def _physics(self, action):
        s = self.state.clone()
        s[:, :3] = 0.1 * action[:, :3]
        s[:, 10:16] = action * 0.25
        s[0, 5] = 1.0
        return s, self.xi


def test_batch_resets_stop_returns_until_next_segment():
    class Counting(TinySim):
        def __init__(self):
            super().__init__("cpu")
            self.events = []

        def place_standing(self, ids, low):
            self.events.append(ids.tolist())

    sim = Counting()
    bank = Rollout(
        sim,
        Policy(width=32),
        World(16),
        RefinementConfig(length=4, parallel_pairs=True, batch_resets=True),
        False,
    )
    bank.age.zero_()
    for _ in range(2):
        _, _, x, end, r, done, failed, valid, info = bank.collect(bank.std)
        assert done[:, 0].all() and valid[:, 0].tolist() == [True, False, False, False]
        assert not done[:, 8].any() and valid[:, 8].all()
        assert bank.age[0] == 0 and bank.neutral[0]
        assert info.isfinite().all() and r.isfinite().all()
        _, gae = advantages(r, x[..., 0], end[:, 0], done, failed, valid, 0.99, 0.96, 0.92)
        assert torch.all(gae[1:, 0] == 0)
    assert sim.events == [[0], [0]]
    assert bank.steps == 9


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA graphs need a GPU")
def test_control_graph_matches_eager_substeps_and_histories():
    class TickSim(TinySim):
        def __init__(self):
            super().__init__("cuda")
            self.env.sim = None
            self.env.gym = SimpleNamespace(refresh_actor_root_state_tensor=lambda _: None)
            self.signal = self.qvel.clone()

        def substep(self, torque):
            self.signal.mul_(0.7).add_(torque, alpha=0.3)

        def measure_joints(self):
            self.qvel.copy_(self.signal * 1.2)

        def measure_body(self):
            s = self.state.clone()
            s[:, :3] = 0.1 * self.qvel[:, :3]
            s[:, 10:16] = self.qvel * 0.25
            s[0, 5].fill_(1.0)
            return s, self.xi

        def _torques(self, t):
            return t - 0.07 * self.qvel

        def _physics(self, action):
            for _ in range(2):
                self.substep(self._torques(action))
                self.measure_joints()
            return self.measure_body()

    torch.manual_seed(1)
    actor = Policy(width=32, wheel_feedback=True).cuda()
    actor.recovery = ContactRecovery().cuda()
    world = World(16).cuda()
    cfg = RefinementConfig(length=5, parallel_pairs=True, batch_resets=True)
    eager = Rollout(TickSim(), actor, world, cfg, False)
    graph = Rollout(TickSim(), actor, world, cfg, True)
    eager.age.copy_(graph.age)
    for i in range(4):
        torch.manual_seed(447 + i)
        left = eager.collect(eager.std)
        torch.manual_seed(447 + i)
        right = graph.collect(graph.std)
        torch.testing.assert_close(left, right)
        torch.testing.assert_close(eager.h, graph.h)
        torch.testing.assert_close(eager.sim.qvel, graph.sim.qvel)
    assert graph.transition.graph is not None


def test_leg_noise_preserves_wheel_exploration():
    cfg = RefinementConfig(noise=1.3, leg_noise=2.0)
    rollout = Rollout(TinySim("cpu"), Policy(width=32), World(16), cfg, False)
    torch.testing.assert_close(rollout.std, torch.tensor([0.234, 0.299, 0.39] * 2))


def test_wider_wheel_response_retains_symmetry_and_roundtrips():
    base = Policy(width=32, wheel_feedback=True)
    with torch.no_grad():
        base.net[-1].weight.zero_()
        base.net[-1].bias.copy_(torch.tensor([100.0, -100.0, -100.0, -100.0, 100.0, 100.0]))
    anchor = {
        "format": FORMAT,
        "policy_config": {"width": 32, "wheel_feedback": True},
        "policy": base.state_dict(),
        "ema": base.state_dict(),
        "iteration": 1,
    }
    cfg = RefinementConfig(wheel_range=6.5, leg_range=3.0, drive_bias=0.1)
    sim = TinySim("cpu")
    stage = PhysicalRefinement(sim, World(8), anchor, cfg, False)
    from wheel_legged_gym.mimicnow.policy import from_checkpoint

    current, _ = from_checkpoint({**anchor, **stage.weights()})
    h = sim.command.new_zeros(6, 125)
    h[:, 6::25] = 3.0
    h[:, 8::25] = 0.75
    obs = h[:, -25:]
    actual = current(obs, h)
    torch.testing.assert_close(actual, stage.ema(obs, h))
    assert actual[:, 5].min() > 6
    assert actual.abs().max() <= current.bound
    assert base(obs, h).abs().max() <= 6
    v = current.mirror(h.view(6, 5, 25)).flatten(1)
    torch.testing.assert_close(current(v[:, -25:], v), -actual.index_select(1, current.swap))


def test_parallel_pairs_grouping_and_next_start():
    sim = TinySim("cpu", 24)
    cfg = RefinementConfig(length=4, parallel_pairs=True)
    bank = Rollout(sim, Policy(width=32), World(16), cfg, False)
    bank.h[:, -19] = sim.ids * 0.01
    bank.cmd[:, 0] = sim.ids * 0.01
    for _ in range(3):
        command = bank.h[1::2, -19:-16].clone()
        cached, z, x, end, r, done, failed, ok, stats = bank.collect(bank.std)
        torch.testing.assert_close(z[:, :12], -z[:, 12:])
        torch.testing.assert_close(cached[0, :12], cached[0, 12:])
        torch.testing.assert_close(cached[0, :12, 6:9], command)
        assert end.shape == (24, x.size(-1))
        assert failed[0, 0] and not failed[0, 12]
        assert done[0, 0] and not ok[1, 0] and ok[1, 12]
        assert stats.isfinite().all() and r.isfinite().all()
    assert bank.steps == 1 + 3 * cfg.length
    with pytest.raises(ValueError, match="even"):
        Rollout(TinySim("cpu", 23), Policy(32), World(16), cfg, False)


@pytest.mark.parametrize("device", ["cpu"] + (["cuda"] if torch.cuda.is_available() else []))
@pytest.mark.parametrize("parallel,tune", [(False, False), (True, False), (True, True)])
def test_physical_refinement_training_and_resume(device, parallel, tune):
    torch.manual_seed(47)
    sim = TinySim(device)
    actor = Policy(width=32, wheel_feedback=True)
    weights = actor.state_dict()
    initial = {
        "policy": weights,
        "ema": weights,
        "contact": ContactRecovery().state_dict(),
        "response": Response().state_dict(),
        "format": FORMAT,
        "policy_config": {"width": 32, "wheel_feedback": True},
        "iteration": 100,
    }
    world = World(16).to(device)
    cfg = RefinementConfig(
        length=4, warmup=1, minibatches=2, epochs=2, parallel_pairs=parallel, tune_contact=tune
    )
    if tune:
        with pytest.raises(ValueError, match="calibrated"):
            PhysicalRefinement(sim, world, {k: v for k, v in initial.items() if k != "contact"}, cfg, True)
    stage = PhysicalRefinement(sim, world, initial, cfg, True)
    for i in range(1, 9):
        stats = stage.update(i / 10.0)
        assert stats.isfinite().all()
        if i == 1:
            torch.testing.assert_close(stage.actor.net[0].weight, stage.reference.net[0].weight)
    assert stage.bank.steps == 1 + 8 * (1 if parallel else 2) * cfg.length
    assert (stage.ema.net[0].weight - stage.reference.net[0].weight).abs().max() > 1e-6
    if tune:
        assert stage.ema.recovery.gains.abs().max() > 1e-6
        assert not torch.equal(stage.actor.recovery.gains, stage.ema.recovery.gains)
        assert not stage.reference.recovery.gains.any()
        assert (
            stage.actor.recovery.gate[0].weight - stage.reference.recovery.gate[0].weight
        ).abs().max() > 1e-7
    initial.update(**stage.weights(), refinement=deepcopy(stage.state()))
    other = PhysicalRefinement(sim, world, initial, cfg, True)
    other.restore(initial)
    assert other.iteration == 8
    assert other.lr == stage.lr
    for model in ("actor", "ema", "reference", "value"):
        torch.testing.assert_close(getattr(other, model).state_dict(), getattr(stage, model).state_dict())
    assert other.update(0.9).isfinite().all()
    initial["refinement"]["config"]["noise"] = 0.4
    with pytest.raises(ValueError, match="same physics"):
        other.restore(initial)
