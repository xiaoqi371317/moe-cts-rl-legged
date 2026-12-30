"""Train a 0bug policy from scratch with model-based gradients on a single GPU."""

import time

START = time.perf_counter()

import argparse
import json
import math
import os
from pathlib import Path

import isaacgym  # noqa: F401  # Preview 4 must initialize before torch.
import torch

from wheel_legged_gym.mimicnow.contact import calibrate
from wheel_legged_gym.mimicnow.dynamics import World
from wheel_legged_gym.mimicnow.env import make_env
from wheel_legged_gym.mimicnow.guide import load_guide
from wheel_legged_gym.mimicnow.learner import Config, Learner
from wheel_legged_gym.mimicnow.refinement import PhysicalRefinement, RefinementConfig
from wheel_legged_gym.mimicnow.replay import Replay
from wheel_legged_gym.mimicnow.response import estimate_response
from wheel_legged_gym.mimicnow.sim import Collector


def parse_args():
    p = argparse.ArgumentParser(
        description=__doc__,
        fromfile_prefix_chars="@",
        epilog="Read a saved training recipe with @recipe.txt before your --run-dir and any overrides.",
    )
    p.add_argument("--run-dir", type=Path, required=True)
    p.add_argument("--resume", type=Path)
    p.add_argument("--guide", help="Optional CTS transfer. Specify legacy:model_50000.pt or cts:path")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--device", default="cuda:0")
    p.add_argument(
        "--full-asset", action="store_true", help="Also load the visual meshes in headless training"
    )
    p.add_argument("--num-envs", type=int, default=4096)
    p.add_argument(
        "--max-wall-seconds", type=float, default=900.0, help="Includes startup. 0 for iterations only"
    )
    p.add_argument(
        "--iterations", type=int, default=100000, help="World-model iterations in this invocation"
    )
    p.add_argument(
        "--stop-after", type=int, help="Cap the world stage at N iterations without rescaling its schedule"
    )
    p.add_argument("--collect", type=int, default=3, help="Real vector steps per learner iteration")
    p.add_argument("--capacity", type=int, default=512, help="Replay capacity in vector steps")
    p.add_argument(
        "--archive-share", type=float, default=0.0, help="Fraction drawn from older replay chunks"
    )
    p.add_argument("--warmup", type=int, default=100, help="World-only iterations on a fresh run")
    p.add_argument("--model-updates", type=int, default=3)
    p.add_argument("--horizon", type=int, default=Config.horizon)
    p.add_argument("--window", type=int, default=Config.window)
    p.add_argument("--model-batch", type=int, default=Config.model_batch)
    p.add_argument("--policy-batch", type=int, default=Config.policy_batch)
    p.add_argument("--world-width", type=int, default=Config.world_width)
    p.add_argument("--width", type=int, default=Config.width)
    p.add_argument(
        "--wheel-range",
        type=float,
        default=Config.wheel_range,
        help="Wheel residual bound for imagined training and real collection",
    )
    p.add_argument("--leg-range", type=float, default=Config.leg_range)
    p.add_argument("--policy-lr", type=float, default=Config.policy_lr)
    p.add_argument("--world-lr", type=float, default=Config.world_lr)
    p.add_argument("--amp", action="store_true", help="BF16 neural networks, FP32 physics and integration")
    p.add_argument("--no-graphs", action="store_true")
    p.add_argument("--no-prior", action="store_true")
    p.add_argument(
        "--wheel-feedback",
        choices=("off", "train", "deploy"),
        default="off",
        help="Bounded yaw feedback and a short speed-step correction, on throughout or only during deployment",
    )
    objective = p.add_mutually_exclusive_group()
    objective.add_argument(
        "--smooth", action="store_true", help="Sharpen tracking and penalize motion jitter"
    )
    objective.add_argument("--balanced", action="store_true", help="Emphasize upright and angular stability")
    objective.add_argument(
        "--upright", action="store_true", help="Sharper posture and motion tracking in imagination"
    )
    refine = p.add_argument_group("Optional paired PhysX policy refinement")
    refine.add_argument(
        "--refine-updates", type=int, default=0, help="Additional clipped PPO updates after the world stage"
    )
    refine.add_argument(
        "--refine-every", type=int, default=100, help="Save at this interval during refinement"
    )
    refine.add_argument("--refine-stop-after", type=int, help="Cap refinement without rescaling exploration")
    refine.add_argument(
        "--refine-contact",
        action="store_true",
        help="Also update the contact gate and feedback gains from on-policy trajectories",
    )
    refine.add_argument(
        "--refine-batch-resets",
        action="store_true",
        help="Defer resets to segment ends and group tensor work around PD substeps",
    )
    refine.add_argument("--refine-noise", type=float, default=RefinementConfig.noise)
    refine.add_argument(
        "--refine-length",
        type=int,
        default=RefinementConfig.length,
        help="Steps in each physical correction segment",
    )
    refine.add_argument(
        "--refine-kl",
        type=float,
        default=RefinementConfig.kl,
        help="Adaptive step size target for action KL",
    )
    refine.add_argument(
        "--refine-wheel-range",
        type=float,
        help="Override --wheel-range during and after physical correction",
    )
    refine.add_argument("--refine-leg-range", type=float, help="Override --leg-range in physical correction")
    refine.add_argument("--refine-drive-bias", type=float, default=RefinementConfig.drive_bias)
    refine.add_argument(
        "--refine-leg-noise",
        type=float,
        default=RefinementConfig.leg_noise,
        help="Extra exploration multiplier for hip and knee commands only",
    )
    refine.add_argument("--refine-balance", type=float, default=RefinementConfig.balance)
    refine.add_argument("--refine-acceleration", type=float, default=RefinementConfig.acceleration)
    refine.add_argument("--refine-vertical", type=float, default=RefinementConfig.vertical)
    refine.add_argument("--refine-level", type=float, default=RefinementConfig.level)
    refine.add_argument(
        "--refine-motion",
        type=float,
        default=RefinementConfig.motion,
        help="Stronger velocity tracking (0..1)",
    )
    refine.add_argument("--refine-speed", type=float, default=RefinementConfig.speed)
    refine.add_argument(
        "--refine-travel", action="store_true", help="Longer drives with mixed terrain and slope starts"
    )
    refine.add_argument(
        "--refine-obstacles",
        action="store_true",
        help="Practice starts near stairs and slopes, with more frequent command changes. Implies --refine-travel.",
    )
    refine.add_argument(
        "--parallel-pairs",
        action="store_true",
        help="Simulate both signs of a randomized physical pair together. num-envs counts both copies.",
    )
    p.add_argument(
        "--smooth-critic",
        action="store_true",
        help="Regularize the input gradients of both value heads and bootstrap TD targets with their mean",
    )
    p.add_argument(
        "--state-loss-weight",
        type=float,
        default=Config.state_loss_weight,
        help="Train the history encoder to estimate velocity, height and wheel clearance",
    )
    p.add_argument(
        "--response-gain", type=float, default=0.0, help="Compensate command bias from real replay (0..1)"
    )
    p.add_argument("--carry-share", type=float, default=0.3)
    p.add_argument("--reference-share", type=float, default=0.5)
    p.add_argument(
        "--contact-at",
        type=int,
        default=0,
        help="Once at this absolute iteration, learn a short contact recovery (0 disables)",
    )
    p.add_argument("--contact-search", type=int, default=16, help="Real population search rounds")
    p.add_argument("--contact-fit", type=int, default=22, help="On-policy contact classifier rounds")
    p.add_argument("--contact-limit", type=float, default=0.01, help="Wheel centre threshold in metres")
    p.add_argument("--contact-threshold", type=float, default=1.5, help="Deployable gate logit threshold")
    p.add_argument(
        "--startup-share",
        type=float,
        default=0.0,
        help="Replay fraction for standing starts following one neutral control tick",
    )
    p.add_argument(
        "--recovery-weight",
        type=float,
        default=Config.recovery_weight,
        help="Actor-only cost on deep wheel penetration",
    )
    p.add_argument("--screen-every", type=int, default=200, help="Iterations, 0 disables model screening")
    p.add_argument("--save-every", type=int, default=500)
    p.add_argument("--log-every", type=int, default=50)
    args = p.parse_args()
    if args.refine_obstacles:
        args.refine_travel = True
    if args.refine_wheel_range is None:
        args.refine_wheel_range = args.wheel_range
    if args.refine_leg_range is None:
        args.refine_leg_range = args.leg_range
    if not (
        args.refine_updates >= 0
        and (not args.parallel_pairs or args.num_envs % 2 == 0)
        and args.refine_every > 0
        and (args.refine_stop_after is None or 0 < args.refine_stop_after <= args.refine_updates)
        and 0 < args.refine_noise < math.inf
        and args.refine_length >= 1
        and 0 < args.refine_kl < math.inf
        and 0 < args.refine_wheel_range < math.inf
        and 0 < args.refine_leg_range < math.inf
        and math.isfinite(args.refine_drive_bias)
        and 0 < args.refine_leg_noise < math.inf
        and 0 <= args.refine_motion <= 1
        and 0 < args.refine_speed < math.inf
        and 0 <= args.refine_balance < math.inf
        and all(
            0 <= x < math.inf for x in (args.refine_acceleration, args.refine_vertical, args.refine_level)
        )
    ):
        p.error("Invalid physical refinement count, interval, noise or reward setting")
    if (
        min(
            args.iterations,
            args.collect,
            args.model_updates,
            args.horizon,
            args.window,
            args.model_batch,
            args.policy_batch,
            args.log_every,
            args.save_every,
        )
        <= 0
    ):
        p.error("All counts except warmup and screen-every must be positive")
    if not (
        args.capacity >= args.window
        and (args.stop_after is None or 0 < args.stop_after <= args.iterations)
        and args.num_envs >= 20
        and args.warmup >= 0
        and args.screen_every >= 0
        # Equality gives a control experiment: calibrate at the very end
        # of warm-up, before the actor has taken a single imagined step.
        and (args.contact_at == 0 or args.contact_at >= args.warmup)
        and args.contact_search >= 1
        and args.contact_fit >= 2
        and 0 <= args.contact_limit < 0.06
        and math.isfinite(args.contact_threshold)
        and 0 <= args.max_wall_seconds < math.inf
        and 0 <= args.carry_share <= 1
        and 0 <= args.reference_share <= 1
        and 0 <= args.response_gain <= 1
        and 0 <= args.state_loss_weight < math.inf
        and 0 <= args.startup_share <= 1
        and 0 <= args.archive_share
        and args.archive_share + args.startup_share <= 1
        and 0 <= args.recovery_weight < math.inf
        and min(args.width, args.world_width) >= 8
        and 0 < args.wheel_range < math.inf
        and 0 < args.leg_range < math.inf
        and all(0 < x < math.inf for x in (args.policy_lr, args.world_lr))
    ):
        p.error(
            "Check capacity >= window, envs >= 20, time, widths, learning rates, shares and contact settings"
        )
    return args


def save(path, state):
    tmp = path.with_suffix(".tmp")
    torch.save(state, tmp)
    os.replace(tmp, path)


def run_refinement(sim, world, source, settings, args, deadline, prior_time):
    """Keep a distinct training clock and sum all real steps, including both branches."""
    folder = args.run_dir
    if not args.refine_updates:
        raise ValueError("For a refinement checkpoint specify the number of additional --refine-updates")
    if time.perf_counter() >= deadline:
        raise RuntimeError("No time left to start physical refinement")
    cfg = RefinementConfig(
        motion=args.refine_motion,
        speed=args.refine_speed,
        noise=args.refine_noise,
        length=args.refine_length,
        kl=args.refine_kl,
        leg_noise=args.refine_leg_noise,
        balance=args.refine_balance,
        acceleration=args.refine_acceleration,
        vertical=args.refine_vertical,
        level=args.refine_level,
        parallel_pairs=args.parallel_pairs,
        wheel_range=args.refine_wheel_range,
        leg_range=args.refine_leg_range,
        drive_bias=args.refine_drive_bias,
        travel=args.refine_travel,
        batch_resets=args.refine_batch_resets,
        tune_contact=args.refine_contact,
        obstacles=args.refine_obstacles,
    )
    stage = PhysicalRefinement(sim, world, source, cfg, not args.no_graphs)
    resuming = "refinement" in source
    if resuming:
        stage.restore(source)
    world_iter = source.get("world_iteration", source["iteration"])
    world_updates = source.get("world_updates", source["policy_steps"])
    world_steps = source.get("world_physical_steps", source["physical_steps"])
    before = source["physical_steps"]
    last_steps = before
    last_log = time.perf_counter()
    keep = (
        "format",
        "lin_vel_x_sign",
        "config",
        "contact",
        "contact_stats",
        "response",
        "response_samples",
    )
    common = {k: source[k] for k in keep if k in source}
    common.update(
        phase="refine",
        world_iteration=world_iter,
        world_updates=world_updates,
        world_physical_steps=world_steps,
        settings=settings,
    )
    stats = []
    updates = args.refine_stop_after or args.refine_updates
    print(f"PhysX refinement from world iteration {world_iter}, {updates} updates, {cfg}", flush=True)
    for i in range(1, updates + 1):
        stats.append(stage.update(i / args.refine_updates))
        iteration = world_iter + stage.iteration
        finished = i == updates or time.perf_counter() >= deadline
        saving = finished or stage.iteration % args.refine_every == 0
        if saving or i == 1 or stage.iteration % args.log_every == 0:
            values = torch.stack(stats).mean(0).tolist()
            if not all(map(math.isfinite, values)):
                raise FloatingPointError(f"Non-finite refinement statistics at {iteration}")
            end = time.perf_counter()
            physical = before + stage.bank.steps * sim.n
            actor_updates = max(0, stage.iteration - cfg.warmup)
            policy_steps = world_updates + actor_updates
            log = {
                "iteration": iteration,
                "phase": "refine",
                "world_iteration": world_iter,
                "world_updates": world_updates,
                "world_physical_steps": world_steps,
                "updates": policy_steps,
                "refine_iteration": stage.iteration,
                "refine_actor_steps": actor_updates * cfg.epochs * cfg.minibatches,
                "elapsed": end - START + prior_time,
                "run_seconds": end - START,
                "real_sps": (physical - last_steps) / (end - last_log),
                "physical_steps": physical,
                "refine_physical_steps": physical - world_steps,
                "train_tracking": values[:3],
                "rate": stage.lr,
                "guided": bool(args.guide),
                "contact": "contact" in common,
                "response_samples": common.get("response_samples", 0),
                "peak_gb": torch.cuda.max_memory_allocated() / 1e9 if sim.device != "cpu" else 0.0,
            }
            keys = (
                "surrogate_reward",
                "tilt_cost",
                "angular_cost",
                "failure_rate",
                "acceleration_cost",
                "actor",
                "critic",
                "kl",
                "actor_grad",
            )
            log.update(zip(keys, values[3:]))
            with (folder / "metrics.jsonl").open("a") as stream:
                print(json.dumps(log, allow_nan=False), file=stream)
            print(
                "it={iteration} t={elapsed:.1f}s refine={refine_iteration} phys={real_sps:.0f}/s "
                "kl={kl:.4g} critic={critic:.4g} tilt={tilt_cost:.3f} track={track}".format(
                    **log, track=[round(v, 3) for v in values[:3]]
                ),
                flush=True,
            )
            last_steps, last_log = physical, end
            stats.clear()
            if saving:
                state = dict(
                    common,
                    **stage.weights(),
                    iteration=iteration,
                    elapsed=log["elapsed"],
                    policy_steps=policy_steps,
                    physical_steps=physical,
                    refine_iteration=stage.iteration,
                )
                save(folder / f"policy_{iteration}.pt", state)
                save(folder / "latest.pt", dict(state, refinement=stage.state()))
        if finished:
            break
    save(folder / "final.pt", state)
    print(
        f"Saved {folder}/final.pt | world {world_iter} | refinement {stage.iteration} | "
        f"process {time.perf_counter() - START:.2f}s",
        flush=True,
    )


def train(args):
    previous = torch.load(args.resume, map_location="cpu", weights_only=True) if args.resume else None
    if previous and args.guide != previous["settings"]["guide"]:
        raise ValueError("Resume with the same --guide setting")
    if previous and previous.get("phase") == "refine":
        if "refinement" not in previous:
            raise ValueError("Refinement resume requires latest.pt")
        if not args.refine_updates:
            raise ValueError("Specify the number of additional --refine-updates")
    if args.refine_contact and args.refine_updates and (not previous or not previous.get("contact")):
        start = previous["iteration"] if previous else 0
        if not start < args.contact_at <= start + (args.stop_after or args.iterations):
            raise ValueError(
                "--refine-contact needs --contact-at within the world stage or a calibrated checkpoint"
            )
    folder = args.run_dir
    folder.mkdir(exist_ok=True, parents=True)
    settings = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    with (folder / "args.json").open("x") as f:
        json.dump(settings, f, indent=2)
    cfg = Config(
        width=args.width,
        prior=not args.no_prior,
        wheel_feedback=args.wheel_feedback,
        wheel_range=args.wheel_range,
        leg_range=args.leg_range,
        world_width=args.world_width,
        policy_batch=args.policy_batch,
        model_batch=args.model_batch,
        window=args.window,
        horizon=args.horizon,
        world_lr=args.world_lr,
        policy_lr=args.policy_lr,
        amp=args.amp,
        graphs=not args.no_graphs,
        recovery_weight=args.recovery_weight,
        smooth=args.smooth,
        upright=args.upright,
        smooth_critic=args.smooth_critic,
        balanced=args.balanced,
        state_loss_weight=args.state_loss_weight,
    )
    cuda = args.device.startswith("cuda")
    if cuda:
        torch.cuda.set_device(args.device)
        torch.backends.cuda.matmul.allow_tf32 = True
    env = make_env(
        args.num_envs,
        args.device,
        args.seed,
        skip_visuals=not args.full_asset,
        parallel_pairs=args.parallel_pairs,
    )
    sim = Collector(env, args.carry_share, args.reference_share)
    deadline = START + args.max_wall_seconds if args.max_wall_seconds else math.inf
    if previous and previous.get("phase") == "refine":
        # Only the fixed input normalizers are needed by the asymmetric value network.
        return run_refinement(
            sim, World(8).to(args.device), previous, settings, args, deadline, previous["elapsed"]
        )
    curriculum = sim.curriculum
    replay = Replay(
        args.capacity,
        args.num_envs,
        args.device,
        args.startup_share,
        args.archive_share,
        max(16, args.window),
    )
    guide = load_guide(args.guide, args.device) if args.guide else None
    learner = Learner(cfg, args.device, sim.noise, guide)
    iteration, policy_steps, prior_steps, prior_time = 0, 0, 0, 0.0
    contact = contact_stats = None
    response, response_samples = None, 0
    extra_steps = 0
    if previous:
        learner.restore(previous)
        curriculum.load_state_dict(previous["curriculum"])
        iteration, policy_steps = previous["iteration"], previous["policy_steps"]
        prior_steps, prior_time = previous["physical_steps"], previous["elapsed"]
        contact, contact_stats = previous.get("contact"), previous.get("contact_stats")
        if args.response_gain and previous["settings"].get("response_gain") == args.response_gain:
            response, response_samples = previous.get("response"), previous.get("response_samples", 0)
        curriculum.refresh(min(policy_steps / 2500.0, 1.0))
    device_name = torch.cuda.get_device_name() if cuda else "CPU"
    print(f"Device {device_name} | {env.dof_names} | {env.terrain_family_names}")
    print(f"{cfg}\n{settings}", flush=True)
    start_iter = iteration
    last_log = time.perf_counter()
    previous_steps = 0
    previous_extra = 0
    last_screen = torch.zeros(2, device=args.device)
    model_stats = torch.zeros(3, device=args.device)
    actor_stats = torch.zeros(8, device=args.device)
    imitation_loss = torch.zeros((), device=args.device)
    n_world = n_actor = 0

    def checkpoint(full):
        data = learner.checkpoint(iteration, full)
        data.update(
            phase="world",
            policy_steps=policy_steps,
            physical_steps=prior_steps + sim.steps * sim.n + extra_steps,
            elapsed=prior_time + time.perf_counter() - START,
            settings=settings,
        )
        if contact is not None:
            data.update(contact=contact, contact_stats=contact_stats)
        if response is not None:
            data.update(response=response, response_samples=response_samples)
        if full:
            data["curriculum"] = curriculum.state_dict()
        return data

    def log():
        nonlocal last_log, previous_steps, previous_extra, n_world, n_actor
        if cuda:
            torch.cuda.synchronize()
        end = time.perf_counter()
        counters = sim.counters.tolist()
        steps = sim.steps * sim.n
        seconds = end - START
        scalars = {
            "phase": "world",
            "iteration": iteration,
            "updates": policy_steps,
            "elapsed": seconds + prior_time,
            "physical_steps": prior_steps + steps + extra_steps,
            "run_seconds": seconds,
            "real_sps": (steps - previous_steps + extra_steps - previous_extra) / (end - last_log),
            "levels": sim.level.float().mean().item(),
            "train_tracking": [x / counters[-1] for x in counters[:3]],
            "upright": counters[3] / counters[-1],
            "falls_per_1k": counters[4] * 1000 / (steps - previous_steps),
            "stalled_per_1k": counters[8] * 1000 / (steps - previous_steps),
            "trials": counters[5],
            "carried": counters[6],
            "guided": guide is not None,
            "contact": contact is not None,
            "response_samples": response_samples,
            "archived_chunks": replay.archive.used,
            "imitation_mse": imitation_loss.item(),
            "screened": last_screen[0].item(),
            "flagged": last_screen[1].item(),
            "peak_gb": torch.cuda.max_memory_allocated() / 1e9 if cuda else 0.0,
        }
        names = (
            "world",
            "last_mae",
            "world_grad",
            "actor",
            "actor_grad",
            "critic",
            "critic_grad",
            "imagined_reward",
            "barrier",
            "survival",
            "state_loss",
        )
        values = (model_stats / n_world).tolist() + (actor_stats / max(n_actor, 1)).tolist()
        if counters[7] or not all(map(math.isfinite, values + scalars["train_tracking"])):
            raise FloatingPointError(f"Nonfinite training results at {iteration}: {values}, {counters}")
        scalars.update(dict(zip(names, values)))
        with (folder / "metrics.jsonl").open("a") as f:
            print(json.dumps(scalars, allow_nan=False), file=f)
        print(
            "it={iteration} t={elapsed:.1f}s phys={real_sps:.0f}/s wm={world:.3g} "
            "pi={actor:.3g} grad={actor_grad:.3g} value={critic:.3g} upright={upright:.3f} "
            "falls/k={falls_per_1k:.3f} stall/k={stalled_per_1k:.3f} level={levels:.2f} carried={carried:.0f} "
            "track={track}".format(**scalars, track=[round(v, 3) for v in scalars["train_tracking"]]),
            flush=True,
        )
        model_stats.zero_()
        actor_stats.zero_()
        sim.counters.zero_()
        last_log, previous_steps, n_world, n_actor = end, steps, 0, 0
        previous_extra = extra_steps

    def collect(sigma):
        if guide is not None and iteration < args.warmup:
            sim.step(guide, replay, 0.05)
        else:
            sim.step(learner.policy, replay, sigma)

    while replay.size < cfg.window:
        collect(0.2)
    if time.perf_counter() >= deadline:
        raise RuntimeError("Startup exceeded the requested wall time. Increase --max-wall-seconds.")
    loop_start = time.perf_counter()
    updates = args.stop_after or args.iterations
    for i in range(updates):
        start = time.perf_counter()
        progress = max(i / args.iterations, (start - loop_start) / (deadline - loop_start))
        learner.schedule(min(1.0, progress), policy_steps)
        for _ in range(args.collect):
            collect(0.20 - 0.12 * min(progress, 1.0))
        warm = iteration < args.warmup
        for _ in range(max(args.model_updates, 5) if warm else args.model_updates):
            model_stats += learner.train_world(replay)
            n_world += 1
        if warm and guide is not None:
            for _ in range(6):
                imitation_loss.copy_(learner.imitate(replay))
            learner.ema.load_state_dict(learner.policy.state_dict())
        if not warm:
            actor_stats += learner.train_policy(replay, curriculum.priority)
            policy_steps += 1
            n_actor += 1
        iteration += 1
        if not warm and args.screen_every and iteration % args.screen_every == 0:
            last_screen = torch.stack(curriculum.screen(learner.policy, learner.world, sim, cfg.horizon))
        if iteration % 25 == 0:
            curriculum.refresh(min(1.0, policy_steps / 2500.0))
        if iteration == args.contact_at:
            # Keep these short special-purpose trials out of the curriculum
            # and never train a dynamics window spanning the reset.
            replay.finish_trials()
            recovery, contact_stats = calibrate(
                sim,
                learner.ema,
                search_rounds=args.contact_search,
                fit_rounds=args.contact_fit,
                limit=args.contact_limit,
                threshold=args.contact_threshold,
            )
            contact = recovery.state_dict()
            extra_steps += contact_stats["physical_steps"]
            contact_stats.update(iteration=iteration, elapsed=prior_time + time.perf_counter() - START)
            with (folder / "contact.json").open("w") as f:
                json.dump(contact_stats, f, indent=2, allow_nan=False)
            sim.restart()
        finished = i + 1 == updates or time.perf_counter() >= deadline
        saving = (
            iteration % args.save_every == 0
            or iteration == args.contact_at
            or (finished and args.refine_updates > 0)
        )
        if (saving or finished) and args.response_gain and policy_steps:
            coefficients, samples = estimate_response(replay, sim.explore, args.response_gain)
            if coefficients is not None:
                response, response_samples = coefficients, samples
        if i == 0 or iteration % args.log_every == 0 or saving or finished:
            log()
        if saving:
            save(folder / f"policy_{iteration}.pt", checkpoint(False))
            save(folder / "latest.pt", checkpoint(True))
        if finished:
            break
    if args.refine_updates and time.perf_counter() < deadline:
        save(folder / "world_latest.pt", checkpoint(True))
        if time.perf_counter() < deadline:
            return run_refinement(
                sim, learner.world, checkpoint(False), settings, args, deadline, prior_time
            )
    save(folder / "latest.pt", checkpoint(True))
    save(folder / "final.pt", checkpoint(False))
    print(
        f"Saved {folder}/final.pt | iterations {iteration - start_iter} | "
        f"process {time.perf_counter() - START:.2f}s | policy updates {policy_steps}",
        flush=True,
    )


if __name__ == "__main__":
    train(parse_args())
