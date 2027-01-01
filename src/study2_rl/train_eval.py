"""Train and evaluate the Study 2 agents (SPEC.md, Section 3.3).

    python -m src.study2_rl.train_eval --quick            # smoke test and timing
    python -m src.study2_rl.train_eval                    # DQN + PPO, 5 seeds
    python -m src.study2_rl.train_eval --include-sac

The full run writes ``results/metrics/study2_metrics.json``. ``--quick`` writes
``study2_metrics_quick.json`` instead, so a smoke test never replaces real results.

Protocol: every ``eval_freq`` steps an agent plays fixed validation episodes, which give the
learning curve and select the checkpoint. Each training seed is then tested on its own block
of unseen episodes. All policies, baselines included, play the same test blocks. Intervals
are t * std / sqrt(n_seeds) over the per-seed means (std with ddof=1), with the two-sided 95%
Student t quantile for n_seeds - 1 degrees of freedom: 2.776 for 5 seeds. Baselines do not
train, so their interval reflects only the variation between test blocks.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import platform
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path

import gymnasium as gym
import numpy as np
import stable_baselines3
import torch
from scipy import stats
from stable_baselines3 import DQN, PPO, SAC
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.env_util import make_vec_env

ROOT = Path(__file__).resolve().parents[2]
if __package__ in (None, ""):
    sys.path.insert(0, str(ROOT))

from src.study2_rl.baselines import BASELINES, METRICS, evaluate
from src.study2_rl.leo_beam_env import SCENARIOS, EnvConfig, LEOBHPowerEnv

# Disjoint episode seeds; training episodes use seeds derived from 0-4 plus the worker index.
VALIDATION_SEED = 1_000_000
TEST_SEED = 2_000_000

POLICY_KWARGS = dict(net_arch=[128, 128])
AGENTS = {
    "dqn": dict(
        cls=DQN,
        mode="discrete",
        n_envs=4,
        kwargs=dict(
            learning_rate=5e-4, buffer_size=100_000, learning_starts=2_000, batch_size=128, gamma=0.9,
            train_freq=1, gradient_steps=1, target_update_interval=1_000,
            exploration_fraction=0.3, exploration_final_eps=0.05,
        ),
    ),
    "ppo": dict(
        cls=PPO,
        mode="continuous",
        n_envs=8,
        kwargs=dict(
            learning_rate=3e-4, n_steps=256, batch_size=256, n_epochs=10, gamma=0.9, gae_lambda=0.95,
            clip_range=0.2, ent_coef=0.0,
        ),
    ),
    "sac": dict(
        cls=SAC,
        mode="continuous",
        n_envs=4,
        kwargs=dict(
            learning_rate=3e-4, buffer_size=100_000, learning_starts=2_000, batch_size=256, gamma=0.9,
            train_freq=1, gradient_steps=1,
        ),
    ),
}


def make_env(action_mode: str, scenario: str = "id") -> gym.Env:
    """Training environment. Continuous agents act in [-1, 1], rescaled to the env's [0, 1].

    SB3's Gaussian policy starts centred on 0 with unit spread, which suits [-1, 1] but would
    leave half of the samples clipped at the lower bound of [0, 1].
    """
    env = LEOBHPowerEnv(action_mode=action_mode, scenario=scenario)
    if action_mode == "continuous":
        env = gym.wrappers.RescaleAction(env, np.float32(-1.0), np.float32(1.0))
    return env


def as_policy(model):
    """Wrap a trained SB3 model as ``policy(env, obs) -> powers in watts``."""
    discrete = isinstance(model.action_space, gym.spaces.Discrete)

    def policy(env, obs):
        action, _ = model.predict(obs, deterministic=True)
        env.action_mode = "discrete" if discrete else "continuous"
        return env.decode_action(action if discrete else (action + 1.0) / 2.0)

    return policy


class CurveCallback(BaseCallback):
    """Validate at fixed intervals, record the curve and keep the best checkpoint."""

    def __init__(self, eval_freq: int, n_episodes: int, path: Path):
        super().__init__()
        self.eval_freq = eval_freq
        self.seeds = range(VALIDATION_SEED, VALIDATION_SEED + n_episodes)
        self.path = path
        self.curve = {"timesteps": [], "episode_return": [], "throughput_mbps": []}
        self.best_return, self.best_step = -np.inf, 0
        self.eval_time = 0.0

    def validate(self) -> None:
        start = time.perf_counter()
        result = evaluate(as_policy(self.model), "id", self.seeds)
        mean_return = float(result["episode_return"].mean())
        self.curve["timesteps"].append(self.num_timesteps)
        self.curve["episode_return"].append(mean_return)
        self.curve["throughput_mbps"].append(float(result["throughput_mbps"].mean()))
        if mean_return > self.best_return:
            self.best_return, self.best_step = mean_return, self.num_timesteps
            self.model.save(self.path)
        self.eval_time += time.perf_counter() - start

    def _on_training_start(self) -> None:
        self.validate()

    def _on_step(self) -> bool:
        if self.num_timesteps // self.eval_freq > self.curve["timesteps"][-1] // self.eval_freq:
            self.validate()
        return True

    def _on_training_end(self) -> None:
        if self.curve["timesteps"][-1] < self.num_timesteps:
            self.validate()


def test_all_scenarios(policy, seed: int, n_episodes: int) -> dict:
    first = TEST_SEED + 10_000 * seed
    return {
        scenario: {name: values.tolist() for name, values in evaluate(policy, scenario, range(first, first + n_episodes)).items()}
        for scenario in SCENARIOS
    }


def inference_ms(policy, n_warmup: int = 50, n_calls: int = 1000) -> float:
    """Median time of one on-board decision (observation to powers), single CPU thread."""
    env = LEOBHPowerEnv()
    obs, _ = env.reset(seed=0)
    times = []
    for i in range(n_warmup + n_calls):
        start = time.perf_counter()
        powers = policy(env, obs)
        times.append(time.perf_counter() - start)
        obs, _, _, done, _ = env.step_powers(powers)
        if done:
            obs, _ = env.reset()
    return 1e3 * float(np.median(times[n_warmup:]))


def train_one(job: dict) -> dict:
    """Train one (agent, seed) pair and test its best checkpoint."""
    torch.set_num_threads(1)
    name, seed = job["agent"], job["seed"]
    spec = AGENTS[name]
    path = Path(job["checkpoint_dir"]) / f"study2_{name}_seed{seed}.zip"
    vec_env = make_vec_env(make_env, n_envs=spec["n_envs"], seed=seed, env_kwargs=dict(action_mode=spec["mode"]))
    model = spec["cls"]("MlpPolicy", vec_env, seed=seed, device="cpu", policy_kwargs=POLICY_KWARGS, **spec["kwargs"])
    callback = CurveCallback(job["eval_freq"], job["val_episodes"], path)
    start = time.perf_counter()
    model.learn(job["timesteps"], callback=callback)
    train_time = time.perf_counter() - start - callback.eval_time

    start = time.perf_counter()
    policy = as_policy(spec["cls"].load(path, device="cpu"))
    tests = test_all_scenarios(policy, seed, job["test_episodes"])
    return {
        "agent": name,
        "seed": seed,
        "curve": callback.curve,
        "best_step": callback.best_step,
        "tests": tests,
        "timesteps": model.num_timesteps,
        "train_time_s": train_time,
        "eval_time_s": callback.eval_time + time.perf_counter() - start,
    }


def summary(per_seed) -> dict:
    values = np.asarray(per_seed, dtype=float)
    n = len(values)
    std = float(values.std(ddof=1)) if n > 1 else 0.0
    t_quantile = float(stats.t.ppf(0.975, n - 1)) if n > 1 else 0.0
    return {
        "mean": float(values.mean()),
        "std": std,
        "ci95": t_quantile * std / n**0.5,
        "per_seed": values.tolist(),
    }


def summarise_policy(tests: list[dict], latency: float) -> dict:
    """Per-scenario metrics from one test result per seed."""
    out = {}
    for scenario in SCENARIOS:
        out[scenario] = {m: summary([np.mean(t[scenario][m]) for t in tests]) for m in METRICS}
        out[scenario]["inference_ms"] = latency
        out[scenario]["episode_throughput_mbps"] = [x for t in tests for x in t[scenario]["throughput_mbps"]]
    return out


def learning_curve(runs: list[dict]) -> dict:
    curve = {"timesteps": runs[0]["curve"]["timesteps"]}
    for metric in ("episode_return", "throughput_mbps"):
        points = [summary(point) for point in zip(*(run["curve"][metric] for run in runs))]
        curve[metric] = {
            "mean": [p["mean"] for p in points],
            "ci95": [p["ci95"] for p in points],
            "per_seed": [run["curve"][metric] for run in runs],
        }
    return curve


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--quick", action="store_true", help="smoke test with timing extrapolation")
    parser.add_argument("--include-sac", action="store_true")
    parser.add_argument("--timesteps", type=int, default=300_000, help="environment steps per agent and seed")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    parser.add_argument("--val-episodes", type=int, default=10)
    parser.add_argument("--test-episodes", type=int, default=20, help="per seed and scenario")
    parser.add_argument("--jobs", type=int, default=mp.cpu_count(), help="parallel training processes")
    parser.add_argument("--output", type=Path, help="override the output JSON path")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    full_steps, full_runs = args.timesteps, len(args.seeds)
    eval_freq = max(args.timesteps // 30, 1)
    if args.quick:
        args.timesteps, args.seeds, args.val_episodes, args.test_episodes = 6_000, args.seeds[:2], 2, 2
        eval_freq = 2_000
    metrics_dir = ROOT / "results" / "metrics"
    output = args.output or metrics_dir / ("study2_metrics_quick.json" if args.quick else "study2_metrics.json")
    checkpoint_dir = ROOT / "results" / "checkpoints" / ("quick" if args.quick else "")
    output.parent.mkdir(parents=True, exist_ok=True)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    start = time.perf_counter()

    scenarios = {name: {} for name in SCENARIOS}
    latencies = {}
    for name, rule in BASELINES.items():
        policy = lambda env, obs, rule=rule: rule(env)
        latencies[name] = inference_ms(policy)
        tests = [test_all_scenarios(policy, seed, args.test_episodes) for seed in args.seeds]
        for scenario, result in summarise_policy(tests, latencies[name]).items():
            scenarios[scenario][name] = result
        print(f"[baseline] {name}: {scenarios['id'][name]['throughput_mbps']['mean']:.1f} Mbps", flush=True)

    agents = ["dqn", "ppo"] + (["sac"] if args.include_sac else [])
    jobs = [
        dict(
            agent=agent, seed=seed, timesteps=args.timesteps, eval_freq=eval_freq, val_episodes=args.val_episodes,
            test_episodes=args.test_episodes, checkpoint_dir=str(checkpoint_dir),
        )
        for agent in agents
        for seed in args.seeds
    ]
    runs = []
    with ProcessPoolExecutor(min(args.jobs, len(jobs)), mp_context=mp.get_context("spawn")) as pool:
        for run in pool.map(train_one, jobs):
            runs.append(run)
            fps = run["timesteps"] / run["train_time_s"]
            print(
                f"[{run['agent']}] seed {run['seed']}: {run['timesteps']} steps in {run['train_time_s']:.1f} s "
                f"({fps:.0f} steps/s), evaluation {run['eval_time_s']:.1f} s, best step {run['best_step']}",
                flush=True,
            )

    curves, training = {}, {}
    for agent in agents:
        mine = [run for run in runs if run["agent"] == agent]
        # Timed here, after training, so that parallel jobs do not distort the latency.
        checkpoint = checkpoint_dir / f"study2_{agent}_seed{args.seeds[0]}.zip"
        latencies[agent] = inference_ms(as_policy(AGENTS[agent]["cls"].load(checkpoint, device="cpu")))
        for scenario, result in summarise_policy([run["tests"] for run in mine], latencies[agent]).items():
            scenarios[scenario][agent] = result
        curves[agent] = learning_curve(mine)
        training[agent] = {
            "timesteps": mine[0]["timesteps"],
            "train_time_s": summary([run["train_time_s"] for run in mine]),
            "best_step_per_seed": [run["best_step"] for run in mine],
            "hyperparameters": {"n_envs": AGENTS[agent]["n_envs"], **AGENTS[agent]["kwargs"], **POLICY_KWARGS},
        }

    wall_time = time.perf_counter() - start
    report = {
        "meta": {
            "quick": args.quick,
            "seeds": args.seeds,
            "timesteps_per_run": args.timesteps,
            "validation_episodes": args.val_episodes,
            "test_episodes_per_seed": args.test_episodes,
            "ci": "Student t: t(0.975, n_seeds - 1) * std(ddof=1) / sqrt(n_seeds), over per-seed means",
            "units": {
                "throughput_mbps": "Mbit/s delivered from the queues, sum over cells",
                "mean_queue": "Mbit per cell",
                "drop_rate": "dropped / arrived traffic",
                "power_efficiency": "Mbit/J",
                "inference_ms": "median per decision, CPU, one thread",
            },
            "env_config": asdict(EnvConfig()),
            "scenarios": SCENARIOS,
            "wall_time_s": wall_time,
            "parallel_jobs": min(args.jobs, len(jobs)),
            "host": f"{platform.platform()}, {mp.cpu_count()} CPUs",
            "versions": {"stable_baselines3": stable_baselines3.__version__, "torch": torch.__version__, "numpy": np.__version__},
        },
        "learning_curves": curves,
        "training": training,
        "results": scenarios,
    }
    output.write_text(json.dumps(report, indent=1))

    for scenario, policies in scenarios.items():
        print(f"\n{scenario}\n{'policy':19s}{'Mbps (95% CI)':>18s}{'queue':>8s}{'drop %':>8s}{'Mbit/J':>8s}{'return':>8s}{'ms':>8s}")
        for name, r in policies.items():
            thr = f"{r['throughput_mbps']['mean']:.1f} +- {r['throughput_mbps']['ci95']:.1f}"
            print(
                f"{name:19s}{thr:>18s}{r['mean_queue']['mean']:8.1f}{100 * r['drop_rate']['mean']:8.2f}"
                f"{r['power_efficiency']['mean']:8.2f}{r['episode_return']['mean']:8.1f}{r['inference_ms']:8.3f}"
            )
    print(f"\nWall time {wall_time:.0f} s. Saved {output}")

    if args.quick:
        cpu_s = 0.0
        for agent in agents:
            # Off-policy agents only start learning after the warm-up, so time the learning steps alone.
            mine = [run for run in runs if run["agent"] == agent]
            warmup = AGENTS[agent]["kwargs"].get("learning_starts", 0)
            per_step = np.mean([run["train_time_s"] / (run["timesteps"] - warmup) for run in mine])
            per_run = per_step * full_steps
            cpu_s += per_run * full_runs
            print(f"Estimated full training, {agent}: {per_run / 60:.1f} min per seed")
        print(f"Estimated full training, all seeds: {cpu_s / 60 / args.jobs:.0f} min with {args.jobs} jobs, plus evaluation")


if __name__ == "__main__":
    main()
