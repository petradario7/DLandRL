"""Classical baselines for Study 2 and the episode evaluator shared with the RL agents.

``python -m src.study2_rl.baselines`` validates the baselines without any RL dependency.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.study2_rl.leo_beam_env import BEAM_SUBSETS, SCENARIOS, LEOBHPowerEnv

METRICS = ("throughput_mbps", "mean_queue", "drop_rate", "power_efficiency", "episode_return")


def equal_power(env: LEOBHPowerEnv, cells) -> np.ndarray:
    powers = np.zeros(env.cfg.n_cells)
    powers[cells] = env.cfg.p_max_w / len(cells)
    return powers


def round_robin(env: LEOBHPowerEnv) -> np.ndarray:
    """Cyclic illumination of K cells per slot, equal power."""
    k, n = env.cfg.max_beams, env.cfg.n_cells
    return equal_power(env, (env.t * k + np.arange(k)) % n)


def max_demand_greedy(env: LEOBHPowerEnv) -> np.ndarray:
    """The K longest queues, equal power."""
    return equal_power(env, np.argsort(-env.queue, kind="stable")[: env.cfg.max_beams])


def water_fill(gains: np.ndarray, p_total: float) -> np.ndarray:
    """Maximise sum log2(1 + g P) subject to sum P = p_total and P >= 0."""
    floor = 1.0 / np.maximum(gains, 1e-12)
    ordered = np.sort(floor)
    levels = (p_total + np.cumsum(ordered)) / np.arange(1, len(ordered) + 1)
    level = levels[np.flatnonzero(levels > ordered)[-1]]
    return np.maximum(level - floor, 0.0)


def water_filling(env: LEOBHPowerEnv) -> np.ndarray:
    """The K largest queue x gain products; water-filling that ignores inter-beam leakage."""
    cells = np.argsort(-env.queue * env.gain, kind="stable")[: env.cfg.max_beams]
    powers = np.zeros(env.cfg.n_cells)
    powers[cells] = water_fill(env.gain[cells], env.cfg.p_max_w)
    return powers


def max_weight(env: LEOBHPowerEnv) -> np.ndarray:
    """Interference-aware max-weight scheduling with equal power.

    Tries all 35 beam subsets and keeps the one with the largest sum of queue x Mbit delivered
    in this slot. Unlike the other baselines, it knows the inter-beam leakage.
    """
    return max(
        (equal_power(env, cells) for cells in BEAM_SUBSETS),
        key=lambda p: env.queue @ np.minimum(env.rates_mbps(p) * env.cfg.slot_s, env.queue),
    )


BASELINES = {
    "round_robin": round_robin,
    "max_demand_greedy": max_demand_greedy,
    "water_filling": water_filling,
    "max_weight": max_weight,
}


def run_episode(env: LEOBHPowerEnv, policy, seed: int) -> dict:
    """Play one episode; ``policy(env, obs)`` returns the powers in watts."""
    obs, _ = env.reset(seed=seed)
    totals = dict.fromkeys(("delivered_mbit", "arrived_mbit", "dropped_mbit", "mean_queue_mbit", "energy_j"), 0.0)
    episode_return, done = 0.0, False
    while not done:
        obs, reward, _, done, info = env.step_powers(policy(env, obs))
        episode_return += reward
        for key in totals:
            totals[key] += info[key]
    return {
        "throughput_mbps": totals["delivered_mbit"] / (env.cfg.n_slots * env.cfg.slot_s),
        "mean_queue": totals["mean_queue_mbit"] / env.cfg.n_slots,  # Mbit per cell
        "drop_rate": totals["dropped_mbit"] / totals["arrived_mbit"],
        "power_efficiency": totals["delivered_mbit"] / max(totals["energy_j"], 1e-9),  # Mbit/J
        "episode_return": episode_return,
    }


def evaluate(policy, scenario: str, seeds) -> dict[str, np.ndarray]:
    """Per-episode metrics of a policy over the given episode seeds."""
    env = LEOBHPowerEnv(scenario=scenario)
    episodes = [run_episode(env, policy, int(seed)) for seed in seeds]
    return {name: np.array([episode[name] for episode in episodes]) for name in METRICS}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", type=int, default=50)
    args = parser.parse_args()
    print(f"{'scenario':21s}{'policy':19s}{'Mbps':>8s}{'queue':>8s}{'drop %':>8s}{'Mbit/J':>8s}{'return':>8s}")
    for scenario in SCENARIOS:
        for name, rule in BASELINES.items():
            result = evaluate(lambda env, obs: rule(env), scenario, range(args.episodes))
            m = {key: value.mean() for key, value in result.items()}
            print(
                f"{scenario:21s}{name:19s}{m['throughput_mbps']:8.1f}{m['mean_queue']:8.1f}"
                f"{100 * m['drop_rate']:8.2f}{m['power_efficiency']:8.2f}{m['episode_return']:8.1f}"
            )


if __name__ == "__main__":
    main()
