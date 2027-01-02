"""Train and evaluate Study 3: Cognitive LEO DL->RL Coupling (SPEC.md, Section 4).

    python -m src.study3_coupling.train_eval --quick      # fast smoke test
    python -m src.study3_coupling.train_eval              # full 5-seed run

Compares:
  - Interference-aware Max-Weight references: oracle, hard_decision, softmax_belief
  - PPO controllers (5 seeds, Student-t 95% CI): oracle, hard_decision, softmax_belief
across:
  - Study 1 DL front-ends: cnn1d_iq, cnn2d_complex_stft, hybrid_cnn_transformer
  - Average SNR sweep: {-6, -2, 2, 6, 10} dB
  - OOD Doppler sweep: {4000, 6000} Hz at Average SNR = 4 dB and 10 dB
  - Penalty sensitivity check: "nominal" (3, 7, 14 dB) vs "mild" (2, 5, 10 dB)
"""

from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
import platform
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
from scipy import stats
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env

ROOT = Path(__file__).resolve().parents[2]
if __package__ in (None, ""):
    sys.path.insert(0, str(ROOT))

from src.study3_coupling.cognitive_leo_env import (
    PENALTY_PROFILES,
    CognitiveConfig,
    CognitiveLEOEnv,
    SoftmaxCacheSampler,
    max_weight_cognitive,
)

EVAL_SNRS = (-6, -2, 2, 6, 10)
OOD_FDS = (4000, 6000)
OOD_SNRS = (4, 10)
FRONTENDS = ("cnn1d_iq", "cnn2d_complex_stft", "hybrid_cnn_transformer")
OBS_MODES = ("oracle", "hard_decision", "softmax_belief")
TEST_SEED_BASE = 3_000_000

PPO_KWARGS = dict(
    learning_rate=3e-4,
    n_steps=256,
    batch_size=256,
    n_epochs=10,
    gamma=0.9,
    gae_lambda=0.95,
    clip_range=0.2,
    ent_coef=0.0,
    policy_kwargs=dict(net_arch=[128, 128]),
)


def make_train_env(
    cache_path: str | None,
    frontend: str,
    obs_mode: str,
    penalty_profile: str,
) -> gym.Env:
    sampler = SoftmaxCacheSampler(cache_path, frontend)
    env = CognitiveLEOEnv(
        sampler=sampler,
        obs_mode=obs_mode,
        sensing_snrs=EVAL_SNRS,
        sensing_fd_hz=None,
        cog_cfg=CognitiveConfig(penalty_profile=penalty_profile),
    )
    return gym.wrappers.RescaleAction(env, np.float32(-1.0), np.float32(1.0))


def run_cog_episode(env: CognitiveLEOEnv, policy_fn, seed: int) -> dict:
    obs, _ = env.reset(seed=seed)
    tot_deliv, tot_arr, tot_drop, tot_out, tot_illum, tot_ret = 0.0, 0.0, 0.0, 0, 0, 0.0
    done = False
    while not done:
        powers = policy_fn(env, obs)
        obs, r, _, done, info = env.step_powers(powers)
        tot_ret += r
        tot_deliv += info["delivered_mbit"]
        tot_arr += info["arrived_mbit"]
        tot_drop += info["dropped_mbit"]
        tot_out += info["outage_beams"]
        tot_illum += info["illuminated_beams"]
    return {
        "throughput_mbps": tot_deliv / (env.cfg.n_slots * env.cfg.slot_s),
        "outage_rate": tot_out / max(tot_illum, 1),
        "drop_rate": tot_drop / max(tot_arr, 1e-9),
        "episode_return": tot_ret,
    }


def eval_policy_grid(
    policy_fn,
    cache_path: str | None,
    frontend: str,
    obs_mode: str,
    penalty_profile: str,
    seed: int,
    n_episodes: int,
    eval_ood: bool = True,
) -> dict:
    sampler = SoftmaxCacheSampler(cache_path, frontend)
    cog_cfg = CognitiveConfig(penalty_profile=penalty_profile)
    first = TEST_SEED_BASE + 10_000 * seed
    ep_seeds = range(first, first + n_episodes)

    by_snr = {}
    for snr in EVAL_SNRS:
        env = CognitiveLEOEnv(sampler, obs_mode=obs_mode, sensing_snrs=(snr,), cog_cfg=cog_cfg)
        eps = [run_cog_episode(env, policy_fn, s) for s in ep_seeds]
        by_snr[str(snr)] = {k: float(np.mean([e[k] for e in eps])) for k in eps[0]}

    ood = {}
    if eval_ood:
        for snr in OOD_SNRS:
            ood[str(snr)] = {}
            for fd in OOD_FDS:
                if sampler.is_real and fd not in sampler.available_ood_fds:
                    continue
                env = CognitiveLEOEnv(
                    sampler, obs_mode=obs_mode, sensing_snrs=(snr,), sensing_fd_hz=fd, cog_cfg=cog_cfg
                )
                eps = [run_cog_episode(env, policy_fn, s) for s in ep_seeds]
                ood[str(snr)][str(fd)] = {k: float(np.mean([e[k] for e in eps])) for k in eps[0]}
    return {"by_snr": by_snr, "ood": ood}


def ppo_policy(model):
    def fn(env: CognitiveLEOEnv, obs: np.ndarray) -> np.ndarray:
        action, _ = model.predict(obs, deterministic=True)
        return env.decode_action((action + 1.0) / 2.0)

    return fn


def train_one_ppo(job: dict) -> dict:
    torch.set_num_threads(1)
    ckpt_path = Path(job["ckpt_dir"]) / f"ppo_{job['penalty_profile']}_{job['obs_mode']}_s{job['seed']}.json"
    if job.get("resume") and ckpt_path.exists():
        saved = json.loads(ckpt_path.read_text())
        if saved.get("timesteps") == job["timesteps"] and set(job["eval_frontends"]).issubset(saved["evals"].keys()):
            print(f"[resume] {ckpt_path.name}", flush=True)
            return saved
    t0 = time.perf_counter()
    vec_env = make_vec_env(
        make_train_env,
        n_envs=4,
        seed=job["seed"],
        env_kwargs=dict(
            cache_path=job["cache_path"],
            frontend=job["train_frontend"],
            obs_mode=job["obs_mode"],
            penalty_profile=job["penalty_profile"],
        ),
    )
    model = PPO("MlpPolicy", vec_env, seed=job["seed"], device="cpu", **PPO_KWARGS)
    model.learn(job["timesteps"])
    train_s = time.perf_counter() - t0

    pol = ppo_policy(model)
    evals = {}
    for fe in job["eval_frontends"]:
        evals[fe] = eval_policy_grid(
            pol,
            job["cache_path"],
            fe,
            job["obs_mode"],
            job["penalty_profile"],
            job["seed"],
            job["test_episodes"],
            eval_ood=job["eval_ood"],
        )
    res = {
        "obs_mode": job["obs_mode"],
        "penalty_profile": job["penalty_profile"],
        "seed": job["seed"],
        "timesteps": job["timesteps"],
        "train_s": train_s,
        "evals": evals,
    }
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    ckpt_path.write_text(json.dumps(res))
    return res


def agg_student_t(values: list[float]) -> dict:
    v = np.asarray(values, dtype=float)
    n = len(v)
    s = float(v.std(ddof=1)) if n > 1 else 0.0
    t_q = float(stats.t.ppf(0.975, n - 1)) if n > 1 else 0.0
    return {"mean": float(v.mean()), "std": s, "ci95": t_q * s / math.sqrt(n) if n > 1 else 0.0}


def aggregate_grid(per_seed_grids: list[dict]) -> dict:
    out = {"by_snr": {}, "ood": {}}
    for snr in per_seed_grids[0]["by_snr"]:
        out["by_snr"][snr] = {
            m: agg_student_t([g["by_snr"][snr][m] for g in per_seed_grids])
            for m in ("throughput_mbps", "outage_rate", "drop_rate", "episode_return")
        }
    for snr in per_seed_grids[0]["ood"]:
        out["ood"][snr] = {}
        for fd in per_seed_grids[0]["ood"][snr]:
            out["ood"][snr][fd] = {
                m: agg_student_t([g["ood"][snr][fd][m] for g in per_seed_grids])
                for m in ("throughput_mbps", "outage_rate", "drop_rate", "episode_return")
            }
    return out


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--quick", action="store_true", help="fast smoke test")
    p.add_argument("--cache", type=Path, default=ROOT / "results" / "metrics" / "study1_softmax_cache.npz")
    p.add_argument("--timesteps", type=int, default=100_000)
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    p.add_argument("--test-episodes", type=int, default=15)
    p.add_argument("--jobs", type=int, default=min(4, mp.cpu_count()))
    p.add_argument("--resume", action="store_true", help="reuse finished PPO checkpoints")
    p.add_argument("--output", type=Path)
    return p.parse_args()


def main():
    args = parse_args()
    q = args.quick
    timesteps = 8_000 if q else args.timesteps
    seeds = args.seeds[:2] if q else args.seeds
    test_eps = 3 if q else args.test_episodes
    frontends = ("cnn1d_iq", "cnn2d_complex_stft") if q else FRONTENDS
    train_fe = "hybrid_cnn_transformer" if not q else "cnn1d_iq"

    cache_path = str(args.cache) if args.cache.exists() else None
    if cache_path is None:
        print("[WARN] study1_softmax_cache.npz not found -> using synthetic fallback (DO NOT use for paper!)")
    else:
        with np.load(cache_path) as z:
            avail = list(z["model_names"].tolist())
        frontends = tuple(f for f in frontends if f in avail)
        if train_fe not in frontends:
            train_fe = frontends[0]
        print(f"Using real Study 1 softmax cache: {cache_path} (frontends={frontends})")

    out_path = args.output or (
        ROOT / "results" / "metrics" / ("study3_metrics_quick.json" if q else "study3_metrics.json")
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    t_start = time.perf_counter()

    # 1. Interference-aware Max-Weight references across both penalty profiles
    mw_results = {}
    for profile in ("nominal", "mild"):
        mw_results[profile] = {}
        eval_fes = frontends if profile == "nominal" else (frontends[0],)
        oracle_cached = None
        for fe in eval_fes:
            mw_results[profile][fe] = {}
            for mode in OBS_MODES:
                if mode == "oracle" and oracle_cached is not None:
                    mw_results[profile][fe][mode] = oracle_cached
                    print(f"[max_weight] profile={profile} fe={fe} mode={mode} (reused)", flush=True)
                    continue
                grids = [
                    eval_policy_grid(
                        lambda env, obs, m=mode: max_weight_cognitive(env, m),
                        cache_path,
                        fe,
                        mode,
                        profile,
                        s,
                        test_eps,
                        eval_ood=(profile == "nominal"),
                    )
                    for s in seeds
                ]
                agg = aggregate_grid(grids)
                mw_results[profile][fe][mode] = agg
                if mode == "oracle":
                    oracle_cached = agg
                print(f"[max_weight] profile={profile} fe={fe} mode={mode} done", flush=True)

    # 2. PPO controllers across both penalty profiles (nominal: all frontends; mild: sensitivity check)
    ckpt_dir = ROOT / "results" / "checkpoints" / ("study3_quick" if q else "study3")
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    jobs = []
    for profile in ("nominal", "mild"):
        eval_fes = list(frontends) if profile == "nominal" else [frontends[0]]
        prof_steps = timesteps if profile == "nominal" else max(8_000 if q else 60_000, timesteps // 2)
        for mode in OBS_MODES:
            for s in seeds:
                jobs.append(
                    dict(
                        cache_path=cache_path,
                        train_frontend=train_fe if profile == "nominal" else frontends[0],
                        eval_frontends=eval_fes,
                        obs_mode=mode,
                        penalty_profile=profile,
                        seed=s,
                        timesteps=prof_steps,
                        test_episodes=test_eps,
                        eval_ood=(profile == "nominal"),
                        ckpt_dir=str(ckpt_dir),
                        resume=args.resume,
                    )
                )

    raw_runs = []
    with ProcessPoolExecutor(min(args.jobs, len(jobs)), mp_context=mp.get_context("spawn")) as pool:
        for res in pool.map(train_one_ppo, jobs):
            raw_runs.append(res)
            print(
                f"[ppo] profile={res['penalty_profile']:7s} mode={res['obs_mode']:14s} "
                f"seed={res['seed']} ({res['train_s']:.1f}s)",
                flush=True,
            )

    ppo_results = {}
    for profile in ("nominal", "mild"):
        ppo_results[profile] = {}
        eval_fes = frontends if profile == "nominal" else (frontends[0],)
        for fe in eval_fes:
            ppo_results[profile][fe] = {}
            for mode in OBS_MODES:
                matching = [
                    r["evals"][fe]
                    for r in raw_runs
                    if r["penalty_profile"] == profile and r["obs_mode"] == mode
                ]
                ppo_results[profile][fe][mode] = aggregate_grid(matching)

    wall_s = time.perf_counter() - t_start
    report = {
        "meta": {
            "quick": q,
            "used_real_study1_cache": cache_path is not None,
            "cache_path": cache_path,
            "seeds": seeds,
            "timesteps": timesteps,
            "test_episodes_per_seed": test_eps,
            "frontends": list(frontends),
            "train_frontend": train_fe,
            "penalty_profiles": PENALTY_PROFILES,
            "ci": "Student t: t(0.975, n_seeds - 1) * std(ddof=1) / sqrt(n_seeds)",
            "wall_time_s": wall_s,
            "host": f"{platform.platform()}, {mp.cpu_count()} CPUs",
        },
        "max_weight": mw_results,
        "ppo": ppo_results,
    }
    out_path.write_text(json.dumps(report, indent=2))
    print(f"Saved {out_path} in {wall_s:.1f}s")


if __name__ == "__main__":
    main()
