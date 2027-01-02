"""Cognitive LEO multi-beam environment coupling Study 1 DL sensing with Study 2 RL control.

Scenario (SPEC.md, Section 4):
  Non-cooperative external interferers appear dynamically on 1-2 ground cells per slot with
  an unknown modulation class c in {0..7} (Study 1's Satellite & NTN Modulation Set).
  An energy detector flags which cells contain interference, while Study 1's calibrated DL
  classifier estimates the interferer modulation class from noisy IQ/STFT frames.

  Each interferer class maps causally to one of 3 physical impact tiers:
    - Tier 1 (0: BPSK, 7: GMSK): mild narrowband constant-envelope -> -3 dB SINR penalty.
    - Tier 2 (1: QPSK, 2: 8PSK): moderate co-channel phase interferer -> -7 dB SINR penalty.
    - Tier 3 (3: 16APSK, 4: 32APSK, 5: 16QAM, 6: 64QAM): severe broadband high-PAPR ->
      -14 dB SINR penalty PLUS hard link outage (0 delivered rate) if illuminated with
      beam power P_m < guard_power_w (default 18 W).

  Penalty numbers are parameterized modeling assumptions (not field-measured constants).
  Two profiles are provided for sensitivity analysis:
    - "nominal": (3.0, 7.0, 14.0) dB, guard_power_w = 18.0 W
    - "mild":    (2.0, 5.0, 10.0) dB, guard_power_w = 16.0 W
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import gymnasium as gym
import numpy as np

from src.study2_rl.leo_beam_env import BEAM_SUBSETS, EnvConfig, LEOBHPowerEnv

# Exact class -> tier index (0=Tier1, 1=Tier2, 2=Tier3) matching SPEC.md Section 2.3 & 4
CLASS_TO_TIER = np.array([0, 1, 1, 2, 2, 2, 2, 0], dtype=np.int64)
TIER_CLASS_MASK = np.array(
    [
        [1, 0, 0, 0, 0, 0, 0, 1],  # Tier 1: BPSK (0), GMSK (7)
        [0, 1, 1, 0, 0, 0, 0, 0],  # Tier 2: QPSK (1), 8PSK (2)
        [0, 0, 0, 1, 1, 1, 1, 0],  # Tier 3: 16APSK (3), 32APSK (4), 16QAM (5), 64QAM (6)
    ],
    dtype=np.float64,
)
LOG8 = math.log(8.0)

PENALTY_PROFILES = {
    "nominal": {"penalties_db": (3.0, 7.0, 14.0), "guard_power_w": 18.0},
    "mild": {"penalties_db": (2.0, 5.0, 10.0), "guard_power_w": 16.0},
}


@dataclass(frozen=True)
class CognitiveConfig:
    penalty_profile: str = "nominal"
    n_interfered_cells: int = 2
    p_stay: float = 0.70  # temporal persistence of interferer cell/class
    w_outage: float = 0.35  # explicit penalty per beam hitting Tier-3 outage


class SoftmaxCacheSampler:
    """Draws real calibrated test softmax vectors from Study 1's `study1_softmax_cache.npz`.

    If `cache_path` is None or missing (e.g. unit test before Study 1 GPU run), falls back
    to a clearly flagged synthetic Dirichlet-like confusion model so smoke tests still run.
    """

    def __init__(self, cache_path: Path | str | None, model_name: str):
        self.model_name = model_name
        self.is_real = False
        self._id_buckets: dict[tuple[int, int], np.ndarray] = {}
        self._ood_buckets: dict[tuple[int, int, int], np.ndarray] = {}
        self.available_snrs: list[int] = []
        self.available_ood_fds: list[int] = []

        if cache_path is not None and Path(cache_path).exists():
            with np.load(cache_path) as z:
                key = f"probs__{model_name}"
                ood_key = f"ood_probs__{model_name}"
                if key not in z:
                    raise KeyError(f"Model {model_name!r} not found in {cache_path}")
                probs = z[key].astype(np.float64)
                snrs = z["snr_db"].astype(int)
                ys = z["true_class"].astype(int)
                self.available_snrs = sorted(set(snrs.tolist()))
                for s in self.available_snrs:
                    for c in range(8):
                        m = (snrs == s) & (ys == c)
                        if m.any():
                            self._id_buckets[(s, c)] = probs[m]

                if ood_key in z:
                    ood_probs = z[ood_key].astype(np.float64)
                    ood_snrs = z["ood_snr_db"].astype(int)
                    ood_ys = z["ood_true_class"].astype(int)
                    ood_fds = z["ood_fd_hz"].astype(int)
                    self.available_ood_fds = sorted(set(ood_fds.tolist()))
                    for fd in self.available_ood_fds:
                        for s in sorted(set(ood_snrs.tolist())):
                            for c in range(8):
                                m = (ood_fds == fd) & (ood_snrs == s) & (ood_ys == c)
                                if m.any():
                                    self._ood_buckets[(fd, s, c)] = ood_probs[m]
            self.is_real = True

    def sample(self, rng: np.random.Generator, snr_db: int, true_class: int, fd_hz: int | None = None) -> np.ndarray:
        """Return one calibrated 8-class probability vector."""
        if self.is_real:
            if fd_hz is not None:
                arr = self._ood_buckets[(int(fd_hz), int(snr_db), int(true_class))]
            else:
                arr = self._id_buckets[(int(snr_db), int(true_class))]
            return arr[int(rng.integers(len(arr)))]

        # Synthetic fallback ONLY when cache does not exist yet (for local dry-runs)
        acc = float(np.clip(0.20 + 0.045 * (snr_db + 8.0), 0.18, 0.94))
        if fd_hz is not None:
            acc = max(0.18, acc - 0.06 * (fd_hz / 1000.0))
        logits = rng.normal(0.0, 0.8, size=8)
        logits[true_class] += 2.2 * acc / max(1.0 - acc, 0.15)
        e = np.exp(logits - logits.max())
        return e / e.sum()


def probs_to_tier_belief(probs: np.ndarray) -> tuple[np.ndarray, float]:
    """Aggregate 8-class calibrated softmax into 3-tier belief + normalized entropy."""
    p = np.clip(probs, 1e-12, 1.0)
    p = p / p.sum()
    tier_b = TIER_CLASS_MASK @ p  # shape (3,)
    entropy = float(-(p * np.log(p)).sum() / LOG8)
    return tier_b.astype(np.float32), entropy


class CognitiveLEOEnv(LEOBHPowerEnv):
    """LEO multi-beam env with non-cooperative external interferers classified by Study 1.

    Observation space (51 dims):
      - Base Study 2 state (23 dims)
      - Per-cell interference sensing features (7 x 4 = 28 dims):
        [belief_tier1, belief_tier2, belief_tier3, norm_entropy] per cell
        (all zeros on interference-free cells).

    `obs_mode`:
      - "oracle":         exact one-hot true tier, entropy = 0.
      - "hard_decision":  one-hot tier of argmax_c p_hat, entropy = 0 (discards uncertainty).
      - "softmax_belief": aggregated 3-tier calibrated probabilities + normalized entropy.
    """

    def __init__(
        self,
        sampler: SoftmaxCacheSampler,
        obs_mode: str = "softmax_belief",
        sensing_snrs: tuple[int, ...] = (-6, -2, 2, 6, 10),
        sensing_fd_hz: int | None = None,
        cog_cfg: CognitiveConfig | None = None,
        scenario: str = "id",
        config: EnvConfig | None = None,
    ):
        super().__init__(action_mode="continuous", scenario=scenario, config=config)
        if obs_mode not in ("oracle", "hard_decision", "softmax_belief"):
            raise ValueError(f"unknown obs_mode: {obs_mode!r}")
        self.sampler = sampler
        self.obs_mode = obs_mode
        self.sensing_snrs = tuple(int(s) for s in sensing_snrs)
        self.sensing_fd_hz = sensing_fd_hz
        self.cog = cog_cfg or CognitiveConfig()
        prof = PENALTY_PROFILES[self.cog.penalty_profile]
        self.penalties_db = np.array(prof["penalties_db"], dtype=np.float64)
        self.penalties_lin = 10.0 ** (-self.penalties_db / 10.0)
        self.guard_power_w = float(prof["guard_power_w"])

        base_dim = 3 * self.cfg.n_cells + 2
        self.observation_space = gym.spaces.Box(
            0.0, 1.0, shape=(base_dim + 4 * self.cfg.n_cells,), dtype=np.float32
        )
        # Precompute candidate power matrix (140, 7) for fast vectorized Max-Weight
        cands = []
        p_max = self.cfg.p_max_w
        p_guard = self.guard_power_w
        p_rem = (p_max - p_guard) / 2.0
        for cells in BEAM_SUBSETS:
            p = np.zeros(self.cfg.n_cells, dtype=np.float64)
            p[cells] = p_max / len(cells)
            cands.append(p)
            if p_rem > 0:
                for boost_idx in range(len(cells)):
                    pb = np.zeros(self.cfg.n_cells, dtype=np.float64)
                    for j, c in enumerate(cells):
                        pb[c] = p_guard if j == boost_idx else p_rem
                    cands.append(pb)
        self._mw_cands = np.asarray(cands, dtype=np.float64)  # (140, 7)

        # Per-episode interferer trajectories (pre-sampled at reset so all policies see identical episodes)
        self._intf_class = np.full((self.cfg.n_slots + 1, self.cfg.n_cells), -1, dtype=np.int64)
        self._intf_probs = np.zeros((self.cfg.n_slots + 1, self.cfg.n_cells, 8), dtype=np.float32)

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed, options=options)
        rng = self.np_random
        n_slots, n_cells = self.cfg.n_slots, self.cfg.n_cells
        self._intf_class = np.full((n_slots + 1, n_cells), -1, dtype=np.int64)
        self._intf_probs = np.zeros((n_slots + 1, n_cells, 8), dtype=np.float32)

        # Pick episode sensing SNR (fixed per episode if len == 1, mixed during training)
        ep_snr = int(self.sensing_snrs[int(rng.integers(len(self.sensing_snrs)))])
        self.current_sensing_snr = ep_snr

        # Sample interferer cells & classes with temporal persistence across the pass
        active_cells = rng.choice(n_cells, size=self.cog.n_interfered_cells, replace=False)
        active_classes = rng.integers(0, 8, size=self.cog.n_interfered_cells)
        for t in range(n_slots + 1):
            if t > 0:
                for i in range(self.cog.n_interfered_cells):
                    if rng.random() > self.cog.p_stay:
                        # Move interferer to a free cell and redraw class
                        others = [c for c in range(n_cells) if c not in active_cells or c == active_cells[i]]
                        active_cells[i] = int(rng.choice(others))
                        active_classes[i] = int(rng.integers(0, 8))
            for cell, cls in zip(active_cells, active_classes):
                self._intf_class[t, cell] = int(cls)
                self._intf_probs[t, cell] = self.sampler.sample(rng, ep_snr, int(cls), self.sensing_fd_hz)

        return self._get_obs(), {}

    def current_interferer_tiers(self) -> np.ndarray:
        """Return array shape (7,) with -1 for clean cell or {0, 1, 2} for Tier 1/2/3."""
        cls = self._intf_class[self.t]
        return np.where(cls >= 0, CLASS_TO_TIER[np.maximum(cls, 0)], -1)

    def current_sensing_matrix(self) -> np.ndarray:
        """Return (7, 4) sensing features according to `self.obs_mode`."""
        mat = np.zeros((self.cfg.n_cells, 4), dtype=np.float32)
        cls = self._intf_class[self.t]
        for m in range(self.cfg.n_cells):
            if cls[m] < 0:
                continue
            if self.obs_mode == "oracle":
                tier = int(CLASS_TO_TIER[cls[m]])
                mat[m, tier] = 1.0
                mat[m, 3] = 0.0
            elif self.obs_mode == "hard_decision":
                pred_cls = int(np.argmax(self._intf_probs[self.t, m]))
                tier = int(CLASS_TO_TIER[pred_cls])
                mat[m, tier] = 1.0
                mat[m, 3] = 0.0
            else:  # softmax_belief
                tb, ent = probs_to_tier_belief(self._intf_probs[self.t, m])
                mat[m, :3] = tb
                mat[m, 3] = ent
        return mat

    def _get_obs(self) -> np.ndarray:
        base = super()._get_obs()
        sens = self.current_sensing_matrix().reshape(-1)
        return np.concatenate([base, sens]).astype(np.float32)

    def rates_for_tiers(self, powers: np.ndarray, tiers: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Compute Shannon rates (Mbps) and Tier-3 outage mask given beam powers & interferer tiers."""
        interference = self.gain * (self.leak @ powers)
        sinr = self.gain * powers / (1.0 + interference)

        # Apply external co-channel interferer SINR penalty
        penalty = np.ones(self.cfg.n_cells, dtype=np.float64)
        mask = tiers >= 0
        penalty[mask] = self.penalties_lin[tiers[mask]]
        sinr_eff = sinr * penalty

        # Hard link outage on Tier-3 cells illuminated below protective guard power
        outage = (tiers == 2) & (powers > 1e-6) & (powers < self.guard_power_w)
        rates = self.cfg.bandwidth_hz * np.log2(1.0 + sinr_eff) / 1e6
        rates = np.where(outage, 0.0, rates)
        return rates, outage

    def rates_mbps(self, powers: np.ndarray) -> np.ndarray:
        rates, _ = self.rates_for_tiers(powers, self.current_interferer_tiers())
        return rates

    def step_powers(self, powers: np.ndarray):
        powers = np.asarray(powers, dtype=float)
        tiers = self.current_interferer_tiers()
        _, outage = self.rates_for_tiers(powers, tiers)
        illuminated_intf = (tiers >= 0) & (powers > 1e-6)

        obs, reward, terminated, truncated, info = super().step_powers(powers)
        n_outage = int(outage.sum())
        n_illum_intf = int(illuminated_intf.sum())
        n_illum = int((powers > 1e-6).sum())

        reward -= self.cog.w_outage * (n_outage / max(self.cfg.max_beams, 1))
        info["outage_beams"] = n_outage
        info["illuminated_beams"] = n_illum
        info["illuminated_intf_beams"] = n_illum_intf
        return obs, float(reward), terminated, truncated, info


# --- Vectorized Interference-Aware Max-Weight References for Study 3 ---
def max_weight_cognitive(env: CognitiveLEOEnv, mode: str) -> np.ndarray:
    """Vectorized interference-aware Max-Weight reference (oracle, hard_decision, or softmax_belief).

    Evaluates all 140 candidate power vectors simultaneously in NumPy (~30x faster than Python loops).
    """
    P = env._mw_cands  # (C, 7)
    gain = env.gain[None, :]  # (1, 7)
    interf = gain * (P @ env.leak.T)  # (C, 7)
    sinr = (gain * P) / (1.0 + interf)  # (C, 7)
    active = P > 1e-6  # (C, 7)
    q = env.queue[None, :]  # (1, 7)
    bw_slot = (env.cfg.bandwidth_hz / 1e6) * env.cfg.slot_s
    outage_cost = env.cog.w_outage * env.cfg.queue_max_mbit * 0.25

    sens = env.current_sensing_matrix()
    true_tiers = env.current_interferer_tiers()

    if mode in ("oracle", "hard_decision"):
        est_tiers = true_tiers if mode == "oracle" else np.where(true_tiers >= 0, np.argmax(sens[:, :3], axis=1), -1)
        pen = np.ones((1, env.cfg.n_cells), dtype=np.float64)
        mask = est_tiers >= 0
        pen[0, mask] = env.penalties_lin[est_tiers[mask]]
        outage = (est_tiers[None, :] == 2) & active & (P < env.guard_power_w)
        rates = np.where(outage, 0.0, bw_slot * np.log2(1.0 + sinr * pen))
        delivered = np.minimum(rates, q)
        scores = (delivered * q).sum(axis=1) - outage_cost * outage.sum(axis=1)
        return P[int(np.argmax(scores))]

    # softmax_belief: exact expectation over per-cell tier beliefs (vectorized across all C candidates)
    present = (true_tiers >= 0)[None, :]  # (1, 7)
    beliefs = sens[:, :3].astype(np.float64)  # (7, 3)

    # Clean cells contribution
    clean_deliv = np.minimum(bw_slot * np.log2(1.0 + sinr), q)
    exp_deliv = np.where(present, 0.0, clean_deliv)
    exp_outage = np.zeros_like(P)

    # Interfered cells expected delivery & expected Tier-3 outage across tiers 0, 1, 2
    for t_idx in range(3):
        bt = beliefs[:, t_idx][None, :]  # (1, 7)
        if t_idx == 2:
            below_guard = active & (P < env.guard_power_w)
            exp_outage += np.where(present & below_guard, bt, 0.0)
            r_t = np.where(below_guard, 0.0, bw_slot * np.log2(1.0 + sinr * env.penalties_lin[t_idx]))
        else:
            r_t = bw_slot * np.log2(1.0 + sinr * env.penalties_lin[t_idx])
        exp_deliv += np.where(present, bt * np.minimum(r_t, q), 0.0)

    scores = (exp_deliv * q).sum(axis=1) - outage_cost * exp_outage.sum(axis=1)
    return P[int(np.argmax(scores))]
