"""LEO multi-beam hopping and power allocation environment (SPEC.md, Section 3).

Slot order: the agent observes queues and current-slot channel gains (perfect CSI is
assumed), picks beams and powers, the queues are served, then new traffic arrives and
anything above the buffer size is dropped. Traffic and fading are drawn at ``reset`` and
never depend on the actions, so policies evaluated on the same seed face the same episode.

Values fixed by SPEC.md are tagged [SPEC]; the remaining ones are modelling choices.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations

import gymnasium as gym
import numpy as np

R_EARTH = 6371e3  # m [SPEC]
ALTITUDE = 550e3  # m [SPEC]
LIGHT_SPEED = 2.99792458e8  # m/s [SPEC]
BOLTZMANN = 1.380649e-23  # J/K

# Shadowed-Rician regimes (b0, m, Omega), Abdi et al. 2003 [SPEC 2.2]
SHADOWING = {
    "average": (0.126, 10.1, 0.835),
    "light": (0.158, 19.4, 1.29),
    "heavy": (0.063, 0.739, 8.97e-4),
}


@dataclass(frozen=True)
class EnvConfig:
    # Constraints and time base [SPEC]
    n_cells: int = 7
    max_beams: int = 3
    p_max_w: float = 40.0
    bandwidth_hz: float = 20e6
    n_slots: int = 100
    slot_s: float = 1.0
    cell_spacing_m: float = 60e3
    elevation_min_deg: float = 25.0
    elevation_max_deg: float = 85.0
    activation_threshold: float = 0.05
    # Link budget
    carrier_hz: float = 20e9  # [SPEC 2.1]
    tx_gain_dbi: float = 28.7  # aperture (eff. 0.6) whose -3 dB footprint is one 60 km cell at nadir
    rx_g_over_t_dbk: float = 3.9  # 15 cm terminal, eff. 0.6, T_sys of about 240 K
    other_losses_db: float = 4.0  # pointing, polarisation, scan, implementation
    zenith_gas_loss_db: float = 0.5  # scaled by 1 / sin(elevation)
    # Side-lobe coupling by distance between cells
    leak_adjacent_db: float = -12.0  # 60 km [SPEC]
    leak_second_db: float = -22.0  # 104 km
    leak_opposite_db: float = -25.0  # 120 km
    # Traffic: 2 urban hotspots, 3 medium, 2 low [SPEC]; cell 0 is the centre, 1-6 the ring
    # Total load set so that the nominal scenario sits just below what the baselines can serve.
    mean_rate_mbps: tuple = (28.0, 65.0, 65.0, 28.0, 10.0, 28.0, 10.0)
    burst_on: float = 1.8  # rate multipliers; the stationary mean is 1
    burst_off: float = 0.6
    p_on_to_off: float = 0.2
    p_off_to_on: float = 0.1
    packet_mbit: float = 0.012
    queue_max_mbit: float = 500.0
    traffic_ema: float = 0.3
    # Reward weights: throughput and drops are scaled by the nominal offered load
    w_thr: float = 1.0
    w_queue: float = 0.5
    w_drop: float = 1.0
    w_power: float = 0.1


HOTSPOT_CELLS = (1, 2)
LOW_CELLS = (4, 6)

# ``low_gain`` multiplies the low-traffic cells; ``low_add_mbps`` is added to them.
SCENARIOS = {
    "id": dict(regimes=("average", "light"), low_gain=1.0, low_add_mbps=0.0),
    # Literal SPEC reading: +50% of the cells' own traffic.
    "ood_hotspot": dict(regimes=("average", "light"), low_gain=1.5, low_add_mbps=0.0),
    "ood_heavy_shadowing": dict(regimes=("heavy",), low_gain=1.0, low_add_mbps=0.0),
    "ood_combined": dict(regimes=("heavy",), low_gain=1.5, low_add_mbps=0.0),
    # Extra, not in SPEC: the surge is 50% of a hotspot's rate.
    "ood_hotspot_strong": dict(regimes=("average", "light"), low_gain=1.0, low_add_mbps=32.5),
}

BEAM_SUBSETS = np.array(list(combinations(range(7), 3)))  # 35 x 3
N_DISCRETE_ACTIONS = 2 * len(BEAM_SUBSETS)


def cell_layout(spacing: float) -> np.ndarray:
    """Cell centres (7, 2) in metres: the centre cell, then the ring."""
    angles = np.deg2rad(60.0 * np.arange(6))
    ring = spacing * np.column_stack([np.cos(angles), np.sin(angles)])
    return np.vstack([np.zeros(2), ring])


def orbital_pass(cfg: EnvConfig) -> tuple[np.ndarray, np.ndarray]:
    """Slant range (m) and elevation (rad) of each cell, both (n_slots + 1, n_cells).

    Circular orbit over a spherical, non-rotating Earth. The cluster centre sees exactly
    elevation_min -> elevation_max -> elevation_min. At the true orbital rate that arc takes
    about 270 s, so fitting it into the 100 s episode of SPEC.md speeds the pass up.
    """
    r_orbit = R_EARTH + ALTITUDE

    def central_angle(elevation_deg):
        el = np.deg2rad(elevation_deg)
        return np.arccos(R_EARTH * np.cos(el) / r_orbit) - el

    cross = central_angle(cfg.elevation_max_deg)
    along_max = np.arccos(np.cos(central_angle(cfg.elevation_min_deg)) / np.cos(cross))
    along = np.linspace(-along_max, along_max, cfg.n_slots + 1)
    sat = r_orbit * np.column_stack(
        [np.cos(cross) * np.cos(along), np.cos(cross) * np.sin(along), np.full_like(along, np.sin(cross))]
    )
    offsets = cell_layout(cfg.cell_spacing_m)
    up = np.column_stack([np.full(len(offsets), R_EARTH), offsets])
    up /= np.linalg.norm(up, axis=1, keepdims=True)
    los = sat[:, None, :] - R_EARTH * up[None]
    slant = np.linalg.norm(los, axis=2)
    elevation = np.arcsin(np.einsum("tmi,mi->tm", los, up) / slant)
    return slant, elevation


def leakage_matrix(cfg: EnvConfig) -> np.ndarray:
    """leak[m, j]: share of beam j's power, relative to its own cell, that reaches cell m."""
    pos = cell_layout(cfg.cell_spacing_m)
    dist = np.linalg.norm(pos[:, None] - pos[None], axis=2) / cfg.cell_spacing_m
    leak_db = np.where(dist < 1.1, cfg.leak_adjacent_db, np.where(dist < 1.9, cfg.leak_second_db, cfg.leak_opposite_db))
    leak = 10.0 ** (leak_db / 10.0)
    np.fill_diagonal(leak, 0.0)
    return leak


def shadowed_rician_power(rng: np.random.Generator, b0, m, omega) -> np.ndarray:
    """|h|^2 samples: Nakagami-m line of sight plus Rayleigh scatter; the mean is omega + 2 b0."""
    b0, m, omega = np.broadcast_arrays(b0, m, omega)
    los = np.sqrt(rng.gamma(m, omega / m))
    sigma = np.sqrt(b0)
    return (los + sigma * rng.standard_normal(b0.shape)) ** 2 + (sigma * rng.standard_normal(b0.shape)) ** 2


class LEOBHPowerEnv(gym.Env):
    """Gymnasium environment with a 23-dimensional state.

    ``action_mode="continuous"``: Box(0, 1, (7,)). The K largest entries above 0.05 become
    active beams with P_m = P_max * a_m / max(1, sum of active a), so the agent may use less
    than the full budget.
    ``action_mode="discrete"``: Discrete(70). Action i uses subset ``i % 35``; i < 35 splits
    P_max equally, i >= 35 splits it in proportion to the queues.

    Classical baselines bypass the action encoding through ``step_powers``.
    """

    metadata = {"render_modes": []}

    def __init__(self, action_mode: str = "continuous", scenario: str = "id", config: EnvConfig | None = None):
        super().__init__()
        if action_mode not in ("continuous", "discrete"):
            raise ValueError(f"unknown action_mode: {action_mode!r}")
        if scenario not in SCENARIOS:
            raise ValueError(f"unknown scenario: {scenario!r}")
        self.cfg = cfg = config or EnvConfig()
        self.action_mode = action_mode
        self.scenario = scenario

        spec = SCENARIOS[scenario]
        self.nominal_rate = np.asarray(cfg.mean_rate_mbps, dtype=float)
        self.mean_rate = self.nominal_rate.copy()
        low = list(LOW_CELLS)
        self.mean_rate[low] = self.mean_rate[low] * spec["low_gain"] + spec["low_add_mbps"]
        self._regimes = np.array([SHADOWING[name] for name in spec["regimes"]])
        self._load_ref = self.nominal_rate.sum() * cfg.slot_s  # Mbit per slot, same in every scenario

        slant, elevation = orbital_pass(cfg)
        self.elevation_deg = np.rad2deg(elevation[:, 0])
        fspl_db = 20 * np.log10(4 * np.pi * slant * cfg.carrier_hz / LIGHT_SPEED)
        snr_per_watt_db = (
            cfg.tx_gain_dbi
            + cfg.rx_g_over_t_dbk
            - fspl_db
            - cfg.other_losses_db
            - cfg.zenith_gas_loss_db / np.sin(elevation)
            - 10 * np.log10(BOLTZMANN * cfg.bandwidth_hz)
        )
        self._mean_gain = 10.0 ** (snr_per_watt_db / 10.0)  # SNR per transmitted watt, before fading
        self.leak = leakage_matrix(cfg)

        self.observation_space = gym.spaces.Box(0.0, 1.0, shape=(3 * cfg.n_cells + 2,), dtype=np.float32)
        if action_mode == "continuous":
            self.action_space = gym.spaces.Box(0.0, 1.0, shape=(cfg.n_cells,), dtype=np.float32)
        else:
            self.action_space = gym.spaces.Discrete(N_DISCRETE_ACTIONS)

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        cfg, rng = self.cfg, self.np_random
        shape = (cfg.n_slots + 1, cfg.n_cells)

        # Each cell keeps one shadowing regime for the whole pass; fading is redrawn every slot.
        regime = self._regimes[rng.integers(len(self._regimes), size=cfg.n_cells)]
        fading = shadowed_rician_power(rng, *(np.broadcast_to(regime[:, k], shape) for k in range(3)))
        self._gain = self._mean_gain * fading

        on = np.empty(shape, dtype=bool)
        on[0] = rng.random(cfg.n_cells) < cfg.p_off_to_on / (cfg.p_off_to_on + cfg.p_on_to_off)
        flips = rng.random(shape)
        for t in range(1, len(on)):
            on[t] = np.where(on[t - 1], flips[t] >= cfg.p_on_to_off, flips[t] < cfg.p_off_to_on)
        rate = self.mean_rate * np.where(on, cfg.burst_on, cfg.burst_off)
        self._arrivals = cfg.packet_mbit * rng.poisson(rate * cfg.slot_s / cfg.packet_mbit)

        self.t = 0
        self.queue = np.minimum(self._arrivals[0], cfg.queue_max_mbit)
        self.recent_traffic = self._arrivals[0] / cfg.slot_s
        return self._get_obs(), {}

    @property
    def gain(self) -> np.ndarray:
        """SNR per transmitted watt of each cell in the current slot."""
        return self._gain[self.t]

    def _get_obs(self) -> np.ndarray:
        cfg = self.cfg
        snr_db = 10 * np.log10(self.gain * cfg.p_max_w + 1e-12)
        obs = np.concatenate(
            [
                self.queue / cfg.queue_max_mbit,
                self.recent_traffic / (cfg.burst_on * self.nominal_rate.max()),
                (snr_db + 10.0) / 45.0,  # -10 dB -> 0, 35 dB -> 1
                [self.elevation_deg[self.t] / 90.0, self.t / cfg.n_slots],
            ]
        )
        return np.clip(obs, 0.0, 1.0).astype(np.float32)

    def decode_action(self, action) -> np.ndarray:
        """Map an agent action to transmit powers in watts, shape (7,)."""
        cfg = self.cfg
        powers = np.zeros(cfg.n_cells)
        if self.action_mode == "continuous":
            a = np.clip(np.asarray(action, dtype=float), 0.0, 1.0)
            active = np.argsort(-a, kind="stable")[: cfg.max_beams]
            active = active[a[active] > cfg.activation_threshold]
            powers[active] = cfg.p_max_w * a[active] / max(1.0, a[active].sum())
        else:
            profile, subset = divmod(int(action), len(BEAM_SUBSETS))
            active = BEAM_SUBSETS[subset]
            weights = np.ones(len(active)) if profile == 0 else self.queue[active] + 1e-6
            powers[active] = cfg.p_max_w * weights / weights.sum()
        return powers

    def rates_mbps(self, powers: np.ndarray) -> np.ndarray:
        """Shannon rate of each cell in the current slot; Study 3 can override this for an interferer."""
        interference = self.gain * (self.leak @ powers)
        sinr = self.gain * powers / (1.0 + interference)
        return self.cfg.bandwidth_hz * np.log2(1.0 + sinr) / 1e6

    def step(self, action):
        return self.step_powers(self.decode_action(action))

    def step_powers(self, powers: np.ndarray):
        cfg = self.cfg
        powers = np.asarray(powers, dtype=float)
        if (
            (powers < 0).any()
            or np.count_nonzero(powers) > cfg.max_beams
            or powers.sum() > cfg.p_max_w * (1 + 1e-6)
        ):
            raise ValueError(f"infeasible power allocation: {powers}")

        delivered = np.minimum(self.rates_mbps(powers) * cfg.slot_s, self.queue)
        arrivals = self._arrivals[self.t + 1]
        backlog = self.queue - delivered + arrivals
        self.queue = np.minimum(backlog, cfg.queue_max_mbit)
        dropped = backlog - self.queue
        self.recent_traffic += cfg.traffic_ema * (arrivals / cfg.slot_s - self.recent_traffic)
        self.t += 1

        power = powers.sum()
        reward = (
            cfg.w_thr * delivered.sum() / self._load_ref
            - cfg.w_queue * self.queue.mean() / cfg.queue_max_mbit
            - cfg.w_drop * dropped.sum() / self._load_ref
            - cfg.w_power * power / cfg.p_max_w
        )
        info = {
            "delivered_mbit": delivered.sum(),
            "arrived_mbit": arrivals.sum(),
            "dropped_mbit": dropped.sum(),
            "mean_queue_mbit": self.queue.mean(),
            "energy_j": power * cfg.slot_s,
        }
        # A pass ends because time runs out, hence truncation rather than termination.
        return self._get_obs(), float(reward), False, self.t >= cfg.n_slots, info
