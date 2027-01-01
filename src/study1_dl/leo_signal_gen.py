"""LEO Ka-band narrowband IQ generator for Study 1 (SPEC.md, Sections 2.1-2.3).

Chain per frame: random symbols -> RRC (or GMSK) waveform with random fractional
timing offset -> residual Doppler + Doppler rate + random phase -> block
Shadowed-Rician gain (Abdi 2003) -> AWGN -> RMS normalisation -> (2, 1024) float32.

SNR reference (`snr_ref`)
  "mean" (default): noise is calibrated on the average faded power E|h|^2 of the frame's
      shadowing regime, so a deep fade lowers that frame's instantaneous SNR. The SNR
      label is therefore the average SNR, as usual for fading channels.
  "frame": noise is calibrated on the power of each faded frame. The gain is constant
      within a frame, so its amplitude cancels and fading adds only a random phase.

Run `python leo_signal_gen.py` to execute the numerical sanity checks.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch

# --- Orbit and link constants (SPEC 2.1) ---
R_E, MU, H_SAT = 6371e3, 3.986004418e14, 550e3
C_LIGHT, F_C = 2.99792458e8, 20e9
FS, SPS, N_SAMPLES = 50e3, 4, 1024
ROLLOFF, SPAN, GMSK_BT = 0.25, 8, 0.3
FD_ID_MAX = 2.5e3
FD_RATE_RANGE = (0.5e3, 6.0e3)
OOD_FD_HZ = (3000, 4000, 5000, 6000)
OOD_SNRS = (4, 10)
SNR_GRID = tuple(range(-10, 17, 2))

CLASS_NAMES = ("BPSK", "QPSK", "8PSK", "16APSK", "32APSK", "16QAM", "64QAM", "GMSK")
NUM_CLASSES = len(CLASS_NAMES)

# Abdi et al. 2003 parameters: (b0, m, Omega); E|h|^2 = 2*b0 + Omega
SHADOWING = {
    "average": (0.126, 10.1, 0.835),
    "light": (0.158, 19.4, 1.29),
    "heavy": (0.063, 0.739, 8.97e-4),
}
DEFAULT_MIX = ("average", "light")

# Independent generator seeds: no frame is shared between splits.
SPLIT_SEEDS = {"train": 101, "val": 202, "test_id": 303, "test_ood": 404}


# --- Orbital geometry (used for checks and for the system-model section) ---
def slant_range(el_deg: torch.Tensor) -> torch.Tensor:
    s = R_E * torch.sin(torch.deg2rad(el_deg))
    return torch.sqrt(s**2 + H_SAT**2 + 2 * R_E * H_SAT) - s


def zenith_pass(t: torch.Tensor):
    """Gross Doppler [Hz] and Doppler rate [Hz/s] of a zenith pass, non-rotating Earth."""
    r = R_E + H_SAT
    w = math.sqrt(MU / r**3)
    d = torch.sqrt(R_E**2 + r**2 - 2 * R_E * r * torch.cos(w * t))
    d1 = R_E * r * w * torch.sin(w * t) / d
    d2 = (R_E * r * w**2 * torch.cos(w * t) - d1**2) / d
    return -d1 * F_C / C_LIGHT, -d2 * F_C / C_LIGHT


# --- Constellations ---
def _rings(spec) -> torch.Tensor:
    pts = [r * torch.exp(1j * (2 * math.pi * torch.arange(n, dtype=torch.float64) / n + ph))
           for n, r, ph in spec]
    return torch.cat(pts)


def constellation(name: str) -> torch.Tensor:
    """Unit-average-energy constellation points (complex128)."""
    if name == "BPSK":
        c = torch.tensor([1.0 + 0j, -1.0 + 0j], dtype=torch.complex128)
    elif name == "QPSK":
        c = _rings([(4, 1.0, math.pi / 4)])
    elif name == "8PSK":
        c = _rings([(8, 1.0, 0.0)])
    elif name == "16APSK":
        c = _rings([(4, 1.0, math.pi / 4), (12, 2.85, math.pi / 12)])
    elif name == "32APSK":
        c = _rings([(4, 1.0, math.pi / 4), (12, 2.84, math.pi / 12), (16, 5.27, 0.0)])
    elif name in ("16QAM", "64QAM"):
        k = 4 if name == "16QAM" else 8
        lv = torch.arange(-(k - 1), k, 2, dtype=torch.float64)
        c = torch.complex(lv.repeat_interleave(k), lv.repeat(k))
    else:
        raise ValueError(f"{name} has no linear constellation")
    return c / torch.sqrt((c.abs() ** 2).mean())


# --- Pulse shaping ---
def rrc_pulse(t: torch.Tensor, a: float = ROLLOFF) -> torch.Tensor:
    """Root-raised-cosine pulse at times t (in symbols), truncated to SPAN symbols.

    Normalised so that the samples at rate SPS have unit energy.
    """
    num = torch.sin(math.pi * t * (1 - a)) + 4 * a * t * torch.cos(math.pi * t * (1 + a))
    den = math.pi * t * (1 - (4 * a * t) ** 2)
    zero, sing = t.abs() < 1e-8, (t.abs() - 1 / (4 * a)).abs() < 1e-8
    g = num / torch.where(zero | sing, torch.ones_like(den), den)
    g = torch.where(zero, torch.full_like(g, 1 - a + 4 * a / math.pi), g)
    s = a / math.sqrt(2) * ((1 + 2 / math.pi) * math.sin(math.pi / (4 * a))
                            + (1 - 2 / math.pi) * math.cos(math.pi / (4 * a)))
    g = torch.where(sing, torch.full_like(g, s), g)
    return torch.where(t.abs() <= SPAN / 2, g, torch.zeros_like(g)) / math.sqrt(SPS)


def _gmsk_q(t: torch.Tensor) -> torch.Tensor:
    """GMSK phase pulse, rising 0 -> 1 (closed-form integral of the Gaussian pulse)."""
    sigma = math.sqrt(math.log(2)) / (2 * math.pi * GMSK_BT)

    def g(u):
        z = u / sigma
        cdf = 0.5 * (1 + torch.erf(z / math.sqrt(2)))
        return u * cdf + sigma * torch.exp(-z**2 / 2) / math.sqrt(2 * math.pi)

    return g(t + 0.5) - g(t - 0.5)


_HALF = (SPAN // 2 + 1) * SPS  # filter half-length in samples, with room for the offset


def _filter_symbols(sym: torch.Tensor, taps: torch.Tensor) -> torch.Tensor:
    """Upsample `sym` (B, K) by SPS and filter with per-frame taps; returns (B, N)."""
    b, k = sym.shape
    up = torch.zeros(b, k * SPS, dtype=sym.dtype)
    up[:, ::SPS] = sym
    win = up.unfold(1, 2 * _HALF + 1, 1)[:, :N_SAMPLES]        # (B, N, 2*HALF+1)
    return torch.einsum("bnj,bj->bn", win, taps.flip(1).to(sym.dtype))


def baseband(class_idx: int, n: int, g: torch.Generator, return_symbols: bool = False):
    """Clean unit-power waveforms (n, 1024), complex128, with random timing offset."""
    k = (N_SAMPLES + 2 * _HALF) // SPS + 1
    tau = torch.rand(n, 1, dtype=torch.float64, generator=g)    # offset in symbols
    t = torch.arange(-_HALF, _HALF + 1, dtype=torch.float64)[None] / SPS - tau
    name = CLASS_NAMES[class_idx]
    if name == "GMSK":
        bits = 2.0 * torch.randint(0, 2, (n, k), generator=g).double() - 1
        dq = _gmsk_q(t) - _gmsk_q(t - 1 / SPS)                  # phase step per sample
        x = torch.exp(1j * torch.cumsum(math.pi / 2 * _filter_symbols(bits, dq), dim=1))
        sym = bits
    else:
        c = constellation(name)
        sym = c[torch.randint(0, len(c), (n, k), generator=g)]
        # SPS factor restores unit average power after upsampling with a unit-energy pulse
        x = _filter_symbols(sym, rrc_pulse(t)) * math.sqrt(SPS)
    return (x, sym, tau) if return_symbols else x


# --- Channel ---
def shadowed_rician(regime: str, n: int, g: torch.Generator) -> torch.Tensor:
    """Complex gains: Nakagami-m LOS amplitude plus complex Gaussian scatter."""
    b0, m, om = SHADOWING[regime]
    los = torch.sqrt(torch._standard_gamma(torch.full((n,), m, dtype=torch.float64),
                                           generator=g) * om / m)
    sc = math.sqrt(b0) * torch.randn(n, 2, dtype=torch.float64, generator=g)
    phi = 2 * math.pi * torch.rand(n, dtype=torch.float64, generator=g)
    return los * torch.exp(1j * phi) + torch.complex(sc[:, 0], sc[:, 1])


def apply_doppler(x: torch.Tensor, fd: torch.Tensor, rate: torch.Tensor,
                  phi0: torch.Tensor) -> torch.Tensor:
    t = torch.arange(x.shape[1], dtype=torch.float64)[None] / FS
    return x * torch.exp(1j * (phi0[:, None] + 2 * math.pi * fd[:, None] * t
                               + math.pi * rate[:, None] * t**2))


def _sign(n: int, g: torch.Generator) -> torch.Tensor:
    return 2.0 * torch.randint(0, 2, (n,), generator=g).double() - 1


def _noise_sigma(x, snr_db: float, pick, mix, snr_ref: str) -> torch.Tensor:
    """Per-frame noise std per real dimension, shape (n, 1)."""
    if snr_ref == "frame":
        p_sig = (x.abs() ** 2).mean(1, keepdim=True)
    else:
        mean_gain = torch.tensor([2 * SHADOWING[r][0] + SHADOWING[r][2] for r in mix],
                                 dtype=torch.float64)
        p_sig = mean_gain[pick][:, None]
    return torch.sqrt(p_sig * 10 ** (-snr_db / 10) / 2)


def make_frames(class_idx: int, snr_db: float, n: int, g: torch.Generator,
                fd_abs: float | None = None, mix=DEFAULT_MIX, snr_ref: str = "mean"):
    """Return (iq float32 (n, 2, 1024), signed fd [Hz], signed rate [Hz/s])."""
    if snr_ref not in ("frame", "mean"):
        raise ValueError(f"unknown snr_ref {snr_ref!r}")
    x = baseband(class_idx, n, g)
    mag = (FD_ID_MAX * torch.rand(n, dtype=torch.float64, generator=g) if fd_abs is None
           else torch.full((n,), float(fd_abs), dtype=torch.float64))
    fd = mag * _sign(n, g)
    lo, hi = FD_RATE_RANGE
    rate = (lo + (hi - lo) * torch.rand(n, dtype=torch.float64, generator=g)) * _sign(n, g)
    phi0 = 2 * math.pi * torch.rand(n, dtype=torch.float64, generator=g)
    x = apply_doppler(x, fd, rate, phi0)

    pick = torch.randint(0, len(mix), (n,), generator=g)
    gains = torch.stack([shadowed_rician(r, n, g) for r in mix])[pick, torch.arange(n)]
    x = x * gains[:, None]

    sigma = _noise_sigma(x, snr_db, pick, mix, snr_ref)
    noise = torch.randn(n, 2, N_SAMPLES, dtype=torch.float64, generator=g)
    y = x + sigma * torch.complex(noise[:, 0], noise[:, 1])
    y = y / torch.sqrt((y.abs() ** 2).mean(1, keepdim=True) + 1e-12)
    return torch.stack([y.real, y.imag], 1).float(), fd.float(), rate.float()


@dataclass
class FrameSet:
    x: torch.Tensor      # (N, 2, 1024) float32, unit RMS
    y: torch.Tensor      # (N,) int64 class index
    snr: torch.Tensor    # (N,) int64, dB
    fd: torch.Tensor     # (N,) float32, signed residual Doppler [Hz]
    rate: torch.Tensor   # (N,) float32, signed Doppler rate [Hz/s]

    def __len__(self):
        return len(self.y)


def _collect(cells, n: int, g: torch.Generator, **kw) -> FrameSet:
    xs, ys, ss, fs, rs = [], [], [], [], []
    for cls, snr, fd_abs in cells:
        x, fd, rate = make_frames(cls, snr, n, g, fd_abs=fd_abs, **kw)
        xs.append(x), fs.append(fd), rs.append(rate)
        ys.append(torch.full((n,), cls)), ss.append(torch.full((n,), snr))
    return FrameSet(*(torch.cat(v) for v in (xs, ys, ss, fs, rs)))


def make_split(split: str, n_per_cell: int, **kw) -> FrameSet:
    """Build one split; `n_per_cell` is frames per class per SNR (per |fd| bin if OOD).

    OOD frames are divided evenly between the two OOD SNRs, so a class has
    `n_per_cell` frames in each |fd| bin in total.
    """
    g = torch.Generator().manual_seed(SPLIT_SEEDS[split])
    if split == "test_ood":
        cells = [(c, s, f) for f in OOD_FD_HZ for s in OOD_SNRS for c in range(NUM_CLASSES)]
        return _collect(cells, max(1, n_per_cell // len(OOD_SNRS)), g, **kw)
    cells = [(c, s, None) for s in SNR_GRID for c in range(NUM_CLASSES)]
    return _collect(cells, n_per_cell, g, **kw)


# --- Sanity checks ---
def sanity_check() -> None:
    g = torch.Generator().manual_seed(0)

    def check(name, value, ok):
        print(f"[{'ok' if ok else 'FAIL'}] {name}: {value}")
        if not ok:
            raise AssertionError(name)

    _, rate = zenith_pass(torch.linspace(-300, 300, 6001, dtype=torch.float64))
    check("peak |Doppler rate|, zenith pass, non-rotating Earth [Hz/s]",
          round(rate.abs().max().item(), 1), 6000 < rate.abs().max() < 7000)
    for el, d in ((90.0, 550e3), (20.0, None)):
        v = slant_range(torch.tensor(el, dtype=torch.float64)).item()
        check(f"slant range at {el:.0f} deg [km]", round(v / 1e3, 1), d is None or abs(v - d) < 1)

    for name in CLASS_NAMES[:-1]:
        c = constellation(name)
        e = (c.abs() ** 2).mean().item()
        check(f"{name}: {len(c)} distinct points, unit energy, zero mean", round(e, 6),
              abs(e - 1) < 1e-9 and c.mean().abs() < 1e-9
              and torch.cdist(torch.view_as_real(c), torch.view_as_real(c)).add(
                  torch.eye(len(c)) * 9).min() > 0.1)

    for i, name in enumerate(CLASS_NAMES):
        x = baseband(i, 400, g)
        p = (x.abs() ** 2).mean().item()
        spec = (torch.fft.fft(x * torch.hann_window(N_SAMPLES, dtype=torch.float64)).abs() ** 2).mean(0)
        f = torch.fft.fftfreq(N_SAMPLES, 1 / FS).abs()
        inb = (spec[f <= 7812.5].sum() / spec.sum()).item()
        check(f"{name}: mean power, fraction inside +-7.8125 kHz", (round(p, 3), round(inb, 4)),
              abs(p - 1) < 0.03 and inb > 0.99)
    dev = (baseband(7, 50, g).abs() - 1).abs().max().item()
    check("GMSK envelope deviation", f"{dev:.1e}", dev < 1e-9)

    # Matched filter at the known timing must return the transmitted 64QAM symbols.
    x, sym, tau = baseband(6, 50, g, return_symbols=True)
    t = torch.arange(-_HALF, _HALF + 1, dtype=torch.float64)[None] / SPS + tau
    k = torch.arange(20, 220)
    idx = (k * SPS)[None, :, None] + torch.arange(-_HALF, _HALF + 1)[None, None]
    rx = torch.einsum("bkj,bj->bk", x[:, idx[0]], rrc_pulse(t - 2 * tau).to(x.dtype)) / math.sqrt(SPS)
    off = _HALF // SPS
    evm = ((rx - sym[:, off + k]).abs() ** 2).mean().sqrt().item()
    check("64QAM matched-filter EVM (truncated RRC)", round(evm, 4), evm < 0.06)

    n = 200
    one = torch.ones(n, N_SAMPLES, dtype=torch.complex128)
    fd, r = torch.full((n,), 2000.0).double(), torch.full((n,), -5000.0).double()
    y = apply_doppler(one, fd, r, torch.zeros(n).double())
    inst = torch.angle(y[0, 1:] * y[0, :-1].conj()) * FS / (2 * math.pi)
    slope = ((inst[-1] - inst[0]) / (len(inst) - 1) * FS).item()
    check("instantaneous frequency start [Hz], slope [Hz/s]", (round(inst[0].item(), 1), round(slope, 1)),
          abs(inst[0] - 2000) < 1 and abs(slope + 5000) < 1)

    for reg, (b0, m, om) in SHADOWING.items():
        p = (shadowed_rician(reg, 400_000, g).abs() ** 2).mean().item()
        check(f"E|h|^2 {reg} (theory {2 * b0 + om:.4f})", round(p, 4), abs(p / (2 * b0 + om) - 1) < 0.01)

    # SNR from the out-of-band noise floor (|f| > 15 kHz contains noise only).
    for snr in (-10, 0, 16):
        z, _, _ = make_frames(1, snr, 400, g, snr_ref="frame")
        s = (torch.fft.fft(torch.complex(z[:, 0], z[:, 1]).to(torch.complex128)
                           * torch.hann_window(N_SAMPLES, dtype=torch.float64)).abs() ** 2).mean(0)
        nf = s[torch.fft.fftfreq(N_SAMPLES, 1 / FS).abs() > 15e3].mean()
        est = 10 * math.log10((s.mean() / nf - 1).item())
        check(f"measured SNR for {snr} dB", round(est, 2), abs(est - snr) < 0.3)

    # With snr_ref="frame" every faded frame has the same SNR; with "mean" fades lower it.
    gain = shadowed_rician("average", 2000, g)[:, None]
    x = baseband(1, 2000, g) * gain
    for ref in ("frame", "mean"):
        s2 = 2 * _noise_sigma(x, 10, torch.zeros(2000).long(), ("average",), ref) ** 2
        sd = (10 * torch.log10((x.abs() ** 2).mean(1, keepdim=True) / s2)).std().item()
        check(f"spread of per-frame SNR under fading, snr_ref={ref} [dB]", round(sd, 3),
              sd < 1e-9 if ref == "frame" else sd > 1)

    a, b = make_split("train", 2), make_split("test_id", 2)
    check("no frame shared between train and test", len(a),
          torch.cdist(a.x.flatten(1), b.x.flatten(1)).min() > 1)


if __name__ == "__main__":
    sanity_check()
