"""Generate all publication-grade IEEE vector PDF figures for the paper.

    python -m src.plotting.make_figures

Automatically generates every figure whose input JSON/NPZ exists in `results/metrics/`
(and always generates Fig. 1 orbital/RF geometry from exact Study 1 physics). Outputs
vector PDFs to both `results/figures/` and `paper/figures/`.
"""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from sklearn.decomposition import PCA

ROOT = Path(__file__).resolve().parents[2]
if __package__ in (None, ""):
    sys.path.insert(0, str(ROOT))

METRICS_DIR = ROOT / "results" / "metrics"
FIG_DIR = ROOT / "results" / "figures"
PAPER_FIG_DIR = ROOT / "paper" / "figures"

# IEEE styling (two-column: 3.5 in single col, 7.16 in double col)
mpl.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["Times New Roman", "DejaVu Serif", "Liberation Serif"],
        "mathtext.fontset": "stix",
        "font.size": 8.5,
        "axes.labelsize": 8.5,
        "axes.titlesize": 9.0,
        "legend.fontsize": 7.5,
        "xtick.labelsize": 7.8,
        "ytick.labelsize": 7.8,
        "axes.linewidth": 0.7,
        "lines.linewidth": 1.4,
        "lines.markersize": 4.2,
        "grid.linewidth": 0.45,
        "grid.alpha": 0.35,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "figure.dpi": 300,
    }
)

# Colorblind-safe Okabe-Ito / Tol palette
PAL = {
    "blue": "#0072B2",
    "orange": "#D55E00",
    "green": "#009E73",
    "purple": "#CC79A7",
    "sky": "#56B4E9",
    "yellow": "#E69F00",
    "grey": "#666666",
    "navy": "#1B365D",
    "red": "#B2182B",
}

MODEL_STYLE = {
    "cnn1d_iq": ("1D-CNN (Raw IQ)", PAL["blue"], "o", "-"),
    "hybrid_cnn_transformer": ("Hybrid CNN-Transformer", PAL["orange"], "s", "-"),
    "cnn2d_complex_stft": ("2D-CNN (Complex STFT)", PAL["green"], "^", "-"),
    "cnn2d_complex_stft_sep": ("2D-CNN (Complex STFT Sep.)", PAL["sky"], "v", "--"),
    "cnn2d_power_stft": ("2D-CNN (Power STFT)", PAL["purple"], "D", "-."),
    "random_filters_ridge": ("Random Filters + Ridge", PAL["grey"], "x", ":"),
}

POLICY_STYLE = {
    "round_robin": ("Round-Robin", PAL["grey"], ":"),
    "max_demand_greedy": ("Max-Demand Greedy", PAL["yellow"], "--"),
    "water_filling": ("Water-Filling", PAL["sky"], "-."),
    "max_weight": ("Max-Weight (Intf.-Aware)", PAL["navy"], "--"),
    "dqn": ("DQN (Discrete)", PAL["blue"], "-"),
    "ppo": ("PPO (Continuous)", PAL["orange"], "-"),
    "sac": ("SAC (Continuous)", PAL["green"], "-"),
}


def save_fig(fig: plt.Figure, filename: str) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    PAPER_FIG_DIR.mkdir(parents=True, exist_ok=True)
    out = FIG_DIR / filename
    fig.savefig(out, bbox_inches="tight", pad_inches=0.04)
    shutil.copy2(out, PAPER_FIG_DIR / filename)
    plt.close(fig)
    print(f"[fig] saved {out.name}")


# ----------------------------------------------------------------------
# Fig 1: LEO Orbital Doppler Profile & Raw IQ vs STFT Example
# ----------------------------------------------------------------------
def make_fig01_leo_geometry() -> None:
    import torch
    from src.study1_dl import leo_signal_gen as sig

    t = torch.linspace(-150, 150, 1201, dtype=torch.float64)
    fd_hz, rate_hz_s = sig.zenith_pass(t)

    # Generate one clean vs Doppler-shifted 16APSK frame + STFT for illustration
    g = torch.Generator().manual_seed(7)
    x_clean = sig.baseband(3, 1, g)  # 16APSK
    x_dop = sig.apply_doppler(
        x_clean,
        torch.tensor([2000.0], dtype=torch.float64),
        torch.tensor([5500.0], dtype=torch.float64),
        torch.tensor([0.3], dtype=torch.float64),
    )
    win = torch.hann_window(64, dtype=torch.float64)
    S = torch.stft(x_dop[0], 64, 16, window=win, center=True, onesided=False, return_complex=True)
    S = torch.fft.fftshift(S, dim=0)
    P_db = 10.0 * torch.log10(S.abs() ** 2 + 1e-8).numpy()

    fig, axes = plt.subplots(1, 2, figsize=(7.16, 2.45))

    # Left: Gross Doppler & Doppler rate over a 550 km Ka-band zenith pass
    ax1 = axes[0]
    ax1b = ax1.twinx()
    l1 = ax1.plot(t.numpy(), fd_hz.numpy() / 1e3, color=PAL["blue"], label=r"Gross Doppler $f_d(t)$ [kHz]")
    l2 = ax1b.plot(
        t.numpy(), -rate_hz_s.numpy() / 1e3, color=PAL["orange"], linestyle="--",
        label=r"Doppler rate $|\dot{f}_d(t)|$ [kHz/s]",
    )
    ax1.set_xlabel("Time from Zenith Pass $t$ (s)")
    ax1.set_ylabel("Gross Doppler Shift (kHz)", color=PAL["blue"])
    ax1b.set_ylabel("Doppler Rate Magnitude (kHz/s)", color=PAL["orange"])
    ax1.set_title("(a) 550 km LEO Ka-Band (20 GHz) Zenith Pass")
    ax1.grid(True)
    peak = float(rate_hz_s.abs().max().item() / 1e3)
    ax1b.annotate(
        f"Peak: {peak:.2f} kHz/s",
        xy=(0.0, peak),
        xytext=(28, peak - 1.1),
        arrowprops=dict(arrowstyle="->", color=PAL["orange"], lw=0.8),
        fontsize=7.3,
        color=PAL["orange"],
    )
    lines = l1 + l2
    ax1.legend(lines, [l.get_label() for l in lines], loc="lower left", frameon=True, framealpha=0.9)

    # Right: STFT spectrogram under residual Doppler + rate
    ax2 = axes[1]
    t_ms = np.linspace(0, sig.N_SAMPLES / sig.FS * 1e3, P_db.shape[1])
    f_khz = np.linspace(-sig.FS / 2e3, sig.FS / 2e3, P_db.shape[0])
    im = ax2.imshow(
        P_db,
        aspect="auto",
        origin="lower",
        extent=[t_ms[0], t_ms[-1], f_khz[0], f_khz[-1]],
        cmap="viridis",
        vmin=P_db.max() - 35,
        vmax=P_db.max(),
    )
    ax2.set_xlabel("Frame Time (ms)")
    ax2.set_ylabel("Baseband Frequency (kHz)")
    ax2.set_title(r"(b) 16APSK STFT ($f_{d,\mathrm{res}}=2$ kHz, $\dot{f}_d=5.5$ kHz/s)")
    cbar = fig.colorbar(im, ax=ax2, fraction=0.046, pad=0.03)
    cbar.set_label("Power (dB)", fontsize=7.5)

    fig.tight_layout()
    save_fig(fig, "fig01_leo_doppler_geometry.pdf")


# ----------------------------------------------------------------------
# Fig 2-5: Study 1 Figures (requires study1_metrics.json)
# ----------------------------------------------------------------------
def make_study1_figures() -> None:
    m_path = METRICS_DIR / "study1_metrics.json"
    if not m_path.exists():
        print("[skip] study1_metrics.json not found yet (will generate after Colab run).")
        return
    metrics = json.loads(m_path.read_text())

    # Fig 2: Accuracy vs Average SNR
    fig, ax = plt.subplots(figsize=(3.5, 2.6))
    for name, (label, color, marker, ls) in MODEL_STYLE.items():
        if name not in metrics:
            continue
        d = metrics[name]
        snrs = sorted(int(k) for k in d["acc_by_snr"])
        ys = np.array([100.0 * d["acc_by_snr"][str(s)] for s in snrs])
        ax.plot(snrs, ys, label=label, color=color, marker=marker, linestyle=ls, markersize=3.6)
        if "acc_by_snr_std" in d and d["acc_by_snr_std"][str(snrs[0])] is not None:
            sd = np.array([100.0 * d["acc_by_snr_std"][str(s)] for s in snrs])
            ax.fill_between(snrs, ys - sd, ys + sd, color=color, alpha=0.12, linewidth=0)
    ax.set_xlabel("Average SNR (dB)")
    ax.set_ylabel("Classification Accuracy (%)")
    ax.set_xticks(range(-10, 17, 4))
    ax.set_ylim(10, 102)
    ax.grid(True)
    ax.legend(loc="upper left", frameon=True, framealpha=0.92, fontsize=6.6)
    fig.tight_layout()
    save_fig(fig, "fig02_study1_snr_curves.pdf")

    # Fig 3: OOD Residual Doppler Robustness (ID 4/10 dB mean vs OOD 3, 4, 5, 6 kHz)
    fig, axes = plt.subplots(1, 2, figsize=(7.16, 2.75), sharey=True)
    for ax, snr_str in zip(axes, ("4", "10")):
        for name, (label, color, marker, ls) in MODEL_STYLE.items():
            if name not in metrics:
                continue
            d = metrics[name]
            id_val = 100.0 * d["acc_by_snr"][snr_str]
            ood_map = d.get("ood_doppler_acc_by_snr", {}).get(snr_str, d["ood_doppler_acc"])
            fds = sorted(int(k) for k in ood_map)
            xs = [1.25] + [f / 1e3 for f in fds]  # 1.25 kHz = midpoint of ID [0, 2.5] kHz
            ys = [id_val] + [100.0 * ood_map[str(f)] for f in fds]
            ax.plot(xs, ys, label=label, color=color, marker=marker, linestyle=ls)
        ax.axvline(2.5, color="#333333", linestyle=":", linewidth=0.9)
        ax.text(2.60, 15, "OOD boundary\n(2.5 kHz)", fontsize=6.8, color="#333333")
        ax.set_xlabel(r"Residual Doppler $|f_{d,\mathrm{res}}|$ (kHz)")
        ax.set_title(f"Average SNR = {snr_str} dB")
        ax.set_ylim(8, 92)
        ax.grid(True)
    axes[0].set_ylabel("Classification Accuracy (%)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.07),
        ncol=3, frameon=True, framealpha=0.95, fontsize=6.9,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.90])
    save_fig(fig, "fig03_study1_ood_doppler.pdf")

    # Fig 4: Confusion Matrix (best ID model at 10 dB) + 2D PCA Embeddings
    best_model = max(metrics, key=lambda k: metrics[k]["overall_acc_mean"])
    class_names = ["BPSK", "QPSK", "8PSK", "16APSK", "32APSK", "16QAM", "64QAM", "GMSK"]
    cm = np.array(metrics[best_model]["confusion_matrix_snr10"]) * 100.0

    fig, axes = plt.subplots(1, 2, figsize=(7.16, 2.85))
    im = axes[0].imshow(cm, cmap="Blues", vmin=0, vmax=100)
    axes[0].set_xticks(range(8))
    axes[0].set_yticks(range(8))
    axes[0].set_xticklabels(class_names, rotation=45, ha="right", fontsize=7.0)
    axes[0].set_yticklabels(class_names, fontsize=7.0)
    axes[0].set_xlabel("Predicted Class")
    axes[0].set_ylabel("True Class")
    best_label = MODEL_STYLE.get(best_model, (best_model,))[0]
    axes[0].set_title(f"(a) {best_label} Confusion (%) at 10 dB")
    for i in range(8):
        for j in range(8):
            val = cm[i, j]
            if val >= 1.0:
                axes[0].text(
                    j, i, f"{val:.0f}", ha="center", va="center",
                    fontsize=6.5, color="white" if val > 55 else "black",
                )

    pca_path = METRICS_DIR / "study1_pca_embeddings.npz"
    if pca_path.exists():
        with np.load(pca_path) as z:
            key = f"features__{best_model}"
            feats = z[key] if key in z else z[list(z.files)[-1]]
            labels = z["labels"]
        proj = PCA(n_components=2, random_state=0).fit_transform(feats)
        cmap = plt.get_cmap("tab10")
        for c in range(8):
            m = labels == c
            axes[1].scatter(proj[m, 0], proj[m, 1], s=7, alpha=0.55, color=cmap(c), label=class_names[c])
        axes[1].set_xlabel("PC 1")
        axes[1].set_ylabel("PC 2")
        axes[1].set_title(f"(b) 2D PCA of {best_label} Embeddings (10 dB)")
        axes[1].grid(True)
        axes[1].legend(ncol=2, fontsize=6.5, markerscale=1.4, frameon=True, framealpha=0.9)
    else:
        axes[1].axis("off")

    fig.tight_layout()
    save_fig(fig, "fig04_study1_confusion_pca.pdf")

    # Fig 5: Pareto Frontier (Accuracy vs MACs) + Ablations & Calibration ECE
    fig, axes = plt.subplots(1, 2, figsize=(7.16, 2.65))
    ax = axes[0]
    short_tags = {
        "cnn1d_iq": ("1D-CNN", (-14, -12)),
        "hybrid_cnn_transformer": ("Hybrid", (5, -2)),
        "random_filters_ridge": ("Random", (5, 2)),
        "cnn2d_complex_stft_sep": ("STFT-Sep", (5, 2)),
        "cnn2d_power_stft": ("STFT-Pwr", (-42, 4)),
        "cnn2d_complex_stft": ("STFT-Cplx", (-46, -11)),
    }
    for name, (label, color, marker, _) in MODEL_STYLE.items():
        if name not in metrics:
            continue
        d = metrics[name]
        tot_macs_m = (d["macs"] + d.get("stft_macs", 0)) / 1e6
        acc = 100.0 * d["overall_acc_mean"]
        ax.scatter(tot_macs_m, acc, color=color, marker=marker, s=46, label=label, zorder=4)
        tag, offset_pt = short_tags.get(name, (name, (4, 3)))
        ax.annotate(
            tag,
            (tot_macs_m, acc),
            textcoords="offset points",
            xytext=offset_pt,
            fontsize=6.8,
            fontweight="bold",
            color=color,
        )
    ax.set_xscale("log")
    ax.set_xlim(9.5, 40)
    ax.set_ylim(40, 60)
    ax.set_xlabel("Inference Cost (Million MACs / Frame, log)")
    ax.set_ylabel("Overall ID Accuracy (%)")
    ax.set_title("(a) Accuracy vs. Onboard Compute (SWaP)")
    ax.grid(True, which="both")

    ax2 = axes[1]
    names_ece = [n for n in MODEL_STYLE if n in metrics]
    x_pos = np.arange(len(names_ece))
    w = 0.35
    pre = [100.0 * metrics[n]["ece_pre"] for n in names_ece]
    post = [100.0 * metrics[n]["ece_post"] for n in names_ece]
    ax2.bar(x_pos - w / 2, pre, w, label="Pre-Calibration ECE", color=PAL["orange"], alpha=0.85)
    ax2.bar(x_pos + w / 2, post, w, label="Post-Temp. Scaling ECE", color=PAL["green"], alpha=0.9)
    ax2.set_xticks(x_pos)
    ax2.set_xticklabels(
        [MODEL_STYLE[n][0].replace(" (", "\n(") for n in names_ece], rotation=28, ha="right", fontsize=6.4
    )
    ax2.set_ylabel("ID Expected Calibration Error (%)")
    ax2.set_title("(b) Temperature Scaling Calibration (ID Test)")
    ax2.grid(True, axis="y")
    ax2.legend(frameon=True, framealpha=0.92, fontsize=6.8)

    fig.tight_layout()
    save_fig(fig, "fig05_study1_pareto_calibration.pdf")


# ----------------------------------------------------------------------
# Fig 6-7: Study 2 Figures (already available from study2_metrics.json!)
# ----------------------------------------------------------------------
def make_study2_figures() -> None:
    m_path = METRICS_DIR / "study2_metrics.json"
    if not m_path.exists():
        print("[skip] study2_metrics.json not found.")
        return
    data = json.loads(m_path.read_text())
    curves = data["learning_curves"]
    res = data["results"]

    # Fig 6: Learning Curves (Throughput & Return with 95% Student-t CI)
    fig, axes = plt.subplots(1, 2, figsize=(7.16, 2.5))
    for ax, metric, ylabel, title in (
        (axes[0], "episode_return", "Validation Episode Return", "(a) Learning Curve: Episode Return"),
        (axes[1], "throughput_mbps", "Validation Throughput (Mbps)", "(b) Learning Curve: Delivered Throughput"),
    ):
        for ag in ("dqn", "ppo", "sac"):
            if ag not in curves:
                continue
            label, color, ls = POLICY_STYLE[ag]
            ts = np.array(curves[ag]["timesteps"]) / 1e3
            mean = np.array(curves[ag][metric]["mean"])
            ci = np.array(curves[ag][metric]["ci95"])
            ax.plot(ts, mean, label=label, color=color, linestyle=ls)
            ax.fill_between(ts, mean - ci, mean + ci, color=color, alpha=0.16, linewidth=0)
        # Reference lines on ID test set
        for base in ("max_weight", "water_filling"):
            if base in res["id"]:
                val = res["id"][base][metric]["mean"]
                label, color, ls = POLICY_STYLE[base]
                ax.axhline(val, color=color, linestyle=ls, linewidth=1.1, label=label)
        ax.set_xlabel("Training Environment Steps ($\\times 10^3$)")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.grid(True)
    axes[1].legend(loc="lower right", frameon=True, framealpha=0.92, fontsize=6.6)
    fig.tight_layout()
    save_fig(fig, "fig06_study2_learning_curves.pdf")

    # Fig 7: Scenario Grouped Bar Chart + Empirical Throughput CDF
    fig, axes = plt.subplots(1, 2, figsize=(7.16, 2.75), gridspec_kw={"width_ratios": [1.45, 1.0]})
    ax = axes[0]
    scen_order = [
        ("id", "Nominal\n(ID)"),
        ("ood_hotspot", "Hotspot\n+50%"),
        ("ood_hotspot_strong", "Hotspot\nStrong"),
        ("ood_heavy_shadowing", "Heavy\nShadow."),
    ]
    pol_order = ["round_robin", "water_filling", "max_weight", "dqn", "ppo", "sac"]
    pol_order = [p for p in pol_order if p in res["id"]]
    x = np.arange(len(scen_order))
    w = 0.82 / len(pol_order)
    for idx, pol in enumerate(pol_order):
        label, color, _ = POLICY_STYLE[pol]
        means = [res[s][pol]["throughput_mbps"]["mean"] for s, _ in scen_order]
        cis = [res[s][pol]["throughput_mbps"]["ci95"] for s, _ in scen_order]
        offset = (idx - (len(pol_order) - 1) / 2) * w
        ax.bar(
            x + offset, means, w, yerr=cis, capsize=1.8, error_kw=dict(lw=0.7),
            label=label, color=color, alpha=0.9,
        )
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in scen_order], fontsize=7.5)
    ax.set_ylabel("Delivered Throughput (Mbps)")
    ax.set_ylim(0, 320)
    ax.set_title("(a) ID & OOD Throughput (95% Student-$t$ CI, 5 Seeds)")
    ax.grid(True, axis="y")
    ax.legend(ncol=2, fontsize=6.4, frameon=True, framealpha=0.92, loc="upper right")

    ax2 = axes[1]
    for pol in ("round_robin", "water_filling", "max_weight", "dqn", "ppo", "sac"):
        if pol not in res["id"]:
            continue
        label, color, ls = POLICY_STYLE[pol]
        vals = np.sort(res["id"][pol]["episode_throughput_mbps"])
        cdf = np.arange(1, len(vals) + 1) / len(vals)
        ax2.plot(vals, cdf, label=label, color=color, linestyle=ls)
    ax2.set_xlabel("Episode Throughput (Mbps)")
    ax2.set_ylabel("Empirical CDF")
    ax2.set_title("(b) Nominal (ID) Throughput CDF")
    ax2.grid(True)
    ax2.legend(loc="upper left", fontsize=6.4, frameon=True, framealpha=0.92)

    fig.tight_layout()
    save_fig(fig, "fig07_study2_scenarios_cdf.pdf")


# ----------------------------------------------------------------------
# Fig 8: Study 3 Coupling Figures (requires study3_metrics.json)
# ----------------------------------------------------------------------
def make_study3_figures() -> None:
    m_path = METRICS_DIR / "study3_metrics.json"
    if not m_path.exists():
        print("[skip] study3_metrics.json not found yet (will generate after Colab run).")
        return
    data = json.loads(m_path.read_text())
    fe = data["meta"]["train_frontend"]
    if fe not in data["ppo"]["nominal"]:
        fe = list(data["ppo"]["nominal"].keys())[0]

    fig, axes = plt.subplots(1, 2, figsize=(7.16, 2.65))
    snrs = sorted(int(k) for k in data["ppo"]["nominal"][fe]["oracle"]["by_snr"])

    styles = [
        ("ppo", "oracle", "PPO Oracle", PAL["navy"], "-", "o"),
        ("ppo", "softmax_belief", "PPO Softmax-Belief", PAL["green"], "-", "s"),
        ("ppo", "hard_decision", "PPO Hard-Decision", PAL["orange"], "--", "^"),
        ("max_weight", "softmax_belief", "Max-Weight Belief", PAL["sky"], "-.", "d"),
        ("max_weight", "hard_decision", "Max-Weight Hard", PAL["grey"], ":", "x"),
    ]
    for ax, metric, scale, ylabel, title in (
        (axes[0], "throughput_mbps", 1.0, "Delivered Throughput (Mbps)", f"(a) Throughput vs. Sensing SNR ({fe})"),
        (axes[1], "outage_rate", 100.0, "Tier-3 Outage Rate (%)", "(b) Interference Outage Rate vs. Sensing SNR"),
    ):
        for fam, mode, label, color, ls, mk in styles:
            d = data[fam]["nominal"][fe][mode]["by_snr"]
            ys = np.array([scale * d[str(s)][metric]["mean"] for s in snrs])
            ci = np.array([scale * d[str(s)][metric]["ci95"] for s in snrs])
            ax.plot(snrs, ys, label=label, color=color, linestyle=ls, marker=mk)
            ax.fill_between(snrs, ys - ci, ys + ci, color=color, alpha=0.12, linewidth=0)
        ax.set_xlabel("Sensing Average SNR (dB)")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.grid(True)
    axes[0].legend(loc="lower right", frameon=True, framealpha=0.92, fontsize=6.5)

    fig.tight_layout()
    save_fig(fig, "fig08_study3_coupling.pdf")

    # Fig 9: Study 3 OOD Doppler Front-End Comparison + Penalty Sensitivity Check
    fig, axes = plt.subplots(1, 2, figsize=(7.16, 2.55))
    ax = axes[0]
    fes = [f for f in ("cnn1d_iq", "cnn2d_complex_stft", "hybrid_cnn_transformer") if f in data["ppo"]["nominal"]]
    if fes and "4" in data["ppo"]["nominal"][fes[0]]["softmax_belief"]["ood"]:
        x = np.arange(len(fes))
        w = 0.25
        for idx, (mode, lbl, col) in enumerate(
            (
                ("oracle", "PPO Oracle", PAL["navy"]),
                ("softmax_belief", "PPO Softmax-Belief", PAL["green"]),
                ("hard_decision", "PPO Hard-Decision", PAL["orange"]),
            )
        ):
            means = [data["ppo"]["nominal"][f][mode]["ood"]["4"]["6000"]["throughput_mbps"]["mean"] for f in fes]
            cis = [data["ppo"]["nominal"][f][mode]["ood"]["4"]["6000"]["throughput_mbps"]["ci95"] for f in fes]
            ax.bar(x + (idx - 1) * w, means, w, yerr=cis, capsize=2, label=lbl, color=col, alpha=0.9)
        ax.set_xticks(x)
        ax.set_xticklabels([MODEL_STYLE[f][0].replace(" (", "\n(") for f in fes], fontsize=6.8)
        ax.set_ylabel("Delivered Throughput (Mbps)")
        ax.set_title("(a) OOD Doppler (6 kHz, 4 dB) Across DL Front-Ends")
        ax.grid(True, axis="y")
        ax.legend(fontsize=6.5, frameon=True, framealpha=0.92)
    else:
        ax.axis("off")

    ax2 = axes[1]
    sens_fe = list(data["ppo"]["mild"].keys())[0]
    profs = [("nominal", "Nominal\n(3/7/14 dB)"), ("mild", "Mild\n(2/5/10 dB)")]
    x2 = np.arange(len(profs))
    w2 = 0.25
    for idx, (mode, lbl, col) in enumerate(
        (
            ("oracle", "PPO Oracle", PAL["navy"]),
            ("softmax_belief", "PPO Softmax-Belief", PAL["green"]),
            ("hard_decision", "PPO Hard-Decision", PAL["orange"]),
        )
    ):
        means = [data["ppo"][p][sens_fe][mode]["by_snr"]["-2"]["throughput_mbps"]["mean"] for p, _ in profs]
        cis = [data["ppo"][p][sens_fe][mode]["by_snr"]["-2"]["throughput_mbps"]["ci95"] for p, _ in profs]
        ax2.bar(x2 + (idx - 1) * w2, means, w2, yerr=cis, capsize=2, label=lbl, color=col, alpha=0.9)
    ax2.set_xticks(x2)
    ax2.set_xticklabels([lbl for _, lbl in profs], fontsize=7.5)
    ax2.set_ylabel("Delivered Throughput at −2 dB (Mbps)")
    ax2.set_title("(b) Penalty Sensitivity Check (Nominal vs. Mild)")
    ax2.grid(True, axis="y")
    ax2.legend(fontsize=6.5, frameon=True, framealpha=0.92)

    fig.tight_layout()
    save_fig(fig, "fig09_study3_ood_sensitivity.pdf")


def main() -> None:
    try:
        make_fig01_leo_geometry()
    except Exception as exc:
        print(f"[warn] skipped fig01 ({exc})")
    make_study1_figures()
    make_study2_figures()
    make_study3_figures()
    print("Done generating available IEEE figures.")


if __name__ == "__main__":
    main()
