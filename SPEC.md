# Project Specification (`SPEC.md`) — Single Source of Truth

**Course:** Deep Learning and Reinforcement Learning — Prof. Qiang Gao (`gaoqiang@buaa.edu.cn`, BUAA)  
**Target Paper Title:** *Perception, Learning, and Decision in LEO Satellite Communications: A Unified Study of Doppler-Resilient Deep RF Sensing and Reinforcement Learning Resource Control*  
**Paper Format:** IEEE Two-Column (`IEEEtran`), target **11–13 pages** (minimum required: $\ge 7$ pages)  
**Deadline:** Before **January 10, 2027** (target email submission: **January 8, 2027** to allow 2-day confirmation buffer)  
**Mandatory Compliance:** Student Name + Student ID on Page 1 (`\author{...}`) AND in final PDF filename (`<Name>_<StudentID>_DLandRL_FinalReport.pdf`).  
**Scientific Integrity Rule:** Every quantitative result, table entry, and plot in `paper/` MUST come strictly from real executed runs saved in `results/metrics/*.json`. Never fabricate or interpolate unmeasured metrics.

---

## 1. Repository Layout & Strict File Ownership

```text
DlandRL/
├── SPEC.md                        # This contract (do not alter parameters without agreement)
├── requirements.txt               # Shared Python dependencies
├── src/
│   ├── study1_dl/                 # [Phase 1 Owner: Claude Thread 1] DL LEO RF generator, models, train/eval
│   ├── study2_rl/                 # [Phase 1 Owner: Claude Thread 2] LEO multi-beam Gymnasium env, baselines, RL
│   ├── study3_coupling/           # [Phase 2 Owner: Antigravity] Cognitive interference sensing -> RL coupling
│   └── plotting/                  # [Phase 2 Owner: Antigravity] Publication-grade IEEE PDF figure scripts
├── notebooks/
│   └── run_on_colab.ipynb         # [Phase 2 Owner: Antigravity] 1-click Colab T4 GPU execution notebook
├── results/
│   ├── metrics/                   # Standardized JSON summaries + compact Study 1 softmax cache (.npz)
│   └── figures/                   # Generated vector PDF figures (copied/linked into paper/figures/)
└── paper/
    ├── main.tex                   # [Phase 4 Owner: Antigravity] IEEEtran master file
    ├── refs.bib                   # [Phase 1 Owner: Claude Thread 3 -> Audited by Antigravity]
    ├── sections/
    │   ├── 01_intro.tex           # [Phase 4 Owner: Antigravity]
    │   ├── 02_theory.tex          # [Phase 1 Owner: Claude Thread 3 -> Slide-audited by Antigravity]
    │   ├── 03_system_model.tex    # [Phase 4 Owner: Antigravity]
    │   ├── 04_study1.tex          # [Phase 4 Owner: Antigravity]
    │   ├── 05_study2.tex          # [Phase 4 Owner: Antigravity]
    │   ├── 06_study3.tex          # [Phase 4 Owner: Antigravity]
    │   └── 07_conclusion.tex      # [Phase 4 Owner: Antigravity]
    └── figures/
```

**Anti-Overwrite Rule:** Never edit files outside your assigned phase/folder. Every module must support a fast `--quick` smoke-test CLI flag before running full training.

---

## 2. Study 1 Specification (`src/study1_dl/`): Doppler-Resilient LEO RF Modulation Classification

### 2.1 Orbital & Narrowband Link Physics (Calibrated for Non-Negligible Doppler Rate)
- **Orbit:** Circular LEO, $R_E = 6371\text{ km}$, $\mu = 3.986004418\times 10^{14}\text{ m}^3/\text{s}^2$, altitude $h = 550\text{ km}$ ($r = 6921\text{ km}$, orbital speed $v = \sqrt{\mu/r} \approx 7.585\text{ km/s}$, angular rate $\omega_s = v/r \approx 1.096\times 10^{-3}\text{ rad/s}$).
- **Carrier Frequency:** $f_c = 20\text{ GHz}$ (Ka-band downlink, $c = 2.99792458\times 10^8\text{ m/s}$).
- **Slant Range & Gross Doppler:** Elevation $\theta \in [20^\circ, 90^\circ]$, $d(\theta) = \sqrt{(R_E\sin\theta)^2 + h^2 + 2R_E h} - R_E\sin\theta$; under the stationary-Earth circular zenith-pass approximation, peak Doppler rate is $|\dot{f}_d|_{\max} = \frac{f_c}{c}\frac{R_E r \omega_s^2}{h} \approx 6.43\text{ kHz/s}$ (where $v = \sqrt{\mu/r} \approx 7.589\text{ km/s}$).
- **Narrowband NTN / Telemetry Baseband Sampling:**
  - Sampling rate $f_s = 50\text{ ksps}$, samples per symbol $\text{sps} = 4$ (symbol rate $R_s = 12.5\text{ kbaud}$).
  - Frame length **$N = 1024$ complex IQ samples** (matching Course Ch. 5.2, p. 20) $\implies$ frame duration $T = N / f_s = 20.48\text{ ms}$.
  - Pulse shaping: Root-Raised Cosine (RRC) filter, roll-off $\alpha = 0.25$, span $= 8$ symbols, unit-energy normalized (for linear modulations; Gaussian pulse $BT = 0.3$ for GMSK).
  - **Physical Justification (Ephemeris Pre-Compensation, Zero-Aliasing & Observable Doppler Rate):**
    - Gross orbital Doppler at $f_c = 20\text{ GHz}$ reaches $\pm 470\text{ kHz}$ (far wider than $f_s = 50\text{ ksps}$). Therefore, the narrowband receiver **explicitly assumes coarse ephemeris-aided gross Doppler pre-compensation** (standard in LEO NTN receivers), leaving only an uncompensated residual offset $f_{d,\text{res}}$ and residual Doppler rate $\dot{f}_d$; this assumption must be stated explicitly in Paper Section III.
    - Occupied baseband half-bandwidth $= \frac{R_s(1+\alpha)}{2} = 7.8125\text{ kHz}$.
    - **In-Distribution (ID) Residual Doppler:** $|f_{d,\text{res}}| \sim \mathcal{U}[0, 2.5]\text{ kHz}$ (signed $\pm 2.5\text{ kHz}$) and residual Doppler rate $|\dot{f}_d| \sim \mathcal{U}[0.5, 6.0]\text{ kHz/s}$ (signed).
    - **Out-of-Distribution (OOD) Residual Doppler Test:** $|f_{d,\text{res}}| \in \{3.0, 4.0, 5.0, 6.0\}\text{ kHz}$. Max frequency extent $7.81 + 6.0 = 13.81\text{ kHz} < f_s/2 = 25\text{ kHz}$ (strictly alias-free after ephemeris pre-compensation!).
    - Quadratic phase rotation across $T = 20.48\text{ ms}$: $\Delta\phi_{\text{rate}} = \pi \dot{f}_d T^2 \in [0.66, 8.47]\text{ rad}$ for $|\dot{f}_d| \in [0.5, 6.43]\text{ kHz/s}$ (genuinely observable inside a 1024-sample window!).

### 2.2 Channel & Noise Model
- **Fading:** **Shadowed-Rician (Abdi et al., IEEE TWC 2003)** drawn per frame across canonical regimes (default training/eval mix: *Average Shadowing* $(b_0=0.126, m=10.1, \Omega=0.835)$ and *Infrequent Light Shadowing* $(b_0=0.158, m=19.4, \Omega=1.29)$; optional OOD regime: *Frequent Heavy Shadowing* $(b_0=0.063, m=0.739, \Omega=8.97\times 10^{-4})$). Include random initial carrier phase $\phi_0 \sim \mathcal{U}[0, 2\pi)$ and random fractional timing offset.
- **AWGN Calibration (`snr_ref="mean"` — Shadowed-Rician Fading Preserved):** Complex white Gaussian noise variance is calibrated to the **average SNR** $\mathbb{E}[|h|^2]\,P_s / \sigma_w^2$, with $\mathbb{E}[|h|^2] = 2b_0 + \Omega$ of the frame's shadowing regime and $P_s = 1$ (rather than re-normalizing noise per faded frame, which would cancel fading amplitude). Thus deep Shadowed-Rician fades genuinely lower instantaneous frame SNR (by $\approx 3.8\text{ dB}$ std in average shadowing), and all Study 1 plots label the x-axis as **Average SNR (dB)** over the 14-point grid:
  $$\text{Average SNR (dB)} \in \{-10, -8, -6, -4, -2, 0, 2, 4, 6, 8, 10, 12, 14, 16\}$$
- **Input Normalization:** Per-frame RMS normalization ($\tilde{x} = x / \sqrt{\frac{1}{N}\sum |x[n]|^2 + \epsilon}$) before feeding into neural networks; complex array stored as `(2, 1024)` float32 `[I, Q]`.

### 2.3 Satellite & NTN Modulation Set (8 Classes — Exact Indices)
Do **not** mislabel all 8 as DVB-S2. Label accurately as the **Satellite & NTN Modulation Set**:
| Index | Name | Standard / Domain Role | Constellation Notes |
|---:|---|---|---|
| `0` | `BPSK` | TT&C / DVB-S2 PLHEADER | Unit energy $\{\pm 1\}$ |
| `1` | `QPSK` | DVB-S2 payload (ETSI EN 302 307) | Unit energy, $\pi/4$ offset |
| `2` | `8PSK` | DVB-S2 payload (ETSI EN 302 307) | Unit energy, 8 uniform phases |
| `3` | `16APSK` | DVB-S2 payload (ETSI EN 302 307) | 4+12 concentric rings, $\gamma = 2.85$, unit avg energy |
| `4` | `32APSK` | DVB-S2 payload (ETSI EN 302 307) | 4+12+16 rings, $\gamma_1 = 2.84, \gamma_2 = 5.27$, unit avg energy |
| `5` | `16QAM` | 5G-NTN / broadband satellite | Square grid, unit avg energy |
| `6` | `64QAM` | 5G-NTN / broadband satellite | Square grid, unit avg energy |
| `7` | `GMSK` | CCSDS / ESA satellite telemetry | Continuous-phase Gaussian MSK, $BT = 0.3$ |

### 2.4 Models to Benchmark (Fair Parameter Budget ~80k–150k, Except Separable & Random)
All STFT models use identical STFT settings (e.g., Hann window `n_fft=64`, `hop_length=16`, centered/two-sided `fftshift` so negative & positive Doppler frequencies are preserved symmetrically!). Treat Power STFT vs. Complex STFT vs. Raw IQ vs. Hybrid strictly as an **open scientific hypothesis** — never assume the winner in advance.
1. `cnn1d_iq`: 1D-CNN on Raw IQ `(2, 1024)` (Course Ch. 5.2, p. 19).
2. `cnn2d_power_stft`: 2D-CNN on log-power spectrogram $\log(|S(t,f)|^2 + \epsilon)$ `(1, F, T)` (tests frequency-shift equivariance vs. phase-loss hypothesis on BPSK/QPSK/8PSK; Ch. 5.2, p. 8).
3. `cnn2d_complex_stft`: 2D-CNN on Complex STFT $[\text{Re}(S), \text{Im}(S)]$ `(2, F, T)` (Ch. 5.2, p. 18). **Important DSP nuance:** preserves phase information needed for BPSK/QPSK/8PSK, *however* in standard frame-relative STFT (`torch.stft`/`scipy.signal.stft`), a frequency shift $\nu_0$ yields $S_{x'}(m, k) = e^{j2\pi \nu_0 m H} S_x(m, k - \nu_0 L)$, introducing an additional frame-dependent phase factor across $m$; thus Complex STFT is *not* strictly frequency-shift equivariant in raw Re/Im channels (unlike magnitude/power STFT), making the empirical comparison between Power STFT and Complex STFT especially meaningful.
4. `cnn2d_complex_stft_sep`: **Spatially-Separable** 2D-CNN on Complex STFT replacing $k\times k$ kernels with sequential $k\times 1$ + $1\times k$ 1D kernels (exact Ch. 5.2 §5.8 spatial separability, reducing $O(w^2) \to O(2w)$ for satellite SWaP!).
5. `hybrid_cnn_transformer`: Compact 1D-CNN stem ($1024 \to 64$ tokens) + Sinusoidal Positional Encoding + 2-layer Transformer Encoder (Multi-Head Self-Attention + Post/Pre-LN + token-wise MLP; Ch. 6.1) + Global Average Pooling.
6. `random_filters_ridge`: Frozen random 1D-CNN feature extractor + $L_2$-regularized linear classifier (`RidgeClassifier` / `LogisticRegression` on pooled features; Ch. 5.2 §5.9).

### 2.5 Dataset Sizes, Training, Ablations & Required Outputs
- **Strict Leak-Free Split:** Independent random seeds for train/val/test/OOD generation.
  - Full run: `train = 400` frames/class/SNR (`44,800`), `val = 80` (`8,960`), `test_id = 120` (`13,440`), `test_ood` = `100` frames/class per OOD Doppler bin at SNR $\in \{4, 10\}\text{ dB}$.
  - Quick smoke-test (`--quick`): `train = 40`, `val = 10`, `test_id = 20`, 3 epochs, 2 models (`cnn1d_iq`, `cnn2d_complex_stft`) — must print wall-clock timing per epoch to extrapolate exact Colab runtime!
- **Training Protocol:** `AdamW`, cosine annealing LR, `weight_decay = 1e-4`, early stopping / best-val checkpoint, `3` seeds (`[0, 1, 2]`) for core models (report `mean ± std`, noting Student-$t$ multiplier $t_{0.975,2}=4.303$ if a 95% CI is shown).
- **Explicit Post-Hoc Softmax Calibration (Required for Study 1 $\to$ Study 3):** Fit scalar **Temperature Scaling** ($T > 0$, Guo et al., ICML 2017) minimizing NLL on the validation set (`val`) logits for every trained model; compute calibrated test probabilities $\hat{p} = \mathrm{softmax}(z / T)$, log both pre- and post-calibration **Expected Calibration Error (ECE)** and fitted $T$ in `study1_metrics.json`, and store the **temperature-calibrated** probabilities in `study1_softmax_cache.npz`.
- **Mandatory Course Ablations** (on `cnn1d_iq` and `hybrid_cnn_transformer`, 1 seed or 3 seeds):
  - Activation: `ReLU` vs. `SiLU` (Ch. 4.3).
  - Weight Decay / MAP: $\lambda \in \{0.0, 10^{-4}, 10^{-2}\}$ (Ch. 3.6).
- **Required Output Files (`results/metrics/`):**
  - `study1_metrics.json`: per-model `{params, macs, latency_ms, overall_acc_mean, overall_acc_std, acc_by_snr: {snr: mean}, confusion_matrix_snr10, ood_doppler_acc: {fd_hz: mean}, training_time_s}`.
  - `study1_ablations.json`: activation & weight decay ablation results.
  - `study1_pca_embeddings.npz`: penultimate-layer features + labels at SNR = 10 dB for 2D PCA visualization (Ch. 2.12).
  - `study1_softmax_cache.npz`: calibrated test softmax probability vectors `(N_samples, 8)` indexed by `(model, snr, true_class)` for Study 3 coupling.

---

## 3. Study 2 Specification (`src/study2_rl/`): LEO Multi-Beam Hopping & Power Allocation

### 3.1 Environment (`LEOBHPowerEnv(gymnasium.Env)`)
- **Geometry:** Hexagonal 7-cell ground cluster ($M = 7$: 1 center cell + 6 ring cells, inter-cell spacing $60\text{ km}$).
- **Beam & Power Constraints:** At most $K = 3$ active beams per slot; onboard total power budget $P_{\max} = 40\text{ W}$; bandwidth per beam $B = 20\text{ MHz}$.
- **Orbital Pass Dynamics:** Episode length $T_{\text{ep}} = 100$ slots ($\Delta t = 1\text{ s}$). Elevation sweeps from $25^\circ \to 85^\circ \to 25^\circ$, updating slant range $d_m(t)$, free-space path loss, and per-slot Shadowed-Rician fading. *Physical disclosure:* a true 550 km circular pass over $[25^\circ, 85^\circ, 25^\circ]$ lasts $\approx 269\text{ s}$, so mapping it onto $100$ slots compresses orbital angular speed by $\approx 2.7\times$; this is stated explicitly in Paper Sections III and V.
- **Link Budget, Traffic & Reward Calibration (`EnvConfig`):** Ka-band $20\text{ GHz}$, $G_{\text{tx}} = 28.7\text{ dBi}$, $G/T = 3.9\text{ dB/K}$, other losses $4.0\text{ dB}$, zenith gas loss $0.5/\sin\theta\text{ dB}$, inter-beam leakage $-12/-22/-25\text{ dB}$ by cell distance; heterogeneous 2-state Markov-modulated Poisson arrivals (`(28, 65, 65, 28, 10, 28, 10)` Mbps nominal, $Q_{\max} = 500\text{ Mbit}$); reward weights $(w_{\text{thr}}, w_{\text{q}}, w_{\text{drop}}, w_{\text{pow}}) = (1.0, 0.5, 1.0, 0.1)$ calibrated on baselines before RL training (note: under $w_{\text{pow}} = 0.1$, policies utilize nearly the full $40\text{ W}$ budget, so power savings are NOT claimed; power efficiency is reported in Mbit/J).
- **Inter-Beam Interference:** Adjacent illuminated cells experience realistic side-lobe leakage (e.g., $-12\text{ dB}$ coupling factor) entering the denominator of $\text{SINR}_m(t)$, yielding Shannon throughput $C_m(t) = B \log_2(1 + \text{SINR}_m(t))$.
- **Traffic & Queues:** Heterogeneous Poisson/bursty arrivals across the 7 cells (2 high-demand urban hotspots, 3 medium, 2 low), finite buffer $Q_{\max}$ with overflow packet drops.
- **State Vector $S_t$:** Normalized queue lengths $(7)$, normalized arrival rates/recent traffic $(7)$, normalized channel gains $(7)$, normalized elevation & pass progress $(2)$ $\implies \text{dim}(S_t) = 23$.
- **Reward $R_t$:** Scaled $O(1)$ per step:
  $$R_t = w_{\text{thr}}\,\text{Throughput}_t - w_{\text{q}}\,\text{MeanQueue}_t - w_{\text{drop}}\,\text{Dropped}_t - w_{\text{pow}}\,\frac{P_{\text{tot},t}}{P_{\max}}$$

### 3.2 Action Space Modes (Strictly Compatible with Stable-Baselines3!)
- **`action_mode="continuous"` (for SB3 `PPO` and optional SB3 `SAC`):** `gym.spaces.Box(low=0.0, high=1.0, shape=(7,))`. The environment selects the top-$K$ ($K=3$) cells with $a_m > 0.05$ as active beams and sets $P_m = P_{\max} \cdot \frac{a_m}{\sum_{j\in\mathcal{A}} a_j + \epsilon}$ (or proportional to $\sum a_j$ capped at $P_{\max}$ so agent can also save power!).
- **`action_mode="discrete"` (for SB3 vanilla `DQN`):** `gym.spaces.Discrete(70)` = $\binom{7}{3} = 35$ active-beam subsets $\times$ `2` power profiles (equal power across active beams vs. queue-weighted power across active beams). Note: label strictly as **DQN** (SB3 implements vanilla DQN with target network, NOT Double DQN).

### 3.3 Baselines, Agents, Multi-Seed Protocol & OOD Test
- **4 Classical Non-RL Baselines (build & validate FIRST before RL!):**
  1. `round_robin`: cyclic 3-beam illumination, equal power (interference-blind).
  2. `max_demand_greedy`: top-3 cells by current queue length, equal power (interference-blind).
  3. `water_filling`: top-3 cells by queue $\times$ channel gain, water-filling power allocation subject to $P_{\max}$ (interference-blind).
  4. `max_weight`: **interference-aware** baseline evaluating beam subsets using true SINR-coupled `rates_mbps(powers)` weighted by current queue lengths (directly addresses the reviewer objection that baselines ignore inter-beam interference).
- **RL Agents (Stable-Baselines3):**
  - Core required: **`DQN`** (discrete mode), **`PPO`** (continuous mode), and **`SAC`** (continuous mode — already completed across all 5 seeds, 300k steps!).
- **Statistical Rigor:** **5 random seeds** (`[0, 1, 2, 3, 4]`), reporting mean ± 95% **Student-$t$ confidence interval** (`2.776 * std / sqrt(5)`, $t_{0.975,\,\text{df}=4} = 2.776$, sample std with `ddof=1`; referencing Ch. 3.4 finite-sample CI rigor).
- **OOD Evaluation:** Five test scenarios: `id`, `ood_hotspot` (+50% on low cells), `ood_hotspot_strong` (+32.5 Mbps surge on low cells), `ood_heavy_shadowing`, and `ood_combined`. Paper reports honestly that RL beats baselines in `id` and hotspot regimes while analytical CSI-aware `water_filling` outperforms RL under unseen heavy shadowing.
- **Required Output File (`results/metrics/study2_metrics.json`):** learning curves (mean & CI vs. timesteps per agent), ID & OOD summary metrics (`throughput_mbps`, `mean_queue`, `drop_rate`, `power_efficiency`, `inference_ms`) across all baselines and RL agents, plus per-episode throughput samples for CDF plots.

---

## 4. Study 3 Specification (`src/study3_coupling/` — Phase 2, Modular)

- **Physically Sound Scenario (Cognitive LEO Interference Avoidance):** A non-cooperative external interferer appears dynamically on a subset of ground cells (1–2 cells per slot) using an unknown signal class drawn from Study 1's 8-class catalog under LEO Doppler & SNR. The satellite's DL front-end classifies the unknown interferer; the PPO resource controller adapts beam selection and power allocation to prevent interference outage.
- **Explicit Causal Link Between Interferer Class and Link Impact (Required so Sensing Directly Drives Optimal RL Actions):**
  Each interferer modulation class maps to a distinct physical interference profile (bandwidth overlap, PAPR/burstiness, and co-channel SINR penalty):
  - **Tier 1 — Mild Narrowband Constant-Envelope (`0: BPSK`, `7: GMSK`):** low spectral overlap / constant envelope $\implies$ **$-3\text{ dB}$** effective SINR penalty (and low outage risk). *Optimal RL response:* keep illuminating the cell if queued, applying a small power boost.
  - **Tier 2 — Moderate Co-Channel Phase Interferer (`1: QPSK`, `2: 8PSK`):** moderate spectral occupancy $\implies$ **$-7\text{ dB}$** effective SINR penalty. *Optimal RL response:* allocate elevated power when queue demand is high, or deprioritize if cleaner high-demand cells exist.
  - **Tier 3 — Severe High-Order / High-PAPR Broadband Interferer (`3: 16APSK`, `4: 32APSK`, `5: 16QAM`, `6: 64QAM`):** wide spectral footprint + high PAPR bursts $\implies$ **$-14\text{ dB}$** effective SINR penalty plus hard **link outage** (zero delivered throughput) whenever allocated beam power falls below a protective threshold. *Optimal RL response:* **beam-hopping avoidance** (redirect beam to interference-free cells) unless queue backlog is critical and high power is committed.
  - *Why `softmax_belief` outperforms `hard_decision`:* Under low SNR / high Doppler, misclassifying a Tier-3 interferer as Tier-1/2 causes `hard_decision` PPO to waste a beam and trigger outage; `softmax_belief` exposes class uncertainty (and entropy $H(\hat{p})/\log 8$) so PPO learns risk-averse avoidance / margin allocation.
  - **Modeling Transparency & Sensitivity Check:** Explicitly state in Paper Section VI that the `(3, 7, 14) dB` tier penalties are parameterized modeling assumptions (not field-measured values), and include a brief sensitivity check with an alternative compressed profile (e.g., `(2, 5, 10) dB`) to verify that the qualitative advantage of `softmax_belief` over `hard_decision` does not depend on one specific choice of penalty numbers.
- **Three Coupling Regimes Compared (Plus `Max-Weight` Reference):**
  1. `oracle`: true interferer class provided to the RL controller (upper bound), alongside an **interference-aware `max_weight_oracle`** non-RL reference (matching Study 2's strongest classical baseline!).
  2. `hard_decision`: one-hot $\arg\max \hat{p}$ from Study 1 DL classifier (evaluated for both RL and `max_weight_hard` reference).
  3. `softmax_belief`: full calibrated softmax vector $\hat{p} \in \Delta^7$ plus normalized Shannon entropy $H(\hat{p})/\log 8$ (Course Ch. 4.2) fed to the RL controller (and compared against an expected-rate belief `max_weight_belief` reference).
  *Controller choice:* Since **DQN** outperformed PPO and Max-Weight in Study 2 while **PPO** provides continuous power control, Study 3 evaluates **PPO** (continuous power adaptation to Tier-1/2/3 penalties) and benchmarks it directly against **interference-aware `Max-Weight`** (and optionally `DQN`) across SNR $\in \{-6, -2, 2, 6, 10\}\text{ dB}$ and OOD Doppler for `cnn1d_iq`, `cnn2d_complex_stft`, and `hybrid_cnn_transformer`.
- **Required Output File (`results/metrics/study3_metrics.json`):** throughput and outage rate across SNR $\in \{-6, -2, 2, 6, 10\}\text{ dB}$ and OOD Doppler for each regime and DL front-end (`cnn1d_iq`, `cnn2d_complex_stft`, `hybrid_cnn_transformer`).

---

## 5. Course Theory Coverage (`paper/sections/02_theory.tex`)

Must concisely and critically synthesize all 6 course chapters + external RL foundations (explicitly citing standard RL literature since course slides introduce RL only in Ch. 1):
- **Ch. 1:** Representation learning vs. sequential decision making (`Perception — Learning — Decision`), RF/Wireless applications.
- **Ch. 2:** Norms, SVD, Moore–Penrose pseudoinverse, Trace (weight decay), Determinant, PCA derivation.
- **Ch. 3:** Capacity, overfitting/underfitting, Bias–Variance & 95% CI, No Free Lunch vs. Inductive Bias, Scaling Laws, MLE (forward KL / CE) vs. Bayesian MAP ($L_2$ weight decay), SGD.
- **Ch. 4:** Nonlinearity & depth advantage, Output–Loss coupling (Softmax + CE vs. saturation), ReLU vs. SiLU/Swish, Backpropagation & Reverse-Mode AD.
- **Ch. 5:** Sparse connectivity, parameter sharing, Translation vs. Frequency-Shift Equivariance, Pooling Invariance, CNN as *Infinitely Strong Prior*, Spatially-Separable 2D Conv (§5.8), Random/Unsupervised Features (§5.9), IQ/STFT RF pipeline.
- **Ch. 6:** Scaled Dot-Product Self-Attention, Positional Encoding, Multi-Head Attention, LayerNorm vs. BatchNorm, Encoder vs. Decoder vs. Encoder–Decoder.
- **RL Foundations (External Literature):** MDP $(S, A, P, R, \gamma)$, Bellman optimality, DQN (Mnih et al., 2015), PPO (Schulman et al., 2017), SAC (Haarnoja et al., 2018).

---

## 6. Timeline & Handoff Milestones (Jan 1 → Jan 8, 2027)

| Date | Owner | Deliverable |
|---|---|---|
| **Jan 1 – Jan 2 (AM)** | **Claude (3 parallel threads, using expiring cloud credits)** | `src/study1_dl/`, `src/study2_rl/`, `paper/sections/02_theory.tex` + `paper/refs.bib` |
| **Jan 2 (PM)** | **Antigravity (local PC)** | Slide-by-slide audit of `02_theory.tex`, code audit, `src/study3_coupling/`, `src/plotting/`, `notebooks/run_on_colab.ipynb` |
| **Jan 3 – Jan 4** | **Pocho (Colab T4 gratis) + Antigravity** | `--quick` timing check → full experiments → visual inspection of all `.pdf` figures in `results/figures/` |
| **Jan 5 – Jan 6** | **Antigravity (local PC)** | Full IEEEtran LaTeX manuscript (`11–13` pages) populated strictly from real JSON results + local TinyTeX PDF compile |
| **Jan 7** | **Claude (Adversarial Review) → Antigravity (Fixes)** | IEEE TWC-style critical audit → final fixes, Name + Student ID verification on Page 1 & filename |
| **Jan 8 (Target)** | **Pocho** | Email PDF to `gaoqiang@buaa.edu.cn` (2-day buffer before Jan 10 confirmation deadline) |
