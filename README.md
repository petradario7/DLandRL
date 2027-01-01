# Intelligent LEO Satellite Communications: Perception, Learning, and Decision

Final technical report codebase and IEEE LaTeX manuscript for **Deep Learning and Reinforcement Learning** (Prof. Qiang Gao, Beihang University — BUAA).

## Quick Overview
This repository implements a unified Space/6G-NTN study aligned with the course paradigm **Perception (Deep Learning) → Learning (Theory) → Decision (Reinforcement Learning)**:

1. **Study 1 (`src/study1_dl/`):** Doppler-resilient Automatic Modulation Classification (AMC) for narrowband LEO Ka-band downlinks comparing Raw IQ 1D-CNN, Power STFT 2D-CNN, Complex STFT 2D-CNN (+ spatially separable variant), Hybrid 1D-CNN + Transformer, and Frozen Random Filters.
2. **Study 2 (`src/study2_rl/`):** LEO Multi-Beam Hopping & Power Allocation comparing classical baselines (Round-Robin, Max-Demand Greedy, Water-Filling) against Deep RL agents (DQN, PPO, and optional SAC) across 5 random seeds and OOD traffic surges.
3. **Study 3 (`src/study3_coupling/`):** Cognitive LEO closed-loop coupling where the Study 1 DL front-end classifies unknown non-cooperative interference and passes either hard decisions or calibrated softmax uncertainty beliefs to the Study 2 RL resource controller.

## Single Source of Truth
Read **[SPEC.md](SPEC.md)** before modifying any code or manuscript section. All physical constants, modulation indices, JSON metric schemas, folder ownership boundaries, and submission milestones are defined there.
