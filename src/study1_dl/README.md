# Study 1: Doppler-resilient modulation classification

Implements Section 2 of `SPEC.md`.

```bash
python src/study1_dl/leo_signal_gen.py        # numerical checks of the signal physics
python src/study1_dl/train_eval.py --quick    # smoke test, prints s/epoch and a full-run estimate
python src/study1_dl/train_eval.py            # full run -> results/metrics/
python src/study1_dl/train_eval.py --resume   # continue after a Colab disconnect
```

`--quick` writes to `results/metrics/quick/`, so smoke-test numbers never replace real results.
Each finished training is stored in `results/checkpoints/study1/`; on Colab, keep `results/`
on Drive if you want `--resume` to survive a disconnect. To shorten the full run, use
`--ablation-seeds 0` (6 extra ablation trainings instead of 18) before reducing the core seeds.

## Outputs

| File | Content |
|---|---|
| `study1_metrics.json` | `{model: {...}}` with every key listed in the SPEC, plus `temperature`, `ece_pre`, `ece_post`, per-seed values and OOD accuracy split by SNR |
| `study1_ablations.json` | `{model: {"activation": [...], "weight_decay": [...]}}` |
| `study1_pca_embeddings.npz` | `features__<model>`, `labels` at SNR = 10 dB (first seed) |
| `study1_softmax_cache.npz` | `probs__<model>` `(N, 8)` with `snr_db`, `true_class`, `fd_hz`; `ood_probs__<model>` with the matching `ood_*` arrays (first seed) |
| `study1_run_info.json` | configuration, device and timings |

SNR and Doppler keys in the JSON files are strings (`"-10"`, `"3000"`). For Study 3:

```python
from src.study1_dl.train_eval import load_softmax
p = load_softmax("results/metrics/study1_softmax_cache.npz", "cnn1d_iq", snr=10, true_class=3)
```

## Choices to state in the paper

- **Fading.** Noise is set from the average faded power E|h|^2 of each shadowing regime, so a
  deep fade lowers the instantaneous SNR of its frame. Every SNR axis is therefore the average
  SNR. `--snr-ref frame` fixes the SNR of each frame instead; the gain is constant within a
  frame, so its amplitude then cancels and the channel contributes only a random phase.
- **SNR definition.** Average signal power over noise power in the full 50 kHz sampled band. With 4
  samples per symbol, Es/N0 is 6 dB higher.
- **Calibration.** One temperature per trained model, fitted on validation logits by minimising
  NLL (Guo et al., 2017). The cached probabilities are calibrated; ECE uses 15 bins on `test_id`.
  The temperature is fitted in distribution, so `ece_ood_post` need not improve.
- **Complex STFT.** A Doppler shift moves the pattern in frequency and also adds a
  frame-dependent phase, so the 2D-CNN is not exactly equivariant to it.
- **Separable CNN.** Each 5x5 kernel becomes 5x1 followed by 1x5. The cost of one kernel falls
  2.5 times, but the whole network falls less because the second convolution maps C to C channels.
- **MACs.** Convolutions, linear layers and attention products. The STFT cost is an analytic
  estimate in `stft_macs`.
- **Weight decay** is decoupled (AdamW) and applied to weight matrices only, so it is close to,
  but not identical to, the L2/MAP penalty of Ch. 3.6.
- **Random filters** use multinomial logistic regression with an L2 penalty, chosen on validation
  data. `params` includes the frozen filters, `params_trained` does not.
- **Seeds** change initial weights, batch order and dropout. The datasets are fixed.
