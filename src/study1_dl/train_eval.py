"""Train and evaluate the Study 1 classifiers (SPEC.md, Section 2.5).

    python src/study1_dl/train_eval.py --quick     # smoke test + runtime estimate
    python src/study1_dl/train_eval.py             # full run
    python src/study1_dl/train_eval.py --resume    # continue an interrupted full run

The full run writes the four files required by the SPEC to results/metrics/, plus
study1_run_info.json. --quick writes the same files to results/metrics/quick/, so
smoke-test numbers can never be mistaken for, or overwrite, the real results.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import platform
import time
import warnings
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy import stats
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression

try:
    from . import leo_signal_gen as sig
    from .models import (MODEL_NAMES, build_model, count_macs, count_params,
                         measure_latency)
except ImportError:  # executed as a script
    import leo_signal_gen as sig
    from models import (MODEL_NAMES, build_model, count_macs, count_params,
                        measure_latency)

ROOT = Path(__file__).resolve().parents[2]
ABLATION_MODELS = ("cnn1d_iq", "hybrid_cnn_transformer")
# (activation, weight decay); the first entry is the core configuration
ABLATION_CONFIGS = (("relu", 1e-4), ("silu", 1e-4), ("relu", 0.0), ("relu", 1e-2))
RANDOM = "random_filters_ridge"
RIDGE_C = (1e-3, 1e-2, 1e-1, 1.0)


# --- Inference helpers ---
@torch.no_grad()
def predict(model, x, device, batch=512, fn="forward"):
    model.eval()
    f = model if fn == "forward" else getattr(model, fn)
    return torch.cat([f(x[i:i + batch].to(device)).cpu() for i in range(0, len(x), batch)])


def accuracy(logits, y) -> float:
    return (logits.argmax(1) == y).double().mean().item()


def fit_temperature(logits, y) -> float:
    """Temperature scaling on validation logits (Guo et al., 2017)."""
    log_t = torch.zeros(1, dtype=torch.float64, requires_grad=True)
    z = logits.double()
    opt = torch.optim.LBFGS([log_t], lr=0.1, max_iter=100, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = F.cross_entropy(z / log_t.exp(), y)
        loss.backward()
        return loss

    opt.step(closure)
    return log_t.exp().item()


def ece(probs, y, bins=15) -> float:
    conf, pred = probs.max(1)
    idx = torch.clamp((conf * bins).long(), max=bins - 1)
    ok, out = (pred == y).double(), 0.0
    for b in range(bins):
        m = idx == b
        if m.any():
            out += m.double().mean().item() * abs(ok[m].mean().item() - conf[m].double().mean().item())
    return out


# --- Training ---
def train_network(name, act, wd, seed, data, cfg, device):
    """AdamW + per-step cosine LR, best-validation checkpoint, early stopping.

    Patience is counted only from mid-schedule: while the learning rate is high,
    validation accuracy of the STFT models can stall for several epochs and then rise.
    """
    model = build_model(name, act, seed).to(device)
    torch.manual_seed(1000 + seed)                      # dropout
    order = torch.Generator().manual_seed(2000 + seed)  # mini-batch order
    x, y = data["train"].x, data["train"].y
    n, bs = len(y), cfg["batch_size"]
    steps = math.ceil(n / bs)
    # Decay weights only: biases and normalisation parameters have no Gaussian prior.
    decay = [p for p in model.parameters() if p.ndim >= 2]
    rest = [p for p in model.parameters() if p.ndim < 2]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": wd},
                             {"params": rest, "weight_decay": 0.0}], lr=cfg["lr"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, cfg["epochs"] * steps)
    on_dev = x.to(device), y.to(device)

    best, best_state, best_ep, hist, t_train = -1.0, None, 0, [], 0.0
    t_start = time.perf_counter()
    for ep in range(1, cfg["epochs"] + 1):
        model.train()
        t0, tot = time.perf_counter(), torch.zeros((), device=device)
        for idx in torch.randperm(n, generator=order).split(bs):
            idx = idx.to(device)
            loss = F.cross_entropy(model(on_dev[0][idx]), on_dev[1][idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            tot += loss.detach() * len(idx)
        train_loss = tot.item() / n                     # .item() also syncs the GPU
        dt = time.perf_counter() - t0
        t_train += dt
        val = accuracy(predict(model, data["val"].x, device), data["val"].y)
        hist.append({"epoch": ep, "train_loss": train_loss, "val_acc": val, "epoch_s": dt})
        print(f"    epoch {ep:2d}/{cfg['epochs']}  loss {train_loss:.3f}  val {val:.3f}  {dt:.1f}s",
              flush=True)
        if val > best:
            best, best_ep = val, ep
            best_state = copy.deepcopy(model.state_dict())
        elif ep - max(best_ep, cfg["epochs"] // 2) >= cfg["patience"]:
            break
    model.load_state_dict(best_state)
    return model, {"history": hist, "best_epoch": best_ep, "val_acc": best,
                   "training_time_s": time.perf_counter() - t_start,
                   "epoch_s": t_train / len(hist)}


def fit_random_filters(seed, data, cfg, device):
    """Frozen features + L2 logistic regression; C chosen on the validation split."""
    model = build_model(RANDOM, seed=seed).to(device)
    t0 = time.perf_counter()
    f_tr = predict(model, data["train"].x, device, fn="raw_features").double()
    mu, sd = f_tr.mean(0), f_tr.std(0).clamp_min(1e-8)
    a = ((f_tr - mu) / sd).float().numpy()
    b = ((predict(model, data["val"].x, device, fn="raw_features") - mu) / sd).float().numpy()
    ytr, yva = data["train"].y.numpy(), data["val"].y.numpy()
    best, clf = -1.0, None
    for c in RIDGE_C:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            warnings.simplefilter("ignore", FutureWarning)  # C renamed in sklearn 1.10
            m = LogisticRegression(C=c, max_iter=cfg["ridge_iter"]).fit(a, ytr)
        acc = float(m.score(b, yva))
        print(f"    C={c:g}  val {acc:.3f}  iterations {int(m.n_iter_[0])}", flush=True)
        if acc > best:
            best, clf = acc, m
    model.mu.copy_(mu.float()), model.sd.copy_(sd.float())
    model.head.weight.data.copy_(torch.from_numpy(clf.coef_).float())
    model.head.bias.data.copy_(torch.from_numpy(clf.intercept_).float())
    dt = time.perf_counter() - t0
    return model, {"history": [], "best_epoch": None, "val_acc": best, "C": clf.C,
                   "converged": bool(clf.n_iter_[0] < cfg["ridge_iter"]),
                   "training_time_s": dt, "epoch_s": None}


# --- Evaluation of one trained model ---
def evaluate(model, data, device) -> dict:
    te, ood = data["test_id"], data["test_ood"]
    temp = fit_temperature(predict(model, data["val"].x, device), data["val"].y)
    z, zo = predict(model, te.x, device), predict(model, ood.x, device)
    p, po = (z / temp).softmax(1), (zo / temp).softmax(1)
    hit, hit_o = (z.argmax(1) == te.y).double(), (zo.argmax(1) == ood.y).double()
    m10 = te.snr == 10
    cm = torch.zeros(8, 8, dtype=torch.long)
    cm.index_put_((te.y[m10], z[m10].argmax(1)), torch.ones(int(m10.sum()), dtype=torch.long),
                  accumulate=True)
    fd = ood.fd.abs().round().long()
    return {
        "overall_acc": hit.mean().item(),
        "acc_by_snr": {str(s): hit[te.snr == s].mean().item() for s in sig.SNR_GRID},
        "confusion": cm.tolist(),
        "ood": {str(f): hit_o[fd == f].mean().item() for f in sig.OOD_FD_HZ},
        "ood_by_snr": {str(s): {str(f): hit_o[(fd == f) & (ood.snr == s)].mean().item()
                                for f in sig.OOD_FD_HZ} for s in sig.OOD_SNRS},
        "temperature": temp,
        "ece_pre": ece(z.softmax(1), te.y), "ece_post": ece(p, te.y),
        "ece_ood_pre": ece(zo.softmax(1), ood.y), "ece_ood_post": ece(po, ood.y),
        "probs": p.numpy().astype(np.float32), "probs_ood": po.numpy().astype(np.float32),
        "features_snr10": predict(model, te.x[m10], device, fn="features").numpy().astype(np.float32),
    }


def run_one(name, act, wd, seed, data, cfg, device, ckpt_dir, resume):
    """Train + evaluate one configuration, or reload it if --resume finds it."""
    tag = f"{name}__{act}__wd{wd:g}__ep{cfg['epochs']}__seed{seed}"
    path = ckpt_dir / f"{tag}.pt"
    key = {**cfg, "device": str(device)}
    if resume and path.exists():
        saved = torch.load(path, map_location="cpu", weights_only=False)
        if saved["cfg"] == key:
            print(f"[resume] {tag}", flush=True)
            return saved["result"]
    print(f"[train] {tag}", flush=True)
    if name == RANDOM:
        model, info = fit_random_filters(seed, data, cfg, device)
    else:
        model, info = train_network(name, act, wd, seed, data, cfg, device)
    res = {**info, **evaluate(model, data, device)}
    print(f"    test {res['overall_acc']:.3f}  T={res['temperature']:.2f}  "
          f"{res['training_time_s']:.0f}s", flush=True)
    tmp = path.with_suffix(".tmp")
    torch.save({"cfg": key, "result": res, "state_dict": model.state_dict()}, tmp)
    tmp.replace(path)
    return res


# --- Aggregation over seeds ---
def mean_std_ci(v):
    """Mean, sample std and 95% CI half-width (Student t, needed with only 3 seeds)."""
    v = np.asarray(v, dtype=float)
    if len(v) < 2:
        return float(v.mean()), None, None
    s = float(v.std(ddof=1))
    return float(v.mean()), s, float(stats.t.ppf(0.975, len(v) - 1) * s / math.sqrt(len(v)))


def _mean_dict(dicts):
    return {k: float(np.mean([d[k] for d in dicts])) for k in dicts[0]}


def summarise(name, runs, device):
    model = build_model(name)
    mean, std, ci = mean_std_ci([r["overall_acc"] for r in runs])
    cm = np.sum([r["confusion"] for r in runs], 0).astype(float)
    return {
        **count_params(model), **count_macs(model),
        "latency_ms": measure_latency(model, device),
        "latency_cpu_ms": measure_latency(model, "cpu"),
        "overall_acc_mean": mean, "overall_acc_std": std, "overall_acc_ci95": ci,
        "overall_acc_per_seed": [r["overall_acc"] for r in runs],
        "acc_by_snr": _mean_dict([r["acc_by_snr"] for r in runs]),
        "acc_by_snr_std": {k: mean_std_ci([r["acc_by_snr"][k] for r in runs])[1]
                           for k in runs[0]["acc_by_snr"]},
        "confusion_matrix_snr10": (cm / cm.sum(1, keepdims=True)).tolist(),
        "ood_doppler_acc": _mean_dict([r["ood"] for r in runs]),
        "ood_doppler_acc_std": {k: mean_std_ci([r["ood"][k] for r in runs])[1]
                                for k in runs[0]["ood"]},
        "ood_doppler_acc_by_snr": {s: _mean_dict([r["ood_by_snr"][s] for r in runs])
                                   for s in runs[0]["ood_by_snr"]},
        # T is fitted on validation logits; the softmax cache uses the first seed's T.
        "temperature": float(np.mean([r["temperature"] for r in runs])),
        "temperature_per_seed": [r["temperature"] for r in runs],
        "ece_pre": float(np.mean([r["ece_pre"] for r in runs])),
        "ece_post": float(np.mean([r["ece_post"] for r in runs])),
        "ece_ood_pre": float(np.mean([r["ece_ood_pre"] for r in runs])),
        "ece_ood_post": float(np.mean([r["ece_ood_post"] for r in runs])),
        "training_time_s": float(np.mean([r["training_time_s"] for r in runs])),
        "best_epoch_per_seed": [r["best_epoch"] for r in runs],
        "history_seed0": runs[0]["history"],
    }


def load_softmax(path, model, snr, true_class, fd_hz=None):
    """Calibrated probabilities (n, 8) for one (model, snr, true_class) cell.

    With `fd_hz` (3000, 4000, 5000 or 6000) the OOD-Doppler set is used instead.
    """
    with np.load(path) as z:
        if fd_hz is None:
            m = (z["snr_db"] == snr) & (z["true_class"] == true_class)
            return z[f"probs__{model}"][m]
        m = ((z["ood_snr_db"] == snr) & (z["ood_true_class"] == true_class)
             & (z["ood_fd_hz"] == fd_hz))
        return z[f"ood_probs__{model}"][m]


# --- Main ---
def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--quick", action="store_true", help="smoke test: small data, 3 epochs, 2 models")
    p.add_argument("--models", nargs="+", choices=MODEL_NAMES)
    p.add_argument("--seeds", nargs="+", type=int)
    p.add_argument("--ablation-seeds", nargs="+", type=int)
    p.add_argument("--no-ablations", action="store_true")
    p.add_argument("--epochs", type=int)
    p.add_argument("--n-train", type=int, help="training frames per class per SNR")
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--lr", type=float, default=2e-3)
    p.add_argument("--snr-ref", choices=("mean", "frame"), default="mean",
                   help="mean: fades lower the SNR of a frame; frame: fading adds only a phase")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--out", type=Path, help="default: results/metrics (or .../quick)")
    p.add_argument("--resume", action="store_true", help="reuse finished runs")
    return p.parse_args(argv)


def write_json(path, obj):
    path.write_text(json.dumps(obj, indent=2))
    print(f"wrote {path}")


def main(argv=None):
    a = parse_args(argv)
    q = a.quick
    names = list(a.models or (["cnn1d_iq", "cnn2d_complex_stft"] if q else MODEL_NAMES))
    seeds = a.seeds or ([0] if q else [0, 1, 2])
    ab_seeds = a.ablation_seeds or ([0] if q else [0, 1, 2])
    sizes = {"train": a.n_train or (40 if q else 400), "val": 10 if q else 80,
             "test_id": 20 if q else 120, "test_ood": 20 if q else 100}
    cfg = {"epochs": a.epochs or (3 if q else 30), "patience": 8, "batch_size": a.batch_size,
           "lr": a.lr, "ridge_iter": 100 if q else 500, "snr_ref": a.snr_ref, "sizes": sizes}
    device = torch.device(a.device)
    out = a.out or ROOT / "results" / "metrics" / ("quick" if q else "")
    ckpt = ROOT / "results" / "checkpoints" / ("study1_quick" if q else "study1")
    if a.out:
        ckpt = a.out / "checkpoints"
    out.mkdir(parents=True, exist_ok=True)
    ckpt.mkdir(parents=True, exist_ok=True)

    t_all = time.perf_counter()
    data = {s: sig.make_split(s, n, snr_ref=a.snr_ref) for s, n in sizes.items()}
    t_data = time.perf_counter() - t_all
    hw = torch.cuda.get_device_name(0) if device.type == "cuda" else f"CPU, {torch.get_num_threads()} threads"
    print(f"device: {hw}\ndata: " + ", ".join(f"{k} {len(v):,}" for k, v in data.items())
          + f" frames in {t_data:.1f}s", flush=True)

    core_act, core_wd = ABLATION_CONFIGS[0]
    runs = {n: [run_one(n, core_act, core_wd, s, data, cfg, device, ckpt, a.resume)
                for s in seeds] for n in names}
    metrics = {n: summarise(n, r, device) for n, r in runs.items()}
    write_json(out / "study1_metrics.json", metrics)

    # PCA features and softmax cache use the first seed of each model.
    te, ood = data["test_id"], data["test_ood"]
    m10 = te.snr == 10
    np.savez_compressed(
        out / "study1_pca_embeddings.npz", labels=te.y[m10].numpy(),
        class_names=np.array(sig.CLASS_NAMES), snr_db=10, seed=seeds[0],
        **{f"features__{n}": r[0]["features_snr10"] for n, r in runs.items()})
    np.savez_compressed(
        out / "study1_softmax_cache.npz", class_names=np.array(sig.CLASS_NAMES),
        model_names=np.array(names), seed=seeds[0],
        snr_db=te.snr.numpy(), true_class=te.y.numpy(), fd_hz=te.fd.numpy(),
        ood_snr_db=ood.snr.numpy(), ood_true_class=ood.y.numpy(),
        ood_fd_hz=ood.fd.abs().round().long().numpy(),
        **{f"probs__{n}": r[0]["probs"] for n, r in runs.items()},
        **{f"ood_probs__{n}": r[0]["probs_ood"] for n, r in runs.items()})
    print(f"wrote {out / 'study1_pca_embeddings.npz'}\nwrote {out / 'study1_softmax_cache.npz'}")

    if not a.no_ablations:
        ab_cfg = {**cfg, "epochs": 1} if q else cfg
        ab = {}
        for n in ABLATION_MODELS:
            rows = []
            for act, wd in ABLATION_CONFIGS:
                rs = [runs[n][seeds.index(s)]
                      if not q and (act, wd) == (core_act, core_wd) and n in runs and s in seeds
                      else run_one(n, act, wd, s, data, ab_cfg, device, ckpt, a.resume)
                      for s in ab_seeds]
                mean, std, ci = mean_std_ci([r["overall_acc"] for r in rs])
                rows.append({"activation": act, "weight_decay": wd, "seeds": list(ab_seeds),
                             "overall_acc_mean": mean, "overall_acc_std": std,
                             "overall_acc_ci95": ci,
                             "val_acc_mean": float(np.mean([r["val_acc"] for r in rs])),
                             "final_train_loss_mean": float(np.mean(
                                 [r["history"][-1]["train_loss"] for r in rs])),
                             "acc_by_snr": _mean_dict([r["acc_by_snr"] for r in rs]),
                             "ood_doppler_acc": _mean_dict([r["ood"] for r in rs])})
            ab[n] = {"activation": rows[:2], "weight_decay": [rows[2], rows[0], rows[3]]}
        write_json(out / "study1_ablations.json", ab)

    info = {"mode": "quick" if q else "full", "config": cfg, "seeds": seeds,
            "ablation_seeds": None if a.no_ablations else ab_seeds, "models": names,
            "class_names": sig.CLASS_NAMES, "device": hw, "torch": torch.__version__,
            "python": platform.python_version(), "data_generation_s": t_data,
            "epoch_s": {n: r[0]["epoch_s"] for n, r in runs.items()},
            "total_wall_s": time.perf_counter() - t_all}
    write_json(out / "study1_run_info.json", info)

    print(f"\ntotal wall time {info['total_wall_s']:.0f}s on {hw}")
    timed = {n: s for n, s in info["epoch_s"].items() if s}
    if q and timed:
        full = 400 * len(sig.SNR_GRID) * sig.NUM_CLASSES
        scale = full / len(data["train"])
        for n, s in timed.items():
            print(f"  {n}: {s:.2f} s/epoch here -> about {s * scale:.0f} s/epoch on {full:,} frames")
        # 5 trained core models x 3 seeds + 2 models x 3 extra ablation configs x 3 seeds
        n_runs = 5 * 3 + len(ABLATION_MODELS) * (len(ABLATION_CONFIGS) - 1) * 3
        per = float(np.mean(list(timed.values()))) * scale
        print(f"  rough upper bound for the full run on this device: {n_runs} trainings x 30 epochs "
              f"= {n_runs * 30 * per / 3600:.1f} h (mean of the timed models; early stopping, "
              f"evaluation and random filters not included)")


if __name__ == "__main__":
    main()
