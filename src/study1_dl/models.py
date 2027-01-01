"""The six Study 1 classifiers (SPEC.md, Section 2.4).

Every model takes RMS-normalised IQ frames (B, 2, 1024) and returns logits (B, 8);
STFT front-ends are inside the model. `features(x)` gives the penultimate vector.
"""
from __future__ import annotations

import math
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

NUM_CLASSES = 8
N_FFT, HOP = 64, 16
ACTIVATIONS = {"relu": nn.ReLU, "silu": nn.SiLU}


class _Classifier(nn.Module):
    head: nn.Module

    def features(self, x):
        raise NotImplementedError

    def forward(self, x):
        return self.head(self.features(x))


class CNN1D(_Classifier):
    """1D-CNN over time on raw IQ (Ch. 5.2, p. 19)."""

    def __init__(self, act="relu", dropout=0.2):
        super().__init__()
        layers, cin = [], 2
        for cout, k in ((32, 9), (64, 7), (96, 5), (128, 5)):
            layers += [nn.Conv1d(cin, cout, k, padding=k // 2, bias=False),
                       nn.BatchNorm1d(cout), ACTIVATIONS[act](), nn.MaxPool1d(2)]
            cin = cout
        self.body = nn.Sequential(*layers)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(cin, NUM_CLASSES))

    def features(self, x):
        return self.body(x).mean(-1)


class STFT(nn.Module):
    """Two-sided, fftshifted STFT: (B, 2, 1024) -> (B, C, F=64, T=65)."""

    def __init__(self, mode: str):
        super().__init__()
        assert mode in ("power", "complex")
        self.mode = mode
        self.register_buffer("window", torch.hann_window(N_FFT), persistent=False)

    def forward(self, x):
        s = torch.stft(torch.complex(x[:, 0], x[:, 1]), N_FFT, HOP, window=self.window,
                       center=True, onesided=False, return_complex=True)
        s = torch.fft.fftshift(s, dim=1) / self.window.norm()
        if self.mode == "power":
            return torch.log(s.real**2 + s.imag**2 + 1e-6).unsqueeze(1)
        return torch.stack([s.real, s.imag], 1)


def _conv2d(cin, cout, k, separable):
    if not separable:
        return [nn.Conv2d(cin, cout, k, padding=k // 2, bias=False)]
    # Ch. 5.2, 5.8: k x k kernel replaced by k x 1 then 1 x k, no nonlinearity in between
    return [nn.Conv2d(cin, cout, (k, 1), padding=(k // 2, 0), bias=False),
            nn.Conv2d(cout, cout, (1, k), padding=(0, k // 2), bias=False)]


class CNN2D(_Classifier):
    """2D-CNN on an STFT; power/complex/separable variants share the same layout."""

    def __init__(self, mode="complex", separable=False, act="relu", dropout=0.2, k=5):
        super().__init__()
        cin = 1 if mode == "power" else 2
        self.stft = STFT(mode)
        layers = [nn.BatchNorm2d(cin)]
        for cout in (16, 32, 48, 64):
            layers += [*_conv2d(cin, cout, k, separable), nn.BatchNorm2d(cout),
                       ACTIVATIONS[act](), nn.MaxPool2d(2)]
            cin = cout
        self.body = nn.Sequential(*layers)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(cin, NUM_CLASSES))

    def features(self, x):
        return self.body(self.stft(x)).mean((-2, -1))


class EncoderBlock(nn.Module):
    """Pre-LN Transformer encoder block (Ch. 6.1)."""

    def __init__(self, d, heads, d_ff, act, dropout):
        super().__init__()
        self.heads = heads
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv, self.proj = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.mlp = nn.Sequential(nn.Linear(d, d_ff), ACTIVATIONS[act](), nn.Linear(d_ff, d))
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        b, t, d = x.shape
        q, k, v = self.qkv(self.ln1(x)).view(b, t, 3, self.heads, -1).permute(2, 0, 3, 1, 4)
        a = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(b, t, d)
        x = x + self.drop(self.proj(a))
        return x + self.drop(self.mlp(self.ln2(x)))


class HybridCNNTransformer(_Classifier):
    """Strided 1D-CNN stem (1024 -> 64 tokens), sinusoidal PE, 2 encoder blocks, GAP."""

    def __init__(self, act="relu", dropout=0.1, d=64, heads=4, d_ff=128, depth=2):
        super().__init__()
        layers, cin = [], 2
        for cout, k in ((32, 9), (48, 7), (64, 5), (d, 5)):
            layers += [nn.Conv1d(cin, cout, k, stride=2, padding=k // 2, bias=False),
                       nn.BatchNorm1d(cout), ACTIVATIONS[act]()]
            cin = cout
        self.stem = nn.Sequential(*layers)
        pos = torch.arange(64)[:, None]
        freq = torch.exp(-math.log(10000.0) * torch.arange(0, d, 2) / d)
        pe = torch.stack([torch.sin(pos * freq), torch.cos(pos * freq)], -1).flatten(1)
        self.register_buffer("pe", pe, persistent=False)
        self.blocks = nn.Sequential(*(EncoderBlock(d, heads, d_ff, act, dropout)
                                      for _ in range(depth)))
        self.norm = nn.LayerNorm(d)
        self.head = nn.Linear(d, NUM_CLASSES)

    def features(self, x):
        z = self.stem(x).transpose(1, 2) + self.pe
        return self.norm(self.blocks(z)).mean(1)


class RandomFilters(_Classifier):
    """Frozen random 1D filters + ReLU + pooling; only the linear head is fitted (5.9)."""

    def __init__(self, seed=0, n_filters=128, kernels=(8, 16, 32)):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        self.convs = nn.ModuleList()
        for k in kernels:
            conv = nn.Conv1d(2, n_filters, k)
            w = torch.randn(conv.weight.shape, generator=g)
            conv.weight.data = w / w.flatten(1).norm(dim=1)[:, None, None]
            conv.bias.data = torch.rand(n_filters, generator=g) - 0.5
            self.convs.append(conv)
        dim = 2 * n_filters * len(kernels)
        self.register_buffer("mu", torch.zeros(dim))
        self.register_buffer("sd", torch.ones(dim))
        self.head = nn.Linear(dim, NUM_CLASSES)
        self.requires_grad_(False)

    def raw_features(self, x):
        h = [F.relu(c(x)) for c in self.convs]
        return torch.cat([v.mean(-1) for v in h] + [v.amax(-1) for v in h], 1)

    def features(self, x):
        return (self.raw_features(x) - self.mu) / self.sd


MODEL_NAMES = ("cnn1d_iq", "cnn2d_power_stft", "cnn2d_complex_stft",
               "cnn2d_complex_stft_sep", "hybrid_cnn_transformer", "random_filters_ridge")


def build_model(name: str, act: str = "relu", seed: int = 0) -> _Classifier:
    """Build a model; `seed` fixes its initial weights."""
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        if name == "cnn1d_iq":
            return CNN1D(act)
        if name == "cnn2d_power_stft":
            return CNN2D("power", act=act)
        if name == "cnn2d_complex_stft":
            return CNN2D("complex", act=act)
        if name == "cnn2d_complex_stft_sep":
            return CNN2D("complex", separable=True, act=act)
        if name == "hybrid_cnn_transformer":
            return HybridCNNTransformer(act)
        if name == "random_filters_ridge":
            return RandomFilters(seed)
    raise ValueError(f"unknown model {name!r}")


# --- Complexity ---
def count_params(model: nn.Module) -> dict:
    total = sum(p.numel() for p in model.parameters())
    trained = total if not isinstance(model, RandomFilters) else sum(
        p.numel() for p in model.head.parameters())
    return {"params": total, "params_trained": trained}


@torch.no_grad()
def count_macs(model: nn.Module) -> dict:
    """Real multiply-accumulates for one frame.

    `macs` covers conv, linear and attention products (norms, activations and pooling
    excluded). `stft_macs` is an analytic radix-2 estimate, reported separately.
    """
    total, hooks = [0], []

    def conv(m, _, out):
        total[0] += out[0, 0].numel() * m.weight.numel() // m.groups

    def linear(m, _, out):
        total[0] += out[0].numel() * m.in_features

    def attn(m, inp, _):
        _, t, d = inp[0].shape
        total[0] += 2 * t * t * d

    for m in model.modules():
        if isinstance(m, (nn.Conv1d, nn.Conv2d)):
            hooks.append(m.register_forward_hook(conv))
        elif isinstance(m, nn.Linear):
            hooks.append(m.register_forward_hook(linear))
        elif isinstance(m, EncoderBlock):
            hooks.append(m.register_forward_hook(attn))
    was = model.training
    model.eval()
    model(torch.zeros(1, 2, 1024, device=next(model.parameters()).device))
    model.train(was)
    for h in hooks:
        h.remove()
    stft = 0
    if isinstance(model, CNN2D):
        stft = (1024 // HOP + 1) * (4 * (N_FFT // 2) * int(math.log2(N_FFT)) + 2 * N_FFT)
    return {"macs": total[0], "stft_macs": stft}


@torch.no_grad()
def measure_latency(model: nn.Module, device, repeats=100, warmup=20) -> float:
    """Median single-frame inference time in milliseconds."""
    device = torch.device(device)
    model = model.to(device).eval()
    x, ts = torch.randn(1, 2, 1024, device=device), []
    for i in range(warmup + repeats):
        t0 = time.perf_counter()
        model(x)
        if device.type == "cuda":
            torch.cuda.synchronize()
        if i >= warmup:
            ts.append(time.perf_counter() - t0)
    return 1e3 * sorted(ts)[len(ts) // 2]


if __name__ == "__main__":
    for n in MODEL_NAMES:
        m = build_model(n).eval()
        assert m(torch.randn(3, 2, 1024)).shape == (3, NUM_CLASSES)
        print(f"{n:24s} {count_params(m)} {count_macs(m)} feat={m.features(torch.randn(1, 2, 1024)).shape[1]}")
