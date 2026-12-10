#!/usr/bin/env python3
"""End-to-end check of the pipeline on one synthetic profile (no real data, no weights).

The script
  1. builds a synthetic 2D seismic profile with a reflective, laterally varying
     interval standing in for the AT (inputs: raw, env, rms; reference mask kept separately),
  2. trains the selected network (base 32, group norm, attention gates, deep-supervision
     and auxiliary heads) for a few steps on random 256 x 256 crops,
  3. runs full-profile inference with scripts/run_paper_inference.py,
  4. evaluates the result with scripts/evaluate_full_lines.py.

It demonstrates the data format and the command chain only. The few-step demo
network is not the published model, and the metrics it produces are not
comparable with the manuscript.

Usage (from the repository root):
    python examples/synthetic_demo.py --workdir demo_run [--steps 60]
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy.ndimage import uniform_filter1d
from scipy.signal import hilbert

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))
from model import AttentionResUNet  # noqa: E402
from dataset_loader import zscore_valid_aware  # noqa: E402

IGNORE = 255


def make_profile(n_t: int = 384, n_x: int = 512, seed: int = 0):
    """Return raw, env, rms arrays (time, trace) and the reference mask."""
    rng = np.random.default_rng(seed)
    x = np.arange(n_x)
    top = 150 + 18 * np.sin(2 * np.pi * x / 260) + 0.03 * (x - n_x / 2)
    thick = 38 + 8 * np.cos(2 * np.pi * x / 170)
    base = top + thick
    t = np.arange(n_t)[:, None]

    # background reflectivity: continuous, gently dipping layers
    refl = np.zeros((n_t, n_x), dtype=np.float32)
    for k in range(60):
        depth = 10 + k * 6.0 + rng.normal(0, 1.5)
        dip = rng.normal(0, 0.01)
        idx = np.clip(np.round(depth + dip * (x - n_x / 2)).astype(int), 0, n_t - 1)
        refl[idx, x] += rng.normal(0, 0.35)
    # target interval: strong top/base reflections and irregular internal reflectivity
    ti = np.clip(np.round(top).astype(int), 0, n_t - 1)
    bi = np.clip(np.round(base).astype(int), 0, n_t - 1)
    refl[ti, x] += 2.0
    refl[bi, x] -= 1.6
    inside = (t >= top[None, :]) & (t <= base[None, :])
    refl += inside * rng.normal(0, 0.55, size=refl.shape).astype(np.float32)

    # Ricker wavelet (about 90 Hz at 1 ms sampling) and noise
    f0, dt = 90.0, 1e-3
    tw = np.arange(-30, 31) * dt
    wav = (1 - 2 * (np.pi * f0 * tw) ** 2) * np.exp(-((np.pi * f0 * tw) ** 2))
    raw = np.apply_along_axis(lambda r: np.convolve(r, wav, mode="same"), 0, refl)
    raw += rng.normal(0, 0.05, size=raw.shape)
    raw = raw.astype(np.float32)

    env = np.abs(hilbert(raw, axis=0)).astype(np.float32)
    rms = np.sqrt(uniform_filter1d(raw ** 2, size=21, axis=0)).astype(np.float32)

    mask = inside.astype(np.int16)
    mask[:12, :] = IGNORE  # blank water-column / muted samples
    return raw, env, rms, mask


def train_demo(raw, env, rms, mask, ckpt: Path, steps: int, seed: int = 42):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = AttentionResUNet(in_channels=3, base=32, norm="gn", use_att=True,
                             deep_supervision=True, aux_heads=True, dropout_p=0.3).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    x_all = np.stack([raw, env, rms]).astype(np.float32)
    n_t, n_x = raw.shape
    P = 256
    model.train()
    for step in range(1, steps + 1):
        xs, ys, vs = [], [], []
        for _ in range(4):
            t0 = rng.integers(0, n_t - P + 1)
            l0 = rng.integers(0, n_x - P + 1)
            m = mask[t0:t0 + P, l0:l0 + P]
            xs.append(zscore_valid_aware(x_all[:, t0:t0 + P, l0:l0 + P].copy(), m,
                                         ignore_val=IGNORE))
            ys.append((m == 1).astype(np.float32))
            vs.append((m != IGNORE).astype(np.float32))
        xb = torch.from_numpy(np.stack(xs)).to(device)
        yb = torch.from_numpy(np.stack(ys))[:, None].to(device)
        vb = torch.from_numpy(np.stack(vs))[:, None].to(device)
        out = model(xb)
        logits = out["seg"][-1]  # full-resolution segmentation output
        bce = (F.binary_cross_entropy_with_logits(logits, yb, reduction="none") * vb).sum() / vb.sum()
        p = torch.sigmoid(logits) * vb
        dice = 1 - (2 * (p * yb).sum() + 1) / (p.sum() + (yb * vb).sum() + 1)
        loss = 0.7 * bce + 0.3 * dice
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step % 10 == 0 or step == 1:
            print(f"step {step:3d}/{steps}  loss {loss.item():.4f}")
    ckpt.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": model.state_dict()}, ckpt)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workdir", type=Path, required=True, help="new, empty output directory")
    ap.add_argument("--steps", type=int, default=60)
    args = ap.parse_args()
    wd = args.workdir
    if wd.exists() and any(wd.iterdir()):
        raise SystemExit(f"{wd} is not empty; use a new directory.")
    inp, ref = wd / "input_lines", wd / "reference"
    inp.mkdir(parents=True)
    ref.mkdir()

    raw, env, rms, mask = make_profile()
    np.savez_compressed(inp / "SYN_line01.npz", raw=raw, env=env, rms=rms)
    np.savez_compressed(ref / "SYN_line01.npz", mask=mask)
    print("synthetic profile:", raw.shape, f"AT fraction {np.mean(mask == 1):.3f}")

    ckpt = wd / "checkpoints" / "demo_model.pt"
    train_demo(raw, env, rms, mask, ckpt, args.steps)

    pred = wd / "predictions"
    subprocess.run([sys.executable, str(ROOT / "scripts" / "run_paper_inference.py"),
                    "--line-dir", str(inp), "--checkpoint", str(ckpt),
                    "--output-dir", str(pred), "--profile", "common", "--no-amp"], check=True)
    subprocess.run([sys.executable, str(ROOT / "scripts" / "evaluate_full_lines.py"),
                    "--reference-dir", str(ref), "--prediction-dir", str(pred),
                    "--prediction-key", "pred_bin_pp", "--sample-interval-ms", "1.0",
                    "--output", str(wd / "metrics.csv")], check=True)
    print("\nmetrics.csv:")
    print((wd / "metrics.csv").read_text())


if __name__ == "__main__":
    main()
