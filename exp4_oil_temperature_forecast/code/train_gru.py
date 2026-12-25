"""Causal GRU state-space forecaster for the transformer oil-temperature task.

Two input views are supported:
  raw    : five continuous schedules + forward-filled effective mode (6 channels)
  phys   : the 18 curated nonlinear channels + mode age + switch indicator

The GRU reads the 168 known hourly plan records in order.  At each future hour
72..167 (zero-based) a one-dimensional readout predicts that hour's oil
temperature.  Only that hour's causal recurrent state is used, so no plan
scheduled after the target hour leaks into an earlier forecast.

Usage (project root):
    python code/train_gru.py --view raw --seed 20261221
    python code/train_gru.py --view phys --seed 20261222
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "work" / "pylibs"))

import numpy as np
import torch
import torch.nn as nn

from features import effective_mode, poly_channels


class GRUForecast(nn.Module):
    def __init__(self, in_channels: int, hidden: int = 160, layers: int = 2, drop: float = 0.15):
        super().__init__()
        self.gru = nn.GRU(in_channels, hidden, num_layers=layers, batch_first=True, dropout=drop)
        self.head = nn.Sequential(nn.LayerNorm(hidden), nn.Linear(hidden, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h, _ = self.gru(x)
        # Rows 72..167 correspond to future hours 1..96.
        return self.head(h[:, 72:, :]).squeeze(-1)


def build_inputs(x: np.ndarray, view: str) -> np.ndarray:
    if view == "raw":
        eff = effective_mode(x)
        return np.concatenate([x[..., :4], eff[..., None], x[..., 5:6]], axis=-1).astype(np.float32)
    if view == "phys":
        channels = [z for _, z in poly_channels(x)]
        eff = effective_mode(x)
        # Age since the last regime change, and the signed switch indicator.
        age = np.zeros_like(eff)
        for t in range(1, eff.shape[1]):
            same = eff[:, t] == eff[:, t - 1]
            age[:, t] = np.where(same, age[:, t - 1] + 1, 0)
        switch = np.zeros_like(eff)
        switch[:, 1:] = (eff[:, 1:] != eff[:, :-1]).astype(np.float32) * np.sign(eff[:, 1:] - eff[:, :-1])
        channels += [age / 24.0, switch]
        return np.stack(channels, axis=-1).astype(np.float32)
    raise ValueError(view)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--view", choices=["raw", "phys"], default="raw")
    ap.add_argument("--tag", default=None, help="artifact name; defaults to gru_<view>")
    ap.add_argument("--seed", type=int, default=20261221)
    ap.add_argument("--hidden", type=int, default=160)
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--drop", type=float, default=0.15)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--max-epochs", type=int, default=60)
    ap.add_argument("--patience", type=int, default=14)
    ap.add_argument("--threads", type=int, default=20)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    x = np.load(ROOT / "extracted_student" / "train_x.npy").astype(np.float32)
    y = np.load(ROOT / "extracted_student" / "train_y.npy").astype(np.float32)
    xt = np.load(ROOT / "extracted_student" / "test_x.npy").astype(np.float32)
    split = np.load(ROOT / "work" / "split.npz")
    tr, va, te = split["tr"], split["va"], split["te"]
    f = build_inputs(x, args.view)
    ft = build_inputs(xt, args.view)
    # Feature statistics come from the training split only.
    mu = f[tr].mean(axis=(0, 1))
    sd = f[tr].std(axis=(0, 1))
    sd[sd < 1e-6] = 1.0
    f = (f - mu) / sd
    ft = (ft - mu) / sd
    ym = float(y[tr].mean())
    yc = y - ym
    xtr = torch.from_numpy(f[tr])
    ytr = torch.from_numpy(yc[tr])
    xva = torch.from_numpy(f[va])
    yva = y[va]
    tag = args.tag or f"gru_{args.view}"
    print("view", args.view, "shape", f.shape, "ymean", ym, flush=True)

    def predict(model, a, bs=512):
        model.eval()
        out = []
        with torch.no_grad():
            for i in range(0, len(a), bs):
                out.append(model(a[i : i + bs]).numpy())
        return np.concatenate(out) + ym

    model = GRUForecast(f.shape[-1], args.hidden, args.layers, args.drop)
    print("params", sum(p.numel() for p in model.parameters()), flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, patience=4, factor=0.5, min_lr=1e-5)
    lossfn = nn.L1Loss()
    best = (999.0, None, 0)
    t0 = time.time()
    hist = []
    for ep in range(1, args.max_epochs + 1):
        model.train()
        perm = torch.randperm(len(xtr))
        tot = 0.0
        for i in range(0, len(xtr), args.batch_size):
            ix = perm[i : i + args.batch_size]
            pred = model(xtr[ix])
            loss = lossfn(pred, ytr[ix])
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 3.0)
            opt.step()
            tot += loss.item() * len(ix)
        trmae = tot / len(xtr)
        pv = predict(model, xva)
        vmae = float(np.abs(pv - yva).mean())
        vrmse = float(np.sqrt(((pv - yva) ** 2).mean()))
        sched.step(vmae)
        hist.append({"epoch": ep, "train_mae": trmae, "val_mae": vmae, "val_rmse": vrmse, "lr": opt.param_groups[0]["lr"]})
        if vmae < best[0]:
            best = (vmae, copy.deepcopy(model.state_dict()), ep)
            torch.save(best[1], ROOT / "work" / f"{tag}_best.pt")
            np.savez(ROOT / "work" / f"{tag}_pred.npz", val=pv)
        print(f"ep {ep:03d} train {trmae:.4f} val {vmae:.4f} rmse {vrmse:.4f} lr {opt.param_groups[0]['lr']:.1e} sec {time.time()-t0:.1f}", flush=True)
        (ROOT / "work" / f"{tag}_hist.json").write_text(json.dumps({"args": vars(args), "hist": hist, "best_val": best[0], "best_ep": best[2]}, indent=2), encoding="utf-8")
        if ep - best[2] >= args.patience:
            print("early stop", flush=True)
            break

    # Restore the best validation weights and make predictions without refitting.
    model.load_state_dict(best[1])
    pv = predict(model, xva)
    ph = predict(model, torch.from_numpy(f[te]))
    pt = predict(model, torch.from_numpy(ft))
    np.savez(
        ROOT / "work" / f"pred_{tag}.npz",
        val=pv.astype(np.float32),
        test_holdout=ph.astype(np.float32),
        test=pt.astype(np.float32),
    )
    metrics = {
        "model": tag,
        "family": "因果GRU状态空间模型",
        "seed": args.seed,
        "in_channels": int(f.shape[-1]),
        "hidden": args.hidden,
        "layers": args.layers,
        "dropout": args.drop,
        "params": int(sum(p.numel() for p in model.parameters())),
        "best_epoch": best[2],
        "best_val_mae": best[0],
        "val_mae": float(np.abs(pv - yva).mean()),
        "val_rmse": float(np.sqrt(((pv - yva) ** 2).mean())),
        "test_mae": float(np.abs(ph - y[te]).mean()),
        "test_rmse": float(np.sqrt(((ph - y[te]) ** 2).mean())),
        "train_time_sec": time.time() - t0,
        "args": vars(args),
    }
    (ROOT / "results" / f"{tag}_metrics.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")
    print("BEST", best[2], best[0], "saved", tag, flush=True)


if __name__ == "__main__":
    main()
