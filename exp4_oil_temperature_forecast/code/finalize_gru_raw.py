"""Package the weights/history of the first raw-input GRU into the shared format.

The first GRU was trained with the same architecture/configuration as
`train_gru.py --view raw --seed 20261221`; this helper only computes held-out
and test_x predictions from its saved best-validation weights.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "work" / "pylibs"))

import numpy as np
import torch

from train_gru import GRUForecast, build_inputs


def main() -> None:
    torch.set_num_threads(4)
    x = np.load(ROOT / "extracted_student" / "train_x.npy").astype(np.float32)
    y = np.load(ROOT / "extracted_student" / "train_y.npy").astype(np.float32)
    xt = np.load(ROOT / "extracted_student" / "test_x.npy").astype(np.float32)
    split = np.load(ROOT / "work" / "split.npz")
    tr, va, te = split["tr"], split["va"], split["te"]
    f = build_inputs(x, "raw")
    ft = build_inputs(xt, "raw")
    mu = f[tr].mean(axis=(0, 1))
    sd = f[tr].std(axis=(0, 1))
    f = ((f - mu) / sd).astype(np.float32)
    ft = ((ft - mu) / sd).astype(np.float32)
    ym = float(y[tr].mean())
    model = GRUForecast(6, 160, 2, 0.15)
    state = torch.load(ROOT / "work" / "gru_best.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    model.eval()
    def pred(a, bs=512):
        out = []
        with torch.no_grad():
            for i in range(0, len(a), bs):
                out.append(model(torch.from_numpy(a[i : i + bs])).numpy())
        return np.concatenate(out) + ym
    pv, ph, pt = pred(f[va]), pred(f[te]), pred(ft)
    np.savez(ROOT / "work" / "pred_gru_raw.npz", val=pv.astype(np.float32), test_holdout=ph.astype(np.float32), test=pt.astype(np.float32))
    h = json.loads((ROOT / "work" / "gru_hist.json").read_text(encoding="utf-8"))
    best_ep = int(h["best_ep"])
    train_best = None
    for row in h["hist"]:
        if int(row[0]) == best_ep:
            train_best = float(row[1])
            break
    metrics = {
        "model": "gru_raw", "family": "因果GRU状态空间模型", "seed": 20261221,
        "in_channels": 6, "hidden": 160, "layers": 2, "dropout": 0.15,
        "params": int(sum(p.numel() for p in model.parameters())),
        "best_epoch": best_ep, "best_val_mae": float(h["best_val"]),
        "train_mae_at_best": train_best,
        "val_mae": float(np.abs(pv - y[va]).mean()),
        "val_rmse": float(np.sqrt(((pv - y[va]) ** 2).mean())),
        "test_mae": float(np.abs(ph - y[te]).mean()),
        "test_rmse": float(np.sqrt(((ph - y[te]) ** 2).mean())),
        "epochs_run": len(h["hist"]),
        "notes": "Trained with train-only split; test_holdout = internal 1,368 samples; test = test_x.",
    }
    (ROOT / "results" / "gru_raw_metrics.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")
    # Normalise history for figures while retaining the original file.
    norm = {"args": {"view": "raw", "seed": 20261221, "hidden": 160, "layers": 2, "dropout": 0.15}, "hist": [], "best_val": h["best_val"], "best_ep": best_ep}
    for row in h["hist"]:
        norm["hist"].append({"epoch": int(row[0]), "train_mae": float(row[1]), "val_mae": float(row[2]), "val_rmse": float(row[3]), "lr": None})
    (ROOT / "work" / "gru_raw_hist_norm.json").write_text(json.dumps(norm, ensure_ascii=False, indent=2), encoding="utf-8")
    print(metrics)


if __name__ == "__main__":
    main()
