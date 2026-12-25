"""Direct multi-horizon HistGradientBoosting benchmark (one model per horizon).

Uses only plans up to and including the target hour.  This is a gradient
boosting / machine-learning comparator to the time-series regression and the
recurrent neural forecaster.  Run from the project root:
    python code/train_hgb.py --threads 4
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "work" / "pylibs"))

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor

from features import HORIZON, relative_lag_features


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--max-iter", type=int, default=250)
    args = ap.parse_args()
    x = np.load(ROOT / "extracted_student" / "train_x.npy").astype(np.float32)
    y = np.load(ROOT / "extracted_student" / "train_y.npy").astype(np.float32)
    xt = np.load(ROOT / "extracted_student" / "test_x.npy").astype(np.float32)
    split = np.load(ROOT / "work" / "split.npz")
    tr, va, te = split["tr"], split["va"], split["te"]
    pv = np.zeros_like(y[va])
    ph = np.zeros_like(y[te])
    pt = np.zeros((len(xt), HORIZON), dtype=np.float32)
    t0 = time.time()
    rows = []
    for h in range(1, HORIZON + 1):
        f, names = relative_lag_features(x, h)
        ft, _ = relative_lag_features(xt, h)
        model = HistGradientBoostingRegressor(
            loss="absolute_error",
            max_iter=args.max_iter,
            learning_rate=0.06,
            max_leaf_nodes=31,
            min_samples_leaf=30,
            l2_regularization=1.0,
            max_bins=127,
            random_state=20261221,
            early_stopping=False,
        )
        model.fit(f[tr], y[tr, h - 1])
        pv[:, h - 1] = model.predict(f[va])
        ph[:, h - 1] = model.predict(f[te])
        pt[:, h - 1] = model.predict(ft)
        rows.append({"h": h, "val_mae": float(np.abs(pv[:, h - 1] - y[va, h - 1]).mean())})
        print(f"h {h:02d} val MAE {rows[-1]['val_mae']:.4f} elapsed {time.time()-t0:.1f}s", flush=True)
        del f, ft, model
        np.savez(ROOT / "work" / "pred_hgb.npz", val=pv, test_holdout=ph, test=pt)
        (ROOT / "work" / "hgb_progress.json").write_text(
            json.dumps({"feature_names": names, "n_features": len(names), "rows": rows}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
    metrics = {
        "model": "hist_gradient_boosting",
        "family": "逐步长直推梯度提升树",
        "features": len(names),
        "max_iter": args.max_iter,
        "learning_rate": 0.06,
        "max_leaf_nodes": 31,
        "val_mae": float(np.abs(pv - y[va]).mean()),
        "val_rmse": float(np.sqrt(((pv - y[va]) ** 2).mean())),
        "test_mae": float(np.abs(ph - y[te]).mean()),
        "test_rmse": float(np.sqrt(((ph - y[te]) ** 2).mean())),
        "train_time_sec": time.time() - t0,
    }
    (ROOT / "results" / "hgb_metrics.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")
    print(metrics, flush=True)


if __name__ == "__main__":
    main()
