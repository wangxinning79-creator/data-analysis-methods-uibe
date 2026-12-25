"""Finite-distributed-lag ARX models with L2 shrinkage (tabulated versions).

Run from the project root:
    python code/train_ridge.py
All validation choices are made on the 1,367-sample validation split.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "work" / "pylibs"))

import numpy as np

from features import HORIZON, effective_mode, poly_channels, raw_mode_design

OUT = ROOT / "work"
RES = ROOT / "results"
OUT.mkdir(exist_ok=True)
RES.mkdir(exist_ok=True)


def mae(y: np.ndarray, pred: np.ndarray) -> float:
    return float(np.mean(np.abs(y - pred)))


def rmse(y: np.ndarray, pred: np.ndarray) -> float:
    return float(np.sqrt(np.mean((y - pred) ** 2)))


def ridge_gram(f: np.ndarray, y: np.ndarray, idx: np.ndarray):
    """Centered/standardized Gram matrices for training rows idx."""
    mu = f[idx].mean(axis=0)
    sd = f[idx].std(axis=0)
    sd[sd < 1e-6] = 1.0
    ym = y[idx].mean(axis=0)
    a = (f[idx] - mu) / sd
    b = y[idx] - ym
    g = a.T @ a
    c = a.T @ b
    return mu, sd, ym, g, c, a


def solve_and_predict(f: np.ndarray, y: np.ndarray, idx_fit: np.ndarray, idx_pred: np.ndarray, alpha: float, cache=None):
    if cache is None:
        mu, sd, ym, g, c, a = ridge_gram(f, y, idx_fit)
    else:
        mu, sd, ym, g, c, a = cache
    w = np.linalg.solve(g + alpha * np.eye(g.shape[0], dtype=np.float32), c)
    pred = ym + ((f[idx_pred] - mu) / sd) @ w
    return pred.astype(np.float32), w, a @ w + ym


def main() -> None:
    x = np.load(ROOT / "extracted_student" / "train_x.npy").astype(np.float32)
    y = np.load(ROOT / "extracted_student" / "train_y.npy").astype(np.float32)
    xt = np.load(ROOT / "extracted_student" / "test_x.npy").astype(np.float32)
    split = np.load(OUT / "split.npz")
    tr, va, te = split["tr"], split["va"], split["te"]
    all_idx = np.arange(len(x))
    records: list[dict] = []
    preds: dict[str, np.ndarray] = {}
    t0 = time.time()

    # ---- Simple baselines: training labels only. ----
    eff_tr = effective_mode(x[tr])[:, 72:]
    eff_va = effective_mode(x[va])[:, 72:]
    eff_te = effective_mode(x[te])[:, 72:]
    for name, val in [
        ("global_mean", float(y[tr].mean())),
        ("global_median", float(np.median(y[tr]))),
    ]:
        pv = np.full_like(y[va], val, dtype=np.float32)
        pt = np.full_like(y[te], val, dtype=np.float32)
        preds[name] = (pv, pt)
        records.append({"model": name, "family": "基线", "val_mae": mae(y[va], pv), "val_rmse": rmse(y[va], pv), "test_mae": mae(y[te], pt), "test_rmse": rmse(y[te], pt)})
    for kind in ["mean", "median"]:
        pv = np.empty_like(y[va])
        pt = np.empty_like(y[te])
        for h in range(HORIZON):
            for v in (-1.0, 1.0):
                val = getattr(np, kind)(y[tr][eff_tr[:, h] == v, h])
                pv[eff_va[:, h] == v, h] = val
                pt[eff_te[:, h] == v, h] = val
        name = f"future_mode_{kind}"
        preds[name] = (pv, pt)
        records.append({"model": name, "family": "基线（有效模式）", "val_mae": mae(y[va], pv), "val_rmse": rmse(y[va], pv), "test_mae": mae(y[te], pt), "test_rmse": rmse(y[te], pt)})

    # ---- Linear distributed-lag ARX. ----
    f_lin = raw_mode_design(x)
    cache = ridge_gram(f_lin, y, tr)
    best = (999.0, None, None, None)
    for alpha in [100, 300, 1000, 3000, 10000]:
        pv, w, ptr = solve_and_predict(f_lin, y, tr, va, alpha, cache)
        rec = {"model": "ridge_linear", "family": "线性ARX岭回归", "alpha": alpha, "val_mae": mae(y[va], pv), "val_rmse": rmse(y[va], pv)}
        records.append(rec)
        if rec["val_mae"] < best[0]:
            best = (rec["val_mae"], alpha, pv, w)
    alpha_lin = best[1]
    # Held-out predictions and full-labelled-data refit for test_x.
    pv_lin, w_lin, ptr_lin = solve_and_predict(f_lin, y, tr, va, alpha_lin, cache)
    mu, sd, ym, _, _, _ = cache
    w_full = np.linalg.solve(cache[3] + alpha_lin * np.eye(f_lin.shape[1], dtype=np.float32), cache[4])
    xt_lin = raw_mode_design(xt)
    pt_refit = ym + ((xt_lin - mu) / sd) @ w_full
    pt_holdout = ym + ((raw_mode_design(x[te]) - mu) / sd) @ w_lin
    preds["ridge_linear"] = (pv_lin, pt_refit)
    records.append({"model": "ridge_linear_selected", "family": "线性ARX岭回归", "alpha": alpha_lin, "val_mae": mae(y[va], pv_lin), "val_rmse": rmse(y[va], pv_lin), "test_mae": mae(y[te], pt_holdout), "test_rmse": rmse(y[te], pt_holdout)})
    print("linear best", alpha_lin, best[2].shape, flush=True)

    # ---- Curated nonlinear distributed-lag ARX. ----
    channels = poly_channels(x)
    channel_names = [name for name, _ in channels]
    for tag, nch, alphas in [
        ("poly12", 12, [300, 1000, 3000]),
        ("poly15", 15, [300, 500, 1000, 3000]),
        ("poly18", 18, [300, 500, 750, 1000, 1500, 2000, 3000]),
    ]:
        f = np.stack([z for _, z in channels[:nch]], axis=2).reshape(len(x), -1)
        ch_xt = poly_channels(xt)
        ft = np.stack([z for _, z in ch_xt[:nch]], axis=2).reshape(len(xt), -1)
        cache = ridge_gram(f, y, tr)
        best = (999.0, None, None, None)
        for alpha in alphas:
            pv, w, ptr = solve_and_predict(f, y, tr, va, alpha, cache)
            rec = {"model": tag, "family": "非线性ARX岭回归", "n_channels": nch, "alpha": alpha, "val_mae": mae(y[va], pv), "val_rmse": rmse(y[va], pv)}
            records.append(rec)
            if rec["val_mae"] < best[0]:
                best = (rec["val_mae"], alpha, pv, w)
        alpha_best = best[1]
        mu, sd, ym, g, c, _ = cache
        w = np.linalg.solve(g + alpha_best * np.eye(g.shape[0], dtype=np.float32), c)
        # Unseen internal test: fit only on training split.
        ft_te = None
        # Predict held-out test via the train-only solution w.
        # f for test_x rows in te is below; holdout means from original x.
        base_te = np.stack([z for _, z in channels[:nch]], axis=2).reshape(len(x), -1)[te]
        pt_holdout = ym + ((base_te - mu) / sd) @ w
        # Refit on all 13,673 labelled samples for the actual test submission.
        f_all = np.stack([z for _, z in channels[:nch]], axis=2).reshape(len(x), -1)
        mu_a = f_all.mean(axis=0)
        sd_a = f_all.std(axis=0)
        sd_a[sd_a < 1e-6] = 1.0
        ym_a = y.mean(axis=0)
        a = (f_all - mu_a) / sd_a
        ga = a.T @ a
        ca = a.T @ (y - ym_a)
        wa = np.linalg.solve(ga + alpha_best * np.eye(ga.shape[0], dtype=np.float32), ca)
        pt_refit = ym_a + ((ft - mu_a) / sd_a) @ wa
        preds[tag] = (best[2], pt_refit)
        records.append({"model": tag + "_selected", "family": "非线性ARX岭回归", "n_channels": nch, "alpha": alpha_best, "val_mae": mae(y[va], best[2]), "val_rmse": rmse(y[va], best[2]), "test_mae": mae(y[te], pt_holdout), "test_rmse": rmse(y[te], pt_holdout)})
        print(tag, "nchan", nch, "best alpha", alpha_best, "val MAE", round(best[0], 5), "elapsed", round(time.time()-t0, 1), flush=True)
        if tag == "poly18":
            np.savez(ROOT / "work" / "ridge18_coefficients.npz", w=wa, mu=mu_a, sd=sd_a, ym=ym_a)
            (ROOT / "work" / "poly18_channel_names.json").write_text(json.dumps(channel_names), encoding="utf-8")
            np.save(ROOT / "work" / "ridge18_selected_alpha.npy", np.array([alpha_best], dtype=np.float32))

    # ---- Negative control: over-complete quadratic library. ----
    e = effective_mode(x)
    z6 = np.stack([x[..., 0], x[..., 1], x[..., 2], x[..., 3], e, x[..., 5]], axis=-1)
    names6 = ["load", "cool", "disturb", "ambient", "mode", "aux"]
    qch, qnames = [], []
    for j in range(6):
        for k in range(j, 6):
            qch.append(z6[..., j] * z6[..., k])
            qnames.append(names6[j] + "*" + names6[k])
    fq = np.stack([z6[..., j] for j in range(6)] + qch, axis=2).reshape(len(x), -1)
    cache = ridge_gram(fq, y, tr)
    for alpha in [300, 1000, 3000, 10000]:
        pv, _, _ = solve_and_predict(fq, y, tr, va, alpha, cache)
        records.append({"model": "quadratic_all27", "family": "非线性ARX岭回归（过完备对照）", "n_channels": 27, "alpha": alpha, "val_mae": mae(y[va], pv), "val_rmse": rmse(y[va], pv)})
    del fq, cache
    print("quadratic negative control done", flush=True)

    # Save validation/internal-test predictions for later blending and plotting.
    for name, (pv, pt) in preds.items():
        np.savez(OUT / f"pred_{name}.npz", val=pv, test=pt)
    (RES / "ridge_and_baselines.json").write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")
    print("saved", len(records), "records; total sec", round(time.time()-t0, 1))


if __name__ == "__main__":
    main()
