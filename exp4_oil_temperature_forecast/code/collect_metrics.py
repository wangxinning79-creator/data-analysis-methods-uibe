"""Collect verified metrics, choose the validation ensemble, and write the CSV.

Run after all models have been trained:
    python code/collect_metrics.py
The teacher's 3,389 test labels are unavailable; the CSV is the only output
that uses test_x.  All model selection uses the validation split.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "work" / "pylibs"))

import numpy as np
import pandas as pd

from features import effective_mode

RES = ROOT / "results"
WORK = ROOT / "work"


def jload(name):
    return json.loads((RES / name).read_text(encoding="utf-8"))


def jdump(obj, path):
    Path(path).write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")


def mae(y, p):
    return float(np.mean(np.abs(y - p)))


def rmse(y, p):
    return float(np.sqrt(np.mean((y - p) ** 2)))


def main() -> None:
    x = np.load(ROOT / "extracted_student" / "train_x.npy").astype(np.float32)
    y = np.load(ROOT / "extracted_student" / "train_y.npy").astype(np.float32)
    split = np.load(WORK / "split.npz")
    tr, va, te = split["tr"], split["va"], split["te"]
    yv, yte = y[va], y[te]
    ridge = jload("ridge_and_baselines.json")
    masters = {}
    # Baselines and ridge versions.
    for rid, model in [
        ("global_median", "global_median"),
        ("future_mode_median", "future_mode_median"),
        ("ridge_linear", "ridge_linear_selected"),
        ("poly12", "poly12_selected"),
        ("poly15", "poly15_selected"),
        ("poly18", "poly18_selected"),
    ]:
        rec = next(r for r in ridge if r["model"] == model).copy()
        rec["id"] = rid
        masters[rid] = rec
    q = min((r for r in ridge if r["model"] == "quadratic_all27"), key=lambda r: r["val_mae"]).copy()
    q["id"] = "quadratic_overcomplete"
    masters[q["id"]] = q
    # ML models.
    for rid, fn in [
        ("mlp_raw", "mlp_metrics.json"),
        ("mlp_poly18", "mlp_metrics.json"),
        ("extratrees_raw", "extratrees_metrics.json"),
        ("hgb", "hgb_metrics.json"),
    ]:
        r = jload(fn)
        if fn == "mlp_metrics.json":
            r = r[rid]
        r = dict(r)
        r["id"] = rid
        masters[rid] = r
    # GRU metrics are produced by train_gru.py (or finalize_gru_raw.py).
    for rid, fn in [("gru_raw", "gru_raw_metrics.json"), ("gru_phys", "gru_phys_metrics.json")]:
        r = jload(fn)
        r = dict(r)
        r["id"] = rid
        # Attach training MAE at the selected epoch from its history.
        hist_file = WORK / (f"gru_{'phys' if rid == 'gru_phys' else 'raw'}_hist.json")
        if not hist_file.exists():
            hist_file = WORK / "gru_hist.json"
        if hist_file.exists():
            h = json.loads(hist_file.read_text(encoding="utf-8"))
            hist = h["hist"]
            best_ep = int(r.get("best_epoch", h.get("best_ep", 0)))
            for row in hist:
                if isinstance(row, dict):
                    if row["epoch"] == best_ep:
                        r["train_mae_at_best"] = row["train_mae"]
                        break
                elif int(row[0]) == best_ep:
                    r["train_mae_at_best"] = float(row[1])
                    break
        masters[rid] = r

    # Validation predictions for the two GRUs and the nonlinear ridge.
    g1 = np.load(WORK / "pred_gru_raw.npz")
    g2 = np.load(WORK / "pred_gru_phys.npz")
    r18 = np.load(WORK / "pred_poly18.npz")
    g1v, g2v, rv = g1["val"], g2["val"], r18["val"]
    # Check alignment among validation predictions.
    assert g1v.shape == g2v.shape == rv.shape == yv.shape
    ws = np.linspace(0.0, 1.0, 1001)
    vals = np.array([mae(yv, w * g1v + (1 - w) * g2v) for w in ws])
    w_best = float(ws[int(np.argmin(vals))])
    # Fine search.
    fine = np.linspace(max(0, w_best - 0.002), min(1, w_best + 0.002), 401)
    vals_fine = np.array([mae(yv, w * g1v + (1 - w) * g2v) for w in fine])
    w_best = float(fine[int(np.argmin(vals_fine))])
    blend_v = w_best * g1v + (1 - w_best) * g2v
    # Robustness check: can a small ridge weight improve the GRU blend?
    ridge_probe = None
    best_probe = (mae(yv, blend_v), 0.0)
    for wr in np.linspace(0, 0.15, 76):
        # For each ridge weight, re-optimise the within-GRU split on a coarse grid.
        for w in np.linspace(0.35, 0.65, 61):
            pv = (1 - wr) * (w * g1v + (1 - w) * g2v) + wr * rv
            v = mae(yv, pv)
            if v < best_probe[0]:
                best_probe = (float(v), float(wr))
    ridge_probe = {
        "gru_only_val": mae(yv, blend_v),
        "best_val": float(best_probe[0]),
        "best_ridge_weight": float(best_probe[1]),
    }
    # Final ensemble is kept as the simpler pure two-GRU blend; the ridge
    # probe is recorded as a robustness check only.
    use_ridge = False
    if use_ridge:
        wr = ridge_probe["best_ridge_weight"]
        # Recover the best w for this wr.
        tmp = []
        for w in np.linspace(0.35, 0.65, 601):
            tmp.append((mae(yv, (1 - wr) * (w * g1v + (1 - w) * g2v) + wr * rv), w))
        _, w_used = min(tmp)
        w_g1, w_g2, w_r = (1 - wr) * w_used, (1 - wr) * (1 - w_used), wr
        final_val = w_g1 * g1v + w_g2 * g2v + w_r * rv
        final_test = w_g1 * g1["test_holdout"] + w_g2 * g2["test_holdout"] + w_r * r18["val"]
        final_sub = w_g1 * g1["test"] + w_g2 * g2["test"] + w_r * r18["test"]
    else:
        w_g1, w_g2, w_r = w_best, 1 - w_best, 0.0
        final_val, final_test, final_sub = blend_v, w_best * g1["test_holdout"] + (1 - w_best) * g2["test_holdout"], w_best * g1["test"] + (1 - w_best) * g2["test"]
    ens = {
        "id": "ensemble",
        "model": "ensemble",
        "family": "双 GRU 验证集加权集成",
        "val_mae": mae(yv, final_val),
        "val_rmse": rmse(yv, final_val),
        "test_mae": mae(yte, final_test),
        "test_rmse": rmse(yte, final_test),
        "weights": {"gru_raw": float(w_g1), "gru_phys": float(w_g2), "poly18": float(w_r)},
        "gru_error_corr": float(np.corrcoef((g1v - yv).ravel(), (g2v - yv).ravel())[0, 1]),
        "ridge_blend": ridge_probe,
    }
    masters["ensemble"] = ens
    np.savez(WORK / "pred_ensemble.npz", val=final_val.astype(np.float32), test_holdout=final_test.astype(np.float32), test=final_sub.astype(np.float32))
    jdump(ens, RES / "ensemble_metrics.json")
    jdump(ridge_probe, RES / "ridge_blend_probe.json")

    # Ordered master list, including the extra ablation versions used by tables.
    order = [
        "global_median", "future_mode_median", "ridge_linear", "poly12", "poly15", "poly18",
        "quadratic_overcomplete", "extratrees_raw", "hgb", "mlp_raw", "mlp_poly18",
        "gru_raw", "gru_phys", "ensemble",
    ]
    out = [masters[k] for k in order]
    jdump(out, RES / "master_metrics.json")

    # Error diagnostics for the selected ensemble and the strong ridge comparator.
    mode_va = effective_mode(x[va])[:, 72:]
    diag = {}
    for name, pv in [("ensemble", final_val), ("poly18", rv), ("gru_raw", g1v), ("gru_phys", g2v)]:
        err = pv - yv
        ae = np.abs(err)
        per_h = ae.mean(axis=0)
        sample = ae.mean(axis=1)
        rec = {
            "per_h_mae": [float(v) for v in per_h],
            "per_h_mae_min": float(per_h.min()),
            "per_h_mae_max": float(per_h.max()),
            "segment_mae": [float(ae[:, i : i + 24].mean()) for i in range(0, 96, 24)],
            "per_sample_mean_mae": float(sample.mean()),
            "per_sample_std_mae": float(sample.std(ddof=1)),
            "sample_mae_percentiles": {str(p): float(np.percentile(sample, p)) for p in [50, 75, 90, 95, 99, 100]},
            "mode_mae": {str(int(v)): float(ae[mode_va == v].mean()) for v in (-1, 1)},
            "mode_bias": {str(int(v)): float(err[mode_va == v].mean()) for v in (-1, 1)},
            "abs_error_quantiles": {str(p): float(np.percentile(ae, p)) for p in [50, 90, 95, 99, 99.9, 100]},
            "bias": float(err.mean()),
        }
        if name == "ensemble":
            # Deterministic examples used in the report's trajectory figure.
            switch = (np.diff(mode_va, axis=1) != 0).any(axis=1)
            chosen = []
            used = set()
            def closest_in(mask, target_percentile):
                cand = np.flatnonzero(mask)
                target = np.percentile(sample[cand], target_percentile)
                order = cand[np.argsort(np.abs(sample[cand] - target))]
                for i in order:
                    if int(i) not in used:
                        used.add(int(i))
                        return int(i)
                return int(order[0])
            specs = [
                ("典型样本（误差中位数）", np.ones(len(yv), dtype=bool), 50),
                ("含模式切换（误差 P75）", switch, 75),
                ("无模式切换（误差 P90）", ~switch, 90),
                ("误差最大的困难样本", np.ones(len(yv), dtype=bool), 100),
            ]
            for title, mask, qq in specs:
                i = closest_in(mask, qq)
                chosen.append({"role": title, "local_index": int(i), "sample_id": int(va[i]), "sample_mae": float(sample[i]), "has_future_switch": bool(switch[i])})
            rec["examples"] = chosen
        diag[name] = rec
    jdump(diag, RES / "error_diagnostics.json")

    # Descriptive statistics used to support task understanding.
    eff = effective_mode(x)
    sw = np.diff(eff, axis=1) != 0
    desc = {
        "target_mean": float(y.mean()), "target_std": float(y.std()), "target_median": float(np.median(y)),
        "target_min": float(y.min()), "target_max": float(y.max()),
        "adjacent_abs_diff_mean": float(np.abs(np.diff(y, axis=1)).mean()),
        "within_sample_std_mean": float(y.std(axis=1).mean()), "between_sample_mean_std": float(y.mean(axis=1).std()),
        "autocorr_lag1": float(np.corrcoef(y[:, :-1].ravel(), y[:, 1:].ravel())[0, 1]),
        "autocorr_lag24": float(np.corrcoef(y[:, :-24].ravel(), y[:, 24:].ravel())[0, 1]),
        "autocorr_lag48": float(np.corrcoef(y[:, :-48].ravel(), y[:, 48:].ravel())[0, 1]),
        "future_high_mode_fraction": float((eff[:, 72:] == 1).mean()),
        "sample_has_future_switch_fraction": float(sw[:, 71:].any(axis=1).mean()),
        "future_switch_mean_per_sample": float(sw[:, 71:].sum(axis=1).mean()),
        "mode_conditional": {str(int(v)): {"mean": float(y[eff[:, 72:] == v].mean()), "median": float(np.median(y[eff[:, 72:] == v]))} for v in (-1, 1)},
    }
    jdump(desc, RES / "descriptive_stats.json")

    # Submission: exactly the supplied ids/order/header, 96 finite forecasts per row.
    sample = pd.read_csv(ROOT / "extracted_student" / "sample_submission.csv")
    pred = np.asarray(final_sub, dtype=np.float64)
    assert pred.shape == (3389, 96)
    assert np.isfinite(pred).all()
    out_df = pd.DataFrame(pred, columns=[f"y_step_{j}" for j in range(1, 97)])
    out_df.insert(0, "sample_id", sample["sample_id"].astype(int).to_numpy())
    assert out_df.columns.tolist() == sample.columns.tolist()
    assert out_df["sample_id"].tolist() == list(range(3389))
    out_df.to_csv(ROOT / "submission.csv", index=False, encoding="utf-8", float_format="%.6f")
    print("Wrote", ROOT / "submission.csv")
    print("Ensemble weights:", ens["weights"])
    print("Val MAE", ens["val_mae"], "internal-test MAE", ens["test_mae"])
    print("Best val model:", min(out, key=lambda r: r["val_mae"])["id"])
    print("Validation ranking:")
    for r in sorted(out, key=lambda z: z["val_mae"]):
        print(f"  {r['id']:24s} {r['val_mae']:.5f}  {r.get('test_mae', float('nan')):.5f}")


if __name__ == "__main__":
    main()
