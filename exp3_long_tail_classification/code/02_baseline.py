# -*- coding: utf-8 -*-
"""02 V1 基线：像素级 KNN 与多项逻辑回归（softmax 回归）。

设计要点
--------
* 完全不做特征工程，只用 3072 维原始像素（/255），作为整条实验链的参照下限；
* KNN 额外实现「按类别样本数反比加权」的平衡投票版本，用来检验长尾对近邻法的伤害；
* 逻辑回归先做逐维标准化再拟合（否则 lbfgs 在原始像素上病态、收敛极慢），
  分「无加权 / 类别平衡加权」两种，观察 Macro-F1 与少数类召回的变化；
* 5 折 × 5 次重复分层交叉验证；超参选择在 3 次重复上完成，最优配置再跑满 5 次重复，
  结果写入 results/metrics/v1_*.json 与 OOF 概率。

用法：python -u code/02_baseline.py
"""
from __future__ import annotations

import itertools
import time
import warnings

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

import common as C

warnings.filterwarnings("ignore", category=FutureWarning)


# --------------------------------------------------------------------------- #
# 平衡 KNN
# --------------------------------------------------------------------------- #
class BalancedKNN:
    """距离加权 KNN；class_power>0 时按 (1/n_c)^class_power 对类别投票加权。"""

    def __init__(self, k=7, class_power=0.0, metric="cosine"):
        self.k = k
        self.class_power = class_power
        self.metric = metric

    def fit(self, X, y):
        self.X = np.asarray(X, dtype=np.float64)
        self.y = np.asarray(y)
        self.counts = np.bincount(self.y, minlength=C.N_CLASS).astype(float)
        self.cw = (1.0 / np.maximum(self.counts, 1)) ** self.class_power
        if self.metric == "cosine":
            self.Xn = self.X / (np.linalg.norm(self.X, axis=1, keepdims=True) + 1e-12)
        return self

    def predict_proba(self, X):
        X = np.asarray(X, dtype=np.float64)
        if self.metric == "cosine":
            Xn = X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-12)
            dist = 1.0 - Xn @ self.Xn.T
        else:
            d2 = (X ** 2).sum(1)[:, None] + (self.X ** 2).sum(1)[None, :] - 2 * X @ self.X.T
            dist = np.sqrt(np.maximum(d2, 0))
        idx = np.argsort(dist, axis=1)[:, : self.k]
        proba = np.zeros((len(X), C.N_CLASS))
        for i in range(len(X)):
            lab = self.y[idx[i]]
            w = (1.0 / (dist[i, idx[i]] + 1e-6)) * self.cw[lab]
            np.add.at(proba[i], lab, w)
        return proba / (proba.sum(1, keepdims=True) + 1e-12)

    def predict(self, X):
        return self.predict_proba(X).argmax(1)


def make_lr(Cval, balanced):
    return Pipeline([
        ("sc", StandardScaler()),
        ("clf", LogisticRegression(C=Cval, max_iter=1000, tol=1e-3, solver="lbfgs",
                                   class_weight="balanced" if balanced else None,
                                   random_state=C.SEED)),
    ])


def run_cv(X, y, fit_predict, folds):
    """fit_predict(Xtr, ytr, Xva) -> proba。返回 OOF (n_repeats, n, 10)。"""
    n_repeats = max(r for _, _, r, _ in folds) + 1
    oof = np.zeros((n_repeats, len(y), C.N_CLASS), dtype=np.float32)
    for tr, va, r, k in folds:
        oof[r, va] = fit_predict(X[tr], y[tr], X[va])
    return oof


def subset_repeats(folds, n):
    return [f for f in folds if f[2] < n]


def main():
    print("=" * 72)
    print("V1 基线：像素级 KNN / 逻辑回归")
    print("=" * 72)
    train, sub, classes = C.load_meta()
    X32, y = C.load_images("train", train.image_id.values), train.label.values
    X = X32.reshape(len(y), -1).astype(np.float32) / 255.0
    print(f"train {X.shape}, 类别计数 {C.class_counts(y).tolist()}")

    folds5 = C.make_folds(y, 5, 5, C.SEED)
    folds3 = subset_repeats(folds5, 3)
    results = {}

    # ---------------- KNN 扫描（便宜，直接 5 次重复） ----------------
    print("\n[1] KNN 超参数扫描（k × 平衡指数）")
    rows = []
    best = None
    for k, cp in itertools.product([1, 3, 5, 7, 11, 15], [0.0, 0.5, 1.0]):
        t0 = time.time()
        oof = run_cv(X, y, lambda a, b, c, k=k, cp=cp: BalancedKNN(k, cp, "cosine").fit(a, b).predict_proba(c),
                     folds5)
        sc = C.repeated_cv_score(y, oof, 5, 5)
        rows.append(dict(model="KNN", k=k, class_power=cp, metric="cosine",
                         macro_f1=sc["mean"], macro_f1_std=sc["std"]))
        if best is None or sc["mean"] > best[0]:
            best = (sc["mean"], k, cp, oof)
        print(f"  k={k:2d} class_power={cp:.1f} → Macro-F1 {sc['mean']:.4f} ± {sc['std']:.4f} "
              f"({time.time()-t0:.0f}s)")
    pd.DataFrame(rows).sort_values("macro_f1", ascending=False).to_csv(
        C.MET / "v1_knn_grid.csv", index=False, encoding="utf-8-sig")
    _, bk, bcp, knn_oof = best
    knn_sc = C.repeated_cv_score(y, knn_oof, 5, 5)
    print(f"  最优 KNN: k={bk}, class_power={bcp}, Macro-F1={knn_sc['mean']:.4f}")
    C.save_oof("v1_knn", knn_oof)
    results["knn"] = dict(name=f"KNN (k={bk}, 平衡指数={bcp})", **knn_sc,
                          bundle=C.metrics_bundle(y, knn_oof.mean(0).argmax(1)))

    # ---------------- 逻辑回归扫描（3 次重复选参，5 次重复出 OOF） ----------------
    print("\n[2] 多项逻辑回归扫描（C × 是否类别平衡），3 次重复选参")
    rows = []
    best = None
    for Cval, balanced in itertools.product([0.003, 0.01, 0.03, 0.1, 1.0], [False, True]):
        t0 = time.time()
        oof = run_cv(X, y, lambda a, b, c, cv=Cval, bal=balanced: make_lr(cv, bal).fit(a, b).predict_proba(c),
                     folds3)
        sc = C.repeated_cv_score(y, oof, 3, 3)
        rows.append(dict(model="LogReg", C=Cval, balanced=balanced,
                         macro_f1=sc["mean"], macro_f1_std=sc["std"]))
        if best is None or sc["mean"] > best[0]:
            best = (sc["mean"], Cval, balanced)
        print(f"  C={Cval:<6} balanced={str(balanced):<5} → Macro-F1 {sc['mean']:.4f} ± {sc['std']:.4f} "
              f"({time.time()-t0:.0f}s)")
    pd.DataFrame(rows).sort_values("macro_f1", ascending=False).to_csv(
        C.MET / "v1_logreg_grid.csv", index=False, encoding="utf-8-sig")
    _, bC, bbal = best
    print(f"  最优逻辑回归: C={bC}, balanced={bbal}；在 5 次重复上重跑")
    lr_oof = run_cv(X, y, lambda a, b, c: make_lr(bC, bbal).fit(a, b).predict_proba(c), folds5)
    lr_sc = C.repeated_cv_score(y, lr_oof, 5, 5)
    print(f"  逻辑回归 Macro-F1={lr_sc['mean']:.4f} ± {lr_sc['std']:.4f}")
    C.save_oof("v1_logreg", lr_oof)
    results["logreg"] = dict(name=f"多项逻辑回归 (C={bC}, balanced={bbal})", **lr_sc,
                             bundle=C.metrics_bundle(y, lr_oof.mean(0).argmax(1)))

    # ---------------- 汇总 ----------------
    final_name = "knn" if results["knn"]["mean"] >= results["logreg"]["mean"] else "logreg"
    summary = dict(version="V1", best=final_name, models=results,
                   knn_best=dict(k=bk, class_power=bcp), logreg_best=dict(C=bC, balanced=bbal))
    C.dump_json(summary, C.MET / "v1_baseline.json")

    print("\n--- V1 汇总 ---")
    for key in ("knn", "logreg"):
        m = results[key]
        print(f"{m['name']:<38s} Macro-F1 {m['mean']:.4f} ± {m['std']:.4f} | "
              f"Acc {m['bundle']['accuracy']:.4f} | BAcc {m['bundle']['balanced_acc']:.4f}")
    print(f"V1 采用：{results[final_name]['name']}")

    rows = []
    for key in ("knn", "logreg"):
        b = results[key]["bundle"]
        for c in range(10):
            rows.append(dict(model=results[key]["name"], label=c, class_cn=C.CLASS_CN[c],
                             f1=b["per_class_f1"][c], recall=b["per_class_recall"][c],
                             precision=b["per_class_precision"][c], support=b["support"][c]))
    pd.DataFrame(rows).to_csv(C.MET / "v1_per_class.csv", index=False, encoding="utf-8-sig")
    print("done.")


if __name__ == "__main__":
    main()
