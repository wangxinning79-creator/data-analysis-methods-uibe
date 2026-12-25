"""04 两模型对比：准确率区间、McNemar 配对检验、逐折交叉验证差异。

运行：python code/04_model_compare.py
产物：results/model_comparison.csv, model_comparison.json
"""
from __future__ import annotations

import json
import math

import numpy as np
import pandas as pd

import pipeline as P


def wilson_ci(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """二项比例的 Wilson 95% 置信区间（比正态近似更稳）。"""
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return center - half, center + half


def mcnemar_exact(y_true: np.ndarray, pred_a: np.ndarray, pred_b: np.ndarray) -> dict:
    """精确 McNemar 检验：只比较两个模型预测不一致的样本。"""
    ca, cb = pred_a == y_true, pred_b == y_true
    b = int((ca & ~cb).sum())   # A 对、B 错
    c = int((~ca & cb).sum())   # A 错、B 对
    n = b + c
    if n == 0:
        return {"b": b, "c": c, "p_value": 1.0}
    k = min(b, c)
    p = 2.0 * sum(math.comb(n, i) for i in range(k + 1)) / (2.0 ** n)
    return {"b": b, "c": c, "p_value": min(1.0, p)}


def main() -> None:
    knn = pd.read_csv(P.RESULTS / "knn_results.csv")
    ann = pd.read_csv(P.RESULTS / "ann_results.csv")
    knn_pred = pd.read_csv(P.RESULTS / "knn_pred_test.csv")
    ann_pred = pd.read_csv(P.RESULTS / "ann_pred_test.csv")
    y = knn_pred["y_true"].to_numpy()
    assert np.array_equal(y, ann_pred["y_true"].to_numpy()), "两个模型的测试集顺序不一致"

    conf = json.loads((P.RESULTS / "knn_confusion.json").read_text(encoding="utf-8"))
    aconf = json.loads((P.RESULTS / "ann_confusion.json").read_text(encoding="utf-8"))
    k_best, lr_best = conf["best_k"], aconf["best_lr"]

    kr = knn.loc[knn["k"] == k_best].iloc[0]
    ar = ann.loc[np.isclose(ann["学习率"], lr_best)].iloc[0]

    # 逐折 CV：同一套划分，配对比较
    kf = pd.read_csv(P.RESULTS / "knn_cv_folds.csv")
    af = pd.read_csv(P.RESULTS / "ann_cv_folds.csv")
    kf = kf[kf["k"] == k_best].sort_values("fold")["acc"].to_numpy()
    af = af[np.isclose(af["lr"], lr_best)].sort_values("fold")["acc"].to_numpy()
    diff = af - kf

    n = len(y)
    kk = int((knn_pred["y_pred"].to_numpy() == y).sum())
    ka = int((ann_pred["y_pred"].to_numpy() == y).sum())
    k_lo, k_hi = wilson_ci(kk, n)
    a_lo, a_hi = wilson_ci(ka, n)
    mc = mcnemar_exact(y, knn_pred["y_pred"].to_numpy(), ann_pred["y_pred"].to_numpy())

    rows = [
        {"模型": f"KNN (k={k_best})", "测试正确数": kk,
         "测试准确率": kr["测试准确率"], "95%CI下界": k_lo, "95%CI上界": k_hi,
         "精确率": kr["精确率"], "召回率": kr["召回率"], "F1": kr["F1"], "AUC": kr["AUC"],
         "CV准确率": kr["CV准确率"], "CV标准差": kr["CV标准差"],
         "训练耗时_s": kr["训练耗时_s"], "预测耗时_ms(446条)": kr["预测耗时_ms"],
         "模型容量": "存储 445×16 训练样本（约 57 KB）"},
        {"模型": f"ANN (lr={lr_best:g}, 16-16-8-1)", "测试正确数": ka,
         "测试准确率": ar["测试准确率"], "95%CI下界": a_lo, "95%CI上界": a_hi,
         "精确率": ar["精确率"], "召回率": ar["召回率"], "F1": ar["F1"], "AUC": ar["AUC"],
         "CV准确率": ar["CV准确率"], "CV标准差": ar["CV标准差"],
         "训练耗时_s": ar["训练耗时_s"], "预测耗时_ms(446条)": aconf["predict_ms"],
         "模型容量": "417 个可学习参数（网络权重）"},
    ]
    cmp_df = pd.DataFrame(rows)
    cmp_df.to_csv(P.RESULTS / "model_comparison.csv", index=False, encoding="utf-8-sig")

    out = {
        "test_n": n, "majority_baseline": float(max(y.mean(), 1 - y.mean())),
        "knn_k": int(k_best), "ann_lr": float(lr_best),
        "accuracy_diff": float(ka / n - kk / n),
        "mcnemar": mc,
        "cv_fold_knn": kf.tolist(), "cv_fold_ann": af.tolist(),
        "cv_fold_diff_mean": float(diff.mean()), "cv_fold_diff_std": float(diff.std(ddof=1)),
        "cv_fold_ann_wins": int((diff > 0).sum()), "cv_fold_knn_wins": int((diff < 0).sum()),
        "paired_t": float(diff.mean() / (diff.std(ddof=1) / math.sqrt(len(diff)))),
        "paired_df": len(diff) - 1,
        "t_critical_0.05": 2.776,
    }
    (P.RESULTS / "model_comparison.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")

    print("=" * 78)
    print(cmp_df.to_string(index=False))
    print("\n多数类基线准确率：%.4f" % out["majority_baseline"])
    print(f"\nMcNemar 精确检验：KNN 对而 ANN 错 {mc['b']} 个，ANN 对而 KNN 错 {mc['c']} 个，"
          f"p = {mc['p_value']:.3f}")
    print("逐折 CV（同一划分）：KNN %s" % np.round(kf, 4).tolist())
    print("                     ANN %s" % np.round(af, 4).tolist())
    print("                     差值 %s，均值 %.4f ± %.4f（ANN 胜 %d/5 折）"
          % (np.round(diff, 4).tolist(), diff.mean(), diff.std(ddof=1), (diff > 0).sum()))


if __name__ == "__main__":
    main()
