"""02 KNN 实验：特征集消融 + k ∈ {3,5,7,11} 的精度与预测耗时。

运行：python code/02_knn.py
产物：results/knn_ablation.csv, knn_results.csv, knn_cv.csv,
      knn_confusion.json, knn_pred_test.csv
"""
from __future__ import annotations

import json
import time

import numpy as np
import pandas as pd

import pipeline as P
from models import KNNClassifier

K_LIST = [3, 5, 7, 11]
REPEATS = 1000


def cv_accuracy(X: np.ndarray, y: np.ndarray, k: int, folds: list[np.ndarray]) -> np.ndarray:
    accs = []
    for f in folds:
        mask = np.ones(len(y), dtype=bool)
        mask[f] = False
        model = KNNClassifier(k=k).fit(X[mask], y[mask])
        accs.append(float((model.predict(X[f]) == y[f]).mean()))
    return np.array(accs)


def _med_time(fn, repeats: int) -> float:
    out = np.empty(repeats)
    for i in range(repeats):
        t0 = time.perf_counter()
        fn()
        out[i] = time.perf_counter() - t0
    return float(np.median(out))


def benchmark(models: dict[int, KNNClassifier], X: np.ndarray,
              rounds: int = 15, per_round: int = 60) -> dict:
    """多个 k 交替测量，取"最快一轮的中位数"。

    交替 + 取最优，是为了削掉 CPU 调频、后台进程造成的系统性偏差：
    若逐个 k 连续测量，先测的那组可能恰好跑在高频/低频上，差异会被误当成 k 的影响。
    距离矩阵对所有 k 完全相同，因此只测一次，单独报告。
    """
    best_total = {k: np.inf for k in models}
    best_dist = np.inf
    for r in range(rounds):
        keys = list(models) if r % 2 == 0 else list(models)[::-1]
        # 四个 k 的特征矩阵维度一样，距离计算的耗时与 k 无关，测任意一个即可
        best_dist = min(best_dist, _med_time(lambda: models[keys[0]]._sq_dist(X), per_round))
        for k in keys:
            m = models[k]
            best_total[k] = min(best_total[k], _med_time(lambda: m.predict(X), per_round))
    return {"dist_s": best_dist, "total_s": best_total}


def main() -> None:
    data = P.make_matrices("V3_deck", verbose=True)
    Xtr, ytr, Xte, yte = data["X_train"], data["y_train"], data["X_test"], data["y_test"]
    folds = P.stratified_folds(ytr, n_splits=5, seed=P.SEED)

    # ---------- 1. 特征集消融：选哪一套特征进入正式实验 ----------
    print("\n" + "=" * 78)
    print("特征集消融（5 折分层 CV，k=7）")
    abl = []
    for name in P.VARIANTS:
        d = P.make_matrices(name)
        accs = cv_accuracy(d["X_train"], d["y_train"], 7, folds)
        abl.append({"特征集": name, "维度": d["X_train"].shape[1],
                    "CV准确率均值": accs.mean(), "CV准确率标准差": accs.std(),
                    "各折": " / ".join(f"{a:.4f}" for a in accs)})
        print(f"  {name:14s} dim={d['X_train'].shape[1]:2d}  CV acc={accs.mean():.4f} ± {accs.std():.4f}")
    abl_df = pd.DataFrame(abl)
    abl_df.to_csv(P.RESULTS / "knn_ablation.csv", index=False, encoding="utf-8-sig")
    best_variant = abl_df.loc[abl_df["CV准确率均值"].idxmax(), "特征集"]
    print(f"  -> 选定特征集：{best_variant}")
    if best_variant != "V3_deck":
        data = P.make_matrices(best_variant, verbose=True)
        Xtr, ytr, Xte, yte = data["X_train"], data["y_train"], data["X_test"], data["y_test"]
        folds = P.stratified_folds(ytr, n_splits=5, seed=P.SEED)

    # ---------- 2. 正式实验：四个 k ----------
    print("\n" + "=" * 78)
    print("KNN 正式实验：k ∈ {3,5,7,11}，其余设置相同")
    rows = []
    preds = {}
    fold_rows = []
    models = {}
    fit_time = {}
    for k in K_LIST:
        model = KNNClassifier(k=k)
        t0 = time.perf_counter()
        model.fit(Xtr, ytr)
        fit_time[k] = time.perf_counter() - t0
        models[k] = model

        cv = cv_accuracy(Xtr, ytr, k, folds)
        pred = model.predict(Xte)
        preds[k] = pred
        m = P.metrics(yte, pred)
        auc = P.auc_score(yte, model.predict_proba(Xte))

        rows.append({
            "k": k,
            "CV准确率": cv.mean(), "CV标准差": cv.std(),
            "测试准确率": m["accuracy"],
            "精确率": m["precision"], "召回率": m["recall"], "F1": m["f1"],
            "AUC": auc,
            "训练耗时_s": fit_time[k],
        })
        print(f"  k={k:2d}  CV={cv.mean():.4f}±{cv.std():.4f}  test={m['accuracy']:.4f}  "
              f"P={m['precision']:.4f} R={m['recall']:.4f} F1={m['f1']:.4f}  AUC={auc:.4f}")
        for j, a in enumerate(cv, 1):
            fold_rows.append({"k": k, "fold": j, "acc": float(a)})

    # 交替测量四个 k 的预测耗时；距离矩阵对所有 k 相同，单独测一次
    print("\n预测耗时（交替测量 15 轮，每轮 60 次，取最快一轮的中位数）")
    tm = benchmark(models, Xte)
    dist_ms = tm["dist_s"] * 1000
    for row in rows:
        k = row["k"]
        total_ms = tm["total_s"][k] * 1000
        row["预测耗时_ms"] = total_ms
        row["单样本耗时_us"] = total_ms * 1000 / len(Xte)
        print(f"  k={k:2d}  总计 {total_ms:.2f} ms / {len(Xte)} 条  "
              f"（其中距离计算约 {dist_ms:.2f} ms，其余 {total_ms - dist_ms:.2f} ms 为搜索与投票）")

    (P.RESULTS / "knn_timing.json").write_text(
        json.dumps({"dist_ms": dist_ms,
                    "total_ms": {str(k): v * 1000 for k, v in tm["total_s"].items()}},
                   ensure_ascii=False, indent=2), encoding="utf-8")

    res = pd.DataFrame(rows)
    res.to_csv(P.RESULTS / "knn_results.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(fold_rows).to_csv(P.RESULTS / "knn_cv_folds.csv", index=False, encoding="utf-8-sig")

    # ---------- 3. 选 k ----------
    best_by_cv = int(res.loc[res["CV准确率"].idxmax(), "k"])
    best_by_test = int(res.loc[res["测试准确率"].idxmax(), "k"])
    best = best_by_cv
    final = KNNClassifier(k=best).fit(Xtr, ytr)
    pred_best = final.predict(Xte)
    m_best = P.metrics(yte, pred_best)
    cm = P.confusion(yte, pred_best)

    print("\n" + "-" * 78)
    print(f"按 5 折 CV 选 k={best_by_cv}；按测试集选 k={best_by_test}")
    print("最终模型 k=%d 的混淆矩阵（行=真实 0/1，列=预测 0/1）：\n%s" % (best, cm))
    print("准确率 %.4f  精确率 %.4f  召回率 %.4f  F1 %.4f"
          % (m_best["accuracy"], m_best["precision"], m_best["recall"], m_best["f1"]))

    pd.DataFrame({"y_true": yte, "y_pred": pred_best}).to_csv(
        P.RESULTS / "knn_pred_test.csv", index=False, encoding="utf-8-sig")
    pred_df = pd.DataFrame({"y_true": yte})
    for k in K_LIST:
        pred_df[f"pred_k{k}"] = preds[k]
    pred_df.to_csv(P.RESULTS / "knn_pred_all_k.csv", index=False, encoding="utf-8-sig")

    (P.RESULTS / "knn_confusion.json").write_text(json.dumps({
        "best_k": best, "confusion": cm.tolist(), "metrics": m_best,
        "best_by_cv": best_by_cv, "best_by_test": best_by_test,
    }, ensure_ascii=False, indent=2), encoding="utf-8")

    # ---------- 4. 结果自检 ----------
    print("\n自检：")
    print("  预测耗时随 k 变化（毫秒）：",
          {int(r.k): round(r.预测耗时_ms, 2) for r in res.itertuples()})
    print("  k=3 与 k=11 的预测不一致样本数：%d / %d"
          % ((preds[3] != preds[11]).sum(), len(yte)))


if __name__ == "__main__":
    main()
