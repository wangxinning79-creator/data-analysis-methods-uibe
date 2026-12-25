"""03 神经网络实验：numpy 手写 MLP，四组学习率对比。

运行：python code/03_ann.py
产物：results/ann_history.csv, ann_results.csv, ann_confusion.json,
      ann_pred_test.csv, ann_gradcheck.json
"""
from __future__ import annotations

import json
import time

import numpy as np
import pandas as pd

import pipeline as P
from models import MLP, bce_loss, gradient_check

LRS = [0.1, 0.01, 0.001, 0.0001]
LR_SUPP = 1.0          # 补充对照：学习率放大到 1.0，用来说明"过大"一端
EPOCHS = 3000
HIDDEN = (16, 8)
ACTS = ("relu", "sigmoid")


def convergence_epoch(losses: np.ndarray, tol: float = 0.02) -> int | None:
    """首次达到（最终损失 + tol）的 epoch；用来比较收敛快慢。"""
    target = losses[-1] + tol
    hit = np.where(losses <= target)[0]
    return int(hit[0] + 1) if len(hit) else None


def main() -> None:
    data = P.make_matrices("V3_deck", verbose=True)
    Xtr, ytr, Xte, yte = data["X_train"], data["y_train"], data["X_test"], data["y_test"]

    # ---------- 0. 反向传播正确性：数值梯度校验 ----------
    probe = MLP(Xtr.shape[1], hidden=HIDDEN, acts=ACTS, seed=P.SEED)
    gc = gradient_check(probe, Xtr[:50], ytr[:50].astype(float), n_check=10)
    print("\n梯度校验（中心差分 vs 解析梯度）：max 相对误差 = %.3e" % gc["max_rel_error"])
    assert gc["max_rel_error"] < 1e-6, "反向传播实现可能有误"
    (P.RESULTS / "ann_gradcheck.json").write_text(json.dumps(gc, indent=2), encoding="utf-8")

    n_params = probe.n_params()
    print("网络结构：%d -> %s -> 1（%s / 输出 Sigmoid），参数量 %d"
          % (Xtr.shape[1], " -> ".join(map(str, HIDDEN)), " -> ".join(ACTS), n_params))

    # ---------- 1. 四组学习率，除 lr 外完全相同 ----------
    print("\n" + "=" * 78)
    print(f"四组学习率训练（epochs={EPOCHS}，全批量梯度下降，同一初始化种子 {P.SEED}）")
    folds = P.stratified_folds(ytr, n_splits=5, seed=P.SEED)
    hist_rows, res_rows, histories = [], [], {}
    cv_fold_rows = []
    for lr in LRS:
        model = MLP(Xtr.shape[1], hidden=HIDDEN, acts=ACTS, seed=P.SEED)
        t0 = time.perf_counter()
        hist = model.fit(Xtr, ytr, epochs=EPOCHS, lr=lr, X_test=Xte, y_test=yte)
        train_s = time.perf_counter() - t0

        losses = np.array(hist["train_loss"])
        pred = model.predict(Xte)
        m = P.metrics(yte, pred)
        auc = P.auc_score(yte, model.predict_proba(Xte))
        train_acc = float((model.predict(Xtr) == ytr).mean())
        histories[lr] = hist
        hist_rows.append(pd.DataFrame({
            "lr": lr, "epoch": hist["epoch"], "train_loss": hist["train_loss"],
            "test_loss": hist["test_loss"], "test_acc": hist["test_acc"],
        }))

        # 5 折 CV：与 KNN 用同一套划分，学习率只用训练集信息来选
        cv_accs = []
        for f in folds:
            mask = np.ones(len(ytr), dtype=bool)
            mask[f] = False
            cv_model = MLP(Xtr.shape[1], hidden=HIDDEN, acts=ACTS, seed=P.SEED)
            cv_model.fit(Xtr[mask], ytr[mask], epochs=EPOCHS, lr=lr)
            cv_accs.append(float((cv_model.predict(Xtr[f]) == ytr[f]).mean()))
        cv_accs = np.array(cv_accs)
        for j, a in enumerate(cv_accs, 1):
            cv_fold_rows.append({"lr": lr, "fold": j, "acc": float(a)})

        stable = losses[-100:]
        res_rows.append({
            "学习率": lr,
            "CV准确率": cv_accs.mean(), "CV标准差": cv_accs.std(),
            "最终训练损失": float(losses[-1]),
            "最小训练损失": float(losses.min()),
            "达到收敛的epoch": convergence_epoch(losses),
            "后100轮损失标准差": float(stable.std()),
            "训练准确率": train_acc,
            "测试损失": float(hist["test_loss"][-1]),
            "测试准确率": m["accuracy"],
            "精确率": m["precision"], "召回率": m["recall"], "F1": m["f1"],
            "AUC": auc,
            "训练耗时_s": train_s,
            "epoch50损失": float(losses[49]),
            "epoch500损失": float(losses[499]),
            "epoch1000损失": float(losses[999]),
            "epoch2000损失": float(losses[1999]),
            "epoch3000损失": float(losses[-1]),
        })
        print(f"  lr={lr:<7g} CV={cv_accs.mean():.4f}±{cv_accs.std():.4f}  "
              f"final_loss={losses[-1]:.4f}  train_acc={train_acc:.4f}  "
              f"test_acc={m['accuracy']:.4f}  P={m['precision']:.4f} R={m['recall']:.4f}  "
              f"后100轮std={stable.std():.4f}")

    pd.concat(hist_rows).to_csv(P.RESULTS / "ann_history.csv", index=False, encoding="utf-8-sig")
    res = pd.DataFrame(res_rows)
    res.to_csv(P.RESULTS / "ann_results.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(cv_fold_rows).to_csv(P.RESULTS / "ann_cv_folds.csv", index=False, encoding="utf-8-sig")

    # ---------- 1b. 补充对照：学习率继续放大到 1.0 ----------
    supp_model = MLP(Xtr.shape[1], hidden=HIDDEN, acts=ACTS, seed=P.SEED)
    supp_hist = supp_model.fit(Xtr, ytr, epochs=EPOCHS, lr=LR_SUPP, X_test=Xte, y_test=yte)
    supp_loss = np.array(supp_hist["train_loss"])
    supp_acc = float((supp_model.predict(Xte) == yte).mean())
    pd.DataFrame({
        "lr": LR_SUPP, "epoch": supp_hist["epoch"], "train_loss": supp_hist["train_loss"],
        "test_loss": supp_hist["test_loss"], "test_acc": supp_hist["test_acc"],
    }).to_csv(P.RESULTS / "ann_history_supp.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame([{
        "学习率": LR_SUPP,
        "最终训练损失": float(supp_loss[-1]),
        "最小训练损失": float(supp_loss.min()),
        "损失上升步比例": float(np.mean(np.diff(supp_loss) > 0)),
        "后100轮损失标准差": float(supp_loss[-100:].std()),
        "测试准确率": supp_acc,
        "训练准确率": float((supp_model.predict(Xtr) == ytr).mean()),
    }]).to_csv(P.RESULTS / "ann_supp_lr1.csv", index=False, encoding="utf-8-sig")
    print(f"\n补充对照 lr={LR_SUPP:g}：final_loss={supp_loss[-1]:.4f}  "
          f"上升步比例={np.mean(np.diff(supp_loss) > 0):.3f}  "
          f"后100轮std={supp_loss[-100:].std():.4f}  test_acc={supp_acc:.4f}")

    # ---------- 2. 按 CV 选学习率，保存其混淆矩阵 ----------
    best_lr = float(res.loc[res["CV准确率"].idxmax(), "学习率"])
    best_by_test = float(res.loc[res["测试准确率"].idxmax(), "学习率"])
    print(f"\n按 5 折 CV 选 lr={best_lr:g}；按测试集选 lr={best_by_test:g}")
    # 用同一初始化重训，保证可复现
    best_model = MLP(Xtr.shape[1], hidden=HIDDEN, acts=ACTS, seed=P.SEED)
    best_model.fit(Xtr, ytr, epochs=EPOCHS, lr=best_lr)
    pred_best = best_model.predict(Xte)
    m_best = P.metrics(yte, pred_best)
    cm = P.confusion(yte, pred_best)

    # 预测耗时（446 条，重复 300 次取中位数）
    best_model.predict(Xte)
    _t = np.empty(300)
    for i in range(300):
        _t0 = time.perf_counter()
        best_model.predict(Xte)
        _t[i] = time.perf_counter() - _t0
    ann_predict_ms = float(np.median(_t) * 1000)

    print("\n" + "-" * 78)
    print(f"最优学习率 lr={best_lr:g}，混淆矩阵（行=真实，列=预测）：\n{cm}")
    print("准确率 %.4f  精确率 %.4f  召回率 %.4f  F1 %.4f"
          % (m_best["accuracy"], m_best["precision"], m_best["recall"], m_best["f1"]))

    pd.DataFrame({"y_true": yte, "y_pred": pred_best,
                  "prob": best_model.predict_proba(Xte)}).to_csv(
        P.RESULTS / "ann_pred_test.csv", index=False, encoding="utf-8-sig")
    (P.RESULTS / "ann_confusion.json").write_text(json.dumps({
        "best_lr": best_lr, "best_by_test": best_by_test,
        "confusion": cm.tolist(), "metrics": m_best,
        "hidden": list(HIDDEN), "acts": list(ACTS), "n_params": n_params,
        "epochs": EPOCHS, "gradcheck": gc, "predict_ms": ann_predict_ms,
    }, ensure_ascii=False, indent=2), encoding="utf-8")

    # ---------- 3. 学习率行为诊断 ----------
    print("\n学习率行为诊断：")
    for lr in LRS:
        h = histories[lr]
        l = np.array(h["train_loss"])
        print(f"  lr={lr:<7g} loss曲线单调下降比例={np.mean(np.diff(l) < 0):.3f}  "
              f"首轮={l[0]:.4f}  末轮={l[-1]:.4f}  末100轮极差={l[-100:].max()-l[-100:].min():.4f}")
    print("\n完成：结果已写入 results/")


if __name__ == "__main__":
    main()
