# -*- coding: utf-8 -*-
"""08 V6：模型集成与 Macro-F1 校准，并生成 submission.csv。

本脚本比较了两种集成策略，并用「嵌套验证」选择最终方案：

A. Bagged greedy ensemble selection（Caruana 等, 2004）：
   在 OOF 上贪心地逐个加入模型，权重为被选次数。它在全量 OOF 上分数最高，
   但嵌套验证（在 4 折上选权重、在第 5 折评估）暴露出严重的过拟合。

B. Top-k 简单平均：
   按其余折上的 Macro-F1 选出前 k 个模型，等权平均概率。k 用嵌套验证选择。
   它没有可训练参数，方差更小，嵌套成绩反而更高，因此作为最终提交方案。

C. 先验校准 p_c ∝ p_c / π_c^τ：只在嵌套验证证明有增益时才启用。

用法：python -u code/08_ensemble.py
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import common as C

# (显示名, OOF 文件名, 测试概率文件名)
CANDIDATES = [
    ("V1 逻辑回归", "v1_logreg", "v1_logreg"),
    ("V2 手工特征+LDA", "v2_handcraft", "v2_lda"),
    ("V3 从零CNN", "v3_cnn", "v3_cnn"),
    ("V4 ResNet18@96", "v4_resnet18_96", "v4_resnet18_96"),
    ("V4 ResNet18@128", "v4_resnet18_128", "v4_resnet18_128"),
    ("V4 ResNet18@160", "v4_resnet18_160", "v4_resnet18_160"),
    ("V4 ResNet18@224", "v4_resnet18_224", "v4_resnet18_224"),
    ("V4 ResNet34@224", "v4_resnet34_224", "v4_resnet34_224"),
    ("V4 EfficientNet-B0@224", "v4_efficientnet_b0_224", "v4_efficientnet_b0_224"),
    ("V4 MobileNetV3-L@224", "v4_mobilenet_v3_large_224", "v4_mobilenet_v3_large_224"),
    ("V5 微调(平衡+Mixup)", "v5_finetune", "v5_bal"),
    ("V5 微调(cRT)", "v5_v5c", "v5_crt"),
]

TAUS = np.round(np.arange(0.0, 0.61, 0.05), 2)


def adjust(proba, prior, tau):
    if tau == 0:
        return proba
    q = proba / (prior[None, :] ** tau)
    return q / q.sum(1, keepdims=True)


def greedy_weights(probas, y, n_iter=12, bags=10, frac=0.8, seed=0):
    """Bagged greedy ensemble selection，返回权重向量。"""
    rng = np.random.RandomState(seed)
    n_models = len(probas)
    W = np.zeros(n_models)
    for _ in range(bags):
        idx = rng.choice(len(y), int(len(y) * frac), replace=False)
        yb = y[idx]
        cur = np.zeros((len(idx), C.N_CLASS))
        counts = np.zeros(n_models)
        for _ in range(n_iter):
            best, best_j = -1.0, -1
            for j in range(n_models):
                cand = (cur * counts.sum() + probas[j][idx]) / (counts.sum() + 1)
                s = C.macro_f1(yb, cand.argmax(1))
                if s > best:
                    best, best_j = s, j
            cur = (cur * counts.sum() + probas[best_j][idx]) / (counts.sum() + 1)
            counts[best_j] += 1
        W += counts / counts.sum()
    return W / W.sum()


def main():
    print("=" * 72)
    print("V6 集成 + 校准")
    print("=" * 72)
    train, sub, classes = C.load_meta()
    y = train.label.values
    prior = np.bincount(y, minlength=10) / len(y)
    folds = C.make_folds(y, 5, 1, C.SEED)

    names, oofs, tests = [], [], []
    for disp, oof_name, test_name in CANDIDATES:
        p1, p2 = C.OOF / f"{oof_name}.npy", C.RES / "test_proba" / f"{test_name}.npy"
        if not (p1.exists() and p2.exists()):
            print(f"  跳过 {disp}（缺文件）")
            continue
        a = np.load(p1)
        names.append(disp)
        oofs.append((a[0] if a.ndim == 3 else a).astype(np.float64))
        tests.append(np.load(p2).astype(np.float64))
    O = np.stack(oofs)   # (M, n, 10)
    T = np.stack(tests)
    print(f"可用模型 {len(names)} 个\n")

    singles = [dict(model=n, macro_f1=C.macro_f1(y, o.argmax(1)),
                    acc=float((o.argmax(1) == y).mean()))
               for n, o in zip(names, oofs)]
    sdf = pd.DataFrame(singles).sort_values("macro_f1", ascending=False)
    print("单模型 OOF：")
    print(sdf.to_string(index=False))

    # ---------------- A. 贪心集成 + 嵌套 ----------------
    w = greedy_weights(oofs, y, n_iter=12, bags=12, frac=0.8, seed=C.SEED)
    ens = np.tensordot(w, O, axes=(0, 0))
    f1_greedy = C.macro_f1(y, ens.argmax(1))
    used = sorted([(n, float(x)) for n, x in zip(names, w) if x > 1e-6], key=lambda t: -t[1])
    nested_greedy = []
    for tr, va, r, k in folds:
        w_in = greedy_weights([o[tr] for o in oofs], y[tr], n_iter=12, bags=8,
                              frac=0.8, seed=C.SEED + k)
        p_va = np.tensordot(w_in, O[:, va], axes=(0, 0))
        nested_greedy.append(C.macro_f1(y[va], p_va.argmax(1)))
    print(f"\n[A] 贪心集成：全量 OOF {f1_greedy:.4f}；嵌套 {np.mean(nested_greedy):.4f} "
          f"± {np.std(nested_greedy, ddof=1):.4f}  ← 明显过拟合")

    # ---------------- B. Top-k 平均 + 嵌套 ----------------
    print("\n[B] Top-k 简单平均的嵌套验证（在其余折上选模型，再在留出折上评估）")
    scores_full = np.array([C.macro_f1(y, o.argmax(1)) for o in oofs])
    topk, topk_oof = {}, {}
    for k in range(1, len(names) + 1):
        idx_full = np.argsort(-scores_full)[:k]
        topk_oof[k] = C.macro_f1(y, O[idx_full].mean(0).argmax(1))
        scores = []
        for tr, va, r, kk in folds:
            s = [C.macro_f1(y[tr], o[tr].argmax(1)) for o in oofs]
            idx = np.argsort(-np.array(s))[:k]
            scores.append(C.macro_f1(y[va], O[idx][:, va].mean(0).argmax(1)))
        topk[k] = dict(mean=float(np.mean(scores)), std=float(np.std(scores, ddof=1)))
        print(f"  k={k:2d}: {topk[k]['mean']:.4f} ± {topk[k]['std']:.4f}")
    best_k = max(topk, key=lambda k: topk[k]["mean"])
    print(f"  → 嵌套最优 k = {best_k}（{topk[best_k]['mean']:.4f}）")

    order = np.argsort(-scores_full)
    sel = order[:best_k]
    p_ens = O[sel].mean(0)
    f1_topk = C.macro_f1(y, p_ens.argmax(1))
    print(f"\n  全量 OOF 上选中的 {best_k} 个模型：{[names[i] for i in sel]}")
    print(f"  Top-{best_k} 平均的全量 OOF Macro-F1 = {f1_topk:.4f}")

    # ---------------- C. 先验校准（嵌套判断是否启用） ----------------
    print("\n[C] 先验校准 τ 的嵌套验证")
    cal_scores, taus_used = [], []
    for tr, va, r, kk in folds:
        s = [C.macro_f1(y[tr], o[tr].argmax(1)) for o in oofs]
        idx = np.argsort(-np.array(s))[:best_k]
        p_tr = O[idx][:, tr].mean(0)
        p_va = O[idx][:, va].mean(0)
        tau = max(TAUS, key=lambda t: C.macro_f1(y[tr], adjust(p_tr, prior, t).argmax(1)))
        taus_used.append(float(tau))
        cal_scores.append(C.macro_f1(y[va], adjust(p_va, prior, tau).argmax(1)))
    cal_mean = float(np.mean(cal_scores))
    base_mean = float(np.mean([C.macro_f1(y[va], O[sel][:, va].mean(0).argmax(1))
                               for _, va, _, _ in folds]))
    use_cal = cal_mean > base_mean + 0.005
    best_tau = float(max(TAUS, key=lambda t: C.macro_f1(y, adjust(p_ens, prior, t).argmax(1)))) \
        if use_cal else 0.0
    print(f"  不校准 {base_mean:.4f}；校准 {cal_mean:.4f} → {'启用' if use_cal else '不启用'}校准")
    if use_cal:
        print(f"  全量 OOF 选出的 τ = {best_tau:.2f}")

    final_oof = adjust(p_ens, prior, best_tau)
    final_f1 = C.macro_f1(y, final_oof.argmax(1))
    bundle = C.metrics_bundle(y, final_oof.argmax(1))

    # ---------------- 测试集预测 ----------------
    p_test = T[sel].mean(0)
    p_test = adjust(p_test, prior, best_tau)
    pred = p_test.argmax(1)
    dist = np.bincount(pred, minlength=10)
    print("\n测试集预测分布：", dist.tolist(),
          f"\n训练集分布      ：", np.bincount(y, minlength=10).tolist())

    out = pd.DataFrame({"image_id": sub.image_id.values, "label": pred.astype(int)})
    out.to_csv(C.RES / "submission.csv", index=False)
    out.to_csv(C.ROOT / "submission.csv", index=False)
    print(f"\n已写出 {(C.RES / 'submission.csv')} 与 {(C.ROOT / 'submission.csv')}（{len(out)} 行）")

    best_i = int(np.argmax([d["macro_f1"] for d in singles]))
    nested_single = [C.macro_f1(y[va], O[best_i][va].argmax(1)) for _, va, _, _ in folds]
    detail = dict(
        singles=singles,
        best_single=names[best_i],
        nested_single=dict(mean=float(np.mean(nested_single)),
                           std=float(np.std(nested_single, ddof=1))),
        greedy=dict(weights=[float(x) for x in w], used=used,
                    oof_macro_f1=float(f1_greedy),
                    nested_mean=float(np.mean(nested_greedy)),
                    nested_std=float(np.std(nested_greedy, ddof=1))),
        topk={str(k): v for k, v in topk.items()},
        topk_oof={str(k): float(v) for k, v in topk_oof.items()}, best_k=int(best_k),
        selected=[names[i] for i in sel],
        topk_oof_macro_f1=float(f1_topk),
        calibration=dict(used=bool(use_cal), tau=float(best_tau),
                         nested_base=base_mean, nested_calibrated=cal_mean,
                         taus=[float(t) for t in taus_used]),
        macro_f1_final=float(final_f1),
        nested_final=dict(mean=float(cal_mean if use_cal else base_mean),
                          std=float(np.std(cal_scores if use_cal else
                                           [C.macro_f1(y[va], O[sel][:, va].mean(0).argmax(1))
                                            for _, va, _, _ in folds], ddof=1))),
        bundle=bundle,
        test_distribution=dist.tolist(),
        train_distribution=np.bincount(y, minlength=10).tolist(),
    )
    C.dump_json(detail, C.MET / "v6_ensemble.json")
    np.save(C.OOF / "v6_final.npy", final_oof.astype(np.float32))
    pd.DataFrame(dict(label=range(10), class_cn=C.CLASS_CN, f1=bundle["per_class_f1"],
                      recall=bundle["per_class_recall"], precision=bundle["per_class_precision"],
                      support=bundle["support"])).to_csv(
        C.MET / "v6_per_class.csv", index=False, encoding="utf-8-sig")
    print(f"最终模型：Top-{best_k} 平均" + (f" + 先验校准 τ={best_tau:.2f}" if use_cal else ""))
    print(f"OOF Macro-F1 = {final_f1:.4f}（嵌套估计 {detail['nested_final']['mean']:.4f}）")
    print("done.")


if __name__ == "__main__":
    main()
