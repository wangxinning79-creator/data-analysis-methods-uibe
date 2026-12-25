# -*- coding: utf-8 -*-
"""03 V2：手工特征工程 + 传统分类器。

特征块
------
* color ：RGB 16 bin × 3 + HSV 12 bin × 3 直方图（归一化），84 维
* hog   ：9 方向、8×8 单元格、2×2 块 L2-Hys 归一化，32×32 图 → 324 维
* lbp   ：灰度 uniform LBP(P=8,R=1) 直方图，10 维
* moment：RGB 每通道均值/标准差，6 维

实验
----
1. 特征组合 × 分类器（线性 SVM / RBF-SVM / 逻辑回归 / 收缩 LDA / 收缩最近质心）的二维消融；
2. 对最优组合调 LDA 收缩系数；
3. 训练折内加入水平翻转样本，检验简单增广是否有效。

所有标准化与分类器均在每个折的训练部分拟合，验证部分只 transform；CV 折号与 V1 相同。
结论会写进报告：在「极小样本 + 长尾」下共享协方差的收缩 LDA 明显优于核 SVM。

用法：python -u code/03_handcraft.py
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from skimage.color import rgb2gray, rgb2hsv
from skimage.feature import hog, local_binary_pattern
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import NearestCentroid
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

import common as C

warnings.filterwarnings("ignore")


# --------------------------------------------------------------------------- #
# 特征
# --------------------------------------------------------------------------- #
def color_hist(X):
    out = []
    for x in X:
        h = x.astype(np.float32) / 255.0
        hsv = rgb2hsv(h)
        f = []
        for k in range(3):
            f.append(np.histogram(h[..., k], bins=16, range=(0, 1), density=True)[0])
        for k in range(3):
            f.append(np.histogram(hsv[..., k], bins=12, range=(0, 1), density=True)[0])
        out.append(np.concatenate(f))
    return np.asarray(out, dtype=np.float32)


def hog_feat(X):
    return np.asarray([hog(rgb2gray(x.astype(np.float32) / 255.0), orientations=9,
                           pixels_per_cell=(8, 8), cells_per_block=(2, 2),
                           block_norm="L2-Hys", feature_vector=True) for x in X],
                      dtype=np.float32)


def lbp_feat(X):
    out = []
    for x in X:
        g = (rgb2gray(x.astype(np.float32) / 255.0) * 255).astype(np.uint8)
        lbp = local_binary_pattern(g, P=8, R=1, method="uniform")
        out.append(np.histogram(lbp, bins=10, range=(0, 10), density=True)[0])
    return np.asarray(out, dtype=np.float32)


def moment_feat(X):
    h = X.astype(np.float32) / 255.0
    return np.concatenate([h.mean((1, 2)), h.std((1, 2))], axis=1)


def build_blocks(X):
    return dict(color=color_hist(X), hog=hog_feat(X), lbp=lbp_feat(X), moment=moment_feat(X))


def concat(blocks, names):
    return np.concatenate([blocks[n] for n in names], axis=1)


# --------------------------------------------------------------------------- #
# 分类器
# --------------------------------------------------------------------------- #
def make_clf(name, **kw):
    if name == "svm_rbf":
        clf = SVC(C=kw.get("C", 3.0), kernel="rbf", gamma=kw.get("gamma", "scale"),
                  class_weight="balanced", probability=False, random_state=C.SEED)
    elif name == "svm_linear":
        clf = SVC(C=kw.get("C", 0.1), kernel="linear", class_weight="balanced",
                  probability=False, random_state=C.SEED)
    elif name == "logreg":
        clf = LogisticRegression(C=kw.get("C", 1.0), max_iter=2000, class_weight="balanced",
                                 random_state=C.SEED)
    elif name == "lda":
        clf = LDA(solver="lsqr", shrinkage=kw.get("shrinkage", "auto"))
    elif name == "centroid":
        clf = NearestCentroid(shrink_threshold=kw.get("shrinkage", None))
    else:
        raise ValueError(name)
    return Pipeline([("sc", StandardScaler()), ("clf", clf)])


def get_proba(clf, X):
    """统一输出概率：有 predict_proba 用之；否则把 decision_function 过 softmax。"""
    if hasattr(clf, "predict_proba"):
        return clf.predict_proba(X)
    S = clf.decision_function(X)
    if S.ndim == 1:
        S = np.stack([-S, S], 1)
    S = S - S.max(1, keepdims=True)
    P = np.exp(S)
    return P / P.sum(1, keepdims=True)


def run_cv(F, y, folds, clf_factory, use_flip=False):
    n_repeats = max(r for _, _, r, _ in folds) + 1
    oof = np.zeros((n_repeats, len(y), C.N_CLASS), dtype=np.float32)
    for tr, va, r, k in folds:
        if use_flip:
            Xa = np.concatenate([F[tr], F[tr]], 0)
            ya = np.concatenate([y[tr], y[tr]], 0)
        else:
            Xa, ya = F[tr], y[tr]
        clf = clf_factory()
        clf.fit(Xa, ya)
        oof[r, va] = get_proba(clf, F[va])
    return oof


def main():
    print("=" * 72)
    print("V2 手工特征 + 传统分类器")
    print("=" * 72)
    train, sub, classes = C.load_meta()
    X, y = C.load_images("train", train.image_id.values), train.label.values
    Xte = C.load_images("test", sub.image_id.values)
    folds = C.make_folds(y, 5, 3, C.SEED)
    btr, bte = build_blocks(X), build_blocks(Xte)
    print("特征维度：", {k: int(v.shape[1]) for k, v in btr.items()})

    featsets = {
        "颜色": ["color"],
        "HOG": ["hog"],
        "颜色+HOG": ["color", "hog"],
        "颜色+HOG+LBP+矩": ["color", "hog", "lbp", "moment"],
    }
    clfs = {
        "线性SVM": ("svm_linear", {}),
        "RBF-SVM": ("svm_rbf", {"C": 3.0}),
        "逻辑回归": ("logreg", {"C": 1.0}),
        "收缩LDA": ("lda", {}),
        "收缩质心": ("centroid", {}),
    }

    rows, oofs = [], {}
    print("\n[1] 特征×分类器 二维消融（3 次重复）")
    for fname, blocks in featsets.items():
        F = concat(btr, blocks)
        for cname, (kind, kw) in clfs.items():
            oof = run_cv(F, y, folds, lambda k=kind, w=kw: make_clf(k, **w))
            sc = C.repeated_cv_score(y, oof, 5, 3)
            bundle = C.metrics_bundle(y, oof.mean(0).argmax(1))
            rows.append(dict(feats=fname, clf=cname, dim=F.shape[1],
                             macro_f1=sc["mean"], std=sc["std"],
                             acc=bundle["accuracy"], bacc=bundle["balanced_acc"]))
            oofs[(fname, cname)] = oof
            print(f"  {fname:<16s} {cname:<8s} Macro-F1 {sc['mean']:.4f} ± {sc['std']:.4f}  Acc {bundle['accuracy']:.4f}")

    df = pd.DataFrame(rows).sort_values("macro_f1", ascending=False)
    print("\n  前 8 名：")
    print(df.head(8).to_string(index=False))

    best = df.iloc[0]
    best_blocks = featsets[best.feats]
    F = concat(btr, best_blocks)
    print(f"\n[2] 最优组合：{best.feats} + {best.clf}，调收缩系数")

    tune_rows = []
    if best.clf == "收缩LDA":
        for sh in ["auto", 0.1, 0.3, 0.5, 0.7, 0.9]:
            oof = run_cv(F, y, folds, lambda s=sh: make_clf("lda", shrinkage=s))
            sc = C.repeated_cv_score(y, oof, 5, 3)
            tune_rows.append(dict(shrinkage=str(sh), macro_f1=sc["mean"], std=sc["std"]))
            print(f"  shrinkage={str(sh):<6s} Macro-F1 {sc['mean']:.4f} ± {sc['std']:.4f}")
            oofs[("tune", str(sh))] = oof
        bt = max(tune_rows, key=lambda d: d["macro_f1"])
        best_shrink = bt["shrinkage"]
        best_oof_3 = oofs[("tune", best_shrink)]
        best_factory = lambda: make_clf("lda", shrinkage=best_shrink)
        best_score_3 = bt["macro_f1"]
    else:
        best_shrink = None
        best_oof_3 = oofs[(best.feats, best.clf)]
        kind, kw = clfs[best.clf]
        best_factory = lambda k=kind, w=kw: make_clf(k, **w)
        best_score_3 = best.macro_f1

    print("\n[3] 水平翻转增广")
    oof_flip = run_cv(F, y, folds, best_factory, use_flip=True)
    sc_flip = C.repeated_cv_score(y, oof_flip, 5, 3)
    print(f"  翻转增广 Macro-F1 {sc_flip['mean']:.4f} ± {sc_flip['std']:.4f}")

    # 5 次重复的最终 OOF（用于报告与集成）
    folds5 = C.make_folds(y, 5, 5, C.SEED)
    use_flip = sc_flip["mean"] > best_score_3
    oof5 = run_cv(F, y, folds5, best_factory, use_flip=use_flip)
    sc5 = C.repeated_cv_score(y, oof5, 5, 5)
    C.save_oof("v2_handcraft", oof5)
    bundle = C.metrics_bundle(y, oof5.mean(0).argmax(1))

    final_name = f"{best.feats} + {best.clf}" + (f"(shrinkage={best_shrink})" if best_shrink else "") \
                 + (" + 翻转增广" if use_flip else "")
    summary = dict(version="V2", model=final_name, feats=best.feats, clf=best.clf,
                   shrinkage=str(best_shrink), use_flip=bool(use_flip),
                   flip_macro_f1=sc_flip["mean"], flip_std=sc_flip["std"],
                   macro_f1=sc5["mean"], std=sc5["std"], bundle=bundle,
                   feature_dims={k: int(v.shape[1]) for k, v in btr.items()},
                   grid=rows, tune=tune_rows)
    C.dump_json(summary, C.MET / "v2_handcraft.json")
    df.to_csv(C.MET / "v2_handcraft_grid.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(tune_rows).to_csv(C.MET / "v2_lda_tune.csv", index=False, encoding="utf-8-sig")

    # 每类指标
    per = []
    for c in range(10):
        per.append(dict(label=c, class_cn=C.CLASS_CN[c], f1=bundle["per_class_f1"][c],
                        recall=bundle["per_class_recall"][c],
                        precision=bundle["per_class_precision"][c], support=bundle["support"][c]))
    pd.DataFrame(per).to_csv(C.MET / "v2_per_class.csv", index=False, encoding="utf-8-sig")

    np.save(C.RES / "handcraft_train.npy", F)
    np.save(C.RES / "handcraft_test.npy", concat(bte, best_blocks))

    print(f"\nV2 最终：{final_name}")
    print(f"  Macro-F1 {sc5['mean']:.4f} ± {sc5['std']:.4f} | Acc {bundle['accuracy']:.4f} | "
          f"BAcc {bundle['balanced_acc']:.4f}")
    print("  每类 F1：", [round(x, 3) for x in bundle["per_class_f1"]])
    print("done.")


if __name__ == "__main__":
    main()
