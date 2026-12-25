# -*- coding: utf-8 -*-
"""16 基础模型特征的进一步组合：特征拼接 vs 概率平均、不同加权。"""
from __future__ import annotations

import itertools
import warnings

import numpy as np

import common as C

warnings.filterwarnings("ignore")

FOUND = [("CLIP-ViT-B/32", "found_clip-vit-b32"),
         ("DINOv2-base", "found_dinov2-base"),
         ("DINOv2-small", "found_dinov2-small")]


def get_probe_cv(F, y, folds, Cvals=(0.1, 0.3, 1.0, 3.0, 10.0)):
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    n_rep = max(r for _, _, r, _ in folds) + 1
    best = None
    for c in Cvals:
        oof = np.zeros((n_rep, len(y), C.N_CLASS), dtype=np.float32)
        for tr, va, r, k in folds:
            sc = StandardScaler().fit(F[tr])
            clf = LogisticRegression(C=c, max_iter=4000, class_weight="balanced",
                                     random_state=C.SEED).fit(sc.transform(F[tr]), y[tr])
            oof[r, va] = clf.predict_proba(sc.transform(F[va]))
        score = C.repeated_cv_score(y, oof, 5, n_rep)
        if best is None or score["mean"] > best[0]:
            best = (score["mean"], score["std"], c, oof)
    return best


def main():
    train, sub, _ = C.load_meta()
    y = train.label.values
    folds = C.make_folds(y, 5, 5, C.SEED)
    feats, oofs = {}, {}
    for name, stem in FOUND:
        d = np.load(C.RES / "features" / f"{stem}.npz")
        feats[name] = (d["train"], d["test"])
        a = np.load(C.OOF / f"{stem}.npy")
        oofs[name] = a

    # 1) 概率平均（等权 / 加权）
    print("== 概率平均 ==")
    for combo in [("CLIP-ViT-B/32", "DINOv2-base"),
                  ("CLIP-ViT-B/32", "DINOv2-base", "DINOv2-small")]:
        P = np.mean([oofs[n] for n in combo], axis=0)
        sc = C.repeated_cv_score(y, P, 5, 5)
        print(f"  {'+'.join(combo):<42s} {sc['mean']:.4f} ± {sc['std']:.4f}")
    for w in [(0.5, 0.5), (0.4, 0.4, 0.2), (0.45, 0.35, 0.2), (0.34, 0.33, 0.33)]:
        if len(w) == 2:
            P = w[0] * oofs["CLIP-ViT-B/32"] + w[1] * oofs["DINOv2-base"]
        else:
            P = (w[0] * oofs["CLIP-ViT-B/32"] + w[1] * oofs["DINOv2-base"]
                 + w[2] * oofs["DINOv2-small"])
        sc = C.repeated_cv_score(y, P, 5, 5)
        print(f"  权重 {w} → {sc['mean']:.4f} ± {sc['std']:.4f}")

    # 2) 特征拼接（各自标准化后拼接）
    print("\n== 特征拼接 + 单一逻辑回归 ==")
    from sklearn.preprocessing import StandardScaler
    Xtr = np.concatenate([StandardScaler().fit_transform(feats[n][0])
                          for n, _ in FOUND], axis=1)
    m, s, c, oof = get_probe_cv(Xtr, y, folds)
    print(f"  CLIP+DINOv2base+small 拼接 ({Xtr.shape[1]} 维): {m:.4f} ± {s:.4f} (C={c})")
    Xtr2 = np.concatenate([StandardScaler().fit_transform(feats[n][0])
                           for n in ["CLIP-ViT-B/32", "DINOv2-base"]], axis=1)
    m2, s2, c2, _ = get_probe_cv(Xtr2, y, folds)
    print(f"  CLIP+DINOv2base 拼接 ({Xtr2.shape[1]} 维): {m2:.4f} ± {s2:.4f} (C={c2})")


if __name__ == "__main__":
    main()
