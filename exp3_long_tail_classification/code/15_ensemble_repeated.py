# -*- coding: utf-8 -*-
"""15 用 5 次重复的 OOF 稳健评估「基础模型 + 旧模型」的 Top-k 集成。"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

import common as C

warnings.filterwarnings("ignore")

# 只选有 5 次重复 OOF 的模型，保证 5 个 repeat 都能评估
POOL = [
    ("DINOv2-base", "found_dinov2-base"),
    ("DINOv2-small", "found_dinov2-small"),
    ("CLIP-ViT-B/32", "found_clip-vit-b32"),
    ("V4 R18@160", "v4_resnet18_160"),
    ("V4 MNv3@224", "v4_mobilenet_v3_large_224"),
    ("V4 R34@224", "v4_resnet34_224"),
    ("V4 R18@224", "v4_resnet18_224"),
    ("V4 R18@128", "v4_resnet18_128"),
    ("V4 EffB0@224", "v4_efficientnet_b0_224"),
    ("V4 R18@96", "v4_resnet18_96"),
    ("V2 手工特征+LDA", "v2_handcraft"),
    ("V1 逻辑回归", "v1_logreg"),
]


def main():
    train, sub, _ = C.load_meta()
    y = train.label.values
    names, O = [], []
    for n, f in POOL:
        p = C.OOF / f"{f}.npy"
        if not p.exists():
            print("跳过", n)
            continue
        a = np.load(p)
        if a.ndim != 3 or a.shape[0] < 5:
            continue
        names.append(n)
        O.append(a.astype(np.float64))
    O = np.stack(O)
    print(f"可用模型 {len(names)}，重复次数 {O.shape[1]}")
    for n, o in zip(names, O):
        sc = C.repeated_cv_score(y, o, 5, 5)
        print(f"  {n:<18s} 5 次重复 Macro-F1 {sc['mean']:.4f} ± {sc['std']:.4f}")

    print("\nTop-k 集成：每个重复独立做嵌套选择（其余 4 折选模型，留出折评估），再对 5 个重复取平均")
    folds_all = C.make_folds(y, 5, 5, C.SEED)
    by_rep = {}
    for tr, va, r, k in folds_all:
        by_rep.setdefault(r, []).append((tr, va, k))

    results = {}
    for k in range(1, len(names) + 1):
        rep_scores = []
        for r in range(5):
            scores = []
            for tr, va, kk in by_rep[r]:
                s = [C.macro_f1(y[tr], O[j][r][tr].argmax(1)) for j in range(len(O))]
                idx = np.argsort(-np.array(s))[:k]
                scores.append(C.macro_f1(y[va], O[idx][:, r][:, va].mean(0).argmax(1)))
            rep_scores.append(float(np.mean(scores)))
        results[k] = (float(np.mean(rep_scores)), float(np.std(rep_scores, ddof=1)), rep_scores)
        print(f"  k={k:2d}: {results[k][0]:.4f} ± {results[k][1]:.4f}")

    best = max(results, key=lambda k: results[k][0])
    print(f"\n→ 稳健最优 k={best}（{results[best][0]:.4f}）")
    names_best = [n for n, sc in sorted(
        [(n, C.repeated_cv_score(y, o, 5, 5)["mean"]) for n, o in zip(names, O)],
        key=lambda t: -t[1])[:best]]
    print("  对应模型：", names_best)
    C.dump_json(dict(pool=names, results={str(k): v for k, v in results.items()},
                     best_k=int(best), best_models=names_best),
                C.MET / "found_ensemble.json")


if __name__ == "__main__":
    main()
