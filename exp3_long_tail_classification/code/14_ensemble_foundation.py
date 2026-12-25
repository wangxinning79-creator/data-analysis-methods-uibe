# -*- coding: utf-8 -*-
"""14 把新基础模型特征并入集成，比较单模型与 Top-k 嵌套验证，并生成候选提交。"""
from __future__ import annotations

import sys
import warnings

import numpy as np
import pandas as pd

import common as C

warnings.filterwarnings("ignore")

BASE = [
    ("V1 逻辑回归", "v1_logreg", "v1_logreg"),
    ("V2 手工特征+LDA", "v2_handcraft", "v2_lda"),
    ("V3 从零CNN", "v3_cnn", "v3_cnn"),
    ("V4 R18@96", "v4_resnet18_96", "v4_resnet18_96"),
    ("V4 R18@128", "v4_resnet18_128", "v4_resnet18_128"),
    ("V4 R18@160", "v4_resnet18_160", "v4_resnet18_160"),
    ("V4 R18@224", "v4_resnet18_224", "v4_resnet18_224"),
    ("V4 R34@224", "v4_resnet34_224", "v4_resnet34_224"),
    ("V4 EffB0@224", "v4_efficientnet_b0_224", "v4_efficientnet_b0_224"),
    ("V4 MNv3@224", "v4_mobilenet_v3_large_224", "v4_mobilenet_v3_large_224"),
    ("V5 微调(bal)", "v5_finetune", "v5_bal"),
    ("V5 微调(cRT)", "v5_v5c", "v5_crt"),
]

FOUND = [
    ("DINOv2-small", "found_dinov2-small", "found_dinov2-small"),
    ("DINOv2-base", "found_dinov2-base", "found_dinov2-base"),
    ("CLIP-ViT-B/32", "found_clip-vit-b32", "found_clip-vit-b32"),
    ("CLIP 零样本", None, "found_clip_zeroshot"),
]


def load(cands):
    names, oofs, tests = [], [], []
    for disp, oof_name, test_name in cands:
        tp = C.RES / "test_proba" / f"{test_name}.npy"
        if not tp.exists():
            continue
        if oof_name is None:
            continue
        op = C.OOF / f"{oof_name}.npy"
        if not op.exists():
            continue
        a = np.load(op)
        names.append(disp)
        oofs.append((a[0] if a.ndim == 3 else a).astype(np.float64))
        tests.append(np.load(tp).astype(np.float64))
    return names, np.stack(oofs), np.stack(tests)


def main():
    train, sub, _ = C.load_meta()
    y = train.label.values
    folds = C.make_folds(y, 5, 1, C.SEED)

    for tag, cands in [("仅旧模型", BASE), ("旧模型 + 基础模型", BASE + FOUND)]:
        names, O, T = load(cands)
        print("=" * 70)
        print(f"[{tag}] 可用模型 {len(names)}")
        singles = [(n, C.macro_f1(y, o.argmax(1)), float((o.argmax(1) == y).mean()))
                   for n, o in zip(names, O)]
        for n, f1, acc in sorted(singles, key=lambda t: -t[1]):
            print(f"  {n:<20s} {f1:.4f}  acc {acc:.4f}")
        # top-k 嵌套
        print("  Top-k 嵌套验证：")
        best = None
        for k in range(1, len(names) + 1):
            scores = []
            for tr, va, r, kk in folds:
                s = [C.macro_f1(y[tr], O[j][tr].argmax(1)) for j in range(len(O))]
                idx = np.argsort(-np.array(s))[:k]
                scores.append(C.macro_f1(y[va], O[idx][:, va].mean(0).argmax(1)))
            m = float(np.mean(scores))
            print(f"    k={k:2d}: {m:.4f} ± {np.std(scores, ddof=1):.4f}")
            if best is None or m > best[1]:
                best = (k, m)
        print(f"  → 嵌套最优 k={best[0]}（{best[1]:.4f}）")


if __name__ == "__main__":
    main()
