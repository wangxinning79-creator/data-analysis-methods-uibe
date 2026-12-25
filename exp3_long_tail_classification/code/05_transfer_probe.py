# -*- coding: utf-8 -*-
"""04 V3/V4 迁移学习之一：ImageNet 预训练特征 + 线性探测（linear probe）。

做法
----
* 把 32×32 图双三次放大到目标分辨率（96/128/160/224），按 ImageNet 统计量标准化；
* 用 ImageNet 预训练 backbone 的全局池化特征（ResNet 512 维、EfficientNet-B0 1280 维等）；
  推理时对原图与水平翻转图的特征取平均（特征级 TTA）；
* 特征层权重全部冻结，只训练线性分类器（多项逻辑回归，类别平衡权重），
  C 在 5 折 × 5 次重复分层 CV 上选择；
* 同一套 CV 折号与 V1/V2 完全一致，保证可比与可集成。

用法：python code/04_transfer_probe.py
"""
from __future__ import annotations

import itertools
import time

import numpy as np
import pandas as pd
import torch
import torchvision
from torch import nn
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

import common as C
import torch_utils as T

BACKBONES = ["resnet18", "resnet34", "efficientnet_b0", "mobilenet_v3_large"]


def feature_model(name: str, device):
    m = torchvision.models.get_model(name, weights="IMAGENET1K_V1")
    if hasattr(m, "fc"):
        m.fc = nn.Identity()
    elif hasattr(m, "classifier"):
        m.classifier = nn.Identity()
    elif hasattr(m, "head"):
        m.head = nn.Identity()
    return m.to(device).eval()


def extract(F, X, name, size, device, bs=32):
    """抽取特征并缓存到 results/features/。"""
    path = F / f"{name}_{size}.npz"
    if path.exists():
        d = np.load(path)
        return d["train"], d["test"]
    if size is None:
        size = 224
    t0 = time.time()
    model = feature_model(name, device)
    tf = T.build_transforms(size, train=False)
    Ftr = T.extract_features(model, T.make_loader(X[0], transform=tf, batch_size=bs), device, hflip=True)
    Fte = T.extract_features(model, T.make_loader(X[1], transform=tf, batch_size=bs), device, hflip=True)
    np.savez(path, train=Ftr.astype(np.float32), test=Fte.astype(np.float32))
    print(f"  [{name}@{size}] 特征 {Ftr.shape} / {Fte.shape}，耗时 {time.time()-t0:.1f}s")
    del model
    return Ftr, Fte


def probe_cv(Ftr, y, folds, Cvals=(0.01, 0.1, 1.0, 10.0), balanced=True):
    """返回 {C: oof}，每个 C 一个 (n_repeats, n, 10) 概率数组。"""
    n_repeats = max(r for _, _, r, _ in folds) + 1
    out = {c: np.zeros((n_repeats, len(y), C.N_CLASS), dtype=np.float32) for c in Cvals}
    for tr, va, r, k in folds:
        for c in Cvals:
            clf = Pipeline([("sc", StandardScaler()),
                            ("clf", LogisticRegression(C=c, max_iter=3000,
                                                       class_weight="balanced" if balanced else None,
                                                       random_state=C.SEED))])
            clf.fit(Ftr[tr], y[tr])
            out[c][r, va] = clf.predict_proba(Ftr[va])
    return out


def main():
    print("=" * 72)
    print("V3/V4：ImageNet 预训练特征 + 线性探测")
    print("=" * 72)
    device = T.get_device()
    T.set_seed(C.SEED)
    print("device:", device)
    F = C.RES / "features"
    F.mkdir(exist_ok=True)

    train, sub, classes = C.load_meta()
    X32 = C.load_images("train", train.image_id.values)
    Xte32 = C.load_images("test", sub.image_id.values)
    y = train.label.values
    folds = C.make_folds(y, 5, 5, C.SEED)

    plans = [(b, s) for b in ["resnet18"] for s in (96, 128, 160, 224)]
    plans += [(b, 224) for b in BACKBONES if b != "resnet18"]

    rows, oofs = [], {}
    for name, size in plans:
        Ftr, Fte = extract(F, (X32, Xte32), name, size, device)
        grid = probe_cv(Ftr, y, folds)
        best = None
        for c, oof in grid.items():
            sc = C.repeated_cv_score(y, oof, 5, 5)
            rows.append(dict(backbone=name, size=size, C=c, dim=Ftr.shape[1],
                             macro_f1=sc["mean"], std=sc["std"]))
            if best is None or sc["mean"] > best[0]:
                best = (sc["mean"], c, oof)
            print(f"  {name:<18s}@{size:<3d} C={c:<5} → Macro-F1 {sc['mean']:.4f} ± {sc['std']:.4f}")
        oofs[f"{name}@{size}"] = best[2]
        print(f"  → 最优 {name}@{size}: C={best[1]}, Macro-F1={best[0]:.4f}")

    df = pd.DataFrame(rows).sort_values("macro_f1", ascending=False)
    df.to_csv(C.MET / "v4_probe_grid.csv", index=False, encoding="utf-8-sig")
    best_tag = df.iloc[0].backbone + "@" + str(int(df.iloc[0]["size"]))
    oof_best = oofs[best_tag]
    C.save_oof("v4_probe", oof_best)
    # 也保存每个 backbone 最优的 OOF，供 V6 集成挑选
    for tag, oof in oofs.items():
        safe = tag.replace("@", "_")
        C.save_oof(f"v4_{safe}", oof)
    sc = C.repeated_cv_score(y, oof_best, 5, 5)
    bundle = C.metrics_bundle(y, oof_best.mean(0).argmax(1))
    summary = dict(version="V4", best=best_tag, C=float(df.iloc[0].C),
                   macro_f1=sc["mean"], std=sc["std"], bundle=bundle,
                   grid=rows)
    C.dump_json(summary, C.MET / "v4_probe.json")
    print(f"\nV4 最优：{best_tag} C={df.iloc[0].C}  Macro-F1={sc['mean']:.4f} ± {sc['std']:.4f}")
    print(df.head(10).to_string(index=False))
    print("done.")


if __name__ == "__main__":
    main()
