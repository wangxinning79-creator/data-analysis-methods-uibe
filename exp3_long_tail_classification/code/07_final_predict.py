# -*- coding: utf-8 -*-
"""07 用全部 378 张训练图重训各模型，输出测试集概率（供 08 集成）。

模型与超参数全部取自前面交叉验证选出的配置：
* v1_logreg : 原始像素 + 标准化 + 多项逻辑回归(C=0.01, 类别平衡)
* v2_lda    : 颜色+HOG+LBP+矩 + 标准化 + 收缩 LDA
* v3_cnn    : 宽度 16 的小残差网，40 轮，强增广 + 平衡权重 + 标签平滑
* v4_probe  : 4 个 ImageNet backbone 的特征 + 逻辑回归（C 取各自 CV 最优）
* v5_*      : ResNet-18 微调（25 轮、Mixup、128 输入），三种长尾策略

结果写入 results/test_proba/*.npy，行顺序与 sample_submission.csv 一致。

用法：python -u code/07_final_predict.py
"""
from __future__ import annotations

import json
import time
import warnings

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

import common as C
import torch_utils as T
import importlib

warnings.filterwarnings("ignore")
torch.set_num_threads(10)

OUT = C.RES / "test_proba"
OUT.mkdir(exist_ok=True)


def save(name, proba):
    proba = np.asarray(proba, dtype=np.float32)
    assert proba.shape == (378, 10), (name, proba.shape)
    np.save(OUT / f"{name}.npy", proba)
    print(f"  saved {name} {proba.shape}  argmax分布={np.bincount(proba.argmax(1), minlength=10).tolist()}")


def main():
    print("=" * 72)
    print("07 全量训练集重训 → 测试集概率")
    print("=" * 72)
    device = T.get_device()
    train, sub, classes = C.load_meta()
    X32 = C.load_images("train", train.image_id.values)
    Xte32 = C.load_images("test", sub.image_id.values)
    y = train.label.values

    # ---------- V1 逻辑回归 ----------
    print("\n[V1] 像素逻辑回归")
    X = X32.reshape(len(y), -1).astype(np.float32) / 255.0
    Xt = Xte32.reshape(len(Xte32), -1).astype(np.float32) / 255.0
    lr = Pipeline([("sc", StandardScaler()),
                   ("clf", LogisticRegression(C=0.01, max_iter=3000, class_weight="balanced",
                                              random_state=C.SEED))])
    lr.fit(X, y)
    save("v1_logreg", lr.predict_proba(Xt))

    # ---------- V2 手工特征 + LDA ----------
    print("\n[V2] 手工特征 + 收缩 LDA")
    hc = importlib.import_module("03_handcraft")
    v2 = C.load_json(C.MET / "v2_handcraft.json")
    blocks = {"颜色": ["color"], "HOG": ["hog"], "颜色+HOG": ["color", "hog"],
              "颜色+HOG+LBP+矩": ["color", "hog", "lbp", "moment"]}
    names = blocks[v2["feats"]]
    Ftr = hc.concat(hc.build_blocks(X32), names)
    Fte = hc.concat(hc.build_blocks(Xte32), names)
    clf = hc.make_clf("lda", shrinkage=v2["shrinkage"] if v2["shrinkage"] != "None" else "auto")
    if v2.get("use_flip"):
        clf.fit(np.concatenate([Ftr, Ftr], 0), np.concatenate([y, y], 0))
    else:
        clf.fit(Ftr, y)
    save("v2_lda", hc.get_proba(clf, Fte))

    # ---------- V3 从零 CNN ----------
    print("\n[V3] 小残差网从零训练")
    cnn = importlib.import_module("04_cnn_scratch")
    v3 = C.load_json(C.MET / "v3_cnn.json")
    cfg3 = next(c for c in cnn.CONFIGS if c["name"] == v3["best"])
    cnn.EPOCHS = 40
    # 用全部数据训练：以「留出验证集」为空的 hack 不优雅，这里直接训练后预测测试集
    model = cnn.SmallResNet(width=cfg3.get("width", 16)).to(device)
    T.set_seed(C.SEED)
    tf = T.build_transforms(32, train=True, aug=cfg3["aug"] if cfg3["aug"] != "none" else "weak") \
        if cfg3["aug"] != "none" else T.build_transforms(32, train=False)
    tl = T.make_loader(X32, y, transform=tf, batch_size=64, shuffle=True)
    cnt = np.bincount(y, minlength=10).astype(np.float32)
    w = torch.tensor(len(y) / (10 * np.maximum(cnt, 1)), device=device) if cfg3["balanced"] else None
    opt = torch.optim.AdamW(model.parameters(), lr=cnn.LR, weight_decay=cnn.WD)
    steps = cnn.EPOCHS * len(tl)
    warm = cnn.WARMUP * len(tl)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else
        0.5 * (1 + np.cos(np.pi * (s - warm) / max(1, steps - warm))))
    t0 = time.time()
    for ep in range(cnn.EPOCHS):
        model.train()
        for xb, yb in tl:
            xb, yb = xb.to(device), yb.to(device)
            loss = T.soft_ce(model(xb), T.onehot(yb, 10, cfg3.get("ls", 0.0)), weight=w)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
    te_loader = T.make_loader(Xte32, transform=T.build_transforms(32, train=False), batch_size=64)
    save("v3_cnn", T.predict_proba(model, te_loader, device, tta=True))
    print(f"  训练耗时 {time.time()-t0:.0f}s")

    # ---------- V4 预训练特征线性探测 ----------
    print("\n[V4] 预训练特征 + 逻辑回归")
    probe = importlib.import_module("05_transfer_probe")
    grid = pd.read_csv(C.MET / "v4_probe_grid.csv")
    for (backbone, size), g in grid.groupby(["backbone", "size"]):
        best_c = float(g.sort_values("macro_f1", ascending=False).iloc[0]["C"])
        d = np.load(C.RES / "features" / f"{backbone}_{int(size)}.npz")
        Ftr, Fte = d["train"], d["test"]
        clf = Pipeline([("sc", StandardScaler()),
                        ("clf", LogisticRegression(C=best_c, max_iter=3000,
                                                   class_weight="balanced", random_state=C.SEED))])
        clf.fit(Ftr, y)
        save(f"v4_{backbone}_{int(size)}", clf.predict_proba(Fte))

    # ---------- V5 微调 ----------
    print("\n[V5] ResNet-18 微调")
    ft = importlib.import_module("06_finetune")
    v5 = C.load_json(C.MET / "v5_finetune.json")
    targets = [v5["best"], "V5-c 两阶段解耦(cRT)+Mixup"]
    for cfg in ft.CONFIGS:
        if cfg["name"] not in targets:
            continue
        t0 = time.time()
        model, _, _ = ft.fit(cfg, X32, y, None, None, C.SEED, device, return_model=True)
        if cfg["mode"] == "crt":
            ft.crt_retrain(model, X32, y, None, None, device)
        te_loader = T.make_loader(Xte32, transform=ft.eval_transforms(), batch_size=32)
        proba = T.predict_proba(model, te_loader, device, tta=True)
        tag = "v5_bal" if cfg["mode"] == "bal" else ("v5_ce" if cfg["mode"] == "ce" else "v5_crt")
        save(tag, proba)
        print(f"  {cfg['name']} 耗时 {time.time()-t0:.0f}s")

    print("\n完成，文件：")
    for p in sorted(OUT.glob("*.npy")):
        print("  ", p.name)


if __name__ == "__main__":
    main()
