# -*- coding: utf-8 -*-
"""04 V3：从零训练的小型残差 CNN，并做增广/类别平衡/标签平滑的消融。

为什么要有这一步
----------------
V2 的 HOG+SVM 已经能到中等水平，但手工特征无法利用「整体形状 + 语义部件」的信息。
在 378 张图上从零训练 CNN 是标准的「深度学习初版」，它同时是后文迁移学习的对照：
若不借助预训练权重，小样本下 CNN 能到多少、过拟合有多严重。

网络：3 个 stage 的残差网络（宽度 16/32/64，约 8 万参数），全局池化后接 10 类线性层。
训练：AdamW(lr=2e-3, wd=5e-4)、余弦退火、batch 64、40 轮；不做早停（避免用验证集挑轮次造成乐观偏差）。
消融：无增广 / 弱增广 / 强增广 / 强增广+类别平衡权重 / +标签平滑。
CV：5 折 × 2 次重复分层交叉验证，折号与 V1/V2 相同。

用法：python -u code/04_cnn_scratch.py
"""
from __future__ import annotations

import copy
import time
import warnings

import numpy as np
import pandas as pd
import torch
from torch import nn

import common as C
import torch_utils as T

warnings.filterwarnings("ignore")
torch.set_num_threads(10)

EPOCHS = 40
BATCH = 64
LR = 2e-3
WD = 5e-4
WARMUP = 5


# --------------------------------------------------------------------------- #
# 模型
# --------------------------------------------------------------------------- #
class BasicBlock(nn.Module):
    def __init__(self, cin, cout, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(cin, cout, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(cout)
        self.conv2 = nn.Conv2d(cout, cout, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(cout)
        self.short = nn.Sequential()
        if stride != 1 or cin != cout:
            self.short = nn.Sequential(nn.Conv2d(cin, cout, 1, stride, bias=False),
                                       nn.BatchNorm2d(cout))
        self.act = nn.ReLU(inplace=True)

    def forward(self, x):
        out = self.act(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return self.act(out + self.short(x))


class SmallResNet(nn.Module):
    def __init__(self, width=32, nclass=10, dropout=0.2):
        super().__init__()
        w = width
        self.stem = nn.Sequential(
            nn.Conv2d(3, w, 3, 1, 1, bias=False), nn.BatchNorm2d(w), nn.ReLU(inplace=True))
        self.stage1 = nn.Sequential(BasicBlock(w, w), BasicBlock(w, w))
        self.stage2 = nn.Sequential(BasicBlock(w, 2 * w, 2), BasicBlock(2 * w, 2 * w))
        self.stage3 = nn.Sequential(BasicBlock(2 * w, 4 * w, 2), BasicBlock(4 * w, 4 * w))
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(),
                                  nn.Dropout(dropout), nn.Linear(4 * w, nclass))

    def forward(self, x):
        x = self.stem(x)
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        return self.head(x)


# --------------------------------------------------------------------------- #
# 训练
# --------------------------------------------------------------------------- #
def train_one(cfg, Xtr, ytr, Xva, yva, seed, device, collect_history=False):
    T.set_seed(seed)
    model = SmallResNet(width=cfg.get("width", 32)).to(device)
    aug = cfg.get("aug", "none")
    tf_tr = T.build_transforms(32, train=True, aug=aug if aug != "none" else "weak") \
        if aug != "none" else T.build_transforms(32, train=False)
    tl = T.make_loader(Xtr, ytr, transform=tf_tr, batch_size=BATCH, shuffle=True)
    vl = T.make_loader(Xva, yva, transform=T.build_transforms(32, train=False), batch_size=BATCH)

    weight = None
    if cfg.get("balanced", False):
        cnt = np.bincount(ytr, minlength=10).astype(np.float32)
        w = len(ytr) / (10 * np.maximum(cnt, 1))
        weight = torch.tensor(w, device=device)

    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WD)
    steps = EPOCHS * len(tl)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / max(1, WARMUP * len(tl)) if s < WARMUP * len(tl)
        else 0.5 * (1 + np.cos(np.pi * (s - WARMUP * len(tl)) / max(1, steps - WARMUP * len(tl)))))

    hist = []
    smooth = cfg.get("ls", 0.0)
    for ep in range(EPOCHS):
        model.train()
        tot, nb = 0.0, 0
        for x, y in tl:
            x, y = x.to(device), y.to(device)
            logits = model(x)
            loss = T.soft_ce(logits, T.onehot(y, 10, smooth), weight=weight)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            tot += float(loss.item())
            nb += 1
        if collect_history:
            p = T.predict_proba(model, vl, device, tta=False)
            hist.append(dict(epoch=ep + 1, loss=tot / nb,
                             val_macro_f1=C.macro_f1(yva, p.argmax(1)),
                             val_acc=float((p.argmax(1) == yva).mean())))
    proba = T.predict_proba(model, vl, device, tta=True)
    return proba, hist


CONFIGS = [
    dict(name="V3-a 无增广", aug="none", balanced=False, ls=0.0, width=16),
    dict(name="V3-b 弱增广(裁剪+翻转)", aug="weak", balanced=False, ls=0.0, width=16),
    dict(name="V3-c 强增广(+颜色抖动+随机擦除)", aug="strong", balanced=False, ls=0.0, width=16),
    dict(name="V3-d 强增广+类别平衡权重", aug="strong", balanced=True, ls=0.0, width=16),
    dict(name="V3-e 强增广+平衡权重+标签平滑", aug="strong", balanced=True, ls=0.05, width=16),
]


def main():
    print("=" * 72)
    print("V3 从零训练的小型残差 CNN（消融）")
    print("=" * 72)
    device = T.get_device()
    train, sub, classes = C.load_meta()
    X, y = C.load_images("train", train.image_id.values), train.label.values
    folds = C.make_folds(y, 5, 2, C.SEED)
    n_repeats = 2
    rows = []
    oofs = {}
    history_saved = False

    for cfg in CONFIGS:
        t0 = time.time()
        oof = np.zeros((n_repeats, len(y), C.N_CLASS), dtype=np.float32)
        for tr, va, r, k in folds:
            collect = (not history_saved) and r == 0 and k == 0
            proba, hist = train_one(cfg, X[tr], y[tr], X[va], y[va], C.SEED + r * 10 + k,
                                    device, collect_history=collect)
            oof[r, va] = proba
            if collect:
                pd.DataFrame(hist).to_csv(C.MET / "v3_learning_curve.csv", index=False,
                                          encoding="utf-8-sig")
                history_saved = True
        sc = C.repeated_cv_score(y, oof, 5, n_repeats)
        bundle = C.metrics_bundle(y, oof.mean(0).argmax(1))
        rows.append(dict(model=cfg["name"], aug=cfg["aug"], balanced=cfg["balanced"],
                         ls=cfg["ls"], macro_f1=sc["mean"], std=sc["std"],
                         acc=bundle["accuracy"], balanced_acc=bundle["balanced_acc"],
                         time_s=round(time.time() - t0, 1)))
        oofs[cfg["name"]] = oof
        print(f"  {cfg['name']:<34s} Macro-F1 {sc['mean']:.4f} ± {sc['std']:.4f} | "
              f"Acc {bundle['accuracy']:.4f} | {time.time()-t0:.0f}s")

    df = pd.DataFrame(rows).sort_values("macro_f1", ascending=False)
    df.to_csv(C.MET / "v3_cnn_grid.csv", index=False, encoding="utf-8-sig")
    best_name = df.iloc[0]["model"]
    oof_best = oofs[best_name]
    C.save_oof("v3_cnn", oof_best)
    sc = C.repeated_cv_score(y, oof_best, 5, n_repeats)
    bundle = C.metrics_bundle(y, oof_best.mean(0).argmax(1))
    summary = dict(version="V3", best=best_name, macro_f1=sc["mean"], std=sc["std"],
                   bundle=bundle, n_params=int(T.count_params(SmallResNet(width=16))),
                   epochs=EPOCHS, grid=rows)
    C.dump_json(summary, C.MET / "v3_cnn.json")
    print(f"\nV3 最优：{best_name}  Macro-F1={sc['mean']:.4f} ± {sc['std']:.4f}")
    print(df.to_string(index=False))
    print("done.")


if __name__ == "__main__":
    main()
