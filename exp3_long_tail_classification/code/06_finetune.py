# -*- coding: utf-8 -*-
"""06 V5：ImageNet 预训练 ResNet-18 端到端微调，并比较三种长尾处理策略。

三种策略
--------
1. ``ce``  ：普通交叉熵（不做任何长尾处理），作为「微调基线」；
2. ``bal`` ：类别平衡交叉熵（按样本数反比加权）+ 标签平滑，训练时就压制头部类；
3. ``crt`` ：两阶段解耦训练（Kang et al., 2020 的 cRT）——第一阶段用普通 CE 学特征，
             第二阶段冻结 backbone、只用类别平衡采样重训分类头。

训练设置：输入 128×128（32→128 双三次放大），RandomCrop(32,pad=4)+Resize、翻转、
颜色抖动、随机擦除；AdamW，backbone lr=1e-4、分类头 lr=1e-3，余弦退火 25 轮，batch 32。
CV：5 折 × 1 次重复，折号与前面一致。

用法：python -u code/06_finetune.py
"""
from __future__ import annotations

import time
import warnings

import numpy as np
import pandas as pd
import torch
import torchvision
from torch import nn
from torch.utils.data import DataLoader, WeightedRandomSampler

import common as C
import torch_utils as T

warnings.filterwarnings("ignore")
torch.set_num_threads(10)

SIZE = 128
EPOCHS = 25
BATCH = 32


def build_model(device):
    m = torchvision.models.resnet18(weights="IMAGENET1K_V1")
    m.fc = nn.Linear(512, 10)
    return m.to(device)


def train_transforms(size=SIZE, strong=True):
    from torchvision.transforms import v2
    mean = (0.485, 0.456, 0.406)
    std = (0.229, 0.224, 0.225)
    ops = [v2.RandomCrop(32, padding=4, padding_mode="reflect")]
    if strong:
        ops += [v2.RandomHorizontalFlip(p=0.5),
                v2.ColorJitter(brightness=0.25, contrast=0.25, saturation=0.25, hue=0.03)]
    ops += [v2.Resize(size, antialias=True), v2.ToImage(),
            v2.ToDtype(torch.float32, scale=True), v2.Normalize(mean, std)]
    if strong:
        ops.append(v2.RandomErasing(p=0.25, scale=(0.02, 0.12), value="random"))
    return v2.Compose(ops)


def eval_transforms(size=SIZE):
    from torchvision.transforms import v2
    return v2.Compose([v2.Resize(size, antialias=True), v2.ToImage(),
                       v2.ToDtype(torch.float32, scale=True),
                       v2.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))])


def fit(cfg, Xtr, ytr, Xva=None, yva=None, seed=42, device=None, collect_history=False,
        return_model=False):
    T.set_seed(seed)
    model = build_model(device)
    if cfg.get("freeze_early", False):
        for name, p in model.named_parameters():
            if name.startswith(("conv1", "bn1", "layer1", "layer2")):
                p.requires_grad = False
    tl = T.make_loader(Xtr, ytr, transform=train_transforms(), batch_size=BATCH, shuffle=True)
    vl = T.make_loader(Xva, yva, transform=eval_transforms(), batch_size=BATCH) if Xva is not None else None

    weight = None
    if cfg.get("balanced", False):
        cnt = np.bincount(ytr, minlength=10).astype(np.float32)
        w = len(ytr) / (10 * np.maximum(cnt, 1))
        weight = torch.tensor(w, device=device)

    head = list(model.fc.parameters())
    head_ids = {id(p) for p in head}
    backbone = [p for p in model.parameters() if id(p) not in head_ids and p.requires_grad]
    opt = torch.optim.AdamW([
        {"params": backbone, "lr": cfg.get("lr_bb", 1e-4)},
        {"params": head, "lr": cfg.get("lr_head", 1e-3)},
    ], weight_decay=cfg.get("wd", 1e-4))
    steps = EPOCHS * len(tl)
    warm = 2 * len(tl)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm
        else 0.5 * (1 + np.cos(np.pi * (s - warm) / max(1, steps - warm))))

    hist = []
    for ep in range(EPOCHS):
        model.train()
        tot, nb = 0.0, 0
        for x, y in tl:
            x, y = x.to(device), y.to(device)
            if cfg.get("mixup", 0.0) > 0:
                lam = float(np.random.beta(cfg["mixup"], cfg["mixup"]))
                idx = torch.randperm(x.size(0), device=device)
                x = lam * x + (1 - lam) * x[idx]
                out = model(x)
                y2 = y[idx]
                loss = (lam * T.soft_ce(out, T.onehot(y, 10, cfg.get("ls", 0.0)), weight=weight)
                        + (1 - lam) * T.soft_ce(out, T.onehot(y2, 10, cfg.get("ls", 0.0)), weight=weight))
            else:
                out = model(x)
                loss = T.soft_ce(out, T.onehot(y, 10, cfg.get("ls", 0.0)), weight=weight)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            tot += float(loss.item())
            nb += 1
        if collect_history and vl is not None:
            p = T.predict_proba(model, vl, device, tta=False)
            hist.append(dict(epoch=ep + 1, loss=tot / nb,
                             val_macro_f1=C.macro_f1(yva, p.argmax(1)),
                             val_acc=float((p.argmax(1) == yva).mean())))
    proba = T.predict_proba(model, vl, device, tta=True) if vl is not None else None
    if return_model:
        return model, proba, hist
    return proba, hist


def crt_retrain(model, Xtr, ytr, Xva=None, yva=None, device=None, epochs=4, lr=1e-3):
    """第二阶段：冻结 backbone，类别平衡采样重训分类头。"""
    for p in model.parameters():
        p.requires_grad = False
    model.fc = nn.Linear(512, 10).to(device)
    cnt = np.bincount(ytr, minlength=10).astype(np.float64)
    w = 1.0 / np.maximum(cnt, 1)
    sample_w = w[ytr]
    sampler = WeightedRandomSampler(torch.as_tensor(sample_w, dtype=torch.double),
                                    num_samples=len(ytr), replacement=True)
    ds = T.ArrayDataset(Xtr, ytr, transform=train_transforms(strong=False))
    tl = DataLoader(ds, batch_size=BATCH, sampler=sampler, num_workers=0)
    vl = T.make_loader(Xva, yva, transform=eval_transforms(), batch_size=BATCH) if Xva is not None else None
    opt = torch.optim.AdamW(model.fc.parameters(), lr=lr, weight_decay=1e-4)
    steps = epochs * len(tl)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, steps))
    for ep in range(epochs):
        model.train()
        for x, y in tl:
            x, y = x.to(device), y.to(device)
            loss = nn.functional.cross_entropy(model(x), y)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
    return T.predict_proba(model, vl, device, tta=True) if vl is not None else None


CONFIGS = [
    dict(name="V5-a 普通交叉熵+Mixup", balanced=False, ls=0.0, mode="ce",
         mixup=0.4, lr_bb=5e-4, lr_head=5e-3),
    dict(name="V5-b 平衡交叉熵+标签平滑+Mixup", balanced=True, ls=0.05, mode="bal",
         mixup=0.4, lr_bb=5e-4, lr_head=5e-3),
    dict(name="V5-c 两阶段解耦(cRT)+Mixup", balanced=False, ls=0.0, mode="crt",
         mixup=0.4, lr_bb=5e-4, lr_head=5e-3),
]


def main():
    print("=" * 72)
    print("V5 预训练 ResNet-18 微调 + 长尾策略")
    print("=" * 72)
    device = T.get_device()
    print("device:", device)
    train, sub, classes = C.load_meta()
    X, y = C.load_images("train", train.image_id.values), train.label.values
    folds = C.make_folds(y, 5, 1, C.SEED)
    n_repeats = 1

    rows, oofs = [], {}
    history_done = False
    for cfg in CONFIGS:
        t0 = time.time()
        oof = np.zeros((n_repeats, len(y), C.N_CLASS), dtype=np.float32)
        for tr, va, r, k in folds:
            collect = (not history_done) and r == 0 and k == 0
            seed = C.SEED + r * 100 + k
            if cfg["mode"] == "crt":
                model, _, hist = fit(cfg, X[tr], y[tr], X[va], y[va], seed, device,
                                     collect_history=False, return_model=True)
                proba = crt_retrain(model, X[tr], y[tr], X[va], y[va], device)
            else:
                proba, hist = fit(cfg, X[tr], y[tr], X[va], y[va], seed, device,
                                  collect_history=collect)
            oof[r, va] = proba
            if collect:
                pd.DataFrame(hist).to_csv(C.MET / "v5_learning_curve.csv", index=False,
                                          encoding="utf-8-sig")
                history_done = True
        sc = C.repeated_cv_score(y, oof, 5, n_repeats)
        bundle = C.metrics_bundle(y, oof.mean(0).argmax(1))
        rows.append(dict(model=cfg["name"], macro_f1=sc["mean"], std=sc["std"],
                         acc=bundle["accuracy"], bacc=bundle["balanced_acc"],
                         time_s=round(time.time() - t0, 1)))
        oofs[cfg["name"]] = oof
        print(f"  {cfg['name']:<34s} Macro-F1 {sc['mean']:.4f} ± {sc['std']:.4f} | "
              f"Acc {bundle['accuracy']:.4f} | {time.time()-t0:.0f}s")

    df = pd.DataFrame(rows).sort_values("macro_f1", ascending=False)
    df.to_csv(C.MET / "v5_finetune_grid.csv", index=False, encoding="utf-8-sig")
    best_name = df.iloc[0]["model"]
    oof_best = oofs[best_name]
    C.save_oof("v5_finetune", oof_best)
    for name, oof in oofs.items():
        C.save_oof("v5_" + name.split(" ")[0].lower().replace("-", ""), oof)
    sc = C.repeated_cv_score(y, oof_best, 5, n_repeats)
    bundle = C.metrics_bundle(y, oof_best.mean(0).argmax(1))
    summary = dict(version="V5", best=best_name, macro_f1=sc["mean"], std=sc["std"],
                   bundle=bundle, size=SIZE, epochs=EPOCHS, grid=rows)
    C.dump_json(summary, C.MET / "v5_finetune.json")
    print(f"\nV5 最优：{best_name}  Macro-F1={sc['mean']:.4f} ± {sc['std']:.4f}")
    print(df.to_string(index=False))
    print("done.")


if __name__ == "__main__":
    main()
