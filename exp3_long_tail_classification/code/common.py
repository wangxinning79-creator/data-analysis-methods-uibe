# -*- coding: utf-8 -*-
"""实验三「长尾图像分类」公共工具：数据读取、重复分层交叉验证、指标与绘图风格。

所有脚本共用 ``train.csv`` 的行顺序作为样本顺序，OOF 概率矩阵的第 i 行恒对应
``train.csv`` 第 i 行，便于后续集成与校准。
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RES = ROOT / "results"
FIG = RES / "figures"
MET = RES / "metrics"
OOF = RES / "oof"
LOG = RES / "logs"
for _d in (RES, FIG, MET, OOF, LOG):
    _d.mkdir(parents=True, exist_ok=True)

CLASS_EN = ["airplane", "automobile", "bird", "cat", "deer",
            "dog", "frog", "horse", "ship", "truck"]
CLASS_CN = ["飞机", "汽车", "鸟", "猫", "鹿", "狗", "青蛙", "马", "船", "卡车"]
N_CLASS = 10
SEED = 42


# --------------------------------------------------------------------------- #
# 数据
# --------------------------------------------------------------------------- #
def load_meta() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """返回 (train_df, sub_df, classes_df)，train_df 行序即全局样本序。"""
    train = pd.read_csv(DATA / "train.csv")
    sub = pd.read_csv(DATA / "sample_submission.csv")
    classes = pd.read_csv(DATA / "classes.csv")
    return train, sub, classes


def load_images(split: str, ids, size: int | None = None) -> np.ndarray:
    """读取 32×32 RGB 图像，返回 uint8 数组 (N,H,W,3)。size 指定则双三次放大。"""
    from PIL import Image

    folder = DATA / split
    out = np.zeros((len(ids), 32, 32, 3), dtype=np.uint8)
    for i, img_id in enumerate(ids):
        im = Image.open(folder / f"{img_id}.png").convert("RGB")
        if size is not None and size != 32:
            im = im.resize((size, size), Image.BICUBIC)
        out[i] = np.asarray(im, dtype=np.uint8)
    return out


def load_all(size: int | None = None):
    train, sub, classes = load_meta()
    Xtr = load_images("train", train.image_id.values, size)
    Xte = load_images("test", sub.image_id.values, size)
    ytr = train.label.values.astype(np.int64)
    return Xtr, ytr, Xte, train, sub


# --------------------------------------------------------------------------- #
# 交叉验证
# --------------------------------------------------------------------------- #
def make_folds(y, n_splits: int = 5, n_repeats: int = 5, seed: int = SEED):
    """重复分层 K 折。返回 [(tr_idx, va_idx, repeat, fold), ...]。"""
    from sklearn.model_selection import StratifiedKFold

    y = np.asarray(y)
    folds = []
    for r in range(n_repeats):
        skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed + r)
        for k, (tr, va) in enumerate(skf.split(np.zeros(len(y)), y)):
            folds.append((tr, va, r, k))
    return folds


def class_counts(y) -> np.ndarray:
    return np.bincount(np.asarray(y), minlength=N_CLASS)


def class_weight_dict(y, mode: str = "balanced") -> dict:
    """sklearn 风格类别权重。"""
    c = class_counts(y).astype(float)
    if mode == "balanced":
        w = len(y) / (N_CLASS * np.maximum(c, 1))
    elif mode == "sqrt":
        w = 1.0 / np.sqrt(np.maximum(c, 1))
        w = w / w.mean()
    elif mode == "none":
        w = np.ones(N_CLASS)
    else:
        raise ValueError(mode)
    return {i: float(w[i]) for i in range(N_CLASS)}


# --------------------------------------------------------------------------- #
# 指标
# --------------------------------------------------------------------------- #
def macro_f1(y_true, y_pred) -> float:
    from sklearn.metrics import f1_score
    return float(f1_score(y_true, y_pred, average="macro", labels=list(range(N_CLASS)), zero_division=0))


def metrics_bundle(y_true, y_pred) -> dict:
    from sklearn.metrics import (accuracy_score, balanced_accuracy_score,
                                 confusion_matrix, f1_score, precision_recall_fscore_support)
    p, r, f1, sup = precision_recall_fscore_support(
        y_true, y_pred, labels=list(range(N_CLASS)), zero_division=0)
    cm = confusion_matrix(y_true, y_pred, labels=list(range(N_CLASS)))
    return dict(
        macro_f1=float(f1.mean()),
        accuracy=float(accuracy_score(y_true, y_pred)),
        balanced_acc=float(balanced_accuracy_score(y_true, y_pred)),
        per_class_f1=[float(x) for x in f1],
        per_class_precision=[float(x) for x in p],
        per_class_recall=[float(x) for x in r],
        support=[int(x) for x in sup],
        confusion=cm.tolist(),
    )


def repeated_cv_score(y, oof_proba: np.ndarray, n_splits: int, n_repeats: int) -> dict:
    """由 (n_repeats, n, 10) 的 OOF 概率按重复计算 Macro-F1，返回均值±标准差。"""
    scores = []
    for r in range(n_repeats):
        pred = oof_proba[r].argmax(1)
        scores.append(macro_f1(y, pred))
    scores = np.array(scores)
    std = float(scores.std(ddof=1)) if len(scores) > 1 else 0.0
    return dict(mean=float(scores.mean()), std=std,
                scores=[float(s) for s in scores])


# --------------------------------------------------------------------------- #
# 存取
# --------------------------------------------------------------------------- #
def dump_json(obj, path: Path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def load_json(path: Path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def save_oof(name: str, proba: np.ndarray):
    """proba: (n_repeats, n_samples, 10) 或 (n_samples, 10)。"""
    np.save(OOF / f"{name}.npy", np.asarray(proba, dtype=np.float32))


def load_oof(name: str) -> np.ndarray:
    return np.load(OOF / f"{name}.npy")


# --------------------------------------------------------------------------- #
# 绘图风格
# --------------------------------------------------------------------------- #
PALETTE = ["#2E5EAA", "#E07B39", "#4C9F70", "#B5446E", "#7A5EA8",
           "#C9A227", "#3C8DAD", "#8C4A2F", "#5B6E7A", "#C0504D"]


def setup_mpl():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "font.sans-serif": ["Microsoft YaHei", "SimHei", "DejaVu Sans"],
        "font.family": "sans-serif",
        "axes.unicode_minus": False,
        "figure.dpi": 160,
        "savefig.dpi": 220,
        "savefig.bbox": "tight",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linewidth": 0.6,
        "font.size": 10.5,
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "legend.frameon": False,
    })
    return plt


def savefig(fig, stem: str, also_pdf: bool = True):
    png = FIG / f"{stem}.png"
    fig.savefig(png)
    if also_pdf:
        fig.savefig(FIG / f"{stem}.pdf")
    import matplotlib.pyplot as plt
    plt.close(fig)
    return png


def md_row(cells) -> str:
    return "| " + " | ".join(str(c) for c in cells) + " |"
