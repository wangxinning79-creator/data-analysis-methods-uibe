# -*- coding: utf-8 -*-
"""torch 相关的小工具：随机种子、数据集、增广、特征抽取、训练循环。"""
from __future__ import annotations

import random

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset


def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


class ArrayDataset(Dataset):
    """(N,32,32,3) uint8 图像 + 可选标签，返回 transform 之后的 tensor。"""

    def __init__(self, X: np.ndarray, y=None, transform=None):
        self.X = X
        self.y = y
        self.transform = transform

    def __len__(self):
        return len(self.X)

    def __getitem__(self, i):
        from PIL import Image
        img = Image.fromarray(self.X[i])
        if self.transform is not None:
            img = self.transform(img)
        if self.y is None:
            return img
        return img, int(self.y[i])


def build_transforms(size: int = 32, train: bool = True, aug: str = "strong"):
    """返回 torchvision v2 变换。size=32 时保持 CIFAR 原生分辨率。"""
    from torchvision.transforms import v2

    mean = (0.4914, 0.4822, 0.4465)
    std = (0.2470, 0.2435, 0.2616)
    ops = []
    if train:
        if aug == "strong":
            ops += [v2.RandomCrop(32, padding=4, padding_mode="reflect"),
                    v2.RandomHorizontalFlip(p=0.5),
                    v2.ColorJitter(brightness=0.25, contrast=0.25, saturation=0.25, hue=0.03)]
        elif aug == "weak":
            ops += [v2.RandomCrop(32, padding=4, padding_mode="reflect"),
                    v2.RandomHorizontalFlip(p=0.5)]
    if size != 32:
        ops.append(v2.Resize(size, antialias=True))
    ops += [v2.ToImage(), v2.ToDtype(torch.float32, scale=True),
            v2.Normalize(mean, std)]
    if train and aug == "strong":
        ops.append(v2.RandomErasing(p=0.25, scale=(0.02, 0.12), value="random"))
    return v2.Compose(ops)


def make_loader(X, y=None, transform=None, batch_size=64, shuffle=False, num_workers=0):
    ds = ArrayDataset(X, y, transform)
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, num_workers=num_workers,
                      drop_last=False, pin_memory=False)


@torch.no_grad()
def extract_features(model: nn.Module, loader, device, hflip: bool = False):
    """抽取 avgpool 之后的特征；hflip=True 时对原图与水平翻转图取平均。"""
    model.eval()
    feats, labels = [], []
    for batch in loader:
        if isinstance(batch, (list, tuple)):
            x, y = batch
            labels.append(y.numpy())
        else:
            x = batch
        x = x.to(device)
        f = model(x)
        if hflip:
            f = f + model(torch.flip(x, dims=[3]))
            f = f / 2.0
        feats.append(f.cpu().numpy())
    F = np.concatenate(feats, 0)
    if labels:
        return F, np.concatenate(labels, 0)
    return F


@torch.no_grad()
def predict_proba(model: nn.Module, loader, device, tta: bool = True):
    """softmax 概率；tta=True 时对原图与水平翻转图取平均。"""
    model.eval()
    ps = []
    for batch in loader:
        x = batch[0] if isinstance(batch, (list, tuple)) else batch
        x = x.to(device)
        p = torch.softmax(model(x), dim=1)
        if tta:
            p = p + torch.softmax(model(torch.flip(x, dims=[3])), dim=1)
            p = p / 2.0
        ps.append(p.cpu().numpy())
    return np.concatenate(ps, 0)


def soft_ce(logits, target, weight=None, smoothing=0.0):
    """带类别权重与标签平滑的交叉熵。"""
    logp = torch.log_softmax(logits, dim=1)
    nll = -(logp * target).sum(1)
    if weight is not None:
        w = (target * weight).sum(1)
        nll = nll * w
    return nll.mean()


def onehot(y, n=10, smoothing=0.0):
    t = torch.zeros(len(y), n, device=y.device)
    t.scatter_(1, y.view(-1, 1), 1.0)
    if smoothing > 0:
        t = t * (1 - smoothing) + smoothing / n
    return t


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
