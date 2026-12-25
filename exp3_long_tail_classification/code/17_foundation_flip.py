# -*- coding: utf-8 -*-
"""17 基础模型特征的翻转 TTA：原图与水平翻转图特征取平均，再重跑线性探测。"""
from __future__ import annotations

import os
import sys
import time
import warnings

import numpy as np
import torch
from PIL import Image

import common as C

warnings.filterwarnings("ignore")
torch.set_num_threads(10)

CACHE = os.path.join(os.path.expanduser("~"), ".cache", "foundation")
MODELS = {
    "dinov2-small": ("dinov2", os.path.join(CACHE, "dinov2-small")),
    "dinov2-base": ("dinov2", os.path.join(CACHE, "dinov2-base")),
    "clip-vit-b32": ("clip", os.path.join(CACHE, "clip-vit-b32")),
    "clip-vit-b16": ("clip", os.path.join(CACHE, "clip-vit-b16")),
}
C_GRID = (0.1, 0.3, 1.0, 3.0)


@torch.no_grad()
def extract_flip(kind, model, processor, X, bs=32):
    feats = []
    for i in range(0, len(X), bs):
        batch = [Image.fromarray(x[:, ::-1].copy()) for x in X[i:i + bs]]
        x = torch.stack([processor(images=im, return_tensors="pt")["pixel_values"][0]
                         for im in batch])
        if kind == "dinov2":
            f = model(pixel_values=x).last_hidden_state[:, 0]
        else:
            vis = model.vision_model(pixel_values=x)
            pooled = getattr(vis, "pooler_output", None)
            if pooled is None:
                pooled = vis.last_hidden_state[:, 0]
            f = model.visual_projection(pooled)
        f = f / f.norm(dim=-1, keepdim=True)
        feats.append(f.cpu().numpy())
    return np.concatenate(feats, 0).astype(np.float32)


def main():
    which = sys.argv[1:] or list(MODELS)
    train, sub, _ = C.load_meta()
    y = train.label.values
    folds = C.make_folds(y, 5, 5, C.SEED)
    X = C.load_images("train", train.image_id.values)
    Xt = C.load_images("test", sub.image_id.values)

    from transformers import AutoImageProcessor, AutoModel, CLIPProcessor, CLIPModel

    for name in which:
        kind, path = MODELS[name]
        print("=" * 60, flush=True)
        if kind == "dinov2":
            processor = AutoImageProcessor.from_pretrained(path, local_files_only=True)
            model = AutoModel.from_pretrained(path, local_files_only=True).eval()
        else:
            processor = CLIPProcessor.from_pretrained(path, local_files_only=True)
            model = CLIPModel.from_pretrained(path, local_files_only=True).eval()

        d = np.load(C.RES / "features" / f"found_{name}.npz")
        t0 = time.time()
        Ftr_f = extract_flip(kind, model, processor, X)
        Fte_f = extract_flip(kind, model, processor, Xt)
        Ftr = (d["train"] + Ftr_f) / 2
        Fte = (d["test"] + Fte_f) / 2
        Ftr /= np.linalg.norm(Ftr, axis=1, keepdims=True)
        Fte /= np.linalg.norm(Fte, axis=1, keepdims=True)
        print(f"  {name} 翻转特征 {time.time()-t0:.0f}s", flush=True)
        np.savez(C.RES / "features" / f"found_{name}_flip.npz", train=Ftr, test=Fte)

        from sklearn.linear_model import LogisticRegression
        from sklearn.preprocessing import StandardScaler
        best = None
        for c in C_GRID:
            oof = np.zeros((5, len(y), C.N_CLASS), dtype=np.float32)
            for tr, va, r, k in folds:
                sc = StandardScaler().fit(Ftr[tr])
                clf = LogisticRegression(C=c, max_iter=4000, class_weight="balanced",
                                         random_state=C.SEED).fit(sc.transform(Ftr[tr]), y[tr])
                oof[r, va] = clf.predict_proba(sc.transform(Ftr[va]))
            s = C.repeated_cv_score(y, oof, 5, 5)
            if best is None or s["mean"] > best[0]:
                best = (s["mean"], s["std"], c, oof)
        m, sd, bc, oof = best
        C.save_oof(f"found_{name}_flip", oof)
        sc = StandardScaler().fit(Ftr)
        clf = LogisticRegression(C=bc, max_iter=4000, class_weight="balanced",
                                 random_state=C.SEED).fit(sc.transform(Ftr), y)
        np.save(C.RES / "test_proba" / f"found_{name}_flip.npy",
                clf.predict_proba(sc.transform(Fte)).astype(np.float32))
        print(f"  {name} 翻转 TTA：Macro-F1 {m:.4f} ± {sd:.4f} (C={bc})", flush=True)
        del model
    print("done", flush=True)


if __name__ == "__main__":
    main()
