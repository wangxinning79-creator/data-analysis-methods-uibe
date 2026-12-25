# -*- coding: utf-8 -*-
"""13 基础模型特征：DINOv2 / CLIP 的冻结特征 + 线性探测，以及 CLIP 零样本评估。

做法
----
1. 把 32×32 图双三次放大到 224，按各模型 processor 的均值方差归一化；
2. DINOv2：取 CLS token 作为图像特征（384/768 维），5 折 × 5 次重复交叉验证训练
   逻辑回归（类别平衡），C 网格搜索；
3. CLIP：取 image_embeds（512 维）做同样的线性探测；
4. CLIP 零样本：用「a photo of a {class}」等提示词模板集合生成文本特征，
   与图像特征算余弦相似度后 softmax，直接在 378 张训练图上评估（不需要任何训练）。

输出
----
results/features/found_{model}.npz      训练/测试特征
results/oof/found_{model}.npy           OOF 概率（5 次重复）
results/test_proba/found_{model}.npy    测试集概率
results/metrics/found_{model}.json      指标
results/metrics/found_zeroshot.json     CLIP 零样本在训练集上的成绩

用法：python -u code/13_foundation.py [dinov2-small|dinov2-base|clip-vit-b32 ...]
"""
from __future__ import annotations

import os
import sys
import time
import warnings

import numpy as np
import pandas as pd
import torch
from PIL import Image

import common as C

warnings.filterwarnings("ignore")
torch.set_num_threads(10)

CACHE = os.path.join(os.path.expanduser("~"), ".cache", "foundation")
SIZE = 224
MODELS = {
    "dinov2-small": dict(kind="dinov2", path=os.path.join(CACHE, "dinov2-small")),
    "dinov2-base": dict(kind="dinov2", path=os.path.join(CACHE, "dinov2-base")),
    "clip-vit-b32": dict(kind="clip", path=os.path.join(CACHE, "clip-vit-b32")),
    "clip-vit-b16": dict(kind="clip", path=os.path.join(CACHE, "clip-vit-b16")),
}
C_GRID = (0.003, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0)

# CLIP 零样本的提示词模板（集成后取平均）
PROMPTS = [
    "a photo of a {c}",
    "a blurry photo of a {c}",
    "a low resolution photo of a {c}",
    "a photo of a small {c}",
    "a picture of a {c}",
    "a cropped photo of a {c}",
    "a photo of the {c}",
    "a close-up photo of a {c}",
]


def load_images_224():
    train, sub, _ = C.load_meta()
    X = C.load_images("train", train.image_id.values)
    Xt = C.load_images("test", sub.image_id.values)
    return X, Xt, train.label.values, train, sub


def build_transform(processor):
    def tf(pil):
        return processor(images=pil, return_tensors="pt")["pixel_values"][0]
    return tf


@torch.no_grad()
def extract(kind, model, processor, X, bs=32):
    tf = build_transform(processor)
    feats = []
    for i in range(0, len(X), bs):
        batch = [Image.fromarray(x) for x in X[i:i + bs]]
        x = torch.stack([tf(im) for im in batch])
        if kind == "dinov2":
            out = model(pixel_values=x)
            f = out.last_hidden_state[:, 0]          # CLS token
        else:
            # 兼容 transformers 各版本：显式走 vision tower + 投影
            vis = model.vision_model(pixel_values=x)
            pooled = getattr(vis, "pooler_output", None)
            if pooled is None:
                pooled = vis.last_hidden_state[:, 0]
            f = model.visual_projection(pooled)
        if not hasattr(f, "norm"):
            raise RuntimeError(f"unexpected feature type: {type(f)}")
        f = f / f.norm(dim=-1, keepdim=True)
        feats.append(f.cpu().numpy())
    return np.concatenate(feats, 0).astype(np.float32)


def probe_cv(F, y, folds, Cvals=C_GRID):
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    n_repeats = max(r for _, _, r, _ in folds) + 1
    out = {c: np.zeros((n_repeats, len(y), C.N_CLASS), dtype=np.float32) for c in Cvals}
    for tr, va, r, k in folds:
        for c in Cvals:
            clf = LogisticRegression(C=c, max_iter=3000, class_weight="balanced",
                                     random_state=C.SEED)
            sc = StandardScaler().fit(F[tr])
            clf.fit(sc.transform(F[tr]), y[tr])
            out[c][r, va] = clf.predict_proba(sc.transform(F[va]))
    return out


def main():
    which = sys.argv[1:] or ["dinov2-small"]
    device = torch.device("cpu")
    train, sub, classes = C.load_meta()
    X, Xt, y = load_images_224()[:3]
    folds = C.make_folds(y, 5, 5, C.SEED)

    from transformers import AutoImageProcessor, AutoModel, CLIPModel, CLIPProcessor

    for name in which:
        cfg = MODELS[name]
        print("=" * 72, flush=True)
        print(f"[{name}] 加载模型 ...", flush=True)
        t0 = time.time()
        if cfg["kind"] == "dinov2":
            processor = AutoImageProcessor.from_pretrained(cfg["path"], local_files_only=True)
            model = AutoModel.from_pretrained(cfg["path"], local_files_only=True).to(device).eval()
        else:
            processor = CLIPProcessor.from_pretrained(cfg["path"], local_files_only=True)
            model = CLIPModel.from_pretrained(cfg["path"], local_files_only=True).to(device).eval()
        print(f"  加载完成 {time.time()-t0:.0f}s", flush=True)

        t0 = time.time()
        Ftr = extract(cfg["kind"], model, processor, X)
        Fte = extract(cfg["kind"], model, processor, Xt)
        print(f"  特征 {Ftr.shape}/{Fte.shape}，耗时 {time.time()-t0:.0f}s", flush=True)
        np.savez(C.RES / "features" / f"found_{name}.npz", train=Ftr, test=Fte)

        grid = probe_cv(Ftr, y, folds)
        rows, best = [], None
        for c, oof in grid.items():
            sc = C.repeated_cv_score(y, oof, 5, 5)
            bundle = C.metrics_bundle(y, oof.mean(0).argmax(1))
            rows.append(dict(C=c, macro_f1=sc["mean"], std=sc["std"],
                             acc=bundle["accuracy"]))
            if best is None or sc["mean"] > best[0]:
                best = (sc["mean"], c, oof)
            print(f"  C={c:<6} Macro-F1 {sc['mean']:.4f} ± {sc['std']:.4f}  准确率 {bundle['accuracy']:.4f}",
                  flush=True)
        sc, bc, oof = best
        C.save_oof(f"found_{name}", oof)
        # 用最优 C 在全量训练集上重训，预测测试集
        from sklearn.linear_model import LogisticRegression
        from sklearn.preprocessing import StandardScaler
        scaler = StandardScaler().fit(Ftr)
        clf = LogisticRegression(C=bc, max_iter=3000, class_weight="balanced",
                                 random_state=C.SEED).fit(scaler.transform(Ftr), y)
        p_test = clf.predict_proba(scaler.transform(Fte))
        np.save(C.RES / "test_proba" / f"found_{name}.npy", p_test.astype(np.float32))
        bundle = C.metrics_bundle(y, oof.mean(0).argmax(1))
        C.dump_json(dict(model=name, dim=int(Ftr.shape[1]), best_C=float(bc),
                         macro_f1=sc, std=float(pd.DataFrame(rows).sort_values('macro_f1').iloc[-1]["std"]),
                         bundle=bundle, grid=rows), C.MET / f"found_{name}.json")
        print(f"  [{name}] 最优 C={bc} → Macro-F1 {sc:.4f}", flush=True)

        # ---------------- CLIP 零样本 ----------------
        if cfg["kind"] == "clip":
            print("  CLIP 零样本评估（训练集 378 张）...", flush=True)
            txt = []
            with torch.no_grad():
                for cname in C.CLASS_EN:
                    texts = [p.format(c=cname) for p in PROMPTS]
                    inputs = processor(text=texts, return_tensors="pt", padding=True)
                    txt_out = model.text_model(input_ids=inputs["input_ids"],
                                               attention_mask=inputs["attention_mask"])
                    pooled = getattr(txt_out, "pooler_output", None)
                    if pooled is None:
                        pooled = txt_out.last_hidden_state[:, 0]
                    emb = model.text_projection(pooled)
                    emb = emb / emb.norm(dim=-1, keepdim=True)
                    emb = emb.mean(0)
                    txt.append(emb.cpu().numpy())
            T = np.stack(txt)
            T = T / np.linalg.norm(T, axis=1, keepdims=True)
            logits = Ftr @ T.T * 100.0
            prob = np.exp(logits - logits.max(1, keepdims=True))
            prob /= prob.sum(1, keepdims=True)
            zs = C.metrics_bundle(y, prob.argmax(1))
            p_test_zs = (Fte @ T.T)
            p_test_zs = np.exp(p_test_zs - p_test_zs.max(1, keepdims=True))
            p_test_zs /= p_test_zs.sum(1, keepdims=True)
            np.save(C.RES / "test_proba" / "found_clip_zeroshot.npy", p_test_zs.astype(np.float32))
            C.dump_json(dict(macro_f1=zs["macro_f1"], accuracy=zs["accuracy"],
                             per_class_f1=zs["per_class_f1"], bundle=zs),
                        C.MET / "found_zeroshot.json")
            print(f"  CLIP 零样本：Macro-F1 {zs['macro_f1']:.4f}  准确率 {zs['accuracy']:.4f}", flush=True)
            print("    per-class F1:", [round(v, 3) for v in zs["per_class_f1"]], flush=True)
        del model
    print("done", flush=True)


if __name__ == "__main__":
    main()
