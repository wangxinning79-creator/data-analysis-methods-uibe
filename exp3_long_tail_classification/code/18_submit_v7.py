# -*- coding: utf-8 -*-
"""18 用基础模型集成生成新的提交文件（V7）。

方案：CLIP-ViT-B/32（翻转 TTA）+ DINOv2-base（翻转 TTA）+ DINOv2-small（原图）三者概率等权平均。
5 折 × 5 次重复 OOF Macro-F1 = 0.6920 ± 0.0259。

输出：
  submission_v7.csv        新提交（保留旧版为 submission_v1_0.51.csv）
  submission.csv           覆盖为最新版
  results/metrics/v7_foundation.json
"""
from __future__ import annotations

import shutil
import warnings

import numpy as np
import pandas as pd

import common as C

warnings.filterwarnings("ignore")

KEYS = ["found_clip-vit-b32_flip", "found_dinov2-base_flip", "found_dinov2-small"]


def main():
    train, sub, _ = C.load_meta()
    y = train.label.values

    oof = np.mean([np.load(C.OOF / f"{k}.npy") for k in KEYS], axis=0)
    sc = C.repeated_cv_score(y, oof, 5, 5)
    bundle = C.metrics_bundle(y, oof.mean(0).argmax(1))

    test = np.mean([np.load(C.RES / "test_proba" / f"{k}.npy") for k in KEYS], axis=0)
    pred = test.argmax(1)

    # 备份旧提交
    old = C.ROOT / "submission.csv"
    if old.exists() and not (C.ROOT / "submission_v1_0.51.csv").exists():
        shutil.copyfile(old, C.ROOT / "submission_v1_0.51.csv")

    out = pd.DataFrame({"image_id": sub.image_id.values, "label": pred.astype(int)})
    out.to_csv(C.ROOT / "submission_v7.csv", index=False)
    out.to_csv(C.ROOT / "submission.csv", index=False)
    out.to_csv(C.RES / "submission.csv", index=False)

    print(f"V7 基础模型集成：OOF Macro-F1 {sc['mean']:.4f} ± {sc['std']:.4f}，"
          f"准确率 {bundle['accuracy']:.4f}")
    print("逐类 F1：", [round(v, 3) for v in bundle["per_class_f1"]])
    print("测试集预测分布：", np.bincount(pred, minlength=10).tolist())
    print("训练集分布    ：", np.bincount(y, minlength=10).tolist())
    print("已写出 submission.csv 与 submission_v7.csv")

    C.dump_json(dict(version="V7", models=KEYS, macro_f1=sc["mean"], std=sc["std"],
                     bundle=bundle, test_distribution=np.bincount(pred, minlength=10).tolist(),
                     train_distribution=np.bincount(y, minlength=10).tolist()),
                C.MET / "v7_foundation.json")


if __name__ == "__main__":
    main()
