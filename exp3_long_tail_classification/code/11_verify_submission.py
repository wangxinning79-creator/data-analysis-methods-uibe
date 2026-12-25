# -*- coding: utf-8 -*-
"""校验 submission.csv 是否符合比赛提交要求。

检查项：
1. 表头严格为 image_id,label；
2. 行数 378，image_id 与 sample_submission.csv 完全一致（顺序也一致）；
3. label 全部为 0–9 的整数，无缺失；
4. 与训练集 image_id 无交集（防止误把训练集当测试集提交）。

用法：python code/11_verify_submission.py
"""
from __future__ import annotations

import sys

import pandas as pd

import common as C


def main(path=None):
    path = path or (C.RES / "submission.csv")
    train, sub, classes = C.load_meta()
    ok = True

    with open(path, "rb") as f:
        header = f.readline().decode("utf-8-sig").strip()
    print(f"文件：{path}")
    print(f"表头：{header!r}")
    if header != "image_id,label":
        print("  ✗ 表头不符合要求")
        ok = False

    df = pd.read_csv(path, encoding="utf-8-sig")
    print(f"行数：{len(df)}（期望 {len(sub)}）")
    if len(df) != len(sub):
        ok = False
    if list(df.columns) != ["image_id", "label"]:
        print("  ✗ 列名不符合要求")
        ok = False
    same_order = list(df.image_id) == list(sub.image_id)
    same_set = set(df.image_id) == set(sub.image_id)
    print(f"image_id 与模板集合一致：{same_set}；顺序一致：{same_order}；重复：{df.image_id.duplicated().sum()}")
    if not (same_set and same_order):
        ok = False
    bad = df[~df.label.isin(range(10))]
    print(f"非法标签数：{len(bad)}；缺失值：{df.label.isna().sum()}")
    if len(bad) or df.label.isna().any():
        ok = False
    overlap = set(df.image_id) & set(train.image_id)
    print(f"与训练集 ID 的交集：{len(overlap)}")
    if overlap:
        ok = False

    print("\n预测分布：")
    dist = df.label.value_counts().sort_index()
    for c in range(10):
        print(f"  {c} {C.CLASS_CN[c]:<3s} {int(dist.get(c, 0)):>3d}  "
              f"(训练集 {int((train.label == c).sum()):>3d})")

    print("\n结论：" + ("✅ 提交文件格式正确，可以提交" if ok else "❌ 存在问题，请检查"))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1] if len(sys.argv) > 1 else None))
