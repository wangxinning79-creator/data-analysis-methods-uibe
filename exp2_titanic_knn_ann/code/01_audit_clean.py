"""01 数据审计与清洗：逐列清点污染 -> 定规则 -> 清洗填补 -> 输出对照表。

运行：python code/01_audit_clean.py
产物：results/audit_train.csv, audit_test.csv, cleaning_summary.csv,
      cleaned_train.csv, cleaned_test.csv, impute_stats.json
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

import pipeline as P


def column_profile(raw: pd.DataFrame, cleaned: pd.DataFrame) -> pd.DataFrame:
    """清洗前后逐列对照：缺失数、非法值个数、不同取值个数。"""
    rows = []
    for col in raw.columns:
        if col == "Survived":
            continue
        audit = P.audit_raw(raw[[col]])[col]
        n_bad = sum(audit["invalid"].values())
        raw_nunique = int(raw[col].nunique(dropna=True))
        if col == "Cabin":
            clean_nunique = int(cleaned["Deck"].nunique(dropna=True))
            clean_missing = int(cleaned["Deck"].isna().sum())
            note = f"缺失 {clean_missing} 行；甲板层 {clean_nunique} 类 + 缺失类 U"
        else:
            c = cleaned[col]
            clean_nunique = int(c.nunique(dropna=True))
            clean_missing = int(c.isna().sum())
            note = ""
        rows.append({
            "列名": col,
            "清洗前缺失": audit["missing"],
            "清洗前非法值": n_bad,
            "非法值明细": "；".join(f"{k}×{v}" for k, v in audit["invalid"].items()) or "-",
            "清洗前取值数": raw_nunique,
            "置NaN后缺失": clean_missing,
            "清洗后取值数": clean_nunique,
            "说明": note,
        })
    return pd.DataFrame(rows)


def main() -> None:
    raw_train = pd.read_csv(P.TRAIN_PATH)
    raw_test = pd.read_csv(P.TEST_PATH)
    gt = pd.read_csv(P.GT_PATH)

    print("=" * 78)
    print("原始数据：train %s  test %s  ground_truth %s" % (raw_train.shape, raw_test.shape, gt.shape))
    print("训练集正类比例 %.4f" % raw_train["Survived"].mean())
    assert len(raw_test) == len(gt), "测试集与标签行数不一致"

    prof_train = column_profile(raw_train, P.clean(raw_train))
    prof_test = column_profile(raw_test, P.clean(raw_test))
    prof_train.to_csv(P.RESULTS / "audit_train.csv", index=False, encoding="utf-8-sig")
    prof_test.to_csv(P.RESULTS / "audit_test.csv", index=False, encoding="utf-8-sig")

    for name, prof in [("TRAIN", prof_train), ("TEST", prof_test)]:
        print("\n" + "-" * 78)
        print(f"[{name}] 逐列污染审计")
        print(prof.to_string(index=False))

    # ---- 清洗 + 填补（训练集拟合统计量，测试集套用） ----
    cleaned_train = P.clean(raw_train)
    cleaned_test = P.clean(raw_test)
    imp = P.fit_imputer(cleaned_train)
    train = P.impute(cleaned_train, imp)
    test = P.impute(cleaned_test, imp)

    # Deck 的缺失是有意义的信号（无舱位记录 = U 类），不参与"补到无缺失"的断言
    def check(frame: pd.DataFrame) -> None:
        cols = [c for c in frame.columns if c != "Deck"]
        assert frame[cols].isna().sum().sum() == 0, f"仍有缺失:\n{frame[cols].isna().sum()}"

    check(train)
    check(test)

    # ---- 清洗前后总览 ----
    print("\n" + "=" * 78)
    print("清洗前后对照")
    print(f"行数        train {len(raw_train)} -> {len(train)}   test {len(raw_test)} -> {len(test)}")
    before = raw_train.isna().sum()
    name_map = {"Cabin": "Deck"}  # Cabin 清洗后变成甲板层 Deck
    summary = pd.DataFrame({
        "列名": before.index,
        "清洗前缺失": before.values,
        "仅置NaN后缺失": [int(cleaned_train[name_map.get(c, c)].isna().sum()) for c in before.index],
        "填补后缺失": [int(train[name_map.get(c, c)].isna().sum()) for c in before.index],
    })
    print(summary.to_string(index=False))
    summary.to_csv(P.RESULTS / "cleaning_summary.csv", index=False, encoding="utf-8-sig")

    # ---- 特征列表 ----
    cols = P.VARIANTS["V3_deck"]
    print("\n最终进入模型的特征（%d 维）：%s" % (len(cols), ", ".join(cols)))
    print("其中连续变量标准化：", ", ".join(P.NUMERIC_STD))

    train.to_csv(P.RESULTS / "cleaned_train.csv", index=False, encoding="utf-8-sig")
    test.to_csv(P.RESULTS / "cleaned_test.csv", index=False, encoding="utf-8-sig")
    (P.RESULTS / "impute_stats.json").write_text(
        json.dumps(imp, ensure_ascii=False, indent=2), encoding="utf-8")

    meta = P.dump_meta(P.RESULTS / "run_meta.json", {
        "train_rows": int(len(train)), "test_rows": int(len(test)),
        "n_features": len(cols), "features": cols,
        "train_pos_rate": float(train["Survived"].mean()),
        "test_pos_rate": float(gt["Survived"].mean()),
    })
    print("\n依赖版本：", meta)
    print("\n完成：结果已写入 results/")


if __name__ == "__main__":
    main()
