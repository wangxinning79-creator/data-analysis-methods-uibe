"""Titanic 实验二：数据清洗与特征工程公共模块。

所有清洗规则、缺失填补统计量、标准化参数都只在本文件中定义一次，
训练集拟合、测试集套用，保证两个脚本（KNN / ANN）看到的是同一份特征矩阵。
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
FIGS = RESULTS / "figures"
RESULTS.mkdir(exist_ok=True)
FIGS.mkdir(exist_ok=True)

SEED = 42

TRAIN_PATH = ROOT / "titanic_student_train_polluted.csv"
TEST_PATH = ROOT / "titanic_student_test_polluted.csv"
GT_PATH = ROOT / "titanic_teacher_test_ground_truth.csv"

# ---------------------------------------------------------------------------
# 1. 污染审计：先逐列清点"脏值"，再把它们转成 NaN
# ---------------------------------------------------------------------------

PCLASS_WORDS = {"first": 1, "second": 2, "third": 3, "1": 1, "2": 2, "3": 3}
SEX_WORDS = {
    "male": "male", "m": "male", "man": "male",
    "female": "female", "f": "female", "woman": "female",
}
EMBARKED_WORDS = {
    "s": "S", "southampton": "S",
    "c": "C", "cherbourg": "C",
    "q": "Q", "queenstown": "Q",
}
DECK_LETTERS = list("ABCDEFGT")
AGE_RANGE = (0.0, 100.0)
FARE_RANGE = (0.0, 600.0)
SIBS_PARCH_LIMITS = {"SibSp": (0, 8), "Parch": (0, 6)}


def _norm(s: pd.Series) -> pd.Series:
    """统一去空格、转小写，便于合并 'Male' / ' male' / 'MALE' 这类写法。"""
    return s.astype("string").str.strip().str.lower()


def parse_pclass(s: pd.Series) -> pd.Series:
    v = _norm(s).map(PCLASS_WORDS)
    return pd.to_numeric(v, errors="coerce").astype("float64")


def parse_sex(s: pd.Series) -> pd.Series:
    return _norm(s).map(SEX_WORDS).astype("string")


def parse_embarked(s: pd.Series) -> pd.Series:
    return _norm(s).map(EMBARKED_WORDS).astype("string")


def parse_deck(s: pd.Series) -> pd.Series:
    """Cabin 形如 'C23 C25 C27'，取第一个舱室的首字母作为甲板层。"""
    v = _norm(s)
    v = v.where(~v.isin(["unknown", "nan", ""]), pd.NA)
    deck = v.str[0].str.upper()
    return deck.where(deck.isin(DECK_LETTERS), pd.NA).astype("string")


def audit_raw(df: pd.DataFrame) -> dict:
    """统计清洗前每列的缺失数、非法取值及其出现次数。"""
    info = {}
    for col in df.columns:
        s = df[col]
        rec = {"missing": int(s.isna().sum()), "invalid": {}, "raw_unique": int(s.nunique(dropna=True))}
        if col == "Pclass":
            rec["invalid"] = s[parse_pclass(s).isna() & s.notna()].value_counts().to_dict()
        elif col == "Sex":
            rec["invalid"] = s[parse_sex(s).isna() & s.notna()].value_counts().to_dict()
        elif col == "Embarked":
            rec["invalid"] = s[parse_embarked(s).isna() & s.notna()].value_counts().to_dict()
        elif col == "Cabin":
            rec["invalid"] = {}
        elif col in ("Age", "Fare"):
            num = pd.to_numeric(s, errors="coerce")
            lo, hi = AGE_RANGE if col == "Age" else FARE_RANGE
            bad = num[(num < lo) | (num > hi)]
            rec["invalid"] = {str(k): int(v) for k, v in bad.value_counts().items()}
        elif col in SIBS_PARCH_LIMITS:
            lo, hi = SIBS_PARCH_LIMITS[col]
            bad = s[(s < lo) | (s > hi)]
            rec["invalid"] = {str(k): int(v) for k, v in bad.value_counts().items()}
        info[col] = rec
    return info


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """把非法取值统一置为 NaN；缺失填补交给 impute()（需要训练集统计量）。"""
    out = pd.DataFrame(index=df.index)
    if "Survived" in df.columns:
        out["Survived"] = pd.to_numeric(df["Survived"]).astype("int64")
    out["Pclass"] = parse_pclass(df["Pclass"])
    out["Sex"] = parse_sex(df["Sex"])
    out["Age"] = pd.to_numeric(df["Age"], errors="coerce").where(
        lambda s: s.between(*AGE_RANGE), np.nan
    )
    out["SibSp"] = pd.to_numeric(df["SibSp"], errors="coerce").where(
        lambda s: s.between(*SIBS_PARCH_LIMITS["SibSp"]), np.nan
    )
    out["Parch"] = pd.to_numeric(df["Parch"], errors="coerce").where(
        lambda s: s.between(*SIBS_PARCH_LIMITS["Parch"]), np.nan
    )
    out["Fare"] = pd.to_numeric(df["Fare"], errors="coerce").where(
        lambda s: s.between(*FARE_RANGE), np.nan
    )
    out["Deck"] = parse_deck(df["Cabin"])
    out["Embarked"] = parse_embarked(df["Embarked"])
    return out


def fit_imputer(cleaned_train: pd.DataFrame) -> dict:
    """用训练集的中位数/众数拟合填补器（测试集只套用，不看测试标签）。"""
    age_by = cleaned_train.groupby(["Pclass", "Sex"], dropna=True)["Age"].median()
    fare_by = cleaned_train.groupby("Pclass", dropna=True)["Fare"].median()
    return {
        "age_by_group": {f"{int(k[0])}|{k[1]}": float(v) for k, v in age_by.items() if pd.notna(v)},
        "age_global": float(cleaned_train["Age"].median()),
        "fare_by_class": {str(int(k)): float(v) for k, v in fare_by.items() if pd.notna(v)},
        "fare_global": float(cleaned_train["Fare"].median()),
        "pclass_mode": float(cleaned_train["Pclass"].mode().iloc[0]),
        "embarked_mode": str(cleaned_train["Embarked"].mode().iloc[0]),
        "sibsp_median": float(cleaned_train["SibSp"].median()),
        "parch_median": float(cleaned_train["Parch"].median()),
    }


def impute(cleaned: pd.DataFrame, imp: dict) -> pd.DataFrame:
    out = cleaned.copy()
    # Pclass 非法值极少（训练 2 个、测试 5 个），直接补众数 3
    out["Pclass"] = out["Pclass"].fillna(imp["pclass_mode"])
    out["Embarked"] = out["Embarked"].fillna(imp["embarked_mode"])
    out["SibSp"] = out["SibSp"].fillna(imp["sibsp_median"])
    out["Parch"] = out["Parch"].fillna(imp["parch_median"])

    # Age 缺失约 22%：按 (Pclass, Sex) 分组中位数填补；组内缺失则回退全局中位数
    key = out["Pclass"].astype(int).astype(str) + "|" + out["Sex"].astype(str)
    age_fill = key.map(imp["age_by_group"]).fillna(imp["age_global"])
    out["Age"] = out["Age"].fillna(age_fill)

    # Fare 缺失极少，按 Pclass 中位数填补
    fare_fill = out["Pclass"].astype(int).astype(str).map(imp["fare_by_class"]).fillna(imp["fare_global"])
    out["Fare"] = out["Fare"].fillna(fare_fill)
    return out


# ---------------------------------------------------------------------------
# 2. 特征工程
# ---------------------------------------------------------------------------

DECK_CATEGORIES = list("ABCDEFGT")  # 缺失（无舱位记录）作为基准类 U，不单独建列
NUMERIC_STD = ["Pclass", "Age", "SibSp", "Parch", "FamilySize", "FareLog"]

VARIANTS = {
    "V1_core": ["Pclass", "Sex_male", "Age", "FareLog", "Emb_Q", "Emb_S"],
    "V2_family": ["Pclass", "Sex_male", "Age", "FareLog", "Emb_Q", "Emb_S",
                  "FamilySize", "IsAlone"],
    "V3_deck": ["Pclass", "Sex_male", "Age", "FareLog", "Emb_Q", "Emb_S",
                "FamilySize", "IsAlone"] + [f"Deck_{d}" for d in DECK_CATEGORIES],
    "V4_raw_counts": ["Pclass", "Sex_male", "Age", "FareLog", "Emb_Q", "Emb_S",
                      "FamilySize", "IsAlone", "SibSp", "Parch"]
              + [f"Deck_{d}" for d in DECK_CATEGORIES],
}


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """在已完成填补的数据上构造特征（未标准化）。"""
    fam = df["SibSp"] + df["Parch"] + 1.0
    feat = pd.DataFrame(index=df.index)
    feat["Pclass"] = df["Pclass"].astype(float)          # 1/2/3，有序，按数值处理
    feat["Sex_male"] = (df["Sex"] == "male").astype(float)
    feat["Age"] = df["Age"].astype(float)
    feat["SibSp"] = df["SibSp"].astype(float)
    feat["Parch"] = df["Parch"].astype(float)
    feat["FamilySize"] = fam
    feat["IsAlone"] = (fam == 1).astype(float)
    feat["FareLog"] = np.log1p(df["Fare"].astype(float))
    feat["Emb_Q"] = (df["Embarked"] == "Q").astype(float)
    feat["Emb_S"] = (df["Embarked"] == "S").astype(float)
    # Deck 含 pd.NA：直接比较会得到 NA（而不是 False），必须先 fillna 成 "U"
    deck = df["Deck"].fillna("U")
    for d in DECK_CATEGORIES:
        feat[f"Deck_{d}"] = deck.eq(d).astype(float)
    return feat


class Standardizer:
    """只对连续变量做 z-score，0/1 哑变量保持原样（否则距离尺度被破坏）。"""

    def __init__(self, columns=NUMERIC_STD):
        self.columns = columns
        self.mean_ = None
        self.std_ = None

    def fit(self, feat: pd.DataFrame) -> "Standardizer":
        self.mean_ = feat[self.columns].mean()
        self.std_ = feat[self.columns].std(ddof=0).replace(0, 1.0)
        return self

    def transform(self, feat: pd.DataFrame) -> pd.DataFrame:
        out = feat.copy()
        for c in self.columns:
            out[c] = (out[c] - self.mean_[c]) / self.std_[c]
        return out

    def to_dict(self) -> dict:
        return {"mean": self.mean_.to_dict(), "std": self.std_.to_dict()}


def make_matrices(variant: str = "V3_deck", verbose: bool = False):
    """一次性产出：清洗后的表、填充器、标准化器、训练/测试特征矩阵与标签。"""
    raw_train = pd.read_csv(TRAIN_PATH)
    raw_test = pd.read_csv(TEST_PATH)
    gt = pd.read_csv(GT_PATH)

    cleaned_train = clean(raw_train)
    cleaned_test = clean(raw_test)
    imp = fit_imputer(cleaned_train)
    train_filled = impute(cleaned_train, imp)
    test_filled = impute(cleaned_test, imp)

    feat_train = build_features(train_filled)
    feat_test = build_features(test_filled)

    scaler = Standardizer().fit(feat_train)
    Xtr = scaler.transform(feat_train)
    Xte = scaler.transform(feat_test)

    cols = VARIANTS[variant]
    X_train = Xtr[cols].to_numpy(dtype=np.float64)
    X_test = Xte[cols].to_numpy(dtype=np.float64)
    assert np.isfinite(X_train).all() and np.isfinite(X_test).all(), "特征矩阵出现 NaN/Inf，检查特征构造"
    y_train = train_filled["Survived"].to_numpy(dtype=np.int64)
    y_test = gt["Survived"].to_numpy(dtype=np.int64)

    if verbose:
        print(f"[{variant}] 特征 {len(cols)} 维: {cols}")
        print("X_train", X_train.shape, "X_test", X_test.shape)
        print("正类比例 train=%.4f test=%.4f" % (y_train.mean(), y_test.mean()))

    return {
        "raw_train": raw_train, "raw_test": raw_test,
        "cleaned_train": cleaned_train, "cleaned_test": cleaned_test,
        "train": train_filled, "test": test_filled,
        "imp": imp, "scaler": scaler,
        "X_train": X_train, "X_test": X_test,
        "y_train": y_train, "y_test": y_test,
        "cols": cols, "variant": variant,
    }


# ---------------------------------------------------------------------------
# 3. 指标工具（不依赖 sklearn）
# ---------------------------------------------------------------------------

def confusion(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    cm = np.zeros((2, 2), dtype=int)
    for t, p in zip(y_true, y_pred):
        cm[int(t), int(p)] += 1
    return cm


def metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    cm = confusion(y_true, y_pred)
    tn, fp, fn, tp = cm[0, 0], cm[0, 1], cm[1, 0], cm[1, 1]
    acc = (tp + tn) / cm.sum()
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
    return {"accuracy": acc, "precision": prec, "recall": rec, "f1": f1,
            "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)}


def auc_score(y_true: np.ndarray, score: np.ndarray) -> float:
    """Mann-Whitney 形式的 AUC（含并列秩处理），不依赖 sklearn/scipy。"""
    y_true = np.asarray(y_true).astype(int)
    score = np.asarray(score, dtype=float)
    n = len(score)
    order = np.argsort(score, kind="mergesort")
    ranks = np.empty(n, dtype=float)
    s = score[order]
    i = 0
    while i < n:
        j = i
        while j + 1 < n and s[j + 1] == s[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2.0 + 1.0
        i = j + 1
    n1 = int(y_true.sum())
    n0 = n - n1
    if n1 == 0 or n0 == 0:
        return float("nan")
    return float((ranks[y_true == 1].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))


def stratified_folds(y: np.ndarray, n_splits: int = 5, seed: int = SEED) -> list[np.ndarray]:
    """分层 k 折：每个类别内部打乱后等分，保证各折正类比例接近。"""
    rng = np.random.default_rng(seed)
    folds = [[] for _ in range(n_splits)]
    for cls in np.unique(y):
        idx = np.where(y == cls)[0]
        rng.shuffle(idx)
        for j, chunk in enumerate(np.array_split(idx, n_splits)):
            folds[j].extend(chunk.tolist())
    return [np.array(sorted(f), dtype=int) for f in folds]


def dump_meta(path: Path, extra: dict | None = None) -> dict:
    import platform
    import sys

    meta = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "seed": SEED,
    }
    try:
        import matplotlib
        meta["matplotlib"] = matplotlib.__version__
    except Exception:
        pass
    if extra:
        meta.update(extra)
    path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    return meta
