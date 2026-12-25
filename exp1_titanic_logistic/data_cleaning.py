# -*- coding: utf-8 -*-
"""
data_cleaning.py —— 泰坦尼克数据清洗与特征工程模块
====================================================
这是本次作业的核心模块（对应评分点 ②：数据清洗用了哪些技术）。

设计原则
--------
1. **先诊断，后动手**：所有阈值都来自 step0 系列脚本的诊断结果，不是拍脑袋定的。
2. **区分"缺失"与"错误"**：缺失(Missing)是没记录，错误(Invalid)是记录了不可能的值。
   处理方式不同——缺失靠"估计填补"，错误要先"作废再填补"。
3. **不做破坏性删除**：不轻易删行（样本本来就只有 445 个），
   而是把非法值置为 NaN 后用**分组统计量**填补，把信息损失降到最小。
4. **每一步都留痕**：记录被修改的单元格数量和位置，最后输出清洗报告，
   方便老师核查、也方便自己复现。

污染清单（由 step0 系列脚本诊断得出）
------------------------------------
| 列        | 污染表现                                                     |
|-----------|--------------------------------------------------------------|
| Pclass    | 'First'/'Third' 文字写法；越界编码 '0'/'4'                     |
| Sex       | 大小写混杂 male/Male/MALE；缩写 F/M；同义词 man/woman；首尾空格 |
| Age       | 缺失；不合理值 -5 / 150 / 999                                  |
| SibSp     | 越界值 20 / 99 / -1                                            |
| Parch     | 越界值 20 / 99 / -1                                            |
| Fare      | 缺失；哨兵值 -1 / -10 / 9999；0 值（合法但需注意）              |
| Cabin     | 大量缺失；占位符 'UNKNOWN'                                     |
| Embarked  | 大小写混杂；全称 Southampton/Cherbourg/Queenstown；越界码 'X'；缺失 |
"""
from __future__ import annotations

import numpy as np
import pandas as pd

# ============================================================================
# 一、常量：诊断阶段得到的"合法取值范围"与"写法映射表"
# ============================================================================

# --- Sex：把所有写法归一化到 male / female -------------------------------
# 依据：step0 诊断出 10 种写法；man/woman 是 sex 的同义说法。
SEX_MAP = {
    'male': 'male', 'm': 'male', 'man': 'male',
    'female': 'female', 'f': 'female', 'woman': 'female',
}

# --- Embarked：归一化到 S / C / Q ----------------------------------------
EMBARKED_MAP = {
    's': 'S', 'southampton': 'S',
    'c': 'C', 'cherbourg': 'C',
    'q': 'Q', 'queenstown': 'Q',
}
# 'X' 与 '' 不属于任何港口 -> 视为缺失（而不是硬塞一个港口）

# --- Pclass：文字写法 -> 数字 --------------------------------------------
PCLASS_MAP = {'first': 1, 'second': 2, 'third': 3,
              '1': 1, '2': 2, '3': 3}
PCLASS_VALID = {1, 2, 3}

# --- Age：合理区间 --------------------------------------------------------
# 依据：原始数据最小 0.42 岁（婴儿）、最大 80 岁。
# 出现 -5 / 150 / 999 显然不是真实年龄，属于人为注入的哨兵值。
AGE_MIN, AGE_MAX = 0.0, 90.0

# --- SibSp / Parch：合理区间 ---------------------------------------------
# 依据：原始数据 SibSp 最大 8、Parch 最大 6。出现 20 / 99 / -1 是哨兵值。
SIBSP_MAX, PARCH_MAX = 8, 6

# --- Fare：合理区间 -------------------------------------------------------
# 依据：原始数据 Fare 最大 512.3292（3 位同舱乘客）。
# 9999 / -1 / -10 是哨兵值；>520 在历史上不可能出现。
FARE_MAX = 520.0

# --- Cabin：甲板（Deck）与 Pclass 的强关联（由原始数据交叉表得到）---------
# 这用来给那些"Pclass 被改坏、但 Cabin 完好"的行做**有依据的推断**：
#   A/B/C/T 甲板只在头等舱；D/E 甲板主要在头等舱；G 甲板只在三等舱。
DECK_TO_PCLASS = {
    'A': 1, 'B': 1, 'C': 1, 'T': 1,
    'D': 1, 'E': 1,
    'F': 2,
    'G': 3,
}

# --- Cabin 占位符 ---------------------------------------------------------
CABIN_PLACEHOLDERS = {'', 'UNKNOWN', 'NAN', 'NONE', 'NULL', '?'}


# ============================================================================
# 二、辅助工具
# ============================================================================

def _strip_strings(df: pd.DataFrame) -> pd.DataFrame:
    """统一去掉所有字符串单元格的首尾空白。
    为什么先做这一步：' female ' 和 'female' 若不先对齐，
    后面的映射表就会漏掉它，导致原本能修复的值被误判为缺失。"""
    df = df.copy()
    for c in df.columns:
        if df[c].dtype == object or pd.api.types.is_string_dtype(df[c]):
            df[c] = df[c].astype(str).str.strip()
    return df


def _to_num(s: pd.Series) -> pd.Series:
    """把字符串列安全地转成数值列；转不了的变成 NaN（而不是抛异常）。"""
    return pd.to_numeric(s.astype(str).str.strip(), errors='coerce')


def _n_changed(raw: pd.DataFrame, new: pd.DataFrame, col: str) -> int:
    """精确统计某一列真正被"改了值"的单元格数。

    这里有两个容易踩的坑，所以专门写成函数：
      1) 新值里可能是 NaN，直接和字符串比会永远"不相等"，
         把没改过的行也统计进去，导致日志虚高；
      2) 新旧值可能只是"写法不同但数值相同"（'3' 与 3.0），
         这不算改动，必须先统一成数值再比，否则又会虚高。
    """
    def canon(s: pd.Series) -> np.ndarray:
        # 先按数值解析；能解析成功的用数值比较（消除 '3' vs 3.0 的差异），
        # 解析不了的（如 'male'、'First'）退回字符串比较。
        num = pd.to_numeric(s.astype(str).str.strip(), errors='coerce')
        txt = s.astype(str).str.strip().str.lower()
        out = np.empty(len(s), dtype=object)
        for i, (n, t) in enumerate(zip(num.values, txt.values)):
            out[i] = ('N', float(n)) if not pd.isna(n) else ('S', t)
        return out

    a = canon(raw[col])
    b = canon(new[col])
    return int((a != b).sum())


class CleaningLog:
    """清洗日志：记录每一步修改了多少个单元格，最后打印成报告。
    这是"可复现研究"的基本要求——清洗不能是黑箱。"""

    def __init__(self):
        self.records = []

    def add(self, step: str, column: str, n_changed: int, detail: str = ''):
        self.records.append({'步骤': step, '列': column,
                             '修改单元格数': int(n_changed), '说明': detail})

    def to_frame(self) -> pd.DataFrame:
        return pd.DataFrame(self.records)

    def report(self, total_rows: int) -> str:
        df = self.to_frame()
        lines = []
        lines.append('=' * 88)
        lines.append('数据清洗报告')
        lines.append('=' * 88)
        lines.append(f'样本行数：{total_rows}')
        lines.append('')
        lines.append(f'{"步骤":<22}{"列":<10}{"修改单元格数":>14}   说明')
        lines.append('-' * 88)
        for _, r in df.iterrows():
            lines.append(f'{r["步骤"]:<22}{r["列"]:<10}{r["修改单元格数"]:>14}   {r["说明"]}')
        lines.append('-' * 88)
        lines.append(f'{"合计修改单元格":<32}{int(df["修改单元格数"].sum()):>14}')
        return '\n'.join(lines)


# ============================================================================
# 三、主清洗流程（9 个步骤）
# ============================================================================

def clean_raw(df_raw: pd.DataFrame, log: CleaningLog | None = None) -> pd.DataFrame:
    """第 1 阶段：把"脏的原始表"变成"规范的数值表"，非法值一律置为 NaN。

    注意：这一阶段**不做任何填补**。
    先"作废错误值"、再"填补空缺"，两件事分开做，
    才能清楚知道每一格到底是"原本没有"还是"被我判定为错"。
    """
    if log is None:
        log = CleaningLog()
    df = _strip_strings(df_raw)

    # ---- 步骤 1：Sex 归一化 --------------------------------------------
    df['Sex'] = df['Sex'].str.lower().map(SEX_MAP)
    log.add('1.类别归一化', 'Sex', _n_changed(df_raw, df, 'Sex'),
            "' female '→female, MALE→male, M→male, woman→female")

    # ---- 步骤 2：Embarked 归一化，'X' 视为缺失 --------------------------
    df['Embarked'] = df['Embarked'].str.lower().map(EMBARKED_MAP)
    log.add('2.类别归一化', 'Embarked', _n_changed(df_raw, df, 'Embarked'),
            "Southampton→S, Cherbourg→C, c→C; 'X'/空 → 缺失")

    # ---- 步骤 3：Pclass 规范化 + 越界值作废 -----------------------------
    pc_num = _to_num(df['Pclass'])
    pc_text = df['Pclass'].str.lower().map(PCLASS_MAP)
    df['Pclass'] = pc_num.where(pc_num.isin(PCLASS_VALID), pc_text)
    df['Pclass'] = pd.to_numeric(df['Pclass'], errors='coerce')
    log.add('3.数值规范化', 'Pclass', _n_changed(df_raw, df, 'Pclass'),
            "'First'→1,'Third'→3；越界编码 0/4 判为非法→NaN")

    # ---- 步骤 4：SibSp / Parch 越界值作废 -------------------------------
    for col, hi in [('SibSp', SIBSP_MAX), ('Parch', PARCH_MAX)]:
        v = _to_num(df[col])
        n_bad = int(((v < 0) | (v > hi)).sum())
        df[col] = v.where((v >= 0) & (v <= hi))          # 越界 -> NaN
        log.add('4.异常值检测', col, n_bad, f'合法区间[0,{hi}]；哨兵值 20/99/-1 → NaN')

    # ---- 步骤 5：Age 越界值作废 ----------------------------------------
    age = _to_num(df['Age'])
    n_bad = int(((age < AGE_MIN) | (age > AGE_MAX)).sum())
    df['Age'] = age.where((age >= AGE_MIN) & (age <= AGE_MAX))
    log.add('5.异常值检测', 'Age', n_bad,
            f'合理区间[{AGE_MIN:g},{AGE_MAX:g}]；哨兵值 -5/150/999 → NaN')

    # ---- 步骤 6：Fare 越界值作废 ---------------------------------------
    fare = _to_num(df['Fare'])
    n_bad = int(((fare < 0) | (fare > FARE_MAX)).sum())
    df['Fare'] = fare.where((fare >= 0) & (fare <= FARE_MAX))
    log.add('6.异常值检测', 'Fare', n_bad,
            f'合理区间[0,{FARE_MAX:g}]；哨兵值 -1/-10/9999 → NaN；512.3292 是历史真实票价，保留')

    # ---- 步骤 7：Cabin 占位符清理 + 提取甲板 ---------------------------
    cab = df['Cabin'].astype(str).str.strip().str.upper()
    n_ph = int(cab.isin(CABIN_PLACEHOLDERS).sum())
    cab = cab.where(~cab.isin(CABIN_PLACEHOLDERS))
    df['Cabin'] = cab
    df['Deck'] = cab.str[0]                               # 甲板 = 舱位号首字母
    df.loc[~df['Deck'].isin(list('ABCDEFGT')), 'Deck'] = np.nan
    log.add('7.占位符清理', 'Cabin', n_ph,
            "'UNKNOWN' 等占位符 → 缺失；同时提取 Deck(甲板) 作为新特征")

    # ---- 步骤 8：把 Pclass 被改坏的行，用 Cabin 推断补回 ----------------
    # 逻辑：A/B/C/T 甲板只存在于头等舱，G 甲板只存在于三等舱（由原始数据交叉表得出）。
    # 所以当 Pclass 非法、但 Deck 明确时，可以**有理有据地**推断出 Pclass。
    need = df['Pclass'].isna() & df['Deck'].notna()
    inferred = df.loc[need, 'Deck'].map(DECK_TO_PCLASS)
    df.loc[need, 'Pclass'] = inferred
    log.add('8.规则推断', 'Pclass', int(need.sum()),
            'Pclass 非法但 Cabin 有效时，用 Deck→Pclass 映射推断（A/B/C/T→1, F→2, G→3）')

    return df


def impute_missing(df: pd.DataFrame, log: CleaningLog | None = None) -> pd.DataFrame:
    """第 2 阶段：用**分组统计量**填补缺失值。

    为什么用分组中位数而不是全局中位数/均值？
      · 用中位数：泰坦尼克 Age/Fare 都是右偏分布，均值会被少数高票价拉偏，
        中位数更稳健（robust）。
      · 用分组：不同舱位/性别的乘客年龄结构差别很大
        （头等舱男性中位 40 岁，三等舱女性中位 21.5 岁）。
        按 (Pclass, Sex) 分组取中位数，填出来的值更贴近该乘客的真实情况。
    """
    if log is None:
        log = CleaningLog()
    df = df.copy()

    # ---- 步骤 9a：Fare 缺失填补 -----------------------------------------
    # 按 Pclass 分组取中位数（票价与舱位关系最强）。Pclass 仍缺失的退回全局中位数。
    n_missing = int(df['Fare'].isna().sum())
    fare_med_by_pclass = df.groupby('Pclass')['Fare'].median()
    df['Fare'] = df['Fare'].fillna(df['Pclass'].map(fare_med_by_pclass))
    df['Fare'] = df['Fare'].fillna(df['Fare'].median())
    log.add('9a.分组中位数填补', 'Fare', n_missing, '按 Pclass 分组取票价中位数填补')

    # ---- 步骤 9b：Age 缺失填补 ------------------------------------------
    n_missing = int(df['Age'].isna().sum())
    age_med = df.groupby(['Pclass', 'Sex'])['Age'].median()
    df['Age'] = df.apply(
        lambda r: age_med.get((r['Pclass'], r['Sex']), np.nan)
        if pd.isna(r['Age']) else r['Age'], axis=1)
    df['Age'] = df['Age'].fillna(df['Age'].median())
    log.add('9b.分组中位数填补', 'Age', n_missing, '按 (Pclass,Sex) 分组取年龄中位数填补')

    # ---- 步骤 9c：类别缺失填补 ------------------------------------------
    # SibSp / Parch 的哨兵值被作废后也留下了空缺。
    # 这里用"同票价 = 同一家庭/同一张票"的启发式规则先尝试还原：
    # 泰坦尼克号上同一家庭（或同一张团体票）的 Fare 几乎完全一致，
    # 所以可以用同票价的其它乘客的家庭构成来推断这一行。
    for col in ['SibSp', 'Parch']:
        n_missing = int(df[col].isna().sum())
        if n_missing:
            filled = 0
            for idx in df.index[df[col].isna()]:
                fare = df.at[idx, 'Fare']
                donors = df[(np.abs(df['Fare'] - fare) < 1e-9) & df[col].notna()]
                if len(donors):
                    df.at[idx, col] = donors[col].median()
                    filled += 1
            df[col] = df[col].fillna(0)          # 兜底：众数就是 0
            log.add('9c.同票推断填补', col, n_missing,
                    f'用同票价乘客的家庭构成推断，成功 {filled} 行，其余填众数 0')

    for col in ['Embarked', 'Pclass', 'Sex']:
        n_missing = int(df[col].isna().sum())
        if n_missing:
            df[col] = df[col].fillna(df[col].mode().iloc[0])
            log.add('9d.众数填补', col, n_missing, '用该列众数填补（类别特征，缺失极少）')

    return df


# ============================================================================
# 四、特征工程
# ============================================================================

def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """第 3 阶段：特征工程 —— 从原始字段"造"出更有预测力的特征。

    逻辑回归只能拟合"线性可加"的关系，所以特征工程的关键是
    把**非线性/交互**的信息提前编码成线性可用的形式。
    """
    df = df.copy()

    # (1) FamilySize：家庭规模 = 同行的兄弟姐妹配偶 + 父母子女 + 自己
    #     为什么有用：泰坦尼克上"独自一人"和"大家庭"的存活率都偏低，
    #     中等规模家庭(2~4人)存活率最高 —— 这是典型的非线性关系。
    df['FamilySize'] = df['SibSp'] + df['Parch'] + 1

    # (2) IsAlone：是否独自出行（把上面那段非线性单拎出来，让线性模型好拟合）
    df['IsAlone'] = (df['FamilySize'] == 1).astype(int)

    # (3) HasCabin：是否记录了舱位号
    #     Cabin 缺失率高(约 77%)，直接当特征不好用；
    #     但"有没有舱位号"本身就是强烈的阶层信号 —— 有记录的多是头等/二等舱。
    df['HasCabin'] = df['Cabin'].notna().astype(int)

    # (4) Deck 哑变量：甲板位置也与阶层相关
    deck_order = list('ABCDEFGT')
    for d in deck_order:
        df[f'Deck_{d}'] = (df['Deck'] == d).astype(int)

    # (5) Sex 转 0/1
    df['IsFemale'] = (df['Sex'] == 'female').astype(int)

    # (6) Pclass 哑变量（避免把"1/2/3 等距"这个错误假设塞进线性模型）
    for p in [1, 2, 3]:
        df[f'Pclass_{p}'] = (df['Pclass'] == p).astype(int)

    # (7) Embarked 哑变量
    for e in ['S', 'C', 'Q']:
        df[f'Embarked_{e}'] = (df['Embarked'] == e).astype(int)

    # (8) 交互特征：性别 × 舱位
    #     这是泰坦尼克任务里最有效的交互项："
    #     头等舱女性几乎全活，三等舱男性几乎全死"，单看 Sex 或 Pclass 都抓不住。
    df['Sex_Pclass1'] = df['IsFemale'] * df['Pclass_1']
    df['Sex_Pclass3'] = df['IsFemale'] * df['Pclass_3']

    # (9) 称呼/家庭角色代理特征：女性且非独自 = 可能是母亲/妻子
    df['Woman_WithFamily'] = df['IsFemale'] * (1 - df['IsAlone'])

    # (10) 年龄分箱：儿童优先救援是历史事实，线性年龄抓不住"儿童"这个拐点
    df['IsChild'] = (df['Age'] <= 12).astype(int)

    # (11) 人均票价：FamilySize 大但票价低，说明是三等舱大家庭
    df['FarePerPerson'] = df['Fare'] / df['FamilySize']

    return df


# 最终送入逻辑回归的特征列表
FEATURE_COLS = [
    'Pclass_1', 'Pclass_2', 'Pclass_3',
    'IsFemale',
    'Age', 'SibSp', 'Parch', 'Fare',
    'FamilySize', 'IsAlone', 'HasCabin', 'IsChild',
    'Sex_Pclass1', 'Sex_Pclass3', 'Woman_WithFamily',
    'FarePerPerson',
    'Embarked_C', 'Embarked_Q', 'Embarked_S',
] + [f'Deck_{d}' for d in list('ABCDEFGT')]


def make_matrix(df: pd.DataFrame):
    """把 DataFrame 变成模型要的 (X, y)。y 可能为 None（测试集没有标签）。"""
    X = df[FEATURE_COLS].astype(float).values
    y = df['Survived'].astype(int).values if 'Survived' in df.columns else None
    return X, y


def standardize(X_train: np.ndarray, X_other: np.ndarray | None = None):
    """Z-score 标准化：x' = (x - μ) / σ

    为什么必须做？
      梯度下降的收敛速度对特征尺度极其敏感。
      本表里 Age 范围 0~80、Fare 0~512，而哑变量只有 0/1。
      如果不标准化，损失函数的等高线会变成"细长峡谷"，
      梯度下降会在峡谷两侧来回震荡，收敛极慢甚至发散。
      标准化后各维尺度一致，等高线接近圆形，收敛快且稳定。

    为什么用训练集的 μ/σ 去标准化测试集？
      测试集必须假装"看不见"，如果用测试集自己的统计量，
      就构成了数据泄露(data leakage)，线上表现会虚高。
    """
    mu = X_train.mean(axis=0)
    sigma = X_train.std(axis=0)
    sigma[sigma == 0] = 1.0                 # 防止除零（常量列）
    Xtr = (X_train - mu) / sigma
    Xot = None if X_other is None else (X_other - mu) / sigma
    return Xtr, Xot, mu, sigma
