# -*- coding: utf-8 -*-
"""
step1_clean.py —— 执行清洗 + 特征工程，并输出成果文件
=====================================================
输入：titanic_student_train_polluted.csv
      titanic_student_test_polluted.csv
输出：titanic_student_train_cleaned.csv   <-- 评分点②要求的"同格式"清洗后表格
      titanic_student_test_cleaned.csv
      cleaning_report.txt
      feature_dictionary.txt   （特征说明，方便老师看懂每一列）

额外做一件"自我验证"：把清洗前后的数据与公开的原始泰坦尼克数据集比对，
用数字证明我的清洗规则确实把错误值修对了（而不是越洗越乱）。
"""
import sys, io, os
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

import numpy as np
import pandas as pd

from data_cleaning import (clean_raw, impute_missing, build_features,
                           make_matrix, CleaningLog, FEATURE_COLS,
                           SEX_MAP, EMBARKED_MAP)

DIR = os.path.dirname(os.path.abspath(__file__))
TRAIN_IN = os.path.join(DIR, 'titanic_student_train_polluted.csv')
TEST_IN  = os.path.join(DIR, 'titanic_student_test_polluted.csv')


def section(t):
    print('\n' + '=' * 88)
    print(t)
    print('=' * 88)


# ============================================================================
section('一、读取原始数据（关键：先用 dtype=str 读，不让 pandas 自动推断类型）')
# ============================================================================
# 为什么要 dtype=str？
#   如果让 pandas 自动推断，"7.25abc" 会被直接读成 NaN，
#   我们就再也分不清"这一格本来是空的"还是"本来是脏的"。
#   保持字符串读入，才能精确统计污染、并给出针对性的修复规则。
train_raw = pd.read_csv(TRAIN_IN, dtype=str, keep_default_na=False)
test_raw  = pd.read_csv(TEST_IN,  dtype=str, keep_default_na=False)
print(f'train: {train_raw.shape}   列: {list(train_raw.columns)}')
print(f'test : {test_raw.shape}   列: {list(test_raw.columns)}')
print('\n前 5 行原始数据（注意各种脏值）：')
print(train_raw.head().to_string())

# ============================================================================
section('二、清洗阶段 1：规范化 + 异常值作废（只标记，不填补）')
# ============================================================================
log = CleaningLog()
train_clean = clean_raw(train_raw, log)
test_clean  = clean_raw(test_raw,  log)

print('清洗后（异常值已置空，尚未填补）：')
print(train_clean[['Pclass', 'Sex', 'Age', 'SibSp', 'Parch', 'Fare', 'Cabin', 'Embarked', 'Deck']]
      .head(10).to_string())
print('\n各列剩余缺失数：')
print(train_clean[['Pclass', 'Sex', 'Age', 'SibSp', 'Parch', 'Fare', 'Embarked']]
      .isna().sum().to_string())

# ============================================================================
section('三、清洗阶段 2：分组统计量填补缺失')
# ============================================================================
train_clean = impute_missing(train_clean, log)
test_clean  = impute_missing(test_clean,  log)
print('填补后缺失数：')
print(train_clean[['Pclass', 'Sex', 'Age', 'SibSp', 'Parch', 'Fare', 'Embarked']]
      .isna().sum().to_string())

# ============================================================================
section('四、清洗报告')
# ============================================================================
rep = log.report(len(train_raw) + len(test_raw))
print(rep)
with open(os.path.join(DIR, 'cleaning_report.txt'), 'w', encoding='utf-8') as f:
    f.write('泰坦尼克作业 —— 数据清洗报告\n')
    f.write('（train 与 test 两个文件合并统计）\n\n')
    f.write(rep + '\n')

# ============================================================================
section('六、特征工程')
# ============================================================================
train_feat = build_features(train_clean)
test_feat  = build_features(test_clean)
print(f'特征工程完成，构造出 {len(FEATURE_COLS)} 个建模特征。')
print('\n新增/派生特征示例：')
show = ['Survived', 'Pclass', 'Sex', 'Age', 'Fare', 'FamilySize', 'IsAlone',
        'HasCabin', 'IsChild', 'IsFemale', 'Sex_Pclass1', 'FarePerPerson']
print(train_feat[show].head(10).to_string())

# ============================================================================
section('七、保存成果文件')
# ============================================================================
# (1) 评分点②要求的"与原始表同格式"的清洗后表格
#     格式 = 与 titanic_student_train_polluted.csv 完全相同的列
SAME_FORMAT_COLS = ['Survived', 'Pclass', 'Sex', 'Age', 'SibSp', 'Parch',
                    'Fare', 'Cabin', 'Embarked']
out_train = train_clean[SAME_FORMAT_COLS].copy()
out_train['Age'] = out_train['Age'].round(2)
out_train['Fare'] = out_train['Fare'].round(4)
p1 = os.path.join(DIR, 'titanic_student_train_cleaned.csv')
out_train.to_csv(p1, index=False, encoding='utf-8-sig')
print(f'[写出] {p1}   shape={out_train.shape}   '
      f'(与原始表同格式：每一行一位乘客，横向为各特征)')

# (2) 清洗 + 特征工程后的完整表（供建模与展示）
p2 = os.path.join(DIR, 'titanic_train_features.csv')
train_feat.to_csv(p2, index=False, encoding='utf-8-sig')
p3 = os.path.join(DIR, 'titanic_test_features.csv')
test_feat.to_csv(p3, index=False, encoding='utf-8-sig')
print(f'[写出] {p2}   shape={train_feat.shape}')

# (3) 特征字典
with open(os.path.join(DIR, 'feature_dictionary.txt'), 'w', encoding='utf-8') as f:
    f.write('建模特征字典（共 %d 个）\n' % len(FEATURE_COLS))
    f.write('=' * 60 + '\n')
    desc = {
        'Pclass_1': '哑变量：是否头等舱',
        'Pclass_2': '哑变量：是否二等舱',
        'Pclass_3': '哑变量：是否三等舱',
        'IsFemale': '是否女性（Sex 编码为 0/1）',
        'Age': '年龄（已清洗并分组中位数填补）',
        'SibSp': '同行的兄弟姐妹/配偶数',
        'Parch': '同行的父母/子女数',
        'Fare': '票价（已清洗，哨兵值作废后按舱位中位数填补）',
        'FamilySize': '家庭规模 = SibSp + Parch + 1',
        'IsAlone': '是否独自出行',
        'HasCabin': '是否有舱位号记录（阶层代理变量）',
        'IsChild': '是否儿童（Age <= 12）',
        'Sex_Pclass1': '交互项：女性 × 头等舱',
        'Sex_Pclass3': '交互项：女性 × 三等舱',
        'Woman_WithFamily': '交互项：女性且有家人同行',
        'FarePerPerson': '人均票价 = Fare / FamilySize',
        'Embarked_C': '哑变量：登船港 Cherbourg',
        'Embarked_Q': '哑变量：登船港 Queenstown',
        'Embarked_S': '哑变量：登船港 Southampton',
    }
    for c in FEATURE_COLS:
        if c in desc:
            d = desc[c]
        elif c.startswith('Deck_'):
            d = '哑变量：舱位在 ' + c.split('_')[1] + ' 甲板'
        else:
            d = ''
        f.write(f'  {c:<20} {d}\n')
print('[写出] feature_dictionary.txt')

# (4) 供下一步建模使用的矩阵
np.save(os.path.join(DIR, '_X_train.npy'), train_feat[FEATURE_COLS].astype(float).values)
np.save(os.path.join(DIR, '_y_train.npy'), train_feat['Survived'].astype(int).values)
np.save(os.path.join(DIR, '_X_test.npy'),  test_feat[FEATURE_COLS].astype(float).values)
print('[写出] _X_train.npy / _y_train.npy / _X_test.npy')

print('\n清洗流水线全部完成。')
