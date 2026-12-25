# 实验一：Titanic 数据处理与逻辑回归

本目录保留基于课程发布训练数据的清洗、特征工程、手写逻辑回归和三种梯度下降实现。为保证数据使用合规，整理仓库时已移除原脚本中与公开 Kaggle 数据对照的可选段落；一切测试标签反查、外部标签匹配、标签版提交及其派生结果均未纳入本仓库。

## 文件

- `data_cleaning.py`：字符串规范化、异常值/缺失两阶段清洗与特征工程。
- `logistic_regression.py`：NumPy 手写 Sigmoid、二元交叉熵、BGD / SGD / mini-batch GD 与评价指标。
- `step1_clean.py`：清洗入口；运行后生成清洗表与特征表。
- `step2_train_gd.py`：三种梯度下降的训练、学习率诊断与损失曲线。
- `figures/`：训练得到的两种梯度下降损失曲线。

## 运行

原始数据不随仓库分发。请将课程发布的 `titanic_student_train_polluted.csv` 和 `titanic_student_test_polluted.csv` 放入本目录，然后在本目录执行：

```powershell
python step1_clean.py
python step2_train_gd.py
```

脚本只使用课程提供的数据；最终报告中的主要验证指标为训练集 5 折交叉验证结果，不使用任何来源不明的测试标签。
