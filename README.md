# 数据分析方法四次实验代码

对外经济贸易大学《数据分析方法》课程期末综合报告配套仓库。  
姓名：王昕宁　课程号：04101003AI

本仓库统一整理四次实验的合规代码、训练/验证日志和汇总结果，不包含受限制的原始课程数据、测试标签、访问令牌或大体积模型缓存。

## 目录结构

| 目录 | 实验 | 核心内容 | 报告中的主要验证结果 |
|---|---|---|---|
| `exp1_titanic_logistic/` | Titanic 数据处理与逻辑回归 | 逐列清洗、特征工程、手写 Sigmoid/交叉熵、BGD / SGD / mini-batch GD | 11 维模型 5 折 CV 准确率 0.8113 ± 0.0295，OOF AUC 0.8606 |
| `exp2_titanic_knn_ann/` | Titanic 的 KNN 与神经网络 | NumPy 手写 KNN、NumPy 手写 16-16-8-1 神经网络、特征集消融 | KNN（k=7）测试准确率 0.8072；ANN（lr=0.1）0.8161；McNemar p=0.627 |
| `exp3_long_tail_classification/` | 长尾图像分类 | 重复分层交叉验证、冻结基础模型特征、线性探测、翻转/视图 TTA、三路等权融合 | V8：5 折×5 次重复 Macro-F1 0.7826 ± 0.0203；最终有效提交测试 Macro-F1 0.8042 |
| `exp4_oil_temperature_forecast/` | 变压器油温多步预测 | 样本级验证、岭回归分布滞后、树/MLP、因果 GRU、双 GRU 集成 | 验证 MAE 0.6333 ℃，内部留出 MAE 0.6301 ℃ |

各实验子目录保留了更详细的原始 README/说明文件；四次实验报告中的图表与结果表均可在对应 `results/` 或 `figures/` 中找到来源。

## 数据与合规说明

- 原始课程数据、教师测试真值与逐样本提交预测**不随仓库公开发布**。运行前请把课程发布的数据放到各子目录 README 指定的位置；所需文件名以该 README 为准。
- `exp1_titanic_logistic/` 只保留仅依赖课程训练数据的清洗、手写逻辑回归与梯度下降代码。原专题中与公开 Kaggle 数据对照、反查测试标签及由此派生的任何结果**没有纳入**本仓库，也不应作为课程模型成绩。
- `exp2_titanic_knn_ann/` 的原始代码在本地评价时会读取教师提供的测试真值；该真值文件不随仓库分发。保留的 `results/` 为汇总指标、日志与图表，不含真值。
- `exp3_long_tail_classification/` 的预训练基础模型权重需由使用者按原脚本/说明另行获取；仓库只保留代码、指标、日志和图表，不分发原始图像或大体积特征缓存。
- `exp4_oil_temperature_forecast/` 来自实验四交付包，保留 `code/`、小型 `results/` 与 `figures/`；原始学生数据包、权重缓存、提交 CSV 与报告副本未纳入。

## 运行环境

建议按实验分别建立独立的 Python 3.12 虚拟环境，避免实验三/四的 PyTorch 版本与实验二冲突。

| 实验 | 依赖清单 | 说明 |
|---|---|---|
| 一 | `exp1_titanic_logistic/requirements.txt` | NumPy / pandas / Matplotlib；逻辑回归与指标均手写，不调用 scikit-learn |
| 二 | `exp2_titanic_knn_ann/requirements.txt` | NumPy / pandas / Matplotlib；原报告环境为 Python 3.12.14、NumPy 2.3.5、pandas 3.0.1、Matplotlib 3.11.2 |
| 三 | `exp3_long_tail_classification/requirements.txt` | scikit-learn / scikit-image / PyTorch 等；V8 另需 CUDA 版 PyTorch、transformers 及可访问的基础模型权重 |
| 四 | `exp4_oil_temperature_forecast/requirements.txt` | NumPy / pandas / SciPy / scikit-learn / Matplotlib / statsmodels / PyTorch CPU / pypdf / python-docx |

## 快速开始

```powershell
# 1) 进入实验一，放入课程数据后运行清洗与梯度下降实验
cd exp1_titanic_logistic
python step1_clean.py
python step2_train_gd.py

# 2) 实验二：放入真值文件后一键复现并生成报告
cd ..\exp2_titanic_knn_ann
python code\run_all.py
```

实验三、四的具体运行顺序、数据放置和参数以各子目录的 `README.md` / `提交说明.md` 以及代码顶部说明为准。大型基础模型权重、课程原始数据与特征缓存需按说明自行准备。

## 复现口径

- 实验一仅报告训练集内验证（5 折交叉验证 / OOF AUC）和三种梯度下降的训练损失曲线，不报告来源不可核验的测试准确率。
- 实验二使用同一套 5 折分层划分与随机种子 42；测试评价由课程提供的教师真值文件支持，外部不伪造该文件。
- 实验三以 Macro-F1 为唯一模型选择标准，所有拟合步骤在当前训练折内完成；V6、V7、V8 的三次正式提交成绩来自原实验记录。
- 实验四所有模型共享互斥的样本级训练/验证/内部留出划分，测试集只用于最终 CSV 的生成，本地不计算教师端测试 MAE。
