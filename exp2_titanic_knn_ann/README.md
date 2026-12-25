# 实验二：基于 Titanic 数据的 KNN 与神经网络存活预测

数据分析方法（2026 秋）实验二作业。数据清洗、特征工程、KNN 参数实验、numpy 手写神经网络的完整实现与实验报告。

## 快速开始

```powershell
# 在作业根目录执行，从原始 CSV 一路生成到最终 PDF（约 45 秒）
python code/run_all.py
```

只想重新生成报告（改完姓名后）：

```powershell
python code/06_build_report.py
```

### 环境与解释器（VS Code 提示 "Select Python Interpreter" 时看这里）

这台机器上有两个 Python，**必须选带依赖的那个**：

| 解释器 | 版本 | 依赖情况 |
|---|---|---|
| `C:\Users\王昕宁\.dsh\dsh-runtimes\dsh-primary-runtime\dependencies\python\python.exe` | 3.12.14 | ✅ numpy 2.3.5、pandas 3.0.1、matplotlib 3.11.2 等全部就绪 |
| `D:\Miniconda\python.exe`（PATH 里默认的 `python`） | 3.14.7 | ❌ 没有 numpy / pandas / matplotlib |

VS Code 选择方法：`Ctrl+Shift+P` → 输入 `Python: Select Interpreter` → `Enter interpreter path...` → 粘贴上表第一行的路径；或直接点右下角状态栏的 Python 版本号切换。本目录已提供 `.vscode/settings.json`，重新打开文件夹时会自动选择。

验证：在项目根目录的终端里执行

```powershell
python -c "import numpy, pandas, matplotlib; print('ok')"
```

若想用你自己的环境，先安装依赖：`python -m pip install -r requirements.txt`（本目录已附该文件）。

> 注意：所有脚本都用相对路径定位 `code/` 与 `results/`，请在**作业根目录**下运行。

## 交付物

| 文件 | 说明 |
|---|---|
| `王昕宁_实验二报告.pdf` | **实验报告，19 页，8 图 13 表**，文件名按作业要求为“姓名+学号” |
| `指导报告_分工与操作指南.pdf` / `.md` | 给提交人的分工说明、复现步骤、答辩问题与自检清单 |
| `report/实验报告.html` | 报告的 HTML 源（图表已内嵌，浏览器可直接打开） |
| `report/指导报告.html` | 指南的 HTML 源 |
| `code/` | 全部可运行脚本（见下） |
| `results/` | 全部中间结果：清洗后数据、指标 CSV、混淆矩阵 JSON、图表、运行日志 |

## 目录结构

```
.
├── code/
│   ├── pipeline.py            清洗规则、缺失填补、特征构造、评价指标
│   ├── models.py              KNN 与 MLP 的 numpy 实现、梯度校验
│   ├── 01_audit_clean.py      逐列污染审计 → 清洗 → 填补
│   ├── 02_knn.py              特征集消融、k=3/5/7/11 实验、计时
│   ├── 03_ann.py              四组学习率训练、梯度校验、补充 lr=1.0
│   ├── 04_model_compare.py    McNemar、Wilson 置信区间、配对 t 检验
│   ├── 05_figures.py          全部图表（PNG + PDF）
│   ├── 06_build_report.py     报告 HTML → PDF（Edge headless）
│   ├── 07_build_guide.py      指导报告 PDF
│   └── run_all.py             一键复现
├── results/
│   ├── cleaned_train.csv / cleaned_test.csv
│   ├── audit_train.csv / audit_test.csv / cleaning_summary.csv
│   ├── knn_*.csv|json, ann_*.csv|json, model_comparison.*
│   ├── figures/               图 1–图 8（PNG + PDF）
│   └── logs/                  每次运行的完整输出
├── report/                    两份报告的 HTML 源
└── 原始数据（3 个 CSV）与作业要求 PPTX
```

## 核心结果

| 项目 | 结果 |
|---|---|
| 数据 | 训练 445 行、测试 446 行；Age 缺 20%，Cabin 缺 78%；非法值遍布 7 列 |
| 特征 | 16 维（Pclass 序数、Sex 二值、Age/FareLog 标准化、家庭规模、Embarked 与 Deck 的 one-hot） |
| KNN 最优 | k=7，测试准确率 **0.8072**（360/446），预测约 2.0–2.1 ms/446 条 |
| ANN 最优 | 16-16-8-1，lr=0.1，测试准确率 **0.8161**（364/446），417 个参数 |
| 多数类基线 | 0.6166 |
| 模型差异 | McNemar p=**0.627**（不显著）；5 折 CV 上 ANN 平均高 3.2 个百分点 |

## 复现要点

- 随机种子统一为 42（KNN 分折、ANN 初始化、ANN 交叉验证分折）。
- 填补统计量与标准化参数只在训练集拟合，测试集只做 transform。
- ANN 用全批量梯度下降、固定 3000 轮，四组学习率除 lr 外完全相同、共用同一初始化。
- 环境：Python 3.12.14、NumPy 2.3.5、pandas 3.0.1、Matplotlib 3.11.2（详见报告附录 B）。

## 提交前

1. 改 `code/06_build_report.py` 顶部的 `STUDENT` / `STUDENT_ID` / `CLASS_NAME`；
2. 运行 `python code/06_build_report.py`；
3. 对照 `指导报告_分工与操作指南.pdf` 第七节的自检清单逐条打勾。


---

仓库整理说明：原始数据、教师测试真值文件、清洗后的逐行数据及逐样本预测文件未纳入仓库。复现评价时请把课程/教师提供的真值文件放在本目录根部，文件路径由代码按原实验约定读取；`results` 中仅保留汇总指标、日志和图表。
