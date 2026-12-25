# 实验三：长尾图像分类（V7 版）

数据分析方法（2026 年秋）实验三作业。378 张 32×32 训练图、10 个长尾类别（8–100 张），评价指标为 Macro-F1。
本目录包含从数据审计到最终提交的完整流程、全部可复现代码与两版实验报告。

## 交付物

| 文件 | 说明 |
|---|---|
| `王昕宁_实验报告.pdf` | **实验报告（V7 版，24 页）**：V1–V6 用表格回顾，重点介绍 V7（CLIP + DINOv2） |
| `王昕宁_旧版V1-V6.pdf` | 旧版报告（34 页，逐章详述 V1–V6），**保留备查、可随时回退** |
| `submission.csv` | **作业 2 的提交文件（V7 融合模型）**，378 行，格式已校验 |
| `submission_v7.csv` | 同一份 V7 提交的备份 |
| `submission_v1_0.51.csv` | 第一次提交（V6 集成，实测 0.51）的存档 |
| `report/实验报告_V7.html` | V7 报告的 HTML 源 |
| `code/`、`results/` | 全部脚本与中间结果 |

## 核心结果

| 版本 | 方法 | Macro-F1（5 折交叉验证） | 准确率 |
|---|---|---|---|
| V1 | 像素逻辑回归 / 平衡 KNN | 0.2758 | 41.3% |
| V2 | 颜色+HOG+LBP+矩 → 收缩 LDA | 0.3168 | 48.7% |
| V3 | 从零训练小残差网 | 0.3745 | 53.2% |
| V4 | ImageNet 预训练特征 + 线性探测 | 0.5022 | 66.9% |
| V5 | ResNet-18 端到端微调（Mixup） | 0.5007 | 65.9% |
| V6 | Top-4 集成（第一次提交，**实测 0.51**） | 0.5753 | 72.2% |
| **V7** | **CLIP + DINOv2 冻结特征 + 三模型概率融合（第二次提交）** | **0.6920** | **83.6%** |

主要结论：提升来自**表示**而不是分类器——像素 → 手工特征 → ImageNet 特征 → 基础模型特征，
每一步的跃升都远大于换分类器；端到端微调在 378 张样本上没有收益；集成要用无参数的等权平均，
学习权重会在 OOF 上过拟合；尾部类（马 8 张）仍是 Macro-F1 的主要瓶颈。

## 快速开始

```powershell
# 解释器（本机默认 python 没有依赖）
$py = "C:\Users\王昕宁\.dsh\dsh-runtimes\dsh-primary-runtime\dependencies\python\python.exe"

& $py code/01_eda.py               # 数据分析与图 1–5
& $py code/02_baseline.py          # V1
& $py code/03_handcraft.py         # V2
& $py code/04_cnn_scratch.py       # V3
& $py code/05_transfer_probe.py    # V4
& $py code/06_finetune.py          # V5
& $py code/07_final_predict.py     # 全量重训 → 测试集概率
& $py code/08_ensemble.py          # V6（旧提交）
& $py code/12_fetch_foundation.py all   # 下载 CLIP / DINOv2（hf-mirror）
& $py code/13_foundation.py dinov2-small dinov2-base clip-vit-b32
& $py code/17_foundation_flip.py   # 翻转 TTA
& $py code/18_submit_v7.py         # 生成 V7 提交
& $py code/19_figures_v7.py        # V7 图表
& $py code/20_report_v7.py         # 生成 V7 报告 PDF
```

无 GPU 时全流程约 2 小时（V3/V5 占大部分；V7 的特征抽取只需几分钟）。
依赖见 `requirements.txt`（numpy / pandas / scikit-learn / matplotlib / scikit-image /
torch / torchvision / transformers / pymupdf）。

## V7 是怎么做的

1. 把 32×32 图双三次放大到 224；
2. 分别过三个**冻结**的基础模型：CLIP ViT-B/32（512 维）、DINOv2-base（768 维）、DINOv2-small（384 维）；
3. 特征 L2 归一化，训练类别平衡的逻辑回归（5 折交叉验证选 C）；
4. CLIP 与 DINOv2-base 做**翻转 TTA**（原图与翻转图特征平均）；
5. 三个模型概率**等权平均**，取 argmax 作为提交。

## 目录结构

```
.
├── code/
│   ├── common.py / torch_utils.py      公共工具
│   ├── 01–06_*.py                      V1–V5 与数据分析
│   ├── 07_final_predict.py             全量重训
│   ├── 08_ensemble.py                  V6 集成与旧提交
│   ├── 11_verify_submission.py         提交格式校验
│   ├── 12_fetch_foundation.py          下载基础模型权重
│   ├── 13_foundation.py                V7 特征 + 线性探测 + CLIP 零样本
│   ├── 14/15_ensemble_*.py             基础模型与旧模型的集成比较
│   ├── 16_foundation_combine.py        概率平均 vs 特征拼接
│   ├── 17_foundation_flip.py           翻转 TTA
│   ├── 18_submit_v7.py                 生成 V7 提交
│   ├── 19_figures_v7.py                V7 图表
│   └── 20_report_v7.py                 V7 报告生成器
├── results/
│   ├── metrics/  oof/  test_proba/  features/  figures/  logs/
│   └── submission.csv
├── report/                              两版报告的 HTML 源
├── data/                                原始数据
└── submission*.csv                      提交文件
```

## 提交记录

1. V6 Top-4 集成 → 测试集 Macro-F1 **0.51**；
2. V7 三模型融合 → 已提交，等待成绩；
3. 预留最后一次提交，用于尾部类优化或伪标签。

## 提交前

```powershell
& $py code/11_verify_submission.py
```

检查表头、行数、ID 一致性、标签范围与训练集交集，输出“✅ 提交文件格式正确，可以提交”即可。


---

仓库整理说明：原始课程图像、预训练权重缓存、特征缓存、逐折概率及提交 CSV 未纳入仓库；`results/metrics`、`results/figures`、`results/logs` 保留用于核对报告中的实验数字。运行前请按课程要求将原始数据放入本目录的 `data/`，按需运行下载特征提取脚本。
