# 实验四　基于调度计划的变压器油温多步预测
本目录完成的是《数据分析方法》学生包中的**实验四**，不是四次实验的整本综合报告。报告沿用所给模板的封面与版式，内容按“任务理解—算法设计—实验结果—版本改进”组织。
## 先看结果

- 最终提交：`submission.csv`，3,389 行×97 列（`sample_id` 加 `y_step_1`…`y_step_96`），全部为有限数值，UTF-8 编码。
- 最佳验证模型：双 GRU 加权集成，权重为原始视图 0.6806、工程视图 0.3194、非线性 ARX 0.0。验证集 MAE **0.6333 °C**、RMSE 0.8066 °C；内部留出集 MAE **0.6301 °C**、RMSE 0.8037 °C。
- 对照：全局中位数验证 MAE 6.0896；有效模式条件中位数 4.9172；线性 ARX 岭回归 1.8314；18 通道非线性 ARX 1.0238；逐步长 HistGradientBoosting 1.3556；多输出 ExtraTrees 3.4689。
- 课件的 ARIMAX/传递函数思想可以迁移：没有测试期历史油温，本文使用外生有限分布滞后岭回归及其非线性扩展；经典单变量 ARIMA、指数平滑、GARCH、协整/Granger 不能原样套用。因果 GRU 把外生计划和隐状态递推结合，取得最佳精度。
- 教师保留标签的 3,389×96 个测试位置不在本地，报告中的“内部留出集”是训练集内固定划出的 1,368 条有标签样本，不能与教师端最终 MAE 混为一谈。
## 交付物

| 路径 | 说明 |
|---|---|
| `实验四_变压器油温预测_多模型实验报告.docx` | 可编辑 Word 报告（含模板封面、自动页码字段、手工回填目录） |
| `实验四_变压器油温预测_多模型实验报告.pdf` | 阅读版 PDF |
| `submission.csv` | 唯一需要提交的预测 CSV |
| `code/` | 特征、训练、集成、图表与报告生成源码 |
| `results/` | 机器可读指标、岭回归版本记录、误差诊断、目录页码 |
| `figures/` | 报告全部 PNG 图 |
| `plan/` | 执行计划、进展与备注 |

模板的封面原样保留，只把题目改为本实验题目；学号、姓名、学院、专业、考试时间以及综合报告所需的 GitHub 仓库地址、页面截图没有原始信息，未编造。若老师要求整本四次综合报告，应补齐前三次实验、个人信息并把本稿作为第四章并入。
## 数据与验证协议

- 原始包解压至 `extracted_student/`：`train_x.npy` (13673,168,6)、`train_y.npy` (13673,96)、`test_x.npy` (3389,168,6)、`sample_submission.csv`。
- 每行样本独立，禁止拼接；输入不含历史油温。第五列按单个样本时间顺序前向填充为有效模式（±1）。
- 固定随机种子 20261221，按样本一次划分为训练 10,938 / 验证 1,367 / 内部留出 1,368（80%/10%/10%）。超参数和集成权重仅用验证集选择，内部留出集最后报告。
- 主指标 MAE，次指标 RMSE；全部网络的损失直接采用 L1。特征标准化统计量只来自训练划分，最终 CSV 不读取任何测试统计量或标签。
- 环境：Windows 11，20 逻辑核 CPU，32 GB RAM，无 CUDA；Python 3.12.14、NumPy 2.5.5、scikit-learn 1.10.0、PyTorch 2.16.0+cpu。
## 主结果表

| 模型 | 验证 MAE | 验证 RMSE | 内部留出 MAE |
|---|---:|---:|---:|
| 全局中位数 | 6.0896 | 7.5441 | 6.0882 |
| 有效模式条件中位数 | 4.9172 | 6.1893 | 4.8445 |
| 线性 ARX 岭回归 | 1.8314 | 2.4497 | 1.8438 |
| 非线性 ARX 岭回归（18 通道） | 1.0238 | 1.3057 | 1.0381 |
| 多输出 ExtraTrees | 3.4689 | 4.4033 | 3.4161 |
| 逐步长 HistGradientBoosting | 1.3556 | 1.7317 | 1.3631 |
| MLP（原始输入） | 1.2583 | 1.6220 | 1.2571 |
| MLP（非线性输入） | 1.1264 | 1.4241 | 1.1410 |
| 因果 GRU（原始 6 通道） | 0.6371 | 0.8107 | 0.6324 |
| 因果 GRU（工程 20 通道） | 0.6496 | 0.8277 | 0.6494 |
| 最终 GRU 集成 | 0.6333 | 0.8066 | 0.6301 |

岭回归的版本与负对照（全局中位数→模式中位数→线性 ARX→12/15/18 通道非线性 ARX；完整二次项库为负对照）见报告表 4-4 与 `results/ridge_and_baselines.json`。
## 复现

环境已经安装到本工作区 `work/pylibs`；换机器可先 `pip install -r requirements.txt`，并在项目根目录执行（代码将 `work/pylibs` 加入 `sys.path`，若不存在会退回正常环境）。必须先由 `学生包.zip` 解压得到 `extracted_student/`，并保留教师模板文件名。

```powershell
# 1) 准备固定划分与表格回归（产生 work/split.npz、results/ridge_and_baselines.json）
python code/train_ridge.py
python code/train_mlp_raw.py
python code/train_mlp_poly.py
python code/evaluate_mlp.py
python code/train_extratrees.py
python code/train_hgb.py --threads 20
# 2) GRU：原始视图训练 60 轮，最佳第 55 轮；工程视图按本交付设置为 4 线程、至多 41 轮，最佳第 39 轮
python code/train_gru.py --view raw  --seed 20261221 --threads 20
python code/train_gru.py --view phys --seed 20261222 --threads 4 --max-epochs 41
# 若使用早期原始 GRU 权重，可运行 finalize_gru_raw.py 归一化输出
# 3) 汇总、选集成权重、写 submission.csv
python code/collect_metrics.py
python code/eda_figures.py
python code/make_result_figures.py
python code/build_report.py
python code/update_toc_pages.py <初版PDF> results/page_map.json
python code/build_report.py --page-map results/page_map.json
```

`collect_metrics.py` 只做验证集权重搜索和最终写盘；预测 CSV 保留 `sample_submission.csv` 的编号与表头顺序。Word 转 PDF 可调用本环境 `document_convert`，或本机 LibreOffice 将最终 DOCX 转 PDF；目录页码由实际 PDF 回填。由于 CPU 数值非确定性，重新训练后的末位小数可能略有差异。
## 关键文件

- `code/features.py`：有效模式、18 通道工程输入、243 个因果相对特征。
- `code/train_ridge.py`：6/12/15/18 通道版本、27 通道过完备对照、基线和 test_x 重拟合。
- `code/train_gru.py`：因果 GRU 原始/工程视图、早停、最优权重和预测。
- `code/train_mlp_raw.py`、`train_mlp_poly.py`、`evaluate_mlp.py`、`train_extratrees.py`、`train_hgb.py`：机器学习对照。
- `code/collect_metrics.py`：汇总、误差诊断、集成与提交。
- `code/build_report.py`、`report_utils.py`：基于模板封面生成报告；`eda_figures.py`、`make_result_figures.py` 生成图表。
- `results/master_metrics.json`、`error_diagnostics.json`、`environment.json` 等：报告数字的唯一来源。
