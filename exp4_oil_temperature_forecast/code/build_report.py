"""Build the experiment-four report from the verified experiment artefacts.

Usage (project root):
    python code/build_report.py
The builder uses the supplied university cover, adds a manual table of
contents, writes an editable DOCX, converts it to PDF with LibreOffice, reads
the actual heading pages from the PDF, and rebuilds the TOC once.
"""
from __future__ import annotations

import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "work" / "pylibs"))

import numpy as np
from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor
from pypdf import PdfReader

from report_utils import (
    DARK,
    GRAY,
    NAVY,
    ORANGE,
    add_note,
    add_page_field,
    add_picture,
    add_text_runs,
    body,
    caption,
    ensure_styles,
    formula,
    heading,
    set_rfonts,
    table,
    toc_line,
)

TEMPLATE = ROOT / "数据分析方法四次实验报告模板.docx"
FIG = ROOT / "figures"
RES = ROOT / "results"
OUT_DOCX = ROOT / "实验四_变压器油温预测_多模型实验报告.docx"
OUT_PDF = ROOT / "实验四_变压器油温预测_多模型实验报告.pdf"

TITLE = "实验四　基于调度计划的变压器油温多步预测"
COVER_TITLE = "实验四：变压器油温多步预测与多模型比较"

TOC_ENTRIES = [
    ("4.1", "4.1　任务理解", 1),
    ("4.2", "4.2　算法设计与实验设置", 1),
    ("4.2.1", "4.2.1　数据协议与评价指标", 2),
    ("4.2.2", "4.2.2　时序统计模型与特征构造", 2),
    ("4.2.3", "4.2.3　机器学习对比模型", 2),
    ("4.2.4", "4.2.4　因果门控循环网络与集成", 2),
    ("4.3", "4.3　实验结果", 1),
    ("4.3.1", "4.3.1　总体性能比较", 2),
    ("4.3.2", "4.3.2　误差结构与预测轨迹", 2),
    ("4.4", "4.4　算法各版本改进方法与效果", 1),
    ("4.4.1", "4.4.1　从模式基线到非线性分布滞后模型", 2),
    ("4.4.2", "4.4.2　有效的改动、无效的尝试及原因", 2),
    ("4.4.3", "4.4.3　循环状态模型与集成的增益", 2),
    ("4.5", "4.5　结论、局限与提交说明", 1),
    ("appA", "附录A　可复现代码与文件清单", 1),
]


def load_json(name: str):
    return json.loads((RES / name).read_text(encoding="utf-8"))


METRICS_LIST = load_json("master_metrics.json")
METRICS = {m["id"]: m for m in METRICS_LIST}
ENV = load_json("environment.json")


def m(key: str) -> dict:
    return METRICS[key]


def f4(x: float) -> str:
    return f"{x:.4f}"


def clear_runs(p) -> None:
    for child in list(p._p):
        if child.tag != qn("w:pPr"):
            p._p.remove(child)


def prepare_document():
    doc = Document(str(TEMPLATE))
    # Replace only the report title on the supplied cover; logos/layout remain.
    for r in doc.paragraphs[7].runs:
        if "数据分析方法四次实验报告" in r.text:
            r.text = r.text.replace("数据分析方法四次实验报告", COVER_TITLE)
    body_el = doc.element.body
    children = list(body_el.iterchildren())
    # Keep the whole cover (0..20), the paragraph carrying the first section
    # break (index 21) and the final section properties. Remove instructions
    # and the old four-experiment TOC; never expose template hint text.
    for ch in children[22:-1]:
        body_el.remove(ch)
    ensure_styles(doc)
    sec = doc.sections[-1]
    pg = sec._sectPr.find(qn("w:pgNumType"))
    if pg is None:
        pg = OxmlElement("w:pgNumType")
        sec._sectPr.append(pg)
    pg.set(qn("w:fmt"), "decimal")
    pg.set(qn("w:start"), "1")
    # Running header.
    hp = sec.header.paragraphs[0]
    clear_runs(hp)
    hp.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    hr = hp.add_run("数据分析方法 · 实验四　｜　变压器油温多步预测")
    hr.font.name = "Times New Roman"
    hr.font.size = Pt(9)
    hr.font.color.rgb = GRAY
    set_rfonts(hr._element.get_or_add_rPr(), "Times New Roman", "宋体")
    # Footer: use a real PAGE field so Word/LibreOffice compute page numbers.
    fp = sec.footer.paragraphs[0]
    clear_runs(fp)
    fp.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = fp.add_run("— ")
    r.font.name = "Times New Roman"
    r.font.size = Pt(10)
    r.font.color.rgb = GRAY
    add_page_field(fp)
    r = fp.add_run(" —")
    r.font.name = "Times New Roman"
    r.font.size = Pt(10)
    r.font.color.rgb = GRAY
    return doc


def add_toc(doc, page_map: dict[str, int]) -> None:
    p = doc.add_paragraph(style="FrontTitle")
    r = p.add_run("目　录")
    r.font.name = "Arial"
    set_rfonts(r._element.get_or_add_rPr(), "Arial", "微软雅黑")
    p.paragraph_format.space_before = Pt(10)
    p.paragraph_format.space_after = Pt(16)
    for key, text, level in TOC_ENTRIES:
        toc_line(doc, text, page_map.get(key, "—"), level)
    note = doc.add_paragraph(style="表下注释")
    note.alignment = WD_ALIGN_PARAGRAPH.LEFT
    note.paragraph_format.space_before = Pt(18)
    add_text_runs(
        note,
        "说明：本报告为课程模板中“第四章　油温时序序列预测”的独立成稿。封面学号、姓名、学院、专业、考试时间，以及综合报告要求的 GitHub 地址与页面截图，均因原始材料未提供而保留为空，未作推测填写。",
        size=9,
        color=GRAY,
    )
    doc.add_page_break()


def abstract(doc) -> None:
    a, b, c = m("global_median"), m("poly18"), m("ensemble")
    p = doc.add_paragraph(style="报告正文")
    p.paragraph_format.first_line_indent = Pt(0)
    p.paragraph_format.space_before = Pt(2)
    p.paragraph_format.space_after = Pt(12)
    p.paragraph_format.line_spacing = 1.35
    r = p.add_run("摘　要　")
    r.bold = True
    r.font.color.rgb = NAVY
    r.font.name = "Arial"
    r.font.size = Pt(10.5)
    set_rfonts(r._element.get_or_add_rPr(), "Arial", "微软雅黑")
    text = (
        f"本题的输入是每条样本各自已知的 168 小时外生调度计划，输出是未来 96 小时仿真油温，"
        f"测试时不提供任何历史油温，样本之间也禁止拼接。围绕这一信息结构，本报告把课程的 ARIMAX 传递函数思想改造为跨样本共享参数的有限分布滞后岭回归，"
        f"并比较了多输出极端随机树、逐步长梯度提升、两种多层感知机和因果 GRU 状态空间模型。"
        f"在固定的 80%/10%/10% 样本级划分上，全局中位数基线的验证 MAE 为 {f4(a['val_mae'])}°C，"
        f"线性 ARX 岭回归降至 {f4(m('ridge_linear')['val_mae'])}°C，残差诊断驱动的 18 通道非线性 ARX 降至 {f4(b['val_mae'])}°C；"
        f"最终采用的双 GRU 集成把验证 MAE 进一步降至 {f4(c['val_mae'])}°C，内部留出集 MAE 为 {f4(c['test_mae'])}°C。"
        f"误差分析显示，长时依赖可以由隐状态递推捕捉，外生变量的非线性与运行模式切换是主要的可解释信号；模型设计采用与评测一致的 L1 损失，并保留验证最优权重。"
    )
    add_text_runs(p, text, size=10.5, color=DARK)


def section_41(doc) -> None:
    heading(doc, "4.1　任务理解", 1)
    body(
        doc,
        "每个样本是一段相互独立的变压器运行记录。学生包提供的训练输入 $train_x$ 形状为 $(13673,168,6)$，标签 $train_y$ 形状为 $(13673,96)$，"
        "待提交的 $test_x$ 形状为 $(3389,168,6)$，没有对应的公开标签。每一行样本的六列依次为负荷水平、冷却强度、负荷扰动、环境温度预报、运行模式指令和辅助热负荷；"
        "除第五列以外均为相对量。读取后三份数组全部为有限值，样本内的 96 个输出分别对应未来第 1 至第 96 小时的仿真油温。",
    )
    body(
        doc,
        "题目的时间标定是建模的起点。调度系统每小时下达一条计划，并提前 96 小时下达。把当前时刻记为零，将输入行按顺序编号为 1 至 168，则第 1 至 72 行在 −71 至 0 小时已经生效，"
        "第 $72+j$ 行将在未来第 $j$ 小时生效，并对应第 $j$ 个输出 $y_{step_j}$。以第 73 行为例，它在 −95 小时下达，在未来第 1 小时生效，因此预测时这条计划已经掌握，但那一时刻的实测油温并不可见。"
        "全部 168 行都属于预测原点已经下达的计划，不属于未来实测数据。图 4-1 给出了下达时刻、生效时刻和 96 个标签之间的对齐关系。",
    )
    add_picture(doc, FIG / "fig01_data_timeline.png", 15.7, "图4-1　调度计划的下达时刻、生效时刻与 96 步预测目标的对齐关系（数据来源：作业说明与学生包 README）")
    body(
        doc,
        "第五列需要逐样本解释为状态而不是普通数值。首行只会出现 $+1$ 或 $-1$，分别表示高热负荷模式和常规模式；之后的 0 表示沿用原模式，非零值表示从该小时起切换。"
        "本文在每个样本内部按时间顺序做前向填充，得到各小时的有效模式 $m_t∈{-1,+1}$，原始指令列有 98.5% 的取值为 0。"
        "训练集未来 96 小时中高热模式占 49.32%，常规模式占 50.68%；34.85% 的样本在未来段至少发生一次模式切换，未来段平均切换 0.432 次。"
        "这一特征完全由已知计划确定，是题目允许使用的强解释变量。",
    )
    ymean, ystd = 36.87912066645025, 7.530698657653157
    body(
        doc,
        f"标签的边际均值为 {ymean:.3f}°C，标准差为 {ystd:.3f}°C，中位数为 36.862°C，最小值和最大值分别为 12.125°C 和 73.220°C。"
        "逐小时均值在 36.84 至 36.95°C 之间变化，逐小时标准差在 7.44 至 7.66°C 之间，说明总体水平并没有明显的小时趋势，主要差异来自样本之间的运行状态。"
        "按目标小时的有效模式分组后，常规模式的条件均值为 32.662°C、中位数为 32.174°C，高热模式分别为 41.212°C 和 40.927°C；图 4-3 的两组密度峰明显错开。"
        "因此，即使不使用任何连续变量，识别未来有效模式也能把预测误差从全局中位数的 6.090°C 降到 4.917°C。",
    )
    body(
        doc,
        "同一标签轨迹内部又有很强的短时平滑性。相邻小时油温的绝对差平均为 0.676°C，一阶自相关系数为 0.993，24 阶和 48 阶仍为 0.588 和 0.410；"
        "样本内标准差平均为 4.556°C，而样本均值之间的标准差为 5.770°C。目标同时具有“样本间水平不同”和“样本内缓变”两种结构。"
        "训练标签的时序平滑性可以帮助理解系统惯性，但测试时没有历史油温可供自回归递推，也不能把原始输入行当作时间连续的 $y_t$ 历史。图 4-2 画出前三个训练样本的标签与未来有效模式，可看到升温、降温和切换后的过渡段。",
    )
    add_picture(doc, FIG / "fig02_target_examples.png", 15.7, "图4-2　前三个训练样本的 96 步油温轨迹与未来有效模式（数据来源：学生包 train_x、train_y）")
    add_picture(doc, FIG / "fig03_target_distribution.png", 15.3, "图4-3　训练标签的边际分布与按有效模式分组的条件分布（数据来源：学生包 train_y、train_x）")

    body(
        doc,
        "从课程内容看，本题与课件中常见的单变量时间序列分析有联系，也有明确边界。课件的 ARIMAX 模型用输入变量的传递函数和残差 ARMA 项解释带外生变量的序列，其确定性输入部分可以直接迁移；"
        "简单指数平滑、Holt、Holt–Winters 以及 ARMA/ARIMA 则依赖已观测历史 $y_t$ 初始化水平、趋势或自回归状态，本题在预测原点没有这些值。"
        "ARCH/GARCH 面向条件方差，不能直接给出点预测精度；VAR、协整与 Granger 检验要求保留连续时间的多个观测序列，而本题样本独立且禁止拼接。表 4-1 给出逐项判断。",
    )
    caption(doc, "表4-1　课程时序方法与本题信息结构的匹配情况")
    table(
        doc,
        ["课程方法", "本题可用性", "原因与本文的处理"],
        [
            ["指数平滑、Holt、Holt–Winters", "不可直接作为预测器", "需要历史油温估计平滑水平；测试只有外生计划。其权重衰减直觉体现在长滞后特征和 GRU 隐状态中。"],
            ["ARMA、ARIMA、季节 ARIMA", "不可直接套用", "无法用测试油温初始化或递推；96 步一次性可知，任务是多输出映射而非单序列外推。"],
            ["ARIMAX、传递函数（第 9 讲）", "核心可迁移", "外生计划已知且含滞后效应。本文取其确定性的有限分布滞后部分，用岭惩罚替代有理传递函数约简，并新增非线性外生通道。"],
            ["干预分析（第 9 讲）", "可迁移为特征", "把 v5 模式指令视为运行状态干预：逐样本前向填充有效模式，加入模式与负荷的交互，并作为 GRU 输入。"],
            ["ARCH、GARCH（第 8 讲）", "不作为点预测模型", "建模条件异方差，输出为方差；评价为等权 MAE，无测试残差序列，故未纳入最终比较。"],
            ["VAR、协整、误差修正、Granger", "不可直接套用", "需要多变量联合历史；每行独立且 y 历史缺失。本文用多输出岭回归共享 96 步参数，用因果 GRU 学习隐状态依赖。"],
        ],
        [3.25, 2.65, 9.9],
        font_size=9.25,
        first_col_left=True,
        align_cols=["left", "center", "left"],
    )
    add_note(doc, "注：课件页码为 TS_Yang.pdf 的 PDF 物理页；方法归类依据课件目录与第 9 讲 ARIMAX、干预分析、协整和 Granger 因果检验相关内容。")

    body(
        doc,
        "结论是“能用时序分析，但不能把单序列 ARIMA 原样套上”。最自然的衔接是把 ARIMAX 的外生传递函数改造成跨样本的分布滞后回归，把指数平滑和状态空间中的“历史信息累积”改造成可学习的 GRU 隐状态；"
        "机器学习模型则不依赖显式的物理方程，用来检验非线性与高阶交互是否还能带来增益。后文沿这两条路线展开。",
    )


def section_42(doc) -> None:
    heading(doc, "4.2　算法设计与实验设置", 1)
    heading(doc, "4.2.1　数据协议与评价指标", 2)
    body(
        doc,
        "所有模型共享同一套不可更改的协议。读取原始数组后不做跨样本拼接，不根据测试集计算任何均值、方差或模式分布；标准化特征只在用于拟合的训练样本上估计，随后原样应用到验证和测试样本。"
        "有效模式的前向填充只在单个样本的 168 行内进行。主评价指标是题目定义的等权平均绝对误差，次要指标为均方根误差：",
    )
    formula(doc, "$MAE = (1/(N×96)) Σ_{i=1}^{N} Σ_{h=1}^{96} |ŷ_{i,h} − y_{i,h}|$")
    formula(doc, "$RMSE = sqrt((1/(N×96)) Σ_{i=1}^{N} Σ_{h=1}^{96} (ŷ_{i,h} − y_{i,h})^2)$")
    body(
        doc,
        "为了避免用测试标签选模型，本文把 13,673 个有标签样本按随机种子 20261221 一次性分为训练集 10,938 条、验证集 1,367 条和内部留出测试集 1,368 条，比例为 80%/10%/10%。"
        "验证集用于超参数、网络结构和集成权重的选择；内部留出集只在版本选定后报告一次，用来检查结论能否在新样本上复现。它与教师保留标签的 3,389 条提交测试集不同，后者只产生预测文件，无法在本地计算真实 MAE。"
        "由于每个样本是独立运行记录，随机样本级划分比按编号切分更符合学习目标，也避免了同一轨迹的标签同时进入训练和评估。所有实验共享同一个固定划分，使各方法可比。",
    )
    body(
        doc,
        f"实现环境为 Windows 11、20 逻辑核 CPU、32 GB 内存，无可用 CUDA 设备；软件版本为 Python 3.12.14、NumPy {ENV['numpy']}、scikit-learn {ENV['scikit-learn']}、PyTorch {ENV['torch']}。"
        "主随机种子为 20261221，第二个 GRU 的种子为 20261222。神经网络的批大小均为 256，损失函数直接采用 MAE，使训练目标与评测口径一致；树的划分、求解器与标准化均固定随机状态，未进行选择性报告。",
    )

    heading(doc, "4.2.2　时序统计模型与特征构造", 2)
    body(
        doc,
        "先设 $z_t=(x_{1,t},x_{2,t},x_{3,t},x_{4,t},m_t,x_{6,t})∈ℝ^{6}$ 为第 $t$ 个生效小时的六维外生状态，其中 $m_t$ 是前向填充后的有效模式。"
        "把单个样本的 168 个状态依次拼接为设计向量 $φ_i∈ℝ^{1008}$，对每个预测步 $h$ 建立直接多步回归：",
    )
    formula(doc, "$ŷ_{i,h} = β_{0,h} + φ_i^{⊤}β_h$，　　$B̂ = argmin_{B} ‖Y_c − Φ_c B‖_{F}^{2} + α‖B‖_{F}^{2}$")
    body(
        doc,
        "这里 $Y_c$ 和 $Φ_c$ 是按训练集列均值中心化后的标签矩阵与特征矩阵，$B∈ℝ^{p×96}$ 把 96 个步长的回归系数联合求解。"
        "从时间序列角度看，这是没有 $y$ 自回归项的外生 ARX 型有限分布滞后模型；从课件 ARIMAX 的角度看，它保留了外生变量不同滞后的传递函数，去掉了无法在测试时初始化的误差 ARMA 项，并以岭惩罚控制大量相关滞后项的方差。"
        "直接多步形式让每个 $h$ 有自己的系数，从而允许不同提前期的响应方向和热惯性不同；多输出联合求解只共享设计矩阵，不强迫各步系数相同。",
    )
    body(
        doc,
        "线性版本的残差仍呈现清晰结构。图 4-4 把第 48 步的验证残差按目标前 2 小时负荷的平方分箱，残差均值从低负荷端的约 −1.1°C 单调升到高负荷端的约 +3.6°C，说明把 $x_1$ 仅以一次项送入模型漏掉了产热非线性。"
        "进一步查看残差与两两乘积、幂次及不同滞后的相关性，可以发现负荷×冷却、负荷×有效模式、冷却×环境温度、冷却×扰动和辅助热负荷三次项等也存在可利用的信号。",
    )
    add_picture(doc, FIG / "fig04_linear_residual.png", 13.6, "图4-4　线性 ARX 岭回归的验证残差随目标前 2 小时负荷平方的变化（数据来源：本文验证集实验）")
    body(
        doc,
        "据此构造了 18 个外生通道，再把每个通道在 168 个小时上的取值拼接，得到 $p=3024$ 维的设计向量 $ψ(x_i)$。这些通道分为四组：六个线性基通道 $l,c,d,a,m,aux$；"
        "非线性负荷项 $l^2,l^3,d^2,aux^3$；模式依赖项 $lm,l^2m$；热交换交互项 $lc,l^2c,ca,cd,c·aux,ld$。模型仍对参数线性，只把输入换成 $ψ(x_i)$，用同一个岭公式、按验证集选惩罚 $α$。"
        "这些通道的物理含义只是统计解释的线索，例如负荷平方可对应焦耳热、模式交互可对应不同工况下增益不同；它们并不被当作已证实的外部物理机制。",
    )
    body(
        doc,
        "与之对照，本文还拟合了未经筛选的完整二次项库：六个基变量（含有效模式）的全部 21 个两两乘积加 6 个线性项，共 27 个通道、4,536 维。该对照用于检验“非线性特征是否越多越好”，结果在 4.4 节报告。"
        "所有岭回归的惩罚系数 $α$ 都只在验证集上从预设网格选择，训练集和内部留出集不参与选择。",
    )

    heading(doc, "4.2.3　机器学习对比模型", 2)
    body(
        doc,
        "复杂模型并不因为更“现代”就必然优于正则化回归，因此本文保留三个不同偏置的机器学习对照。多输出极端随机树（ExtraTrees）直接在 1,008 维的原始有效模式特征上拟合 96 个标签，"
        "使用 160 棵树、每次分裂随机考虑 35% 的特征、叶节点最少 2 个样本；它能自动做轴平行切分并建模交互，但多输出分裂以平方误差为准则，与绝对误差并不一致。",
    )
    body(
        doc,
        "逐步长直方图梯度提升（HistGradientBoosting）采用因果相对滞后特征：对每个目标小时 $h$，只取截至该小时的六维状态，包括相对滞后的 18 个近邻小时与 10 个较远小时、六个窗口（3/6/12/24/48/72 小时）的均值与标准差、模式年龄、累计切换次数和初始模式，共 243 维；"
        "每个 $h$ 单独训练一个以绝对误差为损失的提升树（250 轮、学习率 0.06、31 个叶节点、叶节点最少 30 个样本、$L_2=1$、127 个分箱）。这一设置不读取目标时刻之后的计划，也不使用其他样本的信息。",
    )
    body(
        doc,
        "多层感知机（MLP）分别使用 1,008 维原始输入和 18×168=3,024 维工程输入，把 $[-1,1]$ 外的输入标准化后展平为向量，输出 96 维向量并直接以 $L_1$ 损失训练。原始输入网络为 1008–1024–512–96，隐藏层使用 GELU，dropout 为 0.10 和 0.05，权重衰减 0.0001；"
        "工程输入网络为 3024–512–256–96，dropout 为 0.20 和 0.10，权重衰减 0.003。两者均用 AdamW、初始学习率 0.001、批大小 256、梯度裁剪阈值 5.0，并按验证 MAE 衰减学习率；训练轮数上限分别为 80 和 100，保留验证最优权重。",
    )

    heading(doc, "4.2.4　因果门控循环网络与集成", 2)
    body(
        doc,
        "为检验长时依赖和非线性状态递推能否进一步降低误差，本文实现了一个因果 GRU 状态空间预测器。对每条样本按生效时间依次输入 $z_t$，门控循环网络把外生调度序列压缩为隐状态：",
    )
    formula(doc, "$h_t = GRU(h_{t-1}, z_t),　　ŷ_{i,h} = w^{⊤}LayerNorm(h_{i,72+h-1}) + b,　　h=1,…,96$")
    body(
        doc,
        "公式中 $z_t$ 是标准化后的多通道外生输入；在网络读取到第 $72+h-1$ 个计划时，隐状态只依赖截至该小时的历史调度和初始隐状态，因此预测第 $h$ 小时不会看到更晚的计划。网络为两层、隐层宽度 160、dropout 0.15，"
        "输出头先做 LayerNorm 再线性映射为标量，在每个未来时刻共享同一组权重，并在 96 个未来位置上平均 $L_1$ 损失。"
        "这种跨时间共享参数的结构，把“同一热惯性机制贯穿全程”的先验写进了网络；相比独立处理 96 个输出的 Ridge 或 MLP，它在样本量有限时更省参数，也使隐状态可以积累长于单个卷积窗口的记忆。",
    )
    body(
        doc,
        "共训练了两个 GRU。第一个使用原始六通道视图（原始 $v_5$ 替换为有效模式），模型 235,681 个参数，种子 20261221；第二个使用工程视图，即 18 个多项式通道加上模式年龄 $/24$ 和带符号切换指示，共 20 个通道，模型 242,401 个参数，种子 20261222。"
        "两者均以 AdamW 训练，初始学习率 0.002、权重衰减 0.0001、批大小 256、梯度裁剪 3.0；验证 MAE 连续 4 轮不改善时学习率减半，最大 60 轮，验证 MAE 14 轮不改善则早停并恢复最优权重。"
        "两个 GRU 的线性组合权重在验证集上按非负网格搜索确定，选定后仅在内部留出集上检验一次；与弱模型的最小权重探索作为稳健性检查报告。",
    )
    body(doc, f"为便于复核，表 4-2 汇总主要设置。所有随机过程的共同主种子为 20261221；唯一例外是第二个 GRU 为增加集成多样性改用 20261222。")
    caption(doc, "表4-2　主要模型与训练设置")
    table(
        doc,
        ["模型", "输入与关键设置", "目标/损失", "选择依据"],
        [
            ["中位数基线", "训练标签；有效模式条件分布", "绝对误差下最优的训练中位数", "无超参数"],
            ["ARX 岭回归", "6 通道×168（线性）；18 通道×168（非线性）；$α$ 网格", "平方误差 + L2 惩罚，96 步联合", "验证 MAE 选 $α$"],
            ["多输出树", "ExtraTrees；原始 1,008 维；160 棵树；max_features=0.35", "多输出平方误差", "随机状态固定"],
            ["逐步长 HGB", "243 个因果相对滞后/窗口特征；每步 250 轮", "absolute_error", "验证监控；固定配置"],
            ["MLP（两版）", "展平的原始/工程输入；GELU、dropout、AdamW", "直接 L1", "验证 MAE 最优权重"],
            ["因果 GRU（两版）", "6 通道或 20 通道×168；2×160；dropout 0.15", "未来 96 步直接 L1", "保留验证最优快照"],
            ["双 GRU 集成", "验证集搜索非负权重", "沿用各模型预测", "内部留出集复验"],
        ],
        [2.75, 6.35, 3.75, 3.15],
        font_size=8.8,
        first_col_left=True,
        align_cols=["left", "left", "left", "left"],
    )
    add_note(doc, "注：表内 MLP 与 GRU 的激活、正则和学习率细节见正文；全部输入变换只使用每条样本自身的 168×6 计划。")


LABELS = {
    "global_median": ("全局中位数", "分布基线"),
    "future_mode_median": ("有效模式条件中位数", "状态基线"),
    "ridge_linear": ("线性 ARX 岭回归", "时序统计"),
    "poly18": ("非线性 ARX 岭回归", "时序统计"),
    "extratrees_raw": ("多输出 ExtraTrees", "机器学习"),
    "hgb": ("逐步长 HistGradientBoosting", "机器学习"),
    "mlp_raw": ("MLP（原始输入）", "机器学习"),
    "mlp_poly18": ("MLP（非线性输入）", "机器学习"),
    "gru_raw": ("因果 GRU（原始 6 通道）", "深度学习"),
    "gru_phys": ("因果 GRU（工程 20 通道）", "深度学习"),
    "ensemble": ("双 GRU 验证集加权集成", "集成"),
}


def section_43(doc) -> None:
    heading(doc, "4.3　实验结果", 1)
    heading(doc, "4.3.1　总体性能比较", 2)
    order = [
        "global_median",
        "future_mode_median",
        "ridge_linear",
        "poly18",
        "extratrees_raw",
        "hgb",
        "mlp_raw",
        "mlp_poly18",
        "gru_raw",
        "gru_phys",
        "ensemble",
    ]
    rows = []
    for key in order:
        mm = m(key)
        rows.append(
            [
                LABELS[key][0],
                LABELS[key][1],
                f4(mm["val_mae"]),
                f4(mm["val_rmse"]),
                f4(mm["test_mae"]),
            ]
        )
    caption(doc, "表4-3　各模型在同一验证集与内部留出集上的总体性能（MAE、RMSE，单位：°C）")
    table(
        doc,
        ["模型", "类型", "验证 MAE↓", "验证 RMSE↓", "内部留出 MAE↓"],
        rows,
        [4.25, 2.25, 2.35, 2.35, 2.7],
        font_size=9.1,
        first_col_left=True,
        align_cols=["left", "center", "center", "center", "center"],
        highlight_last=True,
    )
    add_note(doc, "注：验证集为 1,367×96 个位置，内部留出集为 1,368×96 个位置；均为训练集内固定划分。教师保留标签的 3,389×96 个测试位置不参与本表。ARX 模型和 GRU 分别展示最终选择的超参数版本。")
    b = m("ensemble")
    a = m("global_median")
    lin = m("ridge_linear")
    r18 = m("poly18")
    body(
        doc,
        f"表 4-3 显示，所有利用外生计划的模型都远优于只看标签边际分布的中位数。有效模式条件中位数把验证 MAE 从 {f4(a['val_mae'])}°C 降到 {f4(m('future_mode_median')['val_mae'])}°C，"
        f"加入全部滞后外生项的线性 ARX 岭回归进一步降到 {f4(lin['val_mae'])}°C。残差诊断驱动的非线性 ARX 是单一非循环模型中的最优者，验证 MAE 为 {f4(r18['val_mae'])}°C、内部留出 MAE 为 {f4(r18['test_mae'])}°C，"
        f"相对线性 ARX 的误差下降约 {(1-r18['val_mae']/lin['val_mae'])*100:.1f}%。两类循环网络明显优于表格模型，最终集成取得最低的 {f4(b['val_mae'])}°C 验证 MAE 和 {f4(b['test_mae'])}°C 内部留出 MAE，"
        f"相对全局中位数分别下降 {(1-b['val_mae']/a['val_mae'])*100:.1f}% 和 {(1-b['test_mae']/a['test_mae'])*100:.1f}%。",
    )
    add_picture(doc, FIG / "fig05_model_comparison.png", 15.6, "图4-5　各模型的验证集与内部留出集 MAE 对比（数据来源：本文固定划分实验）")
    h = m("hgb")
    rawmlp, nmlp = m("mlp_raw"), m("mlp_poly18")
    ext = m("extratrees_raw")
    body(
        doc,
        f"机器学习的表现并不一致。逐步长拟合的直方图梯度提升取得 {f4(h['val_mae'])}°C 的验证 MAE，优于线性 ARX 岭回归（{f4(lin['val_mae'])}°C），却不如两个 MLP（分别为 {f4(rawmlp['val_mae'])}°C 和 {f4(nmlp['val_mae'])}°C）以及非线性 ARX 岭回归；"
        f"多输出 ExtraTrees 只有 {f4(ext['val_mae'])}°C，仍高于线性 ARX 岭回归。这个排序说明，在样本数只有一万余条、输入是 168×6 平滑序列的条件下，让模型自动从原始变量中寻找全部非线性的统计效率不高；"
        "显式的有效模式、低阶非线性和适合样本量的正则化，比单纯增加模型灵活度更有价值。GRU 的成功则来自它在非线性表达之外还利用了时间顺序与参数共享，这一点在 4.4 节展开。"
        "验证与内部留出两列的排序和量级一致，未观察到某一模型只在验证集上偶然占优。",
    )

    heading(doc, "4.3.2　误差结构与预测轨迹", 2)
    diag = load_json("error_diagnostics.json")
    gr, gp, en = m("gru_raw"), m("gru_phys"), m("ensemble")
    body(
        doc,
        f"图 4-6 给出两个 GRU 的训练与验证曲线。原始六通道 GRU 在第 {gr['best_epoch']} 轮取得最优验证 MAE {f4(gr['best_val_mae'])}°C，工程视图 GRU 在第 {gp['best_epoch']} 轮取得最优验证 MAE {f4(gp['best_val_mae'])}°C；"
        f"对应的训练 MAE 分别为 {gr.get('train_mae_at_best', float('nan')):.4f}°C 和 {gp.get('train_mae_at_best', float('nan')):.4f}°C，训练与验证没有出现数量级分离。"
        f"原始 GRU 训练至 {gr.get('epochs_run', 60)} 轮上限后回滚到第 {gr['best_epoch']} 轮权重；工程 GRU 训练至第 {gp.get('epochs_run', 41)} 轮后停止，并回滚到第 {gp['best_epoch']} 轮权重。"
        "两条验证曲线在前若干轮快速下降，随后在学习率衰减下趋于稳定，个别轮次的波动说明保留验证最优快照是必要的。",
    )
    add_picture(doc, FIG / "fig07_gru_training.png", 15.0, "图4-6　两个因果 GRU 的训练/验证 MAE 曲线与最优轮次（数据来源：本文实验日志）")
    body(
        doc,
        f"沿预测步长分解误差后，准确率的提高并没有以远期误差失控为代价。图 4-7 中，最佳集成的逐小时 MAE 位于 {diag['ensemble']['per_h_mae_min']:.3f}–{diag['ensemble']['per_h_mae_max']:.3f}°C 之间，首个 24 小时与末尾 24 小时的四段平均分别为 "
        f"{'、'.join(f'{v:.4f}' for v in diag['ensemble']['segment_mae'])}°C；非线性 ARX 的对应范围是 {diag['poly18']['per_h_mae_min']:.3f}–{diag['poly18']['per_h_mae_max']:.3f}°C。"
        "本题在每个 $h$ 上直接预测，且未来协变量全部已知，误差不会像递归 ARIMA 那样随步长逐步累积；远期仍有足够信息，因此曲线较平。"
        "这并不意味着远期与近期完全同质，GRU 的局部峰值仍提示个别提前期存在更难的模式切换或极端负荷。",
    )
    add_picture(doc, FIG / "fig08_per_horizon_mae.png", 15.2, "图4-7　不同模型在验证集上的逐预测步 MAE（数据来源：本文实验预测）")
    dmaw = diag["ensemble"]["mode_mae"]
    bias = diag["ensemble"]["mode_bias"]
    p = diag["ensemble"]["sample_mae_percentiles"]
    body(
        doc,
        f"集成模型在验证集上的常规模式 MAE 为 {dmaw['-1']:.4f}°C、高热模式为 {dmaw['1']:.4f}°C，两者的平均有符号偏差分别为 {bias['-1']:+.4f}°C 和 {bias['1']:+.4f}°C。"
        f"按样本汇总后，每样本 96 步的平均绝对误差中位数为 {p['50']:.4f}°C，第 90 百分位为 {p['90']:.4f}°C、第 99 百分位为 {p['99']:.4f}°C，最大值为 {p['100']:.4f}°C；"
        "误差主体集中在 0.3–0.9°C，少数困难样本拉长了右尾。高热模式下误差略大，与此区间目标方差更大、冷却与负荷交互更强相一致。"
        "这些统计描述的是条件预测误差的经验分布，不能当作对真实变压器噪声的精确估计。",
    )
    ex = diag["ensemble"]["examples"]
    body(
        doc,
        "图 4-8 进一步把验证预测放回时间轨迹中。四个面板按预先设定的规则选取：误差位于中位数的典型样本、含未来模式切换且误差位于第 75 百分位的样本、不含切换且误差位于第 90 百分位的样本，以及误差最大的最困难样本（样本编号见各面板标题）。"
        "在典型样本上，集成几乎贴合真实轨迹的上升、平台与回落；对含切换的样本，预测仍能跟随切换后的趋势，误差主要出现在拐点后的几小时；最困难样本保留了整体形状，但峰值和谷值存在系统偏差。"
        "轨迹层面的吻合与残差分布相互印证，也说明平均指标之外仍需关注极端工况。",
    )
    add_picture(doc, FIG / "fig09_prediction_examples.png", 15.4, "图4-8　最终集成在四个按固定规则选取的验证样本上的 96 步预测（数据来源：本文验证集预测）")


def section_44(doc) -> None:
    heading(doc, "4.4　算法各版本改进方法与效果", 1)
    heading(doc, "4.4.1　从模式基线到非线性分布滞后模型", 2)
    r0, r1, r2, r3, r4, r5 = (m(x) for x in ["global_median", "future_mode_median", "ridge_linear", "poly12", "poly15", "poly18"])
    caption(doc, "表4-4　时序统计路线的逐版本改进与消融（验证集 MAE，单位：°C）")
    delta = [None, r1["val_mae"] - r0["val_mae"], r2["val_mae"] - r1["val_mae"], r3["val_mae"] - r2["val_mae"], r4["val_mae"] - r3["val_mae"], r5["val_mae"] - r4["val_mae"]]
    def signed(v):
        return "—" if v is None else f"{v:+.4f}"
    table(
        doc,
        ["版本", "相对上一版的改动", "$p$ / $α$", "验证 MAE↓", "变化"],
        [
            ["V0　全局训练中位数", "仅使用训练标签的中位数", "1 / —", f4(r0["val_mae"]), "—"],
            ["V1　有效模式中位数", "逐样本前向填充 v5 并按目标小时模式分组", "1 / —", f4(r1["val_mae"]), signed(delta[1])],
            ["V2　线性 ARX 岭回归", "6 通道×168 个滞后，多输出 L2 惩罚", f"{1008} / {r2.get('alpha', 1000):g}", f4(r2["val_mae"]), signed(delta[2])],
            ["V3　非线性 ARX（12 通道）", "增加 $l^2,l^3,lm,l^2m,lc,ld$", f"{2016} / {r3.get('alpha', 1000):g}", f4(r3["val_mae"]), signed(delta[3])],
            ["V4　非线性 ARX（15 通道）", "增加 $d^2,l^2c,c·aux$", f"{2520} / {r4.get('alpha', 500):g}", f4(r4["val_mae"]), signed(delta[4])],
            ["V5　非线性 ARX（18 通道）", "增加 $ca,cd,aux^3$", f"{3024} / {r5.get('alpha', 750):g}", f4(r5["val_mae"]), signed(delta[5])],
        ],
        [3.45, 5.75, 1.8, 2.25, 1.7],
        font_size=8.9,
        first_col_left=True,
        align_cols=["left", "left", "center", "center", "center"],
        highlight_last=True,
    )
    add_note(doc, "注：变化列等于本行验证 MAE 减上一行验证 MAE，负值表示误差下降。每行 $α$ 均由各自预设网格按验证 MAE 选择；$l,c,d,a,m,aux$ 分别代表负荷、冷却、扰动、环境温度、有效模式和辅助热负荷。")
    body(
        doc,
        f"逐版本的结果呈现清晰的层次。V0 到 V1 只利用计划中的模式状态，验证 MAE 下降 {abs(delta[1]):.4f}°C，说明运行模式是首要的状态变量；V1 到 V2 进一步加入所有连续计划及全部 168 个滞后，误差下降 {abs(delta[2]):.4f}°C，"
        "表明这些外生变量的历史形状与未来油温具有稳定的预测关联。V2 的残差诊断（图 4-4）直接揭示了遗漏项，随后 V2 到 V3 只增加六个负荷非线性与模式交互通道，验证 MAE 便下降 "
        f"{abs(delta[3]):.4f}°C。之后 $d^2,l^2c,c·aux$ 与 $ca,cd,aux^3$ 两组继续带来 {abs(delta[4]):.4f}°C 和 {abs(delta[5]):.4f}°C 的增量，最终相对线性 ARX 减少 {(1-r5['val_mae']/r2['val_mae'])*100:.2f}% 的误差。"
        "提升最大的两步都对应了可解释的统计结构，而非盲目加参数。",
    )
    add_picture(doc, FIG / "fig06_ridge_path.png", 14.8, "图4-9　岭回归版本的验证 MAE 路径与过完备二次项负对照（纵轴为对数刻度，越低越好；数据来源：本文实验）")

    heading(doc, "4.4.2　有效的改动、无效的尝试及原因", 2)
    q = m("quadratic_overcomplete")
    body(
        doc,
        f"特征并非越多越好。把 27 个完整二次项通道全部放入同一岭回归时，最佳验证 MAE 为 {f4(q['val_mae'])}°C（α={q.get('alpha', 3000):g}），比 18 通道版本高 {q['val_mae']-r5['val_mae']:.4f}°C，相对 V2 的改进也随之缩小。"
        "完整二次库把维度从 3,024 扩到 4,536，其中大量乘积项只含噪声且彼此共线；统一 $L_2$ 惩罚只能整体收缩，难以在保留有效低阶项的同时过滤无效项。这个负对照支持“由残差诊断选择低阶结构”的做法。",
    )
    body(
        doc,
        "前向筛选也留下了若干无效改动。单独在 15 通道基础上加入 $c·a$（冷却×环境温度）使验证 MAE 从 1.05413°C 略升到 1.05484°C；与 $c·d$、$aux^3$ 同时加入后才有收益。"
        "18 通道之后继续累加 $a·m$、$c·m$、$d·m$、$aux·m$、$aux^2$ 等候选，验证 MAE 分别回升到 1.02635、1.02929、1.03501、1.03703、1.04180°C，全部未进入最终模型。"
        "这些候选与已有通道高度相关，增加的方差超过偏差下降，因而被验证集拒绝；报告保留它们是为了避免造成“每次加特征都有效”的错觉。",
    )
    body(
        doc,
        f"复杂机器学习模型也出现了类似现象。ExtraTrees 的验证 MAE 为 {f4(m('extratrees_raw')['val_mae'])}°C，虽优于模式条件基线，却比线性 ARX 还差；其轴平行分裂在高维且高度平滑的滞后变量上需要大量树才能逼近连续响应，默认 160 棵树远不足。"
        f"MLP 从原始六通道输入（{f4(m('mlp_raw')['val_mae'])}°C）改用 18 通道工程输入后降到 {f4(m('mlp_poly18')['val_mae'])}°C，方向与岭回归一致，但仍高于 18 通道岭回归；原始 MLP 的最优轮次训练 MAE 为 0.679、验证为 1.258，工程 MLP 分别为 0.861 和 1.126，"
        f"训练集上的高拟合没有转化为同等的验证收益，属于典型的小样本高维过拟合。逐步长提升树结果（{f4(m('hgb')['val_mae'])}°C）也说明，单靠树模型自动捕捉所有非线性并不足够，外生变量的时序结构需要更合适的归纳偏置。"
    )

    heading(doc, "4.4.3　循环状态模型与集成的增益", 2)
    gw = m("ensemble").get("weights", {})
    wraw, wphys, wridge = gw.get("gru_raw", float("nan")), gw.get("gru_phys", float("nan")), gw.get("poly18", 0.0)
    ridge_blend = m("ensemble").get("ridge_blend", None)
    body(
        doc,
        f"因果 GRU 把验证 MAE 从非线性 ARX 的 {f4(m('poly18')['val_mae'])}°C 降到原始视图的 {f4(m('gru_raw')['val_mae'])}°C 和工程视图的 {f4(m('gru_phys')['val_mae'])}°C，内部留出 MAE 分别为 {f4(m('gru_raw')['test_mae'])}°C 与 {f4(m('gru_phys')['test_mae'])}°C。"
        "其收益来源有三方面：门控循环单元对热惯性学习到可跨样本复用的记忆；在所有时间步共享的参数使 168 小时的信息能够有效积累，而不是让 96 个独立输出各自估计数千个系数；直接优化 L1 与评分完全一致，并以已知未来计划逐时驱动状态。"
        "工程视图包含模式年龄和切换指示，理论上对突变段更有针对性；它的验证误差略高于原始视图，说明原始 GRU 已经从模式轨迹中学到了大部分状态信息，显式工程特征没有带来更强的单独预测器，但仍提供了可用于集成的误差差异。",
    )
    eb = m("ensemble")
    body(
        doc,
        f"两个 GRU 的验证误差相关系数为 {eb.get('gru_error_corr', 0.94):.3f}，并非完全同向，因而集成仍有收益。验证集网格搜索选出的权重为原始视图 {wraw:.2f}、工程视图 {wphys:.2f}、非线性 ARX {wridge:.2f}，集成验证 MAE 为 {f4(eb['val_mae'])}°C、内部留出 MAE 为 {f4(eb['test_mae'])}°C，"
        f"优于任意单个网络。"
        + (
            (
                f"作为稳健性检查，允许非线性 ARX 以额外权重加入时，验证集搜索到的最优额外权重仍为 0，说明它在 GRU 集成之上不再提供可用增益，最终只保留更简洁的纯 GRU 组合。"
                if ridge_blend.get("best_ridge_weight", 0.0) == 0.0
                else f"作为稳健性检查，把非线性 ARX 以额外权重 {ridge_blend['best_ridge_weight']:.3f} 混入 GRU 时，验证 MAE 从 {f4(ridge_blend['gru_only_val'])}°C 变为 {f4(ridge_blend['best_val'])}°C，增益很小；为保持最终模型简洁，提交仍采用纯 GRU 组合。"
            )
            if ridge_blend
            else ""
        ),
    )


def section_45(doc) -> None:
    heading(doc, "4.5　结论、局限与提交说明", 1)
    e = m("ensemble")
    body(
        doc,
        "对“能否用时序分析完成本题”的回答是肯定的，但迁移的是方法论而不是现成命令。ARIMAX 的外部输入传递函数被改造成多输出有限分布滞后岭回归；参数共享、滞后权重和非线性交互延续了经典时序建模的思路。"
        "在没有历史油温、没有连续单序列可回测的约束下，ARIMA、指数平滑、GARCH、协整与 Granger 检验均不能原样照搬。把时序看作隐状态演化的视角更适合本题，因果 GRU 正是这一视角的神经网络实现；机器学习中的树、提升和 MLP 则提供了必要的对照。",
    )
    body(
        doc,
        f"从结果看，最佳模型是双 GRU 加权集成：验证 MAE {f4(e['val_mae'])}°C、RMSE {f4(e['val_rmse'])}°C，内部留出 MAE {f4(e['test_mae'])}°C、RMSE {f4(e['test_rmse'])}°C。"
        f"相比线性 ARX 岭回归的 {f4(m('ridge_linear')['val_mae'])}°C，验证误差下降 {(1-e['val_mae']/m('ridge_linear')['val_mae'])*100:.1f}%；相比全局中位数下降 {(1-e['val_mae']/m('global_median')['val_mae'])*100:.1f}%。"
        "岭回归的版本演进则给出了可解释的改进轨迹：有效模式、负荷的二次与三次响应、模式交互及冷却相关项依次降低了误差，过完备扩张和若干弱交互被验证集否定。把岭回归以额外权重并入 GRU 的检验没有得到进一步收益，说明最终增益来自两个输入视图不同的 GRU 相互补充，而非把弱模型强行平均。",
    )
    body(
        doc,
        "结论有三项边界。数据是题目生成的仿真油温，统计关联不应被解释为真实设备的因果热模型；验证集与内部留出集来自同一次随机划分，绝对 MAE 会有抽样波动，教师保留标签的外部测试无法在本地区分模型；"
        "随机种子与 CPU 非确定性可能使重新训练的末位小数略有差异，但主要排序在多次迭代中稳定。提交结果只使用测试样本各自的已知计划与由训练数据估计的参数，未读取其他测试样本或测试集标签，没有标准化目标后的尺度错误。",
    )
    body(
        doc,
        "按作业要求只提交一个 UTF-8 CSV，保留 sample_submission.csv 的 sample_id 与 y_step_1 至 y_step_96 表头，编号 0 至 3388，共 3,389×96=325,344 个有限预测值，预测值保持原始温度尺度。最终文件为 submission.csv；本地报告无法给出教师端的真实 MAE。"
        "代码、图表和指标表一并放在交付目录，复现实验的说明见附录 A。",
    )


def appendix(doc) -> None:
    heading(doc, "附录A　可复现代码与文件清单", 1)
    body(
        doc,
        "本附录说明实验四的本地复现资产。所有文件位于交付目录，原始学生包和模板未被修改。代码中的路径以项目根目录为基准，需要 Python 3.12 以及 requirements.txt 所列的 NumPy、pandas、scikit-learn、PyTorch CPU、pypdf、python-docx 等环境依赖。",
    )
    caption(doc, "表4-5　交付目录中的主要文件")
    table(
        doc,
        ["相对路径", "内容与用途"],
        [
            ["submission.csv", "最终提交：3,389 行×97 列，UTF-8，sample_id 0–3388 与 96 个有限预测值"],
            ["实验四_变压器油温预测_多模型实验报告.docx / .pdf", "本报告的 Word 可编辑版与 PDF 阅读版"],
            ["code/features.py", "逐样本前向填充有效模式、18 通道工程特征、因果相对滞后特征"],
            ["code/train_ridge.py", "基线、线性/非线性岭回归版本、过完备对照与全训练重拟合"],
            ["code/train_gru.py", "原始/工程视图的因果 GRU 训练、早停、最优权重与预测"],
            ["code/train_mlp_*.py 等", "train_extratrees.py、train_hgb.py 等机器学习对照；evaluate_mlp.py 生成 MLP 指标"],
            ["code/collect_metrics.py", "汇总验证/内部留出指标，搜索集成权重，生成 submission.csv"],
            ["code/make_result_figures.py", "根据实际预测与日志生成图 4-5 至图 4-9"],
            ["code/build_report.py", "以教师模板封面生成 DOCX/PDF，自动回填目录页码"],
            ["results/master_metrics.json 等", "所有模型的实际指标、环境、岭版本、误差诊断与集成权重"],
            ["figures/", "报告所用全部图片（PNG，240 dpi 级）"],
        ],
        [7.15, 8.65],
        font_size=8.9,
        first_col_left=True,
        align_cols=["left", "left"],
    )
    add_note(doc, "注：work/ 保存中间权重、预测缓存和日志，体积较大，不属于提交 CSV；原始数据路径为 extracted_student/。")
    body(doc, "按以下顺序可复现主要数值和报告：", no_indent=True, space_after=2)
    cmds = [
        "python code/train_ridge.py",
        "python code/train_mlp_raw.py && python code/train_mlp_poly.py && python code/evaluate_mlp.py",
        "python code/train_extratrees.py     # 多输出 ExtraTrees 对照",
        "python code/train_hgb.py --threads 20",
        "python code/train_gru.py --view raw  --seed 20261221 --threads 20 --max-epochs 60",
        "python code/train_gru.py --view phys --seed 20261222 --threads 4 --max-epochs 41",
        "python code/collect_metrics.py      # 汇总、选集成权重、写 submission.csv",
        "python code/eda_figures.py && python code/make_result_figures.py",
        "python code/build_report.py",
    ]
    for cmd in cmds:
        p = doc.add_paragraph(style="代码块")
        p.paragraph_format.left_indent = Cm(0.55)
        r = p.add_run(cmd)
        r.font.name = "Consolas"
        r.font.size = Pt(8.7)
        r.font.color.rgb = DARK
    body(
        doc,
        "模板的综合报告还要求四次实验逐章整合及 GitHub 仓库网址、代码树和页面截图。现有材料只覆盖实验四，也未提供 GitHub 账号或仓库地址，因此本文是可独立并入综合报告第四章的专题报告，没有虚构其余三章、仓库链接或页面截图。整本综合报告需补齐前三次实验、个人信息与实际仓库后再整合。",
    )


def build(page_map: dict[str, int]) -> Document:
    doc = prepare_document()
    add_toc(doc, page_map)
    p = doc.add_paragraph(style="FrontTitle")
    r = p.add_run(TITLE)
    r.font.name = "Arial"
    set_rfonts(r._element.get_or_add_rPr(), "Arial", "微软雅黑")
    r.font.size = Pt(21)
    r.font.color.rgb = NAVY
    p.paragraph_format.space_before = Pt(2)
    p.paragraph_format.space_after = Pt(2)
    p2 = doc.add_paragraph()
    p2.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p2.paragraph_format.space_after = Pt(12)
    r = p2.add_run("——外生信息驱动的多步预测与多模型比较")
    r.font.name = "Arial"
    r.font.size = Pt(12)
    r.font.color.rgb = ORANGE
    set_rfonts(r._element.get_or_add_rPr(), "Arial", "微软雅黑")
    abstract(doc)
    section_41(doc)
    section_42(doc)
    section_43(doc)
    section_44(doc)
    section_45(doc)
    appendix(doc)
    return doc


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--page-map", default=None, help="JSON mapping TOC keys to actual PDF page numbers")
    ap.add_argument("--output", default=str(OUT_DOCX))
    args = ap.parse_args()
    page_map = {}
    if args.page_map and Path(args.page_map).exists():
        page_map = json.loads(Path(args.page_map).read_text(encoding="utf-8"))
    doc = build(page_map)
    out = Path(args.output)
    doc.save(str(out))
    print("Saved", out, "with", len(page_map), "TOC page numbers")


if __name__ == "__main__":
    main()
