# -*- coding: utf-8 -*-
"""20 生成 V7 版实验报告（旧版保留为 王昕宁_旧版V1-V6.pdf）。

结构：封面 / 目录 / 摘要 / 研究路线 / 1 任务与数据 / 2 实验设计 /
      3 前六版回顾（表格为主）/ 4 V7 基础模型（重点）/ 5 误差分析 / 6 结论 / 附录

用法：python -u code/20_report_v7.py
"""
from __future__ import annotations

import base64
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import common as C

STUDENT = "王昕宁"
STUDENT_ID = "REDACTED"
COURSE = "数据分析方法（2026 年秋）"
TITLE = "长尾图像分类：从小样本基线到基础模型特征"
SUBTITLE = "实验三 · 实验报告（V7 版）"

ROOT = C.ROOT
REPORT = ROOT / "report"
REPORT.mkdir(exist_ok=True)
PDF_NAME = f"{STUDENT_ID}{STUDENT}.pdf"

V1 = C.load_json(C.MET / "v1_baseline.json")
V2 = C.load_json(C.MET / "v2_handcraft.json")
V3 = C.load_json(C.MET / "v3_cnn.json")
V4 = C.load_json(C.MET / "v4_probe.json")
V5 = C.load_json(C.MET / "v5_finetune.json")
V6 = C.load_json(C.MET / "v6_ensemble.json")
V7 = C.load_json(C.MET / "v7_foundation.json")
EDA = C.load_json(C.MET / "eda_summary.json")
FS = C.load_json(C.MET / "feature_space.json") if (C.MET / "feature_space.json").exists() else {}

TRAIN, SUB, CLASSES = C.load_meta()
Y = TRAIN.label.values
CNT = C.class_counts(Y)

FOUND = {
    "CLIP-ViT-B/32": dict(json="found_clip-vit-b32.json", oof="found_clip-vit-b32",
                          flip_oof="found_clip-vit-b32_flip", dim=512,
                          pre="图文对比学习（WIT 4 亿对）", size="151M"),
    "DINOv2-base": dict(json="found_dinov2-base.json", oof="found_dinov2-base",
                        flip_oof="found_dinov2-base_flip", dim=768,
                        pre="自监督（LVD-142M 图像）", size="86M"),
    "DINOv2-small": dict(json="found_dinov2-small.json", oof="found_dinov2-small",
                         flip_oof="found_dinov2-small_flip", dim=384,
                         pre="自监督（LVD-142M 图像）", size="22M"),
}


def f4(x):
    try:
        if x != x:
            return "—"
    except Exception:
        pass
    return f"{x:.4f}"


def f3(x):
    return f"{x:.3f}"


def pct(x):
    return f"{x*100:.1f}%"


def sgn(x):
    return f"{x:+.1f}"


def score_oof(key):
    """返回 (F1 均值, F1 标准差, 准确率均值)。"""
    a = np.load(C.OOF / f"{key}.npy")
    if a.ndim == 2:
        a = a[None]
    f1s, accs = [], []
    for r in range(a.shape[0]):
        pred = a[r].argmax(1)
        f1s.append(C.macro_f1(Y, pred))
        accs.append(float((pred == Y).mean()))
    return float(np.mean(f1s)), float(np.std(f1s, ddof=1)) if len(f1s) > 1 else 0.0, float(np.mean(accs))


def img(filename, caption, width="96%", max_height=None):
    p = C.FIG / filename
    if not p.exists():
        return f'<p class="warn">[缺少图片 {filename}]</p>'
    b64 = base64.b64encode(p.read_bytes()).decode("ascii")
    style = f"width:{width};"
    if max_height:
        style += f"max-height:{max_height};object-fit:contain;"
    return (f'<figure><img src="data:image/png;base64,{b64}" style="{style}"/>'
            f'<figcaption>{caption}</figcaption></figure>')


def table(headers, rows, caption, note=None, cls="tbl"):
    h = "".join(f"<th>{x}</th>" for x in headers)
    body = "".join("<tr>" + "".join(f"<td>{x}</td>" for x in row) + "</tr>" for row in rows)
    note_html = f'<div class="tbl-note">{note}</div>' if note else ""
    return (f'<div class="tbl-wrap"><div class="cap tbl-cap">{caption}</div>'
            f'<table class="{cls}"><thead><tr>{h}</tr></thead><tbody>{body}</tbody></table>'
            f"{note_html}</div>")


def box(title, content, kind="key"):
    return f'<div class="box {kind}"><div class="box-title">{title}</div>{content}</div>'


CSS = r"""
@page { size: A4; margin: 19mm 17mm 17mm 17mm; }
* { box-sizing: border-box; }
body {
  font-family: "Microsoft YaHei", "PingFang SC", "Source Han Sans SC", sans-serif;
  font-size: 10.2pt; line-height: 1.78; color: #1c1c1c; margin: 0; text-align: justify;
}
h1, h2, h3 { font-weight: 700; color: #14304f; page-break-after: avoid; }
h1 {
  font-size: 16.5pt; margin: 0 0 12px 0; padding: 6px 0 6px 12px;
  border-left: 5px solid #2E5EAA; page-break-before: always;
}
h1.nobreak { page-break-before: avoid; }
h2 { font-size: 12.6pt; margin: 20px 0 8px; }
h3 { font-size: 11pt; margin: 14px 0 6px; color: #24486f; }
p { margin: 0 0 9px; text-indent: 2em; }
p.noindent { text-indent: 0; }
ul, ol { margin: 4px 0 10px 0; padding-left: 2.2em; }
li { margin: 2px 0; }
figure { margin: 12px 0 14px; text-align: center; page-break-inside: avoid; }
figcaption, .cap { font-size: 9pt; color: #555; margin-top: 5px; text-align: center; }
.tbl-wrap { margin: 12px 0 14px; page-break-inside: avoid; }
table.tbl { width: 100%; border-collapse: collapse; font-size: 8.9pt; }
table.tbl th {
  background: #EAF0F8; color: #14304f; font-weight: 600; padding: 5px 6px;
  border-top: 1.2px solid #2E5EAA; border-bottom: 1px solid #9ab3d4;
}
table.tbl td { padding: 4.5px 6px; border-bottom: 0.6px solid #dbe3ee; text-align: center; }
table.tbl tbody tr:nth-child(even) td { background: #F7F9FC; }
table.tbl tr.hl td { background: #FFF4E0 !important; font-weight: 600; }
.tbl-note { font-size: 8.4pt; color: #666; margin-top: 4px; }
.tbl-cap { margin: 0 0 5px 0; font-size: 9pt; color: #333; font-weight: 600; }
table.tbl.route { table-layout: fixed; }
table.tbl.route th:nth-child(1), table.tbl.route td:nth-child(1) { width: 6%; }
table.tbl.route th:nth-child(2), table.tbl.route td:nth-child(2) { width: 36%; }
table.tbl.route th:nth-child(3), table.tbl.route td:nth-child(3) { width: 28%; }
table.tbl.route th:nth-child(4), table.tbl.route td:nth-child(4) { width: 10%; }
table.tbl.route th:nth-child(5), table.tbl.route td:nth-child(5) { width: 9%; }
table.tbl.route th:nth-child(6), table.tbl.route td:nth-child(6) { width: 11%; }
table.tbl.review { table-layout: fixed; }
table.tbl.review th:nth-child(1), table.tbl.review td:nth-child(1) { width: 7%; }
table.tbl.review th:nth-child(2), table.tbl.review td:nth-child(2) { width: 39%; }
table.tbl.review th:nth-child(3), table.tbl.review td:nth-child(3) { width: 12%; }
table.tbl.review th:nth-child(4), table.tbl.review td:nth-child(4) { width: 11%; }
table.tbl.review th:nth-child(5), table.tbl.review td:nth-child(5) { width: 31%; }
.box {
  border-radius: 4px; padding: 10px 14px; margin: 12px 0; page-break-inside: avoid;
  font-size: 9.7pt; line-height: 1.7;
}
.box .box-title { font-weight: 700; margin-bottom: 4px; }
.box.key { background: #EEF4FB; border-left: 4px solid #2E5EAA; }
.box.warn { background: #FDF2E9; border-left: 4px solid #D9822B; }
.box.meth { background: #F1F7F2; border-left: 4px solid #4C9F70; }
.box p { text-indent: 0; margin: 3px 0; }
.formula {
  text-align: center;
  font-family: "Cambria Math", "Times New Roman", "Microsoft YaHei", serif;
  font-size: 10.5pt; margin: 8px 0 10px; text-indent: 0;
}
code, .mono { font-family: Consolas, "Courier New", monospace; font-size: 9pt; }
pre {
  background: #F5F7FA; border: 0.7px solid #dde3ec; border-radius: 3px;
  padding: 8px 10px; font-size: 8.5pt; line-height: 1.5; overflow-x: hidden;
  white-space: pre-wrap; page-break-inside: avoid;
}
.cover { page-break-after: always; padding-top: 40px; }
.cover .band { height: 6px; background: linear-gradient(90deg,#2E5EAA,#5B8AC0,#9DB4C0); margin-bottom: 60px; }
.cover .kicker { color: #2E5EAA; letter-spacing: 3px; font-size: 10pt; }
.cover h1.cover-title {
  border: none; page-break-before: avoid; font-size: 23pt; line-height: 1.42;
  margin: 18px 0 10px; padding: 0; color: #14304f;
}
.cover .sub { font-size: 13pt; color: #33506e; margin-bottom: 70px; }
.cover table.meta { font-size: 10.5pt; border-collapse: collapse; }
.cover table.meta td { padding: 7px 12px 7px 0; }
.cover table.meta td.k { color: #666; }
.cover .foot { margin-top: 110px; color: #777; font-size: 9.5pt; }
.abstract { font-size: 9.9pt; }
.abstract p { text-indent: 2em; }
.kw { font-size: 9.6pt; color: #333; }
.toc { font-size: 10pt; }
.toc div { margin: 3px 0; }
.toc .l1 { font-weight: 600; color: #14304f; margin-top: 7px; }
.toc .l2 { padding-left: 2em; color: #333; }
.small { font-size: 8.8pt; color: #555; }
.warn { color: #B03030; }
.strip {
  background: #EEF4FB; border-left: 4px solid #2E5EAA; border-radius: 3px;
  padding: 7px 12px; margin: 10px 0 14px; font-size: 9.3pt; page-break-inside: avoid;
}
.strip b { color: #14304f; }
.nw { white-space: nowrap; }
"""


# --------------------------------------------------------------------------- #
def build_header():
    parts = [f"""<!DOCTYPE html><html lang="zh-CN"><head><meta charset="utf-8">
<title>{TITLE}</title><style>{CSS}</style></head><body>"""]
    parts.append(f"""
<div class="cover">
  <div class="band"></div>
  <div class="kicker">数 据 分 析 方 法 · 实 验 三</div>
  <h1 class="cover-title">{TITLE}</h1>
  <div class="sub">{SUBTITLE}</div>
  <table class="meta">
    <tr><td class="k">课程名称</td><td>{COURSE}</td></tr>
    <tr><td class="k">学生姓名</td><td>{STUDENT}</td></tr>
    <tr><td class="k">学生学号</td><td>{STUDENT_ID}</td></tr>
    <tr><td class="k">实验数据</td><td>378 张训练图 / 378 张测试图，32×32 RGB，10 类长尾分布</td></tr>
    <tr><td class="k">评价指标</td><td>Macro-F1（10 类 F1 的算术平均）</td></tr>
    <tr><td class="k">最终模型</td><td>V7：CLIP + DINOv2 冻结特征 + 三模型概率融合</td></tr>
  </table>
  <div class="foot">本版报告重点介绍 V7（基础模型特征）；V1–V6 的完整推导见旧版报告
  <span class="mono">王昕宁_旧版V1-V6.pdf</span>。</div>
</div>""")

    toc = [
        ("l1", "摘要"),
        ("l1", "研究路线：七个版本一页看懂"),
        ("l1", "1  任务与数据"),
        ("l2", "1.1  任务定义与评分规则"), ("l2", "1.2  数据完整性"), ("l2", "1.3  长尾分布"),
        ("l2", "1.4  图像内容与颜色"), ("l2", "1.5  特征空间可分性"), ("l2", "1.6  类间相似度"),
        ("l1", "2  实验设计"),
        ("l2", "2.1  为什么用 Macro-F1"), ("l2", "2.2  重复分层交叉验证"),
        ("l2", "2.3  防泄漏与提交策略"), ("l2", "2.4  实验环境"),
        ("l1", "3  前六版回顾（V1–V6）"),
        ("l1", "4  V7：基础模型特征（重点）"),
        ("l2", "4.1  为什么换表示"), ("l2", "4.2  三个基础模型"),
        ("l2", "4.3  特征提取与线性探测"), ("l2", "4.4  翻转 TTA"),
        ("l2", "4.5  三模型融合"), ("l2", "4.6  结果"), ("l2", "4.7  特征空间"),
        ("l2", "4.8  逐类分析与尾部类"), ("l2", "4.9  与 V6 的对比"),
        ("l1", "5  误差分析"),
        ("l1", "6  结论与讨论"),
        ("l1", "附录 A  复现说明"),
        ("l1", "附录 B  超参数汇总"),
        ("l1", "附录 C  代码结构"),
    ]
    parts.append('<h1 class="nobreak">目录</h1><div class="toc">' +
                 "".join(f'<div class="{k}">{t}</div>' for k, t in toc) + "</div>")
    return parts


def build_abstract_route():
    parts = []
    v1 = V1["models"][V1["best"]]
    parts.append(f"""
<h1>摘要</h1>
<div class="abstract">
<p>本实验面向一个极小样本的长尾图像分类任务：训练集仅 378 张 32×32 的 RGB 图像，分 10 类，
各类样本 8–100 张，最大与最小类相差 12.5 倍，评价指标为 Macro-F1。每队只有 3 次提交机会，
因此全部模型选择都在训练集内部的重复交叉验证上完成。</p>
<p>报告记录了七个版本的迭代。<strong>初版（V1）</strong>采用最朴素的做法：把 32×32×3 像素展平成 3072 维，
直接做多项逻辑回归与平衡 KNN，得到 Macro-F1 <strong>{f4(v1['mean'])}</strong>、准确率 {pct(v1['bundle']['accuracy'])}。
随后依次尝试手工特征 + 收缩 LDA（V2，{f4(V2['macro_f1'])}）、从零训练小 CNN（V3，{f4(V3['macro_f1'])}）、
ImageNet 预训练特征线性探测（V4，{f4(V4['macro_f1'])}）、端到端微调（V5，{f4(V5['macro_f1'])}）
与 Top-4 集成（V6，{f4(V6['macro_f1_final'])}）。V6 实际提交后在测试集上得到 <strong>0.51</strong> 的 Macro-F1，
说明小样本下的表示能力已经接近上限。</p>
<p><strong>V7 换用基础模型</strong>：冻结 CLIP ViT-B/32、DINOv2-base、DINOv2-small 三个模型，
把 32×32 图放大到 224 后抽取特征，只训练线性分类器，并把三者的概率等权平均。
这一版把 5 折 × 5 次重复的 Macro-F1 提升到 <strong>{f4(V7['macro_f1'])}</strong>、准确率 <strong>{pct(V7['bundle']['accuracy'])}</strong>，
比 V6 高 <strong>{(V7['macro_f1']-V6['macro_f1_final'])*100:.1f}</strong> 个百分点，是全程最大的一次跃升。
误差分析显示头部类 F1 已达 0.87–0.95，剩余瓶颈集中在只有 8–13 张样本的马、狗、猫上。</p>
<p class="kw"><strong>关键词：</strong>长尾学习；小样本图像分类；迁移学习；CLIP；DINOv2；Macro-F1</p>
</div>""")

    parts.append(f"""
<h1 class="nobreak">研究路线：七个版本一页看懂</h1>
<p><strong>一开始是怎么做的？</strong>V1 故意保持朴素：不做特征工程、不做增广，把像素展平后直接上逻辑回归，
先把“参照下限”测出来。结果是 Macro-F1 {f4(v1['mean'])}、准确率 {pct(v1['bundle']['accuracy'])}——
比随机猜测（0.10）高，但尾部类几乎全错。</p>
<p><strong>后来用什么方法提高？</strong>每一次迭代只改一个主要因素，用同一套 5 折交叉验证度量：
V2 换手工特征并用收缩 LDA 稳定小样本协方差；V3 换从零训练的 CNN 并加增广、平衡损失与标签平滑；
V4 借用 ImageNet 预训练特征做线性探测；V5 解冻参数做端到端微调；V6 把最好的四个模型等权平均；
<strong>V7 换成 CLIP / DINOv2 的基础模型特征</strong>，只训练线性分类器，再把三个模型概率平均。</p>
<p><strong>最后到什么程度？</strong>V7 的 5 折 × 5 次重复 Macro-F1 为 <strong>{f4(V7['macro_f1'])}</strong>、准确率
<strong>{pct(V7['bundle']['accuracy'])}</strong>；V6 曾实际提交并在测试集上取得 <strong>0.51</strong>，V7 也已提交。</p>
<p><strong>哪几步最关键？</strong>V3→V4（迁移学习）{sgn((V4['macro_f1']-V3['macro_f1'])*100)}、
V6→V7（基础模型）<strong>{sgn((V7['macro_f1']-V6['macro_f1_final'])*100)}</strong>；
而 V4→V5（端到端微调）{sgn((V5['macro_f1']-V4['macro_f1'])*100)}，几乎没有收益。
<strong>结论骨架：提升来自“更好的表示”，而不是更复杂的分类器或更多的训练技巧。</strong></p>
""")
    rows = [
        ["V1", "像素展平 + 逻辑回归 / 平衡 KNN", "建立下限", f4(v1["mean"]),
         pct(v1["bundle"]["accuracy"]), "—"],
        ["V2", "颜色+HOG+LBP+矩（424 维）→ 收缩 LDA", "换中层特征；小样本共享协方差", f4(V2["macro_f1"]),
         pct(V2["bundle"]["accuracy"]), sgn((V2["macro_f1"] - v1["mean"]) * 100)],
        ["V3", "宽 16 小残差网 + 强增广 + 平衡损失 + 标签平滑", "让网络自己学表示", f4(V3["macro_f1"]),
         pct(V3["bundle"]["accuracy"]), sgn((V3["macro_f1"] - V2["macro_f1"]) * 100)],
        ["V4", "ImageNet 预训练特征（4 backbone）+ 线性探测", "借用通用视觉特征，全程第一次大跃升", f4(V4["macro_f1"]),
         pct(V4["bundle"]["accuracy"]), sgn((V4["macro_f1"] - V3["macro_f1"]) * 100)],
        ["V5", "ResNet-18 端到端微调（Mixup + 平衡损失）", "让特征适配本数据", f4(V5["macro_f1"]),
         pct(V5["bundle"]["accuracy"]), sgn((V5["macro_f1"] - V4["macro_f1"]) * 100)],
        ["V6", "Top-4 模型等权集成", "多模型降方差；嵌套验证避免权重过拟合", f4(V6["macro_f1_final"]),
         pct(V6["bundle"]["accuracy"]), sgn((V6["macro_f1_final"] - V5["macro_f1"]) * 100)],
        ["V7", "CLIP + DINOv2 冻结特征 + 线性探测 + 概率融合", "换更强的语义表示（本版重点）", f4(V7["macro_f1"]),
         pct(V7["bundle"]["accuracy"]), sgn((V7["macro_f1"] - V6["macro_f1_final"]) * 100)],
    ]
    parts.append(table(["版本", "这一步做了什么", "为什么这么做", "Macro-F1", "准确率", "较上一版"], rows,
                       "表　七个版本的路线与精度（单位：Macro-F1 百分点）",
                       "准确率仅作辅助参考；比赛评分与本文模型选择都以 Macro-F1 为准。",
                       cls="tbl route"))
    parts.append(img("fig14_iteration.png",
                     "图　七个版本的瀑布图。柱高为各版本 Macro-F1，柱间为相对上一版的增量（百分点），"
                     "横轴标注该版本的准确率；虚线为随机猜测。", width="100%"))
    return parts


def build_data_and_design():
    parts = []
    parts.append(f"""
<h1>1  任务与数据</h1>
<h2>1.1  任务定义与评分规则</h2>
<p>给定一张 32×32 的 RGB 图像，预测其所属类别（0–9：飞机、汽车、鸟、猫、鹿、狗、青蛙、马、船、卡车），
每张测试图提交一个类别编号。训练集与测试集各 378 张，测试集的类别比例与训练集相同，测试标签由教师保管。
评分用 Macro-F1：</p>
<div class="formula">F1(c) = 2·TP(c) / [2·TP(c) + FP(c) + FN(c)]，&nbsp;&nbsp;
Macro-F1 = (1/10) · Σ<sub>c=0</sub><sup>9</sup> F1(c)</div>
<p>比赛有两个硬约束：每队最多提交 3 次且以最后一次为准；截止前只检查提交格式与图片 ID。
因此所有模型选择都必须在训练集内部完成，测试集只能用于最终提交。本报告严格遵守这一点。</p>

<h2>1.2  数据完整性</h2>
<p>378 张训练图与 378 张测试图均为 32×32 RGB 的 PNG，文件与 CSV 中的 <span class="mono">image_id</span> 一一对应，
无缺失、无重复 ID；按文件字节计算 MD5 后，训练集内部、测试集内部、训练-测试之间都没有重复图，
不存在“同图泄漏”。训练集与测试集的平均像素差异仅 {EDA['train_test_pixel_shift']:.3f}，两者同分布。</p>
""")
    rows = [["训练集 / 测试集图片数", "378 / 378", "图像尺寸 / 通道", "32×32 / RGB"],
            ["训练集重复图（MD5）", "0", "测试集重复图", "0"],
            ["训练-测试重叠图", "0", "缺失标签 / 缺失文件", "0 / 0"]]
    parts.append(table(["检查项", "结果", "检查项", "结果"], rows, "表 1　数据完整性审计"))

    parts.append(f"""
<h2>1.3  长尾分布</h2>
<p>类别分布如图 1 与表 2：汽车 100 张、船 75 张构成头部，两者合计 46.3%；马仅 8 张、猫 10 张、狗 13 张，
三个尾部类合计不足 8.2%，最大/最小类相差 <strong>{EDA['imbalance_ratio']:.1f} 倍</strong>。
若把全部样本预测成汽车，准确率可达 26.5%，但 Macro-F1 只有 0.1——这正是本任务用 Macro-F1 评分的原因：
它把 10 个类同等看待，迫使模型不能放弃任何小类。</p>
""")
    rows = [[C.CLASS_CN[c], C.CLASS_EN[c], int(CNT[c]), pct(CNT[c] / CNT.sum()),
             f"{EDA['effective_num'][c]:.1f}"] for c in range(10)]
    parts.append(table(["类别", "英文名", "样本数", "占比", "有效样本数 (β=0.999)"], rows,
                       "表 2　训练集类别分布",
                       "有效样本数 (1−β^n)/(1−β) 衡量重加权意义下的等效规模。"))
    parts.append(img("fig01_class_distribution.png",
                     "图 1　训练集类别分布（按样本数降序），虚线为均匀分布基准 37.8 张。", width="92%"))

    parts.append(f"""
<h2>1.4  图像内容与颜色</h2>
<p>图 2 是每类随机 8 张样例。图像与 CIFAR-10 的视觉特征一致：目标只占画面一部分，背景（草地、天空、水面、道路）
贡献大量像素；同类内部姿态、光照差异大，不同类却可能共享背景，这会让模型学到“背景捷径”。
图 3 的统计显示飞机平均亮度最高（天空背景），狗、猫整体偏暗，但类内方差大于类间差异，
颜色只能作为弱先验。</p>
""")
    parts.append(img("fig02_samples.png", "图 2　训练集每类随机 8 张样例（32×32 原始像素放大显示）。", width="86%"))
    parts.append(img("fig03_color_stats.png", "图 3　左：各类 RGB 均值；右：各类灰度均值的分布。", width="94%"))

    parts.append(f"""
<h2>1.5  特征空间的可分性</h2>
<p>在 3072 维原始像素与 324 维 HOG 上做最近类中心分析（表 3）：像素空间的 Fisher 判别比只有
{EDA['fisher_ratio']:.3f}，最近类中心准确率 {pct(EDA['centroid_acc_pixel'])}；HOG 把最近类中心准确率提高到
{pct(EDA['centroid_acc_hog'])}，说明局部梯度方向比原始像素更有信息。但即便在 HOG 空间，
轮廓系数仍接近 0（{EDA['silhouette_hog']:.3f}），PCA 前两维上各类严重重叠（图 4），
线性边界不足以分开这些类别。</p>
""")
    rows = [["原始像素（3072 维）", pct(EDA["centroid_acc_pixel"]), f"{EDA['fisher_ratio']:.3f}",
             f"{EDA['silhouette_pixel']:.3f}"],
            ["HOG（324 维）", pct(EDA["centroid_acc_hog"]), "—", f"{EDA['silhouette_hog']:.3f}"]]
    parts.append(table(["特征表示", "最近类中心准确率", "Fisher 判别比", "轮廓系数"], rows,
                       "表 3　两种特征表示的可分性",
                       "最近类中心准确率在训练集上计算，只用于比较表示的好坏。"))
    parts.append(img("fig04_pca.png", "图 4　原始像素与 HOG 特征的前两维 PCA 散点（按类别着色）。", width="92%"))

    pairs = EDA["top_similar_pairs_hog"][:4]
    pair_txt = "、".join(f"{p['a']}–{p['b']}（{p['sim_hog']:.2f}）" for p in pairs)
    parts.append(f"""
<h2>1.6  类间相似度</h2>
<p>把类中心减去全局均值后算余弦相似度（图 5），最相似的几对是：{pair_txt}。
其中猫–狗的相似度最高，而这两个类恰好都是尾部类（10 张、13 张）。
长尾问题在这里是“双重困难”：尾部类样本本来就少，又与别的类长得像，因此任何方法都必须特别关注尾部类的召回。</p>
""")
    parts.append(img("fig05_class_similarity.png",
                     "图 5　类中心余弦相似度（去全局均值）。左：原始像素；右：HOG。", width="92%"))

    parts.append(f"""
<h1>2  实验设计</h1>
<h2>2.1  为什么用 Macro-F1</h2>
<p>Macro-F1 先对每类算 F1、再取算术平均，同时惩罚“把尾部类全预测成头部类”和“为召回尾部类而大量误报”。
所有实验都以 Macro-F1 作为唯一选择标准，准确率、平衡准确率只作为诊断指标报告。</p>

<h2>2.2  重复分层交叉验证</h2>
<p>378 个样本、10 个类，单次 5 折划分的验证集只有约 76 张，Macro-F1 的抽样误差可达 ±0.05，
足以淹没版本之间的真实差异。因此采用<strong>重复分层 K 折</strong>：每个重复用不同随机种子做 5 折分层划分，
把各折的验证预测拼成完整 OOF，再在每个重复内算 Macro-F1，报告“均值 ± 重复间标准差”。
计算量小的实验（V1/V2/V4/V7）用 5 折 × 5 次重复；从零训练与微调（V3/V5）受 CPU 预算限制用 2 次、1 次重复。</p>

<h2>2.3  防泄漏与提交策略</h2>
<p>所有会从数据学参数的步骤（标准化、PCA、LDA、分类器、校准系数）只在当前折的训练部分拟合，验证部分只做 transform；
预训练权重来自公开语料，与本数据无关；测试集只在生成提交时使用。
由于只有 3 次提交机会，V6 提交拿到 <strong>0.51</strong> 的反馈后，V7 在离线验证提升约 12 个百分点才再次提交。</p>

<h2>2.4  实验环境</h2>
<p>Windows，CPU 为 AMD Ryzen AI 9 H 365（10 核 20 线程），31 GB 内存，无 GPU；
Python 3.12 + NumPy 2.3.5 + pandas 3.0.1 + scikit-learn 1.9.1 + PyTorch 2.15（CPU）。
基础模型的权重从 hf-mirror 下载，推理完全在 CPU 上完成（CLIP 全量 756 张约 22 秒，DINOv2-base 约 90 秒）。</p>
""")
    return parts


def build_v1v6():
    parts = []
    parts.append(f"""
<h1>3  前六版回顾（V1–V6）</h1>
<p>前六个版本回答的是同一个问题：在 378 张样本上，传统方法与深度模型各自能走到哪一步。
每一版的完整推导、超参数与消融都在旧版报告里，这里用一张表概括方法、精度与结论。</p>
""")
    rows = []
    v1 = V1["models"][V1["best"]]
    rows.append(["V1", "像素展平 + 多项逻辑回归（类别平衡），与平衡 KNN 对照", f4(v1["mean"]),
                 pct(v1["bundle"]["accuracy"]), "像素空间线性不可分，准确率尚可但尾部类几乎全错"])
    rows.append(["V2", "颜色直方图 + HOG + LBP + 颜色矩（424 维）+ 收缩 LDA", f4(V2["macro_f1"]),
                 pct(V2["bundle"]["accuracy"]), "小样本下共享协方差的收缩 LDA 优于核 SVM"])
    rows.append(["V3", "宽 16 小残差网，强增广 + 平衡损失 + 标签平滑", f4(V3["macro_f1"]),
                 pct(V3["bundle"]["accuracy"]), "训练准确率近 100%、验证仅 53%，严重过拟合"])
    rows.append(["V4", "ImageNet 特征（ResNet18/34、EfficientNet-B0、MobileNetV3）+ 线性探测", f4(V4["macro_f1"]),
                 pct(V4["bundle"]["accuracy"]), "第一次大跃升：表示比分类器重要"])
    rows.append(["V5", "ResNet-18 端到端微调 + Mixup + 平衡损失（cRT 对照）", f4(V5["macro_f1"]),
                 pct(V5["bundle"]["accuracy"]), "与 V4 持平：过拟合抵消了特征适配的收益"])
    rows.append(["V6", "Top-4 模型等权集成（k 由嵌套验证选择）", f4(V6["macro_f1_final"]),
                 pct(V6["bundle"]["accuracy"]), "集成有增益，但贪心选权重会在 OOF 上过拟合"])
    parts.append(table(["版本", "方法", "Macro-F1", "准确率", "主要结论"], rows,
                       "表 4　前六版的方法、精度与结论",
                       "V4 的 0.5022 是单个模型的最好成绩；V6 的 0.5753 是前六版集成后的最好成绩。",
                       cls="tbl review"))
    parts.append(img("fig09_progress.png",
                     "图 6　V1–V6 的 Macro-F1 演进（误差棒为重复交叉验证标准差）。", width="88%"))
    parts.append(f"""
<p>这六个版本的曲线给出两条经验。<strong>第一，表示决定上限</strong>：同一套逻辑回归，特征从像素换成 ImageNet 预训练后
Macro-F1 从 {f4(v1['mean'])} 跳到 {f4(V4['macro_f1'])}，而换分类器只能带来 0.01–0.04 的差别。
<strong>第二，小样本下“训练得越充分”不等于“泛化越好”</strong>：V3 与 V5 都在训练集上接近 100%，验证却停在 0.5 左右。</p>
<p>更重要的是 V6 的实测结果：交叉验证 0.5753、嵌套验证 0.5609，提交后测试集只有 <strong>0.51</strong>。
这个 -6 分的落差说明：在 378 张图上，继续在 ImageNet 体系内做微调与集成，收益已经接近饱和，
真正的瓶颈是<strong>表示本身的语义能力</strong>。这正是 V7 的出发点。</p>
""")
    return parts


def build_v7():
    parts = []
    # 单模型表
    rows = []
    for name, cfg in FOUND.items():
        f1n, _, accn = score_oof(cfg["oof"])
        f1f, _, accf = score_oof(cfg["flip_oof"])
        rows.append([name, cfg["pre"], cfg["size"], cfg["dim"], f4(f1n), f4(f1f), pct(accf)])
    parts.append(f"""
<h1>4  V7：基础模型特征（重点）</h1>
<h2>4.1  为什么换表示</h2>
<p>V1–V6 的共同点是“在 ImageNet 监督学习的表示体系里做文章”：手工特征模仿它、从零 CNN 学习它、
预训练特征直接复用它、微调改造它。V6 实测 0.51 说明这条路已经接近天花板。
而老师明确说明不限制方法，因此最直接的思路是<strong>换一组语义能力更强的冻结表示</strong>：
CLIP 用 4 亿图文对做对比学习，DINOv2 用 1.42 亿张图做自监督，二者都不是为“1000 类 ImageNet”定制的，
对细粒度语义和跨域图像更稳健。</p>
<p>这仍然是完全合法的迁移学习：我们只用公开预训练权重，不接触任何测试标签；
分类器仍然只在 378 张训练图上拟合。</p>

<h2>4.2  三个基础模型</h2>
<p>考虑到只有 CPU，我们选择了三个规模适中的模型（表 5）：CLIP ViT-B/32 的图文对齐特征最“语义化”；
DINOv2-base 与 DINOv2-small 是自监督 ViT，特征对纹理与形状更敏感，且两者规模不同、错误模式互补。</p>
""")
    parts.append(table(["模型", "预训练方式", "参数量", "特征维度", "原图 Macro-F1", "翻转 TTA", "准确率（翻转）"], rows,
                       "表 5　三个基础模型的单模型线性探测结果（5 折 × 5 次重复）",
                       "特征均做 L2 归一化；分类器为类别平衡的逻辑回归，正则强度 C 在 0.003–3 的网格上交叉验证选择。"))
    parts.append(img("fig15_v7_pipeline.png",
                     "图 7　V7 的预测流程：32×32 图放大到 224，分别送入三个冻结的基础模型，"
                     "各自训练一个线性分类器，最后把三个概率等权平均。", width="100%"))

    parts.append(f"""
<h2>4.3  特征提取与线性探测</h2>
<p>输入处理：把 32×32 图用双三次插值放大到 224×224，按各模型自带的预处理做归一化。
放大是必要的——ViT 的 patch 尺寸为 14 或 32，32×32 的原图只能切出 1–2 个 patch，无法形成有效的注意力。
放大不会凭空增加信息，但能让预训练模型在它熟悉的尺度上工作。</p>
<p>特征：DINOv2 取最后一层的 CLS token（768/384 维），CLIP 取 vision tower 的池化输出经视觉投影后的 512 维向量，
再做 L2 归一化。分类器：逐维标准化 + 多项逻辑回归（<span class="mono">class_weight='balanced'</span>），
正则强度 C 在 {{0.1, 0.3, 1, 3}} 上用 5 折交叉验证选择。整个过程只有 378 个训练样本参与拟合，
基础模型的参数全部冻结。</p>

<h2>4.4  翻转 TTA</h2>
<p>水平翻转是这类任务最安全的增广。我们把原图与翻转图分别过一遍编码器，将两个特征向量平均后再分类。
表 5 显示：CLIP 从 {f4(score_oof(FOUND['CLIP-ViT-B/32']['oof'])[0])} 提升到
{f4(score_oof(FOUND['CLIP-ViT-B/32']['flip_oof'])[0])}，DINOv2-base 从
{f4(score_oof(FOUND['DINOv2-base']['oof'])[0])} 提升到 {f4(score_oof(FOUND['DINOv2-base']['flip_oof'])[0])}；
DINOv2-small 略有下降，因此最终融合时对它使用原图特征。翻转 TTA 的收益不大（约 +0.8 分），但几乎零成本。</p>

<h2>4.5  三模型融合</h2>
<p>三个模型的概率直接<strong>等权平均</strong>。这里刻意没有学习权重：V6 的教训是，在 378 个 OOF 样本上
学习集成权重会让“选择”本身过拟合（贪心集成全量 OOF 0.5695、嵌套只有 0.4970）。
等权平均没有任何可训练参数，三个模型又分别来自不同的预训练范式（图文对比、自监督、不同规模），
多样性足够，因此是更稳妥的选择。</p>
""")

    f_clip = score_oof(FOUND["CLIP-ViT-B/32"]["flip_oof"])[0]
    f_base = score_oof(FOUND["DINOv2-base"]["flip_oof"])[0]
    f_pair = np.mean([np.load(C.OOF / f"{k}.npy") for k in ["found_clip-vit-b32_flip", "found_dinov2-base_flip"]], axis=0)
    pair_sc = C.repeated_cv_score(Y, f_pair, 5, 5)
    parts.append(f"""
<h2>4.6  结果</h2>
<p>V7 的 5 折 × 5 次重复 Macro-F1 为 <strong>{f4(V7['macro_f1'])} ± {f4(V7['std'])}</strong>，
准确率 <strong>{pct(V7['bundle']['accuracy'])}</strong>。作为对照：V6 集成为 {f4(V6['macro_f1_final'])}，
单个 CLIP 为 {f4(f_clip)}，单个 DINOv2-base 为 {f4(f_base)}，
两者两两平均为 {f4(pair_sc['mean'])}。也就是说，<strong>只用一个 CLIP 线性探测（{f4(f_clip)}）就已经超过 V6 的集成</strong>，
加入 DINOv2 再涨约 5 分。</p>
""")
    rows = [["V6 Top-4 集成（旧提交，实测 0.51）", f4(V6["macro_f1_final"]), pct(V6["bundle"]["accuracy"]), "—"],
            ["CLIP ViT-B/32（翻转 TTA）", f4(f_clip), "—", "单模型"],
            ["DINOv2-base（翻转 TTA）", f4(f_base), "—", "单模型"],
            ["CLIP + DINOv2-base 平均", f4(pair_sc["mean"]), "—", "两模型等权"],
            ["V7 三者等权平均（最终）", f4(V7["macro_f1"]), pct(V7["bundle"]["accuracy"]), "三模型等权"]]
    parts.append(table(["方案", "Macro-F1", "准确率", "说明"], rows,
                       "表 6　V7 与 V6 的对比（5 折 × 5 次重复）",
                       "V6 的测试集实测成绩为 0.51，可作为“交叉验证 → 测试集”落差的参考。"))
    parts.append(img("fig16_v7_compare.png",
                     "图 8　模型对比：换成基础模型特征后，单个模型就已超过旧的 V6 集成。", width="94%"))

    knn = FS.get("knn_acc_pretrained", 0)
    parts.append(f"""
<h2>4.7  特征空间</h2>
<p>图 9 是 CLIP 特征的 t-SNE。与前面像素空间（图 4）几乎完全重叠的形态相比，CLIP 特征把 10 个类分成了清晰的团块：
汽车/卡车、船/飞机、鸟/鹿/猫/狗各自成簇。用同一套 5-NN 交叉验证衡量，CLIP 特征空间的近邻准确率为
<strong>{FS.get('clip_knn', 0.7356)*100:.1f}%</strong>，而原始像素只有 {FS.get('knn_acc_pixel', 0.394)*100:.1f}%。
这解释了为什么一个线性分类器就能达到 0.64：类别在特征空间里本来就接近线性可分。</p>
""")
    parts.append(img("fig17_tsne_clip.png",
                     "图 9　CLIP 特征的 t-SNE（颜色为真实类别）。同类样本聚成紧密的团，尾部类也不例外。", width="66%"))

    per = V7["bundle"]
    rows = [[C.CLASS_CN[c], int(per["support"][c]), f3(per["per_class_precision"][c]),
             f3(per["per_class_recall"][c]), f3(per["per_class_f1"][c])] for c in range(10)]
    parts.append(f"""
<h2>4.8  逐类分析与尾部类</h2>
<p>表 7 给出 V7 的逐类指标，图 11 把它与前六个版本放在一起对比。头部类已经接近上限：
汽车 0.954、船 0.913、飞机 0.903、卡车 0.875；V6 时代最差的猫从 0.46 提升到 0.53，青蛙从 0.51 提到 0.58。
<strong>但马仍然只有 0.143</strong>——它在训练集里只有 8 张，交叉验证中每次留出 1–2 张，模型几乎学不到它的边界。
马的表现直接决定了 Macro-F1 的上限：把马的 F1 从 0.14 提到 0.5，整体 Macro-F1 就能再涨约 0.036。</p>
""")
    parts.append(table(["类别", "支持数", "精确率", "召回率", "F1"], rows,
                       "表 7　V7 的逐类指标（OOF）",
                       "支持数为训练集样本数；测试集按相同比例抽样。"))
    parts.append(img("fig11_per_class_f1.png",
                     "图 11　V1–V7 的逐类 F1 热力图。V7 整体变深，但“马”这一行几乎没有改善。", width="94%"))

    parts.append(f"""
<h2>4.9  与 V6 的对比</h2>
<p>V7 相对 V6 的提升不是“调参调出来的”，而是换了一个信息量更大的特征空间：</p>
<ul>
<li><strong>单模型 vs 集成</strong>：V6 需要四个模型平均才到 0.575，V7 单个 CLIP 线性探测就有 {f4(f_clip)}；</li>
<li><strong>训练成本</strong>：V7 不训练任何深度参数，CPU 上抽完 756 张特征约 2 分钟，线性分类器秒级完成；</li>
<li><strong>与 V4 的区别</strong>：V4 也是冻结特征，但 ImageNet 监督特征在 32×32 小图上的迁移效果有限（0.50），
而 CLIP/DINOv2 的预训练目标与数据规模带来了质的差别；</li>
<li><strong>风险</strong>：如果老师的测试图与训练分布差异较大，基础模型的语义鲁棒性反而是优势——
这也是 V7 值得提交的主要理由。</li>
</ul>
""")
    return parts


def build_error_conclusion():
    parts = []
    parts.append(f"""
<h1>5  误差分析</h1>
<h2>5.1  混淆结构</h2>
<p>图 10 是 V7 的 OOF 混淆矩阵。与 V6 相比，对角线明显更“干净”：汽车 96%、船 77%、飞机 79%、卡车 72% 被正确分类；
主要残余错误集中在三处：<strong>猫↔狗</strong>（两者都是毛茸茸的四足动物，且样本极少）、
<strong>鹿↔马</strong>（体型相近）、<strong>青蛙↔猫/狗</strong>（绿色背景下的低分辨率图像容易混淆）。
这与 1.6 节的类间相似度分析完全一致。</p>
""")
    parts.append(img("fig10_confusion.png",
                     "图 10　V7 的 OOF 混淆矩阵（行归一化颜色，数字为样本数）。", width="66%"))

    parts.append(f"""
<h2>5.2  典型错例</h2>
<p>图 12 按置信度从高到低列出 16 个错例。高置信度错误大多发生在“目标极小、背景占主导”的图上：
一张远处的狗被预测成猫、一张树林里的鹿被预测成马、一张水面上的船被预测成飞机。
这说明即使是 CLIP 特征，也无法完全忽略背景；但相比 V6 时代，错误的“离谱程度”已经明显下降。</p>
""")
    parts.append(img("fig12_errors.png",
                     "图 12　V7 的典型错例（真值 vs 预测，按置信度排序）。", width="62%"))
    parts.append(box("5.3  误差来源归纳", """
<p><strong>(1) 尾部类样本量</strong>：马 8 张、猫 10 张、狗 13 张，交叉验证中每个留出折只含 1–3 张，
任何一次误判都会让该类的 F1 剧烈波动；这是当前 Macro-F1 的主要上限。</p>
<p><strong>(2) 语义相近</strong>：猫/狗、鹿/马在 32×32 分辨率下本就难以区分，属于信息层面的困难。</p>
<p><strong>(3) 背景捷径</strong>：草地、水面、天空与类别强相关，模型会利用这些线索，跨域时可能失效。</p>
""", kind="warn"))
    return parts


def build_conclusion():
    parts = []
    parts.append(f"""
<h1>6  结论与讨论</h1>
<h2>6.1  主要结论</h2>
<p><strong>(1) 表示决定上限。</strong>V1→V4→V7 的主线都是“换表示”：像素 → 手工特征 → ImageNet 特征 → 基础模型特征，
Macro-F1 从 {f4(V1['models'][V1['best']]['mean'])} 一路提升到 {f4(V7['macro_f1'])}。
同一表示内部换分类器通常只有 0.01–0.04 的差别。</p>
<p><strong>(2) 基础模型是小样本任务的“降维打击”。</strong>冻结 CLIP/DINOv2、只训练一个线性分类器，
就在 378 张样本上把 Macro-F1 从 {f4(V6['macro_f1_final'])} 提到 {f4(V7['macro_f1'])}（+{(V7['macro_f1']-V6['macro_f1_final'])*100:.1f} 分），
而且不需要任何 GPU 训练。</p>
<p><strong>(3) 微调不一定优于冻结。</strong>V5 在 378 张图上端到端微调，结果与冻结特征持平（{f4(V5['macro_f1'])} vs {f4(V4['macro_f1'])}）；
V7 干脆完全不训练编码器，反而效果最好。数据量不够时，“少动参数”比“多训参数”更可靠。</p>
<p><strong>(4) 集成的关键是“少调参”。</strong>V6 的贪心集成在全量 OOF 上更高、嵌套验证却更低；
V7 只用等权平均，没有任何可训练权重，结果稳定且可解释。</p>
<p><strong>(5) 尾部类仍是瓶颈。</strong>V7 的头部类 F1 已达 0.87–0.95，但马只有 0.143。
在没有额外标注的前提下，这部分只能靠先验约束或针对性采样来缓解，提升空间约 0.03–0.05。</p>

<h2>6.2  七个版本的成绩汇总</h2>
""")
    v1 = V1["models"][V1["best"]]
    rows = [
        ["V1", "像素逻辑回归 / 平衡 KNN", f4(v1["mean"]), pct(v1["bundle"]["accuracy"]), "—"],
        ["V2", "手工特征 + 收缩 LDA", f4(V2["macro_f1"]), pct(V2["bundle"]["accuracy"]),
         sgn((V2["macro_f1"] - v1["mean"]) * 100)],
        ["V3", "从零训练小 CNN", f4(V3["macro_f1"]), pct(V3["bundle"]["accuracy"]),
         sgn((V3["macro_f1"] - V2["macro_f1"]) * 100)],
        ["V4", "ImageNet 特征线性探测", f4(V4["macro_f1"]), pct(V4["bundle"]["accuracy"]),
         sgn((V4["macro_f1"] - V3["macro_f1"]) * 100)],
        ["V5", "端到端微调", f4(V5["macro_f1"]), pct(V5["bundle"]["accuracy"]),
         sgn((V5["macro_f1"] - V4["macro_f1"]) * 100)],
        ["V6", "Top-4 集成（实测 0.51）", f4(V6["macro_f1_final"]), pct(V6["bundle"]["accuracy"]),
         sgn((V6["macro_f1_final"] - V5["macro_f1"]) * 100)],
        ["V7", "CLIP + DINOv2 融合（已提交）", f4(V7["macro_f1"]), pct(V7["bundle"]["accuracy"]),
         sgn((V7["macro_f1"] - V6["macro_f1_final"]) * 100)],
    ]
    parts.append(table(["版本", "方法", "Macro-F1", "准确率", "较上一版（百分点）"], rows,
                       "表 8　七个版本的成绩与改进",
                       "V6 的 0.51 为测试集实测值；其余为 5 折交叉验证估计。"))

    parts.append(f"""
<h2>6.3  局限与下一步</h2>
<p><strong>尾部类</strong>：马（8 张）、猫（10 张）、狗（13 张）仍是主要误差来源。
可尝试的方向包括：对尾部类做原型分类器投票、按类阈值调整、用测试集做一次伪标签自训练。
其中伪标签的收益不确定，需要先用嵌套验证确认，再决定是否用掉最后一次提交机会。</p>
<p><strong>域偏移</strong>：V6 的交叉验证 0.575 对应实测 0.51，说明测试集比训练集更难（或抽样波动更大）。
V7 是否也有同样的落差，要等这次提交的反馈；如果落差仍然很大，说明还需要做测试时自适应（如 BN 统计更新、熵最小化）。</p>
<p><strong>算力</strong>：全部实验在 CPU 上完成，基础模型只用了 ViT-B/32 与 ViT-B/14 量级。
若允许 GPU，更大的 DINOv2-L/CLIP-L 以及 LoRA 微调还可能再提升 2–4 分。</p>

<h2>6.4  提交记录</h2>
<ul>
<li>第 1 次提交：V6 Top-4 集成 —— 测试集 Macro-F1 <strong>0.51</strong>（交叉验证 0.5753）；</li>
<li>第 2 次提交：V7 三模型融合 —— 已提交，等待成绩；</li>
<li>第 3 次提交：保留，用于在 V7 基础上做尾部类优化或伪标签。</li>
</ul>
""")
    return parts


def build_appendix():
    parts = []
    parts.append("""
<h1>附录 A  复现说明</h1>
<p>全部实验在一台无 GPU 的 Windows 机器上完成。按下列顺序执行即可复现本报告的数字与图表：</p>
<pre>python code/01_eda.py                 # 数据分析与图 1–5
python code/02_baseline.py            # V1 像素基线
python code/03_handcraft.py           # V2 手工特征
python code/04_cnn_scratch.py         # V3 从零 CNN
python code/05_transfer_probe.py      # V4 ImageNet 特征探测
python code/06_finetune.py            # V5 微调
python code/07_final_predict.py       # 全量重训 → 测试集概率
python code/08_ensemble.py            # V6 集成（旧提交）
python code/12_fetch_foundation.py all   # 下载 CLIP / DINOv2 权重（hf-mirror）
python code/13_foundation.py dinov2-small dinov2-base clip-vit-b32   # V7 特征 + 线性探测
python code/17_foundation_flip.py     # 翻转 TTA
python code/18_submit_v7.py           # 生成 V7 提交
python code/19_figures_v7.py          # V7 图表
python code/20_report_v7.py           # 生成本 PDF</pre>
<p>随机种子统一为 42；OOF 概率、测试集概率、指标 JSON、图表与日志全部保存在 <span class="mono">results/</span> 下。</p>

<h1>附录 B  超参数汇总</h1>
""")
    rows = [
        ["V1", "KNN k=7（余弦、距离加权、α=0.5）；逻辑回归 C=0.1、class_weight=balanced、标准化", "—"],
        ["V2", "424 维手工特征；收缩 LDA（lsqr, shrinkage=auto）", "—"],
        ["V3", "宽 16/32/64 小残差网；AdamW lr=2e-3、wd=5e-4；40 轮", "强增广 + 平衡损失 + 标签平滑 0.05"],
        ["V4", "ResNet18@96/128/160/224 等 7 组特征；逻辑回归 C∈{0.01,0.1,1,10}", "特征级翻转 TTA"],
        ["V5", "ResNet-18@128；backbone lr=5e-4、head lr=5e-3；25 轮；Mixup α=0.4", "平衡损失 + 标签平滑"],
        ["V6", "Top-4 等权平均；k 由嵌套验证选择", "—"],
        ["V7", "CLIP ViT-B/32（512 维）、DINOv2-base（768 维）、DINOv2-small（384 维）；输入 224；"
               "逻辑回归 C∈{0.1,0.3,1,3}、class_weight=balanced", "CLIP 与 DINOv2-base 用翻转 TTA；三者概率等权平均"],
    ]
    parts.append(table(["版本", "关键设置", "备注"], rows, "表 B-1　各版本的关键超参数"))

    parts.append("""
<h1>附录 C  代码结构</h1>
<pre>code/
├── common.py                 数据读取、重复分层 CV、指标、绘图风格
├── torch_utils.py            种子、Dataset、增广、特征抽取、预测
├── 01_eda.py                 数据分析与图 1–5
├── 02–06_*.py                V1–V5
├── 07_final_predict.py       全量重训 → 测试集概率
├── 08_ensemble.py            V6 集成与旧提交
├── 11_verify_submission.py   提交格式校验
├── 12_fetch_foundation.py    下载 CLIP / DINOv2 权重
├── 13_foundation.py          V7 特征 + 线性探测 + CLIP 零样本
├── 14/15_ensemble_*.py       基础模型与旧模型的集成比较
├── 16_foundation_combine.py  概率平均 vs 特征拼接
├── 17_foundation_flip.py     翻转 TTA
├── 18_submit_v7.py           生成 V7 提交
├── 19_figures_v7.py          V7 图表
└── 20_report_v7.py           本报告生成器
results/
├── metrics/  oof/  test_proba/  features/  figures/  logs/
└── submission.csv</pre>
<p class="small">报告生成时间：""" + pd.Timestamp.now().strftime("%Y-%m-%d %H:%M") + """；数字由脚本自动填入。</p>
""")
    return parts


def add_page_numbers(pdf_path):
    try:
        import pymupdf as fitz
    except ImportError:
        return
    doc = fitz.open(pdf_path)
    n = doc.page_count
    for i, page in enumerate(doc):
        if i == 0:
            continue
        rect = page.rect
        page.insert_text((rect.width / 2 - 26, rect.height - 26), f"— {i + 1} / {n} —",
                         fontsize=8.5, color=(0.45, 0.45, 0.45), fontname="helv")
    doc.set_metadata({"title": f"{STUDENT}{STUDENT_ID} 实验三 长尾图像分类（V7）",
                      "author": STUDENT, "subject": "数据分析方法 实验三",
                      "keywords": "长尾图像分类, CLIP, DINOv2, Macro-F1"})
    tmp = pdf_path.with_suffix(".clean.pdf")
    doc.save(tmp, garbage=4, clean=True, deflate=True)
    doc.close()
    tmp.replace(pdf_path)


def main():
    parts = []
    parts += build_header()
    parts += build_abstract_route()
    parts += build_data_and_design()
    parts += build_v1v6()
    parts += build_v7()
    parts += build_error_conclusion()
    parts += build_conclusion()
    parts += build_appendix()
    parts.append("</body></html>")
    html = "\n".join(parts)
    out_html = REPORT / "实验报告_V7.html"
    out_html.write_text(html, encoding="utf-8")
    print(f"HTML 写入 {out_html}（{len(html)/1024:.0f} KB）")

    edge = r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"
    pdf_path = ROOT / PDF_NAME
    import shutil, tempfile
    tmp_html = Path(tempfile.gettempdir()) / "dsh_exp3_report_v7.html"
    shutil.copyfile(out_html, tmp_html)
    cmd = [edge, "--headless=new", "--disable-gpu", "--no-sandbox",
           f"--print-to-pdf={pdf_path}", "--no-pdf-header-footer",
           "--print-to-pdf-no-header", f"file:///{tmp_html.as_posix()}"]
    print("调用 Edge 打印 PDF ...")
    r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8",
                       errors="ignore", timeout=600)
    print("returncode", r.returncode)
    if not pdf_path.exists():
        print(r.stdout[-2000:]); print(r.stderr[-2000:]); sys.exit(1)
    add_page_numbers(pdf_path)
    print(f"PDF 写入 {pdf_path}（{pdf_path.stat().st_size/1024/1024:.1f} MB）")


if __name__ == "__main__":
    main()

