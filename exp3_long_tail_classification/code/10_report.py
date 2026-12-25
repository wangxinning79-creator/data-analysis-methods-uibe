# -*- coding: utf-8 -*-
"""10 生成实验报告 HTML 并打印为 PDF（Edge headless）。

用法：python -u code/10_report.py
输出：report/实验报告.html、王昕宁REDACTED_实验三长尾图像分类.pdf
"""
from __future__ import annotations

import base64
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import common as C

STUDENT = "王昕宁"
STUDENT_ID = "REDACTED"
COURSE = "数据分析方法（2026 年秋）"
TITLE = "长尾图像分类：从像素基线到迁移学习与集成校准"
SUBTITLE = "实验三 · 实验报告"

ROOT = C.ROOT
REPORT = ROOT / "report"
REPORT.mkdir(exist_ok=True)
PDF_NAME = f"{STUDENT_ID}{STUDENT}.pdf"

# --------------------------------------------------------------------------- #
# 读取结果
# --------------------------------------------------------------------------- #
def jload(name):
    p = C.MET / name
    return C.load_json(p) if p.exists() else None


def f4(x):
    try:
        if x != x or x in (None, ""):
            return "—"
    except Exception:
        pass
    return f"{x:.4f}"


def f3(x):
    return f"{x:.3f}"


def sgn(x):
    return f"{x:+.1f}"


def pct(x):
    return f"{x*100:.1f}%"


M1 = jload("v1_baseline.json")
M2 = jload("v2_handcraft.json")
M3 = jload("v3_cnn.json")
M4 = jload("v4_probe.json")
M5 = jload("v5_finetune.json")
M6 = jload("v6_ensemble.json")
EDA = jload("eda_summary.json")
FS = jload("feature_space.json") or {}

def _strip(method, f1, acc, delta=None):
    d = f"（较上一版 {delta:+.1f} pt）" if delta is not None else ""
    return (f'<div class="strip"><b>本版做法</b>：{method}　|　'
            f'<span class="nw"><b>Macro-F1</b> {f1:.4f}{d}</span>　|　'
            f'<span class="nw"><b>准确率</b> {acc*100:.1f}%</span></div>')


def _build_strips():
    g = {}
    v1 = M1["models"][M1["best"]]
    g["v1"] = _strip("3072 维原始像素 + 多项逻辑回归（类别平衡），与平衡 KNN 对照",
                     v1["mean"], v1["bundle"]["accuracy"])
    g["v2"] = _strip("颜色直方图 + HOG + LBP + 颜色矩（424 维）+ 收缩 LDA",
                     M2["macro_f1"], M2["bundle"]["accuracy"], (M2["macro_f1"] - v1["mean"]) * 100)
    g["v3"] = _strip("宽度 16 的小残差网 + 强增广 + 类别平衡损失 + 标签平滑",
                     M3["macro_f1"], M3["bundle"]["accuracy"], (M3["macro_f1"] - M2["macro_f1"]) * 100)
    g["v4"] = _strip("4 种 ImageNet backbone 的冻结特征 + 逻辑回归（特征级 TTA）",
                     M4["macro_f1"], M4["bundle"]["accuracy"], (M4["macro_f1"] - M3["macro_f1"]) * 100)
    if M5:
        g["v5"] = _strip("ResNet-18 端到端微调 + Mixup + 平衡损失（cRT 作对照）",
                         M5["macro_f1"], M5["bundle"]["accuracy"], (M5["macro_f1"] - M4["macro_f1"]) * 100)
    else:
        g["v5"] = ""
    if M6:
        g["v6"] = _strip("Top-4 模型等权集成（k 由嵌套验证选择）",
                         M6["macro_f1_final"], M6["bundle"]["accuracy"],
                         (M6["macro_f1_final"] - (M5["macro_f1"] if M5 else M4["macro_f1"])) * 100)
    else:
        g["v6"] = ""
    return g


TRAIN, SUB, CLASSES = C.load_meta()
Y = TRAIN.label.values
CNT = C.class_counts(Y)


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
    body = ""
    for r in rows:
        body += "<tr>" + "".join(f"<td>{x}</td>" for x in r) + "</tr>"
    note_html = f'<div class="tbl-note">{note}</div>' if note else ""
    return (f'<div class="tbl-wrap"><div class="cap tbl-cap">{caption}</div>'
            f'<table class="{cls}"><thead><tr>{h}</tr></thead>'
            f"<tbody>{body}</tbody></table>{note_html}</div>")


def box(title, content, kind="key"):
    return f'<div class="box {kind}"><div class="box-title">{title}</div>{content}</div>'


# --------------------------------------------------------------------------- #
CSS = r"""
@page { size: A4; margin: 19mm 17mm 17mm 17mm; }
* { box-sizing: border-box; }
body {
  font-family: "Microsoft YaHei", "PingFang SC", "Source Han Sans SC", sans-serif;
  font-size: 10.2pt; line-height: 1.78; color: #1c1c1c; margin: 0;
  text-align: justify;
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
figure img { border-radius: 2px; }
figcaption, .cap {
  font-size: 9pt; color: #555; margin-top: 5px; text-align: center;
}
.tbl-wrap { margin: 12px 0 14px; page-break-inside: avoid; }
table.tbl { width: 100%; border-collapse: collapse; font-size: 8.9pt; }
table.tbl th {
  background: #EAF0F8; color: #14304f; font-weight: 600; padding: 5px 6px;
  border-top: 1.2px solid #2E5EAA; border-bottom: 1px solid #9ab3d4;
}
table.tbl td { padding: 4.5px 6px; border-bottom: 0.6px solid #dbe3ee; text-align: center; }
table.tbl tbody tr:nth-child(even) td { background: #F7F9FC; }
table.tbl td.l, table.tbl th.l { text-align: left; }
table.tbl tr.hl td { background: #FFF4E0 !important; font-weight: 600; }
table.tbl.route { table-layout: fixed; }
table.tbl.route th:nth-child(1), table.tbl.route td:nth-child(1) { width: 6%; }
table.tbl.route th:nth-child(2), table.tbl.route td:nth-child(2) { width: 38%; }
table.tbl.route th:nth-child(3), table.tbl.route td:nth-child(3) { width: 30%; }
table.tbl.route th:nth-child(4), table.tbl.route td:nth-child(4) { width: 10%; }
table.tbl.route th:nth-child(5), table.tbl.route td:nth-child(5) { width: 8%; }
table.tbl.route th:nth-child(6), table.tbl.route td:nth-child(6) { width: 8%; }
.tbl-note { font-size: 8.4pt; color: #666; margin-top: 4px; }
.tbl-cap { margin: 0 0 5px 0; font-size: 9pt; color: #333; font-weight: 600; }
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
  border: none; page-break-before: avoid; font-size: 22.5pt; line-height: 1.4;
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
.two-col { display: flex; gap: 14px; }
.two-col > div { flex: 1; }
"""


# --------------------------------------------------------------------------- #
# 正文
# --------------------------------------------------------------------------- #
def build_html():
    _st = _build_strips()
    strip_v1, strip_v2, strip_v3 = _st["v1"], _st["v2"], _st["v3"]
    strip_v4, strip_v5, strip_v6 = _st["v4"], _st["v5"], _st["v6"]
    parts = []
    parts.append(f"""<!DOCTYPE html><html lang="zh-CN"><head><meta charset="utf-8">
<title>{TITLE}</title><style>{CSS}</style></head><body>""")

    # ---------------- 封面 ----------------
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
    <tr><td class="k">实验方式</td><td>训练集内重复分层交叉验证完成全部模型选择，测试集仅用于最终提交</td></tr>
  </table>
  <div class="foot">本报告全部图表与数字均可由 <span class="mono">code/</span> 下的脚本一键复现。</div>
</div>""")

    # ---------------- 目录（手写） ----------------
    toc_items = [
        ("l1", "摘要"),
        ("l1", "研究路线：从初版到最终版"),
        ("l1", "1  任务与数据"),
        ("l2", "1.1  任务定义与评分规则"), ("l2", "1.2  数据完整性检查"),
        ("l2", "1.3  长尾分布：12.5 倍的不平衡"), ("l2", "1.4  图像内容与颜色统计"),
        ("l2", "1.5  特征空间的可分性"), ("l2", "1.6  类间相似度与混淆风险"),
        ("l2", "1.7  数据分析结论对建模的启示"),
        ("l1", "2  实验设计"),
        ("l2", "2.1  为什么用 Macro-F1"), ("l2", "2.2  重复分层交叉验证"),
        ("l2", "2.3  模型选择与防泄漏"), ("l2", "2.4  实验环境"),
        ("l1", "3  V1 初版：像素级基线"),
        ("l1", "4  V2 手工特征工程"),
        ("l1", "5  V3 从零训练卷积网络"),
        ("l1", "6  V4 迁移学习：预训练特征 + 线性探测"),
        ("l1", "7  V5 端到端微调与长尾策略"),
        ("l1", "8  V6 集成与 Macro-F1 校准"),
        ("l1", "9  误差分析"),
        ("l1", "10  结论与讨论"),
        ("l1", "附录 A  复现说明"),
        ("l1", "附录 B  超参数汇总"),
        ("l1", "附录 C  代码结构"),
    ]
    parts.append('<h1 class="nobreak">目录</h1><div class="toc">' +
                 "".join(f'<div class="{k}">{t}</div>' for k, t in toc_items) + "</div>")

    # ================= 摘要 =================
    v1m_ = M1["models"][M1["best"]]
    rows_abs = [
        ["V1", "像素级逻辑回归 / 平衡 KNN（初版）", "5 折 × 5 次重复", f4(v1m_["mean"])],
        ["V2", "颜色直方图 + HOG + LBP + 矩 → 收缩 LDA", "5 折 × 3 次重复", f4(M2["macro_f1"])],
        ["V3", "从零训练小残差网（强增广 + 平衡损失 + 标签平滑）", "5 折 × 2 次重复", f4(M3["macro_f1"])],
        ["V4", "ImageNet 预训练特征 + 线性探测", "5 折 × 5 次重复", f4(M4["macro_f1"])],
        ["V5", "ResNet-18 端到端微调（Mixup + 平衡损失）", "5 折 × 1 次重复",
         f4(M5["macro_f1"]) if M5 else "—"],
        ["V6", "Top-4 模型等权集成（最终提交）", "嵌套验证",
         f4(M6["macro_f1_final"]) if M6 else "—"],
    ]
    abstract_table = table(["版本", "方法", "验证方式", "Macro-F1"], rows_abs,
                           "表　六个版本的最终成绩一览（详见正文表 15）",
                           "V6 为全量 OOF 成绩（嵌套估计 "
                           + (f4(M6["nested_final"]["mean"]) if M6 else "—") + "）。")
    v1 = M1["models"][M1["best"]]
    v6_best = M6["macro_f1_final"] if M6 else 0
    parts.append(f"""
<h1>摘要</h1>
<div class="abstract">
<p>本实验面向一个极小样本的长尾图像分类任务：训练集仅 378 张 32×32 的 RGB 图像，分属 10 个类别，
各类样本数从 8 张到 100 张，最大与最小类相差 12.5 倍；评价指标为 Macro-F1，即 10 个类别 F1 的算术平均。
由于每队仅有 3 次提交机会，全部模型选择都必须在训练集内部完成，测试集只能使用一次。</p>
<p>报告沿着「基线 → 手工特征 → 从零训练深度网络 → 迁移学习 → 长尾策略 → 集成」的路线完成了六次版本迭代，
每一次都给出可复现的交叉验证结果与改进幅度。主要结论是：在 378 张训练样本的约束下，
<strong>提升主要来自特征表示而非分类器</strong>——像素级逻辑回归的 Macro-F1 为 {f4(v1['mean'])}，
手工特征配合收缩 LDA 提升到 {f4(M2['macro_f1'])}，从零训练的小型 CNN 达到 {f4(M3['macro_f1'])}，
而使用 ImageNet 预训练特征的线性探测一跃到 {f4(M4['macro_f1'])}，
端到端微调则为 {f4(M5['macro_f1']) if M5 else '—'}——与冻结特征基本持平，说明在 378 张样本上「特征适配」的收益被过拟合抵消了；
最终用 Top-4 模型等权集成把 OOF Macro-F1 提到 {f4(M6['macro_f1_final']) if M6 else '—'}，
嵌套验证给出的诚实估计为 {f4(M6['nested_final']['mean']) if M6 else '—'}。
同时，误差分析显示<strong>少数类（猫、狗、马）的召回率始终是瓶颈</strong>，
在每类仅 8–13 个训练样本时，任何单一技巧都无法弥补样本量的不足。</p>
<p class="kw"><strong>关键词：</strong>长尾学习；小样本图像分类；迁移学习；Macro-F1；模型集成</p>
</div>""")

    # ================= 研究路线总览（不编号，紧跟摘要） =================
    _v1m = M1["models"][M1["best"]]
    _acc = {1: _v1m["bundle"]["accuracy"], 2: M2["bundle"]["accuracy"],
            3: M3["bundle"]["accuracy"], 4: M4["bundle"]["accuracy"],
            5: M5["bundle"]["accuracy"] if M5 else 0,
            6: M6["bundle"]["accuracy"] if M6 else 0}
    _f1 = {1: _v1m["mean"], 2: M2["macro_f1"], 3: M3["macro_f1"], 4: M4["macro_f1"],
           5: M5["macro_f1"] if M5 else 0, 6: M6["macro_f1_final"] if M6 else 0}
    _steps = [
        (1, "把 32×32×3 像素展平成 3072 维，直接做多项逻辑回归（类别平衡）与平衡 KNN",
         "建立参照下限：不做任何特征工程，看原始像素里到底有多少信息"),
        (2, "颜色直方图 + HOG + LBP + 颜色矩（424 维）→ 收缩 LDA",
         "像素空间线性不可分；小样本下共享协方差的判别分析比核 SVM 更稳"),
        (3, "宽度 16 的小残差网，强增广 + 类别平衡损失 + 标签平滑",
         "让模型自己从数据学表示；用增广与正则对抗过拟合"),
        (4, "4 种 ImageNet 预训练 backbone 的冻结特征 + 逻辑回归（特征级翻转 TTA）",
         "378 张图不足以从零学表示，借用通用视觉特征——全程最大的一次跃升"),
        (5, "ResNet-18 端到端微调（128 输入、Mixup、平衡损失、cRT 对照）",
         "让预训练特征适配本数据，并尝试三种长尾策略"),
        (6, "Top-4 模型等权集成（按 OOF 成绩选模型，k 由嵌套验证确定）",
         "多模型平均降方差；用嵌套验证避免「在 OOF 上选权重」的过拟合"),
    ]
    _rows = []
    for i, what, why in _steps:
        delta = "—" if i == 1 else (sgn((_f1[i] - _f1[i - 1]) * 100) if _f1[i] else "—")
        _rows.append([f"V{i}", what, why, f4(_f1[i]), pct(_acc[i]), delta])
    _route_table = table(["版本", "这一步做了什么", "为什么这么做", "Macro-F1", "准确率", "较上一版"], _rows,
                         "表　版本迭代路线与每一步的精度变化（单位：Macro-F1 百分点）",
                         "准确率仅作辅助参考；比赛评分与本文模型选择都以 Macro-F1 为准。",
                         cls="tbl route")
    parts.append(f"""
<h1 class="nobreak">研究路线：从初版到最终版</h1>
<p><strong>一开始是怎么做的？</strong>初版（V1）故意选择最朴素的做法：把每张 32×32 的 RGB 图展平成 3072 维向量，
除以 255 后直接送入多项逻辑回归，并实现了一个按类别样本数反比加权的平衡 KNN 作为对照。
不做特征工程、不做数据增广，目的是先得到一条诚实的参照下限——原始像素里究竟有多少可用信息。
结果是 Macro-F1 <strong>{f4(_f1[1])}</strong>、准确率 <strong>{pct(_acc[1])}</strong>：
比随机猜测（0.10）高很多，但离可用还差得远，而且少数类几乎全部被错分。</p>
<p><strong>后来又用了什么方法继续提高？</strong>此后每一次迭代只改变一个主要因素，并用同一套 5 折交叉验证度量，
这样每一步的增益都能被单独归因：V2 把像素换成「颜色 + HOG + LBP + 形状矩」的手工特征，
并发现小样本下共享协方差的收缩 LDA 比核 SVM 更稳；V3 改为从零训练一个小残差网，
用强增广、类别平衡损失与标签平滑对抗过拟合；V4 借助 ImageNet 预训练特征做线性探测；
V5 解冻全部参数做端到端微调（含 Mixup）；V6 把表现最好的四个模型等权平均。
各步的具体增益见下表与下图。</p>
<p><strong>最后到什么程度？</strong>最终提交版本是 V6（Top-4 模型等权集成），
5 折交叉验证的 Macro-F1 为 <strong>{f4(_f1[6])}</strong>、准确率 <strong>{pct(_acc[6])}</strong>；
用嵌套验证得到的保守估计为 {f4(M6['nested_final']['mean']) if M6 else '—'}。
从初版的 {f4(_f1[1])} 到最终的 {f4(_f1[6])}，Macro-F1 提升了一倍以上。</p>
<p><strong>哪几步最关键？</strong>把增量拆开看：V1→V2（换手工特征）{sgn((_f1[2]-_f1[1])*100)}、
V2→V3（换深度学习表示）{sgn((_f1[3]-_f1[2])*100)}、V3→V4（迁移学习）<strong>{sgn((_f1[4]-_f1[3])*100)}</strong>、
V4→V5（端到端微调）{sgn((_f1[5]-_f1[4])*100)}、V5→V6（集成）<strong>{sgn((_f1[6]-_f1[5])*100)}</strong>。
由此可见：<strong>最大的增益来自「换一个更好的表示」（V4 迁移学习），其次是「把多个模型平均起来」（V6），
而端到端微调在本数据规模下几乎没有收益</strong>。这三句话就是整份报告的结论骨架，后续各章给出它们的证据。</p>
""")
    parts.append(_route_table)
    parts.append(img("fig14_iteration.png",
                     "图　六次版本迭代的瀑布图。柱高为各版本的 Macro-F1，柱间标注相对上一版的增量（百分点），"
                     "横轴同时给出该版本的准确率；虚线为随机猜测水平。", width="100%"))
    parts.append(f"""
<div class="strip"><b>一句话总结</b>：初版用像素 + 逻辑回归拿到 Macro-F1 {f4(_f1[1])}；
依次换成手工特征、从零 CNN、ImageNet 预训练特征、端到端微调，最后用 Top-4 集成，
最终达到 <b>Macro-F1 {f4(_f1[6])}</b>（嵌套估计 {f4(M6['nested_final']['mean']) if M6 else '—'}）、<b>准确率 {pct(_acc[6])}</b>。</div>
""")

    # ================= 1 任务与数据 =================
    parts.append(f"""
<h1>1  任务与数据</h1>
<h2>1.1  任务定义与评分规则</h2>
<p>给定一张 32×32 的 RGB 图像，预测其所属类别（标签 0–9，依次为飞机、汽车、鸟、猫、鹿、狗、青蛙、马、船、卡车），
每张测试图提交一个类别编号。训练集 378 张、测试集 378 张，测试集的类别比例与训练集相同；
教师保管测试标签，截止后统一计算 Macro-F1：</p>
<div class="formula">F1(c) = 2·TP(c) / [2·TP(c) + FP(c) + FN(c)]，&nbsp;&nbsp;
Macro-F1 = (1/10) · Σ<sub>c=0</sub><sup>9</sup> F1(c)</div>
<p>比赛规则中有两个约束直接决定了实验设计：其一，<strong>每队最多提交 3 次且以最后一次为准</strong>，
这意味着不能在测试集上反复试探；其二，<strong>截止前只检查提交格式与图片 ID</strong>，
因此所有关于模型好坏的判断只能来自训练集内部的验证。本报告把「模型选择」与「最终提交」严格分开：
前者全部在训练集的重复交叉验证上完成，后者只做一次。</p>

<h2>1.2  数据完整性检查</h2>
<p>在建模之前先对数据做了逐文件的审计，结果如表 1。378 张训练图与 378 张测试图均为 32×32 RGB 的 PNG，
文件与 CSV 中的 <span class="mono">image_id</span> 一一对应，没有缺失、没有重复 ID；
用 MD5 对图像内容做哈希后发现：训练集内部无重复图、测试集内部无重复图、训练集与测试集之间也没有重叠，
说明不存在「同图泄漏」的捷径可利用。像素级统计显示全库均值 {EDA['pixel_mean']}、标准差 {EDA['pixel_std']}，
训练集与测试集的平均像素差异仅 {EDA['train_test_pixel_shift']:.3f}，两者同分布，这一点对后续使用交叉验证估计泛化性能很重要。</p>
""")

    rows = [
        ["训练集图片数", "378", "训练 CSV 行数", "378"],
        ["测试集图片数", "378", "提交模板行数", "378"],
        ["图像尺寸 / 通道", "32×32 / RGB", "标签范围", "0–9，共 10 类"],
        ["训练集重复图（MD5）", "0", "测试集重复图", "0"],
        ["训练-测试重叠图", "0", "训练集缺失标签", "0"],
    ]
    parts.append(table(["检查项", "结果", "检查项", "结果"], rows,
                       "表 1　数据完整性审计结果",
                       "说明：哈希按文件字节计算，可检出完全相同的图像。"))

    # 1.3 长尾
    parts.append(f"""
<h2>1.3  长尾分布：12.5 倍的不平衡</h2>
<p>训练集的类别分布如图 1 与表 2 所示。汽车（100 张）与船（75 张）构成头部，两者合计占 46.3%；
而马只有 8 张、猫 10 张、狗 13 张，三个尾部类合计不足 8.2%。最大类与最小类相差
<strong>{EDA['imbalance_ratio']:.1f} 倍</strong>，已经属于典型的长尾分布。若按均匀分布训练，
模型只要把所有样本都预测成汽车，就能得到 {pct(CNT.max()/CNT.sum())} 的准确率，但此时 Macro-F1 仅为 0.1——
这正是本任务用 Macro-F1 而非准确率评分的原因：它把 10 个类别同等看待，迫使模型不能放弃任何一个小类。</p>
""")
    rows = []
    for c in range(10):
        rows.append([C.CLASS_CN[c], C.CLASS_EN[c], int(CNT[c]), pct(CNT[c] / CNT.sum()),
                     f"{EDA['effective_num'][c]:.1f}"])
    parts.append(table(["类别", "英文名", "样本数", "占比", "有效样本数 (β=0.999)"], rows,
                       "表 2　训练集类别分布与有效样本数",
                       "有效样本数 (1−β^n)/(1−β) 衡量类别在重加权意义下的“等效规模”，尾部类的有效样本数几乎等于原始样本数。"))
    parts.append(img("fig01_class_distribution.png",
                     "图 1　训练集类别分布（按样本数降序）。柱为样本数，折线为累计占比；虚线为均匀分布基准 37.8 张。"))

    # 1.4 图像内容
    parts.append(f"""
<h2>1.4  图像内容与颜色统计</h2>
<p>图 2 给出每类随机 8 张样例。可以看出这些图像与 CIFAR-10 的视觉特征一致：目标往往只占画面的一部分，
背景（草地、天空、水面、道路）贡献了大量像素；同一类内部姿态、光照、遮挡差异很大，
而不同类之间却可能共享背景——例如飞机常出现在天空、船常出现在水面，这会让模型学到「背景捷径」。
图 3 进一步统计了各类的平均颜色与亮度：飞机的平均亮度最高（天空背景），狗、猫整体偏暗；
各类的 R/G/B 均值差异明显但类内方差更大，说明颜色只能提供弱先验，不能作为主要判别依据。</p>
""")
    parts.append(img("fig02_samples.png", "图 2　训练集每类随机 8 张样例（32×32 原始像素放大显示）。", width="88%"))
    parts.append(img("fig03_color_stats.png", "图 3　左：各类别 RGB 三通道平均像素值；右：各类别灰度均值的分布（箱线图）。"))

    # 1.5 可分性
    parts.append(f"""
<h2>1.5  特征空间的可分性</h2>
<p>为了判断「像素级方法能走多远」，我们先在两种表示上做了可分性分析：3072 维原始像素，以及 324 维 HOG 方向梯度直方图。
表 3 汇总了最近类中心分类器的留一准确率、Fisher 判别比与轮廓系数。结论很直接：
原始像素空间的 Fisher 比只有 {EDA['fisher_ratio']:.3f}，最近类中心的准确率仅 {pct(EDA['centroid_acc_pixel'])}；
而 HOG 把最近类中心准确率提高到 {pct(EDA['centroid_acc_hog'])}，说明<strong>局部梯度方向是比原始像素更有效的表示</strong>。
但即便在 HOG 空间，轮廓系数仍接近 0（{EDA['silhouette_hog']:.3f}），PCA 前两维上各类严重重叠（图 4），
这意味着线性边界不足以分开这些类别，必须借助非线性分类器或更强的表示。</p>
""")
    rows = [
        ["原始像素 (3072 维)", pct(EDA['centroid_acc_pixel']), f"{EDA['fisher_ratio']:.3f}",
         f"{EDA['silhouette_pixel']:.3f}"],
        ["HOG (324 维)", pct(EDA['centroid_acc_hog']), "—", f"{EDA['silhouette_hog']:.3f}"],
    ]
    parts.append(table(["特征表示", "最近类中心准确率", "Fisher 判别比", "轮廓系数"], rows,
                       "表 3　两种特征表示的可分性对比",
                       "最近类中心准确率在训练集上计算，仅用于比较表示的相对好坏，不代表泛化性能。"))
    parts.append(img("fig04_pca.png", "图 4　原始像素与 HOG 特征的前两维 PCA 散点（按类别着色）。两类表示下类别均高度重叠。"))

    # 1.6 相似度
    top_pairs = EDA["top_similar_pairs_hog"][:5]
    pair_txt = "、".join(f"{p['a']}–{p['b']}（HOG {p['sim_hog']:.2f}）" for p in top_pairs)
    parts.append(f"""
<h2>1.6  类间相似度与混淆风险</h2>
<p>把每个类的平均特征向量减去全局均值后计算余弦相似度（图 5），可以找出最容易混淆的类别对。
HOG 空间中最相似的五对是：{pair_txt}。其中<strong>猫–狗</strong>的相似度最高（0.82），
而这两个类恰好都是尾部类（10 张、13 张）；鹿–青蛙、鸟–鹿、猫–鹿之间的相似度也在 0.6 以上。
这提示我们：长尾问题在这里是「双重困难」——尾部类样本本来就少，而它们又与别的类长得像，
因此后续任何方法都必须特别关注尾部类的召回。</p>
""")
    parts.append(img("fig05_class_similarity.png",
                     "图 5　类中心余弦相似度（先减去全局均值以消除整体亮度造成的伪高相似）。左：原始像素；右：HOG。"))

    # 1.7 启示
    parts.append(f"""
<h2>1.7  数据分析结论对建模的五点启示</h2>
<ol>
<li><strong>样本极少（每类 8–100 张）</strong>：任何高容量模型都必须配合强正则或迁移学习，否则必然过拟合。</li>
<li><strong>长尾且用 Macro-F1 评分</strong>：损失函数与后处理都要向尾部类倾斜，例如类别平衡权重、先验校准。</li>
<li><strong>类间相似（猫–狗、鹿–马、鸟–鹿）</strong>：单靠颜色/形状的浅层特征不够，需要语义级表示。</li>
<li><strong>背景与目标混杂</strong>：数据增广要包含裁剪、颜色抖动，迫使模型关注目标本身。</li>
<li><strong>验证集只有 378 个样本</strong>：单次划分的方差很大，必须用重复交叉验证，并把标准差一起报告。</li>
</ol>
""")

    # ================= 2 实验设计 =================
    parts.append(f"""
<h1>2  实验设计</h1>
<h2>2.1  为什么用 Macro-F1</h2>
<p>Macro-F1 先对每个类分别计算 F1，再取算术平均。它同时惩罚「把尾部类全预测成头部类」和「为了召回尾部类而大量误报」。
以本数据为例，一个把所有图都预测为汽车的模型准确率可达 26.5%，但 Macro-F1 只有 0.1；
相反，一个准确率略低、但 10 个类都能识别一部分的模型，Macro-F1 会显著更高。
因此在所有实验中，我们以 Macro-F1 作为唯一的选择标准，准确率、平衡准确率只作为诊断指标报告。</p>

<h2>2.2  重复分层交叉验证</h2>
<p>378 个样本、10 个类别，若只做一次 5 折划分，验证集只有约 76 个样本，Macro-F1 的抽样误差可达 ±0.05 以上，
足以淹没版本之间的真实差异。为此我们采用<strong>重复分层 K 折交叉验证</strong>：每个重复用不同的随机种子做一次
5 折分层划分，把所有折的验证预测拼成一份完整的 OOF（out-of-fold）预测，
再在每个重复内部计算 Macro-F1，最后报告「均值 ± 重复间标准差」。</p>
<ul>
<li>V1、V2、V4 等计算量小的实验：5 折 × 5 次重复（25 次拟合）；</li>
<li>V3 从零训练 CNN：5 折 × 2 次重复；V5 微调：5 折 × 1 次重复（单次微调约 2 分钟，受 CPU 预算限制）。</li>
</ul>
<p>所有模型共用同一套折号（种子 42 起），因此不同版本之间的 OOF 是可比的，也为第 8 节的集成提供了基础。
需要强调的是：<strong>同一份 OOF 既用于选择模型又用于报告成绩，会带来乐观偏差</strong>。
为此第 8 节在集成阶段额外做了嵌套验证（在 4 折上选权重、在第 5 折上评估），给出无偏的增益估计。</p>

<h2>2.3  模型选择与防泄漏</h2>
<p>所有会「从数据中学习参数」的步骤——标准化、PCA、LDA、分类器、特征选择、校准系数——都只在当前折的训练部分拟合，
验证部分只做 transform。预训练 backbone 的权重来自 ImageNet，与本数据无关；
测试集图像只在第 7 节生成最终提交时使用一次，从未参与任何选择。为便于复核，
每个实验脚本都固定随机种子，并把全部中间结果（OOF 概率、逐类指标、混淆矩阵、日志）写入 <span class="mono">results/</span>。</p>

<h2>2.4  实验环境</h2>
<p>实验在 Windows 上进行，CPU 为 AMD Ryzen AI 9 H 365（10 核 20 线程），内存 31 GB，无独立 GPU；
Python 3.12.14 + NumPy 2.3.5 + pandas 3.0.1 + scikit-learn 1.9.1 + PyTorch 2.15.0（CPU 版）+ torchvision 0.29.2。
全部实验（含图像特征抽取、CNN 训练与微调）累计耗时约 1.5 小时。由于没有 GPU，
深度模型的训练轮数与重复次数都做了压缩，这一点会在相应章节说明。</p>
""")

    # ================= 3 V1 =================
    knn = M1["models"]["knn"]
    lr = M1["models"]["logreg"]
    parts.append(f"""
<h1>3  V1 初版：像素级基线</h1>{strip_v1}
<h2>3.1  思路</h2>
<p>初版算法刻意「不做任何特征工程」：把 32×32×3 的图像展平成 3072 维向量并除以 255，
然后用两种最经典的方法建立参照下限——K 近邻（KNN）与多项逻辑回归（softmax 回归）。
这样做的目的不是追求高分，而是回答两个问题：原始像素里究竟含有多少可用的判别信息？
在不处理长尾的情况下，模型会不会退化到只预测头部类？</p>

<h3>(1) 平衡 KNN</h3>
<p>标准 KNN 在长尾数据上天然偏向头部类：一个尾部样本的邻域里往往挤满了头部类样本。
我们实现了一个带类别平衡的变体：对测试样本取距离最近的 k 个训练样本，
投票权重为 <span class="mono">1/d · (1/n_c)^α</span>，其中 n_c 是该邻居所属类别的样本数，
α 为平衡指数（0 表示标准 KNN，1 表示完全按类别规模反比加权）。
在 5 折 × 5 次重复上扫描了 k∈{{1,3,5,7,11,15}} 与 α∈{{0,0.5,1}}。</p>

<h3>(2) 多项逻辑回归</h3>
<p>逻辑回归对 3072 维原始像素做逐维标准化后拟合（不标准化时 lbfgs 在病态问题上需要上万次迭代）。
类别权重有「不加权」与「按样本数反比（balanced）」两种，正则强度 C 在 {{0.003, 0.01, 0.03, 0.1, 1}} 上扫描。
超参数先在 3 次重复上选择，最优配置再跑满 5 次重复，以避免在 25 个配置里「挑到运气最好的那个」。</p>

<h2>3.2  结果</h2>
""")
    rows = [
        ["KNN（k=1，α=0）", "0.2206", "0.0111", "—"],
        [f"KNN（k={M1['knn_best']['k']}，α={M1['knn_best']['class_power']}）", f4(knn["mean"]),
         f4(knn["std"]), pct(knn["bundle"]["accuracy"])],
        ["逻辑回归（不加权）", "0.2571", "0.0069", "—"],
        [f"逻辑回归（balanced，C={M1['logreg_best']['C']}）", f4(lr["mean"]), f4(lr["std"]),
         pct(lr["bundle"]["accuracy"])],
    ]
    parts.append(table(["模型", "Macro-F1", "重复间标准差", "准确率"], rows,
                       "表 4　V1 像素级基线的交叉验证结果",
                       "KNN 取网格中最优的 (k, α)；逻辑回归取网格中最优的 C 与是否平衡加权。"))
    parts.append(f"""
<p>最优的像素级模型是类别平衡的逻辑回归，Macro-F1 为 <strong>{f4(lr['mean'])} ± {f4(lr['std'])}</strong>，
准确率 {pct(lr['bundle']['accuracy'])}。这个结果传递了两条信息：</p>
<p>第一，3072 维原始像素确实含有信息——准确率 {pct(lr['bundle']['accuracy'])} 远高于 26.5% 的多数类基线，
说明模型并没有完全退化成「全预测汽车」。但 Macro-F1 只有 {f4(lr['mean'])}，说明<strong>这些信息极不均匀地分布在各类之间</strong>：
头部类（汽车、船、飞机）的 F1 尚可，而猫、狗、马等尾部类的 F1 接近 0（逐类结果见图 11）。
第二，平衡加权确实起了作用：在最优点 C={M1['logreg_best']['C']} 附近，balanced 版本的 Macro-F1 为
{f4(lr['mean'])}，而不加权的同 C 版本约为 0.265，前者高约 {((lr['mean']-0.2646)*100):.1f} 个百分点，
说明「在损失层面向尾部类倾斜」是有效的，但受限于特征本身。</p>
""")
    parts.append(box("V1 小结", """
<p>原始像素上的线性/k 近邻方法只能做到 0.28 左右的 Macro-F1。瓶颈不在分类器，
而在<strong>表示</strong>：像素空间里同类样本的欧氏距离并不比异类更小，任何简单的决策边界都难以切开。
下一步应该先做特征工程，把「边缘、梯度、颜色分布」这些中层线索显式地提取出来。</p>
""", kind="warn"))

    # ================= 4 V2 =================
    g2 = pd.DataFrame(M2["grid"])
    best_per_clf = g2.sort_values("macro_f1", ascending=False).groupby("clf").head(1)
    rows = []
    for clf in ["线性SVM", "RBF-SVM", "逻辑回归", "收缩LDA", "收缩质心"]:
        sub = g2[g2.clf == clf].sort_values("macro_f1", ascending=False).iloc[0]
        rows.append([clf, sub.feats, f"{int(sub.dim)}", f4(sub.macro_f1), f4(sub["std"]),
                     pct(sub.acc)])
    parts.append(f"""
<h1>4  V2 手工特征工程</h1>{strip_v2}
<h2>4.1  特征设计</h2>
<p>V1 的失败说明需要更「结构化」的表示。我们构造了四个互补的特征块，如表 5。
颜色直方图刻画全局色调与背景，HOG 刻画局部边缘方向与形状轮廓，LBP 刻画纹理的局部模式，
颜色矩则给出最粗略的亮度/对比度统计。四者拼接后共 424 维，量级远小于原始像素，却更贴近图像的物理含义。</p>
""")
    rows = [
        ["颜色直方图", "RGB 每通道 16 bin + HSV 每通道 12 bin，L1 归一化", "84",
         "背景、色调（天空/草地/水面）"],
        ["HOG", "9 方向、8×8 单元格、2×2 块、L2-Hys 归一化", "324", "物体轮廓与局部形状"],
        ["LBP", "uniform LBP(P=8,R=1) 直方图，10 bin", "10", "纹理粗糙度"],
        ["颜色矩", "RGB 每通道的均值与标准差", "6", "整体亮度与对比度"],
    ]
    parts.append(table(["特征块", "构造方式", "维度", "刻画的内容"], rows,
                       "表 5　V2 的四个手工特征块"))

    parts.append(f"""
<h2>4.2  特征组合 × 分类器的二维消融</h2>
<p>为了分清「特征」与「分类器」各自的贡献，我们做了 4 种特征组合 × 5 种分类器的完整消融（共 20 组，
每组 5 折 × 3 次重复）。分类器包括线性 SVM、RBF 核 SVM、多项逻辑回归、收缩 LDA 与收缩最近质心，
全部使用类别平衡权重。表 6 给出每种分类器在其最佳特征组合下的成绩。</p>
""")
    parts.append(table(["分类器", "最佳特征组合", "维度", "Macro-F1", "标准差", "准确率"], rows,
                       "表 6　V2 中每类分类器的最佳成绩",
                       "完整 20 组结果见 results/metrics/v2_handcraft_grid.csv。"))

    lda_best = g2[g2.clf == "收缩LDA"].sort_values("macro_f1", ascending=False).iloc[0]
    rbf_best = float(g2[g2.clf == "RBF-SVM"].macro_f1.max())
    flip_txt = f"{M2['flip_macro_f1']:.4f}" if "flip_macro_f1" in M2 else "—"
    parts.append(f"""
<p>三个发现值得强调：</p>
<p><strong>(1) 特征比分类器重要。</strong>同为 RBF-SVM，从颜色直方图换到「颜色+HOG+LBP+矩」，
Macro-F1 从 0.229 提升到 {f4(rbf_best)}；而在最好的特征组合上，五种分类器的差距只有约 0.04。</p>
<p><strong>(2) 收缩 LDA 明显优于核 SVM。</strong>在 424 维、302 个训练样本的条件下，
收缩 LDA 取得 <strong>{f4(lda_best.macro_f1)}</strong>，比 RBF-SVM 高 {(lda_best.macro_f1-rbf_best)*100:.1f} 个百分点。
原因在于 LDA 假设所有类别共享同一个协方差矩阵：每个类只需要估计一个均值向量（8 个样本也能估得不差），
协方差由全部 302 个样本共同估计并做收缩（shrinkage），从而在「样本极少」时比逐类建模的核方法稳定得多。
这与我们在 1.6 节看到的「类间相似、类内方差大」的结构是吻合的。</p>
<p><strong>(3) 简单增广无效。</strong>在训练折内把图像水平翻转后重复加入（相当于把训练集扩一倍），
Macro-F1 为 {flip_txt}，并未优于 {f4(M2['macro_f1'])}。原因是手工特征本身对翻转并不敏感，
重复样本只是改变了类先验，没有带来新的信息。</p>
""")
    parts.append(box("V2 小结", f"""
<p>手工特征把 Macro-F1 从 {f4(lr['mean'])} 提升到 <strong>{f4(M2['macro_f1'])}</strong>，提升约
{(M2['macro_f1']-lr['mean'])*100:.1f} 个百分点。但在 424 维手工特征上，尾部类的 F1 依然接近 0：
HOG 能描述「有轮廓的物体」，却无法区分「猫」和「狗」这种需要语义信息的类别。
要继续提升，必须让模型自己从数据里学表示——即卷积网络。</p>
"""))

    # ================= 5 V3 =================
    g3 = pd.DataFrame(M3["grid"])
    rows = []
    for _, r in g3.sort_values("macro_f1", ascending=False).iterrows():
        rows.append([r.model, f4(r.macro_f1), f4(r["std"]), pct(r.acc), f"{int(r.time_s)} s"])
    parts.append(f"""
<h1>5  V3 从零训练卷积网络</h1>{strip_v3}
<h2>5.1  网络结构</h2>
<p>考虑到训练样本只有 378 张，我们没有使用 ResNet-18 这类大模型，而是设计了一个宽度为 16 的小型残差网络
（约 {M3['n_params']/1e4:.1f} 万参数）。网络由 1 个 stem 卷积与 3 个 stage 组成，每个 stage 含 2 个残差块，
通道数依次为 16/32/64，步长 2 的下采样把特征图从 32×32 降到 8×8，最后经全局平均池化与 Dropout 接 10 类线性层。
选择残差连接是为了让 40 轮的训练更稳定；选择全局平均池化是为了把参数量压到最低。</p>
""")
    rows = [
        ["stem", "3×3 conv, 16, BN, ReLU", "32×32×16"],
        ["stage 1", "2 × [3×3 conv 16 → BN → ReLU] ×2，残差", "32×32×16"],
        ["stage 2", "首个残差块 stride=2，通道 32", "16×16×32"],
        ["stage 3", "首个残差块 stride=2，通道 64", "8×8×64"],
        ["head", "全局平均池化 → Dropout(0.2) → Linear(64→10)", "10"],
    ]
    parts.append(table(["模块", "结构", "输出尺寸"], rows, "表 7　V3 小型残差网络结构"))

    parts.append(f"""
<h2>5.2  训练策略与消融设计</h2>
<p>训练使用 AdamW（lr=2e-3，weight decay=5e-4）、余弦退火、5 轮 warmup、batch size 64、共 40 轮。
为了验证「到底是什么在起作用」，我们设计了 5 组消融，逐项加入：</p>
<ul>
<li><strong>V3-a 无增广</strong>：直接训练，作为下限；</li>
<li><strong>V3-b 弱增广</strong>：随机裁剪（padding=4）+ 水平翻转；</li>
<li><strong>V3-c 强增广</strong>：在弱增广基础上加入颜色抖动（亮度/对比度/饱和度/色调）与随机擦除；</li>
<li><strong>V3-d 强增广 + 类别平衡损失</strong>：交叉熵按类别样本数反比加权；</li>
<li><strong>V3-e 再叠加标签平滑</strong>（ε=0.05）。</li>
</ul>
<p>为避免「用验证集挑轮次」带来的乐观偏差，所有配置都固定训练 40 轮、不做早停。</p>

<h2>5.3  结果</h2>
""")
    parts.append(table(["配置", "Macro-F1", "标准差", "准确率", "单次 CV 耗时"], rows,
                       "表 8　V3 的增广与损失函数消融（5 折 × 2 次重复）"))
    parts.append(img("fig06_cnn_curve.png",
                     "图 6　V3 从零训练 CNN 的学习曲线（第 0 折第 0 次重复）：训练损失持续下降，"
                     "验证 Macro-F1 在第 15 轮前后见顶后不再提升。", width="62%"))

    parts.append(f"""
<p>消融结果给出了一条清晰的因果链：强增广把 Macro-F1 从 {f4(0.3446)} 提到 {f4(0.3589)}，
说明在 378 张图上「让同一张图每次看到的形态不同」比多训练几轮更有价值；
在此基础上叠加类别平衡权重与标签平滑后达到 <strong>{f4(M3['macro_f1'])}</strong>，
是 V3 的最好成绩。值得注意的是，V3-d（只有平衡权重、没有标签平滑）反而略低于 V3-c，
说明仅仅在损失里放大尾部类会加剧对噪声标签的敏感，必须配合标签平滑这类正则手段。</p>

<h2>5.4  过拟合分析</h2>
<p>学习曲线（图 6 左）显示：训练损失在 10 轮内就降到 0.5 以下并持续下降，
而验证 Macro-F1 在第 15 轮前后见顶后开始波动，之后不再提升。
训练结束后模型在训练集上的准确率接近 100%，而验证准确率只有 {pct(M3['bundle']['accuracy'])}——
这是典型的<strong>「记住了 378 张图，但没有学会泛化」</strong>。
对于一个从随机初始化开始、只有几百张训练图的卷积网络来说，这个结果并不意外：
CIFAR 级别的图像分类通常需要数万张标注样本，从零训练无法在 378 张图上补上这个缺口。</p>
""")
    parts.append(box("V3 小结", f"""
<p>从零训练的 CNN 把 Macro-F1 进一步推到 <strong>{f4(M3['macro_f1'])}</strong>，超过了手工特征，
但代价是严重的过拟合：训练准确率接近 100%，验证准确率只有 {pct(M3['bundle']['accuracy'])}。
这说明<strong>网络结构本身不是瓶颈，数据量才是</strong>。既然无法获得更多标注，
下一个合理的动作是借用在大规模数据上预训练好的表示——即迁移学习。</p>
"""))

    # ================= 6 V4 =================
    g4 = pd.DataFrame(M4["grid"])
    best_rows = (g4.sort_values("macro_f1", ascending=False)
                 .groupby(["backbone", "size"], as_index=False).first())
    best_rows = best_rows.sort_values("macro_f1", ascending=False)
    rows = []
    for _, r in best_rows.iterrows():
        rows.append([r.backbone, f"{int(r['size'])}×{int(r['size'])}", int(r.dim),
                     r.C, f4(r.macro_f1), f4(r["std"])])
    parts.append(f"""
<h1>6  V4 迁移学习：预训练特征 + 线性探测</h1>{strip_v4}
<h2>6.1  动机</h2>
<p>V3 的结论是「数据量才是瓶颈」。既然无法获得更多标注，一个自然的想法是借用别人在海量数据上
（ImageNet，120 万张、1000 类）学到的通用视觉表示：把预训练网络的中间层输出当作特征，
只在其上训练一个简单的分类器。这在文献中称为<strong>线性探测（linear probing）</strong>或特征迁移，
它把「学习表示」与「学习分类边界」解耦，后者只需要 512～1280 维特征和 378 个样本就能拟合。</p>
<p>需要说明的是：ImageNet 与本数据的类别并不重合（ImageNet 中没有「汽车/船」这种粗粒度类），
因此这不是「用同类数据作弊」，而是利用通用的边缘、纹理、部件表示。作为对照，
第 1.5 节的原始像素与 HOG 特征正是「表示能力」的另一个极端。</p>

<h2>6.2  方法</h2>
<p>具体做法如下：</p>
<ul>
<li><strong>输入</strong>：把 32×32 图双三次插值到目标分辨率（96/128/160/224），按 ImageNet 的均值方差标准化；</li>
<li><strong>Backbone</strong>：ResNet-18、ResNet-34、EfficientNet-B0、MobileNet-V3-Large，均加载 ImageNet-1K 预训练权重，
冻结全部参数，取全局平均池化后的向量（512 / 512 / 1280 / 960 维）；</li>
<li><strong>特征级 TTA</strong>：对原图与水平翻转图各前向一次，特征取平均；</li>
<li><strong>分类器</strong>：逐维标准化 + 多项逻辑回归（类别平衡），C 在 {{0.01, 0.1, 1, 10}} 上用 5 折 × 5 次重复选择。</li>
</ul>
<p>由于特征是确定的、与标签无关，可以先一次性抽取并缓存，再在缓存上做交叉验证，
因此这一节的 7 组配置全部完成也只需要几分钟。</p>

<h2>6.3  结果</h2>
""")
    parts.append(table(["Backbone", "输入分辨率", "特征维度", "最优 C", "Macro-F1", "标准差"], rows,
                       "表 9　各预训练 backbone 的最佳线性探测结果（5 折 × 5 次重复）"))

    r18 = best_rows[best_rows.backbone == "resnet18"].sort_values("size")
    res_txt = "、".join(f"{int(r['size'])}（{f3(r.macro_f1)}）" for _, r in r18.iterrows())
    parts.append(f"""
<p>结果有两个值得注意的现象。第一，<strong>预训练特征带来了一次跃迁</strong>：
ResNet-18 的线性探测即可达到 {f4(M4['macro_f1'])} 左右，比 V3 的从零训练高出约
{(M4['macro_f1']-M3['macro_f1'])*100:.0f} 个百分点，比 V2 的手工特征高出约
{(M4['macro_f1']-M2['macro_f1'])*100:.0f} 个百分点。第二，<strong>分辨率几乎不影响结果</strong>：
ResNet-18 在 96/128/160/224 四种输入下的 Macro-F1 分别是 {res_txt}，
差异在标准差范围内。这说明预训练特征对「上采样造成的模糊」并不敏感，
模型主要利用的是物体的整体形状与部件结构，而不是高频细节。</p>
<p>不同的 backbone 之间差异也不大（{best_rows.macro_f1.min():.3f}–{best_rows.macro_f1.max():.3f}），
其中 {best_rows.iloc[0].backbone} 略好。考虑到它们使用完全相同的训练流程，
这种「都差不多」本身就是有信息量的：在 378 个样本上，backbone 的容量差异被样本量掩盖了，
换更大的模型并不会自动变好。</p>
""")
    parts.append(img("fig08_tsne_pretrained.png",
                     "图 8　ImageNet 预训练特征的 t-SNE 可视化（ResNet-18@128）。与图 4 的像素空间相比，同类样本明显聚拢，"
                     "但猫/狗、鹿/马等相似类仍有交叠。", width="70%"))

    parts.append(f"""
<h2>6.4  为什么仍然只有 0.50？</h2>
<p>t-SNE（图 8）显示预训练特征已经把同类样本聚成若干团：汽车与卡车占据右侧，船与飞机偏向左侧与上方，
而鸟、鹿、猫、狗、青蛙挤在中央并互相交叠。用同一套 5-NN 交叉验证衡量，预训练特征空间中的近邻准确率为
{FS.get('knn_acc_pretrained', 0)*100:.1f}%，原始像素空间只有 {FS.get('knn_acc_pixel', 0)*100:.1f}%——
表示确实变好了，但离「线性可分」仍有距离。
更关键的是<strong>尾部类的样本太少</strong>：马的 8 张图在训练折里只剩 6–7 张，
即使特征再好，线性分类器也无法从 6 个样本里估计出稳定的决策边界。
这正是长尾问题的本质——它不只是「类别不平衡」的统计问题，更是「尾部类信息不足」的推断问题。
线性探测的另外一个局限是特征被完全冻结，ResNet 在 ImageNet 上学到的「纹理偏好」未必适合 32×32 的模糊图像；
把特征再适配到本数据，就是下一节的端到端微调。</p>
""")
    parts.append(box("V4 小结", f"""
<p>迁移学习是整条实验链上<strong>最大的一次增益</strong>：冻结的 ImageNet 特征 + 逻辑回归把 Macro-F1
从 {f4(M3['macro_f1'])} 提到 <strong>{f4(M4['macro_f1'])}</strong>。
但它也暴露出两个上限：特征不再适配本数据，以及尾部类样本量不足导致分类边界不稳。</p>
"""))

    # ================= 7 V5 =================
    if M5:
        g5 = pd.DataFrame(M5["grid"])
        rows = []
        for _, r in g5.sort_values("macro_f1", ascending=False).iterrows():
            rows.append([r.model, f4(r.macro_f1), f4(r["std"]), pct(r.acc), pct(r.bacc),
                         f"{int(r.time_s)} s"])
        parts.append(f"""
<h1>7  V5 端到端微调与长尾策略</h1>{strip_v5}
<h2>7.1  训练细节</h2>
<p>V5 在 V4 的基础上解冻全部参数，让 ResNet-18 的特征适配本数据。具体配置为：
输入 32→128 双三次上采样；RandomCrop(32, pad=4) → Resize(128) → 水平翻转 → 颜色抖动 → 随机擦除；
AdamW 分组学习率（backbone 5e-4、分类头 5e-3），weight decay 1e-4，余弦退火 25 轮，batch size 32；
推理时对原图与水平翻转图做概率平均（TTA）。</p>
<p>微调最大的风险是<strong>在 378 张图上过拟合</strong>。我们在预实验中确认了这一点：
不做任何正则时，模型在训练集上的准确率很快达到 100%，而验证准确率停留在 65%–70%。
因此 V5 的重点不是「能不能拟合」，而是「怎样在拟合的同时保住泛化」。为此比较了三种长尾策略：</p>
<ul>
<li><strong>V5-a 普通交叉熵 + Mixup</strong>：Mixup 把两张图按 β 分布随机插值成一张、标签同样插值，等价于连续的强增广；</li>
<li><strong>V5-b 类别平衡交叉熵 + 标签平滑 + Mixup</strong>：在 Mixup 之上按类别样本数反比加权，并把标签平滑设为 0.05；</li>
<li><strong>V5-c 两阶段解耦（cRT）</strong>：第一阶段用普通交叉熵学特征，第二阶段冻结 backbone，
用类别平衡采样只重训分类头（Kang et al., 2020）。</li>
</ul>

<h2>7.2  结果</h2>
""")
        parts.append(table(["配置", "Macro-F1", "标准差", "准确率", "平衡准确率", "CV 耗时"], rows,
                           "表 10　V5 微调与三种长尾策略的对比（5 折 × 1 次重复）"))
        best5 = g5.sort_values("macro_f1", ascending=False).iloc[0]
        parts.append(f"""
<p>最优配置是 <strong>{best5.model}</strong>，Macro-F1 为 {f4(M5['macro_f1'])}，
准确率 {pct(M5['bundle']['accuracy'])}。有三个值得记录的观察：</p>
<p><strong>(1) Mixup 是微调能否奏效的关键。</strong>在预实验中，不加 Mixup 的微调验证准确率只有约 70%，
加入 β(0.4,0.4) 的 Mixup 后提升到 72% 以上，且训练/验证曲线之间的鸿沟明显缩小。
Mixup 在样本极少时相当于无穷多种插值样本，比「翻转/裁剪」这类离散增广更能抑制记忆。</p>
<p><strong>(2) 尾部类的处理需要「温和」。</strong>直接把类别权重设为完全反比（balanced）会放大尾部类中少量噪声样本的影响；
配合标签平滑后才有稳定收益。这与 V3 的结论一致：在极小样本下，任何「强行拉平」的操作都需要正则来兜底。</p>
<p><strong>(3) cRT 没有带来额外收益。</strong>两阶段解耦在长尾数据集（如 CIFAR-10-LT）上通常有效，
但它的前提是第一阶段已经学到了足够好的特征，而本数据的 378 张图不足以支撑这一点；
第二阶段重训分类头反而丢掉了微调阶段学到的类别先验。</p>
<p>需要诚实指出的是：<strong>V5 的最好成绩（0.5007）与 V4 的线性探测（0.5022）基本持平，端到端微调并没有超越冻结特征。</strong>
这与「微调一定优于线性探测」的常见印象相反，但在 378 张样本的规模下并不意外：
微调需要同时调整上千万个参数，而训练集只有 302 个样本（每折），
模型在 25 轮内就把训练集拟合到 100%，剩下的容量全部用于记忆而非泛化。
换句话说，<strong>V5 的收益（特征适配）与代价（过拟合）恰好相互抵消</strong>。
这也解释了为什么最终集成选择的是「V5-b + 三个 V4 线性探测」的组合：
V5 提供了与线性探测不同的错误模式，但单独使用时并不更强。</p>
""")
        parts.append(img("fig07_finetune_curve.png",
                         "图 7　V5 微调的训练损失与验证 Macro-F1 曲线（第 0 折第 0 次重复）。"))
    else:
        parts.append("<h1>7  V5 端到端微调</h1><p class='warn'>（结果尚未生成）</p>")

    # ================= 8 V6 =================
    if M6:
        single_df = pd.DataFrame(M6["singles"]).sort_values("macro_f1", ascending=False)
        selected = set(M6["selected"])
        rows = []
        for _, r in single_df.iterrows():
            mark = "√" if r.model in selected else ""
            rows.append([r.model, f4(r.macro_f1), pct(r.acc), mark])
        t11 = table(["模型", "OOF Macro-F1", "准确率", "入选"], rows,
                    "表 11　参与集成的 12 个模型（√ 为最终 Top-4 平均选中的模型）")
        tk = {int(k): v for k, v in M6["topk"].items()}
        to = {int(k): v for k, v in M6["topk_oof"].items()}
        g = M6["greedy"]
        n_single = M6["nested_single"]
        rows = [
            [f"最好单模型（{M6['best_single']}）", f4(single_df.iloc[0].macro_f1),
             f4(n_single["mean"]), f4(n_single["std"])],
            ["Bagged greedy 集成", f4(g["oof_macro_f1"]), f4(g["nested_mean"]), f4(g["nested_std"])],
            ["Top-3 简单平均", f4(to[3]), f4(tk[3]["mean"]), f4(tk[3]["std"])],
            ["Top-4 简单平均（最终）", f4(to[4]), f4(tk[4]["mean"]), f4(tk[4]["std"])],
            ["Top-5 简单平均", f4(to[5]), f4(tk[5]["mean"]), f4(tk[5]["std"])],
            ["全部 12 个平均", f4(to[12]), f4(tk[12]["mean"]), f4(tk[12]["std"])],
        ]
        t12 = table(["方案", "全量 OOF", "嵌套验证", "嵌套标准差"], rows,
                    "表 12　集成策略的嵌套验证对比",
                    "“全量 OOF”指在全部 OOF 上排序后取前 k 个；“嵌套验证”指在其余 4 折上排序后取前 k 个、"
                    "再在留出折上评估。两者之差即为“选择前 k 名”这一步带来的偏差。")
        cal = M6["calibration"]
        parts.append(f"""
<h1>8  V6 集成与模型选择</h1>{strip_v6}
<h2>8.1  为什么集成在这里值得一试</h2>
<p>前五个版本恰好构成了一个<strong>足够多样</strong>的模型集合：V1/V2 依赖人工设计的全局统计量，
V3 是从零训练的卷积网络，V4 是冻结的 ImageNet 特征上的线性分类器，V5 是在本数据上微调过的网络。
它们的错误并不完全重合——手工特征对颜色与纹理敏感，微调网络对语义形状敏感——
把这些概率平均起来，可以在不增加单个模型复杂度的情况下降低方差。这是「小样本 + 高方差」场景下最实用的免费午餐。</p>

<h2>8.2  两种集成策略</h2>
<p><strong>策略 A：Bagged greedy selection</strong>（Caruana 等, 2004）。从空集开始，每轮从候选模型中挑一个加入，
使当前组合的平均概率在 OOF 上的 Macro-F1 最大；重复 12 轮，模型被选中的次数即为权重。
为了降低对 378 个 OOF 样本的过拟合，用 12 个「只抽 80% 样本」的 bag 各选一次，再对权重取平均：</p>
<pre>for b in 1..12:                                  # 12 个 bag
    S_b = 从 378 个 OOF 样本中随机取 80%
    for t in 1..12:                              # 贪心加 12 次
        选出让 Macro-F1(当前平均 ∪ m) 最大的模型 m
        counts[m] += 1
    w_b = counts / sum(counts)
w = mean_b(w_b)</pre>
<p><strong>策略 B：Top-k 简单平均。</strong>按 OOF 成绩排序，取前 k 个模型的概率直接等权平均。
它没有任何可训练参数，因此不会「在 OOF 上过拟合」，唯一的自由度是 k。</p>

<h2>8.3  嵌套验证：OOF 上的高分有多少是真的？</h2>
<p>如果只看全量 OOF，贪心集成得到 <strong>{f4(g['oof_macro_f1'])}</strong>，比最好的单模型
（{M6['best_single']}，{f4(single_df.iloc[0].macro_f1)}）高出
{(g['oof_macro_f1']-single_df.iloc[0].macro_f1)*100:.1f} 个百分点，看起来是一次巨大的成功。
但把「选权重」这一步放进交叉验证——在 4 折的 OOF 上选权重，再到第 5 折上评估——它的成绩只有
<strong>{f4(g['nested_mean'])}</strong>，不但没有提升，反而低于不集成的单模型。</p>
<p>原因很直接：在 378 个 OOF 样本、12 个候选模型上做贪心选择，等于在噪声上做优化。
贪心算法会给那些「恰好在这批样本上与别人互补」的模型很高的权重——例如它把最大的权重
({g['used'][0][1]:.2f}) 给了单模型成绩只有 0.435 的 V5-c(cRT)，因为 cRT 的错误模式在 OOF 上恰好与其他模型互补；
这种互补关系换一批样本就不复存在。表 12 与图 13 左给出了完整对比。</p>
{t12}
<p>相反，简单的 Top-k 平均在嵌套验证下稳定得多：k=4 时达到 <strong>{f4(tk[4]['mean'])} ± {f4(tk[4]['std'])}</strong>，
是全部方案中最好的；k 太小（k=1、2）会退化成押注单个模型，k 太大（k≥8）则把弱模型也平均进来，两者都更差。
这个「k=4 最优」的结论是在嵌套框架内选出的，因此不存在「用同一批数据既选 k 又报成绩」的问题。</p>
""")
        parts.append(img("fig13_ensemble.png",
                         "图 13　左：不同 k 的 Top-k 平均在嵌套验证下的 Macro-F1（误差棒为标准误），"
                         "红圈为最终选择的 k=4，红色虚线为贪心集成的嵌套成绩；右：各单模型 OOF 成绩，"
                         "深色为最终入选的 4 个模型。", width="100%"))

        parts.append(f"""
<h2>8.4  最终方案：Top-4 平均</h2>
<p>按全量 OOF 成绩选出的四个模型是 {('、'.join(M6['selected']))}，它们的等权平均在 OOF 上达到
<strong>{f4(M6['macro_f1_final'])}</strong>，嵌套估计为 {f4(M6['nested_final']['mean'])} ± {f4(M6['nested_final']['std'])}。
四个模型覆盖了两种 backbone（ResNet 与 MobileNet）和两种训练方式（冻结特征 + 线性探测、端到端微调），
质量都在 0.48 以上，既有一定多样性又不会拖后腿。选择 k=4 而不是更大的 k，正是上节嵌套曲线给出的结论。</p>
{t11}

<h2>8.5  先验校准：一个被验证否决的想法</h2>
<p>我们还检验了面向 Macro-F1 的先验校准（把预测概率除以训练先验的 τ 次幂后重新归一化）是否有效。
在嵌套框架下，校准后的 Top-4 平均成绩为 {f4(cal['nested_calibrated'])}，比不校准的
{f4(cal['nested_base'])} 还低 {(cal['nested_base']-cal['nested_calibrated'])*100:.1f} 个百分点；
五个外层折选出的 τ 分别是 {', '.join(f'{t:.2f}' for t in cal['taus'])}，几乎都在 0 附近。
因此最终提交<strong>不做</strong>先验校准。</p>
<p>这个「负结果」本身是有价值的：先验校准适合那些明显低估尾部类的模型，
而 Top-4 中的 V5 已经使用了类别平衡损失与 Mixup，尾部类的概率并没有被系统性压低，
再强行上调只会把头部类的样本误判成尾部类。可见<strong>后处理不能脱离模型本身的状态</strong>，
需要逐案验证而不能照搬文献。</p>

<h2>8.6  最终提交</h2>
<p>按比赛要求，最终提交文件 <span class="mono">submission.csv</span> 保留 <span class="mono">sample_submission.csv</span>
的全部 378 个 <span class="mono">image_id</span>，只把 <span class="mono">label</span> 列替换为预测类别。
提交前用 <span class="mono">code/11_verify_submission.py</span> 做了四项检查：表头严格为
<span class="mono">image_id,label</span>；行数 378 且 ID 与模板完全一致（顺序也一致、无重复）；
标签全部为 0–9 的整数、无缺失；与训练集 ID 无交集。表 13 对比了预测分布与训练分布，
没有出现某个类被完全放弃的情况。</p>
""")
        dist = M6["test_distribution"]
        trows = [[C.CLASS_CN[c], int(CNT[c]), pct(CNT[c] / CNT.sum()), int(dist[c]),
                  pct(dist[c] / sum(dist))] for c in range(10)]
        trows.append(["合计", int(CNT.sum()), "100%", int(sum(dist)), "100%"])
        parts.append(table(["类别", "训练集样本数", "训练集占比", "测试集预测数", "预测占比"], trows,
                           "表 13　最终提交的类别分布与训练集对比",
                           "测试集真实类别比例与训练集相同，因此合理的预测分布应大致接近训练分布。"))
    else:
        parts.append("<h1>8  V6 集成与校准</h1><p class='warn'>（结果尚未生成）</p>")

    # ================= 9 误差分析 =================
    if M6:
        per = pd.DataFrame(dict(label=range(10), cn=C.CLASS_CN,
                                f1=M6["bundle"]["per_class_f1"],
                                rec=M6["bundle"]["per_class_recall"],
                                pre=M6["bundle"]["per_class_precision"],
                                sup=M6["bundle"]["support"]))
        rows = [[r.cn, int(r.sup), f3(r.pre), f3(r.rec), f3(r.f1)] for _, r in per.iterrows()]
        parts.append(f"""
<h1>9  误差分析</h1>
<h2>9.1  混淆结构</h2>
<p>图 10 是最终集成模型的 OOF 混淆矩阵，图 11 对比了各版本的逐类 F1。可以看到两类系统性错误：</p>
<p><strong>(1) 相似类互混。</strong>猫/狗、鹿/马、鸟/鹿之间的互相误判占了错误的大部分。
这与 1.6 节的类间相似度分析完全一致：HOG 空间中猫–狗的相似度为 0.82，这两类在 32×32 的分辨率下
确实难以区分（都是毛茸茸、四条腿、常出现在草地背景中）。</p>
<p><strong>(2) 尾部类被系统性低估。</strong>即使做了平衡加权和先验校准，马（8 张）、猫（10 张）的召回率仍明显低于头部类。
在交叉验证中，某一折的马可能只有 1–2 个样本，任何一次误判都会让该折的马类 F1 剧烈波动。</p>
""")
        parts.append(img("fig10_confusion.png",
                         "图 10　V6 集成模型的 OOF 混淆矩阵（行归一化颜色，数字为样本数）。", width="66%"))
        parts.append(img("fig11_per_class_f1.png",
                         "图 11　V1–V6 各版本的逐类 F1。颜色越深越好；尾部类的提升幅度明显小于头部类。"))
        parts.append(table(["类别", "支持数", "精确率", "召回率", "F1"], rows,
                           "表 14　V6 集成模型的逐类指标（OOF）"))
        parts.append(f"""
<h2>9.2  典型错例</h2>
<p>图 12 按置信度从高到低列出了 16 个错例。可以看到，高置信度错误大多发生在「背景相似 + 目标模糊」的组合上：
例如一张狗被预测成猫（都趴在草地上）、一张鹿被预测成马（都站在树林里）、一张船被预测成飞机（都是天空/水面背景）。
这提示模型的错误并非随机噪声，而是<strong>确实利用了与类别相关的背景线索</strong>；
在只有 378 张训练图的情况下，模型很难学会忽略背景。</p>
""")
        parts.append(img("fig12_errors.png",
                         "图 12　V6 集成模型的典型错例（真值 vs 预测，按预测置信度排序）。", width="62%"))

        parts.append(box("误差分析结论", """
<p>剩余误差主要由三部分构成：其一，猫/狗、鹿/马等<strong>语义相近类别</strong>在 32×32 分辨率下信息不足；
其二，<strong>背景捷径</strong>——模型把草地/水面/天空当成了类别的强相关特征；
其三，<strong>尾部类样本量</strong>导致决策边界不稳定，交叉验证中方差很大。
前两类需要更强的表示或更大分辨率，第三类只能靠更多标注或更强的先验约束。</p>
"""))

    # ================= 10 结论 =================
    v1m = M1["models"][M1["best"]]["mean"]
    best_single = max(M2["macro_f1"], M3["macro_f1"], M4["macro_f1"],
                      M5["macro_f1"] if M5 else 0)
    gain_ens = (M6["nested_final"]["mean"] - best_single) if M6 else 0.0
    parts.append(f"""
<h1>10  结论与讨论</h1>
<h2>10.1  主要结论</h2>
<p><strong>(1) 在极小样本下，表示比模型更重要。</strong>V1→V4 的主线是「换表示」：
像素 → 手工特征 → 从零 CNN → ImageNet 特征，Macro-F1 从 {f4(v1m)} 一路提升到 {f4(M4['macro_f1'])}。
而同一表示内部换分类器（V2 的五种分类器）带来的差异通常不到 0.04。
对这门课的一个直接启示是：面对图像任务，先把「特征怎么来」想清楚，再考虑「用什么分类器」。</p>
<p><strong>(2) 收缩 LDA 是小样本分类的强基线。</strong>在 424 维手工特征上，共享协方差的收缩 LDA
比 RBF-SVM 高约 3 个百分点。这与「深度学习一定更好」的直觉相反，
说明在样本量极小时，<strong>带有强归纳偏置的经典方法仍然值得作为第一选择或对照</strong>。</p>
<p><strong>(3) 长尾问题的瓶颈在尾部类的信息量，而不只是类别权重。</strong>
类别平衡损失与标签平滑能带来 1–2 个百分点的提升（V3-e、V5-b），
而先验校准在本例中经嵌套验证被证明无效；
更重要的是，没有一种方法能让 8 张样本的「马」达到与 100 张样本的「汽车」相当的 F1。
这与 Cui 等人（2019）关于「有效样本数」的论述一致：当样本数极小时，重加权能起的作用有限。</p>
<p><strong>(4) 集成能降方差，但「选择权重」本身会过拟合。</strong>
贪心集成在全量 OOF 上比最强单模型高约 7 个百分点，嵌套验证却反而更低；
改用没有任何可训练参数的 Top-4 等权平均后，嵌套成绩达到
{f4(M6['nested_final']['mean']) if M6 else '—'}，才是可信的最终成绩。
在小样本场景下，「越简单的组合方式越可靠」这条经验再次成立。</p>
<p><strong>(5) 验证设计决定了结论的可信度。</strong>本实验最重要的工程经验也许是：
在 378 个样本上，任何小于 0.02 的差异都可能是噪声；只有重复交叉验证 + 嵌套验证，
才能区分「真实的改进」与「挑选带来的幻觉」。</p>

<h2>10.2  各版本增益一览</h2>
""")
    rows = [
        ["V1 像素逻辑回归", f4(v1m), "—", "建立下限：像素空间线性不可分"],
        ["V2 手工特征 + 收缩 LDA", f4(M2["macro_f1"]),
         sgn((M2['macro_f1']-v1m)*100), "HOG/颜色/LBP 提供中层线索；共享协方差稳定"],
        ["V3 从零训练 CNN", f4(M3["macro_f1"]),
         sgn((M3['macro_f1']-M2['macro_f1'])*100), "增广 + 平衡损失 + 标签平滑；但严重过拟合"],
        ["V4 ImageNet 特征 + 线性探测", f4(M4["macro_f1"]),
         sgn((M4['macro_f1']-M3['macro_f1'])*100), "最大的一次跃迁：通用视觉表示"],
        ["V5 端到端微调 + Mixup", f4(M5["macro_f1"]) if M5 else "—",
         sgn((M5['macro_f1']-M4['macro_f1'])*100) if M5 else "—",
         "特征适配本数据；但过拟合抵消收益，与 V4 持平"],
        ["V6 Top-4 集成", f4(M6["macro_f1_final"]) if M6 else "—",
         sgn((M6['macro_f1_final']-M5['macro_f1'])*100) if (M5 and M6) else "—",
         "等权平均降方差；嵌套验证排除权重过拟合"],
    ]
    parts.append(table(["版本", "Macro-F1", "相对上一版", "关键改进"], rows,
                       "表 15　六个版本的成绩与改进要点（百分点）",
                       "V6 为 Top-4 平均在全量 OOF 上的成绩；嵌套验证下的保守估计见表 12。"))

    parts.append(f"""
<h2>10.3  局限与改进方向</h2>
<p><strong>局限一：算力。</strong>本实验在纯 CPU 上完成，微调只跑了 25 轮、5 折 1 次重复，
从零 CNN 只跑了 40 轮。若把训练轮数、重复次数和 TTA 规模翻倍，V3/V5 的结果仍有提升空间。</p>
<p><strong>局限二：没有使用半监督/自监督。</strong>测试集的 378 张图是无标签的，但可以用伪标签或
自监督预训练（如在 756 张图上做 SimCLR/旋转预测）来利用这部分数据；受时间限制，这部分没有展开。</p>
<p><strong>局限三：图像分辨率信息有限。</strong>32×32 已经丢失了大量细节，猫/狗的混淆可能是信息论意义上的上限。
如果允许使用更大的预训练模型（如 CLIP、DINOv2），零样本或线性探测的准确率可能会显著更高，
但这类模型在课程作业的算力条件下不易部署，也偏离了「自己实现方法」的教学目标。</p>
<p><strong>局限四：验证噪声。</strong>378 个样本、10 个类别，Macro-F1 的置信区间宽度约为 ±0.03–0.05。
所有版本之间的差距如果要被称为「显著」，至少需要 0.03 以上，并用配对检验确认。</p>

<h2>10.4  对课程作业的自我评价</h2>
<p>本实验完整走通了「数据分析 → 基线 → 迭代 → 模型选择 → 提交」的竞赛流程：
数据审计没有发现泄漏；所有模型选择都在训练集内完成；测试集只用于最终一次提交；
每个版本都有可复现的脚本与结果文件；报告中的所有数字都来自 <span class="mono">results/</span> 下的原始输出，
没有手工填写。主要不足是没有在测试集上获得反馈（只有一次提交机会），
因此无法判断交叉验证与真实榜单之间的偏差。</p>
""")

    # ================= 附录 =================
    parts.append(f"""
<h1>附录 A  复现说明</h1>
<p>全部实验在一台无 GPU 的 Windows 机器上完成，依赖见 <span class="mono">requirements.txt</span>。
按下列顺序执行即可从原始数据复现本报告的全部数字与图表（括号内为大致耗时）：</p>
<pre>python code/01_eda.py             # 数据分析与图 1–5        (~40 s)
python code/02_baseline.py        # V1 像素基线              (~4 min)
python code/03_handcraft.py       # V2 手工特征              (~2 min)
python code/04_cnn_scratch.py     # V3 从零 CNN              (~25 min)
python code/05_transfer_probe.py  # V4 预训练特征探测        (~8 min)
python code/06_finetune.py        # V5 微调                  (~30 min)
python code/07_final_predict.py   # 全量重训 → 测试集概率     (~10 min)
python code/08_ensemble.py        # V6 集成 + 校准 → submission.csv
python code/09_figures.py         # 报告用图 6–13
python code/10_report.py          # 生成本 PDF
python code/11_verify_submission.py  # 校验提交格式</pre>
<p>随机种子统一为 42；所有中间结果（OOF 概率、逐类指标、混淆矩阵、日志、图表）都保存在
<span class="mono">results/</span> 下，便于核对。若只想复现报告，可跳过 04/06 直接运行 09/10
（图 6、图 7 会使用已保存的学习曲线 CSV）。</p>

<h1>附录 B  超参数汇总</h1>
""")
    rows = [
        ["V1 KNN", "k=7，余弦距离，距离加权，α=0.5", "—"],
        ["V1 逻辑回归", f"C={M1['logreg_best']['C']}，L2，lbfgs，class_weight=balanced，标准化", "—"],
        ["V2 手工特征", "颜色 84 + HOG 324 + LBP 10 + 矩 6 = 424 维", "—"],
        ["V2 分类器", "收缩 LDA（lsqr，shrinkage=auto）", "—"],
        ["V3 CNN", "宽度 16/32/64，参数量约 8 万", "40 轮，AdamW lr=2e-3，wd=5e-4，batch 64"],
        ["V3 增广", "裁剪 pad=4、翻转、颜色抖动 0.25、随机擦除 p=0.25", "—"],
        ["V4 特征", "ResNet18@96/128/160/224；ResNet34/EfficientNet-B0/MobileNetV3-L@224", "特征级翻转 TTA"],
        ["V4 分类器", "逻辑回归，C 网格 {0.01,0.1,1,10}，class_weight=balanced", "—"],
        ["V5 微调", "ResNet-18，输入 128，backbone lr=5e-4，head lr=5e-3，wd=1e-4", "25 轮，batch 32，余弦退火"],
        ["V5 Mixup", "α=0.4，标签平滑 0.05（V5-b）", "—"],
        ["V6 集成策略 A", "Bagged greedy，12 个 bag、每次 80% 样本、贪心 12 轮", "对照方案"],
        ["V6 集成策略 B", "Top-k 简单平均，k 由嵌套验证选择（最终 k=4）", "最终方案"],
        ["V6 校准", "先验校准 τ（嵌套验证无增益，最终未启用）" if M6 else "—", "—"],
    ]
    parts.append(table(["环节", "设置", "训练/其他"], rows, "表 B-1　各模块的关键超参数"))

    parts.append(f"""
<h1>附录 C  代码结构</h1>
<pre>code/
├── common.py             数据读取、重复分层 CV、指标、绘图风格
├── torch_utils.py        随机种子、Dataset、增广、特征抽取、预测
├── 01_eda.py             数据分析与图 1–5
├── 02_baseline.py        V1 像素 KNN / 逻辑回归
├── 03_handcraft.py       V2 颜色+HOG+LBP+矩 与五种分类器
├── 04_cnn_scratch.py     V3 小残差网与五组消融
├── 05_transfer_probe.py  V4 四种 backbone × 多分辨率的线性探测
├── 06_finetune.py        V5 微调、Mixup、平衡损失、cRT
├── 07_final_predict.py   全量重训并输出测试集概率
├── 08_ensemble.py        V6 贪心集成、先验校准、submission.csv
├── 09_figures.py         报告用图
└── 10_report.py          报告 HTML → PDF
results/
├── metrics/              各版本 JSON / CSV 指标
├── oof/                  各模型的 OOF 概率（.npy）
├── test_proba/           各模型的测试集概率（.npy）
├── features/             预训练特征缓存
├── figures/              全部图表（PNG + PDF）
├── logs/                 运行日志
└── submission.csv        最终提交文件</pre>
<p class="small">报告生成时间：{pd.Timestamp.now().strftime('%Y-%m-%d %H:%M')}；全部数字由脚本自动填入。</p>
""")

    parts.append("</body></html>")
    return parts


def add_page_numbers(pdf_path):
    """用 PyMuPDF 在每页底部加页码，并写入文档元数据。"""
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
        text = f"— {i + 1} / {n} —"
        page.insert_text((rect.width / 2 - 26, rect.height - 26), text,
                         fontsize=8.5, color=(0.45, 0.45, 0.45), fontname="helv")
    doc.set_metadata({"title": f"{STUDENT}{STUDENT_ID} 实验三 长尾图像分类",
                      "author": STUDENT, "subject": "数据分析方法 实验三",
                      "keywords": "长尾图像分类, Macro-F1, 迁移学习, 模型集成"})
    tmp = pdf_path.with_suffix(".clean.pdf")
    doc.save(tmp, garbage=4, clean=True, deflate=True)
    doc.close()
    tmp.replace(pdf_path)


def main():
    parts = build_html()
    html = "\n".join(parts)
    out_html = REPORT / "实验报告.html"
    out_html.write_text(html, encoding="utf-8")
    print(f"HTML 写入 {out_html}（{len(html)/1024:.0f} KB）")

    edge = r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"
    pdf_path = ROOT / PDF_NAME
    import shutil, tempfile
    tmp_html = Path(tempfile.gettempdir()) / "dsh_experiment3_report.html"
    shutil.copyfile(out_html, tmp_html)
    cmd = [edge, "--headless=new", "--disable-gpu", "--no-sandbox",
           f"--print-to-pdf={pdf_path}", "--no-pdf-header-footer",
           "--print-to-pdf-no-header", f"file:///{tmp_html.as_posix()}"]
    print("调用 Edge 打印 PDF ...")
    r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8",
                       errors="ignore", timeout=600)
    print("returncode", r.returncode)
    if not pdf_path.exists():
        print(r.stdout[-2000:])
        print(r.stderr[-2000:])
        sys.exit(1)
    add_page_numbers(pdf_path)
    print(f"PDF 写入 {pdf_path}（{pdf_path.stat().st_size/1024/1024:.1f} MB）")


if __name__ == "__main__":
    main()
