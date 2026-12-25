"""05 图表：报告中所有图都由本脚本从 results/ 的原始结果生成。

运行：python code/05_figures.py
产物：results/figures/fig1..fig8 (png + pdf)
"""
from __future__ import annotations

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import MultipleLocator

import pipeline as P

plt.rcParams.update({
    "font.sans-serif": ["Microsoft YaHei", "SimHei", "DejaVu Sans"],
    "font.family": "sans-serif",
    "axes.unicode_minus": False,
    "font.size": 9,
    "axes.titlesize": 9.5,
    "axes.labelsize": 9,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 8,
    "axes.grid": True,
    "grid.alpha": 0.28,
    "grid.linewidth": 0.6,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 110,
    "savefig.dpi": 220,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.06,
})

BLUE = "#3B6EA5"
ORANGE = "#D9822B"
GRAY = "#8A8A8A"
GREEN = "#4C9A6B"
RED = "#B94A48"
LR_COLORS = {0.1: "#C0392B", 0.01: "#E67E22", 0.001: "#3B6EA5", 0.0001: "#7D8C99"}


def save(fig, name: str) -> None:
    for ext in ("png", "pdf"):
        fig.savefig(P.FIGS / f"{name}.{ext}")
    plt.close(fig)
    print(f"  saved {name}")


# ---------------------------------------------------------------------------
# 图1 数据污染审计
# ---------------------------------------------------------------------------
def fig1_audit() -> None:
    tr = pd.read_csv(P.RESULTS / "audit_train.csv")
    te = pd.read_csv(P.RESULTS / "audit_test.csv")
    cols = tr["列名"].tolist()
    x = np.arange(len(cols))
    w = 0.38

    fig, axes = plt.subplots(1, 2, figsize=(6.6, 3.0), constrained_layout=True)
    for ax, col_tr, col_te, title, ylab in [
        (axes[0], "清洗前缺失", "清洗前缺失", "(a) 缺失值数量", "行数"),
        (axes[1], "清洗前非法值", "清洗前非法值", "(b) 非法取值数量", "个数"),
    ]:
        v1 = tr[col_tr].to_numpy()
        v2 = te[col_te].to_numpy()
        ax.bar(x - w / 2, v1, w, label="训练集 (445 行)", color=BLUE)
        ax.bar(x + w / 2, v2, w, label="测试集 (446 行)", color=ORANGE)
        ax.set_xticks(x, cols, rotation=35, ha="right")
        ax.set_title(title)
        ax.set_ylabel(ylab)
        ax.set_ylim(0, max(v1.max(), v2.max()) * 1.22)
        for xi, v in zip(x - w / 2, v1):
            if v:
                ax.text(xi, v, f"{int(v)}", ha="center", va="bottom", fontsize=7.5)
        for xi, v in zip(x + w / 2, v2):
            if v:
                ax.text(xi + 0.07, v, f"{int(v)}", ha="left", va="bottom", fontsize=7.5)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper center", ncols=2, frameon=False)
    save(fig, "fig1_data_audit")


# ---------------------------------------------------------------------------
# 图2 清洗前后 Age / Fare 分布
# ---------------------------------------------------------------------------
def fig2_clean_effect() -> None:
    raw = pd.read_csv(P.TRAIN_PATH)
    clean = pd.read_csv(P.RESULTS / "cleaned_train.csv")
    raw_age = pd.to_numeric(raw["Age"], errors="coerce")
    raw_fare = pd.to_numeric(raw["Fare"], errors="coerce")

    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.7), constrained_layout=True)
    for ax, raw_v, clean_v, title in [
        (axes[0], raw_age, clean["Age"], "(a) Age：剔除 −5 / 150 / 999 后补缺"),
        (axes[1], raw_fare, clean["Fare"], "(b) Fare：剔除 −1 / 9999 后补缺\n（512 为真实票价，保留）"),
    ]:
        data = [raw_v.dropna().to_numpy(), clean_v.dropna().to_numpy()]
        bp = ax.boxplot(data, tick_labels=["原始", "清洗后"], patch_artist=True, widths=0.45,
                        medianprops=dict(color="white", linewidth=1.2),
                        flierprops=dict(marker="o", markersize=2.5, alpha=0.5,
                                        markerfacecolor=RED, markeredgecolor="none"))
        for patch, c in zip(bp["boxes"], [GRAY, BLUE]):
            patch.set_facecolor(c)
        ax.set_yscale("symlog", linthresh=10)
        ax.set_title(title)
        ax.set_ylabel("取值（symlog 坐标）")
    save(fig, "fig2_clean_effect")


# ---------------------------------------------------------------------------
# 图3 KNN 准确率与耗时
# ---------------------------------------------------------------------------
def fig3_knn() -> None:
    res = pd.read_csv(P.RESULTS / "knn_results.csv")
    ks = res["k"].to_numpy()

    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.8), constrained_layout=True)
    ax = axes[0]
    ax.errorbar(ks, res["CV准确率"], yerr=res["CV标准差"], marker="o", ms=4.5,
                color=BLUE, capsize=3, lw=1.4, label="5 折 CV（均值±1 标准差）")
    ax.plot(ks, res["测试准确率"], marker="s", ms=4.5, color=ORANGE, lw=1.4, label="测试集")
    best_idx = int(np.argmax(res["测试准确率"].to_numpy()))
    kb = ks[best_idx]
    ax.plot([kb], [res["测试准确率"].iloc[best_idx]], marker="*", ms=12, color=ORANGE,
            mec="white", mew=0.8, zorder=5)
    ax.annotate(f"k={kb}: {res['测试准确率'].iloc[best_idx]:.4f}",
                (kb, res["测试准确率"].iloc[best_idx]),
                textcoords="offset points", xytext=(22, -26), fontsize=8, color=ORANGE,
                arrowprops=dict(arrowstyle="-", color=ORANGE, lw=0.8))
    ax.axhline(0.6166, ls=":", c=GRAY, lw=1)
    ax.text(ks[0], 0.6166 + 0.004, "多数类基线 0.6166", fontsize=7, color=GRAY)
    ax.set_xlabel("近邻个数 k")
    ax.set_ylabel("准确率")
    ax.set_xticks(ks)
    ax.set_ylim(0.59, 0.87)
    ax.set_title("(a) 准确率随 k 的变化")
    ax.legend(frameon=False, loc="upper center", ncols=2)

    ax = axes[1]
    tim = json.loads((P.RESULTS / "knn_timing.json").read_text(encoding="utf-8"))
    dist_ms = tim["dist_ms"]
    ax.bar(ks, res["预测耗时_ms"], width=0.5, color=BLUE, label="446 条预测总耗时")
    ax.axhline(dist_ms, ls="--", lw=1.2, color=ORANGE,
               label=f"其中距离计算 ≈ {dist_ms:.2f} ms（与 k 无关）")
    for k, tot in zip(ks, res["预测耗时_ms"]):
        ax.text(k, tot + 0.04, f"{tot:.2f} ms", ha="center", fontsize=7.5)
    ax.set_xlabel("近邻个数 k")
    ax.set_ylabel("446 条测试样本预测耗时（ms）")
    ax.set_xticks(ks)
    ax.set_ylim(0, 2.8)
    ax.set_title("(b) 预测耗时")
    ax.legend(frameon=False, loc="upper left", fontsize=7.5)
    save(fig, "fig3_knn")


# ---------------------------------------------------------------------------
# 图4 KNN 混淆矩阵
# ---------------------------------------------------------------------------
def _plot_cm(ax, cm, title) -> None:
    cm = np.asarray(cm)
    im = ax.imshow(cm, cmap="Blues", vmin=0)
    for i in range(2):
        for j in range(2):
            n = cm[i, j]
            pct = n / cm[i].sum() * 100
            ax.text(j, i, f"{n}\n({pct:.1f}%)", ha="center", va="center",
                    fontsize=9, color="white" if n > cm.max() * 0.55 else "#222222")
    ax.set_xticks([0, 1], ["预测 0", "预测 1"])
    ax.set_yticks([0, 1], ["真实 0", "真实 1"])
    ax.set_title(title)
    ax.grid(False)


def fig4_knn_cm() -> None:
    conf = json.loads((P.RESULTS / "knn_confusion.json").read_text(encoding="utf-8"))
    fig, ax = plt.subplots(figsize=(3.6, 3.0), constrained_layout=True)
    _plot_cm(ax, conf["confusion"], f"KNN（k={conf['best_k']}）")
    ax.set_xlabel("预测类别")
    save(fig, "fig4_knn_cm")


# ---------------------------------------------------------------------------
# 图5 ANN 训练损失曲线（四组学习率同一张图）
# ---------------------------------------------------------------------------
def fig5_ann_loss() -> None:
    hist = pd.read_csv(P.RESULTS / "ann_history.csv")
    fig, ax = plt.subplots(figsize=(5.6, 3.5), constrained_layout=True)
    for lr, g in hist.groupby("lr"):
        g = g.sort_values("epoch")
        ax.plot(g["epoch"], g["train_loss"], color=LR_COLORS[float(lr)], lw=1.4,
                label=f"lr = {lr:g}   末值 {g['train_loss'].iloc[-1]:.3f}")
    ax.set_xlabel("训练轮次 epoch")
    ax.set_ylabel("训练集交叉熵损失")
    ax.set_yscale("log")
    ax.set_xlim(0, hist["epoch"].max())
    ax.set_title("四组学习率的训练集损失曲线（结构、初始化、轮数完全相同）")
    ax.legend(frameon=False, loc="upper right")
    save(fig, "fig5_ann_loss")


# ---------------------------------------------------------------------------
# 图6 ANN 测试准确率曲线
# ---------------------------------------------------------------------------
def fig6_ann_testacc() -> None:
    hist = pd.read_csv(P.RESULTS / "ann_history.csv")
    fig, ax = plt.subplots(figsize=(5.6, 3.0), constrained_layout=True)
    for lr, g in hist.groupby("lr"):
        g = g.sort_values("epoch")
        ax.plot(g["epoch"], g["test_acc"], color=LR_COLORS[float(lr)], lw=1.3,
                label=f"lr = {lr:g}")
    ax.axhline(0.6166, ls=":", c=GRAY, lw=1)
    ax.text(50, 0.622, "多数类基线 0.6166", fontsize=7, color=GRAY)
    ax.set_xlabel("训练轮次 epoch")
    ax.set_ylabel("测试集准确率")
    ax.set_ylim(0.55, 0.86)
    ax.yaxis.set_major_locator(MultipleLocator(0.05))
    ax.set_title("四组学习率的测试集准确率变化")
    ax.legend(frameon=True, framealpha=0.92, edgecolor="none", loc="lower right")
    save(fig, "fig6_ann_testacc")


# ---------------------------------------------------------------------------
# 图7 补充：学习率过大（lr=1.0）
# ---------------------------------------------------------------------------
def fig7_lr_supp() -> None:
    main = pd.read_csv(P.RESULTS / "ann_history.csv")
    supp = pd.read_csv(P.RESULTS / "ann_history_supp.csv")
    m01 = main[np.isclose(main["lr"], 0.1)].sort_values("epoch")
    s = supp.sort_values("epoch")

    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.9), constrained_layout=True)
    ax = axes[0]
    ax.plot(m01["epoch"], m01["train_loss"], color=LR_COLORS[0.1], lw=1.3, label="lr = 0.1")
    ax.plot(s["epoch"], s["train_loss"], color=RED, lw=0.9, alpha=0.9, label="lr = 1.0")
    ax.set_yscale("log")
    ax.set_xlabel("训练轮次 epoch")
    ax.set_ylabel("训练集损失")
    ax.set_title("(a) lr=1.0 的损失曲线出现锯齿")
    ax.legend(frameon=False, loc="upper right")

    ax = axes[1]
    ax.plot(m01["epoch"], m01["test_acc"], color=LR_COLORS[0.1], lw=1.3, label="lr = 0.1")
    ax.plot(s["epoch"], s["test_acc"], color=RED, lw=1.1, alpha=0.9, label="lr = 1.0")
    ax.axhline(0.6166, ls=":", c=GRAY, lw=1)
    ax.set_xlabel("训练轮次 epoch")
    ax.set_ylabel("测试集准确率")
    ax.set_ylim(0.55, 0.88)
    ax.set_title("(b) lr=1.0 后期过拟合、精度回落")
    ax.legend(frameon=False, loc="lower right")
    save(fig, "fig7_ann_lr_supp")


# ---------------------------------------------------------------------------
# 图8 两模型指标对比
# ---------------------------------------------------------------------------
def fig8_compare() -> None:
    cmp_df = pd.read_csv(P.RESULTS / "model_comparison.csv")
    metrics = ["测试准确率", "精确率", "召回率", "F1", "AUC"]
    labels = ["准确率", "精确率", "召回率", "F1", "AUC"]
    x = np.arange(len(metrics))
    w = 0.36
    fig, ax = plt.subplots(figsize=(6.2, 3.0), constrained_layout=True)
    ax.bar(x - w / 2, cmp_df.loc[0, metrics], w, color=BLUE, label=cmp_df.loc[0, "模型"])
    ax.bar(x + w / 2, cmp_df.loc[1, metrics], w, color=ORANGE, label=cmp_df.loc[1, "模型"])
    for xi, v in zip(x - w / 2, cmp_df.loc[0, metrics]):
        ax.text(xi, v + 0.008, f"{v:.3f}", ha="center", fontsize=7.5)
    for xi, v in zip(x + w / 2, cmp_df.loc[1, metrics]):
        ax.text(xi, v + 0.008, f"{v:.3f}", ha="center", fontsize=7.5)
    ax.set_xticks(x, labels)
    ax.set_ylim(0, 1.02)
    ax.set_ylabel("指标取值")
    ax.set_title("KNN 与 ANN 在测试集上的指标对比")
    ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, -0.30), ncols=2)
    save(fig, "fig8_model_compare")


def main() -> None:
    print("生成图表：")
    fig1_audit()
    fig2_clean_effect()
    fig3_knn()
    fig4_knn_cm()
    fig5_ann_loss()
    fig6_ann_testacc()
    fig7_lr_supp()
    fig8_compare()
    print("完成：results/figures/")


if __name__ == "__main__":
    main()
