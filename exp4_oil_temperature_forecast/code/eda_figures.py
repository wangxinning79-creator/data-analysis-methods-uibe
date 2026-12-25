"""Generate exploratory figures from the labelled training data only."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "work" / "pylibs"))

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, Rectangle
import numpy as np

from features import effective_mode
from plot_style import AMBER, GRAY, LIGHT, NAVY, ORANGE, PALE_BLUE, PALE_RED, TEAL, use_style


def data_timeline() -> None:
    use_style()
    fig, ax = plt.subplots(figsize=(10.6, 3.8))
    ax.set_xlim(-178, 110)
    ax.set_ylim(-0.95, 2.3)
    ax.axis("off")
    # Top lane: issue time of the 168 plan records.
    ax.add_patch(Rectangle((-167, 1.48), 167, 0.36, facecolor=PALE_BLUE, edgecolor=NAVY, lw=0.9))
    ax.text(-83.5, 1.66, "下达时刻：−167 … 0 h（第 1–168 行）", ha="center", va="center", fontsize=11, color=NAVY)
    ax.text(-167, 1.89, "−167 h", ha="left", va="bottom", fontsize=9.5, color=GRAY)
    ax.text(-95, 1.89, "−95 h", ha="center", va="bottom", fontsize=9.5, color=NAVY)
    ax.text(0, 1.89, "0 h（现在）", ha="center", va="bottom", fontsize=9.5, color=GRAY)
    # Bottom lane: the hour in which each plan becomes effective.
    ax.add_patch(Rectangle((-71, 0.40), 72, 0.36, facecolor=PALE_BLUE, edgecolor=NAVY, lw=0.9))
    ax.add_patch(Rectangle((1, 0.40), 96, 0.36, facecolor=PALE_RED, edgecolor=ORANGE, lw=0.9))
    ax.text(-35, 0.58, "第 1–72 行：已生效", ha="center", va="center", fontsize=10.5, color=NAVY)
    ax.text(49, 0.58, "第 73–168 行：未来生效 → y_step_1 … y_step_96", ha="center", va="center", fontsize=10.5, color=ORANGE)
    ax.text(-71, 0.27, "−71 h", ha="left", va="top", fontsize=9.5, color=GRAY)
    ax.text(0, 0.27, "0", ha="center", va="top", fontsize=9.5, color=GRAY)
    ax.text(97, 0.27, "+96 h", ha="left", va="top", fontsize=9.5, color=GRAY)
    ax.text(49, -0.45, "未来 96 小时只有调度计划，没有任何历史或未来实测油温", ha="center", va="top", fontsize=11, color="#374151")
    # One concrete record illustrates the 96-hour lead time.
    ax.add_patch(FancyArrowPatch((-95, 1.43), (-95, 1.13), arrowstyle="-", lw=1.2, color=NAVY, ls=(0, (3, 2))))
    ax.add_patch(FancyArrowPatch((-95, 1.13), (1, 1.13), arrowstyle="-", lw=1.2, color=NAVY, ls=(0, (3, 2))))
    ax.add_patch(FancyArrowPatch((1, 1.13), (1, 0.81), arrowstyle="-|>", mutation_scale=12, lw=1.5, color=ORANGE))
    ax.plot([-95], [1.46], marker="o", ms=4, color=NAVY)
    ax.text(-44, 1.19, "第 73 行：提前 96 h 下达，在未来第 1 小时生效", ha="center", va="bottom", fontsize=9.5, color=NAVY)
    fig.tight_layout(pad=0.3)
    fig.savefig(ROOT / "figures" / "fig01_data_timeline.png", bbox_inches="tight")
    plt.close(fig)


def target_examples() -> None:
    use_style()
    x = np.load(ROOT / "extracted_student" / "train_x.npy")
    y = np.load(ROOT / "extracted_student" / "train_y.npy")
    mode = effective_mode(x)
    fig, axes = plt.subplots(1, 3, figsize=(10.8, 3.1), sharex=True, sharey=True)
    for ax, i in zip(axes, [0, 1, 2]):
        m = mode[i, 72:]
        starts = np.r_[0, np.flatnonzero(np.diff(m) != 0) + 1, 96]
        for a, b in zip(starts[:-1], starts[1:]):
            col = PALE_RED if m[a] > 0 else PALE_BLUE
            ax.axvspan(a + 0.5, b + 0.5, color=col, lw=0, alpha=0.9)
            ax.text((a + b) / 2, 15.0, "高热" if m[a] > 0 else "常规", ha="center", fontsize=8.5, color=ORANGE if m[a] > 0 else NAVY)
        ax.plot(np.arange(1, 97), y[i], color=NAVY, lw=1.7)
        ax.set_title(f"训练样本 {i}", fontsize=11)
        ax.set_xlabel("预测步长 / 小时")
        ax.set_xlim(1, 96)
        ax.set_ylim(10, 60)
    axes[0].set_ylabel("仿真油温 / °C")
    fig.tight_layout()
    fig.savefig(ROOT / "figures" / "fig02_target_examples.png", bbox_inches="tight")
    plt.close(fig)


def target_distribution() -> None:
    use_style()
    x = np.load(ROOT / "extracted_student" / "train_x.npy")
    y = np.load(ROOT / "extracted_student" / "train_y.npy")
    mode = effective_mode(x)[:, 72:]
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 3.5))
    bins = np.linspace(10, 75, 70)
    axes[0].hist(y.ravel(), bins=bins, color=NAVY, alpha=0.78, label="全部标签")
    axes[0].axvline(np.median(y), color=ORANGE, lw=1.5, ls="--", label=f"总体中位数 {np.median(y):.2f}°C")
    axes[0].set_xlabel("仿真油温 / °C")
    axes[0].set_ylabel("频数（全部训练标签）")
    axes[0].set_title("(a) 标签的边际分布")
    axes[0].legend(fontsize=9)
    # Distribution split by effective mode at the target hour.
    for val, col, lab in [(-1, NAVY, "常规模式"), (1, ORANGE, "高热负荷模式")]:
        axes[1].hist(y[mode == val], bins=bins, density=True, histtype="step", lw=1.7, color=col, label=lab)
        axes[1].axvline(np.median(y[mode == val]), color=col, lw=1, ls=":")
    axes[1].set_xlabel("仿真油温 / °C")
    axes[1].set_ylabel("密度")
    axes[1].set_title("(b) 按目标小时的有效运行模式分组")
    axes[1].legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(ROOT / "figures" / "fig03_target_distribution.png", bbox_inches="tight")
    plt.close(fig)


def residual_nonlinearity() -> None:
    """Show why load^2 is added after the linear distributed-lag model."""
    use_style()
    split = np.load(ROOT / "work" / "split.npz")
    va = split["va"]
    x = np.load(ROOT / "extracted_student" / "train_x.npy")[va]
    y = np.load(ROOT / "extracted_student" / "train_y.npy")[va]
    pred = np.load(ROOT / "work" / "ridge_pred.npz")["pv"]
    resid = y - pred
    h = 48
    ti = 72 + h - 1
    # Validation residuals after the linear ARX model at horizon 48,
    # grouped by the squared load two hours before the target.
    z = x[:, ti - 2, 0] ** 2
    q = np.quantile(z, np.linspace(0, 1, 13))
    q[-1] += 1e-6
    centers, means, ses = [], [], []
    for a, b in zip(q[:-1], q[1:]):
        m = (z >= a) & (z < b)
        centers.append(z[m].mean())
        means.append(resid[m, h - 1].mean())
        ses.append(resid[m, h - 1].std(ddof=1) / np.sqrt(m.sum()))
    fig, ax = plt.subplots(figsize=(6.8, 3.7))
    ax.axhline(0, color=GRAY, lw=0.8)
    ax.errorbar(centers, means, yerr=1.96 * np.array(ses), fmt="o-", color=ORANGE, lw=1.6, ms=5, capsize=2.5)
    ax.set_xlabel("目标小时前 2 小时的负荷平方 $x_{1,t-2}^2$（验证集分箱）")
    ax.set_ylabel("线性 ARX 残差均值 / °C")
    ax.set_title("线性模型遗漏了负荷的非线性效应（第 48 步）")
    fig.tight_layout()
    fig.savefig(ROOT / "figures" / "fig04_linear_residual.png", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    data_timeline()
    target_examples()
    target_distribution()
    residual_nonlinearity()
    print("EDA figures written to", ROOT / "figures")
