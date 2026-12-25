"""Generate result figures from actual experiment artefacts (no illustrative numbers)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "work" / "pylibs"))
sys.path.insert(0, str(ROOT / "code"))

import matplotlib.pyplot as plt
import numpy as np

from features import effective_mode
from plot_style import AMBER, GRAY, NAVY, ORANGE, PALE_BLUE, PALE_RED, TEAL, use_style

FIG = ROOT / "figures"
RES = ROOT / "results"
WORK = ROOT / "work"


def jload(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


SHORT = {
    "global_median": "全局中位数",
    "future_mode_median": "模式条件中位数",
    "ridge_linear": "线性 ARX 岭回归",
    "poly18": "非线性 ARX 岭回归",
    "extratrees_raw": "多输出 ExtraTrees",
    "hgb": "逐步长梯度提升树",
    "mlp_raw": "MLP（原始输入）",
    "mlp_poly18": "MLP（非线性输入）",
    "gru_raw": "GRU（原始 6 通道）",
    "gru_phys": "GRU（工程 20 通道）",
    "ensemble": "双 GRU 加权集成",
}


def model_comparison():
    use_style()
    metrics = {r["id"]: r for r in jload(RES / "master_metrics.json")}
    keys = list(SHORT)
    keys = sorted(keys, key=lambda k: metrics[k]["val_mae"])
    y = np.arange(len(keys))
    hh = 0.36
    fig, ax = plt.subplots(figsize=(9.1, 5.35))
    val = [metrics[k]["val_mae"] for k in keys]
    test = [metrics[k]["test_mae"] for k in keys]
    ax.barh(y - hh / 2, val, height=hh, color=NAVY, label="验证集 MAE")
    ax.barh(y + hh / 2, test, height=hh, color=ORANGE, label="内部留出集 MAE")
    for i, k in enumerate(keys):
        ax.text(val[i] + 0.06, y[i] - hh / 2, f"{val[i]:.3f}", va="center", fontsize=8.5, color=NAVY)
        ax.text(test[i] + 0.06, y[i] + hh / 2, f"{test[i]:.3f}", va="center", fontsize=8.5, color="#A14B2B")
    ax.set_yticks(y, [SHORT[k] for k in keys], fontsize=9.4)
    ax.invert_yaxis()
    ax.set_xlim(0, 7.15)
    ax.set_xlabel("MAE / °C（越低越好）")
    ax.grid(axis="x", color="#E5E7EB")
    ax.grid(axis="y", visible=False)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.legend(loc="upper right", fontsize=9.5, ncol=1)
    fig.tight_layout()
    fig.savefig(FIG / "fig05_model_comparison.png", bbox_inches="tight")
    plt.close(fig)


def ridge_path():
    use_style()
    metrics = {r["id"]: r for r in jload(RES / "master_metrics.json")}
    keys = ["global_median", "future_mode_median", "ridge_linear", "poly12", "poly15", "poly18"]
    labels = ["V0\n全局中位数", "V1\n模式条件中位数", "V2\n线性 ARX", "V3\n12 通道", "V4\n15 通道", "V5\n18 通道"]
    vals = [metrics[k]["val_mae"] for k in keys]
    q = metrics["quadratic_overcomplete"]
    fig, ax = plt.subplots(figsize=(9.0, 4.15))
    x = np.arange(len(keys))
    ax.plot(x, vals, "-o", color=NAVY, lw=1.8, ms=6.5, zorder=3, label="逐版本验证 MAE")
    ax.scatter([6], [q["val_mae"]], marker="s", s=68, facecolor="white", edgecolor=ORANGE, linewidth=1.8, zorder=4, label="过完备二次项负对照（27 通道）")
    for i, v in enumerate(vals):
        offset = (-10, -18) if i == 2 else (0, 10)
        ha = "right" if i == 2 else "center"
        ax.annotate(f"{v:.4f}", (i, v), xytext=offset, textcoords="offset points", ha=ha, fontsize=9, color=NAVY)
    ax.annotate(f"{q['val_mae']:.4f}", (6, q["val_mae"]), xytext=(0, 11), textcoords="offset points", ha="center", fontsize=9, color=ORANGE)
    ax.set_yscale("log")
    ax.set_yticks([0.8, 1.0, 1.5, 2.0, 3.0, 5.0, 7.0])
    ax.set_yticklabels(["0.8", "1.0", "1.5", "2.0", "3.0", "5.0", "7.0"])
    from matplotlib.ticker import NullFormatter
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.set_ylim(0.8, 8.0)
    ax.set_xticks(np.r_[x, 6], labels + ["对照\n27 通道"])
    ax.set_ylabel("验证 MAE / °C（对数刻度）")
    ax.grid(axis="y", which="both", color="#E5E7EB")
    ax.grid(axis="x", visible=False)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(axis="x", length=0)
    ax.legend(loc="upper right", fontsize=9.2)
    fig.tight_layout()
    fig.savefig(FIG / "fig06_ridge_path.png", bbox_inches="tight")
    plt.close(fig)


def gru_training():
    use_style()
    raw = jload(WORK / "gru_raw_hist_norm.json")
    phys = jload(WORK / "gru_phys_hist.json")
    fig, axes = plt.subplots(1, 2, figsize=(10.6, 3.65), sharey=True)
    for ax, h, title, color in [
        (axes[0], raw, "(a) 原始 6 通道 GRU", NAVY),
        (axes[1], phys, "(b) 工程 20 通道 GRU", TEAL),
    ]:
        ep = [r["epoch"] for r in h["hist"]]
        tr = [r["train_mae"] for r in h["hist"]]
        va = [r["val_mae"] for r in h["hist"]]
        ax.plot(ep, tr, color="#9CA3AF", lw=1.4, ls="--", label="训练 MAE")
        ax.plot(ep, va, color=color, lw=1.9, label="验证 MAE")
        be = int(h["best_ep"])
        bv = float(h["best_val"])
        ax.scatter([be], [bv], marker="*", s=120, color=ORANGE, zorder=4, label=f"最优轮次 {be}：{bv:.4f}")
        ax.annotate(f"{bv:.4f}", (be, bv), xytext=(5, 12), textcoords="offset points", fontsize=9, color=ORANGE)
        ax.set_xlabel("训练轮次")
        ax.set_title(title, fontsize=11.5, color="#1F2937")
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(fontsize=8.3, loc="upper right")
    axes[0].set_ylabel("MAE / °C")
    fig.tight_layout()
    fig.savefig(FIG / "fig07_gru_training.png", bbox_inches="tight")
    plt.close(fig)


def per_horizon():
    use_style()
    split = np.load(WORK / "split.npz")
    y = np.load(ROOT / "extracted_student" / "train_y.npy")[split["va"]]
    fig, ax = plt.subplots(figsize=(9.2, 3.9))
    specs = [
        ("future_mode_median", "模式条件中位数", GRAY, 1.35, (0, (4, 2))),
        ("ridge_linear", "线性 ARX 岭回归", AMBER, 1.35, "-"),
        ("poly18", "非线性 ARX 岭回归", ORANGE, 1.45, "-"),
        ("gru_raw", "GRU（原始 6 通道）", TEAL, 1.2, "-"),
        ("ensemble", "双 GRU 加权集成", NAVY, 2.15, "-"),
    ]
    h = np.arange(1, 97)
    for key, label, col, lw, ls in specs:
        pv = np.load(WORK / f"pred_{key}.npz")["val"]
        v = np.abs(y - pv).mean(axis=0)
        ax.plot(h, v, color=col, lw=lw, ls=ls, label=label)
    ax.set_xlim(1, 96)
    ax.set_xticks([1, 12, 24, 36, 48, 60, 72, 84, 96])
    ax.set_xlabel("预测步长 / 小时")
    ax.set_ylabel("验证 MAE / °C")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(fontsize=8.7, loc="center right", ncol=2)
    ax.set_ylim(0.45, 5.25)
    fig.tight_layout()
    fig.savefig(FIG / "fig08_per_horizon_mae.png", bbox_inches="tight")
    plt.close(fig)


def prediction_examples():
    use_style()
    split = np.load(WORK / "split.npz")
    va = split["va"]
    x = np.load(ROOT / "extracted_student" / "train_x.npy")[va]
    y = np.load(ROOT / "extracted_student" / "train_y.npy")[va]
    pred = np.load(WORK / "pred_ensemble.npz")["val"]
    ridge = np.load(WORK / "pred_poly18.npz")["val"]
    mode = effective_mode(x)[:, 72:]
    diag = jload(RES / "error_diagnostics.json")["ensemble"]
    examples = diag["examples"]
    fig, axes = plt.subplots(2, 2, figsize=(10.8, 6.1))
    h = np.arange(1, 97)
    for ax, ex, panel in zip(axes.ravel(), examples, ["(a)", "(b)", "(c)", "(d)"]):
        i = ex["local_index"]
        m = mode[i]
        starts = np.r_[0, np.flatnonzero(np.diff(m) != 0) + 1, 96]
        for a, b in zip(starts[:-1], starts[1:]):
            ax.axvspan(a + 0.5, b + 0.5, color=PALE_RED if m[a] > 0 else PALE_BLUE, lw=0, alpha=0.85, zorder=0)
        ax.plot(h, y[i], color="#30343B", lw=1.65, label="真实油温", zorder=3)
        ax.plot(h, ridge[i], color=ORANGE, lw=1.2, ls=(0, (3, 1.5)), label="非线性 ARX", zorder=2)
        ax.plot(h, pred[i], color=NAVY, lw=1.75, ls="--", label="双 GRU 集成", zorder=4)
        ax.set_title(f"{panel} 样本 #{ex['sample_id']}　{ex['role']}\n96 步平均绝对误差 {ex['sample_mae']:.3f}°C", fontsize=10.3)
        ax.set_xlim(1, 96)
        ax.set_xticks([1, 24, 48, 72, 96])
        ax.tick_params(labelsize=8.8)
        lo, hi = float(min(y[i].min(), pred[i].min())), float(max(y[i].max(), pred[i].max()))
        ax.set_ylim(lo - 2.0, hi + 2.0)
        ax.spines[["top", "right"]].set_visible(False)
    axes[1, 0].set_xlabel("预测步长 / 小时")
    axes[1, 1].set_xlabel("预测步长 / 小时")
    axes[0, 0].set_ylabel("仿真油温 / °C")
    axes[1, 0].set_ylabel("仿真油温 / °C")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, fontsize=9.4, bbox_to_anchor=(0.5, -0.012))
    fig.tight_layout(rect=(0, 0.045, 1, 1))
    fig.savefig(FIG / "fig09_prediction_examples.png", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    model_comparison()
    ridge_path()
    gru_training()
    per_horizon()
    prediction_examples()
    print("Result figures written to", FIG)
