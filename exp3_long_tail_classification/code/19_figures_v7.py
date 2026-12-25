# -*- coding: utf-8 -*-
"""19 V7 相关图表：流程图、模型对比、CLIP 特征 t-SNE、混淆矩阵、逐类 F1、错例、版本瀑布图。"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

import common as C

C.setup_mpl()
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle

warnings.filterwarnings("ignore")

V7 = C.load_json(C.MET / "v7_foundation.json")
KEYS = ["found_clip-vit-b32_flip", "found_dinov2-base_flip", "found_dinov2-small"]


def oof_of(key):
    a = np.load(C.OOF / f"{key}.npy")
    return a[0] if a.ndim == 3 else a


def v7_oof():
    return np.mean([np.load(C.OOF / f"{k}.npy")[0] for k in KEYS], axis=0)


# --------------------------------------------------------------------------- #
def fig_pipeline():
    fig, ax = plt.subplots(figsize=(9.6, 4.4))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 5)
    ax.axis("off")

    def box(x, y, w, h, text, fc="#EEF4FB", ec="#2E5EAA", fs=9.2, bold=False):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.06,rounding_size=0.12",
                                    fc=fc, ec=ec, lw=1.2))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs,
                fontweight="bold" if bold else "normal", color="#14304f", linespacing=1.5)

    def arrow(x1, y1, x2, y2, color="#5B6F86"):
        ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=12,
                                     lw=1.3, color=color, shrinkA=2, shrinkB=2))

    box(0.2, 2.0, 1.35, 1.0, "32×32\nRGB 图像", fc="#F5F7FA")
    box(1.9, 2.0, 1.45, 1.0, "双三次上采样\n224×224", fc="#F5F7FA")
    arrow(1.55, 2.5, 1.9, 2.5)

    branches = [
        (3.9, 3.55, "CLIP ViT-B/32\n图像编码器\n512 维"),
        (3.9, 2.55, "DINOv2-base\nViT-B/14\n768 维"),
        (3.9, 1.55, "DINOv2-small\nViT-S/14\n384 维"),
    ]
    for x, y, t in branches:
        box(x, y - 0.42, 1.85, 0.84, t, fc="#E8F0FA")
        arrow(3.35, 2.5, x, y)
        box(x + 2.15, y - 0.42, 1.55, 0.84, "L2 归一化\n+ 逻辑回归", fc="#F1F7F2", ec="#4C9F70")
        arrow(x + 1.85, y, x + 2.15, y)

    box(8.05, 2.05, 1.75, 0.9, "概率等权平均\nargmax → 提交", fc="#FDF2E9", ec="#D9822B", bold=True)
    for x, y, _ in branches:
        arrow(x + 3.7, y, 8.05, 2.5)

    ax.text(2.55, 1.35, "翻转 TTA：原图与水平翻转图\n特征取平均", fontsize=8.2, color="#666",
            ha="center", linespacing=1.5)
    ax.text(2.55, 0.95, "冻结全部参数，只训练分类器", fontsize=8.2, color="#666", ha="center")
    ax.set_title("V7 的预测流程：三个基础模型看同一张图，各自给出概率后等权平均", fontsize=11.5)
    fig.tight_layout()
    C.savefig(fig, "fig15_v7_pipeline")


def fig_compare():
    y = C.load_meta()[0].label.values
    items = [
        ("V6 集成\n（旧提交）", np.load(C.OOF / "v6_final.npy")),
        ("CLIP\n(翻转 TTA)", np.load(C.OOF / "found_clip-vit-b32_flip.npy")),
        ("DINOv2-base\n(翻转 TTA)", np.load(C.OOF / "found_dinov2-base_flip.npy")),
        ("DINOv2-small", np.load(C.OOF / "found_dinov2-small.npy")),
        ("CLIP +\nDINOv2-base", np.mean([np.load(C.OOF / f"{k}.npy") for k in KEYS[:2]], axis=0)),
        ("V7 三者融合", np.load(C.OOF / f"{KEYS[0]}.npy") * 0 +
         np.mean([np.load(C.OOF / f"{k}.npy") for k in KEYS], axis=0)),
    ]
    means, stds = [], []
    for name, a in items:
        a = np.asarray(a)
        if a.ndim == 2:
            a = a[None]
        sc = C.repeated_cv_score(y, a, 5, a.shape[0])
        means.append(sc["mean"]); stds.append(sc["std"])
    fig, ax = plt.subplots(figsize=(8.6, 3.9))
    cols = ["#B9C6D6", "#7A9CC6", "#5B8AC0", "#4C9F70", "#3F72AF", "#1B3A6B"]
    bars = ax.bar(range(len(items)), means, yerr=stds, capsize=4, color=cols, width=0.62,
                  edgecolor="white", error_kw=dict(ecolor="#444", lw=1.0))
    for b, m in zip(bars, means):
        ax.text(b.get_x() + b.get_width() / 2, m + 0.02, f"{m:.4f}", ha="center", va="bottom",
                fontsize=9.6, fontweight="bold")
    ax.set_xticks(range(len(items)))
    ax.set_xticklabels([n for n, _ in items], fontsize=8.6)
    ax.set_ylabel("Macro-F1（5 折 × 5 次重复）")
    ax.set_ylim(0, max(means) * 1.22)
    ax.set_title("换成基础模型特征后，单模型就超过了旧的集成")
    C.savefig(fig, "fig16_v7_compare")


def fig_tsne_clip():
    from sklearn.manifold import TSNE
    from sklearn.model_selection import StratifiedKFold, cross_val_score
    from sklearn.neighbors import KNeighborsClassifier
    train, _, _ = C.load_meta()
    y = train.label.values
    F = np.load(C.RES / "features" / "found_clip-vit-b32_flip.npz")["train"]
    Fz = (F - F.mean(0)) / (F.std(0) + 1e-9)
    skf = StratifiedKFold(5, shuffle=True, random_state=C.SEED)
    knn = float(cross_val_score(KNeighborsClassifier(5, metric="cosine"), Fz, y, cv=skf).mean())
    Z = TSNE(n_components=2, perplexity=30, init="pca", random_state=C.SEED,
             learning_rate="auto").fit_transform(Fz)
    fig, ax = plt.subplots(figsize=(6.4, 5.1))
    for c in range(10):
        m = y == c
        ax.scatter(Z[m, 0], Z[m, 1], s=21, color=C.PALETTE[c], alpha=0.86,
                   edgecolors="white", linewidths=0.3, label=C.CLASS_CN[c])
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_xlabel("t-SNE 1"); ax.set_ylabel("t-SNE 2")
    ax.set_title(f"CLIP 特征的 t-SNE（同空间 5-NN 交叉验证准确率 {knn*100:.1f}%）")
    ax.legend(ncol=5, fontsize=8.2, loc="upper center", bbox_to_anchor=(0.5, -0.09),
              markerscale=1.3, columnspacing=0.9, handletextpad=0.2)
    C.savefig(fig, "fig17_tsne_clip")
    return knn


def fig_confusion_v7():
    cm = np.array(V7["bundle"]["confusion"], dtype=float)
    cmn = cm / cm.sum(1, keepdims=True)
    fig, ax = plt.subplots(figsize=(5.8, 4.9))
    im = ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(10)); ax.set_yticks(range(10))
    ax.set_xticklabels(C.CLASS_CN, rotation=45, ha="right", fontsize=8.4)
    ax.set_yticklabels(C.CLASS_CN, fontsize=8.4)
    for i in range(10):
        for j in range(10):
            if cm[i, j] > 0:
                ax.text(j, i, int(cm[i, j]), ha="center", va="center", fontsize=7.6,
                        color="white" if cmn[i, j] > 0.55 else "#222")
    ax.set_xlabel("预测类别"); ax.set_ylabel("真实类别")
    ax.set_title("V7 的 OOF 混淆矩阵（数字为样本数，颜色为行归一化）")
    ax.grid(False)
    fig.colorbar(im, ax=ax, fraction=0.045, pad=0.03)
    C.savefig(fig, "fig10_confusion")


def fig_per_class():
    rows, labels = [], []
    v1 = C.load_json(C.MET / "v1_baseline.json")
    rows.append(v1["models"][v1["best"]]["bundle"]["per_class_f1"]); labels.append("V1")
    for f, lab in [("v2_handcraft.json", "V2"), ("v3_cnn.json", "V3"),
                   ("v4_probe.json", "V4"), ("v5_finetune.json", "V5")]:
        d = C.load_json(C.MET / f)
        rows.append(d["bundle"]["per_class_f1"]); labels.append(lab)
    v6 = C.load_json(C.MET / "v6_ensemble.json")
    rows.append(v6["bundle"]["per_class_f1"]); labels.append("V6")
    rows.append(V7["bundle"]["per_class_f1"]); labels.append("V7")
    M = np.array(rows).T
    fig, ax = plt.subplots(figsize=(7.0, 4.4))
    im = ax.imshow(M, cmap="YlGnBu", vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(range(len(labels))); ax.set_xticklabels(labels)
    ax.set_yticks(range(10)); ax.set_yticklabels(C.CLASS_CN, fontsize=8.6)
    for i in range(10):
        for j in range(len(labels)):
            ax.text(j, i, f"{M[i,j]:.2f}", ha="center", va="center", fontsize=7.0,
                    color="white" if M[i, j] > 0.55 else "#222")
    ax.set_xlabel("版本"); ax.set_ylabel("类别")
    ax.set_title("逐类 F1 演进：V7 把头部类推到 0.87–0.95，尾部类仍是瓶颈")
    ax.grid(False)
    fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02)
    C.savefig(fig, "fig11_per_class_f1")


def fig_errors_v7():
    proba = v7_oof()
    train, _, _ = C.load_meta()
    y = train.label.values
    X = C.load_images("train", train.image_id.values)
    pred = proba.argmax(1)
    wrong = np.where(pred != y)[0]
    conf = proba[np.arange(len(y)), pred]
    wrong = wrong[np.argsort(-conf[wrong])]
    fig, axes = plt.subplots(4, 4, figsize=(6.4, 7.0))
    for ax in axes.ravel():
        ax.axis("off")
    for ax, idx in zip(axes.ravel(), wrong[:16]):
        ax.imshow(X[idx])
        ax.set_title(f"真:{C.CLASS_CN[y[idx]]}  预:{C.CLASS_CN[pred[idx]]}", fontsize=8.2,
                     color="#B03030")
        ax.axis("on"); ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_color("#B03030"); sp.set_linewidth(0.8)
    fig.suptitle("V7 的典型错例（按置信度从高到低）", fontsize=11.5, fontweight="bold", y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    C.savefig(fig, "fig12_errors")


def fig_waterfall():
    vals = [C.load_json(C.MET / "v1_baseline.json")["models"][C.load_json(C.MET / "v1_baseline.json")["best"]]["mean"]]
    names = ["V1 像素逻辑回归"]
    for f, n in [("v2_handcraft.json", "V2 手工特征+LDA"), ("v3_cnn.json", "V3 从零 CNN"),
                 ("v4_probe.json", "V4 预训练特征"), ("v5_finetune.json", "V5 端到端微调")]:
        vals.append(C.load_json(C.MET / f)["macro_f1"]); names.append(n)
    vals.append(C.load_json(C.MET / "v6_ensemble.json")["macro_f1_final"]); names.append("V6 Top-4 集成")
    vals.append(V7["macro_f1"]); names.append("V7 CLIP+DINOv2")
    accs = [C.load_json(C.MET / "v1_baseline.json")["models"][C.load_json(C.MET / "v1_baseline.json")["best"]]["bundle"]["accuracy"]]
    for f in ["v2_handcraft.json", "v3_cnn.json", "v4_probe.json", "v5_finetune.json",
              "v6_ensemble.json"]:
        accs.append(C.load_json(C.MET / f)["bundle"]["accuracy"])
    accs.append(V7["bundle"]["accuracy"])

    fig, ax = plt.subplots(figsize=(9.4, 4.4))
    prev = 0.10
    ax.axhline(0.10, color="#999", ls=":", lw=1.0)
    ax.text(5.6, 0.106, "随机猜测 0.100", fontsize=8.2, color="#666")
    cols = ["#9DB4C0", "#7A9CC6", "#5B8AC0", "#3F72AF", "#2E5EAA", "#1B3A6B", "#C0504D"]
    for i, (v, nm, a) in enumerate(zip(vals, names, accs)):
        ax.bar(i, v - prev, bottom=prev, color=cols[i % len(cols)], width=0.62,
               edgecolor="white", linewidth=0.8)
        ax.plot([i - 0.31, i + 0.31], [v, v], color="#333", lw=0.9)
        if i > 0:
            ax.plot([i - 0.69, i - 0.31], [prev, prev], color="#999", lw=0.9, ls="--")
            d = (v - prev) * 100
            ax.text(i + 0.36, (v + prev) / 2, f"{d:+.1f}", ha="left", va="center", fontsize=8.6,
                    color="#B03030" if d < 0 else "#2C6E49")
        ax.text(i, v + 0.012, f"{v:.4f}", ha="center", va="bottom", fontsize=9.4, fontweight="bold")
        prev = v
    ax.set_xticks(range(len(vals)))
    labels = []
    for n, a in zip(names, accs):
        parts = n.split(" ")
        labels.append(parts[0] + "\n" + " ".join(parts[1:]) + f"\n准确率 {a*100:.1f}%")
    ax.set_xticklabels(labels, fontsize=8.2)
    ax.set_ylabel("Macro-F1（5 折交叉验证）")
    ax.set_ylim(0, max(vals) * 1.18)
    ax.set_xlim(-0.6, len(vals) - 0.2)
    ax.set_title("七个版本的迭代：V7 换用基础模型特征，带来最大的一次跃升")
    ax.grid(axis="x", visible=False)
    C.savefig(fig, "fig14_iteration")


def main():
    fig_pipeline()
    fig_compare()
    knn = fig_tsne_clip()
    fig_confusion_v7()
    fig_per_class()
    fig_errors_v7()
    fig_waterfall()
    print("figures done; CLIP 5-NN acc =", round(knn, 4))


if __name__ == "__main__":
    main()
