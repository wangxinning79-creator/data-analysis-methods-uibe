# -*- coding: utf-8 -*-
"""09 报告用图：学习曲线、特征空间、版本进展、混淆矩阵、错例、校准曲线、集成权重。

所有图输出到 results/figures/（PNG + PDF），报告脚本按文件名引用。
用法：python -u code/09_figures.py
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

import common as C

C.setup_mpl()
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap


def load_json_if(path):
    return C.load_json(path) if path.exists() else None


# --------------------------------------------------------------------------- #
def fig_learning_curves():
    specs = [("v3_learning_curve", "fig06_cnn_curve", "V3 从零训练的小残差网（40 轮）"),
             ("v5_learning_curve", "fig07_finetune_curve", "V5 ResNet-18 微调（25 轮）")]
    for stem, out, title in specs:
        path = C.MET / f"{stem}.csv"
        if not path.exists():
            continue
        df = pd.read_csv(path)
        fig, ax = plt.subplots(figsize=(6.2, 3.5))
        ax.plot(df.epoch, df.loss, color="#C0504D", lw=1.6, label="训练损失")
        ax.set_xlabel("训练轮次 (epoch)")
        ax.set_ylabel("训练损失", color="#C0504D")
        ax.tick_params(axis="y", colors="#C0504D")
        ax2 = ax.twinx()
        ax2.plot(df.epoch, df.val_macro_f1, color="#2E5EAA", lw=1.6, label="验证 Macro-F1")
        ax2.set_ylabel("验证 Macro-F1", color="#2E5EAA")
        ax2.tick_params(axis="y", colors="#2E5EAA")
        ax2.grid(False)
        ax2.set_ylim(0, max(0.6, df.val_macro_f1.max() * 1.2))
        ax.set_title(title)
        lines = ax.get_lines() + ax2.get_lines()
        ax.legend(lines, [l.get_label() for l in lines], loc="center right", fontsize=8.4,
                  bbox_to_anchor=(1.0, 0.55))
        fig.tight_layout()
        C.savefig(fig, out)


def fig_tsne():
    path = C.RES / "features" / "resnet18_128.npz"
    if not path.exists():
        return
    from sklearn.manifold import TSNE
    from sklearn.decomposition import PCA
    from sklearn.metrics import silhouette_score
    from sklearn.model_selection import StratifiedKFold, cross_val_score
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.preprocessing import StandardScaler
    train, _, _ = C.load_meta()
    y = train.label.values
    F = np.load(path)["train"]
    Fz = (F - F.mean(0)) / (F.std(0) + 1e-9)

    # 客观指标：5-NN 交叉验证准确率 + PCA-50 上的轮廓系数
    skf = StratifiedKFold(5, shuffle=True, random_state=C.SEED)
    knn_acc = float(cross_val_score(KNeighborsClassifier(5, metric="cosine"),
                                    Fz, y, cv=skf).mean())
    p50 = PCA(n_components=50, random_state=C.SEED).fit_transform(Fz)
    sil = float(silhouette_score(p50, y))
    # 原始像素的同口径指标
    X = C.load_images("train", train.image_id.values).reshape(len(y), -1).astype(np.float32) / 255.0
    Xz = StandardScaler().fit_transform(X)
    knn_pix = float(cross_val_score(KNeighborsClassifier(5, metric="cosine"),
                                    Xz, y, cv=skf).mean())
    p50p = PCA(n_components=50, random_state=C.SEED).fit_transform(Xz)
    sil_pix = float(silhouette_score(p50p, y))
    C.dump_json(dict(knn_acc_pretrained=knn_acc, knn_acc_pixel=knn_pix,
                     silhouette_pca50_pretrained=sil, silhouette_pca50_pixel=sil_pix),
                C.MET / "feature_space.json")

    Z = TSNE(n_components=2, perplexity=30, init="pca", random_state=C.SEED,
             learning_rate="auto").fit_transform(Fz)
    fig, ax = plt.subplots(figsize=(6.2, 5.0))
    for c in range(10):
        m = y == c
        ax.scatter(Z[m, 0], Z[m, 1], s=20, color=C.PALETTE[c], alpha=0.85,
                   edgecolors="white", linewidths=0.3, label=C.CLASS_CN[c])
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_xlabel("t-SNE 1")
    ax.set_ylabel("t-SNE 2")
    ax.set_title(f"ImageNet 预训练特征（ResNet18@128）的 t-SNE\n"
                 f"同空间 5-NN 交叉验证准确率 {knn_acc*100:.1f}%（原始像素 {knn_pix*100:.1f}%）")
    ax.legend(ncol=5, fontsize=8.2, loc="upper center", bbox_to_anchor=(0.5, -0.09),
              markerscale=1.3, columnspacing=0.9, handletextpad=0.2)
    C.savefig(fig, "fig08_tsne_pretrained")
    return knn_acc


def fig_progress():
    versions, scores, stds = [], [], []
    v1 = load_json_if(C.MET / "v1_baseline.json")
    if v1:
        m = v1["models"][v1["best"]]
        versions.append("V1\n像素逻辑回归"); scores.append(m["mean"]); stds.append(m["std"])
    v2 = load_json_if(C.MET / "v2_handcraft.json")
    if v2:
        versions.append("V2\n手工特征+LDA"); scores.append(v2["macro_f1"]); stds.append(v2["std"])
    v3 = load_json_if(C.MET / "v3_cnn.json")
    if v3:
        versions.append("V3\n从零CNN"); scores.append(v3["macro_f1"]); stds.append(v3["std"])
    v4 = load_json_if(C.MET / "v4_probe.json")
    if v4:
        versions.append("V4\n预训练特征探测"); scores.append(v4["macro_f1"]); stds.append(v4["std"])
    v5 = load_json_if(C.MET / "v5_finetune.json")
    if v5:
        versions.append("V5\n端到端微调"); scores.append(v5["macro_f1"]); stds.append(v5["std"])
    v6 = load_json_if(C.MET / "v6_ensemble.json")
    if v6:
        versions.append("V6\n集成平均"); scores.append(v6["macro_f1_final"])
        stds.append(v6["nested_final"]["std"])

    fig, ax = plt.subplots(figsize=(8.4, 4.0))
    cols = ["#9DB4C0", "#7A9CC6", "#5B8AC0", "#3F72AF", "#2E5EAA", "#1B3A6B"]
    bars = ax.bar(range(len(versions)), scores, yerr=stds, capsize=4,
                  color=cols[:len(versions)], width=0.62, edgecolor="white",
                  error_kw=dict(ecolor="#444", lw=1.0))
    for i, (b, s) in enumerate(zip(bars, scores)):
        ax.text(b.get_x() + b.get_width() / 2, s + 0.022, f"{s:.3f}", ha="center",
                va="bottom", fontsize=10, fontweight="bold")
    ax.axhline(0.1, color="#888", ls=":", lw=1)
    ax.text(-0.42, 0.112, "随机猜测 (0.10)", ha="left", fontsize=8.4, color="#666")
    ax.set_xticks(range(len(versions)))
    ax.set_xticklabels(versions, fontsize=9)
    ax.set_ylabel("Macro-F1（5 折交叉验证）")
    ax.set_ylim(0, max(scores) * 1.25)
    ax.set_title("六个版本的 Macro-F1 演进：主要增益来自迁移学习")
    C.savefig(fig, "fig09_progress")


def fig_confusion():
    v6 = load_json_if(C.MET / "v6_ensemble.json")
    if not v6 or "bundle" not in v6:
        return
    cm = np.array(v6["bundle"]["confusion"], dtype=float)
    cmn = cm / cm.sum(1, keepdims=True)
    fig, ax = plt.subplots(figsize=(5.6, 4.8))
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
    ax.set_title("V6 集成模型的 OOF 混淆矩阵（数字为样本数，颜色为行归一化）")
    ax.grid(False)
    fig.colorbar(im, ax=ax, fraction=0.045, pad=0.03)
    C.savefig(fig, "fig10_confusion")

    # 每类 F1 对比
    v1 = load_json_if(C.MET / "v1_baseline.json")
    v2 = load_json_if(C.MET / "v2_handcraft.json")
    v3 = load_json_if(C.MET / "v3_cnn.json")
    v4 = load_json_if(C.MET / "v4_probe.json")
    v5 = load_json_if(C.MET / "v5_finetune.json")
    rows, labels = [], []
    if v1:
        rows.append(v1["models"][v1["best"]]["bundle"]["per_class_f1"]); labels.append("V1")
    if v2:
        rows.append(v2["bundle"]["per_class_f1"]); labels.append("V2")
    if v3:
        rows.append(v3["bundle"]["per_class_f1"]); labels.append("V3")
    if v4:
        rows.append(v4["bundle"]["per_class_f1"]); labels.append("V4")
    if v5:
        rows.append(v5["bundle"]["per_class_f1"]); labels.append("V5")
    rows.append(v6["bundle"]["per_class_f1"]); labels.append("V6")
    M = np.array(rows).T
    fig, ax = plt.subplots(figsize=(6.6, 4.3))
    im = ax.imshow(M, cmap="YlGnBu", vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(range(len(labels))); ax.set_xticklabels(labels)
    ax.set_yticks(range(10)); ax.set_yticklabels(C.CLASS_CN, fontsize=8.6)
    for i in range(10):
        for j in range(len(labels)):
            ax.text(j, i, f"{M[i,j]:.2f}", ha="center", va="center", fontsize=7.2,
                    color="white" if M[i, j] > 0.55 else "#222")
    ax.set_xlabel("版本"); ax.set_ylabel("类别")
    ax.set_title("各版本的逐类 F1：少数类（猫/狗/马）始终是瓶颈")
    ax.grid(False)
    fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02)
    C.savefig(fig, "fig11_per_class_f1")


def fig_errors():
    path = C.OOF / "v6_final.npy"
    if not path.exists():
        return
    proba = np.load(path)
    train, _, _ = C.load_meta()
    y = train.label.values
    X = C.load_images("train", train.image_id.values)
    pred = proba.argmax(1)
    wrong = np.where(pred != y)[0]
    # 优先展示置信度高的错例
    conf = proba[np.arange(len(y)), pred]
    wrong = wrong[np.argsort(-conf[wrong])]
    K = min(16, len(wrong))
    fig, axes = plt.subplots(4, 4, figsize=(6.4, 7.0))
    for ax in axes.ravel():
        ax.axis("off")
    for ax, idx in zip(axes.ravel(), wrong[:K]):
        ax.imshow(X[idx])
        ax.set_title(f"真:{C.CLASS_CN[y[idx]]}  预:{C.CLASS_CN[pred[idx]]}",
                     fontsize=8.2, color="#B03030")
        ax.axis("on")
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_color("#B03030")
            sp.set_linewidth(0.8)
    fig.suptitle("V6 集成模型的典型错例（按置信度从高到低）", fontsize=11.5,
                 fontweight="bold", y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    C.savefig(fig, "fig12_errors")


def fig_tau_and_weights():
    v6 = load_json_if(C.MET / "v6_ensemble.json")
    if not v6:
        return
    fig, axes = plt.subplots(1, 2, figsize=(10.0, 3.8))
    ax = axes[0]
    tk = {int(k): v for k, v in v6["topk"].items()}
    ks = sorted(tk)
    ax.plot(ks, [tk[k]["mean"] for k in ks], "o-", color="#2E5EAA", ms=4.2, lw=1.6,
            label="Top-k 简单平均")
    ax.errorbar(ks, [tk[k]["mean"] for k in ks],
                yerr=[tk[k]["std"] / np.sqrt(5) for k in ks], fmt="none",
                ecolor="#9DB4C0", elinewidth=1.0, capsize=2)
    ax.axhline(v6["greedy"]["nested_mean"], color="#C0504D", ls="--", lw=1.2,
               label=f"贪心集成（嵌套 {v6['greedy']['nested_mean']:.3f}）")
    ax.axhline(max(tk[k]["mean"] for k in ks), color="#4C9F70", ls=":", lw=1.0)
    bk = v6["best_k"]
    ax.scatter([bk], [tk[bk]["mean"]], s=90, facecolors="none", edgecolors="#B03030",
               linewidths=1.6, zorder=5)
    ax.annotate(f"k={bk}", (bk, tk[bk]["mean"]), textcoords="offset points",
                xytext=(8, 6), color="#B03030", fontsize=9)
    ax.set_xlabel("参与平均的模型数 k")
    ax.set_ylabel("嵌套验证 Macro-F1")
    ax.set_title("集成策略的嵌套验证：简单平均优于贪心选择")
    ax.legend(fontsize=8.4, loc="lower right")

    ax = axes[1]
    singles = sorted(v6["singles"], key=lambda d: d["macro_f1"])
    names = [d["model"] for d in singles]
    vals = [d["macro_f1"] for d in singles]
    chosen = set(v6["selected"])
    cols = ["#2E5EAA" if n in chosen else "#B9C6D6" for n in names]
    ax.barh(range(len(names)), vals, color=cols, height=0.66)
    ax.set_yticks(range(len(names)))
    ax.set_yticklabels(names, fontsize=7.6)
    ax.set_xlabel("单模型 OOF Macro-F1")
    ax.set_title("单模型成绩与最终入选的 4 个模型（深色）")
    ax.set_xlim(0, max(vals) * 1.18)
    for i, v in enumerate(vals):
        ax.text(v + 0.004, i, f"{v:.3f}", va="center", fontsize=7.0)
    fig.tight_layout()
    C.savefig(fig, "fig13_ensemble")




def fig_waterfall():
    """版本迭代瀑布图：每一版相对上一版的 Macro-F1 增量。"""
    vals, names, accs = [], [], []
    v1 = load_json_if(C.MET / "v1_baseline.json")
    if v1:
        m = v1["models"][v1["best"]]
        vals.append(m["mean"]); names.append("V1 像素逻辑回归"); accs.append(m["bundle"]["accuracy"])
    v2 = load_json_if(C.MET / "v2_handcraft.json")
    if v2:
        vals.append(v2["macro_f1"]); names.append("V2 手工特征+LDA"); accs.append(v2["bundle"]["accuracy"])
    v3 = load_json_if(C.MET / "v3_cnn.json")
    if v3:
        vals.append(v3["macro_f1"]); names.append("V3 从零训练 CNN"); accs.append(v3["bundle"]["accuracy"])
    v4 = load_json_if(C.MET / "v4_probe.json")
    if v4:
        vals.append(v4["macro_f1"]); names.append("V4 预训练特征探测"); accs.append(v4["bundle"]["accuracy"])
    v5 = load_json_if(C.MET / "v5_finetune.json")
    if v5:
        vals.append(v5["macro_f1"]); names.append("V5 端到端微调"); accs.append(v5["bundle"]["accuracy"])
    v6 = load_json_if(C.MET / "v6_ensemble.json")
    if v6:
        vals.append(v6["macro_f1_final"]); names.append("V6 Top-4 集成"); accs.append(v6["bundle"]["accuracy"])
    if len(vals) < 2:
        return

    fig, ax = plt.subplots(figsize=(9.0, 4.3))
    prev = 0.10
    ax.axhline(0.10, color="#999", ls=":", lw=1.0)
    ax.text(4.55, 0.106, "随机猜测 0.100", fontsize=8.2, color="#666")
    cols = ["#9DB4C0", "#7A9CC6", "#5B8AC0", "#3F72AF", "#2E5EAA", "#1B3A6B"]
    for i, (v, nm, a) in enumerate(zip(vals, names, accs)):
        bottom, height = prev, v - prev
        ax.bar(i, height, bottom=bottom, color=cols[i % len(cols)], width=0.62,
               edgecolor="white", linewidth=0.8)
        ax.plot([i - 0.31, i + 0.31], [v, v], color="#333", lw=0.9)
        if i > 0:
            ax.plot([i - 0.69, i - 0.31], [prev, prev], color="#999", lw=0.9, ls="--")
        ax.text(i, v + 0.012, f"{v:.4f}", ha="center", va="bottom", fontsize=9.6, fontweight="bold")
        if i > 0:
            d = (v - prev) * 100
            ax.text(i + 0.38, (v + prev) / 2, f"{d:+.1f}", ha="left", va="center",
                    fontsize=8.6, color="#B03030" if d < 0 else "#2C6E49")
        prev = v
    ax.set_xticks(range(len(vals)))
    labels = []
    for n, a in zip(names, accs):
        parts = n.split(" ")
        labels.append(parts[0] + "\n" + " ".join(parts[1:]) + f"\n准确率 {a*100:.1f}%")
    ax.set_xticklabels(labels, fontsize=8.4)
    ax.set_ylabel("Macro-F1（5 折交叉验证）")
    ax.set_ylim(0, max(vals) * 1.18)
    ax.set_xlim(-0.6, len(vals) - 0.25)
    ax.set_title("六次版本迭代：每一步改了什么、换来多少 Macro-F1")
    ax.grid(axis="x", visible=False)
    C.savefig(fig, "fig14_iteration")


def main():
    fig_learning_curves()
    sil = fig_tsne()
    fig_progress()
    fig_confusion()
    fig_errors()
    fig_tau_and_weights()
    fig_waterfall()
    print("figures done")
    if sil is not None:
        print("tsne silhouette", sil)


if __name__ == "__main__":
    main()
