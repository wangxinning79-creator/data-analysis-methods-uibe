# -*- coding: utf-8 -*-
"""01 数据分析（EDA）：长尾分布、样图、颜色统计、特征空间可分性、类间相似度。

输出：
  results/metrics/eda_summary.json
  results/figures/fig01_class_distribution.png
  results/figures/fig02_samples.png
  results/figures/fig03_color_stats.png
  results/figures/fig04_pca.png
  results/figures/fig05_class_similarity.png
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

import common as C

C.setup_mpl()
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from skimage.color import rgb2gray
from skimage.feature import hog


def hog_features(X: np.ndarray) -> np.ndarray:
    feats = [hog(rgb2gray(x / 255.0), orientations=9, pixels_per_cell=(8, 8),
                 cells_per_block=(2, 2), block_norm="L2-Hys", feature_vector=True)
             for x in X]
    return np.asarray(feats, dtype=np.float32)


def main():
    train, sub, classes = C.load_meta()
    X, y = C.load_images("train", train.image_id.values), train.label.values
    Xte = C.load_images("test", sub.image_id.values)
    n = len(y)
    cnt = C.class_counts(y)
    frac = cnt / cnt.sum()

    # ---------------- 基本统计 ----------------
    Xf = X.reshape(n, -1).astype(np.float32) / 255.0
    Xtef = Xte.reshape(len(Xte), -1).astype(np.float32) / 255.0
    gray = X.mean(axis=3)
    sat = (X.max(axis=3) - X.min(axis=3)).astype(np.float32)

    # 类中心余弦相似度（原始像素，先减去全局均值以消除「所有图像都偏亮/偏灰」造成的伪高相似）
    gmean = Xf.mean(0)
    means = np.stack([Xf[y == c].mean(0) for c in range(10)])
    means_n = (means - gmean) / (np.linalg.norm(means - gmean, axis=1, keepdims=True) + 1e-9)
    sim_pixel = means_n @ means_n.T
    # 类中心余弦相似度（HOG，同样去全局均值）
    Htr = hog_features(X)
    Hte = hog_features(Xte)
    hgmean = Htr.mean(0)
    hmeans = np.stack([Htr[y == c].mean(0) for c in range(10)])
    hmeans_n = (hmeans - hgmean) / (np.linalg.norm(hmeans - hgmean, axis=1, keepdims=True) + 1e-9)
    sim_hog = hmeans_n @ hmeans_n.T

    # 类内/类间离散度（原始像素，Fisher 比）
    within = np.mean([np.mean(np.sum((Xf[y == c] - means[c]) ** 2, 1)) for c in range(10)])
    between = np.mean([np.sum((means[c] - means.mean(0)) ** 2) for c in range(10)])
    fisher = float(between / within)

    # 最近类中心分类（像素 / HOG）——粗粒度可分性
    d_pix = ((Xf[:, None, :] - means[None]) ** 2).sum(-1)
    acc_centroid_pixel = float((d_pix.argmin(1) == y).mean())
    d_hog = ((Htr[:, None, :] - hmeans[None]) ** 2).sum(-1)
    acc_centroid_hog = float((d_hog.argmin(1) == y).mean())

    # 有效样本数 effective number (β=0.999)
    beta = 0.999
    eff = (1 - beta ** cnt) / (1 - beta)

    # 长尾度指标
    imb = float(cnt.max() / cnt.min())
    gini = float(1 - np.sum((np.sort(cnt) / cnt.sum()) * np.arange(1, 11) * 2 - 1) / 10)

    print(f"n_train={n} n_test={len(Xte)} classes={cnt.tolist()}")
    print(f"imbalance={imb:.1f}  fisher={fisher:.3f}")
    print(f"centroid acc pixel={acc_centroid_pixel:.3f} hog={acc_centroid_hog:.3f}")

    # ---------------- 图 1：长尾分布 ----------------
    fig, ax = plt.subplots(figsize=(8.6, 4.2))
    order = np.argsort(-cnt)
    cmap = plt.cm.Blues
    cols = [cmap(0.32 + 0.55 * cnt[i] / cnt.max()) for i in order]
    bars = ax.bar(range(10), cnt[order], color=cols, width=0.68, edgecolor="#1f3d63", linewidth=0.6)
    for b, c in zip(bars, cnt[order]):
        ax.text(b.get_x() + b.get_width() / 2, c + 1.6, str(c), ha="center", va="bottom", fontsize=9.5)
    ax.set_xticks(range(10))
    ax.set_xticklabels([f"{C.CLASS_CN[i]}\n({C.CLASS_EN[i]})" for i in order], fontsize=9)
    ax.axhline(n / 10, color="#888", ls="--", lw=1.1)
    ax.text(5.2, n / 10 + 1.6, f"均匀分布基准 {n/10:.1f} 张", color="#666", fontsize=8.6)
    ax.set_ylabel("训练样本数")
    ax.set_title("训练集类别分布：最大/最小类相差 12.5 倍（100 : 8）")
    ax.set_ylim(0, cnt.max() * 1.22)
    ax2 = ax.twinx()
    ax2.plot(range(10), np.cumsum(cnt[order]) / n * 100, "o-", color="#C0504D", lw=1.4, ms=4)
    ax2.set_ylabel("累计占比 (%)", color="#C0504D")
    ax2.tick_params(axis="y", colors="#C0504D")
    ax2.set_ylim(0, 105)
    ax2.grid(False)
    for sp in ax2.spines.values():
        sp.set_visible(False)
    C.savefig(fig, "fig01_class_distribution")

    # ---------------- 图 2：样图 ----------------
    K = 8
    rng = np.random.RandomState(0)
    fig, axes = plt.subplots(10, K, figsize=(8.6, 10.2))
    for c in range(10):
        idx = rng.permutation(np.where(y == c)[0])[:K]
        for j in range(K):
            ax = axes[c, j]
            ax.axis("off")
            if j < len(idx):
                ax.imshow(X[idx[j]])
            if j == 0:
                ax.set_ylabel(f"{C.CLASS_CN[c]}\n{C.CLASS_EN[c]}", fontsize=8.5, rotation=0,
                              ha="right", va="center", labelpad=12)
    fig.suptitle("训练集每类随机 8 张样例（32×32，已放大显示）", y=0.995, fontsize=12, fontweight="bold")
    fig.subplots_adjust(left=0.14, right=0.99, top=0.965, bottom=0.02, wspace=0.05, hspace=0.05)
    C.savefig(fig, "fig02_samples")

    # ---------------- 图 3：颜色统计 ----------------
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.9))
    ax = axes[0]
    rgb_mean = np.stack([[X[y == c, ..., k].mean() for k in range(3)] for c in range(10)])
    xx = np.arange(10)
    for k, (col, lab) in enumerate(zip(["#C0504D", "#4C9F70", "#2E5EAA"], ["R", "G", "B"])):
        ax.bar(xx + (k - 1) * 0.26, rgb_mean[:, k], width=0.26, color=col, label=lab)
    ax.set_xticks(xx)
    ax.set_xticklabels(C.CLASS_CN, fontsize=8.5, rotation=30)
    ax.set_ylabel("平均像素值（0–255）")
    ax.set_title("各类别平均颜色")
    ax.legend(ncol=3, loc="upper right")

    ax = axes[1]
    data = [gray[y == c].ravel() for c in range(10)]
    bp = ax.boxplot(data, patch_artist=True, widths=0.6, showfliers=False,
                    medianprops=dict(color="#333", lw=1.2))
    for patch, col in zip(bp["boxes"], C.PALETTE):
        patch.set_facecolor(col)
        patch.set_alpha(0.75)
        patch.set_edgecolor("#444")
        patch.set_linewidth(0.6)
    ax.set_xticks(range(1, 11))
    ax.set_xticklabels(C.CLASS_CN, fontsize=8.5, rotation=30)
    ax.set_ylabel("灰度均值")
    ax.set_title("各类别亮度分布")
    fig.tight_layout()
    C.savefig(fig, "fig03_color_stats")

    # ---------------- 图 4：PCA 特征空间 ----------------
    from sklearn.decomposition import PCA
    from sklearn.metrics import silhouette_score
    from sklearn.preprocessing import StandardScaler

    fig, axes = plt.subplots(1, 2, figsize=(9.4, 4.3))
    for ax, (mat, title) in zip(axes, [(Xf, "原始像素（3072 维）PCA"),
                                       (Htr, "HOG 特征 PCA")]):
        Z = StandardScaler().fit_transform(mat)
        p = PCA(n_components=2, random_state=C.SEED).fit_transform(Z)
        sil = silhouette_score(Z, y)
        for c in range(10):
            m = y == c
            ax.scatter(p[m, 0], p[m, 1], s=13, alpha=0.75, color=C.PALETTE[c],
                       label=f"{C.CLASS_CN[c]}", edgecolors="none")
        ax.set_title(f"{title}（轮廓系数 {sil:.3f}）")
        ax.set_xlabel("PC1")
        ax.set_ylabel("PC2")
        ax.set_xticks([])
        ax.set_yticks([])
    axes[0].legend(markerscale=1.6, fontsize=7.4, ncol=2, loc="best", handletextpad=0.2,
                   columnspacing=0.7)
    fig.tight_layout()
    C.savefig(fig, "fig04_pca")

    # ---------------- 图 5：类间相似度 ----------------
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.0))
    for ax, (S, title) in zip(axes, [(sim_pixel, "原始像素（去均值类中心）"),
                                     (sim_hog, "HOG 特征（去均值类中心）")]):
        im = ax.imshow(S, cmap="RdYlBu_r", vmin=-0.6, vmax=1.0)
        ax.set_xticks(range(10))
        ax.set_yticks(range(10))
        ax.set_xticklabels(C.CLASS_CN, fontsize=8, rotation=45, ha="right")
        ax.set_yticklabels(C.CLASS_CN, fontsize=8)
        for i in range(10):
            for j in range(10):
                if i != j and S[i, j] > 0.35:
                    ax.text(j, i, f"{S[i,j]:.2f}", ha="center", va="center", fontsize=5.8)
        ax.set_title(title + "：类中心余弦相似度")
        ax.grid(False)
    fig.colorbar(im, ax=axes, fraction=0.025, pad=0.02)
    C.savefig(fig, "fig05_class_similarity")

    # ---------------- HOG 可分性对照 ----------------
    summary = dict(
        n_train=n, n_test=len(Xte), class_counts=cnt.tolist(),
        class_names=C.CLASS_EN, class_names_cn=C.CLASS_CN,
        imbalance_ratio=imb, majority=int(cnt.max()), minority=int(cnt.min()),
        majority_class=C.CLASS_CN[int(cnt.argmax())], minority_class=C.CLASS_CN[int(cnt.argmin())],
        gini=round(gini, 4),
        effective_num=[round(float(e), 1) for e in eff],
        pixel_mean=round(float(X.mean()), 2), pixel_std=round(float(X.std()), 2),
        gray_range=[float(gray.min()), float(gray.max())],
        fisher_ratio=round(fisher, 4),
        centroid_acc_pixel=round(acc_centroid_pixel, 4),
        centroid_acc_hog=round(acc_centroid_hog, 4),
        silhouette_pixel=round(float(silhouette_score(StandardScaler().fit_transform(Xf), y)), 4),
        silhouette_hog=round(float(silhouette_score(StandardScaler().fit_transform(Htr), y)), 4),
        train_test_pixel_shift=round(float(np.abs(Xf.mean(0) - Xtef.mean(0)).mean()), 4),
        hog_dim=int(Htr.shape[1]),
    )
    # 最相似（最易混淆）的类别对
    pairs = []
    for i in range(10):
        for j in range(i + 1, 10):
            pairs.append((float(sim_pixel[i, j]), float(sim_hog[i, j]), i, j))
    pairs.sort(key=lambda t: -t[1])
    summary["top_similar_pairs_hog"] = [
        dict(a=C.CLASS_CN[i], b=C.CLASS_CN[j], sim_pixel=round(sp, 3), sim_hog=round(sh, 3))
        for sh, sp, i, j in pairs[:6]]
    C.dump_json(summary, C.MET / "eda_summary.json")

    # 控制台表格，便于填报告
    rows = []
    for c in range(10):
        rows.append(dict(类别=C.CLASS_CN[c], en=C.CLASS_EN[c], 样本数=int(cnt[c]),
                         占比=f"{frac[c]*100:.1f}%", 平均亮度=f"{gray[y==c].mean():.1f}",
                         平均饱和度=f"{sat[y==c].mean():.1f}",
                         有效样本数=f"{eff[c]:.1f}"))
    pd.DataFrame(rows).to_csv(C.MET / "eda_class_table.csv", index=False, encoding="utf-8-sig")
    print(pd.DataFrame(rows).to_string(index=False))
    print("top similar pairs (HOG):", summary["top_similar_pairs_hog"])
    print("saved eda_summary.json")


if __name__ == "__main__":
    main()
