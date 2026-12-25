# -*- coding: utf-8 -*-
"""
step2_train_gd.py —— 训练三种梯度下降，画 loss 下降曲线
=======================================================
对应评分点 ③。

流程：
  1. 读取清洗后的数据 -> 标准化
  2. 用同一组初始参数，分别跑 BGD / SGD / mini-batch GD
  3. 画三张图：
       图1  三种方法的 loss-迭代次数 曲线（各自的最佳学习率）
       图2  三种方法的 loss-累计梯度计算量 曲线（同等计算预算下的公平比较）
       图3  SGD/mini-batch 学习率过大导致震荡/发散的对比实验
  4. 用 5 折交叉验证评估并选择超参数
  5. 保存最终模型
"""
import sys, io, os, time, json
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')                       # 无界面后端，直接出图存文件
import matplotlib.pyplot as plt

from data_cleaning import FEATURE_COLS, standardize
from logistic_regression import (LogisticRegressionGD, metrics,
                                 cross_validate, sigmoid)

DIR = os.path.dirname(os.path.abspath(__file__))

# ---- 中文字体设置：否则图上的中文会变成方框 ----
plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['figure.dpi'] = 130
plt.rcParams['savefig.bbox'] = 'tight'


def section(t):
    print('\n' + '=' * 88)
    print(t)
    print('=' * 88)


# ============================================================================
section('一、读取清洗后的数据并标准化')
# ============================================================================
train = pd.read_csv(os.path.join(DIR, 'titanic_train_features.csv'))
test = pd.read_csv(os.path.join(DIR, 'titanic_test_features.csv'))

X_all = train[FEATURE_COLS].astype(float).values
y_all = train['Survived'].astype(int).values
X_test = test[FEATURE_COLS].astype(float).values
print(f'训练集: X={X_all.shape}  y={y_all.shape}   正样本率={y_all.mean():.4f}')
print(f'测试集: X={X_test.shape}')

# 标准化（μ/σ 只用训练集算，避免数据泄露）
X_std, X_test_std, mu, sigma = standardize(X_all, X_test)
print(f'\n标准化前 Age 均值/标准差: {X_all[:, FEATURE_COLS.index("Age")].mean():.3f} / '
      f'{X_all[:, FEATURE_COLS.index("Age")].std():.3f}')
print(f'标准化后 Age 均值/标准差: {X_std[:, FEATURE_COLS.index("Age")].mean():.3f} / '
      f'{X_std[:, FEATURE_COLS.index("Age")].std():.3f}')
print('（标准化后每一维都是均值 0、标准差 1，梯度下降的等高线接近圆形，收敛更快）')

# ============================================================================
section('二、先做一个快速实验：学习率对三种方法的影响')
# ============================================================================
# 说明：同一个学习率对三种方法的效果完全不同。
#   BGD 每轮只更新 1 次，可以/需要用大学习率；
#   SGD 每轮更新 m 次，等效步长是 BGD 的 m 倍，学习率必须小得多，否则必发散。
# 这个实验正好把"为什么三种方法要用不同学习率"讲清楚。
print('在标准化数据上试不同学习率（跑 30 轮，看最终 loss）：')
print(f'{"模式":<12}{"学习率":>10}{"30轮后loss":>16}{"是否发散":>10}')
probe = []
for mode, lrs in [('bgd', [0.01, 0.1, 0.5, 1.0, 2.0]),
                  ('sgd', [0.001, 0.01, 0.05, 0.1, 0.5]),
                  ('minibatch', [0.001, 0.01, 0.1, 0.5, 1.0])]:
    for lr in lrs:
        m = LogisticRegressionGD(learning_rate=lr, n_epochs=30, mode=mode,
                                 batch_size=32, l2=0.01, record_every=100000)
        try:
            m.fit(X_std, y_all)
            p = m.predict_proba(X_std)
            from logistic_regression import binary_cross_entropy
            final = binary_cross_entropy(y_all, p, m.w, m.l2)
            bad = (not np.isfinite(final)) or final > 1.0
        except Exception:
            final, bad = float('nan'), True
        print(f'{mode:<12}{lr:>10}{final:>16.6f}{"  发散!" if bad else "":>10}')
        probe.append({'mode': mode, 'lr': lr, 'final_loss': final})

# ============================================================================
section('三、正式训练三种梯度下降')
# ============================================================================
# 选定的学习率：
#   BGD 用 0.5（每轮只走一步，可以迈大步）
#   mini-batch 用 0.1（每轮走 14 步，步长适中）
#   SGD 用 0.05 且加强衰减（每轮走 445 步！按 step10 的诊断，
#       原来用 0.1 会让损失在 0.41~0.72 之间大幅横跳，
#       减半到 0.05 并把 decay 从 0.01 提到 0.05 后，尾部抖动降低约 50 倍）
CONFIG = {
    'bgd':       dict(learning_rate=0.5, n_epochs=200, mode='bgd',       l2=0.01, record_every=1),
    'sgd':       dict(learning_rate=0.05, n_epochs=400, mode='sgd',      l2=0.01,
                      lr_decay=0.05, record_every=20),
    'minibatch': dict(learning_rate=0.1, n_epochs=200, mode='minibatch', l2=0.01,
                      batch_size=32, record_every=1),
}

models, times = {}, {}
for name, cfg in CONFIG.items():
    print(f'\n>>> 训练 {name}  ({cfg})')
    t0 = time.time()
    model = LogisticRegressionGD(random_state=42, **cfg)
    model.fit(X_std, y_all)
    dt = time.time() - t0
    models[name] = model
    times[name] = dt
    pred = model.predict(X_std)
    mt = metrics(y_all, pred)
    print(f'    耗时 {dt:.2f}s   记录点数 {len(model.loss_history_)}   '
          f'首/末 loss = {model.loss_history_[0]:.6f} -> {model.loss_history_[-1]:.6f}')
    print(f'    训练集准确率 {mt["accuracy"]:.4f}  精确率 {mt["precision"]:.4f}  '
          f'召回率 {mt["recall"]:.4f}  F1 {mt["f1"]:.4f}')

# ============================================================================
section('四、绘制 loss 下降曲线')
# ============================================================================
colors = {'bgd': '#d62728', 'sgd': '#1f77b4', 'minibatch': '#2ca02c'}
labels = {'bgd': 'BGD 批量梯度下降', 'sgd': 'SGD 随机梯度下降',
          'minibatch': 'Mini-batch GD 小批量梯度下降(b=32)'}

def savefig_safe(fig, path):
    """保存图片，若目标文件被占用（比如被看图软件/PowerShell 打开）则自动换名。

    实现方式：先写到一个临时文件，再用 os.replace 原子替换目标文件。
      · 目标没被占用 -> os.replace 成功，正常覆盖
      · 目标被占用   -> os.replace 抛 PermissionError，就把临时文件留作新名字
    这样既不会中断训练流程，也不会去强关用户的程序。
    """
    tmp = path + '.tmp.png'
    fig.savefig(tmp)
    try:
        os.replace(tmp, path)
        print(f'[出图] {os.path.basename(path)}')
        return path
    except (PermissionError, OSError):
        base, ext = os.path.splitext(path)
        for k in range(2, 20):
            alt = f'{base}_v{k}{ext}'
            try:
                os.replace(tmp, alt)
                print(f'[出图] {os.path.basename(alt)}  （原文件被占用，已另存）')
                return alt
            except (PermissionError, OSError):
                continue
        print(f'[出图] {os.path.basename(tmp)}  （原名均被占用，保留临时名）')
        return tmp


# ---------------- 图 1：loss vs 迭代轮次（各自最佳学习率）----------------
fig, axes = plt.subplots(1, 2, figsize=(15, 5.6))

# 三种方法的"每轮参数更新次数"不同，为了画在同一张图上，
# 这里按各自记录到的顺序来画（横轴=第几个记录点），并在标题里注明。
ax = axes[0]
for name in ['bgd', 'sgd', 'minibatch']:
    h = models[name].loss_history_
    ax.plot(np.arange(len(h)), h, color=colors[name], lw=1.5, label=labels[name])
ax.set_xlabel('参数更新次数（按记录顺序）')
ax.set_ylabel('损失值 Loss (二元交叉熵)')
ax.set_title('图1a  三种梯度下降的 Loss 下降曲线\n'
             '（BGD 每轮更新 1 次；SGD 每轮更新 445 次；MB 每轮更新 14 次）')
ax.legend(loc='center right')
ax.grid(alpha=0.3)
ax.set_ylim(0, 0.80)
ax.annotate('BGD：最平滑、单调下降\n（方向最准，末值 0.3816 最低）',
            xy=(1800, 0.383), xytext=(1500, 0.58),
            fontsize=9, color=colors['bgd'],
            arrowprops=dict(arrowstyle='->', color=colors['bgd'], lw=1.2))
ax.annotate('SGD：调优前剧烈横跳\n调小 η + 加强衰减后\n已收敛得很平稳',
            xy=(6500, 0.387), xytext=(5900, 0.20),
            fontsize=9, color=colors['sgd'],
            arrowprops=dict(arrowstyle='->', color=colors['sgd'], lw=1.2))
ax.annotate('Mini-batch：介于两者之间\n（末值 0.3799 最低）',
            xy=(4200, 0.380), xytext=(5400, 0.470),
            fontsize=9, color=colors['minibatch'],
            arrowprops=dict(arrowstyle='->', color=colors['minibatch'], lw=1.2))

# ---------------- 图 2：loss vs 累计梯度计算量（公平比较）----------------
# 为什么还要画这张图？
#   BGD 一轮 = 1 次参数更新（用 445 个样本）；SGD 一轮 = 445 次更新。
#   只按"轮数"作横轴对 SGD 不公平。按"实际算过多少个样本的梯度"作横轴，
#   才是真正同等计算预算下的比较。
ax = axes[1]
for name in ['bgd', 'sgd', 'minibatch']:
    h = np.array(models[name].loss_history_)
    c = np.array(models[name].cost_history_)
    # 抽样，避免 10 万个点画不动
    step = max(1, len(h) // 4000)
    ax.plot(c[::step], h[::step], color=colors[name], lw=1.4, label=labels[name],
            marker='o' if name == 'bgd' else None,
            markersize=2.0 if name == 'bgd' else 0,
            markevery=1 if name == 'bgd' else None)
# BGD 只有 200 个点，在对数横轴上点与点之间距离很大，
# 直接连线会看起来像"先平后陡"的折线。打上小圆点才能看出它是离散采样。
ax.set_xscale('log')
ax.set_xlabel('累计梯度计算量（处理过的样本数，对数轴）')
ax.set_ylabel('损失值 Loss')
ax.set_title('图1b  同等计算预算下的比较\n（横轴：累计处理样本数，对数刻度；BGD 的圆点=每次更新）')
ax.legend()
ax.grid(alpha=0.3, which='both')
ax.set_ylim(0.30, 0.80)
ax.annotate('BGD 与 mini-batch\n很快到达 0.38 附近', xy=(6e4, 0.381), xytext=(1.5e4, 0.33),
            fontsize=8.5, color='#555555',
            arrowprops=dict(arrowstyle='->', color='#555555', lw=1.0))
ax.annotate('SGD 调优后也收敛到 0.39 附近\n（调优前会一直在 0.45 上方抖动）',
            xy=(6e4, 0.390), xytext=(2.2e3, 0.71),
            fontsize=8.5, color=colors['sgd'],
            arrowprops=dict(arrowstyle='->', color=colors['sgd'], lw=1.0))

fig.suptitle('逻辑回归 · 三种梯度下降的损失下降曲线', fontsize=14, y=1.02)
savefig_safe(fig, os.path.join(DIR, 'loss_curves_三种梯度下降.png'))

# ---------------- 图 3：局部放大 + 学习率对比实验 ----------------
fig, axes = plt.subplots(1, 3, figsize=(18, 5.2))

# 3a: 只画每种方法的"下降过程"，纵轴用对数刻度，能同时看清前期快速下降和后期收敛
ax = axes[0]
for name in ['bgd', 'sgd', 'minibatch']:
    h = np.array(models[name].loss_history_)
    step = max(1, len(h) // 5000)
    ax.plot(np.arange(len(h))[::step], h[::step], color=colors[name], lw=1.3, label=labels[name])
ax.set_yscale('log')
ax.set_xlabel('迭代轮次 (epoch)')
ax.set_ylabel('Loss（对数刻度）')
ax.set_title('图2a  对数纵轴：看清前期快速下降\n与后期的收敛平台\n'
             '（SGD 已按 step10 的诊断调优：η=0.05 + decay=0.05）')
ax.legend(fontsize=8)
ax.grid(alpha=0.3, which='both')

# 3b: 学习率过大 -> SGD 震荡/发散
# 注意：lr=2.0 会发散到很大的 loss，如果和有界的曲线画在同一坐标里，
#      要么把别的曲线压成一条直线，要么把发散曲线截断成"一片色块"。
#      所以这里用对数纵轴，让 0.4 和 40 能同时看清。
ax = axes[1]
for lr, c_ in [(0.05, '#2ca02c'), (0.1, '#1f77b4'), (0.5, '#ff7f0e'), (2.0, '#d62728')]:
    m = LogisticRegressionGD(learning_rate=lr, n_epochs=60, mode='sgd',
                             l2=0.01, record_every=20, random_state=0)
    m.fit(X_std, y_all)
    h = np.array(m.loss_history_)
    h = np.clip(h, 1e-3, 1e3)                 # 防止 log(0)
    step = max(1, len(h) // 3000)
    ax.plot(np.arange(len(h))[::step], h[::step], lw=1.0, color=c_, label=f'SGD lr={lr}')
ax.axhline(0.38, color='gray', ls='--', lw=1.0)
ax.text(0.98, 0.40, '可达到的最优损失 ≈0.38', fontsize=8, color='dimgray',
        ha='right', transform=ax.get_yaxis_transform())
ax.set_yscale('log')
ax.set_ylim(0.3, 20)
ax.set_xlabel('迭代轮次 (epoch)')
ax.set_ylabel('Loss（对数刻度）')
ax.set_title('图2b  学习率过大的后果\n（lr=0.05 平稳收敛；lr≥0.5 剧烈震荡；lr=2.0 发散）')
ax.legend(fontsize=8, loc='center right')
ax.grid(alpha=0.3, which='both')

# 3c: batch size 的影响（BGD 就是 batch = 全量，SGD 就是 batch = 1）
# 横轴统一成"参数更新次数"，这样各个 batch size 的抖动幅度才可比。
ax = axes[2]
for bs, c_ in [(1, '#1f77b4'), (32, '#2ca02c'), (128, '#9467bd'), (len(X_std), '#d62728')]:
    m = LogisticRegressionGD(learning_rate=0.5 if bs >= len(X_std) else 0.1,
                             n_epochs=40, mode='minibatch',
                             batch_size=bs, l2=0.01, record_every=1, random_state=0)
    m.fit(X_std, y_all)
    h = np.array(m.loss_history_)
    step = max(1, len(h) // 2500)
    ax.plot(np.arange(len(h))[::step], h[::step], lw=1.0, color=c_,
            label=('BGD(batch=全部445)' if bs >= len(X_std) else f'batch={bs}'))
ax.set_xlim(0, 3000)
ax.set_ylim(0.33, 0.62)
ax.text(0.98, 0.97, 'batch=1（=SGD）抖动最剧烈\nbatch=445（=BGD）最平滑',
        fontsize=8, ha='right', va='top', transform=ax.transAxes,
        bbox=dict(boxstyle='round,pad=0.3', fc='white', ec='gray', alpha=0.85))
ax.set_xlabel('参数更新次数')
ax.set_ylabel('Loss')
ax.set_title('图2c  batch size 的影响\n（batch 越小抖动越大，越大越平滑）')
ax.legend(fontsize=8, loc='lower left')
ax.grid(alpha=0.3)

fig.suptitle('梯度下降的深入分析', fontsize=14, y=1.02)
savefig_safe(fig, os.path.join(DIR, 'loss_curves_深入分析.png'))

# ============================================================================
section('五、5 折交叉验证选超参数')
# ============================================================================
print('（用交叉验证而不是只看训练集准确率，避免选到"过拟合"的超参数）')
results = []
for mode in ['bgd', 'sgd', 'minibatch']:
    for lr in [0.03, 0.1, 0.3, 0.5]:
        for l2 in [0.0, 0.01, 0.1]:
            cfg = dict(CONFIG[mode])
            cfg['learning_rate'] = lr
            cfg['l2'] = l2
            cfg['record_every'] = 1000000        # 交叉验证时不记曲线，跑得快
            cfg['n_epochs'] = 150
            cv = cross_validate(lambda cfg=cfg: LogisticRegressionGD(random_state=42, **cfg),
                                X_std, y_all, k=5, seed=42)
            results.append({'mode': mode, 'lr': lr, 'l2': l2,
                            'cv_mean': cv['mean'], 'cv_std': cv['std']})
res_df = pd.DataFrame(results).sort_values('cv_mean', ascending=False)
print('\nTop 12 组合：')
print(res_df.head(12).to_string(index=False))

best = res_df.iloc[0]
print(f'\n最佳配置: mode={best["mode"]}, lr={best["lr"]}, l2={best["l2"]}, '
      f'CV准确率={best["cv_mean"]:.4f} ± {best["cv_std"]:.4f}')
res_df.to_csv(os.path.join(DIR, 'cv_results.csv'), index=False, encoding='utf-8-sig')

# ---- 无正则化 vs 有正则化（说明 L2 的作用）----
print('\nL2 正则化效果对比（BGD, lr=0.5）：')
for l2 in [0.0, 0.01, 0.1, 1.0]:
    cfg = dict(CONFIG['bgd']); cfg['l2'] = l2; cfg['record_every'] = 1000000
    cv = cross_validate(lambda cfg=cfg: LogisticRegressionGD(random_state=42, **cfg),
                        X_std, y_all, k=5, seed=42)
    m = LogisticRegressionGD(random_state=42, **cfg).fit(X_std, y_all)
    print(f'   l2={l2:<5} CV准确率={cv["mean"]:.4f}   ||w||={np.linalg.norm(m.w):.3f}')

# ============================================================================
section('六、保存最终模型')
# ============================================================================
# 用最佳配置在全部训练数据上重新训练（交叉验证只是用来"选"，最终模型要用全量数据）
final_cfg = dict(CONFIG[best['mode']])
final_cfg['learning_rate'] = float(best['lr'])
final_cfg['l2'] = float(best['l2'])
final_model = LogisticRegressionGD(random_state=42, **final_cfg).fit(X_std, y_all)
mt = metrics(y_all, final_model.predict(X_std))
print(f'最终模型: {final_cfg["mode"]} 训练集准确率={mt["accuracy"]:.4f}  F1={mt["f1"]:.4f}')

np.savez(os.path.join(DIR, '_model.npz'),
         w=final_model.w, b=final_model.b, mu=mu, sigma=sigma,
         feature_cols=np.array(FEATURE_COLS))
with open(os.path.join(DIR, 'training_summary.json'), 'w', encoding='utf-8') as f:
    json.dump({
        'best_config': {k: (float(v) if isinstance(v, (int, float, np.floating)) else v)
                        for k, v in final_cfg.items()},
        'cv_accuracy': float(best['cv_mean']),
        'train_metrics': mt,
        'training_time_sec': times,
        'final_loss': {k: float(v.loss_history_[-1]) for k, v in models.items()},
    }, f, ensure_ascii=False, indent=2)
print('[写出] _model.npz / training_summary.json')

print('\n训练完成。')
