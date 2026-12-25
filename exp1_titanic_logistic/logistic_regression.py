# -*- coding: utf-8 -*-
"""
logistic_regression.py —— 从零实现逻辑回归 + 三种梯度下降
==========================================================
对应评分点 ③：必须用课堂讲过的"逻辑回归"，且梯度下降要用
             BGD（批量）/ SGD（随机）/ mini-batch GD（小批量）三种实现，
             并把 loss 随时间下降的曲线画出来。

【本文件刻意不使用 sklearn】，全部用 NumPy 手写，原因有三：
  1. 作业要求"用课堂讲过的方法"，手写才能体现真的理解公式；
  2. 作业要求分别实现三种梯度下降，sklearn 的 solver 不给这种控制粒度；
  3. 作业要求画 loss 曲线，必须能拿到每一次迭代的损失值。

--------------------------------------------------------------------------
一、逻辑回归的数学原理（先讲清楚，代码只是公式的翻译）
--------------------------------------------------------------------------
1) 线性组合（logit / 对数几率）
       z = w·x + b = w1*x1 + w2*x2 + ... + wn*xn + b
   它输出的是任意实数，不能直接当概率用。

2) Sigmoid 激活，把 z 压到 (0,1) 区间当成概率
       σ(z) = 1 / (1 + e^(-z))
   为什么用 sigmoid 而不是别的？
     因为它正好是"伯努利分布"的规范链接函数，
     能把线性模型平滑地映射成概率，且导数极其简洁：σ'(z) = σ(z)(1-σ(z))。

3) 预测概率与决策
       p = P(y=1 | x) = σ(z)
       分类时取阈值 0.5：p >= 0.5 判为 1（等价于 z >= 0）

4) 损失函数：二元交叉熵（对数似然损失的负数）
       J(w,b) = -(1/m) * Σ [ y_i*log(p_i) + (1-y_i)*log(1-p_i) ]  + (λ/2m)*||w||²
   为什么不用平方误差(MSE)？
      若用 MSE + sigmoid，损失函数对 w 是非凸的，会有很多局部极小；
      而交叉熵 + sigmoid 是凸函数，梯度下降一定能走到全局最优。
      另外交叉熵对"自信且错误"的预测惩罚是无穷大，正是我们要的。

5) 梯度（本作业的关键公式）
       ∂J/∂w = (1/m) * Xᵀ (p - y) + (λ/m) * w
       ∂J/∂b = (1/m) * Σ (p_i - y_i)
   注意这个漂亮的形式：梯度就是"预测概率减真实标签"再加权求和，
   与线性回归的形式一模一样，区别只在于 p 是 sigmoid(线性组合)。

6) 三种梯度下降的区别 —— 全在"每次用多少样本算这个梯度"：
       BGD      : 每次用全部 m 个样本算梯度 → 方向最准，但每步最贵
       SGD      : 每次只用 1 个样本算梯度   → 每步极便宜，但方向抖动剧烈
       mini-batch: 每次用 b 个样本（如 32）→ 两者的折中，工业界默认选择
"""
from __future__ import annotations

from dataclasses import dataclass, field
import numpy as np


# ============================================================================
# 数值工具
# ============================================================================

def sigmoid(z: np.ndarray) -> np.ndarray:
    """数值稳定的 sigmoid。

    直接写 1/(1+exp(-z)) 在 z 很负时会溢出（exp(1000) = inf）。
    做法：按 z 的正负分支，用等价的数学变形避免大指数。
        z >= 0 : 1 / (1 + e^(-z))          —— e^(-z) ∈ (0,1]，不溢出
        z <  0 : e^z / (1 + e^z)           —— e^z    ∈ (0,1]，不溢出
    """
    z = np.asarray(z, dtype=np.float64)
    out = np.empty_like(z)
    pos = z >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-z[pos]))
    ez = np.exp(z[~pos])
    out[~pos] = ez / (1.0 + ez)
    return out


def binary_cross_entropy(y, p, w=None, l2=0.0) -> float:
    """计算带 L2 正则的二元交叉熵损失。"""
    y = np.asarray(y, dtype=np.float64).ravel()
    p = np.asarray(p, dtype=np.float64).ravel()
    eps = 1e-12
    p = np.clip(p, eps, 1.0 - eps)          # 防止 log(0) = -inf
    m = len(y)
    loss = -(np.sum(y * np.log(p) + (1 - y) * np.log(1 - p))) / m
    if l2 > 0.0 and w is not None:
        loss += (l2 / (2.0 * m)) * np.sum(w ** 2)
    return float(loss)


# ============================================================================
# 模型本体
# ============================================================================

@dataclass
class LogisticRegressionGD:
    """逻辑回归（手写梯度下降）。

    参数
    ----
    learning_rate : 学习率 η，控制每步走多远
    n_epochs      : 遍历整个训练集的次数（SGD/mini-batch 的"1 轮"= 过一遍全部样本）
    batch_size    : mini-batch 的大小
    l2            : L2 正则强度 λ（防止过拟合）
    mode          : 'bgd' | 'sgd' | 'minibatch'
    random_state  : 随机种子，保证结果可复现
    record_every  : 每隔多少次参数更新记录一次 loss
                    （SGD 一轮要更新 m 次，全记下来曲线会有几十万个点，
                      既慢又没必要，抽样记录让曲线依然平滑但不失真）
    lr_decay      : 学习率衰减系数 d，第 t 轮用 η_t = η0 / (1 + d·t)。
                    治 SGD 震荡的关键手段：前期步子大走得快，
                    后期步子自动收小，才能在最优解附近"安静下来"。
    average_last  : Polyak 参数平均。若设为 0.25，表示最终只取"最后 25% 轮次"
                    参数的滑动平均，而不是最后一个参数。
                    原理：SGD 的参数在最优点附近做随机游走，
                    把游走轨迹上的参数平均一下，噪声会互相抵消，
                    得到比任何单个迭代点都更接近最优的解。
    """
    learning_rate: float = 0.1
    n_epochs: int = 200
    batch_size: int = 32
    l2: float = 0.0
    mode: str = 'bgd'
    random_state: int = 42
    record_every: int = 1
    lr_decay: float = 0.01
    average_last: float = 0.0
    verbose: bool = False

    # 训练后填充的属性
    w: np.ndarray = field(default=None, repr=False)
    b: float = 0.0
    loss_history_: list = field(default_factory=list, repr=False)
    cost_history_: list = field(default_factory=list, repr=False)

    # ------------------------------------------------------------------ 预测
    def decision_function(self, X) -> np.ndarray:
        """返回线性得分 z = Xw + b（分类阈值等价于 z >= 0）。"""
        return np.asarray(X, dtype=np.float64) @ self.w + self.b

    def predict_proba(self, X) -> np.ndarray:
        """返回 P(y=1|x)。"""
        return sigmoid(self.decision_function(X))

    def predict(self, X, threshold: float = 0.5) -> np.ndarray:
        """按阈值输出 0/1 类别。"""
        return (self.predict_proba(X) >= threshold).astype(int)

    # ------------------------------------------------------------------ 梯度
    def _grad(self, Xb: np.ndarray, yb: np.ndarray):
        """在一个 batch 上计算梯度 (gw, gb) 和该 batch 的损失。

        这是三种梯度下降**共用**的核心，也是它们唯一的区别所在：
        传入的 Xb/yb 是全部样本 → BGD；是 1 个样本 → SGD；是 b 个 → mini-batch。
        """
        m = len(yb)
        p = sigmoid(Xb @ self.w + self.b)
        err = p - yb                                    # 预测减真值
        gw = (Xb.T @ err) / m
        gb = float(np.mean(err))
        if self.l2 > 0.0:
            gw = gw + (self.l2 / m) * self.w            # L2：只惩罚权重，不惩罚偏置
        loss = binary_cross_entropy(yb, p, self.w, self.l2)
        return gw, gb, loss

    # ------------------------------------------------------------------ 训练
    def fit(self, X, y):
        """按 mode 选择梯度下降方式训练。

        返回值：self（方便链式调用）
        副作用：把每次记录的损失写入 self.loss_history_，
                把累计"样本梯度计算量"写入 self.cost_history_。
                cost 这个量是为了公平比较三种方法——
                BGD 迭代 1 次 vs SGD 迭代 1 次，计算量差了 m 倍，
                只看"迭代次数"作横轴是不公平的，看"实际算过的样本数"才公平。
        """
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64).ravel()
        m, n = X.shape
        rng = np.random.default_rng(self.random_state)

        # ---- 参数初始化：全零即可 ----
        # 为什么逻辑回归可以初始化为 0，而神经网络不行？
        #   因为这里损失函数是凸的，从任何起点出发都能到同一个全局最优；
        #   而神经网络是非凸的，全零初始化会导致所有隐藏单元对称、无法学习。
        self.w = np.zeros(n, dtype=np.float64)
        self.b = 0.0
        self.loss_history_ = []
        self.cost_history_ = []
        cost = 0                                    # 累计样本梯度计算量

        # ---- 先记录"第 0 步"的初始损失 ----
        # 为什么必须补这一步？
        #   如果从第一次参数更新之后才开始记录，SGD/mini-batch 的第一条记录
        #   已经是"更新过一次"以后的值，而 BGD 的第一条是未更新的值。
        #   三条曲线起点不同，画在同一张图上就没法公平比较了。
        #   这里统一先在初始参数 (w=0, b=0) 上算一次全量损失作为共同起点。
        init_loss = binary_cross_entropy(
            y, sigmoid(X @ self.w + self.b), self.w, self.l2)
        self.loss_history_.append(init_loss)
        self.cost_history_.append(0)

        if self.mode == 'bgd':
            # ================= 批量梯度下降 BGD =================
            # 每次用【全部 m 个样本】计算梯度，然后更新一次参数。
            # 优点：梯度是真实梯度的无偏估计，方向最准，损失曲线最平滑、单调下降。
            # 缺点：每次更新都要扫一遍全量数据，样本量大时极其昂贵；
            #       而且因为太"准"，反而更容易停在鞍点/平坦区域附近。
            for epoch in range(self.n_epochs):
                gw, gb, loss = self._grad(X, y)
                self.w -= self.learning_rate * gw
                self.b -= self.learning_rate * gb
                cost += m                            # 这步消耗了 m 个样本的梯度
                if epoch % self.record_every == 0:
                    self.loss_history_.append(loss)
                    self.cost_history_.append(cost)
                if self.verbose and (epoch + 1) % 20 == 0:
                    print(f'    [BGD] epoch {epoch+1:4d}  loss={loss:.6f}')

        elif self.mode == 'sgd':
            # ================= 随机梯度下降 SGD =================
            # 每次只用【1 个样本】计算梯度并立刻更新。
            # 优点：单步极快，能快速下降；噪声反而有助于跳出较差的局部区域。
            # 缺点：单个样本的梯度是真实梯度的"高方差估计"，方向抖动剧烈，
            #       损失曲线很毛糙，且难以精确收敛到最优点（会在最优点附近震荡）。
            # 通常配合"学习率衰减"使用，本实现也提供了衰减。
            #
            # 关于"为什么 SGD 会抖得厉害"（量化解释）：
            #   单样本梯度的方差是 O(σ²)，而 BGD 是全量平均、方差为 O(σ²/m)。
            #   所以 SGD 每次更新的方向误差约是 BGD 的 √m 倍（这里 m=445，约 21 倍）。
            #   再加上 SGD 一轮要更新 m 次（BGD 只更新 1 次），
            #   等效步长被放大了 m 倍 —— 两相叠加，η 稍大就会来回横跳。
            #   治法有三：① 调小 η  ② 加学习率衰减  ③ 对参数做平均（见下）。
            avg_w = np.zeros(n)
            avg_b = 0.0
            n_avg = 0                       # Polyak 平均已累计的样本数
            avg_start = int(self.n_epochs * (1.0 - self.average_last))
            for epoch in range(self.n_epochs):
                order = rng.permutation(m)           # 每个 epoch 打乱顺序
                # 学习率衰减：lr_t = lr_0 / (1 + decay * t)
                # 为什么需要？前期步子大走得快，后期步子小才能收敛稳。
                lr = self.learning_rate / (1.0 + self.lr_decay * epoch)
                for k, i in enumerate(order):
                    xi = X[i:i + 1]
                    yi = y[i:i + 1]
                    gw, gb, loss = self._grad(xi, yi)
                    self.w -= lr * gw
                    self.b -= lr * gb
                    cost += 1
                    # Polyak 参数平均：只累计最后若干轮的参数（之前的还没收敛，平均进来反而拖后腿）
                    if self.average_last > 0 and epoch >= avg_start:
                        avg_w += self.w
                        avg_b += self.b
                        n_avg += 1
                    if k % self.record_every == 0:
                        # 为了让曲线有可比性，记录的是"当前参数在全训练集上的损失"。
                        # 如果记单个样本的损失，曲线会剧烈跳动，看不出下降趋势。
                        self.loss_history_.append(
                            binary_cross_entropy(y, sigmoid(X @ self.w + self.b), self.w, self.l2))
                        self.cost_history_.append(cost)
                if self.verbose and (epoch + 1) % 20 == 0:
                    print(f'    [SGD] epoch {epoch+1:4d}  loss={self.loss_history_[-1]:.6f}')
            if self.average_last > 0 and n_avg > 0:
                self.w = avg_w / n_avg
                self.b = avg_b / n_avg

        elif self.mode == 'minibatch':
            # ================= 小批量梯度下降 mini-batch GD =================
            # 每次用【b 个样本】（默认 32）计算梯度。
            # 这是深度学习的标准做法：
            #   · b 个样本的梯度方差约为 SGD 的 1/b，方向比 SGD 稳得多；
            #   · 又能利用矩阵运算的并行性，比 BGD 快得多；
            #   · 还能顺便引入少量噪声，帮助逃离尖锐的局部极小。
            bsz = self.batch_size
            for epoch in range(self.n_epochs):
                order = rng.permutation(m)
                Xs, ys = X[order], y[order]
                lr = self.learning_rate / (1.0 + self.lr_decay * epoch)
                for k in range(0, m, bsz):
                    Xb = Xs[k:k + bsz]
                    yb = ys[k:k + bsz]
                    gw, gb, loss = self._grad(Xb, yb)
                    self.w -= lr * gw
                    self.b -= lr * gb
                    cost += len(yb)
                    if (k // bsz) % self.record_every == 0:
                        self.loss_history_.append(
                            binary_cross_entropy(y, sigmoid(X @ self.w + self.b), self.w, self.l2))
                        self.cost_history_.append(cost)
                if self.verbose and (epoch + 1) % 20 == 0:
                    print(f'    [MB ] epoch {epoch+1:4d}  loss={self.loss_history_[-1]:.6f}')
        else:
            raise ValueError(f"mode 必须是 'bgd'/'sgd'/'minibatch'，收到 {self.mode!r}")

        return self


# ============================================================================
# 评价指标
# ============================================================================

def confusion_matrix(y_true, y_pred):
    """返回 (TN, FP, FN, TP)。"""
    y_true = np.asarray(y_true).ravel()
    y_pred = np.asarray(y_pred).ravel()
    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    tn = int(np.sum((y_true == 0) & (y_pred == 0)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))
    return tn, fp, fn, tp


def metrics(y_true, y_pred) -> dict:
    """准确率/精确率/召回率/F1。

    为什么要看这么多指标而不是只看准确率？
      泰坦尼克数据里"未存活"占多数(约 61.6%)。
      如果模型无脑全预测 0，准确率也有 61.6%，但这个模型毫无价值。
      所以要同时看精确率(预测为存活的人里真的活了多少)
      和召回率(真正存活的人里被找出来多少)。
    """
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred)
    acc = (tp + tn) / max(tp + tn + fp + fn, 1)
    prec = tp / max(tp + fp, 1)
    rec = tp / max(tp + fn, 1)
    f1 = 2 * prec * rec / max(prec + rec, 1e-12)
    return {'accuracy': acc, 'precision': prec, 'recall': rec, 'f1': f1,
            'TN': tn, 'FP': fp, 'FN': fn, 'TP': tp}


# ----------------------------------------------------------------------------
# AUC（ROC 曲线下面积）—— 手写实现，不依赖 sklearn
# ----------------------------------------------------------------------------

def roc_curve(y_true, y_score):
    """计算 ROC 曲线的 (FPR, TPR) 序列。

    ROC 曲线怎么来的：
      把样本按"预测为正类的概率"从高到低排序，然后从阈值=+∞ 开始
      逐步降低阈值。每降低一点就有更多样本被判为"正类"：
        · 新纳入的是真正例 -> TPR 上升（往上走，好事）
        · 新纳入的是真负例 -> FPR 上升（往右走，坏事）
      把这条轨迹画出来就是 ROC 曲线。

    返回的 FPR 已按升序排列，可直接用梯形法积分求 AUC。
    """
    y_true = np.asarray(y_true).ravel()
    y_score = np.asarray(y_score, dtype=float).ravel()
    P = int((y_true == 1).sum())          # 真实正例总数
    N = int((y_true == 0).sum())          # 真实负例总数
    if P == 0 or N == 0:
        raise ValueError('ROC 需要同时存在正例和负例')

    order = np.argsort(-y_score, kind='mergesort')   # 按分数降序
    yt = y_true[order]

    tp = np.cumsum(yt == 1)
    fp = np.cumsum(yt == 0)
    tpr = tp / P
    fpr = fp / N

    # 补上原点 (0,0)
    fpr = np.concatenate([[0.0], fpr])
    tpr = np.concatenate([[0.0], tpr])
    return fpr, tpr


def auc(y_true, y_score) -> float:
    """用**梯形法**对 ROC 曲线积分得到 AUC。

    为什么 AUC 比准确率更有说服力？
      准确率依赖一个具体阈值（前面就在 0.45/0.5/0.55 之间纠结过），
      而 AUC 把**所有可能的阈值**都考虑进去了，衡量的是模型的
      "排序能力"：随机抽一个真实存活者和一个真实遇难者，
      模型给存活者打出更高分数的概率 —— 这个概率**恰好等于 AUC**。

      经验判据：0.5=瞎猜；0.7~0.8 可接受；0.8~0.9 优秀；0.9+ 极好
      （泰坦尼克任务用这几个字段很难到 0.9）。

      另外 AUC 对类别不平衡不敏感：即使正负 1:9，全预测负类准确率有 90%，
      但 AUC 只有 0.5，能立刻暴露"模型其实没学到东西"。
    """
    fpr, tpr = roc_curve(y_true, y_score)
    # 梯形法：sum( (x_{i+1}-x_i) * (y_i + y_{i+1}) / 2 )
    return float(np.trapezoid(tpr, fpr))


# ============================================================================
# 交叉验证（手写，不依赖 sklearn）
# ============================================================================

def stratified_kfold(y, k=5, seed=42):
    """分层 K 折划分：保证每一折里正负样本比例与整体一致。

    为什么要"分层"？
      如果纯随机划分，某一折可能碰巧正样本特别少，
      验证结果会剧烈波动，选出来的超参数就不可靠。
    """
    y = np.asarray(y).ravel()
    rng = np.random.default_rng(seed)
    folds = [[] for _ in range(k)]
    for cls in np.unique(y):
        idx = np.where(y == cls)[0]
        rng.shuffle(idx)
        for j, i in enumerate(idx):
            folds[j % k].append(i)          # 轮流分配，比例自然均衡
    return [np.array(sorted(f)) for f in folds]


def cross_validate(model_factory, X, y, k=5, seed=42) -> dict:
    """返回 K 折平均准确率。model_factory 是一个"返回新模型"的函数。"""
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y).ravel()
    folds = stratified_kfold(y, k, seed)
    accs = []
    for i in range(k):
        va = folds[i]
        tr = np.concatenate([folds[j] for j in range(k) if j != i])
        model = model_factory().fit(X[tr], y[tr])
        accs.append(metrics(y[va], model.predict(X[va]))['accuracy'])
    return {'mean': float(np.mean(accs)), 'std': float(np.std(accs)), 'folds': accs}
