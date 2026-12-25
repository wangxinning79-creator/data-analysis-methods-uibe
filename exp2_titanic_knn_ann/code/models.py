"""两个模型的手写实现：KNN（惰性学习）与 MLP（numpy 前向/反向传播）。

不调用 sklearn，只依赖 numpy，方便在报告附录中完整给出并逐行解释。
"""
from __future__ import annotations

import numpy as np


# ---------------------------------------------------------------------------
# KNN
# ---------------------------------------------------------------------------
class KNNClassifier:
    """暴力搜索 KNN：欧氏距离 -> 取前 k 近邻 -> 多数投票。

    参数
    ----
    k : 近邻个数（本实验只取 3/5/7/11，全为奇数，避免二分类平票）
    """

    def __init__(self, k: int = 5):
        if k < 1:
            raise ValueError("k 必须 >= 1")
        self.k = int(k)

    def fit(self, X: np.ndarray, y: np.ndarray) -> "KNNClassifier":
        # KNN 没有显式训练过程，只是把训练样本存起来（惰性学习）
        self.X_ = np.ascontiguousarray(X, dtype=np.float64)
        self.y_ = np.asarray(y, dtype=np.int64)
        self.n_features_in_ = self.X_.shape[1]
        return self

    def _sq_dist(self, A: np.ndarray) -> np.ndarray:
        """返回 A 中每行到所有训练样本的平方欧氏距离，形状 (n_query, n_train)。"""
        B = self.X_
        d2 = (A * A).sum(axis=1)[:, None] + (B * B).sum(axis=1)[None, :] - 2.0 * (A @ B.T)
        return np.maximum(d2, 0.0)  # 浮点误差可能产生 -1e-12，截断到 0

    def _neighbor_votes(self, d2: np.ndarray) -> np.ndarray:
        """由距离矩阵得到每个查询样本的"正类邻居票数"。"""
        k = self.k
        idx = np.argpartition(d2, kth=k - 1, axis=1)[:, :k]
        labels = self.y_[idx]                      # (n, k)
        return (labels == 1).sum(axis=1)

    def predict(self, X: np.ndarray) -> np.ndarray:
        votes = self._neighbor_votes(self._sq_dist(np.asarray(X, dtype=np.float64)))
        # 多数投票；k 为奇数时二分类不会平票
        return (votes * 2 > self.k).astype(np.int64)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """正类得票比例，可当作"概率"用于排序（AUC 等）。"""
        return self._neighbor_votes(self._sq_dist(np.asarray(X, dtype=np.float64))) / float(self.k)


# ---------------------------------------------------------------------------
# MLP
# ---------------------------------------------------------------------------
def sigmoid(z: np.ndarray) -> np.ndarray:
    """数值稳定版 sigmoid，避免 exp 溢出。"""
    z = np.clip(z, -500.0, 500.0)
    return 1.0 / (1.0 + np.exp(-z))


def relu(z: np.ndarray) -> np.ndarray:
    return np.maximum(z, 0.0)


def bce_loss(y: np.ndarray, p: np.ndarray, eps: float = 1e-12) -> float:
    """二分类平均交叉熵。"""
    p = np.clip(p, eps, 1.0 - eps)
    return float(-np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)))


class MLP:
    """全连接网络：输入 -> [hidden...] -> 1，输出层 Sigmoid + 交叉熵。

    参数
    ----
    hidden : 各隐层神经元数，本实验 (16, 8)
    acts   : 各隐层激活，'relu' 或 'sigmoid'，本实验 ('relu', 'sigmoid')
    seed   : 初始化随机种子；四组学习率共用同一个种子，保证起点完全相同
    """

    def __init__(self, n_in: int, hidden=(16, 8), acts=("relu", "sigmoid"), seed: int = 42):
        self.sizes = [n_in, *hidden, 1]
        self.acts = list(acts) + ["sigmoid"]
        rng = np.random.default_rng(seed)
        self.W, self.b = [], []
        for i, (fan_in, fan_out) in enumerate(zip(self.sizes[:-1], self.sizes[1:])):
            # He 初始化配 ReLU，Xavier 初始化配 Sigmoid
            scale = np.sqrt(2.0 / fan_in) if self.acts[i] == "relu" else np.sqrt(1.0 / fan_in)
            self.W.append(rng.normal(0.0, scale, size=(fan_in, fan_out)))
            self.b.append(np.zeros(fan_out, dtype=np.float64))

    # ---- 前向传播 ----
    def forward(self, X: np.ndarray, cache: bool = False):
        a = X
        cache_list = []
        for i, (W, b) in enumerate(zip(self.W, self.b)):
            z = a @ W + b
            if cache:
                cache_list.append((a, z))
            a = sigmoid(z) if self.acts[i] == "sigmoid" else relu(z)
        return (a.ravel(), cache_list) if cache else a.ravel()

    # ---- 反向传播 ----
    def backward(self, cache, y: np.ndarray, p: np.ndarray):
        n = len(y)
        grads_W = [None] * len(self.W)
        grads_b = [None] * len(self.b)

        # 输出层 Sigmoid + BCE 的梯度刚好是 (p - y)/n
        delta = ((p - y) / n)[:, None]
        for i in reversed(range(len(self.W))):
            a_prev, z = cache[i]
            grads_W[i] = a_prev.T @ delta
            grads_b[i] = delta.sum(axis=0)
            if i > 0:
                delta = delta @ self.W[i].T
                z_prev = cache[i - 1][1]
                # 上一层激活函数的导数：ReLU 用 (z>0)，Sigmoid 用 a(1-a)
                if self.acts[i - 1] == "relu":
                    delta = delta * (z_prev > 0)
                else:
                    s = sigmoid(z_prev)
                    delta = delta * s * (1.0 - s)
        return grads_W, grads_b

    def fit(self, X, y, epochs: int = 2000, lr: float = 0.01, X_test=None, y_test=None,
            verbose: bool = False):
        """全批量梯度下降。返回每个 epoch 的 loss / 测试准确率历史。"""
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        hist = {"epoch": [], "train_loss": [], "test_loss": [], "test_acc": []}
        for ep in range(1, epochs + 1):
            p, cache = self.forward(X, cache=True)
            loss = bce_loss(y, p)
            gW, gb = self.backward(cache, y, p)
            for i in range(len(self.W)):
                self.W[i] -= lr * gW[i]
                self.b[i] -= lr * gb[i]

            if X_test is not None:
                p_te = self.forward(X_test)
                hist["epoch"].append(ep)
                hist["train_loss"].append(loss)
                hist["test_loss"].append(bce_loss(y_test, p_te))
                hist["test_acc"].append(float(((p_te >= 0.5).astype(int) == y_test).mean()))
            else:
                hist["epoch"].append(ep)
                hist["train_loss"].append(loss)
                hist["test_loss"].append(float("nan"))
                hist["test_acc"].append(float("nan"))
            if verbose and (ep % 200 == 0 or ep == 1):
                acc = hist["test_acc"][-1] if X_test is not None else float("nan")
                print(f"  epoch {ep:4d}  loss={loss:.4f}  test_acc={acc:.4f}")
        return hist

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return self.forward(np.asarray(X, dtype=np.float64), cache=False)

    def predict(self, X: np.ndarray) -> np.ndarray:
        return (self.predict_proba(X) >= 0.5).astype(np.int64)

    def n_params(self) -> int:
        return int(sum(w.size for w in self.W) + sum(b.size for b in self.b))


def gradient_check(model: MLP, X: np.ndarray, y: np.ndarray, n_check: int = 5,
                   eps: float = 1e-5, seed: int = 0) -> dict:
    """数值梯度校验：把解析梯度与中心差分比较，验证反向传播写对了。"""
    rng = np.random.default_rng(seed)
    p, cache = model.forward(X, cache=True)
    gW, gb = model.backward(cache, y, p)

    def total_loss() -> float:
        return bce_loss(y, model.forward(X))

    rel_errors = []
    for _ in range(n_check):
        layer = int(rng.integers(0, len(model.W)))
        i = int(rng.integers(0, model.W[layer].shape[0]))
        j = int(rng.integers(0, model.W[layer].shape[1]))
        orig = model.W[layer][i, j]

        model.W[layer][i, j] = orig + eps
        lp = total_loss()
        model.W[layer][i, j] = orig - eps
        lm = total_loss()
        model.W[layer][i, j] = orig

        num = (lp - lm) / (2.0 * eps)
        ana = gW[layer][i, j]
        rel_errors.append(abs(num - ana) / max(1e-12, abs(num) + abs(ana)))

    return {"max_rel_error": float(max(rel_errors)),
            "mean_rel_error": float(np.mean(rel_errors))}
