"""内置带标签样本：缺陷分类试跑数据集（确定性合成数据）。

场景：生产线缺陷分类。每条样本是 3 个已经标准化的检测信号：
  - x1 几何偏差信号（尺寸/形位偏差，标准化值，约 [-1.5, 1.5]）
  - x2 表面粗糙度信号（标准化值）
  - x3 缺陷密度信号（标准化值）
模型输入在末尾追加常数偏置列 1，因此线性分类器权重长度为 4。

数据由固定种子的 NumPy 随机数生成器一次性产生，训练样本顺序由另一个
固定种子的排列决定，保证：
  1. 任何人、任何机器、任何重启后拿到的样本与步号序列完全一致；
  2. 检查点只存步号与权重，恢复后按步号即可复现同一条 SGD 更新。

默认超参（LR / EMA_DECAY）与数据经过数值实验挑选：推进到第 9 个训练步
时，原始权重会把 4 个“合格”边界样本误判为“缺陷”，而 EMA 平滑权重
全部判对（见 scripts/selftest.py 的断言）。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# --- 确定性配置 -----------------------------------------------------------
DATA_SEED = 25          # 样本生成种子（选中配置：第 9 步有干净的 EMA 纠正案例）
ORDER_SEED = 12345      # 单样本 SGD 的样本遍历顺序种子
N_TRAIN = 40
N_VAL = 24
N_FEATURES = 3

LEARNING_RATE = 0.30    # 单样本 SGD 学习率
EMA_DECAY = 0.80        # 指数滑动平均系数：ema = decay*ema + (1-decay)*w_new

# 生成标签时使用的“真实”线性边界（仅用于造数据，分类器并不知道它）
TRUE_WEIGHTS = np.array([1.6, -1.2, 0.8, -0.3], dtype=float)
LABEL_NOISE_STD = 0.35

FEATURE_NAMES = ["几何偏差信号", "表面粗糙度信号", "缺陷密度信号"]
FEATURE_SHORT = ["x1 几何偏差", "x2 粗糙度", "x3 缺陷密度"]
LABEL_NAMES = {0: "合格", 1: "缺陷"}
LABEL_CLASS = {0: "ok", 1: "defect"}


@dataclass(frozen=True)
class Dataset:
    x_train: np.ndarray   # shape (N_TRAIN, 4)，末列偏置 1
    y_train: np.ndarray    # shape (N_TRAIN,)，0/1
    x_val: np.ndarray      # shape (N_VAL, 4)
    y_val: np.ndarray      # shape (N_VAL,)
    order: np.ndarray      # 训练样本的确定性遍历排列（长度 N_TRAIN）

    @property
    def n_weights(self) -> int:
        return self.x_train.shape[1]

    def train_sample_at_step(self, step: int) -> tuple[np.ndarray, int, int]:
        """返回第 ``step`` 个训练步（从 1 开始）使用的 (特征, 标签, 训练样本序号)。

        顺序在一个 epoch 内按固定排列走，走完后循环，因此失败重试同一
        步号会得到完全相同的更新。
        """
        if step < 1:
            raise ValueError(f"训练步号从 1 开始，收到 {step!r}")
        train_idx = int(self.order[(step - 1) % len(self.order)])
        return self.x_train[train_idx], int(self.y_train[train_idx]), train_idx

    def feature_rows(self, x_aug: np.ndarray) -> list[list[float]]:
        """去掉偏置列，返回可展示的 3 个原始信号值。"""
        return [[round(float(v), 3) for v in row[:N_FEATURES]] for row in x_aug]


def _generate_split(rng: np.random.Generator, n: int) -> tuple[np.ndarray, np.ndarray]:
    x = rng.uniform(-1.5, 1.5, size=(n, N_FEATURES))
    x_aug = np.column_stack([x, np.ones(n, dtype=float)])
    logits = x_aug @ TRUE_WEIGHTS
    noisy = logits + rng.normal(0.0, LABEL_NOISE_STD, size=n)
    y = (noisy > 0.0).astype(np.int64)
    return x_aug, y


def build_dataset() -> Dataset:
    """构造内置数据集（每次调用结果相同）。"""
    rng = np.random.default_rng(DATA_SEED)
    x_train, y_train = _generate_split(rng, N_TRAIN)
    x_val, y_val = _generate_split(rng, N_VAL)
    order = np.random.default_rng(ORDER_SEED).permutation(N_TRAIN)
    return Dataset(
        x_train=x_train,
        y_train=y_train,
        x_val=x_val,
        y_val=y_val,
        order=order.astype(np.int64),
    )


def dataset_overview(ds: Dataset) -> dict:
    """供网页 / API 展示的数据集元信息与样本预览。"""
    train_rows = [
        {
            "id": f"T{i:02d}",
            "features": [round(float(v), 3) for v in ds.x_train[i, :N_FEATURES]],
            "label": int(ds.y_train[i]),
            "label_name": LABEL_NAMES[int(ds.y_train[i])],
        }
        for i in range(N_TRAIN)
    ]
    val_rows = [
        {
            "id": f"V{i:02d}",
            "features": [round(float(v), 3) for v in ds.x_val[i, :N_FEATURES]],
            "label": int(ds.y_val[i]),
            "label_name": LABEL_NAMES[int(ds.y_val[i])],
        }
        for i in range(N_VAL)
    ]
    return {
        "scenario": "生产线缺陷分类试跑数据（确定性合成）",
        "feature_names": FEATURE_NAMES,
        "feature_short": FEATURE_SHORT,
        "label_names": LABEL_NAMES,
        "data_seed": DATA_SEED,
        "order_seed": ORDER_SEED,
        "n_train": N_TRAIN,
        "n_val": N_VAL,
        "lr": LEARNING_RATE,
        "ema_decay": EMA_DECAY,
        "train_label_counts": {
            LABEL_NAMES[0]: int((ds.y_train == 0).sum()),
            LABEL_NAMES[1]: int((ds.y_train == 1).sum()),
        },
        "val_label_counts": {
            LABEL_NAMES[0]: int((ds.y_val == 0).sum()),
            LABEL_NAMES[1]: int((ds.y_val == 1).sum()),
        },
        "train_samples": train_rows,
        "val_samples": val_rows,
        "order_preview": [int(i) for i in ds.order[:12]],
    }
