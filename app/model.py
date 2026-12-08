"""线性分类器（NumPy 逻辑回归）、单步 SGD 与 EMA 权重、双权重对照评估。

所有函数都是纯函数 / 不修改输入数组，便于检查点提交前先算候选权重、
保存失败时整体回滚到上一成功步。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .data import LABEL_NAMES

SIGMOID_CLIP = 40.0

# 对照结论类别
CAT_BOTH_OK = "both_correct"      # 两套预测都与标签一致
CAT_EMA_RESCUED = "ema_rescued"   # 原始权重错、EMA 权重对（平滑纠正）
CAT_EMA_HURT = "ema_hurt"         # 原始权重对、EMA 权重错（平滑滞后/误伤）
CAT_BOTH_WRONG = "both_wrong"     # 两套都错

CATEGORY_LABELS = {
    CAT_BOTH_OK: "两套均正确",
    CAT_EMA_RESCUED: "EMA 纠正",
    CAT_EMA_HURT: "EMA 滞后误伤",
    CAT_BOTH_WRONG: "两套均错误",
}


def sigmoid(z: np.ndarray | float) -> np.ndarray | float:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -SIGMOID_CLIP, SIGMOID_CLIP)))


def scores(weights: np.ndarray, x: np.ndarray) -> np.ndarray:
    """线性得分 z = w·x（x 已含偏置列）。"""
    return x @ weights


def predict_labels(weights: np.ndarray, x: np.ndarray) -> np.ndarray:
    """按 z >= 0 判为缺陷（1），否则合格（0）。"""
    return (scores(weights, x) >= 0.0).astype(np.int64)


def predict_proba(weights: np.ndarray, x: np.ndarray) -> np.ndarray:
    return sigmoid(scores(weights, x))


def sgd_update(
    w: np.ndarray,
    x: np.ndarray,
    y: int,
    lr: float,
) -> np.ndarray:
    """单个样本上的逻辑回归梯度上升一步：w <- w + lr*(y - sigmoid(w·x))*x。

    返回新数组，不修改 ``w``。
    """
    p = float(sigmoid(float(w @ x)))
    grad = (float(y) - p) * x
    return w + lr * grad


def ema_update(ema_w: np.ndarray, new_w: np.ndarray, decay: float) -> np.ndarray:
    """指数滑动平均：ema <- decay*ema + (1-decay)*new_w。返回新数组。"""
    return decay * ema_w + (1.0 - decay) * new_w


def mean_log_loss(weights: np.ndarray, x: np.ndarray, y: np.ndarray) -> float:
    p = np.clip(predict_proba(weights, x), 1e-12, 1.0 - 1e-12)
    return float(-np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)))


def _prediction_block(weights: np.ndarray, x_row: np.ndarray, y: int) -> dict:
    z = float(weights @ x_row)
    prob = float(sigmoid(z))
    pred = int(z >= 0.0)
    return {
        "score": round(z, 6),
        "probability_defect": round(prob, 6),
        "pred": pred,
        "pred_name": LABEL_NAMES[pred],
        "correct": bool(pred == y),
    }


def compare_sample(
    index: int,
    x_row: np.ndarray,
    y: int,
    raw_w: np.ndarray,
    ema_w: np.ndarray,
    feature_values: list[float],
) -> dict:
    raw = _prediction_block(raw_w, x_row, y)
    ema = _prediction_block(ema_w, x_row, y)
    if not raw["correct"] and ema["correct"]:
        category = CAT_EMA_RESCUED
    elif raw["correct"] and not ema["correct"]:
        category = CAT_EMA_HURT
    elif raw["correct"] and ema["correct"]:
        category = CAT_BOTH_OK
    else:
        category = CAT_BOTH_WRONG
    return {
        "index": index,
        "sample_id": f"V{index:02d}",
        "features": feature_values,
        "label": int(y),
        "label_name": LABEL_NAMES[int(y)],
        "raw": raw,
        "ema": ema,
        "category": category,
        "category_name": CATEGORY_LABELS[category],
        "predictions_differ": bool(raw["pred"] != ema["pred"]),
    }


@dataclass
class Comparison:
    records: list[dict]
    summary: dict

    def page(self, page: int, page_size: int, category: str = "all") -> dict:
        if category == "all":
            filtered = self.records
        elif category in CATEGORY_LABELS:
            filtered = [r for r in self.records if r["category"] == category]
        elif category == "disagree":
            filtered = [r for r in self.records if r["predictions_differ"]]
        else:
            raise ValueError(f"未知筛选类别: {category!r}")

        total = len(filtered)
        total_pages = max(1, (total + page_size - 1) // page_size)
        page = max(1, min(page, total_pages))
        start = (page - 1) * page_size
        items = filtered[start : start + page_size]
        return {
            "page": page,
            "page_size": page_size,
            "total_samples": len(self.records),
            "filtered_total": total,
            "total_pages": total_pages,
            "filter": category,
            "items": items,
            "summary": self.summary,
        }


def build_comparison(
    raw_w: np.ndarray,
    ema_w: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    feature_matrix: np.ndarray | None = None,
) -> Comparison:
    """对整套验证样本生成双权重对照记录与汇总计数。"""
    if feature_matrix is None:
        feature_matrix = x_val[:, :3]
    records = [
        compare_sample(
            j,
            x_val[j],
            int(y_val[j]),
            raw_w,
            ema_w,
            [round(float(v), 3) for v in feature_matrix[j]],
        )
        for j in range(len(y_val))
    ]
    raw_correct = sum(1 for r in records if r["raw"]["correct"])
    ema_correct = sum(1 for r in records if r["ema"]["correct"])
    summary = {
        "n_val": len(records),
        "raw_correct": raw_correct,
        "ema_correct": ema_correct,
        "raw_accuracy": round(raw_correct / len(records), 4),
        "ema_accuracy": round(ema_correct / len(records), 4),
        "ema_rescued": sum(1 for r in records if r["category"] == CAT_EMA_RESCUED),
        "ema_hurt": sum(1 for r in records if r["category"] == CAT_EMA_HURT),
        "both_correct": sum(1 for r in records if r["category"] == CAT_BOTH_OK),
        "both_wrong": sum(1 for r in records if r["category"] == CAT_BOTH_WRONG),
        "predictions_differ": sum(1 for r in records if r["predictions_differ"]),
        "rescued_ids": [r["index"] for r in records if r["category"] == CAT_EMA_RESCUED],
        "hurt_ids": [r["index"] for r in records if r["category"] == CAT_EMA_HURT],
    }
    return Comparison(records=records, summary=summary)


def weight_fingerprint(w: np.ndarray, ema_w: np.ndarray) -> list[float]:
    """便于重启前后核对权重是否一致的紧凑指纹（完整数组也会通过 API 暴露）。"""
    return [round(float(v), 10) for v in np.concatenate([w, ema_w])]
