"""应用运行态：训练推进、故障注入、检查点提交/回滚、对照验证会话。

关键一致性约定
--------------
* 内存中的 ``step/w/ema_w`` 永远等于“最后一个成功提交的检查点”。
* 推进训练时先算出候选权重，只有检查点原子保存成功后才替换内存状态；
  保存失败（含模拟故障）直接丢弃候选，沿用上一步，下一次推进一步会按
  相同步号、相同确定性样本重放同一更新。
* 进程重启时从持久卷中步号最大的检查点恢复，因此从最后成功步继续。
* 发起对照验证（首查）时把当时已提交步的两套权重复制进验证会话并落盘
  快照；之后训练继续推进、检查点按“最近两个成功步”被清理，翻页始终
  使用首查锁定的原步权重。
"""

from __future__ import annotations

import threading
import uuid
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from .data import (
    EMA_DECAY,
    LEARNING_RATE,
    ORDER_SEED,
    build_dataset,
    dataset_overview,
)
from .model import (
    build_comparison,
    ema_update,
    mean_log_loss,
    sgd_update,
    weight_fingerprint,
)
from .store import CheckpointSaveError, CheckpointStore


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


@dataclass
class ValidationSession:
    vid: str
    pinned_step: int
    w: np.ndarray
    ema_w: np.ndarray
    page_size: int = 8
    created_at: str = field(default_factory=_now_iso)

    def comparison(self, dataset) -> Any:
        return build_comparison(self.w, self.ema_w, dataset.x_val, dataset.y_val)


class AppState:
    def __init__(self, data_dir: str | Path):
        self.data_dir = Path(data_dir)
        self.store = CheckpointStore(self.data_dir)
        self.dataset = build_dataset()
        self.lr = LEARNING_RATE
        self.ema_decay = EMA_DECAY
        self.order_seed = ORDER_SEED

        self.lock = threading.RLock()
        self.events: deque[dict[str, str]] = deque(maxlen=200)
        self.fault_armed = False

        # 已提交训练状态（与最新成功检查点一致）
        self.step = 0
        self.w = np.zeros(self.dataset.n_weights, dtype=float)
        self.ema_w = self.w.copy()
        self.history: list[dict[str, Any]] = []

        # vid -> ValidationSession（首查快照）
        self.sessions: dict[str, ValidationSession] = {}

        self._bootstrap()

    # ------------------------------------------------------------------ #
    # 启动恢复
    # ------------------------------------------------------------------ #
    def _log(self, kind: str, message: str) -> None:
        self.events.appendleft({"time": _now_iso(), "kind": kind, "message": message})

    def _bootstrap(self) -> None:
        latest = self.store.latest_checkpoint()
        if latest is None:
            # 全新持久卷：写入第 0 步基线检查点（两套权重均为零初始化）
            self.step = 0
            self.w = np.zeros(self.dataset.n_weights, dtype=float)
            self.ema_w = self.w.copy()
            metrics = self._evaluate_current()
            self.history = [
                {
                    "step": 0,
                    "loss": mean_log_loss(self.w, self.dataset.x_train, self.dataset.y_train),
                    "raw_val_acc": metrics["raw_accuracy"],
                    "ema_val_acc": metrics["ema_accuracy"],
                    "rescued": metrics["ema_rescued"],
                    "hurt": metrics["ema_hurt"],
                    "saved_at": _now_iso(),
                }
            ]
            self.store.save_checkpoint(
                step=0,
                w=self.w,
                ema_w=self.ema_w,
                lr=self.lr,
                ema_decay=self.ema_decay,
                order_seed=self.order_seed,
                history=self.history,
            )
            self._log(
                "bootstrap",
                f"持久卷无检查点，已初始化第 0 步基线并写入 {self.store.checkpoint_path(0).name}",
            )
        else:
            ck = self.store.load_checkpoint(latest)
            self.step = ck["step"]
            self.w = ck["w"]
            self.ema_w = ck["ema_w"]
            if ck["lr"] is not None:
                self.lr = ck["lr"]
            if ck["ema_decay"] is not None:
                self.ema_decay = ck["ema_decay"]
            if ck["order_seed"] is not None:
                self.order_seed = ck["order_seed"]
            self.history = ck["history"]
            removed = self.store.prune()
            self._log(
                "restart",
                f"重启恢复：从最后成功检查点 {latest['filename']} 继续，当前已提交步 #{self.step}"
                + (f"；启动裁剪清理 {removed}" if removed else ""),
            )

        # 恢复历史对照验证快照（进程重启后翻页仍可用原步权重）
        for snap in self.store.list_validation_snapshots():
            sess = ValidationSession(
                vid=snap["vid"],
                pinned_step=snap["pinned_step"],
                w=snap["w"],
                ema_w=snap["ema_w"],
                page_size=snap["page_size"],
                created_at=snap["created_at"],
            )
            self.sessions[sess.vid] = sess
        if self.sessions:
            self._log("bootstrap", f"已恢复 {len(self.sessions)} 个对照验证的锁定快照")

    # ------------------------------------------------------------------ #
    # 训练推进
    # ------------------------------------------------------------------ #
    def _evaluate_current(self) -> dict:
        return build_comparison(
            self.w, self.ema_w, self.dataset.x_val, self.dataset.y_val
        ).summary

    def set_fault_armed(self, armed: bool) -> dict:
        with self.lock:
            self.fault_armed = bool(armed)
            self._log(
                "fault",
                "已开启持续保存故障注入：之后每次推进的检查点保存都会失败"
                if armed
                else "已解除持续保存故障注入",
            )
            return {"fault_armed": self.fault_armed}

    def advance_step(self, inject_failure: bool = False) -> dict[str, Any]:
        """推进一个训练步并尝试提交检查点。

        返回结构化结果；保存失败时 ``committed_step`` 仍是旧步号，
        内存权重保持上一成功步状态。
        """
        with self.lock:
            attempted_step = self.step + 1
            x, y, train_idx = self.dataset.train_sample_at_step(attempted_step)

            # 先算候选权重（纯函数，不碰已提交状态）
            w_candidate = sgd_update(self.w, x, y, self.lr)
            ema_candidate = ema_update(self.ema_w, w_candidate, self.ema_decay)
            loss_candidate = mean_log_loss(
                w_candidate, self.dataset.x_train, self.dataset.y_train
            )
            cmp_candidate = build_comparison(
                w_candidate, ema_candidate, self.dataset.x_val, self.dataset.y_val
            )
            entry = {
                "step": attempted_step,
                "loss": round(loss_candidate, 6),
                "raw_val_acc": cmp_candidate.summary["raw_accuracy"],
                "ema_val_acc": cmp_candidate.summary["ema_accuracy"],
                "rescued": cmp_candidate.summary["ema_rescued"],
                "hurt": cmp_candidate.summary["ema_hurt"],
                "train_sample_id": f"T{train_idx:02d}",
                "saved_at": _now_iso(),
            }
            candidate_history = self.history + [entry]
            force_fail = bool(inject_failure) or self.fault_armed

            try:
                self.store.save_checkpoint(
                    step=attempted_step,
                    w=w_candidate,
                    ema_w=ema_candidate,
                    lr=self.lr,
                    ema_decay=self.ema_decay,
                    order_seed=self.order_seed,
                    history=candidate_history,
                    inject_failure=force_fail,
                )
            except CheckpointSaveError as exc:
                self._log(
                    "save_failed",
                    f"第 {attempted_step} 步（样本 {entry['train_sample_id']}）保存失败：{exc}；"
                    f"已沿用上一成功步 #{self.step}，候选更新已丢弃",
                )
                return {
                    "ok": False,
                    "save_ok": False,
                    "committed_step": self.step,
                    "attempted_step": attempted_step,
                    "train_sample_id": entry["train_sample_id"],
                    "error": str(exc),
                    "fault_armed": self.fault_armed,
                    "state": self.public_state_locked(),
                }

            # 保存成功 → 提交内存状态
            self.w = w_candidate
            self.ema_w = ema_candidate
            self.step = attempted_step
            self.history = candidate_history
            removed = self.store.prune()
            self._log(
                "step",
                f"第 {attempted_step} 步训练完成（样本 {entry['train_sample_id']}，"
                f"loss={entry['loss']:.4f}）并已保存检查点；"
                f"当前保留最近两个成功步"
                + (f"，清理旧检查点 {removed}" if removed else ""),
            )
            return {
                "ok": True,
                "save_ok": True,
                "committed_step": self.step,
                "attempted_step": attempted_step,
                "train_sample_id": entry["train_sample_id"],
                "loss": entry["loss"],
                "validation": cmp_candidate.summary,
                "pruned_steps": removed,
                "fault_armed": self.fault_armed,
                "state": self.public_state_locked(),
            }

    # ------------------------------------------------------------------ #
    # 对照验证（首查锁定）
    # ------------------------------------------------------------------ #
    def start_validation(self, page_size: int = 8) -> dict[str, Any]:
        with self.lock:
            page_size = int(page_size) if page_size else 8
            page_size = max(1, min(page_size, 48))
            vid = uuid.uuid4().hex[:12]
            sess = ValidationSession(
                vid=vid,
                pinned_step=self.step,
                w=self.w.copy(),
                ema_w=self.ema_w.copy(),
                page_size=page_size,
            )
            self.sessions[vid] = sess
            self.store.save_validation_snapshot(
                vid=vid,
                pinned_step=sess.pinned_step,
                w=sess.w,
                ema_w=sess.ema_w,
                page_size=page_size,
                created_at=sess.created_at,
            )
            self._log(
                "validate",
                f"发起对照验证 {vid}：首查锁定已提交步 #{sess.pinned_step} 的两套权重快照"
                f"（验证样本 {self.dataset.x_val.shape[0]} 条）",
            )
            comparison = sess.comparison(self.dataset)
            first_page = comparison.page(1, page_size, "all")
            return {
                "ok": True,
                "vid": vid,
                "pinned_step": sess.pinned_step,
                "page_size": page_size,
                "created_at": sess.created_at,
                "first_page": first_page,
            }

    def get_validation_page(
        self, vid: str, page: int = 1, page_size: int | None = None, category: str = "all"
    ) -> dict[str, Any]:
        with self.lock:
            sess = self.sessions.get(vid)
            if sess is None:
                # 可能快照文件仍在但注册表缺失（理论上启动已恢复，这里兜底）
                snap = self.store.load_validation_snapshot(vid)
                if snap is None:
                    return {"ok": False, "error": f"对照验证会话 {vid} 不存在或快照已丢失"}
                sess = ValidationSession(
                    vid=snap["vid"],
                    pinned_step=snap["pinned_step"],
                    w=snap["w"],
                    ema_w=snap["ema_w"],
                    page_size=snap["page_size"],
                    created_at=snap["created_at"],
                )
                self.sessions[vid] = sess
            ps = int(page_size) if page_size else sess.page_size
            ps = max(1, min(ps, 48))
            try:
                page_data = sess.comparison(self.dataset).page(int(page), ps, category)
            except ValueError as exc:
                return {"ok": False, "error": str(exc)}
            page_data.update(
                {
                    "ok": True,
                    "vid": vid,
                    "pinned_step": sess.pinned_step,
                    "created_at": sess.created_at,
                    "weights_fingerprint": weight_fingerprint(sess.w, sess.ema_w),
                }
            )
            return page_data

    # ------------------------------------------------------------------ #
    # 对外状态
    # ------------------------------------------------------------------ #
    def public_state_locked(self) -> dict[str, Any]:
        summary = self._evaluate_current()
        return {
            "step": self.step,
            "lr": self.lr,
            "ema_decay": self.ema_decay,
            "order_seed": self.order_seed,
            "data_dir": str(self.data_dir),
            "fault_armed": self.fault_armed,
            "weights": {
                "w": [round(float(v), 8) for v in self.w],
                "ema_w": [round(float(v), 8) for v in self.ema_w],
                "fingerprint": weight_fingerprint(self.w, self.ema_w),
            },
            "validation_summary": summary,
            "checkpoints": self.store.list_checkpoints(),
            "checkpoint_keep": 2,
            "history": self.history[-40:],
            "events": list(self.events)[:30],
            "validation_sessions": [
                {
                    "vid": vid,
                    "pinned_step": s.pinned_step,
                    "page_size": s.page_size,
                    "created_at": s.created_at,
                }
                for vid, s in list(self.sessions.items())[-10:]
            ],
            "dataset": {
                "n_train": self.dataset.x_train.shape[0],
                "n_val": self.dataset.x_val.shape[0],
                "n_features": self.dataset.x_train.shape[1] - 1,
            },
        }

    def public_state(self) -> dict[str, Any]:
        with self.lock:
            return self.public_state_locked()

    def dataset_overview(self) -> dict[str, Any]:
        return dataset_overview(self.dataset)
