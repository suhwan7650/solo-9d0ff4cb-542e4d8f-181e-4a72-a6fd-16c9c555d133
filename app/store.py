"""持久卷上的检查点与对照验证快照存储。

目录布局（``DATA_DIR``，Docker 中为挂载的持久卷 /data）::

    $DATA_DIR/
      checkpoints/
        ckpt-step-000000.npz   # 同时含 step、当前权重 w、EMA 权重 ema_w、训练历史
        ckpt-step-000003.npz
        ckpt-step-000004.npz   # 只保留最近两个“成功步”
      validations/
        <vid>.npz              # 首查时锁定的双权重快照，翻页永远读它

检查点写入采用“临时文件 + os.replace 原子替换”；保存失败（含故障注入）
不会产生新的正式检查点，并清理临时文件。裁剪只匹配 ``ckpt-step-*.npz``，
绝不触碰 validations/ 下的分页快照。
"""

from __future__ import annotations

import os
import re
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

CHECKPOINT_PREFIX = "ckpt-step-"
CHECKPOINT_SUFFIX = ".npz"
CHECKPOINT_PATTERN = re.compile(rf"^{CHECKPOINT_PREFIX}(\d+){re.escape(CHECKPOINT_SUFFIX)}$")
KEEP_LATEST = 2


class CheckpointSaveError(RuntimeError):
    """检查点保存失败（真实 IO 错误或模拟故障注入）。"""


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class CheckpointStore:
    def __init__(self, data_dir: str | Path):
        self.data_dir = Path(data_dir)
        self.ckpt_dir = self.data_dir / "checkpoints"
        self.val_dir = self.data_dir / "validations"
        self.ckpt_dir.mkdir(parents=True, exist_ok=True)
        self.val_dir.mkdir(parents=True, exist_ok=True)
        self._file_lock = threading.RLock()
        self.cleanup_temp_files()

    # ------------------------------------------------------------------ #
    # 检查点
    # ------------------------------------------------------------------ #
    def checkpoint_path(self, step: int) -> Path:
        return self.ckpt_dir / f"{CHECKPOINT_PREFIX}{step:06d}{CHECKPOINT_SUFFIX}"

    def list_checkpoints(self) -> list[dict[str, Any]]:
        with self._file_lock:
            items: list[dict[str, Any]] = []
            for path in self.ckpt_dir.glob(f"{CHECKPOINT_PREFIX}*{CHECKPOINT_SUFFIX}"):
                match = CHECKPOINT_PATTERN.match(path.name)
                if not match:
                    continue
                stat = path.stat()
                items.append(
                    {
                        "step": int(match.group(1)),
                        "filename": path.name,
                        "size_bytes": stat.st_size,
                        "mtime_utc": datetime.fromtimestamp(
                            stat.st_mtime, tz=timezone.utc
                        ).isoformat(timespec="seconds"),
                    }
                )
            items.sort(key=lambda c: c["step"])
            return items

    def latest_checkpoint(self) -> dict[str, Any] | None:
        items = self.list_checkpoints()
        return items[-1] if items else None

    def save_checkpoint(
        self,
        *,
        step: int,
        w: np.ndarray,
        ema_w: np.ndarray,
        lr: float,
        ema_decay: float,
        order_seed: int,
        history: list[dict[str, Any]],
        inject_failure: bool = False,
    ) -> Path:
        """原子保存一个成功步的检查点，随后裁剪到最近 KEEP_LATEST 个。

        ``inject_failure=True`` 时模拟持久卷写入失败：临时文件写完后在
        提交前抛 :class:`CheckpointSaveError`，正式检查点不会出现。
        """
        final_path = self.checkpoint_path(step)
        tmp_path = self.ckpt_dir / f".tmp-{os.getpid()}-{uuid.uuid4().hex[:10]}.npz"
        with self._file_lock:
            try:
                np.savez(
                    tmp_path,
                    step=np.int64(step),
                    w=np.asarray(w, dtype=float),
                    ema_w=np.asarray(ema_w, dtype=float),
                    lr=np.float64(lr),
                    ema_decay=np.float64(ema_decay),
                    order_seed=np.int64(order_seed),
                    hist_step=np.asarray([h["step"] for h in history], dtype=np.int64),
                    hist_loss=np.asarray([h["loss"] for h in history], dtype=np.float64),
                    hist_raw_acc=np.asarray([h.get("raw_val_acc", 0.0) for h in history], dtype=np.float64),
                    hist_ema_acc=np.asarray([h.get("ema_val_acc", 0.0) for h in history], dtype=np.float64),
                    saved_at=np.array(_now_iso()),
                )
                if inject_failure:
                    raise CheckpointSaveError(
                        "模拟保存失败：持久卷写入被注入故障（EIO），本步权重未提交"
                    )
                os.replace(tmp_path, final_path)
                try:
                    with open(final_path, "rb") as fh:  # 落盘确认
                        fh.read(16)
                except OSError as exc:
                    raise CheckpointSaveError(f"检查点落盘校验失败: {exc}") from exc
            except CheckpointSaveError:
                self._unlink_quiet(tmp_path)
                raise
            except OSError as exc:
                self._unlink_quiet(tmp_path)
                raise CheckpointSaveError(f"检查点写入失败: {exc}") from exc
            else:
                self.prune()
                return final_path

    def load_checkpoint(self, meta: dict[str, Any] | str | Path) -> dict[str, Any]:
        if isinstance(meta, dict):
            path = self.ckpt_dir / meta["filename"]
            expected_step = int(meta["step"])
        else:
            path = Path(meta)
            match = CHECKPOINT_PATTERN.match(path.name)
            expected_step = int(match.group(1)) if match else None
        with np.load(path) as data:
            step = int(data["step"])
            if expected_step is not None and step != expected_step:
                raise CheckpointSaveError(
                    f"检查点 {path.name} 内容步号 {step} 与文件名步号 {expected_step} 不一致"
                )
            hist_steps = [int(v) for v in data["hist_step"]]
            hist_loss = [float(v) for v in data["hist_loss"]]
            hist_raw = [float(v) for v in data["hist_raw_acc"]] if "hist_raw_acc" in data else []
            hist_ema = [float(v) for v in data["hist_ema_acc"]] if "hist_ema_acc" in data else []
            history = [
                {
                    "step": s,
                    "loss": l,
                    "raw_val_acc": hist_raw[i] if i < len(hist_raw) else None,
                    "ema_val_acc": hist_ema[i] if i < len(hist_ema) else None,
                }
                for i, (s, l) in enumerate(zip(hist_steps, hist_loss))
            ]
            return {
                "step": step,
                "w": data["w"].astype(float).copy(),
                "ema_w": data["ema_w"].astype(float).copy(),
                "lr": float(data["lr"]) if "lr" in data else None,
                "ema_decay": float(data["ema_decay"]) if "ema_decay" in data else None,
                "order_seed": int(data["order_seed"]) if "order_seed" in data else None,
                "saved_at": str(data["saved_at"]) if "saved_at" in data else None,
                "history": history,
                "path": path,
            }

    def prune(self, keep: int = KEEP_LATEST) -> list[int]:
        """只保留步号最大的 ``keep`` 个成功检查点，返回被删除的步号列表。"""
        with self._file_lock:
            items = self.list_checkpoints()
            obsolete = items[: max(0, len(items) - keep)]
            removed: list[int] = []
            for meta in obsolete:
                try:
                    (self.ckpt_dir / meta["filename"]).unlink()
                    removed.append(meta["step"])
                except FileNotFoundError:
                    continue
            return removed

    def cleanup_temp_files(self) -> int:
        """清理上次进程异常退出可能残留的临时文件。"""
        removed = 0
        with self._file_lock:
            for tmp in self.ckpt_dir.glob(".tmp-*.npz"):
                self._unlink_quiet(tmp)
                removed += 1
        return removed

    @staticmethod
    def _unlink_quiet(path: Path) -> None:
        try:
            path.unlink()
        except FileNotFoundError:
            pass
        except OSError:
            pass

    # ------------------------------------------------------------------ #
    # 对照验证分页快照（首查锁定的原步权重）
    # ------------------------------------------------------------------ #
    def save_validation_snapshot(
        self,
        *,
        vid: str,
        pinned_step: int,
        w: np.ndarray,
        ema_w: np.ndarray,
        page_size: int,
        created_at: str,
    ) -> Path:
        path = self.val_dir / f"{vid}.npz"
        tmp = self.val_dir / f".tmp-{os.getpid()}-{uuid.uuid4().hex[:10]}.npz"
        with self._file_lock:
            try:
                np.savez(
                    tmp,
                    vid=np.array(vid),
                    pinned_step=np.int64(pinned_step),
                    w=np.asarray(w, dtype=float),
                    ema_w=np.asarray(ema_w, dtype=float),
                    page_size=np.int64(page_size),
                    created_at=np.array(created_at),
                )
                os.replace(tmp, path)
            except OSError as exc:
                self._unlink_quiet(tmp)
                raise CheckpointSaveError(f"验证快照写入失败: {exc}") from exc
            return path

    def load_validation_snapshot(self, vid: str) -> dict[str, Any] | None:
        path = self.val_dir / f"{vid}.npz"
        if not path.exists():
            return None
        with np.load(path) as data:
            return {
                "vid": str(data["vid"]),
                "pinned_step": int(data["pinned_step"]),
                "w": data["w"].astype(float).copy(),
                "ema_w": data["ema_w"].astype(float).copy(),
                "page_size": int(data["page_size"]),
                "created_at": str(data["created_at"]),
            }

    def list_validation_snapshots(self) -> list[dict[str, Any]]:
        result = []
        with self._file_lock:
            for path in sorted(self.val_dir.glob("*.npz")):
                try:
                    snap = self.load_validation_snapshot(path.stem)
                except Exception:  # 损坏快照不应阻止启动
                    continue
                if snap is not None:
                    result.append(snap)
        return result
