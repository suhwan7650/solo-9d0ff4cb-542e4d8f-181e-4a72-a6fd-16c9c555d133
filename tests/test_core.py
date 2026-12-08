#!/usr/bin/env python3
"""核心模块单元测试（无 pytest 依赖，直接运行：python tests/test_core.py）。

覆盖：
  1. 数据集确定性与第 9 步 EMA 纠正案例；
  2. 检查点原子保存、步号/双权重/历史回读、只留最近两个成功步；
  3. 保存失败注入不产生正式检查点；
  4. AppState 失败回滚与重启式重建（新 AppState 指向同一目录）；
  5. 验证分页快照在检查点清理后保持原步权重。
"""

from __future__ import annotations

import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from app.data import build_dataset  # noqa: E402
from app.model import build_comparison, ema_update, sgd_update  # noqa: E402
from app.state import AppState  # noqa: E402
from app.store import CheckpointSaveError, CheckpointStore  # noqa: E402

FAILURES: list[str] = []


def check(name: str, cond: bool, detail: str = "") -> None:
    print(f"[{'PASS' if cond else 'FAIL'}] {name}" + (f" — {detail}" if detail else ""))
    if not cond:
        FAILURES.append(name)


def train_to(state: AppState, target: int) -> None:
    while state.step < target:
        r = state.advance_step()
        assert r["ok"], r


def test_dataset_determinism() -> None:
    d1 = build_dataset()
    d2 = build_dataset()
    check("数据集两次构建完全一致",
          np.array_equal(d1.x_train, d2.x_train) and np.array_equal(d1.x_val, d2.x_val)
          and np.array_equal(d1.order, d2.order))
    check("样本数量 40 训练 / 24 验证 / 4 维权重",
          d1.x_train.shape == (40, 4) and d1.x_val.shape == (24, 4))

    # 复现选定的确定性训练序列到第 9 步
    w = np.zeros(4)
    ema = w.copy()
    for step in range(1, 10):
        x, y, _ = d1.train_sample_at_step(step)
        w = sgd_update(w, x, y, 0.30)
        ema = ema_update(ema, w, 0.80)
    summary = build_comparison(w, ema, d1.x_val, d1.y_val).summary
    check("第 9 步 EMA 纠正 4 例且 EMA 全对",
          summary["ema_rescued"] == 4 and summary["rescued_ids"] == [9, 10, 12, 17]
          and summary["ema_correct"] == 24, str(summary))


def test_checkpoint_store() -> None:
    tmp = Path(tempfile.mkdtemp(prefix="ckpt-unit-"))
    try:
        store = CheckpointStore(tmp)
        w = np.array([1.0, 2.0, 3.0, 4.0])
        ema = w * 0.5
        hist = [{"step": 0, "loss": 0.69, "raw_val_acc": 0.5, "ema_val_acc": 0.5}]
        for step in range(0, 6):
            store.save_checkpoint(
                step=step, w=w + step, ema_w=ema + step * 0.1,
                lr=0.3, ema_decay=0.8, order_seed=12345,
                history=hist + [{"step": step, "loss": 0.5, "raw_val_acc": 0.8, "ema_val_acc": 0.9}],
            )
        steps = [c["step"] for c in store.list_checkpoints()]
        check("检查点只保留最近两个成功步 (#4,#5)", steps == [4, 5], str(steps))

        meta = store.latest_checkpoint()
        loaded = store.load_checkpoint(meta)
        check("最新检查点回读步号与权重",
              loaded["step"] == 5 and np.allclose(loaded["w"], w + 5)
              and np.allclose(loaded["ema_w"], ema + 0.5))
        check("检查点内含训练历史", len(loaded["history"]) == 2)

        # 失败注入：不得出现 #6，临时文件被清理
        try:
            store.save_checkpoint(
                step=6, w=w + 6, ema_w=ema, lr=0.3, ema_decay=0.8,
                order_seed=1, history=hist, inject_failure=True,
            )
            check("故障注入应抛出 CheckpointSaveError", False)
        except CheckpointSaveError:
            check("故障注入抛出 CheckpointSaveError", True)
        check("失败后 #6 不存在", not store.checkpoint_path(6).exists())
        check("失败后无残留临时文件", not list(store.ckpt_dir.glob(".tmp-*.npz")))
        check("失败后保留集仍为 #4/#5",
              [c["step"] for c in store.list_checkpoints()] == [4, 5])
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_state_rollback_and_restart() -> None:
    tmp = Path(tempfile.mkdtemp(prefix="state-unit-"))
    try:
        state = AppState(tmp)
        check("全新目录初始化为第 0 步且有 #0 检查点",
              state.step == 0 and [c["step"] for c in state.store.list_checkpoints()] == [0])
        train_to(state, 3)
        fp_before = state.public_state()["weights"]["fingerprint"]
        r = state.advance_step(inject_failure=True)
        check("状态机保存失败回滚到 #3",
              r["ok"] is False and r["committed_step"] == 3 and state.step == 3
              and state.public_state()["weights"]["fingerprint"] == fp_before)

        # 模拟进程重启：新建 AppState 指向同一持久卷
        state2 = AppState(tmp)
        check("重启后从最后成功步 #3 恢复且权重一致",
              state2.step == 3 and state2.public_state()["weights"]["fingerprint"] == fp_before)
        r2 = state2.advance_step()
        check("重启后继续推进到 #4", r2["ok"] and state2.step == 4)
        check("重启推进后保留集 #3/#4",
              [c["step"] for c in state2.store.list_checkpoints()] == [3, 4])

        # 验证快照不受检查点裁剪影响
        train_to(state2, 9)
        v = state2.start_validation(page_size=8)
        vid = v["vid"]
        check("对照验证首查锁定 #9", v["pinned_step"] == 9)
        train_to(state2, 12)
        check("训练到 #12 后检查点为 #11/#12",
              [c["step"] for c in state2.store.list_checkpoints()] == [11, 12])
        page = state2.get_validation_page(vid, page=2, page_size=8)
        rescued = {it["index"]: it["category"] for it in page["items"] if it["category"] == "ema_rescued"}
        check("清理后翻页仍为 #9 权重（第 2 页含 V09/V10/V12 纠正）",
              page["pinned_step"] == 9 and set(rescued) == {9, 10, 12}, str(rescued))

        # 再次重启，会话从 validations/ 快照恢复
        state3 = AppState(tmp)
        page3 = state3.get_validation_page(vid, page=2, page_size=8)
        check("再次重启后验证会话恢复且仍锁定 #9",
              page3.get("ok") and page3["pinned_step"] == 9
              and [it["sample_id"] for it in page3["items"]]
              == [it["sample_id"] for it in page["items"]])
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def main() -> int:
    test_dataset_determinism()
    test_checkpoint_store()
    test_state_rollback_and_restart()
    print("\n" + ("全部单元测试通过 ✅" if not FAILURES else f"{len(FAILURES)} 项失败: {FAILURES}"))
    return 1 if FAILURES else 0


if __name__ == "__main__":
    raise SystemExit(main())
