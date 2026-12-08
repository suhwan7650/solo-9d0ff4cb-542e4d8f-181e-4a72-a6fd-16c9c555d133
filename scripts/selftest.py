#!/usr/bin/env python3
"""端到端自测：用真实 HTTP 服务验证交付要求的两条关键路径。

场景 A —— 保存失败后重启：
  训练 3 步 → 第 4 步注入保存失败 → 状态停在 #3、检查点仍是最近两个成功步
  → 杀掉进程并以同一 DATA_DIR 重启 → 从最后成功步 #3 与原权重恢复
  → 继续推进成功（并顺带验证持续故障开关）。

场景 B —— 旧检查点清理后翻页：
  训练到第 9 步（内置数据在该步有 4 个 EMA 纠正样本）→ 发起对照验证，
  首查锁定 #9 并写权重快照 → 再训练 3 步，检查点裁剪为 #11/#12，#9 已删除
  → 翻遍所有页，pinned_step 始终 #9，预测与快照文件重算结果一致
  → 重启服务后分页仍使用 #9 快照。

用法：
  /workspace/.venv/bin/python scripts/selftest.py
退出码 0 表示全部断言通过。
"""

from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from app.data import build_dataset  # noqa: E402
from app.model import predict_labels, sigmoid  # noqa: E402

PYTHON = sys.executable
RESULTS: list[tuple[str, bool, str]] = []


def check(name: str, ok: bool, detail: str = "") -> bool:
    RESULTS.append((name, bool(ok), detail))
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f" — {detail}" if detail else ""))
    return bool(ok)


def free_port() -> int:
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


def http(method: str, url: str, payload: dict | None = None, timeout: int = 10):
    data = None
    headers = {"Accept": "application/json"}
    if payload is not None:
        data = json.dumps(payload).encode("utf-8")
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, headers=headers, method=method)

    def _decode(raw: str):
        if not raw:
            return None
        try:
            return json.loads(raw)
        except json.JSONDecodeError:
            return raw  # HTML / 静态资源等非 JSON 响应

    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8")
            return resp.status, _decode(raw), dict(resp.headers)
    except urllib.error.HTTPError as e:
        raw = e.read().decode("utf-8")
        return e.code, _decode(raw), dict(e.headers)


class Server:
    def __init__(self, data_dir: Path, port: int):
        self.data_dir = data_dir
        self.port = port
        self.proc: subprocess.Popen | None = None
        self.log_path = data_dir / "server.log"

    def start(self) -> None:
        self.data_dir.mkdir(parents=True, exist_ok=True)
        log_fh = open(self.log_path, "ab")
        env = dict(os.environ)
        env["DATA_DIR"] = str(self.data_dir)
        env["PORT"] = str(self.port)
        env["HOST"] = "127.0.0.1"
        self.proc = subprocess.Popen(
            [PYTHON, str(ROOT / "wsgi.py")],
            cwd=str(ROOT),
            env=env,
            stdout=log_fh,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        deadline = time.time() + 25
        last_err = ""
        while time.time() < deadline:
            if self.proc.poll() is not None:
                raise RuntimeError(f"服务进程提前退出，见 {self.log_path}")
            try:
                status, body, _ = http("GET", f"http://127.0.0.1:{self.port}/health", timeout=2)
                if status == 200 and body and body.get("status") == "ok":
                    return
            except Exception as exc:  # 等待启动
                last_err = str(exc)
            time.sleep(0.4)
        raise RuntimeError(f"服务健康检查超时: {last_err}，日志 {self.log_path}")

    def stop(self) -> None:
        if self.proc and self.proc.poll() is None:
            os.killpg(self.proc.pid, 15)  # SIGTERM 整个进程组
            try:
                self.proc.wait(timeout=12)
            except subprocess.TimeoutExpired:
                os.killpg(self.proc.pid, 9)
                self.proc.wait(timeout=8)
        self.proc = None

    def restart(self) -> None:
        self.stop()
        time.sleep(0.8)
        self.start()

    def api(self, method: str, path: str, payload: dict | None = None):
        return http(method, f"http://127.0.0.1:{self.port}{path}", payload)


def collect_all_pages(srv: Server, vid: str, page_size: int = 8, flt: str = "all"):
    first = srv.api("GET", f"/api/validate/{vid}?page=1&page_size={page_size}&filter={flt}")[1]
    pages = [first]
    for p in range(2, first["total_pages"] + 1):
        pages.append(srv.api("GET", f"/api/validate/{vid}?page={p}&page_size={page_size}&filter={flt}")[1])
    return pages


def main() -> int:
    tmp_root = Path(tempfile.mkdtemp(prefix="ema-selftest-"))
    print(f"临时数据根目录: {tmp_root}")
    port_a = free_port()
    port_b = free_port()

    # ================================================================== #
    # 场景 A：保存失败 + 重启恢复
    # ================================================================== #
    print("\n===== 场景 A：模拟保存失败 → 重启从最后成功步继续 =====")
    dir_a = tmp_root / "A"
    srv_a = Server(dir_a, port_a)
    try:
        srv_a.start()
        st, health, _ = srv_a.api("GET", "/health")
        check("A0 健康检查", st == 200 and health["committed_step"] == 0, f"step={health.get('committed_step')}")
        st, state0, _ = srv_a.api("GET", "/api/state")
        check("A0 初始第 0 步检查点已落盘", any(c["step"] == 0 for c in state0["checkpoints"]))

        for i in range(1, 4):
            st, r, _ = srv_a.api("POST", "/api/train/step", {})
            check(f"A1 第 {i} 次推进成功提交", st == 200 and r.get("ok") and r.get("committed_step") == i,
                  f"committed={r.get('committed_step')}")
        st, cps, _ = srv_a.api("GET", "/api/checkpoints")
        steps = [c["step"] for c in cps["checkpoints"]]
        check("A2 连续 3 步后只保留最近两个成功步(#2,#3)", steps == [2, 3], f"steps={steps}")
        fp3 = srv_a.api("GET", "/api/state")[1]["weights"]["fingerprint"]

        st, fail, _ = srv_a.api("POST", "/api/train/step", {"simulate_save_failure": True})
        check("A3 注入保存失败返回 ok=false/save_ok=false",
              st == 200 and fail.get("ok") is False and fail.get("save_ok") is False,
              fail.get("error", "")[:80])
        check("A3 失败后停在上一成功步 #3", fail.get("committed_step") == 3 and fail.get("attempted_step") == 4)
        state_after_fail = srv_a.api("GET", "/api/state")[1]
        check("A3 失败后内存权重未变（沿用上一步）",
              state_after_fail["weights"]["fingerprint"] == fp3)
        steps_after_fail = [c["step"] for c in srv_a.api("GET", "/api/checkpoints")[1]["checkpoints"]]
        check("A3 失败未产生 #4 检查点，保留集不变", steps_after_fail == [2, 3], f"steps={steps_after_fail}")
        check("A3 磁盘无 ckpt-step-000004.npz 与临时文件",
              not (dir_a / "checkpoints" / "ckpt-step-000004.npz").exists()
              and not list((dir_a / "checkpoints").glob(".tmp-*.npz")))

        print("--- 重启服务进程（同一持久卷）---")
        srv_a.restart()
        health2 = srv_a.api("GET", "/health")[1]
        check("A4 重启后健康且恢复到最后成功步 #3", health2["committed_step"] == 3,
              f"committed={health2.get('committed_step')}")
        fp_restart = srv_a.api("GET", "/api/state")[1]["weights"]["fingerprint"]
        check("A4 重启后权重指纹与失败前 #3 完全一致", fp_restart == fp3)
        ck_files = sorted(p.name for p in (dir_a / "checkpoints").glob("ckpt-step-*.npz"))
        check("A4 重启后磁盘检查点仍为 #2/#3",
              ck_files == ["ckpt-step-000002.npz", "ckpt-step-000003.npz"], f"{ck_files}")

        st, ok4, _ = srv_a.api("POST", "/api/train/step", {})
        check("A5 重启后继续推进，#4 成功提交", ok4.get("ok") and ok4.get("committed_step") == 4)
        check("A5 成功后保留集滚动为 #3/#4",
              [c["step"] for c in srv_a.api("GET", "/api/checkpoints")[1]["checkpoints"]] == [3, 4])

        st, arm, _ = srv_a.api("POST", "/api/fault", {"armed": True})
        check("A6 持续故障开关已开启", arm.get("fault_armed") is True)
        st, arm_fail, _ = srv_a.api("POST", "/api/train/step", {})
        check("A6 武装状态下普通推进也保存失败且停在 #4",
              arm_fail.get("ok") is False and arm_fail.get("committed_step") == 4)
        srv_a.api("POST", "/api/fault", {"armed": False})
        st, ok5, _ = srv_a.api("POST", "/api/train/step", {})
        check("A6 解除故障后 #5 成功，保留集 #4/#5",
              ok5.get("ok") and ok5.get("committed_step") == 5
              and [c["step"] for c in srv_a.api("GET", "/api/checkpoints")[1]["checkpoints"]] == [4, 5])

        # 页面与静态资源
        st, html, _ = http("GET", f"http://127.0.0.1:{port_a}/")
        check("A7 网页入口 GET / 200 且含标题", st == 200 and "平滑权重对照试跑" in html)
        st, js, _ = http("GET", f"http://127.0.0.1:{port_a}/static/app.js")
        check("A7 静态脚本 app.js 可访问", st == 200 and "validate" in js)
    finally:
        srv_a.stop()

    # ================================================================== #
    # 场景 B：首查锁定 → 旧检查点清理 → 翻页仍用原步权重 → 重启
    # ================================================================== #
    print("\n===== 场景 B：旧检查点清理后翻页仍使用首查锁定步权重 =====")
    dir_b = tmp_root / "B"
    srv_b = Server(dir_b, port_b)
    ds = build_dataset()
    try:
        srv_b.start()
        for i in range(1, 10):
            r = srv_b.api("POST", "/api/train/step", {})[1]
            assert r.get("ok"), r
        state9 = srv_b.api("GET", "/api/state")[1]
        sum9 = state9["validation_summary"]
        check("B0 第 9 步内置数据出现 4 个 EMA 纠正样本且 EMA 全对",
              state9["step"] == 9 and sum9["ema_rescued"] == 4
              and sum9["rescued_ids"] == [9, 10, 12, 17] and sum9["ema_correct"] == 24,
              f"rescued={sum9['rescued_ids']} raw={sum9['raw_correct']} ema={sum9['ema_correct']}")

        st, start, _ = srv_b.api("POST", "/api/validate/start", {"page_size": 8})
        vid = start["vid"]
        check("B1 发起对照验证返回 vid 且首查锁定 #9",
              st == 200 and bool(vid) and start["pinned_step"] == 9)
        check("B1 首页摘要含 4 个纠正", start["first_page"]["summary"]["ema_rescued"] == 4)

        pages_before = collect_all_pages(srv_b, vid, page_size=8)
        check("B2 page_size=8 共 3 页", pages_before[0]["total_pages"] == 3,
              f"pages={pages_before[0]['total_pages']}")
        records_before = {}
        pin_ok = True
        for p in pages_before:
            if p["pinned_step"] != 9:
                pin_ok = False
            for it in p["items"]:
                records_before[it["index"]] = it
        check("B2 翻遍页面覆盖全部 24 个验证样本且每页 pinned_step=#9",
              pin_ok and len(records_before) == 24, f"collected={len(records_before)}")
        expect_cat = {9: "ema_rescued", 10: "ema_rescued", 12: "ema_rescued", 17: "ema_rescued"}
        cat_ok = all(records_before[i]["category"] == c for i, c in expect_cat.items())
        check("B2 关键样本类别为 EMA 纠正", cat_ok)
        # 重复请求同一页结果稳定
        p2_again = srv_b.api("GET", f"/api/validate/{vid}?page=2&page_size=8")[1]
        check("B2 重复翻页结果稳定（快照不变）",
              json.dumps(p2_again["items"], sort_keys=True, ensure_ascii=False)
              == json.dumps(pages_before[1]["items"], sort_keys=True, ensure_ascii=False))

        # 直接读取卷上的快照文件，用 NumPy 重算，与 API 逐样本比对
        snap_path = dir_b / "validations" / f"{vid}.npz"
        check("B3 验证快照文件已写入持久卷 validations/", snap_path.exists(), str(snap_path))
        snap = np.load(snap_path)
        snap_step = int(snap["pinned_step"])
        w_snap, e_snap = snap["w"].astype(float), snap["ema_w"].astype(float)
        recompute_ok = True
        mismatches = []
        for j in range(len(ds.y_val)):
            zr = float(ds.x_val[j] @ w_snap)
            ze = float(ds.x_val[j] @ e_snap)
            raw_pred = int(zr >= 0)
            ema_pred = int(ze >= 0)
            api_rec = records_before[j]
            if raw_pred != api_rec["raw"]["pred"] or ema_pred != api_rec["ema"]["pred"]:
                recompute_ok = False
                mismatches.append(j)
        check("B3 API 两套预测与快照 npz 权重重算完全一致", snap_step == 9 and recompute_ok,
              f"mismatch={mismatches}")

        # 继续训练到 #12，强制裁剪掉 #9 检查点
        for _ in range(3):
            r = srv_b.api("POST", "/api/train/step", {})[1]
            assert r.get("ok"), r
        cps_b = [c["step"] for c in srv_b.api("GET", "/api/checkpoints")[1]["checkpoints"]]
        check("B4 再训练 3 步后检查点只剩 #11/#12（#9 已清理）", cps_b == [11, 12], f"steps={cps_b}")
        check("B4 磁盘上 #9 检查点文件已删除",
              not (dir_b / "checkpoints" / "ckpt-step-000009.npz").exists())
        # 当前实时权重已不是 #9（证明分页不是在读最新检查点）
        live = srv_b.api("GET", "/api/state")[1]["weights"]
        check("B4 当前已提交步为 #12 且权重不同于锁定快照",
              srv_b.api("GET", "/api/state")[1]["step"] == 12
              and not np.allclose(live["w"], w_snap))

        pages_after = collect_all_pages(srv_b, vid, page_size=8)
        records_after = {}
        pin_after_ok = True
        same_as_before = True
        for p in pages_after:
            if p["pinned_step"] != 9:
                pin_after_ok = False
            for it in p["items"]:
                records_after[it["index"]] = it
        for idx, rec in records_before.items():
            if json.dumps(rec, sort_keys=True, ensure_ascii=False) != json.dumps(
                records_after.get(idx), sort_keys=True, ensure_ascii=False
            ):
                same_as_before = False
        check("B5 旧检查点清理后翻页：每页仍锁定 #9", pin_after_ok)
        check("B5 清理后全部页面预测与清理前逐样本一致（原步权重）",
              len(records_after) == 24 and same_as_before)

        # 筛选与分页大小
        fr = srv_b.api("GET", f"/api/validate/{vid}?filter=ema_rescued&page_size=8")[1]
        check("B6 筛选「仅看 EMA 纠正」命中 4 条且单页",
              fr["filtered_total"] == 4 and fr["total_pages"] == 1
              and all(i["category"] == "ema_rescued" for i in fr["items"]))
        fd = srv_b.api("GET", f"/api/validate/{vid}?filter=disagree&page_size=8")[1]
        check("B6 筛选「两套分歧」命中 4 条", fd["filtered_total"] == 4)
        p6 = collect_all_pages(srv_b, vid, page_size=6)
        check("B6 page_size=6 时共 4 页且覆盖 24 条",
              p6[0]["total_pages"] == 4 and sum(len(p["items"]) for p in p6) == 24)

        # 独立分享页路由
        st, html, _ = http("GET", f"http://127.0.0.1:{port_b}/validate/{vid}")
        check("B7 独立验证页路由 /validate/<vid> 200 且注入 vid",
              st == 200 and vid in html)

        print("--- 重启场景 B 服务，验证快照会话恢复后翻页 ---")
        srv_b.restart()
        p_restart = srv_b.api("GET", f"/api/validate/{vid}?page=2&page_size=8")[1]
        check("B8 重启后验证会话从快照恢复，第 2 页仍锁定 #9 且记录一致",
              p_restart.get("ok") and p_restart["pinned_step"] == 9
              and json.dumps(p_restart["items"], sort_keys=True, ensure_ascii=False)
              == json.dumps(pages_before[1]["items"], sort_keys=True, ensure_ascii=False))
        health_b = srv_b.api("GET", "/health")[1]
        check("B8 重启后训练状态仍为最后成功步 #12", health_b["committed_step"] == 12,
              f"step={health_b.get('committed_step')}")
    finally:
        srv_b.stop()

    # ================================================================== #
    # 汇总
    # ================================================================== #
    total = len(RESULTS)
    passed = sum(1 for _, ok, _ in RESULTS if ok)
    print("\n" + "=" * 64)
    print(f"自测结果：{passed}/{total} 通过")
    if passed != total:
        print("失败项：")
        for name, ok, detail in RESULTS:
            if not ok:
                print(f"  - {name} {detail}")
        print(f"\n临时目录（含服务日志）：{tmp_root}")
        return 1
    print(f"全部通过 ✅  临时目录：{tmp_root}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
