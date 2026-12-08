"""Flask 应用工厂与 HTTP 路由。

页面入口：
  GET /                试跑控制台（单页，含训练 / 检查点 / 对照验证）
  GET /validate/<vid>  打开某个已锁定对照验证的独立页面（同一单页应用）

JSON API：
  GET  /health                      健康检查
  GET  /api/state                   当前已提交步、权重指纹、检查点、事件
  GET  /api/dataset                 内置训练/验证样本与特征说明
  GET  /api/checkpoints             持久卷中当前保留的检查点
  POST /api/train/step              推进训练一步
  POST /api/fault                   开关持续保存故障注入
  POST /api/validate/start         发起对照验证并锁定当前已提交步
  GET  /api/validate/<vid>          翻页读取锁定快照的对照结果
  GET  /api/validate/current        依据 cookie vid 读取最近会话
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from flask import Flask, jsonify, render_template, request, make_response

from .state import AppState


def _default_data_dir() -> str:
    env_dir = os.environ.get("DATA_DIR")
    if env_dir:
        return env_dir
    # 本地直接运行时放在仓库根的 .data/（已被 .gitignore 忽略）
    return str(Path(__file__).resolve().parent.parent / ".data")


def create_app(data_dir: str | Path | None = None) -> Flask:
    app = Flask(
        __name__,
        template_folder="templates",
        static_folder="static",
        static_url_path="/static",
    )
    # 直接输出 UTF-8 中文（Flask 3 的 JSON Provider），便于 curl / 日志核对
    app.json.ensure_ascii = False
    app.config["SEND_FILE_MAX_AGE_DEFAULT"] = 0

    state = AppState(data_dir or _default_data_dir())
    app.extensions["trial_state"] = state

    # ------------------------------------------------------------------ #
    # 页面
    # ------------------------------------------------------------------ #
    @app.get("/")
    def index() -> str:
        return render_template("index.html", initial_vid="")

    @app.get("/validate/<vid>")
    def validation_page(vid: str) -> str:
        return render_template("index.html", initial_vid=vid)

    # ------------------------------------------------------------------ #
    # 通用
    # ------------------------------------------------------------------ #
    @app.get("/health")
    def health() -> Any:
        return jsonify(
            {
                "status": "ok",
                "service": "defect-ema-trial",
                "committed_step": state.step,
                "data_dir": str(state.data_dir),
                "checkpoints": [c["step"] for c in state.store.list_checkpoints()],
            }
        )

    @app.get("/api/state")
    def api_state() -> Any:
        return jsonify({"ok": True, **state.public_state()})

    @app.get("/api/dataset")
    def api_dataset() -> Any:
        return jsonify({"ok": True, "dataset": state.dataset_overview()})

    @app.get("/api/checkpoints")
    def api_checkpoints() -> Any:
        return jsonify(
            {
                "ok": True,
                "keep_latest": 2,
                "data_dir": str(state.data_dir),
                "checkpoints": state.store.list_checkpoints(),
            }
        )

    # ------------------------------------------------------------------ #
    # 训练与故障
    # ------------------------------------------------------------------ #
    @app.post("/api/train/step")
    def api_train_step() -> Any:
        body = request.get_json(silent=True) or {}
        inject = bool(
            body.get("simulate_save_failure", False)
            or body.get("inject_failure", False)
            or body.get("fail_save", False)
        )
        result = state.advance_step(inject_failure=inject)
        # 保存失败是“可预期的运行结果”，仍返回 200 并在体中给出 ok=false，
        # 方便网页与自测脚本统一解析；参数错误才用 4xx。
        return jsonify(result)

    @app.post("/api/fault")
    def api_fault() -> Any:
        body = request.get_json(silent=True) or {}
        if "armed" not in body:
            return jsonify({"ok": False, "error": "缺少 armed 布尔字段"}), 400
        out = state.set_fault_armed(bool(body["armed"]))
        return jsonify({"ok": True, **out})

    # ------------------------------------------------------------------ #
    # 对照验证
    # ------------------------------------------------------------------ #
    @app.post("/api/validate/start")
    def api_validate_start() -> Any:
        body = request.get_json(silent=True) or {}
        page_size = body.get("page_size", 8)
        try:
            page_size = int(page_size)
        except (TypeError, ValueError):
            return jsonify({"ok": False, "error": "page_size 必须是整数"}), 400
        result = state.start_validation(page_size=page_size)
        resp = make_response(jsonify(result))
        resp.set_cookie("vid", result["vid"], max_age=60 * 60 * 24 * 30, httponly=False, samesite="Lax")
        return resp

    @app.get("/api/validate/current")
    def api_validate_current() -> Any:
        vid = request.cookies.get("vid")
        if not vid:
            return jsonify({"ok": False, "error": "当前浏览器没有锁定的验证会话"}), 404
        return _serve_validation_page(vid)

    @app.get("/api/validate/<vid>")
    def api_validate_page(vid: str) -> Any:
        return _serve_validation_page(vid)

    def _serve_validation_page(vid: str) -> Any:
        try:
            page = int(request.args.get("page", 1))
        except (TypeError, ValueError):
            page = 1
        try:
            page_size = int(request.args.get("page_size", 0)) or None
        except (TypeError, ValueError):
            page_size = None
        category = request.args.get("filter", "all")
        result = state.get_validation_page(vid, page=page, page_size=page_size, category=category)
        status = 200 if result.get("ok") else 404
        return jsonify(result), status

    @app.errorhandler(404)
    def not_found(_err: Any) -> Any:
        if request.path.startswith("/api/"):
            return jsonify({"ok": False, "error": f"接口不存在: {request.path}"}), 404
        return render_template("index.html", initial_vid=""), 404

    return app
