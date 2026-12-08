#!/usr/bin/env bash
# 一键复跑核心单元测试与端到端自测（需要已安装 flask/numpy 的 Python）。
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="${PYTHON:-$ROOT/.venv/bin/python}"
if [ ! -x "$PY" ]; then
  PY="$(command -v python3)"
fi
echo "使用解释器: $PY"
"$PY" "$ROOT/tests/test_core.py"
"$PY" "$ROOT/scripts/selftest.py"
