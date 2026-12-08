"""WSGI 入口：

* Docker / Gunicorn：``gunicorn --bind 0.0.0.0:8000 wsgi:app``
* 本地直接运行：``python wsgi.py``（Flask 内置服务器，默认 0.0.0.0:8000，
  可用环境变量 ``PORT`` 覆盖）
"""

from __future__ import annotations

import os

from app import create_app

app = create_app()


if __name__ == "__main__":
    port = int(os.environ.get("PORT", "8000"))
    host = os.environ.get("HOST", "0.0.0.0")
    app.run(host=host, port=port, threaded=True, debug=False)
