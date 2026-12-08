# 自测报告

- 时间：2026-12-08
- 环境：Linux x86_64，Python 3.11.2（venv），Flask 3.1.3、NumPy 2.4.6、Gunicorn 27.0.1；Node v22.23.4（前端语法/ DOM 冒烟）
- 说明：本环境**无 Docker CLI / daemon**，因此未执行 `docker compose build/up`；
  已用与 `Dockerfile` 完全相同的 Python 小版本与锁定依赖版本、以及相同的 Gunicorn
  启动命令完成本机实测。Docker 验收命令见文末。

## 1. 核心单元测试 `tests/test_core.py`

命令：`.venv/bin/python tests/test_core.py`

结果：**19/19 通过**。覆盖：

- 数据集两次构建完全一致（固定种子确定性）、形状 40×4 / 24×4；
- 复现第 9 步：`ema_rescued=4`、`rescued_ids=[9,10,12,17]`、EMA 验证全对（24/24）；
- 检查点保存/回读（步号、w、ema_w、历史）、连续 6 步后只保留 `#4/#5`；
- 故障注入抛 `CheckpointSaveError`、不产生 `#6`、清理临时文件、保留集不变；
- `AppState` 保存失败回滚到 `#3` 且权重指纹不变；新建 `AppState` 指向同一目录模拟重启，
  恢复 `#3` 权重并可继续到 `#4`；
- 验证会话锁定 `#9`，训练到 `#12` 后检查点为 `#11/#12`，第 2 页仍为 `#9` 权重
  （第 2 页纠正样本 V09/V10/V12）；再次重启后会话从 `validations/<vid>.npz` 恢复。

## 2. 端到端自测 `scripts/selftest.py`

命令：`.venv/bin/python scripts/selftest.py`

结果：**41/41 通过**（脚本自行拉起真实 `wsgi.py` HTTP 服务、用 urllib 打接口、
通过进程组 SIGTERM 模拟重启、直接用 NumPy 读卷上快照交叉校验）。

### 场景 A：模拟保存失败后重启（19 项断言）

关键实测输出：

```
A0 健康检查 — step=0
A0 初始第 0 步检查点已落盘
A1 第 1/2/3 次推进成功提交 — committed=1/2/3
A2 连续 3 步后只保留最近两个成功步(#2,#3) — steps=[2, 3]
A3 注入保存失败返回 ok=false/save_ok=false — 模拟保存失败：持久卷写入被注入故障（EIO）
A3 失败后停在上一成功步 #3；内存权重指纹未变
A3 失败未产生 #4 检查点，磁盘无 ckpt-step-000004.npz 与 .tmp-* 残留
--- 重启服务进程（同一持久卷）---
A4 重启后健康且恢复到最后成功步 #3
A4 重启后权重指纹与失败前 #3 完全一致
A4 磁盘检查点仍为 ['ckpt-step-000002.npz', 'ckpt-step-000003.npz']
A5 重启后继续推进，#4 成功提交；保留集滚动为 #3/#4
A6 持续故障开关开启后普通推进也失败并停在 #4；解除后 #5 成功，保留集 #4/#5
A7 GET / 200 且含标题；/static/app.js 可访问
```

### 场景 B：旧检查点清理后翻页（22 项断言）

关键实测输出：

```
B0 第 9 步内置数据出现 4 个 EMA 纠正样本且 EMA 全对
   rescued=[9, 10, 12, 17] raw=20/24 ema=24/24
B1 发起对照验证返回 vid 且首查锁定 #9；首页摘要 ema_rescued=4
B2 page_size=8 共 3 页；翻遍页面覆盖全部 24 个样本；每页 pinned_step=#9
B2 关键样本类别为 EMA 纠正；重复翻页结果稳定
B3 验证快照已写入 /tmp/ema-selftest-*/B/validations/<vid>.npz
B3 API 两套预测与快照 npz 权重重算完全一致 — mismatch=[]
B4 再训练 3 步后检查点只剩 #11/#12（#9 已清理）；磁盘 #9 文件已删除
B4 当前已提交步 #12 且实时权重不同于锁定快照（证明分页未读最新检查点）
B5 旧检查点清理后翻页：每页仍锁定 #9；全部页面预测与清理前逐样本一致
B6 筛选「仅看 EMA 纠正」命中 4 条单页；「两套分歧」命中 4 条；
   page_size=6 共 4 页覆盖 24 条
B7 独立验证页 /validate/<vid> 200 且注入 vid
--- 重启场景 B 服务 ---
B8 重启后验证会话从快照恢复，第 2 页仍锁定 #9 且记录一致；训练状态仍为 #12
自测结果：41/41 通过
```

## 3. 生产入口与静态资源

- `node --check app/static/app.js`：JS 语法通过（Node v22）。
- 以 Dockerfile 最终 CMD（含 `--no-control-socket`）启动 Gunicorn：
  `gunicorn --bind 127.0.0.1:8128 --workers 1 --threads 4 --worker-class gthread --timeout 60 --no-control-socket wsgi:app`
  - `GET /health` → `{"status":"ok","committed_step":0,"checkpoints":[0],...}`；`GET /` → HTTP 200；日志无 control socket ERROR，SIGTERM 后 Master/Worker 干净退出。
- 用**完整 Docker CMD（无 `--no-control-socket` 之外的差异）**在 8127 端口跑了一遍
  演示全流程并重启 Gunicorn 主进程（同一 DATA_DIR）：
  - 连续 9 步后 `step=9 rescued=4 cps=[8,9]`；发起验证 `vid=43971382b1d3`，
    第 2 页 `pinned=9`，类别序列 `both_correct, ema_rescued×3, both_correct×4`；
  - 注入第 10 步保存失败 → `ok=false committed=9`；
  - 杀掉 Gunicorn 主进程并以同一持久卷重启 → `/health` 返回
    `committed_step=9, checkpoints=[8,9]`（失败的 #10 未落盘），
    重启后 `GET /api/validate/<vid>?page=2` 仍 `pinned=9 ok=true`。
  - 备注：Gunicorn 27 默认的 control socket 会尝试写 `~/.gunicorn`，在本机 uid 1001
    且 HOME 不可写时打印一条非致命 ERROR（不影响服务与优雅退出）；Dockerfile 已加
    `--no-control-socket` 关闭该特性，容器内本就以可写 HOME 的 appuser 运行。
- `docker-compose.yml` 经 YAML 解析校验：服务端口 `8000:8000`、
  `DATA_DIR=/data`、命名卷 `defect-ema-trial-data` 挂载 `/data`、含 healthcheck。
- 全部 Python 文件 `compileall` 通过。

## 4. 前端 DOM 集成冒烟（jsdom 24 + Node v22，加载真实 Flask 页面与后端）

脚本位于临时目录 `/tmp/jsdom-check/`（非交付物），用 jsdom 加载运行中的
`/` 与 `/validate/<vid>`，注入 fetch 与 `scrollIntoView` 垫片，真实执行
`app/static/app.js` 并模拟点击。

主流程冒烟（`ui-harness.js`，结果 `HARNESS_RC=0`，无 window/console 错误）：

```
初始概览步号: #0 | 训练样本表行数: 40
训练 9 步后顶部步号: #9
概览卡 EMA 纠正数: 4
锁定横幅: 9 | 会话 ff04ae2d76d2 · 2026-12-08 05:43:15 UTC | 链接: /validate/ff04ae2d76d2
首页表格行数: 8 | 分页信息: 第 1 / 3 页 · 首查锁定步 #9 · 筛选命中 24 条（共 24 条）
摘要芯片: 验证样本24 原始 w 正确20/24（83.3%） EMA ē 正确24/24（100.0%）
         🟢 EMA 纠正4（样本 V09、V10、V12、V17） 🟠 EMA 滞后误伤0 两套分歧4
第 2 页分页信息: 第 2 / 3 页 · 首查锁定步 #9 …
第 2 页绿色纠正行数: 3 | 含 V09/V10/V12: true
筛选后行数: 4 | 当前筛选: ema_rescued | 第 1 / 1 页 · 筛选命中 4 条
保存失败提示: 第 #10 步保存失败 ⚠ | …EIO… | 未提交该步…沿用上一成功步 #9…
检查点列表步号: [ '#0009', '#0008' ]（最新在前）
JS DOM 集成冒烟全部通过 ✅
```

独立分享页冒烟（`standalone-harness.js`，预置 #9 会话后全新打开
`/validate/<vid>`，结果 `STANDALONE_RC=0`）：

```
独立页注入 vid: 5852189bcdb2 | 横幅步号: 9
表格行数: 8 | 分页: 第 1 / 3 页 · 首查锁定步 #9 · 筛选命中 24 条（共 24 条）
独立验证页 DOM 冒烟通过 ✅
```

该冒烟在交付前抓到并修复了两个前端问题：

1. 发起验证后首屏直接渲染 `first_page`（缺 `vid/pinned_step` 外层字段），
   横幅会显示 `undefined` —— 已在 `app.js` 合并外层字段，并把锁定步号同时
   写入每页分页栏；
2. 表格行高亮 CSS 选择器（`tr.row-rescued`）与 JS 实际输出的类名
   （`row-ema_rescued`）不一致，纠正/误伤行底色未生效 —— 已修正
   `styles.css` 选择器并由冒烟断言「第 2 页 3 条绿色纠正行」守护。

## 5. 最终代码状态复跑

前端修复完成后在最终代码上重新执行：

```
.venv/bin/python tests/test_core.py  → UNIT_RC=0，全部单元测试通过 ✅（19 项）
.venv/bin/python scripts/selftest.py → E2E_RC=0，自测结果：41/41 通过（41 条 [PASS]，无 [FAIL]）
```

## 6. 建议的 Docker 最终验收（在有 Docker 的机器上）

```bash
docker compose up --build -d
curl -s http://localhost:8000/health
# 浏览器打开 http://localhost:8000 ，按 README「推荐演示路径」操作
docker compose restart            # 验证重启恢复
docker compose logs --tail=50
docker compose down               # 保留命名卷；down -v 才删除数据
```

也可在容器外复跑同一套自测（依赖已装在 venv）：

```bash
.venv/bin/python tests/test_core.py
.venv/bin/python scripts/selftest.py
```
