# 缺陷分类模型 · 平滑权重（EMA）纠正误判试跑台

上线前，部署员需要直观回答一个问题：**指数滑动平均（EMA）权重到底能纠正哪些误判？**
本项目用 Flask + NumPy 提供一个可点击的试跑页：内置线性逻辑回归分类器与带标签的
训练/验证样本，支持逐步训练、模拟检查点保存失败、发起逐页对照验证；检查点在持久卷中
同时保存**当前权重 w、EMA 权重 ē、步号**，只保留最近两个成功步；保存失败沿用上一步，
重启从最后成功步继续；对照验证在**首查时锁定当时已提交步的两套权重快照**，即使该步
检查点已被清理，翻页始终使用原步权重。

## 一分钟启动（Docker Compose，推荐交付方式）

```bash
docker compose up --build
# 浏览器打开 http://localhost:8000
```

- 网页入口：<http://localhost:8000/>
- 健康检查：<http://localhost:8000/health>
- 持久卷：命名卷 `defect-ema-trial-data` 挂载到容器内 `/data`
  （`checkpoints/` 放检查点，`validations/` 放对照验证锁定快照）。
- 停止：`docker compose down`（数据保留）；连同卷删除：`docker compose down -v`。

> 镜像基于 `python:3.11-slim`，用 Gunicorn 启动 **1 个 worker + 4 线程**
> （`wsgi:app`）。单 worker 是有意为之：训练状态与验证会话在进程内加锁，
> 单 worker 保证会话注册表一致；检查点本身全部落持久卷。

## 本地直接运行（无 Docker）

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
DATA_DIR=./.data .venv/bin/python wsgi.py          # 开发服务器 http://127.0.0.1:8000
# 或等价的生产入口（与 Dockerfile CMD 一致）：
DATA_DIR=./.data .venv/bin/gunicorn --bind 0.0.0.0:8000 --workers 1 --threads 4 \
  --worker-class gthread --timeout 60 --no-control-socket wsgi:app
```

## 推荐演示路径（内置数据已调好）

内置数据为固定种子的确定性合成缺陷样本（40 条训练、24 条验证，3 个标准化检测信号
+ 偏置），训练为**单样本 SGD、按固定排列逐样本更新**，`lr=0.30`、`EMA decay=0.80`。

1. 打开页面，连续点击 **「▶ 推进训练一步」9 次**（顶部步号到 `#9`）。
   - 第 9 步的确定性结果：原始权重在验证集上 `20/24` 正确，EMA 权重 `24/24` 全对；
     4 个边界样本 `V09 / V10 / V12 / V17` 被原始权重误判为「缺陷」，被 EMA 纠正为「合格」，
     且没有反向误伤。
2. 在「④ 对照验证」点击 **「🔎 发起对照验证（锁定当前已提交步）」**。
   - 顶部蓝色横幅显示 `🔒 首查锁定提交步 #9`；摘要芯片列出 EMA 纠正样本编号；
   - 表格逐页给出每条验证样本的**真实标签、原始 w 预测（类别/Logit/缺陷概率/对错）、
     EMA ē 预测、对照结论**，绿色高亮「EMA 纠正」行；
   - 可用筛选只看「🟢 仅看 EMA 纠正」，或切换每页 6/8/12/24 条。
3. 回到训练区**再推进 3 步**（到 `#12`）。检查点列表只剩 `#11、#12`，`#9` 已被裁剪；
   - 回到验证区继续翻页 / 刷新页面后翻页：横幅仍是 `#9`，四条纠正记录与之前逐字一致。
   - 也可打开独立链接 `/validate/<vid>`（横幅里有），它直接恢复该锁定快照。
4. 故障与重启演练：
   - 点击 **「⚠ 推进一步并模拟保存失败」**：红色提示保存失败、状态停在当前成功步，
     检查点列表不变；再次普通推进即从该步重放（步号与样本由步号确定性决定）。
   - 或勾选 **「持续注入保存故障」** 后连续推进，观察每次都停在同一成功步；取消勾选恢复。
   - `docker compose restart`（或杀掉 `wsgi.py` 进程后重新启动）：服务从持久卷中
     步号最大的成功检查点恢复，步号与权重指纹与重启前一致，可继续推进。

## 实现说明

### 模块结构

| 文件 | 职责 |
| --- | --- |
| `app/data.py` | 固定种子生成内置训练/验证样本、特征语义、确定性 SGD 样本顺序 |
| `app/model.py` | NumPy 逻辑回归：sigmoid、SGD 更新、EMA 更新、LogLoss、双权重逐样本对照与分页 |
| `app/store.py` | 持久卷存储：检查点原子写（临时文件 + `os.replace`）、回读、只留最近 2 个成功步、故障注入；验证快照读写 |
| `app/state.py` | `AppState` 运行态：训练提交/回滚、故障开关、验证会话注册表、事件日志、启动恢复 |
| `app/api.py` | Flask 路由与 JSON API、页面路由 |
| `app/templates/index.html` + `app/static/*` | 单页控制台（原生 JS，无 CDN/构建依赖） |
| `wsgi.py` | WSGI 入口（Gunicorn 与 `python wsgi.py` 共用） |
| `scripts/selftest.py` | 端到端自测：真实起 HTTP 服务、失败注入、进程重启、清理后翻页、快照文件重算交叉校验 |
| `tests/test_core.py` | 核心模块单元测试（直接 `python tests/test_core.py`） |

### 关键一致性语义

- **检查点内容**：每个成功步写 `checkpoints/ckpt-step-<步号:06d>.npz`，含
  `step`、`w`（当前权重）、`ema_w`（指数滑动平均权重）、超参、训练历史。
- **只留最近两个成功步**：保存成功后按文件名步号排序，删除更旧的检查点；
  裁剪正则只匹配 `ckpt-step-*.npz`，不碰 `validations/`。
- **保存失败沿用上一步**：训练先算候选权重（纯函数，不改已提交状态）；
  检查点通过临时文件原子提交，注入故障或 IO 错误时删除临时文件并抛出，
  `AppState` 不替换内存权重/步号/历史。下一次推进按 `committed_step + 1`
  用固定顺序重放同一样本，因此失败的尝试不会造成步号空洞或状态分叉。
- **重启继续**：启动时扫描检查点取最大步号加载权重与历史；无检查点时写入
  第 0 步基线。自测用权重指纹（8 位小数拼接）比对重启前后完全一致。
- **首查锁定与翻页**：`POST /api/validate/start` 以当前已提交步创建会话，
  复制 `w/ema_w` 到会话对象并写 `validations/<vid>.npz`；分页 API 永远从该快照
  构造对照结果，不回读最新检查点。会话在启动时从快照目录重建，因此重启后
  旧链接仍可翻页。验证期间训练请求与验证请求共享同一把可重入锁，训练照常推进。

### HTTP API 摘要

| 方法与路径 | 说明 |
| --- | --- |
| `GET /` | 试跑控制台页面 |
| `GET /validate/<vid>` | 某锁定对照验证的独立页面 |
| `GET /health` | 健康检查（含当前步与检查点步号） |
| `GET /api/state` | 已提交步、两套权重与指纹、验证汇总、检查点、历史、事件 |
| `GET /api/dataset` | 样本与特征元信息、全部训练/验证样本 |
| `GET /api/checkpoints` | 持久卷当前保留的检查点 |
| `POST /api/train/step` | 推进一步；体可传 `{"simulate_save_failure": true}` 单次注入 |
| `POST /api/fault` | `{"armed": true/false}` 开关持续保存故障 |
| `POST /api/validate/start` | `{"page_size": 8}` 发起对照验证，返回 vid、`pinned_step` 与第 1 页 |
| `GET /api/validate/<vid>?page=2&page_size=8&filter=all` | 翻页；`filter` 可取 `all/ema_rescued/disagree/ema_hurt/both_wrong` |

保存失败是可预期结果：HTTP 仍为 200，响应体 `ok=false, save_ok=false`，
并带 `committed_step`（上一成功步）与 `error`，便于网页与脚本统一处理。

## 自测与实测结果

见 [SELFTEST.md](SELFTEST.md)。复现命令：

```bash
.venv/bin/python tests/test_core.py     # 19 项核心断言
.venv/bin/python scripts/selftest.py    # 41 项端到端断言（含两次进程重启）
```

本次交付环境中**没有 Docker 二进制与守护进程**，因此 Compose 未在本机实际构建；
已在本机用与 `Dockerfile` 相同的 Python 3.11 + 锁定版本（Flask 3.1.3 / NumPy 2.4.6 /
Gunicorn 27.0.1）以**完全相同的 Gunicorn 命令**验证入口可启动、API 与页面正常，
并通过 jsdom 对前端脚本做了 DOM 集成冒烟。Docker 构建/启动请在装有 Docker 的环境
执行 `docker compose up --build` 做最终验收。

## 余项与已知限制

1. 数据为内置确定性合成样本，用于试跑与机制验证；接真实缺陷数据时替换
   `app/data.py` 的构造与特征标准化即可，检查点/分页机制不变。
2. 为保证会话一致性，Compose 固定单 Gunicorn worker；多副本水平扩展需要把
   会话注册表与训练锁外移到数据库/Redis（快照文件已在共享卷上）。
3. 故障注入是显式开关/单次参数，不模拟磁盘满、权限错误等真实故障的全部形态；
   存储层对所有 `OSError` 走同一回滚路径。
4. 页面为内部试跑工具，未加鉴权；上线到隔离网络或加反向代理鉴权。
5. 训练为单样本 SGD、无早停/正则，长时间大量点击后权重会继续外推（线性可分
   数据的 logistic SGD 常见现象），预测符号与对照结论保持稳定；如需更稳可加
   L2 或固定 mini-batch/epoch。
