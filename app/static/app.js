/* 缺陷分类 · EMA 平滑权重对照试跑台前端（原生 JS，无外部依赖） */
(function () {
  "use strict";

  const $ = (id) => document.getElementById(id);
  const esc = (v) =>
    String(v ?? "").replace(/[&<>"']/g, (c) => ({
      "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;",
    }[c]));

  async function api(method, url, body) {
    const opts = { method, headers: { "Accept": "application/json" } };
    if (body !== undefined) {
      opts.headers["Content-Type"] = "application/json";
      opts.body = JSON.stringify(body);
    }
    const resp = await fetch(url, opts);
    let data = null;
    try { data = await resp.json(); } catch (_) { /* 非 JSON */ }
    if (!resp.ok && data && data.error) throw new Error(data.error);
    if (!resp.ok) throw new Error("HTTP " + resp.status);
    return data;
  }

  /* ---------------- 全局视图状态 ---------------- */
  const view = {
    dataset: null,
    state: null,
    validation: {
      vid: window.__INITIAL_VID__ || null,
      pinnedStep: null,
      page: 1,
      pageSize: 8,
      filter: "all",
      data: null,
    },
    lastEventSig: "",
    busy: false,
  };

  /* ---------------- 通用渲染 ---------------- */
  function showAlert(kind, message) {
    const box = $("action-alert");
    box.className = "alert alert-" + kind;
    box.textContent = message;
  }
  function clearAlertLater() { /* 保留最近一次结果，方便阅读 */ }

  function pct(x) { return (x * 100).toFixed(1) + "%"; }
  function prob(x) { return (x * 100).toFixed(1) + "%"; }

  /* ---------------- 状态总览 ---------------- */
  function renderStats(s) {
    $("top-step").textContent = "#" + s.step;
    $("stat-step").textContent = "#" + s.step;
    const sum = s.validation_summary || {};
    const n = sum.n_val || 24;
    $("stat-raw").textContent = `${sum.raw_correct ?? "–"}/${n}`;
    $("stat-ema").textContent = `${sum.ema_correct ?? "–"}/${n}`;
    $("stat-raw-acc").textContent = "准确率 " + (sum.raw_accuracy != null ? pct(sum.raw_accuracy) : "–");
    $("stat-ema-acc").textContent = "准确率 " + (sum.ema_accuracy != null ? pct(sum.ema_accuracy) : "–");
    $("stat-rescued").textContent = sum.ema_rescued ?? "–";
    $("stat-hurt").textContent = `反向滞后误伤 ${sum.ema_hurt ?? "–"} 个 ｜ 分歧 ${sum.predictions_differ ?? "–"} 个`;
    $("train-config").textContent = `lr=${s.lr} · EMA decay=${s.ema_decay} · 顺序种子 ${s.order_seed}`;
    $("data-dir").textContent = "DATA_DIR：" + s.data_dir;
    const arm = $("fault-arm");
    if (document.activeElement !== arm) arm.checked = !!s.fault_armed;
    arm.closest(".fault-switch").classList.toggle("armed", !!s.fault_armed);
  }

  function renderCheckpoints(s) {
    const ul = $("ckpt-list");
    const cps = s.checkpoints || [];
    if (!cps.length) {
      ul.innerHTML = '<li class="empty">持久卷中暂无检查点</li>';
      return;
    }
    const newestStep = cps.length ? cps[cps.length - 1].step : -1;
    ul.innerHTML = cps
      .slice()
      .reverse()
      .map((c) => `
        <li class="ckpt-item ${c.step === newestStep ? "newest" : ""}">
          <span class="ckpt-step">#${String(c.step).padStart(4, "0")}</span>
          <span class="ckpt-meta">
            <span class="ckpt-file">${esc(c.filename)}</span>
            <span class="ckpt-sub">${(c.size_bytes / 1024).toFixed(1)} KB · ${esc(c.mtime_utc.replace("T", " ").replace("+00:00", " UTC"))}</span>
          </span>
          ${c.step === newestStep ? '<span class="ckpt-badge">最新成功步</span>' : '<span class="tag tag-muted">保留中</span>'}
        </li>`)
      .join("");
  }

  function renderHistory(s) {
    const hist = s.history || [];
    const tbody = $("history-table").querySelector("tbody");
    if (!hist.length) {
      tbody.innerHTML = '<tr><td colspan="7" class="empty">暂无历史</td></tr>';
    } else {
      tbody.innerHTML = hist
        .slice(-9)
        .reverse()
        .map((h) => `
          <tr>
            <td class="num"><b>#${h.step}</b></td>
            <td><code>${esc(h.train_sample_id || "—")}</code></td>
            <td class="num">${h.loss != null ? Number(h.loss).toFixed(4) : "—"}</td>
            <td class="num">${h.raw_val_acc != null ? pct(h.raw_val_acc) : "—"}</td>
            <td class="num">${h.ema_val_acc != null ? pct(h.ema_val_acc) : "—"}</td>
            <td class="num" style="color:var(--green);font-weight:700">${h.rescued ?? "—"}</td>
            <td class="num" style="color:var(--amber)">${h.hurt ?? "—"}</td>
          </tr>`)
        .join("");
    }
    drawChart(hist);
  }

  const SVG_NS = "http://www.w3.org/2000/svg";
  function svgNode(tag, attrs) {
    const node = document.createElementNS(SVG_NS, tag);
    for (const [k, v] of Object.entries(attrs || {})) node.setAttribute(k, v);
    return node;
  }

  function drawChart(hist) {
    const svg = $("history-chart");
    svg.innerHTML = "";
    const W = 560, H = 170, PAD_L = 34, PAD_R = 10, PAD_T = 10, PAD_B = 22;
    const iw = W - PAD_L - PAD_R, ih = H - PAD_T - PAD_B;
    // y 域固定 0..1（准确率与 log loss 同尺度可读）
    const yOf = (v) => PAD_T + (1 - Math.max(0, Math.min(1, v))) * ih;
    const steps = hist.map((h) => h.step);
    const maxStep = Math.max(1, ...steps);
    const xOf = (step) => PAD_L + (step / maxStep) * iw;

    [0, 0.25, 0.5, 0.75, 1].forEach((g) => {
      svg.appendChild(svgNode("line", {
        x1: PAD_L, x2: W - PAD_R, y1: yOf(g), y2: yOf(g),
        stroke: "#e6ebf4", "stroke-width": 1,
      }));
      const t = svgNode("text", { x: 4, y: yOf(g) + 3, "font-size": 9, fill: "#8a97ad", "font-family": "monospace" });
      t.textContent = g.toFixed(2);
      svg.appendChild(t);
    });
    const xLab = svgNode("text", { x: PAD_L + iw / 2, y: H - 6, "font-size": 9.5, fill: "#8a97ad", "text-anchor": "middle" });
    xLab.textContent = "训练步号 →";
    svg.appendChild(xLab);

    function line(key, color, dashed) {
      const pts = hist
        .filter((h) => h[key] != null)
        .map((h) => `${xOf(h.step).toFixed(1)},${yOf(h[key]).toFixed(1)}`)
        .join(" ");
      if (!pts) return;
      const poly = svgNode("polyline", {
        points: pts, fill: "none", stroke: color, "stroke-width": 2,
        "stroke-linejoin": "round", "stroke-linecap": "round",
        ...(dashed ? { "stroke-dasharray": "4 3" } : {}),
      });
      svg.appendChild(poly);
      const last = hist.filter((h) => h[key] != null).slice(-1)[0];
      svg.appendChild(svgNode("circle", {
        cx: xOf(last.step), cy: yOf(last[key]), r: 3, fill: color,
      }));
    }
    line("loss", "#94a3b8", true);
    line("raw_val_acc", "#1f5eff", false);
    line("ema_val_acc", "#7a5af8", false);
  }

  function renderEvents(s) {
    const sig = (s.events || []).map((e) => e.time + e.kind + e.message).join("|");
    if (sig === view.lastEventSig) return;
    view.lastEventSig = sig;
    const ul = $("event-log");
    if (!s.events || !s.events.length) {
      ul.innerHTML = '<li class="empty">等待事件…</li>';
      return;
    }
    ul.innerHTML = s.events
      .map((e) => {
        const t = (e.time || "").replace("T", " ").slice(11, 19);
        return `<li>
          <span class="event-time">${esc(t)}</span>
          <span class="event-kind kind-${esc(e.kind)}">${esc(kindName(e.kind))}</span>
          <span class="event-msg">${esc(e.message)}</span>
        </li>`;
      })
      .join("");
  }

  function kindName(k) {
    return {
      step: "训练提交", save_failed: "保存失败", bootstrap: "初始化",
      restart: "重启恢复", validate: "对照验证", fault: "故障注入",
    }[k] || k;
  }

  function renderDataset(d) {
    view.dataset = d;
    $("dataset-counts").textContent = `训练 ${d.n_train} 条 · 验证 ${d.n_val} 条`;
    $("dataset-desc").textContent = d.scenario + `；数据种子 ${d.data_seed}，样本顺序种子 ${d.order_seed}（重启后完全一致）。`;
    $("feature-list").innerHTML = d.feature_short
      .map((name, i) => `<div class="feature-item"><b>x${i + 1}</b><span>${esc(name.replace(/^x\d+\s*/, ""))}（标准化信号，约 [-1.5, 1.5]）</span></div>`)
      .join("");
    const tb = $("train-sample-table").querySelector("tbody");
    tb.innerHTML = d.train_samples
      .map((r) => `<tr>
        <td class="sample-id">${r.id}</td>
        <td class="feat-cell">${r.features[0].toFixed(2)}</td>
        <td class="feat-cell">${r.features[1].toFixed(2)}</td>
        <td class="feat-cell">${r.features[2].toFixed(2)}</td>
        <td><span class="label-pill ${r.label === 1 ? "label-defect" : "label-ok"}">${r.label_name}</span></td>
      </tr>`)
      .join("");
  }

  async function refreshState() {
    try {
      const s = await api("GET", "/api/state");
      view.state = s;
      $("health-dot").className = "dot dot-ok";
      $("health-text").textContent = "后端正常";
      renderStats(s);
      renderCheckpoints(s);
      renderHistory(s);
      renderEvents(s);
    } catch (e) {
      $("health-dot").className = "dot dot-bad";
      $("health-text").textContent = "后端不可连";
    }
  }

  /* ---------------- 训练操作 ---------------- */
  function setBusy(busy) {
    view.busy = busy;
    $("btn-step").disabled = busy;
    $("btn-step-fail").disabled = busy;
    $("btn-start-validation").disabled = busy;
  }

  async function doStep(injectFailure) {
    if (view.busy) return;
    setBusy(true);
    const btn = injectFailure ? $("btn-step-fail") : $("btn-step");
    const old = btn.textContent;
    btn.textContent = "执行中…";
    try {
      const r = await api("POST", "/api/train/step", { simulate_save_failure: !!injectFailure });
      if (r.ok && r.save_ok) {
        const v = r.validation || {};
        showAlert("ok",
          `第 #${r.committed_step} 步训练完成并已保存检查点 ✅\n` +
          `使用训练样本 ${r.train_sample_id}，损失 ${r.loss?.toFixed?.(4) ?? r.loss}；` +
          `当前验证集：原始权重对 ${v.raw_correct}/24，EMA 权重对 ${v.ema_correct}/24，` +
          `EMA 纠正 ${v.ema_rescued} 个、误伤 ${v.ema_hurt} 个。` +
          (r.pruned_steps && r.pruned_steps.length ? `\n已裁剪旧检查点步号：${r.pruned_steps.join(", ")}（仅留最近两个成功步）。` : ""));
      } else {
        showAlert("err",
          `第 #${r.attempted_step} 步保存失败 ⚠\n${r.error}\n` +
          `未提交该步，内存与持久卷均沿用上一成功步 #${r.committed_step}；再次点击推进将从 #${r.committed_step} 重放该步。`);
      }
      await refreshState();
    } catch (e) {
      showAlert("err", "请求失败：" + e.message);
    } finally {
      btn.textContent = old;
      setBusy(false);
    }
  }

  $("btn-step").addEventListener("click", () => doStep(false));
  $("btn-step-fail").addEventListener("click", () => doStep(true));
  $("btn-refresh-state").addEventListener("click", refreshState);
  $("btn-clear-log-view").addEventListener("click", () => {
    $("event-log").innerHTML = '<li class="empty">视图已清空（服务端日志仍保留最近 200 条，刷新状态可恢复）</li>';
    view.lastEventSig = "__cleared__";
  });

  $("fault-arm").addEventListener("change", async (ev) => {
    const armed = ev.target.checked;
    try {
      await api("POST", "/api/fault", { armed });
      showAlert(armed ? "err" : "info",
        armed ? "已开启持续保存故障注入：接下来每次「推进训练一步」的检查点保存都会失败，状态将停在当前成功步。"
              : "已解除持续保存故障注入，后续保存恢复正常。");
      await refreshState();
    } catch (e) {
      ev.target.checked = !armed;
      showAlert("err", "故障开关设置失败：" + e.message);
    }
  });

  /* ---------------- 对照验证 ---------------- */
  function predBlock(p) {
    return `<div class="pred-block">
      <div class="pred-line">
        <span class="pred-pill pred-${p.pred}">${esc(p.pred_name)} #${p.pred}</span>
        <span class="${p.correct ? "mark-ok" : "mark-bad"}" style="font-weight:800">${p.correct ? "✓ 正确" : "✗ 误判"}</span>
      </div>
      <span class="pred-meta">logit ${p.score.toFixed(3)} ｜ 缺陷概率 ${prob(p.probability_defect)}</span>
    </div>`;
  }

  function renderValidationPage(data) {
    view.validation.data = data;
    view.validation.pinnedStep = data.pinned_step;
    view.validation.page = data.page;

    $("val-empty").classList.add("hidden");
    $("val-panel").classList.remove("hidden");
    $("pin-step").textContent = data.pinned_step;
    $("pin-vid").textContent = "会话 " + data.vid + (data.created_at ? " · " + data.created_at.replace("T", " ").slice(0, 19) + " UTC" : "");
    $("pin-link").href = "/validate/" + encodeURIComponent(data.vid);

    const s = data.summary;
    $("val-summary").innerHTML = `
      <span class="chip">验证样本<b>${s.n_val}</b></span>
      <span class="chip chip-raw">原始 w 正确<b>${s.raw_correct}/${s.n_val}</b>（${pct(s.raw_accuracy)}）</span>
      <span class="chip chip-ema">EMA ē 正确<b>${s.ema_correct}/${s.n_val}</b>（${pct(s.ema_accuracy)}）</span>
      <span class="chip chip-rescue">🟢 EMA 纠正<b>${s.ema_rescued}</b>（样本 ${s.rescued_ids.map((i) => "V" + String(i).padStart(2, "0")).join("、") || "无"}）</span>
      <span class="chip chip-hurt">🟠 EMA 滞后误伤<b>${s.ema_hurt}</b>（样本 ${s.hurt_ids.map((i) => "V" + String(i).padStart(2, "0")).join("、") || "无"}）</span>
      <span class="chip">两套分歧<b>${s.predictions_differ}</b></span>`;

    const tbody = $("compare-tbody");
    if (!data.items.length) {
      tbody.innerHTML = `<tr><td colspan="6" class="empty">当前筛选条件下没有样本</td></tr>`;
    } else {
      tbody.innerHTML = data.items
        .map((r) => `
          <tr class="row-${r.category}">
            <td><span class="sample-id">${r.sample_id}</span></td>
            <td><span class="feat-cell">${r.features.map((v) => Number(v).toFixed(2)).join(" / ")}</span></td>
            <td><span class="label-pill ${r.label === 1 ? "label-defect" : "label-ok"}">${r.label_name}</span></td>
            <td>${predBlock(r.raw)}</td>
            <td>${predBlock(r.ema)}</td>
            <td><span class="verdict verdict-${r.category}">${esc(r.category_name)}</span></td>
          </tr>`)
        .join("");
    }

    $("page-info").textContent = `第 ${data.page} / ${data.total_pages} 页 · 首查锁定步 #${data.pinned_step} · 筛选命中 ${data.filtered_total} 条（共 ${data.total_samples} 条）`;
    $("page-prev").disabled = data.page <= 1;
    $("page-next").disabled = data.page >= data.total_pages;

    // 同步筛选按钮高亮
    document.querySelectorAll(".filter-btn").forEach((b) => {
      b.classList.toggle("active", b.dataset.filter === data.filter);
    });
  }

  async function loadValidationPage(vid, page) {
    const ps = parseInt($("page-size").value, 10) || 8;
    view.validation.pageSize = ps;
    const url = `/api/validate/${encodeURIComponent(vid)}?page=${page}&page_size=${ps}&filter=${encodeURIComponent(view.validation.filter)}`;
    const data = await api("GET", url);
    renderValidationPage(data);
  }

  $("btn-start-validation").addEventListener("click", async () => {
    if (view.busy) return;
    setBusy(true);
    try {
      const ps = parseInt($("page-size").value, 10) || 8;
      const r = await api("POST", "/api/validate/start", { page_size: ps });
      view.validation.vid = r.vid;
      view.validation.filter = "all";
      view.validation.page = 1;
      // first_page 是分页载荷，vid/锁定步号/时间在外层响应上，合并后再渲染
      renderValidationPage({
        ...r.first_page,
        vid: r.vid,
        pinned_step: r.pinned_step,
        created_at: r.created_at,
      });
      $("validation-card").scrollIntoView({ behavior: "smooth", block: "start" });
      showAlert("info", `对照验证已发起：首查锁定已提交步 #${r.pinned_step}，双权重快照已固定。可继续训练，翻页不受检查点清理影响。`);
    } catch (e) {
      showAlert("err", "发起对照验证失败：" + e.message);
    } finally {
      setBusy(false);
    }
  });

  $("page-prev").addEventListener("click", async () => {
    if (!view.validation.vid || view.validation.page <= 1) return;
    try { await loadValidationPage(view.validation.vid, view.validation.page - 1); }
    catch (e) { showAlert("err", "翻页失败：" + e.message); }
  });
  $("page-next").addEventListener("click", async () => {
    if (!view.validation.vid) return;
    try { await loadValidationPage(view.validation.vid, view.validation.page + 1); }
    catch (e) { showAlert("err", "翻页失败：" + e.message); }
  });

  document.querySelectorAll(".filter-btn").forEach((btn) => {
    btn.addEventListener("click", async () => {
      view.validation.filter = btn.dataset.filter;
      if (!view.validation.vid) return;
      try { await loadValidationPage(view.validation.vid, 1); }
      catch (e) { showAlert("err", "筛选失败：" + e.message); }
    });
  });

  $("page-size").addEventListener("change", async () => {
    if (!view.validation.vid) return;
    try { await loadValidationPage(view.validation.vid, 1); }
    catch (e) { showAlert("err", "分页大小切换失败：" + e.message); }
  });

  /* ---------------- 启动与轮询 ---------------- */
  async function init() {
    try {
      const d = await api("GET", "/api/dataset");
      renderDataset(d.dataset);
    } catch (e) {
      $("dataset-desc").textContent = "数据集加载失败：" + e.message;
    }
    await refreshState();
    setInterval(refreshState, 5000);

    // 独立分享页 /validate/<vid>：直接打开锁定快照
    if (view.validation.vid) {
      try {
        await loadValidationPage(view.validation.vid, 1);
      } catch (e) {
        $("val-empty").innerHTML = `<p class="muted">无法打开验证会话 ${esc(view.validation.vid)}：${esc(e.message)}</p>`;
      }
    }
  }

  init();
})();
