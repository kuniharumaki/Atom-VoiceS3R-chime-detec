const SMART_THRESHOLDS_STORAGE_KEY = "chime_smart_thresholds_v1";
const DEFAULT_SMART_THRESHOLDS = {
  effConf: 60,
  effOp: "or",
  effSim: 45,
  skipConf: 70,
  skipOp: "and",
  skipSim: 35,
};

let state = {
  dashboard: null,
  events: [],
  filter: "all",
  limit: 150,
  activeTab: "events",
  prevClassesSig: "",
  prevTotalCount: null,
  selectedIds: new Set(),
  bulkPanelOpen: false,
  smartThresholds: { ...DEFAULT_SMART_THRESHOLDS },
};

function showToast(msg, isError = false) {
  const el = document.getElementById("toast");
  el.textContent = msg;
  el.classList.toggle("error", isError);
  el.classList.remove("hidden");
  clearTimeout(window.__toastTimer);
  window.__toastTimer = setTimeout(() => el.classList.add("hidden"), 4200);
}

async function api(url, opts = {}) {
  const res = await fetch(url, opts);
  const text = await res.text();
  let data = {};
  try {
    data = text ? JSON.parse(text) : {};
  } catch {
    data = { detail: text };
  }
  if (!res.ok) {
    throw new Error(data.detail || data.error || `HTTP ${res.status}`);
  }
  return data;
}

function switchTab(tabName) {
  state.activeTab = tabName;
  document.querySelectorAll(".tab").forEach((b) => b.classList.toggle("active", b.dataset.tab === tabName));
  document.querySelectorAll(".tab-panel").forEach((p) => p.classList.toggle("active", p.id === `tab-${tabName}`));
  if (tabName === "train") loadModels();
  if (tabName === "settings") loadDeviceRuntimeConfig();
}

function formatJstDateTime(val) {
  if (!val) return "-";
  if (typeof val === "string" && val.includes("T") && (val.endsWith("Z") || /[+-]\d{2}:\d{2}$/.test(val))) {
    const dt = new Date(val);
    if (!Number.isNaN(dt.getTime())) {
      const parts = new Intl.DateTimeFormat("ja-JP", {
        timeZone: "Asia/Tokyo",
        year: "numeric",
        month: "2-digit",
        day: "2-digit",
        hour: "2-digit",
        minute: "2-digit",
        second: "2-digit",
        hour12: false,
      }).formatToParts(dt);
      const get = (t) => parts.find((p) => p.type === t)?.value || "00";
      return `${get("year")}-${get("month")}-${get("day")} ${get("hour")}:${get("minute")}:${get("second")}`;
    }
  }
  return String(val);
}

function formatJstTime(val) {
  const full = formatJstDateTime(val);
  return full.length >= 19 ? full.slice(11, 19) : full;
}

function classMeta(name) {
  const classes = state.dashboard?.classes || [];
  return classes.find((c) => c.name === name) || { name, display_name: name, color: "#38bdf8" };
}

function renderDashboard() {
  const d = state.dashboard;
  if (!d) return;

  const devEl = document.getElementById("stat-device");
  const devSub = document.getElementById("stat-device-sub");
  const discBtn = document.getElementById("btn-discovery");

  if (d.device_status) {
    const s = d.device_status;
    devEl.textContent = `オンライン (${s.ip})`;
    devSub.textContent = `RSSI ${s.rssi} dBm / バッファ ${s.buffered_events}件`;
    discBtn.classList.toggle("active", !!s.discovery_mode);
    discBtn.textContent = s.discovery_mode
      ? `🔴 キャプチャ中 (残り ${s.discovery_remaining_sec}秒 — クリックで終了)`
      : "🎙️ 新種音キャプチャモード (5分間)";
  } else {
    devEl.textContent = d.device_ip ? `オフライン (${d.device_ip})` : "IP未検出";
    devSub.textContent = d.device_error || "MQTTからのIP自動検出待ち";
    discBtn.classList.remove("active");
    discBtn.textContent = "🎙️ 新種音キャプチャモード (5分間)";
  }

  const mEl = document.getElementById("stat-model");
  const mSub = document.getElementById("stat-model-sub");
  if (d.device_status?.model_loaded) {
    mEl.textContent = `Edge-ML v${d.device_status.model_version}`;
    mSub.textContent = `クラス: ${(d.device_status.classes || []).join(", ")}`;
  } else if (d.latest_model) {
    mEl.textContent = `学習済み v${d.latest_model.version} (未反映)`;
    mSub.textContent = `クラス: ${d.latest_model.classes.join(", ")}`;
  } else {
    mEl.textContent = "未学習 (ベースライン)";
    mSub.textContent = "既存の玄関/エントランスルールで動作中";
  }

  document.getElementById("stat-events").textContent = `${d.counts.total} 件`;
  document.getElementById("stat-events-sub").textContent = `未振り分け: ${d.counts.unlabeled} / ブロック: ${d.counts.blocked}`;

  document.getElementById("stat-mqtt").textContent = d.mqtt_connected ? "MQTT 接続済み" : "MQTT 未接続";
  document.getElementById("stat-mqtt-sub").textContent = d.last_sync_ok_at
    ? `最終同期: ${formatJstTime(d.last_sync_ok_at)} (JST)`
    : (d.last_sync_error || "同期待機中");

  document.getElementById("btn-import-seeds").classList.toggle("hidden", !d.seed_available);

  // Settings form
  if (document.activeElement?.tagName !== "INPUT") {
    document.getElementById("set-device-ip").value = d.settings.device_ip || "";
    document.getElementById("set-mqtt-host").value = d.settings.mqtt_host || "";
    document.getElementById("set-mqtt-port").value = d.settings.mqtt_port || 1883;
    document.getElementById("set-mqtt-topic").value = d.settings.mqtt_topic || "";
  }

  renderFilters();
  renderClasses();
  renderUploadSelect();
  renderSummaryBars();

  const classesSig = JSON.stringify((d.classes || []).map((c) => [c.name, c.display_name, c.color]));
  if (classesSig !== state.prevClassesSig) {
    state.prevClassesSig = classesSig;
    const isPlayingAudio = [...document.querySelectorAll("audio")].some((a) => !a.paused);
    if (state.events.length > 0 && !isPlayingAudio) {
      renderEvents();
    }
  }
}

function renderFilters() {
  const classes = state.dashboard?.classes || [];
  const pills = [
    { key: "all", label: "すべて" },
    { key: "unlabeled", label: "未振り分け" },
    { key: "published", label: "通知済み" },
    { key: "blocked", label: "ブロック(候補)" },
    ...classes.map((c) => ({ key: c.name, label: `${c.display_name} (${c.labeled_count})` })),
  ];
  const container = document.getElementById("filter-pills");
  container.innerHTML = pills
    .map(
      (p) =>
        `<button class="pill ${state.filter === p.key ? "active" : ""}" onclick="setFilter('${p.key}')">${p.label}</button>`
    )
    .join("");
}

function setFilter(key) {
  state.filter = key;
  renderFilters();
  loadEvents();
}

function drawSpectrogram(canvas, spec) {
  if (!canvas || !spec || !spec.blocks || spec.blocks.length === 0) return;
  const ctx = canvas.getContext("2d");
  const w = canvas.width;
  const h = canvas.height;
  ctx.fillStyle = "#060a14";
  ctx.fillRect(0, 0, w, h);

  const cols = 4;
  const rows = 16;
  const cellW = w / cols;
  const cellH = h / rows;

  for (let c = 0; c < cols; c++) {
    for (let r = 0; r < rows; r++) {
      const val = Math.min(1, Math.max(0, spec.blocks[c][rows - 1 - r] || 0));
      const intensity = Math.pow(val, 0.65);
      const red = Math.round(255 * Math.max(0, intensity * 1.4 - 0.35));
      const green = Math.round(210 * intensity);
      const blue = Math.round(255 * Math.min(1, intensity * 1.8));
      ctx.fillStyle = `rgb(${red},${green},${blue})`;
      ctx.fillRect(c * cellW + 1, r * cellH + 1, cellW - 2, cellH - 2);
    }
  }
}

function renderEvents() {
  const list = document.getElementById("events-list");
  if (!state.events.length) {
    list.innerHTML = `<div class="card"><p class="muted" style="margin:0;">表示できるイベント履歴がありません。</p></div>`;
    return;
  }

  const classes = state.dashboard?.classes || [];
  list.innerHTML = state.events
    .map((ev) => {
      const pred = classMeta(ev.predicted_class);
      const lbl = ev.label ? classMeta(ev.label) : null;
      const mqttBadge = ev.published_mqtt
        ? `<span class="badge badge-mqtt-ok">MQTT通知済</span>`
        : `<span class="badge badge-mqtt-blk">ブロック/候補</span>`;
      const lblBadge = lbl
        ? `<span class="badge" style="background:${lbl.color}33;color:${lbl.color};border-color:${lbl.color}88;">正解ラベル: ${lbl.display_name}</span>`
        : `<span class="badge" style="background:#334155;color:#cbd5e1;">未振り分け</span>`;

      const buttonsHtml = classes
        .map((c) => {
          const isSel = ev.label === c.name;
          return `<button class="lbl-btn ${isSel ? "selected" : ""}" style="border-color:${c.color}88;${isSel ? `background:${c.color}44;` : ""}" onclick="assignLabel(${ev.id}, '${c.name}')">${c.display_name}</button>`;
        })
        .join("");

      const audioHtml = ev.audio_filename
        ? `<audio controls preload="none" src="/api/events/${ev.id}/audio"></audio>`
        : `<div class="muted" style="margin:6px 0;">音声ファイルなし</div>`;

      const isChecked = state.selectedIds.has(ev.id);
      return `
        <div class="event-card ${isChecked ? "selected" : ""}">
          <div>
            <div class="event-header">
              <input type="checkbox" class="ev-check" ${isChecked ? "checked" : ""} onchange="toggleSelectEvent(${ev.id}, this.checked)">
              <strong>#${ev.id}</strong>
              <span style="color:var(--muted);font-size:0.85rem;">${formatJstDateTime(ev.datetime_str)}</span>
              <span class="badge" style="background:${pred.color}22;color:${pred.color};border-color:${pred.color}66;">推論: ${pred.display_name}</span>
              ${mqttBadge}
              ${lblBadge}
            </div>
            <div class="event-meta">
              確信度: ${(ev.confidence * 100).toFixed(0)}% / 類似度: ${(ev.prototype_sim * 100).toFixed(0)}% / 理由: ${ev.reason || "-"}
            </div>
            ${audioHtml}
            <div class="label-buttons">
              <span style="font-size:0.78rem;color:var(--muted);">振り分け:</span>
              ${buttonsHtml}
              <button class="lbl-btn" style="color:#f87171;" onclick="deleteEvent(${ev.id})">🗑 削除</button>
            </div>
          </div>
          <div class="spec-box">
            <canvas id="spec-${ev.id}" width="200" height="128"></canvas>
            <div class="spec-caption">時間(0〜2s) × 周波数(250〜3828Hz)</div>
          </div>
        </div>
      `;
    })
    .join("");

  state.events.forEach((ev) => {
    drawSpectrogram(document.getElementById(`spec-${ev.id}`), ev.spectrogram);
  });
  updateSelectedCounter();
  updateSmartMatchCounts();
}

function renderSummaryBars() {
  const classes = state.dashboard?.classes || [];
  document.getElementById("class-summary-bars").innerHTML = classes
    .map(
      (c) => `
      <div class="summary-row">
        <span><strong style="color:${c.color}">${c.display_name}</strong> (${c.name})</span>
        <span>${c.labeled_count} 件</span>
      </div>
    `
    )
    .join("");
}

function renderClasses() {
  const classes = state.dashboard?.classes || [];
  document.getElementById("classes-list").innerHTML = classes
    .map(
      (c) => `
      <div class="class-item">
        <div>
          <strong style="color:${c.color};">${c.display_name}</strong>
          <span class="muted">(${c.name}) — ${c.labeled_count}件</span>
        </div>
        ${
          c.is_builtin
            ? `<span class="muted">初期</span>`
            : `<button class="btn btn-dan" style="padding:4px 10px;font-size:0.75rem;" onclick="removeClass('${c.name}')">削除</button>`
        }
      </div>
    `
    )
    .join("");
}

function renderUploadSelect() {
  const classes = state.dashboard?.classes || [];
  const sel = document.getElementById("upload-wav-label");
  const prev = sel.value;
  sel.innerHTML = `<option value="">(未設定)</option>` + classes.map((c) => `<option value="${c.name}">${c.display_name} (${c.name})</option>`).join("");
  if (prev) sel.value = prev;

  const bulkSel = document.getElementById("bulk-label-select");
  if (bulkSel) {
    const prevBulk = bulkSel.value;
    bulkSel.innerHTML = classes.map((c) => `<option value="${c.name}">${c.display_name} (${c.name})</option>`).join("");
    if (prevBulk) bulkSel.value = prevBulk;
  }
}

function updateSelectedCounter() {
  const el = document.getElementById("bulk-selected-count");
  if (el) el.textContent = `選択中: ${state.selectedIds.size} 件`;
}

function toggleBulkPanel() {
  state.bulkPanelOpen = !state.bulkPanelOpen;
  const panel = document.getElementById("bulk-panel");
  const btn = document.getElementById("btn-toggle-bulk");
  panel.classList.toggle("hidden", !state.bulkPanelOpen);
  btn.classList.toggle("btn-pri", state.bulkPanelOpen);
  btn.classList.toggle("btn-sec", !state.bulkPanelOpen);
  if (state.bulkPanelOpen) {
    const dtInput = document.getElementById("cleanup-before-dt");
    if (!dtInput.value) {
      setCleanupPresetHours(24);
    } else {
      previewCutoffCleanup();
    }
  }
}

function toggleSelectEvent(eventId, checked) {
  if (checked) {
    state.selectedIds.add(eventId);
  } else {
    state.selectedIds.delete(eventId);
  }
  updateSelectedCounter();
  renderEvents();
}

function loadSmartThresholds() {
  try {
    const raw = localStorage.getItem(SMART_THRESHOLDS_STORAGE_KEY);
    if (raw) {
      state.smartThresholds = { ...DEFAULT_SMART_THRESHOLDS, ...JSON.parse(raw) };
    }
  } catch {
    state.smartThresholds = { ...DEFAULT_SMART_THRESHOLDS };
  }
  syncSmartThresholdInputs();
}

function syncSmartThresholdInputs() {
  const th = state.smartThresholds;
  const setVal = (id, val) => {
    const el = document.getElementById(id);
    if (el) el.value = String(val);
  };
  setVal("th-eff-conf", th.effConf);
  setVal("th-eff-op", th.effOp);
  setVal("th-eff-sim", th.effSim);
  setVal("th-skip-conf", th.skipConf);
  setVal("th-skip-op", th.skipOp);
  setVal("th-skip-sim", th.skipSim);
  updateSmartMatchCounts();
}

function onSmartThresholdChange() {
  state.smartThresholds = {
    effConf: Number(document.getElementById("th-eff-conf")?.value ?? DEFAULT_SMART_THRESHOLDS.effConf),
    effOp: document.getElementById("th-eff-op")?.value || DEFAULT_SMART_THRESHOLDS.effOp,
    effSim: Number(document.getElementById("th-eff-sim")?.value ?? DEFAULT_SMART_THRESHOLDS.effSim),
    skipConf: Number(document.getElementById("th-skip-conf")?.value ?? DEFAULT_SMART_THRESHOLDS.skipConf),
    skipOp: document.getElementById("th-skip-op")?.value || DEFAULT_SMART_THRESHOLDS.skipOp,
    skipSim: Number(document.getElementById("th-skip-sim")?.value ?? DEFAULT_SMART_THRESHOLDS.skipSim),
  };
  try {
    localStorage.setItem(SMART_THRESHOLDS_STORAGE_KEY, JSON.stringify(state.smartThresholds));
  } catch {
    // ignore storage errors
  }
  updateSmartMatchCounts();
}

function resetSmartThresholds() {
  state.smartThresholds = { ...DEFAULT_SMART_THRESHOLDS };
  try {
    localStorage.removeItem(SMART_THRESHOLDS_STORAGE_KEY);
  } catch {
    // ignore
  }
  syncSmartThresholdInputs();
  showToast("選択しきい値を初期値に戻しました");
}

function matchesHighEffect(ev, th = state.smartThresholds) {
  if (ev.label || ev.published_mqtt) return false;
  const confPct = Math.round((ev.confidence || 0) * 100);
  const simPct = Math.round((ev.prototype_sim || 0) * 100);
  const c1 = confPct <= th.effConf;
  const c2 = simPct >= th.effSim;
  return th.effOp === "and" ? (c1 && c2) : (c1 || c2);
}

function matchesLowValue(ev, th = state.smartThresholds) {
  if (ev.label || ev.published_mqtt) return false;
  const confPct = Math.round((ev.confidence || 0) * 100);
  const simPct = Math.round((ev.prototype_sim || 0) * 100);
  const c1 = confPct >= th.skipConf;
  const c2 = simPct <= th.skipSim;
  return th.skipOp === "or" ? (c1 || c2) : (c1 && c2);
}

function updateSmartMatchCounts() {
  const th = state.smartThresholds;
  const setText = (id, text) => {
    const el = document.getElementById(id);
    if (el) el.textContent = text;
  };
  setText("lbl-eff-conf", String(th.effConf));
  setText("lbl-eff-sim", String(th.effSim));
  setText("lbl-skip-conf", String(th.skipConf));
  setText("lbl-skip-sim", String(th.skipSim));

  const effCount = state.events.filter((ev) => matchesHighEffect(ev, th)).length;
  const skipCount = state.events.filter((ev) => matchesLowValue(ev, th)).length;
  setText("btn-sel-high-effect", `🎯 効果大を選択 (${effCount}件)`);
  setText("btn-sel-low-value", `🍃 登録不要を選択 (${skipCount}件)`);
}

function changeEventsLimit(val) {
  state.limit = Number(val) || 150;
  loadEvents();
}

function selectEventsByMode(mode) {
  if (mode === "clear") {
    state.selectedIds.clear();
  } else if (mode === "all") {
    state.events.forEach((ev) => state.selectedIds.add(ev.id));
  } else if (mode === "unlabeled_blocked") {
    state.selectedIds.clear();
    state.events.forEach((ev) => {
      if (!ev.label && !ev.published_mqtt) {
        state.selectedIds.add(ev.id);
      }
    });
  } else if (mode === "high_effect") {
    state.selectedIds.clear();
    state.events.forEach((ev) => {
      if (matchesHighEffect(ev)) state.selectedIds.add(ev.id);
    });
    const bulkSel = document.getElementById("bulk-label-select");
    if (bulkSel && [...bulkSel.options].some((o) => o.value === "Noise")) {
      bulkSel.value = "Noise";
    }
    showToast(`効果大（境界付近の候補）を ${state.selectedIds.size} 件選択しました`);
  } else if (mode === "low_value") {
    state.selectedIds.clear();
    state.events.forEach((ev) => {
      if (matchesLowValue(ev)) state.selectedIds.add(ev.id);
    });
    showToast(`登録不要（余裕で弾けた候補）を ${state.selectedIds.size} 件選択しました`);
  }
  updateSelectedCounter();
  renderEvents();
}

async function bulkAssignSelected() {
  const ids = [...state.selectedIds];
  if (!ids.length) {
    showToast("対象イベントを選択してください", true);
    return;
  }
  const label = document.getElementById("bulk-label-select").value;
  if (!label) return;
  try {
    const res = await api("/api/events/bulk-label", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ event_ids: ids, label }),
    });
    state.selectedIds.clear();
    showToast(`${res.updated} 件を「${classMeta(label).display_name}」に一括振り分けしました`);
    await Promise.all([loadDashboard(), loadEvents()]);
  } catch (e) {
    showToast(e.message, true);
  }
}

async function bulkDeleteSelected() {
  const ids = [...state.selectedIds];
  if (!ids.length) {
    showToast("削除するイベントを選択してください", true);
    return;
  }
  if (!confirm(`選択中の ${ids.length} 件のイベントと録音WAVを削除しますか？`)) return;
  try {
    const res = await api("/api/events/bulk-delete", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ event_ids: ids }),
    });
    state.selectedIds.clear();
    showToast(`${res.deleted} 件を削除しました (${(res.freed_bytes / 1024).toFixed(1)} KB 解放)`);
    await Promise.all([loadDashboard(), loadEvents()]);
  } catch (e) {
    showToast(e.message, true);
  }
}

function setCleanupPresetHours(hoursAgo) {
  const target = new Date(Date.now() - hoursAgo * 3600 * 1000);
  const parts = new Intl.DateTimeFormat("ja-JP", {
    timeZone: "Asia/Tokyo",
    year: "numeric",
    month: "2-digit",
    day: "2-digit",
    hour: "2-digit",
    minute: "2-digit",
    second: "2-digit",
    hour12: false,
  }).formatToParts(target);
  const get = (t) => parts.find((p) => p.type === t)?.value || "00";
  const localIso = `${get("year")}-${get("month")}-${get("day")}T${get("hour")}:${get("minute")}:${get("second")}`;
  document.getElementById("cleanup-before-dt").value = localIso;
  previewCutoffCleanup();
}

async function previewCutoffCleanup() {
  const before = document.getElementById("cleanup-before-dt").value;
  const box = document.getElementById("cleanup-preview");
  if (!before) {
    box.textContent = "基準日時を選択すると削除対象件数をプレビューします（ラベル済み・通知済みは保護されます）";
    return;
  }
  try {
    const res = await api("/api/events/cleanup-unlabeled", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ before, dry_run: true }),
    });
    box.textContent = `対象 (${res.cutoff_jst} JST 以前・未振り分けブロック): ${res.matched} 件 / 約 ${(res.estimated_bytes / 1024).toFixed(1)} KB（ラベル済み・通知済みは保護）`;
  } catch (e) {
    box.textContent = `プレビューエラー: ${e.message}`;
  }
}

async function executeCutoffCleanup() {
  const before = document.getElementById("cleanup-before-dt").value;
  if (!before) {
    showToast("削除基準日時を選択してください", true);
    return;
  }
  try {
    const prev = await api("/api/events/cleanup-unlabeled", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ before, dry_run: true }),
    });
    if (prev.matched === 0) {
      showToast(`${prev.cutoff_jst} 以前の削除対象はありません`);
      return;
    }
    if (!confirm(`${prev.cutoff_jst} (JST) 以前の未振り分けブロック候補 ${prev.matched} 件 (約 ${(prev.estimated_bytes / 1024).toFixed(1)} KB) を削除しますか？\n※ラベル済みデータとMQTT通知済み履歴は削除されません。`)) {
      return;
    }
    const res = await api("/api/events/cleanup-unlabeled", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ before, dry_run: false }),
    });
    state.selectedIds.clear();
    showToast(`${res.deleted} 件を削除しました (${(res.freed_bytes / 1024).toFixed(1)} KB 解放)`);
    await Promise.all([loadDashboard(), loadEvents()]);
    await previewCutoffCleanup();
  } catch (e) {
    showToast(e.message, true);
  }
}

async function loadDashboard() {
  state.dashboard = await api("/api/dashboard");
  renderDashboard();
}

async function loadEvents() {
  const data = await api(`/api/events?label_filter=${encodeURIComponent(state.filter)}&limit=${state.limit}`);
  state.events = data.items || [];
  renderEvents();
}

async function assignLabel(eventId, labelName) {
  try {
    await api(`/api/events/${eventId}`, {
      method: "PATCH",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ label: labelName }),
    });
    showToast(`#${eventId} を「${classMeta(labelName).display_name}」に振り分けました`);
    await Promise.all([loadDashboard(), loadEvents()]);
  } catch (e) {
    showToast(e.message, true);
  }
}

async function deleteEvent(eventId) {
  if (!confirm(`イベント #${eventId} を削除しますか？`)) return;
  try {
    await api(`/api/events/${eventId}`, { method: "DELETE" });
    showToast(`#${eventId} を削除しました`);
    await Promise.all([loadDashboard(), loadEvents()]);
  } catch (e) {
    showToast(e.message, true);
  }
}

async function toggleDiscoveryMode() {
  const currentlyOn = !!state.dashboard?.device_status?.discovery_mode;
  try {
    await api("/api/device/config", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ discovery_mode: !currentlyOn, discovery_timeout_sec: 300 }),
    });
    showToast(!currentlyOn ? "新種音キャプチャモードをONにしました（5分間）" : "新種音キャプチャモードをOFFにしました");
    await loadDashboard();
  } catch (e) {
    showToast(e.message, true);
  }
}

async function syncDeviceNow() {
  try {
    const res = await api("/api/device/sync", { method: "POST" });
    if (res.error) throw new Error(res.error);
    showToast(`同期完了: ${res.synced || 0} 件の新規イベントを取得`);
    await Promise.all([loadDashboard(), loadEvents()]);
  } catch (e) {
    showToast(e.message, true);
  }
}

async function importSeeds() {
  try {
    const res = await api("/api/events/import-seeds", { method: "POST" });
    showToast(`サンプルWAVを取り込みました（新規 ${res.imported}件 / スキップ ${res.skipped}件）`);
    await Promise.all([loadDashboard(), loadEvents()]);
  } catch (e) {
    showToast(e.message, true);
  }
}

async function runTraining(deploy) {
  try {
    const res = await api("/api/train", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ deploy }),
    });
    const m = res.metrics;
    const box = document.getElementById("train-result");
    box.classList.remove("hidden");
    box.innerHTML = `
      <strong>モデル v${res.version} 学習完了 ${res.deployed ? "＆ マイコンへ反映済み ✅" : "(プレビューのみ)"}</strong><br>
      学習データ数: ${m.total_labeled}件 / 正例再現率: ${(m.positive_recall * 100).toFixed(1)}% / ノイズ除去率: ${(m.noise_rejection_rate * 100).toFixed(1)}%
      ${m.cv_accuracy !== null ? ` / 交差検証精度: ${(m.cv_accuracy * 100).toFixed(1)}%` : ""}<br>
      監視周波数帯: ${(m.active_trigger_bands || []).join(", ")}
    `;
    showToast(deploy ? `モデル v${res.version} をマイコンへ反映しました！` : `モデル v${res.version} を作成しました`);
    await Promise.all([loadDashboard(), loadModels()]);
  } catch (e) {
    showToast(e.message, true);
  }
}

async function loadModels() {
  try {
    const data = await api("/api/models");
    const list = document.getElementById("models-list");
    if (!data.models.length) {
      list.innerHTML = `<p class="muted">まだ学習済みモデルがありません。</p>`;
      return;
    }
    list.innerHTML = data.models
      .map(
        (m) => `
        <div class="model-item">
          <div>
            <strong>v${m.version}</strong> (${m.classes.join(", ")})<br>
            <span class="muted">${formatJstDateTime(m.created_at)} ${m.deployed_at ? "✅反映済" : ""}</span>
          </div>
          <button class="btn btn-sec" onclick="deployModelVersion(${m.version})">この版を反映</button>
        </div>
      `
      )
      .join("");
  } catch (e) {
    showToast(e.message, true);
  }
}

async function deployModelVersion(ver) {
  try {
    await api(`/api/models/${ver}/deploy`, { method: "POST" });
    showToast(`モデル v${ver} をマイコンに反映しました`);
    await Promise.all([loadDashboard(), loadModels()]);
  } catch (e) {
    showToast(e.message, true);
  }
}

async function createSoundClass(ev) {
  ev.preventDefault();
  try {
    await api("/api/classes", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        name: document.getElementById("new-cls-name").value,
        display_name: document.getElementById("new-cls-display").value,
        color: document.getElementById("new-cls-color").value,
      }),
    });
    document.getElementById("new-cls-name").value = "";
    document.getElementById("new-cls-display").value = "";
    showToast("新しい音クラスを追加しました");
    await loadDashboard();
  } catch (e) {
    showToast(e.message, true);
  }
}

async function removeClass(name) {
  if (!confirm(`クラス ${name} を削除しますか？（関連イベントは未振り分けに戻ります）`)) return;
  try {
    await api(`/api/classes/${encodeURIComponent(name)}`, { method: "DELETE" });
    showToast(`クラス ${name} を削除しました`);
    await Promise.all([loadDashboard(), loadEvents()]);
  } catch (e) {
    showToast(e.message, true);
  }
}

async function uploadWavSample(ev) {
  ev.preventDefault();
  const fileInput = document.getElementById("upload-wav-file");
  if (!fileInput.files.length) return;
  const form = new FormData();
  form.append("file", fileInput.files[0]);
  form.append("label", document.getElementById("upload-wav-label").value);
  form.append("notes", document.getElementById("upload-wav-notes").value);
  try {
    await api("/api/events/upload", { method: "POST", body: form });
    fileInput.value = "";
    document.getElementById("upload-wav-notes").value = "";
    showToast("WAVを登録し88次元特徴量を抽出しました");
    await Promise.all([loadDashboard(), loadEvents()]);
    switchTab("events");
  } catch (e) {
    showToast(e.message, true);
  }
}

async function saveSettings(ev) {
  ev.preventDefault();
  try {
    await api("/api/settings", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        device_ip: document.getElementById("set-device-ip").value,
        mqtt_host: document.getElementById("set-mqtt-host").value,
        mqtt_port: Number(document.getElementById("set-mqtt-port").value),
        mqtt_topic: document.getElementById("set-mqtt-topic").value,
      }),
    });
    showToast("設定を保存し再接続しました");
    await Promise.all([loadDashboard(), loadEvents()]);
  } catch (e) {
    showToast(e.message, true);
  }
}

async function loadDeviceRuntimeConfig() {
  try {
    const cfg = await api("/api/device/config");
    if (typeof cfg.ml_enabled === "boolean") {
      document.getElementById("cfg-ml-enabled").checked = cfg.ml_enabled;
    }
    if (cfg.amp_threshold_start != null) {
      document.getElementById("cfg-amp-start").value = cfg.amp_threshold_start;
    }
    if (cfg.onset_purity_min != null) {
      document.getElementById("cfg-onset-purity").value = cfg.onset_purity_min;
    }
    if (cfg.onset_low_ratio_max != null) {
      document.getElementById("cfg-onset-low-ratio").value = cfg.onset_low_ratio_max;
    }
    if (cfg.min_tonal_frames != null) {
      document.getElementById("cfg-min-tonal-frames").value = cfg.min_tonal_frames;
    }
    if (cfg.discovery_amp_threshold != null) {
      document.getElementById("cfg-amp-disc").value = cfg.discovery_amp_threshold;
    }
  } catch {
    // Device may be offline; keep form defaults
  }
}

async function saveDeviceRuntimeConfig() {
  try {
    await api("/api/device/config", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        ml_enabled: document.getElementById("cfg-ml-enabled").checked,
        amp_threshold_start: Number(document.getElementById("cfg-amp-start").value),
        onset_purity_min: Number(document.getElementById("cfg-onset-purity").value),
        onset_low_ratio_max: Number(document.getElementById("cfg-onset-low-ratio").value),
        min_tonal_frames: Number(document.getElementById("cfg-min-tonal-frames").value),
        discovery_amp_threshold: Number(document.getElementById("cfg-amp-disc").value),
      }),
    });
    showToast("マイコン動作設定を保存しました");
    await Promise.all([loadDashboard(), loadDeviceRuntimeConfig()]);
  } catch (e) {
    showToast(e.message, true);
  }
}

async function uploadOtaFirmware(ev) {
  ev.preventDefault();
  const fileInput = document.getElementById("ota-file");
  if (!fileInput.files.length) return;
  if (!confirm("マイコンへファームウェアを無線書き込みし再起動しますか？")) return;
  const form = new FormData();
  form.append("firmware", fileInput.files[0]);
  try {
    await api("/api/device/ota", { method: "POST", body: form });
    showToast("OTA書き込み完了！マイコンを再起動しています...");
    fileInput.value = "";
  } catch (e) {
    showToast(e.message, true);
  }
}

async function init() {
  loadSmartThresholds();
  const [dashData, eventsData] = await Promise.all([
    api("/api/dashboard"),
    api(`/api/events?label_filter=${encodeURIComponent(state.filter)}&limit=${state.limit}`),
  ]);
  state.dashboard = dashData;
  state.prevTotalCount = dashData?.counts?.total ?? null;
  state.events = eventsData.items || [];
  renderDashboard();
  renderEvents();
  loadDeviceRuntimeConfig();

  setInterval(async () => {
    try {
      const prevTotal = state.prevTotalCount;
      await loadDashboard();
      const newTotal = state.dashboard?.counts?.total ?? null;
      state.prevTotalCount = newTotal;
      const isPlayingAudio = [...document.querySelectorAll("audio")].some((a) => !a.paused);
      if (newTotal !== null && prevTotal !== null && newTotal !== prevTotal && !isPlayingAudio && state.selectedIds.size === 0) {
        await loadEvents();
      }
    } catch {
      // silent background refresh
    }
  }, 10000);
}

init();
