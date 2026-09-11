"use strict";

/* ---------------------------------------------------------------------
   Tiny state + API helpers
--------------------------------------------------------------------- */

const app = document.getElementById("app");

const state = {
  screen: "home", // home | datasets | studio | clips
  user: localStorage.getItem("vs_user") || null,
  lang: localStorage.getItem("vs_lang") || "en-in",
  dataset: localStorage.getItem("vs_dataset") || null, // data-type slug, e.g. "conversational", "mixed", "custom"
  viewDataset: null, // dataset slug being viewed on the "clips" screen
  config: null,
  currentPrompt: null,
  customText: "",
};

function humanize(slug) {
  if (!slug) return "";
  return slug.replace(/_/g, " ").replace(/\b\w/g, (c) => c.toUpperCase());
}

const AVATAR_COLORS = ["#7c6cf6", "#45c4b0", "#f0a75c", "#ec6fb0", "#5ba3f5", "#6cd47c"];
function colorFor(name) {
  let h = 0;
  for (let i = 0; i < name.length; i++) h = (h * 31 + name.charCodeAt(i)) >>> 0;
  return AVATAR_COLORS[h % AVATAR_COLORS.length];
}
function initials(name) {
  return name.trim().slice(0, 2).toUpperCase();
}

async function api(path, opts) {
  const res = await fetch(path, opts);
  const data = await res.json().catch(() => ({}));
  if (!res.ok) throw new Error(data.error || `request failed (${res.status})`);
  return data;
}

function fmtMinutes(m) {
  if (m == null) return "0";
  if (m < 1) return m.toFixed(2);
  return m.toFixed(1);
}

let toastTimer = null;
function toast(msg, isError) {
  let el = document.getElementById("toast");
  if (!el) {
    el = document.createElement("div");
    el.id = "toast";
    el.className = "toast";
    document.body.appendChild(el);
  }
  el.textContent = msg;
  el.classList.toggle("error", !!isError);
  el.classList.add("show");
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => el.classList.remove("show"), 2600);
}

/* ---------------------------------------------------------------------
   Bootstrap
--------------------------------------------------------------------- */

async function boot() {
  state.config = await api("/api/config");
  if (state.user && state.dataset) {
    state.screen = "studio";
  } else if (state.user) {
    state.screen = "datasets";
  }
  render();
}

/* ---------------------------------------------------------------------
   Render dispatcher
--------------------------------------------------------------------- */

async function render() {
  app.innerHTML = "";
  app.appendChild(renderBrand());
  if (state.screen === "home") await renderHome();
  else if (state.screen === "datasets") await renderDatasets();
  else if (state.screen === "studio") await renderStudio();
  else if (state.screen === "clips") await renderClips();
  const foot = document.createElement("div");
  foot.className = "footer-note";
  foot.textContent = "Recordings are saved locally in data/generation/recordings/ — nothing leaves this machine.";
  app.appendChild(foot);
}

function renderBrand() {
  const wrap = document.createElement("div");
  wrap.className = "brand";
  wrap.innerHTML = `
    <div class="logo">🎙️</div>
    <div>
      <h1>Voice Studio</h1>
      <div class="sub">Personal voice data collection for ASR fine-tuning</div>
    </div>
  `;
  return wrap;
}

/* ---------------------------------------------------------------------
   Home screen — pick a person
--------------------------------------------------------------------- */

async function renderHome() {
  const stats = await api("/api/stats");
  const g = stats.global;

  const stripWrap = document.createElement("div");
  stripWrap.className = "stat-strip";
  stripWrap.innerHTML = `
    <div class="stat-pill"><div class="value">${fmtMinutes(g.total_minutes)}</div><div class="label">total minutes recorded</div></div>
    <div class="stat-pill"><div class="value">${g.total_clips}</div><div class="label">total clips</div></div>
    <div class="stat-pill"><div class="value">${Object.keys(g.by_user_minutes).length}</div><div class="label">contributors</div></div>
  `;
  app.appendChild(stripWrap);

  const card = document.createElement("div");
  card.className = "card";
  card.innerHTML = `<h2>Who's recording?</h2><div class="section-label" style="margin-top:6px;">no login needed — just pick your name</div>`;
  const grid = document.createElement("div");
  grid.className = "grid";

  const users = (await api("/api/users")).users;
  users.forEach((u) => {
    const mins = g.by_user_minutes[u] || 0;
    const tile = document.createElement("button");
    tile.className = "tile";
    tile.innerHTML = `
      <div class="avatar" style="background:${colorFor(u)}">${initials(u)}</div>
      <div class="name">${escapeHtml(u)}</div>
      <div class="meta">${fmtMinutes(mins)} min recorded</div>
    `;
    tile.onclick = () => {
      state.user = u;
      state.dataset = null;
      localStorage.setItem("vs_user", u);
      localStorage.removeItem("vs_dataset");
      state.screen = "datasets";
      render();
    };
    grid.appendChild(tile);
  });

  const addTile = document.createElement("button");
  addTile.className = "tile";
  addTile.style.alignItems = "center";
  addTile.style.justifyContent = "center";
  addTile.style.textAlign = "center";
  addTile.style.minHeight = "104px";
  addTile.innerHTML = `<div style="font-size:24px;">＋</div><div class="meta">Add person</div>`;
  addTile.onclick = () => promptNewUser();
  grid.appendChild(addTile);

  card.appendChild(grid);
  app.appendChild(card);
}

async function promptNewUser() {
  const name = window.prompt("Your name (this becomes a folder name):");
  if (!name) return;
  try {
    await api("/api/users", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ name: name.trim() }),
    });
    state.user = name.trim();
    localStorage.setItem("vs_user", state.user);
    state.screen = "datasets";
    render();
  } catch (e) {
    toast(e.message, true);
  }
}

/* ---------------------------------------------------------------------
   Datasets screen — pick a language, then pick/create a dataset
   (a dataset = one data type: conversational, news, mixed, custom, …)
--------------------------------------------------------------------- */

const DATA_TYPE_ICONS = {
  mixed: "🎛️",
  custom: "✍️",
  assistant_commands: "🗣️",
  reading_eval: "📖",
  conversational: "💬",
  news: "📰",
  question: "❓",
  instruction: "📋",
};
function dataTypeIcon(dt) {
  return DATA_TYPE_ICONS[dt] || "🗂️";
}

function langDataTypes(lang) {
  const l = state.config.languages.find((x) => x.code === lang);
  return (l && l.data_types) || [];
}
function dataTypeDef(lang, slug) {
  return langDataTypes(lang).find((d) => d.slug === slug);
}
function dataTypeLabel(lang, slug) {
  const d = dataTypeDef(lang, slug);
  return d ? d.label : humanize(slug);
}

async function renderDatasets() {
  app.appendChild(crumbs([
    { label: "Home", onClick: goHome },
    { label: state.user },
  ]));

  const stats = await api("/api/stats");
  const g = stats.global;
  const userMinutes = g.by_user_minutes[state.user] || 0;

  const stripWrap = document.createElement("div");
  stripWrap.className = "stat-strip";
  stripWrap.innerHTML = `
    <div class="stat-pill"><div class="value">${fmtMinutes(userMinutes)}</div><div class="label">${escapeHtml(state.user)}'s minutes</div></div>
  `;
  app.appendChild(stripWrap);

  const card = document.createElement("div");
  card.className = "card";

  const langLabel = document.createElement("div");
  langLabel.className = "section-label";
  langLabel.style.marginTop = "0";
  langLabel.textContent = "Language";
  card.appendChild(langLabel);

  const langWrap = document.createElement("div");
  langWrap.className = "lang-chips";
  state.config.languages.forEach((l) => {
    const customOnly = !l.data_types.some((d) => d.slug !== "custom");
    const chip = document.createElement("button");
    chip.className = "chip" + (l.code === state.lang ? " active" : "");
    chip.textContent = l.label + (customOnly ? " · custom only" : "");
    chip.title = customOnly ? "No prompt bank yet — only custom (pasted text) datasets" : "";
    chip.onclick = () => {
      state.lang = l.code;
      localStorage.setItem("vs_lang", l.code);
      render();
    };
    langWrap.appendChild(chip);
  });
  card.appendChild(langWrap);

  const dsLabel = document.createElement("div");
  dsLabel.className = "section-label";
  dsLabel.textContent = "Dataset (language + data type)";
  card.appendChild(dsLabel);

  const grid = document.createElement("div");
  grid.className = "grid";

  const datasets = (await api(`/api/datasets?user=${encodeURIComponent(state.user)}&lang=${encodeURIComponent(state.lang)}`)).datasets;
  for (const ds of datasets) {
    const slug = ds.data_type || ds.name;
    const def = dataTypeDef(state.lang, slug);
    const tile = document.createElement("button");
    tile.className = "tile";
    const secondaryHtml = ds.note
      ? `<div class="meta" title="${escapeHtml(ds.note)}">📝 ${escapeHtml(ds.note.length > 60 ? ds.note.slice(0, 57) + "…" : ds.note)}</div>`
      : def
      ? `<div class="meta muted" title="${escapeHtml(def.source)}">${escapeHtml(def.source.length > 70 ? def.source.slice(0, 67) + "…" : def.source)}</div>`
      : `<div class="meta muted">no note yet — tap ✎ to add one</div>`;
    const clipsLabel = ds.pool_size != null ? `${ds.clips} / ${ds.pool_size} clips` : `${ds.clips} clips`;
    tile.innerHTML = `
      <div class="row between">
        <div class="avatar avatar-icon">${dataTypeIcon(slug)}</div>
        <div class="tile-actions">
          <span class="icon-btn tiny clips-view-btn" title="View recorded clips">▤</span>
          <span class="icon-btn tiny note-edit-btn" title="Edit note">✎</span>
          <span class="icon-btn tiny delete-btn" title="Delete dataset">🗑</span>
        </div>
      </div>
      <div class="name">${escapeHtml(dataTypeLabel(state.lang, slug))}</div>
      <div class="meta">${fmtMinutes(ds.minutes)} min · ${clipsLabel}</div>
      ${secondaryHtml}
    `;
    tile.querySelector(".note-edit-btn").onclick = (e) => {
      e.stopPropagation();
      editDatasetNote(state.lang, ds.name, ds.note);
    };
    tile.querySelector(".clips-view-btn").onclick = (e) => {
      e.stopPropagation();
      state.viewDataset = ds.name;
      state.screen = "clips";
      render();
    };
    tile.querySelector(".delete-btn").onclick = (e) => {
      e.stopPropagation();
      deleteDataset(state.lang, ds.name);
    };
    tile.onclick = () => {
      state.dataset = ds.name;
      localStorage.setItem("vs_dataset", ds.name);
      state.currentPrompt = null;
      state.screen = "studio";
      render();
    };
    grid.appendChild(tile);
  }

  const addTile = document.createElement("button");
  addTile.className = "tile";
  addTile.style.alignItems = "center";
  addTile.style.justifyContent = "center";
  addTile.style.textAlign = "center";
  addTile.style.minHeight = "104px";
  addTile.innerHTML = `<div style="font-size:24px;">＋</div><div class="meta">New dataset</div>`;
  addTile.onclick = () => renderNewDatasetPicker(card, grid, addTile);
  grid.appendChild(addTile);

  card.appendChild(grid);

  const dtypes = langDataTypes(state.lang);
  if (!dtypes.length || dtypes.every((d) => d.slug === "custom")) {
    const hint = document.createElement("div");
    hint.className = "record-hint";
    hint.style.marginTop = "10px";
    hint.textContent = "No prompt bank for this language yet — new datasets here will be custom (pasted text) only.";
    card.appendChild(hint);
  }

  app.appendChild(card);
}

function renderNewDatasetPicker(card, grid, anchorTile) {
  if (document.getElementById("new-dataset-panel")) return;
  const dtypes = langDataTypes(state.lang);
  const langLabel = state.config.languages.find((l) => l.code === state.lang)?.label || state.lang;

  const panel = document.createElement("div");
  panel.id = "new-dataset-panel";
  panel.className = "new-dataset-panel";
  panel.innerHTML = `<div class="section-label" style="margin:0 0 10px;">Pick a data type for ${escapeHtml(langLabel)}</div>`;

  const dtGrid = document.createElement("div");
  dtGrid.className = "dtype-grid";
  dtypes.forEach((dt) => {
    const opt = document.createElement("button");
    opt.className = "dtype-card";
    const examplesHtml = dt.examples.length
      ? `<ul class="dtype-examples">${dt.examples.map((e) => `<li>${escapeHtml(e)}</li>`).join("")}</ul>`
      : "";
    const poolHtml = dt.pool_size != null
      ? `<div class="dtype-pool">${dt.pool_size} sentence${dt.pool_size === 1 ? "" : "s"} in this pool — that's how many unique clips you can record before it repeats</div>`
      : `<div class="dtype-pool">No fixed pool — you supply the text each time</div>`;
    opt.innerHTML = `
      <div class="dtype-head">
        <span class="dtype-icon">${dataTypeIcon(dt.slug)}</span>
        <span class="dtype-name">${escapeHtml(dt.label)}</span>
      </div>
      <div class="dtype-source">${escapeHtml(dt.source)}</div>
      ${poolHtml}
      ${examplesHtml}
    `;
    opt.onclick = () => createDataset(dt.slug);
    dtGrid.appendChild(opt);
  });
  panel.appendChild(dtGrid);

  card.insertBefore(panel, grid.nextSibling);
}

async function createDataset(dataType) {
  let note = "";
  if (dataType === "custom" || dataType === "mixed") {
    note = window.prompt("Optional note for this dataset (what it's for — e.g. \"eval, held out\"):", "") || "";
  }
  try {
    await api("/api/datasets", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ user: state.user, lang: state.lang, data_type: dataType, note }),
    });
    state.dataset = dataType;
    localStorage.setItem("vs_dataset", dataType);
    state.currentPrompt = null;
    state.screen = "studio";
    render();
  } catch (e) {
    toast(e.message, true);
  }
}

async function editDatasetNote(lang, dataset, currentNote) {
  const note = window.prompt("Note for this dataset (what's it for — eval, mixed with X for training, etc.):", currentNote || "");
  if (note === null) return;
  try {
    await api("/api/dataset-note", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ user: state.user, lang, dataset, note: note.trim() }),
    });
    render();
  } catch (e) {
    toast(e.message, true);
  }
}

async function deleteDataset(lang, dataset) {
  const label = dataTypeLabel(lang, dataset);
  const ok = window.confirm(
    `Delete "${label}"? This permanently removes every recorded clip and the metadata for this dataset from disk. This cannot be undone.`
  );
  if (!ok) return;
  try {
    await api(`/api/datasets?user=${encodeURIComponent(state.user)}&lang=${encodeURIComponent(lang)}&dataset=${encodeURIComponent(dataset)}`, {
      method: "DELETE",
    });
    if (state.dataset === dataset && state.lang === lang) {
      state.dataset = null;
      localStorage.removeItem("vs_dataset");
      state.screen = "datasets"; // the deleted dataset can no longer be rendered as "studio"
    }
    if (state.viewDataset === dataset && state.lang === lang && state.screen === "clips") {
      state.screen = "datasets";
    }
    toast(`Deleted "${label}"`);
    render();
  } catch (e) {
    toast(e.message, true);
  }
}

function goHome() {
  state.screen = "home";
  render();
}

function crumbs(items) {
  const wrap = document.createElement("div");
  wrap.className = "crumbs";
  items.forEach((it, i) => {
    if (i > 0) {
      const sep = document.createElement("span");
      sep.className = "sep";
      sep.textContent = "›";
      wrap.appendChild(sep);
    }
    if (it.onClick) {
      const b = document.createElement("button");
      b.className = "crumb";
      b.textContent = it.label;
      b.onclick = it.onClick;
      wrap.appendChild(b);
    } else {
      const s = document.createElement("span");
      s.className = "current";
      s.textContent = it.label;
      wrap.appendChild(s);
    }
  });
  return wrap;
}

/* ---------------------------------------------------------------------
   Studio screen — the actual recording UI
--------------------------------------------------------------------- */

let mediaRecorder = null;
let recordedChunks = [];
let recordStartTime = 0;
let recordTimerInterval = null;
let lastBlob = null;
let lastBlobUrl = null;

async function renderStudio() {
  app.appendChild(crumbs([
    { label: "Home", onClick: goHome },
    { label: state.user, onClick: () => { state.screen = "datasets"; render(); } },
    { label: `${state.lang} · ${dataTypeLabel(state.lang, state.dataset)}` },
  ]));

  const stats = await api(`/api/stats?user=${encodeURIComponent(state.user)}&lang=${encodeURIComponent(state.lang)}`);
  const g = stats.global;
  const sc = stats.scope || { lang_minutes: 0, lang_clips: 0, datasets: {} };
  state.lastScopeStats = sc;
  const dsStats = sc.datasets[state.dataset] || { minutes: 0, clips: 0, note: "" };

  const clipsValue = dsStats.pool_size != null ? `${dsStats.clips} / ${dsStats.pool_size}` : `${dsStats.clips}`;
  const clipsLabel = dsStats.pool_size != null ? "clips recorded (of pool)" : "clips in this dataset";
  const stripWrap = document.createElement("div");
  stripWrap.className = "stat-strip";
  stripWrap.innerHTML = `
    <div class="stat-pill"><div class="value">${fmtMinutes(dsStats.minutes)}</div><div class="label">minutes in this dataset</div></div>
    <div class="stat-pill"><div class="value">${clipsValue}</div><div class="label">${clipsLabel}</div></div>
    <div class="stat-pill"><div class="value">${fmtMinutes(g.total_minutes)}</div><div class="label">total minutes (everyone)</div></div>
  `;
  app.appendChild(stripWrap);

  const card = document.createElement("div");
  card.className = "card";

  const curLang = state.config.languages.find((l) => l.code === state.lang);
  const dtDef = dataTypeDef(state.lang, state.dataset);
  const headLabel = document.createElement("div");
  headLabel.className = "section-label";
  headLabel.style.marginTop = "0";
  headLabel.textContent = `${curLang ? curLang.label : state.lang} — ${dataTypeLabel(state.lang, state.dataset)}`;
  card.appendChild(headLabel);

  if (dtDef && dtDef.source) {
    const sourceLine = document.createElement("div");
    sourceLine.className = "record-hint";
    sourceLine.style.marginTop = "-2px";
    sourceLine.textContent = dtDef.source;
    card.appendChild(sourceLine);
  }

  const noteRow = document.createElement("div");
  noteRow.className = "row";
  noteRow.style.marginBottom = "6px";
  const noteText = document.createElement("div");
  noteText.className = "record-hint";
  noteText.style.flex = "1";
  noteText.textContent = dsStats.note ? `📝 ${dsStats.note}` : "No note yet for this dataset.";
  noteRow.appendChild(noteText);
  const editNoteBtn = document.createElement("button");
  editNoteBtn.className = "link-btn";
  editNoteBtn.textContent = "edit note";
  editNoteBtn.onclick = () => editDatasetNote(state.lang, state.dataset, dsStats.note);
  noteRow.appendChild(editNoteBtn);
  card.appendChild(noteRow);

  const toolsRow = document.createElement("div");
  toolsRow.className = "row";
  toolsRow.style.marginBottom = "16px";
  const viewClipsBtn = document.createElement("button");
  viewClipsBtn.className = "link-btn";
  viewClipsBtn.textContent = "view clips";
  viewClipsBtn.onclick = () => {
    state.viewDataset = state.dataset;
    state.screen = "clips";
    render();
  };
  toolsRow.appendChild(viewClipsBtn);
  const deleteDatasetBtn = document.createElement("button");
  deleteDatasetBtn.className = "link-btn danger";
  deleteDatasetBtn.textContent = "delete dataset";
  deleteDatasetBtn.onclick = () => deleteDataset(state.lang, state.dataset);
  toolsRow.appendChild(deleteDatasetBtn);
  card.appendChild(toolsRow);

  const body = document.createElement("div");
  body.id = "studio-body";
  card.appendChild(body);

  app.appendChild(card);
  renderStudioBody(card);
}

function isCustomDataset() {
  return state.dataset === "custom";
}

async function renderStudioBody(card) {
  const body = card.querySelector("#studio-body");
  body.innerHTML = "";

  if (!isCustomDataset()) {
    if (!state.currentPrompt) {
      const data = await api(`/api/prompt?user=${encodeURIComponent(state.user)}&lang=${encodeURIComponent(state.lang)}&dataset=${encodeURIComponent(state.dataset)}`);
      state.currentPrompt = data.prompt;
    }
    body.appendChild(renderPromptCard());
  } else {
    body.appendChild(renderCustomTextArea());
  }

  body.appendChild(renderRecordZone());
}

function renderPromptCard() {
  const wrap = document.createElement("div");
  if (!state.currentPrompt) {
    wrap.className = "prompt-card empty";
    wrap.innerHTML = `<div class="text">No prompts left to show. Go back and pick the "Custom" dataset for pasted text, or add sentences to prompts/${state.lang}.json.</div>`;
    return wrap;
  }
  wrap.className = "prompt-card";
  const cat = document.createElement("div");
  cat.style.cssText = "font-size:12px;color:var(--text-faint);text-transform:uppercase;letter-spacing:.08em;margin-bottom:14px;font-weight:700;";
  cat.textContent = state.currentPrompt.category;
  const inner = document.createElement("div");
  inner.style.display = "flex";
  inner.style.flexDirection = "column";
  inner.style.alignItems = "center";
  inner.style.gap = "16px";
  inner.appendChild(cat);
  const text = document.createElement("div");
  text.className = "text";
  text.textContent = state.currentPrompt.text;
  inner.appendChild(text);

  const previewBtn = document.createElement("button");
  previewBtn.className = "icon-btn";
  previewBtn.title = "Hear a synthesized preview before you speak";
  previewBtn.textContent = "🔊";
  previewBtn.onclick = () => speakPreview(state.currentPrompt.text, state.lang);
  inner.appendChild(previewBtn);

  wrap.appendChild(inner);
  return wrap;
}

function renderCustomTextArea() {
  const wrap = document.createElement("div");
  wrap.style.marginTop = "16px";
  const label = document.createElement("div");
  label.className = "record-hint";
  label.style.marginBottom = "8px";
  label.textContent = "Paste a sentence or two (from a news site, a book, or your own words), then record yourself reading it.";
  wrap.appendChild(label);
  const ta = document.createElement("textarea");
  ta.className = "custom-text";
  ta.placeholder = "Type or paste text here…";
  ta.value = state.customText;
  ta.oninput = () => { state.customText = ta.value; };
  wrap.appendChild(ta);
  return wrap;
}

const BCP47 = { "en-in": "en-IN", hi: "hi-IN", "hi-en": "hi-IN" };
function speakPreview(text, lang) {
  if (!("speechSynthesis" in window)) {
    toast("Speech preview isn't supported in this browser", true);
    return;
  }
  const utter = new SpeechSynthesisUtterance(text);
  utter.lang = BCP47[lang] || lang;
  const voices = window.speechSynthesis.getVoices();
  const match = voices.find((v) => v.lang === utter.lang) || voices.find((v) => v.lang && v.lang.startsWith(utter.lang.split("-")[0]));
  if (match) utter.voice = match;
  else toast("No matching system voice found — playing with default voice", false);
  window.speechSynthesis.cancel();
  window.speechSynthesis.speak(utter);
}

function currentPromptText() {
  if (isCustomDataset()) return state.customText.trim();
  return state.currentPrompt ? state.currentPrompt.text : "";
}

function renderRecordZone() {
  const wrap = document.createElement("div");
  wrap.id = "record-zone";
  wrap.className = "record-zone";

  const btn = document.createElement("button");
  btn.id = "record-btn";
  btn.className = "record-btn";
  btn.innerHTML = `<div class="dot"></div>`;
  btn.onclick = toggleRecording;
  wrap.appendChild(btn);

  const timer = document.createElement("div");
  timer.id = "record-timer";
  timer.className = "record-timer";
  wrap.appendChild(timer);

  const hint = document.createElement("div");
  hint.className = "record-hint";
  hint.id = "record-hint";
  hint.textContent = currentPromptText() ? "Tap to start recording, tap again to stop" : "Enter some text above first";
  wrap.appendChild(hint);

  const reviewHolder = document.createElement("div");
  reviewHolder.id = "review-holder";
  wrap.appendChild(reviewHolder);

  return wrap;
}

function clearReview() {
  lastBlob = null;
  if (lastBlobUrl) URL.revokeObjectURL(lastBlobUrl);
  lastBlobUrl = null;
  const holder = document.getElementById("review-holder");
  if (holder) holder.innerHTML = "";
}

const MAX_RECORD_MS = 60000; // safety cap so a stuck stop button can't record forever
let recordingBusy = false; // true while starting up (getUserMedia in flight) or actively recording

async function toggleRecording() {
  const btn = document.getElementById("record-btn");

  if (mediaRecorder && mediaRecorder.state === "recording") {
    try {
      mediaRecorder.stop();
    } catch (e) {
      // already stopping/stopped -- nothing to do
    }
    return;
  }

  if (recordingBusy) return; // a start is already in flight -- ignore the extra tap

  const text = currentPromptText();
  if (!text) {
    toast("Add some text to read before recording", true);
    return;
  }

  recordingBusy = true;
  btn.disabled = true;
  let stream;
  try {
    stream = await navigator.mediaDevices.getUserMedia({ audio: true });
  } catch (e) {
    toast("Microphone access denied or unavailable", true);
    recordingBusy = false;
    btn.disabled = false;
    return;
  }

  const mimeType = ["audio/webm;codecs=opus", "audio/webm", "audio/ogg;codecs=opus"]
    .find((t) => window.MediaRecorder && MediaRecorder.isTypeSupported(t)) || "";

  recordedChunks = [];
  mediaRecorder = mimeType ? new MediaRecorder(stream, { mimeType }) : new MediaRecorder(stream);
  mediaRecorder.ondataavailable = (e) => { if (e.data.size > 0) recordedChunks.push(e.data); };
  mediaRecorder.onstop = () => {
    stream.getTracks().forEach((t) => t.stop());
    clearInterval(recordTimerInterval);
    clearTimeout(maxDurationTimeout);
    recordingBusy = false;
    btn.disabled = false;
    const durationMs = Date.now() - recordStartTime;
    const blob = new Blob(recordedChunks, { type: mediaRecorder.mimeType || "audio/webm" });
    lastBlob = blob;
    lastBlobUrl = URL.createObjectURL(blob);
    btn.classList.remove("recording");
    document.getElementById("record-hint").textContent = "Tap to start recording, tap again to stop";
    showReview(durationMs);
  };

  mediaRecorder.start();
  recordStartTime = Date.now();
  recordingBusy = true;
  btn.disabled = false;
  btn.classList.add("recording");
  document.getElementById("record-hint").textContent = "Recording… tap to stop";
  recordTimerInterval = setInterval(() => {
    const secs = ((Date.now() - recordStartTime) / 1000).toFixed(1);
    document.getElementById("record-timer").textContent = `${secs}s`;
  }, 100);
  const maxDurationTimeout = setTimeout(() => {
    if (mediaRecorder && mediaRecorder.state === "recording") {
      toast(`Auto-stopped at ${MAX_RECORD_MS / 1000}s`, true);
      mediaRecorder.stop();
    }
  }, MAX_RECORD_MS);
}

function showReview(durationMs) {
  const holder = document.getElementById("review-holder");
  holder.innerHTML = "";
  const panel = document.createElement("div");
  panel.className = "review-panel";

  const audio = document.createElement("audio");
  audio.controls = true;
  audio.src = lastBlobUrl;
  panel.appendChild(audio);

  const actions = document.createElement("div");
  actions.className = "review-actions";

  const acceptBtn = document.createElement("button");
  acceptBtn.className = "btn primary";
  acceptBtn.textContent = "✓ Save clip";
  acceptBtn.onclick = () => saveClip(durationMs, acceptBtn);
  actions.appendChild(acceptBtn);

  const redoBtn = document.createElement("button");
  redoBtn.className = "btn ghost";
  redoBtn.textContent = "↺ Re-record";
  redoBtn.onclick = () => { clearReview(); };
  actions.appendChild(redoBtn);

  const discardBtn = document.createElement("button");
  discardBtn.className = "btn danger";
  discardBtn.textContent = "✕ Discard & skip";
  discardBtn.onclick = async () => {
    clearReview();
    if (!isCustomDataset()) {
      state.currentPrompt = null;
      await refreshStudioBody();
    }
  };
  actions.appendChild(discardBtn);

  panel.appendChild(actions);
  document.getElementById("record-timer").textContent = `${(durationMs / 1000).toFixed(1)}s clip ready`;
  holder.appendChild(panel);
}

async function saveClip(durationMs, btnEl) {
  const text = currentPromptText();
  if (!text || !lastBlob) return;
  btnEl.disabled = true;
  btnEl.textContent = "Saving…";
  try {
    const params = new URLSearchParams({
      user: state.user,
      lang: state.lang,
      dataset: state.dataset,
      promptText: text,
      durationMs: String(durationMs),
    });
    if (!isCustomDataset() && state.currentPrompt) {
      params.set("promptId", state.currentPrompt.id);
      params.set("category", state.currentPrompt.category);
    }
    const res = await fetch(`/api/recording?${params.toString()}`, {
      method: "POST",
      headers: { "Content-Type": lastBlob.type || "audio/webm" },
      body: lastBlob,
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || "save failed");

    const dsMinutes = (data.stats.scope.datasets[state.dataset] || {}).minutes || 0;
    toast(`Saved (${data.duration_sec.toFixed(1)}s) — ${dsMinutes.toFixed(1)} min in this dataset`);
    clearReview();
    if (!isCustomDataset()) {
      state.currentPrompt = data.next_prompt;
    } else {
      state.customText = "";
    }
    await refreshStudioBody();
  } catch (e) {
    toast(e.message, true);
    btnEl.disabled = false;
    btnEl.textContent = "✓ Save clip";
  }
}

async function refreshStudioBody() {
  // Cheap full re-render keeps stat pills + prompt bank state in sync.
  // (must go through render() so the app container is cleared first)
  await render();
}

/* ---------------------------------------------------------------------
   Clips screen — table of everything recorded in one dataset
--------------------------------------------------------------------- */

async function renderClips() {
  const dataset = state.viewDataset;
  app.appendChild(crumbs([
    { label: "Home", onClick: goHome },
    { label: state.user, onClick: () => { state.screen = "datasets"; render(); } },
    { label: `${state.lang} · ${dataTypeLabel(state.lang, dataset)} · clips` },
  ]));

  const card = document.createElement("div");
  card.className = "card";

  let data;
  try {
    data = await api(`/api/clips?user=${encodeURIComponent(state.user)}&lang=${encodeURIComponent(state.lang)}&dataset=${encodeURIComponent(dataset)}`);
  } catch (e) {
    toast(e.message, true);
    state.screen = "datasets";
    return render();
  }
  const clips = data.clips;

  const head = document.createElement("div");
  head.className = "section-label";
  head.style.marginTop = "0";
  head.textContent = `${clips.length} clip${clips.length === 1 ? "" : "s"} recorded`;
  card.appendChild(head);

  if (!clips.length) {
    const empty = document.createElement("div");
    empty.className = "empty-state";
    empty.textContent = "No clips recorded in this dataset yet.";
    card.appendChild(empty);
  } else {
    const tableWrap = document.createElement("div");
    tableWrap.className = "table-wrap";
    const table = document.createElement("table");
    table.className = "clips-table";
    table.innerHTML = `<thead><tr><th>#</th><th>Audio</th><th>Text</th><th>Category</th><th>Duration</th><th>Recorded</th></tr></thead>`;
    const tbody = document.createElement("tbody");
    clips.forEach((c) => {
      const tr = document.createElement("tr");
      const recordedAt = (c.recorded_at || "").replace("T", " ");
      tr.innerHTML = `
        <td>${c.index}</td>
        <td></td>
        <td class="clip-text">${escapeHtml(c.text)}</td>
        <td>${escapeHtml(c.category || "—")}</td>
        <td>${c.duration_sec.toFixed(1)}s</td>
        <td>${escapeHtml(recordedAt)}</td>
      `;
      const audio = document.createElement("audio");
      audio.controls = true;
      audio.preload = "none";
      audio.src = c.audio_url;
      tr.children[1].appendChild(audio);
      tbody.appendChild(tr);
    });
    table.appendChild(tbody);
    tableWrap.appendChild(table);
    card.appendChild(tableWrap);
  }

  app.appendChild(card);
}

/* ---------------------------------------------------------------------
   Utils
--------------------------------------------------------------------- */

function escapeHtml(s) {
  const d = document.createElement("div");
  d.textContent = s;
  return d.innerHTML;
}

if (window.speechSynthesis) {
  window.speechSynthesis.onvoiceschanged = () => {};
}

boot();
