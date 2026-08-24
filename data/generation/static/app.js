"use strict";

/* ---------------------------------------------------------------------
   Tiny state + API helpers
--------------------------------------------------------------------- */

const app = document.getElementById("app");

const state = {
  screen: "home", // home | projects | studio
  user: localStorage.getItem("vs_user") || null,
  project: localStorage.getItem("vs_project") || null,
  lang: localStorage.getItem("vs_lang") || "en-in",
  mode: "prompted", // prompted | custom
  split: localStorage.getItem("vs_split") || "train", // only meaningful for languages with splits
  config: null,
  currentPrompt: null,
  customText: "",
};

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
  if (state.user && state.project) {
    state.screen = "studio";
  } else if (state.user) {
    state.screen = "projects";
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
  else if (state.screen === "projects") await renderProjects();
  else if (state.screen === "studio") await renderStudio();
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
      state.project = null;
      localStorage.setItem("vs_user", u);
      localStorage.removeItem("vs_project");
      state.screen = "projects";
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
    state.screen = "projects";
    render();
  } catch (e) {
    toast(e.message, true);
  }
}

/* ---------------------------------------------------------------------
   Projects screen — pick / create a recording project
--------------------------------------------------------------------- */

async function renderProjects() {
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
  card.innerHTML = `<h2>Recording projects</h2><div class="section-label" style="margin-top:6px;">group your sessions by project — e.g. "daily-2026", "phrases", "read-aloud"</div>`;

  const grid = document.createElement("div");
  grid.className = "grid";

  const projects = (await api(`/api/projects?user=${encodeURIComponent(state.user)}`)).projects;
  for (const p of projects) {
    const tile = document.createElement("button");
    tile.className = "tile";
    tile.innerHTML = `
      <div class="avatar" style="background:linear-gradient(135deg,#45c4b0,#7c6cf6)">📁</div>
      <div class="name">${escapeHtml(p)}</div>
      <div class="meta">open project</div>
    `;
    tile.onclick = () => {
      state.project = p;
      localStorage.setItem("vs_project", p);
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
  addTile.innerHTML = `<div style="font-size:24px;">＋</div><div class="meta">New project</div>`;
  addTile.onclick = () => promptNewProject();
  grid.appendChild(addTile);

  card.appendChild(grid);
  app.appendChild(card);
}

async function promptNewProject() {
  const name = window.prompt("Project name (e.g. \"daily\", \"news-read\"):");
  if (!name) return;
  try {
    await api("/api/projects", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ user: state.user, project: name.trim() }),
    });
    state.project = name.trim();
    localStorage.setItem("vs_project", state.project);
    state.screen = "studio";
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
    { label: state.user, onClick: () => { state.screen = "projects"; render(); } },
    { label: state.project },
  ]));

  const stats = await api(`/api/stats?user=${encodeURIComponent(state.user)}&project=${encodeURIComponent(state.project)}`);
  const g = stats.global;
  const sc = stats.scope || { project_minutes: 0, project_clips: 0 };
  state.lastScopeStats = sc;

  const stripWrap = document.createElement("div");
  stripWrap.className = "stat-strip";
  stripWrap.innerHTML = `
    <div class="stat-pill"><div class="value">${fmtMinutes(sc.project_minutes)}</div><div class="label">minutes in this project</div></div>
    <div class="stat-pill"><div class="value">${sc.project_clips}</div><div class="label">clips in this project</div></div>
    <div class="stat-pill"><div class="value">${fmtMinutes(g.total_minutes)}</div><div class="label">total minutes (everyone)</div></div>
  `;
  app.appendChild(stripWrap);

  const card = document.createElement("div");
  card.className = "card";

  // language chips
  const langLabel = document.createElement("div");
  langLabel.className = "section-label";
  langLabel.style.marginTop = "0";
  langLabel.textContent = "Language";
  card.appendChild(langLabel);

  const langWrap = document.createElement("div");
  langWrap.className = "lang-chips";
  state.config.languages.forEach((l) => {
    const chip = document.createElement("button");
    chip.className = "chip" + (l.code === state.lang ? " active" : "") + (!l.enabled ? " disabled" : "");
    chip.textContent = l.label + (l.enabled ? "" : " · soon");
    chip.title = l.enabled ? "" : "No prompt bank yet — you can still use custom text mode";
    chip.onclick = () => {
      state.lang = l.code;
      localStorage.setItem("vs_lang", l.code);
      if (!l.enabled) state.mode = "custom";
      if (l.splits && l.splits.length && !l.splits.includes(state.split)) {
        state.split = l.splits[0];
        localStorage.setItem("vs_split", state.split);
      }
      state.currentPrompt = null;
      clearReview();
      render(); // full re-render so the chip highlight itself updates too
    };
    langWrap.appendChild(chip);
  });
  card.appendChild(langWrap);

  // split toggle (only for languages whose prompt bank is split into
  // train/eval tracks with deliberately distinct vocabulary — recording
  // goes into a physically separate folder per split from the start)
  const curLang = state.config.languages.find((l) => l.code === state.lang);
  if (curLang && curLang.splits && curLang.splits.length) {
    const splitLabel = document.createElement("div");
    splitLabel.className = "section-label";
    splitLabel.textContent = "Split";
    card.appendChild(splitLabel);

    const splitWrap = document.createElement("div");
    splitWrap.className = "mode-toggle";
    const splitIcons = { train: "🏋️ Train (fine-tuning data)", eval: "🧪 Eval (held-out, don't reuse train text)" };
    curLang.splits.forEach((s) => {
      const chip = document.createElement("button");
      chip.className = "chip" + (state.split === s ? " active" : "");
      chip.textContent = splitIcons[s] || s;
      chip.onclick = () => {
        state.split = s;
        localStorage.setItem("vs_split", s);
        state.currentPrompt = null;
        clearReview();
        render();
      };
      splitWrap.appendChild(chip);
    });
    card.appendChild(splitWrap);

    const sc = state.lastScopeStats;
    if (sc && sc.by_lang_split_minutes) {
      const trainM = sc.by_lang_split_minutes[`${state.lang}:train`] || 0;
      const evalM = sc.by_lang_split_minutes[`${state.lang}:eval`] || 0;
      const hint = document.createElement("div");
      hint.className = "record-hint";
      hint.style.marginTop = "8px";
      hint.textContent = `Recorded so far — train: ${fmtMinutes(trainM)} min · eval: ${fmtMinutes(evalM)} min`;
      card.appendChild(hint);
    }
  }

  // mode toggle
  const modeLabel = document.createElement("div");
  modeLabel.className = "section-label";
  modeLabel.textContent = "Text source";
  card.appendChild(modeLabel);

  const modeWrap = document.createElement("div");
  modeWrap.className = "mode-toggle";
  const curLangEnabled = state.config.languages.find((l) => l.code === state.lang)?.enabled;
  if (!curLangEnabled && state.mode === "prompted") state.mode = "custom";
  [
    { id: "prompted", label: "📰 Prompted (news & conversational)" },
    { id: "custom", label: "✍️ Custom / pasted text" },
  ].forEach((m) => {
    const chip = document.createElement("button");
    const disabled = m.id === "prompted" && !curLangEnabled;
    chip.className = "chip" + (state.mode === m.id ? " active" : "") + (disabled ? " disabled" : "");
    chip.textContent = m.label;
    chip.disabled = disabled;
    chip.onclick = () => {
      state.mode = m.id;
      state.currentPrompt = null;
      clearReview();
      render(); // full re-render so the chip highlight itself updates too
    };
    modeWrap.appendChild(chip);
  });
  card.appendChild(modeWrap);

  const body = document.createElement("div");
  body.id = "studio-body";
  card.appendChild(body);

  app.appendChild(card);
  renderStudioBody(card, sc);
}

async function renderStudioBody(card) {
  const body = card.querySelector("#studio-body");
  body.innerHTML = "";

  if (state.mode === "prompted") {
    if (!state.currentPrompt) {
      const data = await api(`/api/prompt?user=${encodeURIComponent(state.user)}&project=${encodeURIComponent(state.project)}&lang=${encodeURIComponent(state.lang)}&mode=prompted&split=${encodeURIComponent(state.split)}`);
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
    wrap.innerHTML = `<div class="text">No prompts available for this language yet. Switch to "Custom / pasted text" mode, or add sentences to prompts/${state.lang}.json.</div>`;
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
  if (state.mode === "custom") return state.customText.trim();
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
    if (state.mode === "prompted") {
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
      project: state.project,
      lang: state.lang,
      mode: state.mode,
      split: state.split,
      promptText: text,
      durationMs: String(durationMs),
    });
    if (state.mode === "prompted" && state.currentPrompt) {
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

    toast(`Saved (${data.duration_sec.toFixed(1)}s) — ${data.stats.scope.project_minutes.toFixed(1)} min in this project`);
    clearReview();
    if (state.mode === "prompted") {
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
