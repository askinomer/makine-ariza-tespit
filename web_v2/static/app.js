"use strict";
const $ = (s, el = document) => el.querySelector(s);
const $$ = (s, el = document) => [...el.querySelectorAll(s)];
const NF = {};
const nf = (d) => (NF[d] ||= new Intl.NumberFormat("tr-TR", { minimumFractionDigits: d, maximumFractionDigits: d }));
const fmt = (v, d = 3) => (v == null || Number.isNaN(v) ? "—" : nf(d).format(v));
const pct = (v, d = 1) => (v == null || Number.isNaN(v) ? "—" : "%" + nf(d).format(v * 100));
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const clamp = (x, a, b) => Math.max(a, Math.min(b, x));
const NA = '<span class="na">henüz ölçülmedi</span>';

const S = { info: null, src: null, snr: null, data: null, uploads: [], req: 0, cam: false, aeView: "in", results: null };
const CLS_TR = { normal: "Sağlıklı", outer: "Dış bilezik", inner: "İç bilezik", cage: "Kafes kırığı", compound: "Birleşik iç-dış" };
const CLS_COL = { normal: "#3d7a50", outer: "#2c5f8d", inner: "#b0632d", cage: "#7a5aa0", compound: "#c4a35a" };
const RESULT_TR = {
  normal: ["Rulman sağlıklı görünüyor", "Kayıtta modelin tanıdığı arızalardan birine rastlanmadı."],
  outer: ["Dış bilezikte arıza", "Rulmanın dış halkasında hasar belirtisi var. Rulmanın kontrol edilmesi önerilir."],
  inner: ["İç bilezikte arıza", "Mile oturan iç halkada hasar belirtisi var. Rulmanın kontrol edilmesi önerilir."],
  cage: ["Kafes kırığı", "Bilyaları arasında tutan kafeste hasar belirtisi var. Rulmanın kontrol edilmesi önerilir."],
  compound: ["İç ve dış bilezikte arıza", "İki halkada birden hasar belirtisi var. Rulmanın kontrol edilmesi önerilir."],
};
const UNSURE_TR = {
  ood: "Bu ses, modelin öğrendiği rulman seslerine benzemiyor. Yanlış teşhis koymamak için sonuç verilmedi.",
  low_confidence: "Model hiçbir sonuca yeterince ihtimal vermedi.",
  window_disagreement: "Kaydın farklı bölümleri farklı sonuçlara işaret ediyor.",
};
const UNSURE_DEFAULT = "Kullandığımız iki model bu kayıtta aynı fikirde değil.";
const prob = (v) => (v > 0.995 ? ">%99" : v < 0.005 ? "<%1" : pct(v, 0));
const MODEL_TR = { cnn: "Özel CNN", cnn_aug: "Özel CNN + artırma", resnet18: "ResNet18", resnet18_aug: "ResNet18 + artırma", ae: "CNN autoencoder", iforest: "Isolation Forest" };

async function api(p, o) {
  const r = await fetch(p, o);
  let b = {};
  try { b = await r.json(); } catch (_) { /* */ }
  if (!r.ok) throw new Error(b.error || `Sunucu hatası (${r.status})`);
  return b;
}
let tt;
function toast(m) { const t = $("#toast"); t.textContent = m; t.hidden = false; clearTimeout(tt); tt = setTimeout(() => (t.hidden = true), 5000); }

/* ---------- renk ölçekleri ve tuval ---------- */
function makeLUT(stops) {
  const rgb = stops.map(([t, h]) => [t, parseInt(h.slice(1, 3), 16), parseInt(h.slice(3, 5), 16), parseInt(h.slice(5, 7), 16)]);
  const lut = new Uint8ClampedArray(768);
  for (let i = 0; i < 256; i++) {
    const t = i / 255; let k = 0;
    while (k < rgb.length - 2 && t > rgb[k + 1][0]) k++;
    const a = rgb[k], b = rgb[k + 1], u = clamp((t - a[0]) / (b[0] - a[0]), 0, 1);
    for (let c = 0; c < 3; c++) lut[i * 3 + c] = a[c + 1] + (b[c + 1] - a[c + 1]) * u;
  }
  return lut;
}
const LUT_SPEC = makeLUT([[0, "#ffffff"], [0.2, "#e6eef6"], [0.48, "#a3c0da"], [0.74, "#41729f"], [1, "#122d49"]]);
const LUT_ERR = makeLUT([[0, "#ffffff"], [0.18, "#fcece2"], [0.45, "#f1ab86"], [0.72, "#cc5236"], [1, "#6e1b10"]]);
function sizeCanvas(cv) {
  const r = cv.getBoundingClientRect(), d = window.devicePixelRatio || 1;
  const W = Math.max(1, Math.round(r.width * d)), H = Math.max(1, Math.round(r.height * d));
  if (cv.width !== W || cv.height !== H) { cv.width = W; cv.height = H; }
  const ctx = cv.getContext("2d"); ctx.setTransform(d, 0, 0, d, 0, 0);
  return { ctx, w: r.width, h: r.height };
}
function heatImage(mat, lo, hi, lut, overlay) {
  const H = mat.length, W = mat[0].length, c = document.createElement("canvas");
  c.width = W; c.height = H;
  const g = c.getContext("2d"), img = g.createImageData(W, H), sp = hi - lo || 1;
  for (let y = 0; y < H; y++) {
    const row = mat[H - 1 - y], ov = overlay ? overlay[H - 1 - y] : null;
    for (let x = 0; x < W; x++) {
      const k = (clamp((row[x] - lo) / sp, 0, 1) * 255) | 0, o = (y * W + x) * 4;
      let r = lut[k * 3], gg = lut[k * 3 + 1], b = lut[k * 3 + 2];
      if (ov) { const a = clamp(ov[x], 0, 1) * 0.7; r = r * (1 - a) + 214 * a; gg = gg * (1 - a) + 80 * a; b = b * (1 - a) + 40 * a; }
      img.data[o] = r; img.data[o + 1] = gg; img.data[o + 2] = b; img.data[o + 3] = 255;
    }
  }
  g.putImageData(img, 0, 0);
  return c;
}
const MARG = { l: 60, r: 14, t: 8, b: 22 };
function freqTicks(nMels, melHz) {
  const out = [];
  for (const f of [250, 500, 1000, 2000, 4000, 8000, 16000]) {
    let i = melHz.findIndex((h) => h >= f);
    if (i < 0) i = melHz.length - 1;
    out.push({ f, pos: i + 0.5 });
  }
  return out;
}
function drawHeat(cv, mat, lo, hi, lut, opts = {}) {
  const { ctx, w, h } = sizeCanvas(cv);
  ctx.clearRect(0, 0, w, h);
  if (!mat) return;
  const pw = w - MARG.l - MARG.r, ph = h - MARG.t - MARG.b;
  ctx.imageSmoothingEnabled = true;
  ctx.drawImage(heatImage(mat, lo, hi, lut, opts.overlay), MARG.l, MARG.t, pw, ph);
  ctx.strokeStyle = "#d6d1c5"; ctx.strokeRect(MARG.l + .5, MARG.t + .5, pw - 1, ph - 1);
  const M = mat.length, T = mat[0].length, dur = T * opts.spf;
  ctx.fillStyle = "#7a8089"; ctx.font = "11px -apple-system, sans-serif"; ctx.textAlign = "right"; ctx.textBaseline = "middle";
  for (const t of freqTicks(M, opts.melHz || [])) {
    const y = MARG.t + ph - (t.pos / M) * ph;
    if (y > MARG.t + 5) ctx.fillText(t.f >= 1000 ? `${t.f / 1000} kHz` : `${t.f} Hz`, MARG.l - 7, y);
  }
  ctx.textAlign = "center"; ctx.textBaseline = "alphabetic";
  for (let s = 0; s <= dur + 1e-6; s += dur > 6 ? 1 : 0.5) ctx.fillText(nf(0).format(s), MARG.l + (s / dur) * pw, h - 6);
  if (opts.windows) {
    ctx.save(); ctx.setLineDash([3, 3]); ctx.strokeStyle = "rgba(30,34,39,.35)";
    let last = -1;
    for (const s of opts.windows) {
      if (s <= 0 || s - last < 0.5) { last = Math.max(last, s); continue; }
      const x = Math.round(MARG.l + (s / dur) * pw) + .5;
      ctx.beginPath(); ctx.moveTo(x, MARG.t); ctx.lineTo(x, MARG.t + ph); ctx.stroke(); last = s;
    }
    ctx.restore();
  }
}

/* ---------- başlangıç ---------- */
async function init() {
  bind();
  try { S.info = await api("/api/info"); } catch (e) { toast(e.message); return; }
  loadResults();
  if (!S.info.ready) {
    const b = $("#banner"); b.hidden = false;
    b.textContent = "Model paketi bulunamadı (checkpoints_v2/bundle). Arayüz analiz yapmaz ve skor göstermez; README'deki V2 adımlarıyla paketi oluşturun.";
    $("#drop").hidden = true; $$(".try").forEach((x) => (x.hidden = true));
    return;
  }
  $$("[data-examples]").forEach((b) => (b.innerHTML = S.info.examples.map((e) =>
    `<button type="button" class="chip" data-src="${esc(e.id)}">${esc(CLS_TR[e.label])}</button>`).join("")));
  renderMeta();
  const q = new URLSearchParams(location.search);
  const ex = S.info.examples.find((e) => e.label === q.get("ornek"));
  if (["10", "20"].includes(q.get("gurultu"))) {
    S.snr = q.get("gurultu");
    $$("#snr-seg button").forEach((x) => x.classList.toggle("on", x.dataset.snr === S.snr));
  }
  if (ex) select(ex.id);
}
function openTab(name) {
  $$(".tabs button").forEach((x) => x.classList.toggle("on", x.dataset.tab === name));
  $$(".tab").forEach((t) => t.classList.toggle("on", t.id === `tab-${name}`));
  requestAnimationFrame(() => { drawWave(); drawTech(); });
}

function bind() {
  $$(".tabs button").forEach((b) => b.addEventListener("click", () => { history.replaceState(null, "", `#${b.dataset.tab}`); openTab(b.dataset.tab); }));
  if (["teknik", "sonuclar", "teshis"].includes(location.hash.slice(1))) openTab(location.hash.slice(1));
  document.addEventListener("click", (e) => { const b = e.target.closest(".chip"); if (b) select(b.dataset.src); });
  $("#again").addEventListener("click", showStart);
  $(".brand").addEventListener("click", () => { history.replaceState(null, "", "#teshis"); openTab("teshis"); showStart(); });
  $("#snr-seg").addEventListener("click", (e) => {
    const b = e.target.closest("button"); if (!b) return;
    S.snr = b.dataset.snr || null;
    $$("#snr-seg button").forEach((x) => x.classList.toggle("on", x === b));
    if (S.src) { setAudio(); analyze(); }
  });
  $("#cam-seg").addEventListener("click", (e) => {
    const b = e.target.closest("button"); if (!b) return;
    S.cam = b.dataset.cam === "1"; $$("#cam-seg button").forEach((x) => x.classList.toggle("on", x === b)); drawTech();
  });
  $("#ae-seg").addEventListener("click", (e) => {
    const b = e.target.closest("button"); if (!b) return;
    S.aeView = b.dataset.v; $$("#ae-seg button").forEach((x) => x.classList.toggle("on", x === b)); drawTech();
  });
  $("#play").addEventListener("click", () => { const a = $("#audio"); if (!a.src) return; a.paused ? a.play().catch(() => toast("Ses oynatılamadı.")) : a.pause(); });
  const a = $("#audio");
  let raf = 0;
  const tick = () => { drawWave(); updTime(); if (!a.paused) raf = requestAnimationFrame(tick); };
  a.addEventListener("play", () => { $("#play").classList.add("playing"); cancelAnimationFrame(raf); raf = requestAnimationFrame(tick); });
  a.addEventListener("pause", () => { $("#play").classList.remove("playing"); tick(); });
  a.addEventListener("loadedmetadata", updTime);
  $(".wave-box").addEventListener("click", (e) => {
    const r = e.currentTarget.getBoundingClientRect(), f = (e.clientX - r.left) / r.width;
    if (Number.isFinite(a.duration)) { a.currentTime = f * a.duration; tick(); }
  });
  const drop = $("#drop");
  $("#file").addEventListener("change", (e) => { upload(e.target.files[0]); e.target.value = ""; });
  ["dragenter", "dragover"].forEach((t) => drop.addEventListener(t, (e) => { e.preventDefault(); drop.classList.add("over"); }));
  ["dragleave", "drop"].forEach((t) => drop.addEventListener(t, () => drop.classList.remove("over")));
  drop.addEventListener("drop", (e) => { e.preventDefault(); upload(e.dataTransfer.files[0]); });
  window.addEventListener("dragover", (e) => e.preventDefault());
  window.addEventListener("drop", (e) => { e.preventDefault(); if (!drop.contains(e.target) && e.dataTransfer.files[0]) { openTab("teshis"); upload(e.dataTransfer.files[0]); } });
  let rt; window.addEventListener("resize", () => { clearTimeout(rt); rt = setTimeout(() => { drawWave(); drawTech(); }, 80); });
}

function showStart(msg) {
  S.req++; S.src = null; S.data = null;
  $("#audio").pause(); $("#busy").hidden = true;
  $("#result").hidden = true; $("#start").hidden = false;
  $("#tech-body").hidden = true; $("#tech-empty").hidden = false;
  const er = $("#start-err"), t = typeof msg === "string" ? msg : "";
  er.textContent = t; er.hidden = !t;
}
function select(src) {
  S.src = src; S.data = null;
  $$(".chip").forEach((b) => b.classList.toggle("on", b.dataset.src === src));
  const ex = S.info.examples.find((e) => e.id === src), up = S.uploads.find((u) => u.src === src);
  $("#start").hidden = true; $("#result").hidden = false;
  $("#rec-kind").textContent = ex ? "Örnek kayıt" : "Yüklediğiniz kayıt";
  $("#rec-title").textContent = ex ? ex.label_tr : up ? up.name : "";
  setAudio(); analyze();
}
function setAudio() { const a = $("#audio"); a.pause(); a.src = `/api/audio?src=${encodeURIComponent(S.src)}&snr=${S.snr || ""}`; a.load(); }
function updTime() {
  const a = $("#audio"), m = (s) => `${Math.floor(s / 60)}:${String(Math.floor(s % 60)).padStart(2, "0")}`;
  const d = Number.isFinite(a.duration) ? a.duration : (S.data ? S.data.duration : 0);
  $("#time").textContent = `${m(a.currentTime || 0)} / ${m(d || 0)}`;
}
async function upload(file) {
  if (!file) return;
  if (!S.info || !S.info.ready) return;
  if (file.size > 40 * 1024 * 1024) { showStart("Dosya çok büyük. En fazla 40 MB yükleyebilirsiniz."); return; }
  $("#drop").classList.add("sending");
  try {
    const r = await fetch(`/api/upload?name=${encodeURIComponent(file.name)}`, { method: "POST", body: file });
    const j = await r.json().catch(() => ({}));
    if (!r.ok) throw new Error(j.error || "Yükleme başarısız.");
    S.uploads = [j];
    select(j.src);
  } catch (e) { showStart(e.message); }
  finally { $("#drop").classList.remove("sending"); }
}
async function analyze() {
  const id = ++S.req;
  $("#busy").hidden = false; $("#outcome").classList.toggle("loading", !!S.data); $("#outcome").hidden = !S.data;
  try {
    const d = await api(`/api/analyze?src=${encodeURIComponent(S.src)}&snr=${S.snr || ""}`);
    if (id !== S.req) return;
    S.data = d; $("#outcome").hidden = false; render();
  } catch (e) {
    if (id === S.req) showStart(e.message);
  } finally { if (id === S.req) { $("#outcome").classList.remove("loading"); $("#busy").hidden = true; } }
}

/* ---------- teşhis ---------- */
function render() {
  const d = S.data, r = d.result, ex = d.example, m = d.meta, unsure = r.decision === "uncertain";
  const order = S.info.classes, sorted = [...order].sort((a, b) => r.probs[b] - r.probs[a]);
  const top = sorted[0], second = sorted[1], cls = unsure ? null : r.decision === "normal" ? "normal" : order[r.class_index];

  // sonuç
  $("#verdict").className = `verdict-card ${r.decision}`;
  $("#bearing").setAttribute("class", `bearing f-${cls || "none"}`);
  $("#v-label").textContent = unsure ? "Kesin bir şey söyleyemiyoruz" : RESULT_TR[cls][0];
  let why = unsure ? UNSURE_TR[r.reason] || UNSURE_DEFAULT : RESULT_TR[cls][1];
  if (!unsure && r.probs[second] >= 0.15) why += ` İkinci ihtimal: ${CLS_TR[second].toLocaleLowerCase("tr")} (${prob(r.probs[second])}).`;
  if (d.snr) why += ` Kayda ${d.snr} dB SNR gürültü eklendi.`;
  $("#v-reason").textContent = why;
  $("#v-conf").hidden = unsure;
  $("#v-pct").textContent = unsure ? "" : prob(r.probs[cls]);
  $("#probs-box").hidden = unsure;
  $("#probs").innerHTML = order.map((c) => `<div class="prob ${c === top ? "lead " + (c === "normal" ? "normal" : "fault") : ""}">
    <span>${CLS_TR[c]}</span><span class="bar"><i style="width:${(r.probs[c] * 100).toFixed(1)}%"></i></span><span class="v">${prob(r.probs[c])}</span></div>`).join("");
  $("#notes").innerHTML = ex ? "" : '<div class="note">Model tek bir test düzeneğinin rulman sesleriyle eğitildi. Başka bir makine, mikrofon veya ortamda yanılabilir; kesin teşhis için rulmanı kontrol ettirin.</div>';

  // teknik detay
  $("#tech-empty").hidden = true; $("#tech-body").hidden = false;
  $("#tech-title").textContent = ex ? `Örnek: ${ex.label_tr}` : d.name;
  const meta = [d.name, `${fmt(m.duration, 1)} sn`, `${m.orig_sr.toLocaleString("tr-TR")} Hz`, `${m.channels} kanal`, m.format, `${fmt(m.size_bytes / 1048576, 1)} MB`];
  if (ex) meta.push(`${ex.rpm} rpm`, `%${ex.load} yük`);
  $("#rec-meta").textContent = meta.join(" · ");
  $("#tech-reason").textContent = [`${r.label_tr}. ${r.reason_tr}`, ...d.notes].join(" ");

  const g = r.gates;
  const rows = [
    ["En yüksek olasılık", null, `${CLS_TR[r.top_class]} ${fmt(r.confidence, 3)}`],
    ["Alan içi ses", r.ood.score <= r.ood.threshold, `${r.ood.method} ${fmt(r.ood.score, 2)} ≤ ${fmt(r.ood.threshold, 2)}`],
    ["Kalibre güven", r.confidence >= g.min_confidence, `${fmt(r.confidence, 3)} ≥ ${fmt(g.min_confidence, 2)}`],
    ["Pencere uyumu", g.window_agreement >= g.min_window_agreement, `${pct(g.window_agreement, 0)} ≥ ${pct(g.min_window_agreement, 0)}`],
    [`Autoencoder (${g.ae_rule === "none" ? "yalnızca bilgi" : "kural: " + (g.ae_rule === "normal_only" ? "sağlıklı kararını denetler" : "iki yönlü")})`,
      g.ae_rule === "none" ? null : !(r.ae.score > r.ae.threshold && r.top_class === "normal") && !(g.ae_rule === "both" && r.ae.score <= r.ae.threshold && r.top_class !== "normal"),
      `${fmt(r.ae.score, 3)} ${r.ae.score > r.ae.threshold ? ">" : "≤"} ${fmt(r.ae.threshold, 3)}`],
    ["Isolation Forest (bilgi)", null, `${fmt(r.iforest.score, 3)} ${r.iforest.score > r.iforest.threshold ? ">" : "≤"} ${fmt(r.iforest.threshold, 3)}`],
  ];
  $("#checks").innerHTML = rows.map(([n, ok, v]) => `<tr><td class="st ${ok === null ? "info" : ok ? "pass" : "fail"}">${ok === null ? "·" : ok ? "✓" : "✗"}</td><td>${n}</td><td class="num">${v}</td></tr>`).join("");

  const nb = $("#noise-box");
  if (d.clean_result) {
    nb.hidden = false;
    const c = d.clean_result;
    const row = (k, a, b) => `<tr><td>${k}</td><td>${a}</td><td>${b}</td></tr>`;
    $("#noise-table").innerHTML = `<thead><tr><th></th><th>Temiz</th><th>+${d.snr} dB SNR</th></tr></thead><tbody>` +
      row("Karar", esc(c.label_tr), esc(r.label_tr)) + row("En yüksek skor", `${CLS_TR[c.top_class]} ${fmt(c.confidence, 3)}`, `${CLS_TR[r.top_class]} ${fmt(r.confidence, 3)}`) +
      row("Alan dışı skoru", fmt(c.ood.score, 2), fmt(r.ood.score, 2)) + row("AE skoru / eşik", `${fmt(c.ae.score, 3)} / ${fmt(c.ae.threshold, 3)}`, `${fmt(r.ae.score, 3)} / ${fmt(r.ae.threshold, 3)}`) + "</tbody>";
  } else nb.hidden = true;

  drawWave(); updTime(); drawTech();
}

function drawWave() {
  const d = S.data, { ctx, w, h } = sizeCanvas($("#wave"));
  ctx.clearRect(0, 0, w, h);
  if (!d) return;
  const { min, max } = d.envelope, n = min.length, a = $("#audio");
  let amp = 1e-9; for (let i = 0; i < n; i++) amp = Math.max(amp, Math.abs(min[i]), Math.abs(max[i]));
  const dur = Number.isFinite(a.duration) && a.duration > 0 ? a.duration : d.duration, p = dur ? (a.currentTime || 0) / dur : 0;
  const mid = h / 2, k = (h / 2 - 2) / amp, cols = Math.floor(w), pl = new Path2D(), rs = new Path2D();
  for (let c = 0; c < cols; c++) {
    const i0 = Math.floor((c / cols) * n), i1 = Math.max(i0 + 1, Math.floor(((c + 1) / cols) * n));
    let lo = Infinity, hi = -Infinity;
    for (let i = i0; i < i1; i++) { lo = Math.min(lo, min[i]); hi = Math.max(hi, max[i]); }
    (c / cols < p ? pl : rs).rect(c, mid - hi * k, 0.75, Math.max(1, (hi - lo) * k));
  }
  ctx.fillStyle = "#2c5f8d"; ctx.fill(pl); ctx.fillStyle = "#bfc9d3"; ctx.fill(rs);
}

/* ---------- teknik ---------- */
function drawTech() {
  const d = S.data;
  if (!d || !$("#tab-teknik").classList.contains("on")) return;
  const r = d.result, X = r.explain, spf = X.sec_per_frame;
  $("#clf-dims").textContent = `· ${X.clf_n_mels} mel × ${X.clf_logmel[0].length} adım; pencere ${X.clf_n_mels}×${Math.round(r.window_len_s / spf)} (≈${fmt(r.window_len_s, 1)} sn, %50 örtüşme)`;
  drawHeat($("#clf-plot canvas"), X.clf_logmel, X.clf_range[0], X.clf_range[1], LUT_SPEC,
    { spf, melHz: S.info.mel_hz[String(X.clf_n_mels)], windows: r.window_starts_s, overlay: S.cam ? X.gradcam : null });
  // pencere tahminleri: yığılmış çubuklar
  const { ctx, w, h } = sizeCanvas($("#win-plot canvas"));
  ctx.clearRect(0, 0, w, h);
  const pw = w - MARG.l - MARG.r, ph = h - 10 - 22, dur = d.duration;
  r.window_probs.forEach((pr, i) => {
    const s = r.window_starts_s[i], x0 = MARG.l + (s / dur) * pw, x1 = MARG.l + ((s + r.window_len_s) / dur) * pw;
    const bw = (x1 - x0) / r.window_probs.length * 1.6, xc = (x0 + x1) / 2 - bw / 2;
    let y = 10 + ph;
    S.info.classes.forEach((c, j) => { const hh = pr[j] * ph; ctx.fillStyle = CLS_COL[c]; ctx.fillRect(xc, y - hh, bw, hh); y -= hh; });
  });
  ctx.fillStyle = "#7a8089"; ctx.font = "11px -apple-system, sans-serif"; ctx.textAlign = "right";
  ctx.fillText("olasılık", MARG.l - 7, 10 + ph / 2);
  ctx.textAlign = "center";
  for (let s = 0; s <= dur + 1e-6; s += dur > 6 ? 1 : 0.5) ctx.fillText(nf(0).format(s), MARG.l + (s / dur) * pw, h - 6);
  $("#win-dims").textContent = `· ${r.window_probs.length} pencere; çubuklar pencere merkezlerinde, sıcaklık ölçekli`;
  $("#win-legend").innerHTML = S.info.classes.map((c) => `<span><i style="background:${CLS_COL[c]}"></i>${CLS_TR[c]}</span>`).join("");
  // AE
  const v = S.aeView, thr = r.ae.threshold;
  $("#ae-dims").textContent = `· ${X.ae_n_mels} mel × ${X.ae_logmel[0].length} adım; pencere ${X.ae_n_mels}×64 (≈${fmt(r.ae.window_len_s, 1)} sn)`;
  if (v === "err") drawHeat($("#ae-plot canvas"), X.ae_err, 0, thr * 12, LUT_ERR, { spf, melHz: S.info.mel_hz[String(X.ae_n_mels)], windows: r.ae.window_starts_s });
  else drawHeat($("#ae-plot canvas"), v === "rec" ? X.ae_recon : X.ae_logmel, X.ae_range[0], X.ae_range[1], LUT_SPEC,
    { spf, melHz: S.info.mel_hz[String(X.ae_n_mels)], windows: r.ae.window_starts_s });
  const c2 = sizeCanvas($("#aew-plot canvas")), g = c2.ctx;
  g.clearRect(0, 0, c2.w, c2.h);
  const pw2 = c2.w - MARG.l - MARG.r, ph2 = c2.h - 14 - 22, mx = Math.max(thr * 2.2, ...r.ae.window_errors) * 1.15;
  r.ae.window_errors.forEach((e, i) => {
    const s = r.ae.window_starts_s[i], x0 = MARG.l + (s / dur) * pw2 + 1.5, x1 = MARG.l + ((s + r.ae.window_len_s) / dur) * pw2 - 1.5;
    g.fillStyle = e > thr ? "#c8553f" : "#a7bacb"; g.fillRect(x0, 14 + ph2 - (e / mx) * ph2, x1 - x0, (e / mx) * ph2);
  });
  const ty = 14 + ph2 - (thr / mx) * ph2;
  g.save(); g.setLineDash([5, 4]); g.strokeStyle = "#b7831f"; g.lineWidth = 1.5; g.beginPath(); g.moveTo(MARG.l, ty); g.lineTo(MARG.l + pw2, ty); g.stroke(); g.restore();
  g.fillStyle = "#b7831f"; g.font = "600 10.5px -apple-system, sans-serif"; g.textAlign = "right"; g.fillText(`eşik ${fmt(thr, 2)}`, MARG.l - 6, ty + 3);
  g.fillStyle = "#7a8089"; g.font = "11px -apple-system, sans-serif"; g.fillText("MSE", MARG.l - 6, 14 + ph2 - 4);
  $("#anom-table").innerHTML = `<thead><tr><th>Model</th><th class="r">Skor</th><th class="r">Eşik</th><th>Karar</th></tr></thead><tbody>
    <tr><td>CNN autoencoder</td><td class="r">${fmt(r.ae.score, 3)}</td><td class="r">${fmt(thr, 3)}</td><td>${r.ae.score > thr ? "anomali" : "normal"}</td></tr>
    <tr><td>Isolation Forest</td><td class="r">${fmt(r.iforest.score, 3)}</td><td class="r">${fmt(r.iforest.threshold, 3)}</td><td>${r.iforest.score > r.iforest.threshold ? "anomali" : "normal"}</td></tr></tbody>`;
}

function renderMeta() {
  const i = S.info, m = i.model, p = i.policy;
  const rows = [
    ["Sınıflandırıcı", `${MODEL_TR[m.arch] || m.arch}${m.aug ? " (artırmalı eğitim)" : ""} · ${m.params.toLocaleString("tr-TR")} parametre · tohum ${m.seed}`],
    ["Seçim", `doğrulama makro F1 ${fmt(m.best_val_macro_f1, 3)} (epoch ${m.best_epoch}); ${m.n_train_recordings} eğitim kaydı`],
    ["Pencere → kayıt", m.aggregation === "logit" ? "pencere logitlerinin ortalaması" : "pencere olasılıklarının ortalaması"],
    ["Sıcaklık (kalibrasyon bölümü)", fmt(m.temperature, 3)],
    ["Alan dışı yöntemi", `${i.ood.method}, eşik ${fmt(i.ood.threshold, 2)} (OOD-geliştirme kümesinde seçildi)`],
    ["Güven / pencere uyumu eşiği", `${fmt(p.min_confidence, 2)} / ${pct(p.min_window_agreement, 0)}`],
    ["AE kuralı", { none: "yalnızca bilgi", normal_only: "CNN 'sağlıklı' derken AE eşiği aşarsa belirsiz", both: "iki yönlü uyuşmazlıkta belirsiz" }[p.ae_rule]],
    ["AE eşiği", `${fmt(i.ae.threshold, 3)} (${i.ae.threshold_rule})`],
    ["Özellikler", `${m.features.sr} Hz, FFT ${m.features.n_fft}, Hann, kayma ${m.features.hop_length}, ${m.features.n_mels} mel, ${m.features.fmin}–${m.features.fmax} Hz, genlik normalizasyonu yok`],
    ["Kaynak", `${i.provenance.protocol} kat ${i.provenance.fold}; ${i.provenance.note}`],
    ["Ortam", `${m.env.device} · torch ${m.env.torch} · git ${m.env.git}`],
  ];
  $("#meta-table").innerHTML = rows.map(([k, v]) => `<tr><td>${k}</td><td>${esc(v)}</td></tr>`).join("");
}

/* ---------- sonuçlar ---------- */
async function loadResults() {
  let R;
  try { R = await api("/api/results"); } catch (e) { $("#res-root").innerHTML = `<p>${esc(e.message)}</p>`; return; }
  S.results = R;
  const sm = R.summary && R.summary.protocols || {};
  const P1 = sm.p1 || {}, LO = sm.loco || {};
  const best = (d) => Object.entries(d).filter(([k, v]) => v && v.confusion_seed_sum !== undefined);
  const stat = (v, l, s) => `<div class="stat"><div class="v">${v}</div><div class="l">${l}</div><div class="s">${s}</div></div>`;
  const cnnKey = (d) => (d.cnn_aug && d.cnn && d.cnn_aug.macro_f1 !== undefined ? (R.decision?.classifier || "cnn") : d.cnn ? "cnn" : null);
  const k1 = cnnKey(P1), k2 = cnnKey(LO);
  let h = `<div class="res-sec"><h2>Özet</h2><p class="lead">Bütün değerler kaydedilmiş sonuç dosyalarından (results_v2/) okunur. Eksik deneyler “henüz ölçülmedi” olarak gösterilir.</p>
    <div class="stats">${stat(k1 && P1[k1] ? fmt(P1[k1].macro_f1, 3) : "—", "Makro F1 · Guilin içi", k1 ? `${MODEL_TR[k1]}, kayıt bazlı 3 kat, ${P1[k1].seeds} tohum` : "henüz ölçülmedi")}
    ${stat(k2 && LO[k2] ? fmt(LO[k2].macro_f1, 3) : "—", "Makro F1 · koşul-dışı", k2 ? `${MODEL_TR[k2]}, 9 kat` : "henüz ölçülmedi")}
    ${stat(k1 && P1[k1] ? pct(P1[k1].false_alarm_rate) : "—", "Yanlış alarm · Guilin içi", "sağlıklı kayıtta arıza kararı")}
    ${stat(R.t_decision_policy ? pct(avg(R.t_decision_policy, "test_coverage")) : "—", "Kapsam (karar verilen oran)", "birleşik karar, Guilin içi test")}</div></div>`;

  h += `<div class="res-sec"><h2>Beş sınıflı sınıflandırma</h2><p class="lead">Tohum başına bütün katların test kayıtları havuzlanır (her test kaydı bir kez); değerler tohum ortalaması ± sd. GA: kayıt düzeyinde, sınıf katmanlı bootstrap (ilk tohum).</p>
    <div class="box tbl-wrap"><table class="tbl"><thead><tr><th>Protokol</th><th>Model</th><th class="r">Doğruluk</th><th class="r">Dengeli doğr.</th><th class="r">Makro F1</th><th class="r">%95 GA</th><th class="r">Arıza yakalama</th><th class="r">Yanlış alarm</th><th class="r">AUC (ikili)</th><th class="r">ECE ham → kal.</th></tr></thead><tbody>`;
  for (const [pn, pt] of [["p1", "Guilin içi"], ["loco", "Koşul-dışı (LOCO)"]]) {
    const d = sm[pn] || {};
    const ms = best(d);
    if (!ms.length) h += `<tr><td>${pt}</td><td colspan="9">${NA}</td></tr>`;
    for (const [m, v] of ms) h += `<tr><td>${pt}</td><td>${MODEL_TR[m] || m}</td><td class="r">${fmt(v.accuracy)} ± ${fmt(v.accuracy_sd, 3)}</td><td class="r">${fmt(v.balanced_accuracy)}</td>
      <td class="r"><b>${fmt(v.macro_f1)}</b> ± ${fmt(v.macro_f1_sd, 3)}</td><td class="r">[${fmt(v.macro_f1_ci_seed42[0])}; ${fmt(v.macro_f1_ci_seed42[1])}]</td>
      <td class="r">${pct(v.fault_recall)}</td><td class="r">${pct(v.false_alarm_rate)}</td><td class="r">${fmt(v.auc)}</td><td class="r">${fmt(v.ece_raw, 3)} → ${fmt(v.ece_cal, 3)}</td></tr>`;
  }
  h += `</tbody></table></div>`;
  for (const [pn, pt] of [["p1", "Guilin içi"], ["loco", "LOCO"]]) {
    const d = sm[pn] || {};
    const ms = best(d);
    if (ms.length) h += `<div class="box tbl-wrap"><h3>Sınıf başına yakalama / F1 · ${pt}</h3><table class="tbl"><thead><tr><th>Model</th>${S_CLASSES().map((c) => `<th class="r">${CLS_TR[c]}</th>`).join("")}</tr></thead><tbody>
      ${ms.map(([m, v]) => `<tr><td>${MODEL_TR[m] || m}</td>${S_CLASSES().map((c) => `<td class="r">${fmt(v.per_class_recall[c], 3)} / ${fmt(v.per_class_f1[c], 3)}</td>`).join("")}</tr>`).join("")}</tbody></table></div>`;
  }
  h += `</div>`;

  // ikili
  const bc = R.t_binary_comparison;
  h += `<div class="res-sec"><h2>İkili arıza tespiti (tüm modeller)</h2><p class="lead">AE ve Isolation Forest arıza türü tahmin etmez; dört model yalnızca sağlıklı/arızalı ölçütleriyle karşılaştırılır (kat ortalaması, temiz test).</p>
    <div class="box tbl-wrap">${bc ? `<table class="tbl"><thead><tr><th>Protokol</th><th>Model</th><th>Karar kuralı</th><th class="r">Arıza yakalama</th><th class="r">Yanlış alarm</th><th class="r">AUC</th><th class="r">pAUC</th></tr></thead><tbody>
      ${bc.map((r) => `<tr><td>${r.protocol}</td><td>${MODEL_TR[r.model] || r.model}</td><td>${esc(r.decision)}</td><td class="r">${pct(r.fault_recall)}</td><td class="r">${pct(r.false_alarm_rate)}</td><td class="r">${fmt(r.auc)}</td><td class="r">${fmt(r.pauc)}</td></tr>`).join("")}</tbody></table>` : NA}</div>`;
  const ae = (LO.ae || {}), iff = (LO.iforest || {});
  if (ae.adapt_far !== undefined) h += `<p class="fine">LOCO uyarlama deneyi (test koşulunun ilk 10 dk sağlıklı kaydıyla eşik, bu kayıt testten çıkarıldı): AE yanlış alarm ${pct(ae.false_alarm_rate)} → ${pct(ae.adapt_far)}, Isolation Forest ${pct(iff.false_alarm_rate)} → ${pct(iff.adapt_far)}.</p>`;
  const rb = P1.rms_only, rbl = LO.rms_only;
  h += `<p class="fine">Yalnızca ses seviyesi (log RMS) taban çizgisi — düzenek/oturum etkisinin ölçüsü: Guilin içi makro F1 ${rb ? fmt(rb.macro_f1) : "—"}, ikili AUC ${rb ? fmt(rb.binary_auc) : "—"}; LOCO makro F1 ${rbl ? fmt(rbl.macro_f1) : "—"}.</p></div>`;

  // karar
  const dp = R.t_decision_policy;
  h += `<div class="res-sec"><h2>Birleşik karar ve reddetme</h2><p class="lead">Eşikler doğrulama/OOD-geliştirme verisinde seçildi; aşağıdaki oranlar test kümelerindendir. Reddedilen (belirsiz) kayıtlar başarı hesabından gizlenmez.</p><div class="box tbl-wrap">
    ${dp ? `<table class="tbl"><thead><tr><th>Kat</th><th>OOD yöntemi</th><th class="r">τ</th><th>AE kuralı</th><th class="r">Kapsam</th><th class="r">Kabul edilende doğruluk</th><th class="r">Tümünde doğruluk (belirsiz=yanlış)</th><th class="r">Sağlıklıya "arıza"</th><th class="r">OOD yanlış kabul</th><th class="r">Ottawa belirsiz</th><th class="r">FSTF belirsiz</th></tr></thead><tbody>
    ${dp.map((r) => `<tr><td>${r.fold}</td><td>${r.ood_method}</td><td class="r">${fmt(r.min_confidence, 2)}</td><td>${r.ae_rule}</td><td class="r">${pct(r.test_coverage)}</td><td class="r">${pct(r.test_accepted_accuracy)}</td><td class="r">${pct(r.test_all_acc_uncertain_wrong)}</td><td class="r">${pct(r.test_normal_called_fault)}</td><td class="r">${pct(r.ood_test_false_accept)}</td><td class="r">${pct(r["ottawa|rms_uncertain"])}</td><td class="r">${pct(r["fstf|rms_uncertain"])}</td></tr>`).join("")}</tbody></table>` : NA}</div></div>`;

  // dış
  const ex = (R.summary && R.summary.external) || [];
  h += `<div class="res-sec"><h2>Dış veri testi</h2><p class="lead">Eğitim, model seçimi ve eşiklerde hiç kullanılmadı. “rms”: her kayıt etiketsiz olarak eğitim sağlıklı medyan seviyesine ölçeklendi (dış veride fiziksel birim yok/farklı). Ortak sınıflar: sağlıklı, iç, dış, kafes (FSTF'de kafes yok).</p><div class="box tbl-wrap">
    ${ex.length ? `<table class="tbl"><thead><tr><th>Eğitim protokolü</th><th>Model</th><th>Veri</th><th>Seviye</th><th class="r">Ortak sınıf doğruluk</th><th class="r">Ortak makro F1</th><th class="r">Arızalı/sağlıklı AUC</th><th class="r">Arıza yakalama</th><th class="r">Sağlıklıda yanlış alarm</th><th class="r">Gelişen arıza AUC</th></tr></thead><tbody>
    ${ex.map((r) => `<tr><td>${r.protocol}</td><td>${MODEL_TR[r.model] || r.model}</td><td>${r.dataset}</td><td>${r.level}</td><td class="r">${pct(r.common_accuracy)}</td><td class="r">${fmt(r.common_macro_f1)}</td><td class="r">${fmt(r.faulty_auc)}</td><td class="r">${pct(r.faulty_recall)}</td><td class="r">${pct(r.healthy_false_alarm)}</td><td class="r">${fmt(r.developing_auc)}</td></tr>`).join("")}</tbody></table>` : NA}</div></div>`;

  // OOD
  const oo = (R.summary && R.summary.ood) || [];
  h += `<div class="res-sec"><h2>Alan dışı ses (OOD)</h2><p class="lead">Geliştirme ve test OOD kümeleri farklı kaynaklardan (konuşma sentezi sesleri/cümleleri, sentetik sinyaller${R.ood_summary && R.ood_summary.some((r) => String(r.kind).includes("fan")) ? ", DCASE fan kimlikleri" : ""}). Eşik: kalibrasyon alan içi kayıtlarının %95'i kabul.</p><div class="box tbl-wrap">
    ${oo.length ? `<table class="tbl"><thead><tr><th>Protokol</th><th>Model</th><th>Yöntem</th><th class="r">Geliştirme AUROC</th><th class="r">Test AUROC</th><th class="r">OOD yanlış kabul</th><th class="r">Alan içi kapsam</th><th class="r">Kabul edilende doğruluk</th></tr></thead><tbody>
    ${oo.map((r) => `<tr><td>${r.protocol}</td><td>${MODEL_TR[r.model] || r.model}</td><td>${r.method}</td><td class="r">${fmt(r.dev_auroc)}</td><td class="r">${fmt(r.test_auroc)}</td><td class="r">${pct(r.ood_false_accept)}</td><td class="r">${pct(r.coverage_in_domain)}</td><td class="r">${pct(r.accepted_accuracy)}</td></tr>`).join("")}</tbody></table>` : NA}</div></div>`;

  // grafikler
  const CAP = { "v2_confusion_p1.png": "Karışıklık matrisi · Guilin içi (satır normalize, tohumlar toplamı)", "v2_confusion_loco.png": "Karışıklık matrisi · koşul-dışı bırakma",
    "v2_learning_curves.png": "Öğrenme eğrileri · p1 kat 0, tohum 42", "v2_noise_p1.png": "Gürültü ve kazanç · Guilin içi", "v2_noise_loco.png": "Gürültü ve kazanç · LOCO",
    "v2_loco_conditions.png": "Test koşuluna göre makro F1", "v2_roc_p1.png": "İkili ROC · Guilin içi", "v2_roc_loco.png": "İkili ROC · LOCO",
    "v2_reliability.png": "Güvenilirlik diyagramı", "v2_class_distribution.png": "Bölümlere göre sınıf dağılımı" };
  h += `<div class="res-sec"><h2>Grafikler</h2>${R.figures.length ? `<div class="figs">${R.figures.map((f) => `<figure><img src="/figures/${f}" alt="${esc(CAP[f] || f)}" loading="lazy"><figcaption>${esc(CAP[f] || f)}</figcaption></figure>`).join("")}</div>` : `<div class="box">${NA}</div>`}</div>`;

  // veri ve yöntem
  const ig = R.integrity || {};
  h += `<div class="res-sec"><h2>Veri ve yöntem</h2><div class="cols"><div class="box"><h3>Veri setleri</h3><ul class="list">
    <li><b>Guilin çok koşullu akustik rulman</b> (ana veri): ${ig.n_clips ? ig.n_clips.toLocaleString("tr-TR") + " klip, " + ig.n_recordings + " kayıt" : "—"}; 5 sınıf × 9 koşul (800/1000/1200 rpm × %0/15/30 yük), her koşul 50 dk kesintisiz kayıt (5 × 10 dk dosya), B&amp;K 4966 kanalı, 32.768 Hz, Pa.
      Kırpılmış klip: ${ig.clipped_clips ?? "—"}; içerik özeti yinelenen klip: ${ig.duplicate_content_clips ?? "—"}; rulman kimliği: veri setinde yok (boş bırakıldı).</li>
    <li><b>University of Ottawa UORED-VAFCLS</b> (dış test): 20 rulman × sağlıklı/gelişen/arızalı, mikrofon sütunu (yayımlayanların kodu: sütun 1), 42 kHz, 10 sn, volt (duyarlılık bilinmiyor).</li>
    <li><b>FSTF rulman ses veri setleri</b> (dış test): telefon uygulaması, 44,1 kHz, stetoskoplu/stetoskopsuz; 10 sn'den kısa 3 kayıt klip üretmedi.</li>
    <li><b>Alan dışı (OOD)</b>: macOS konuşma sentezi, sentetik ton/gürültü/akor/tarama/darbe${R.ood_summary && R.ood_summary.some((r) => String(r.kind).includes("fan")) ? ", DCASE 2020 fan (id_02 geliştirme, id_06 test)" : ""}; geliştirme ve test kaynakları ayrık.</li></ul></div>
    <div class="box"><h3>Protokoller</h3><ul class="list">
    <li><b>Grup birimi</b>: 50 dakikalık kayıt (sınıf × koşul). Aynı kaydın parçaları iki bölüme giremez; otomatik test (kayıt, kaynak dosya, içerik özeti) bunu doğrular.</li>
    <li><b>Guilin içi (p1)</b>: kayıt bazlı 3 katlı grup CV; her sınıfın 9 kaydından 6 eğitim, 1 doğrulama, 1 kalibrasyon, 1 test. Sınıfların test kayıtları farklı koşullardan seçilir.</li>
    <li><b>Koşul-dışı (LOCO)</b>: 9 kat; test koşulu tüm sınıflarıyla ayrılır; kalan 8 koşuldan 6 eğitim, 1 doğrulama, 1 kalibrasyon.</li>
    <li><b>Seçimler</b>: en iyi epoch doğrulama makro F1; sıcaklık kalibrasyon bölümünde; OOD/güven/AE kuralı doğrulama ve OOD-geliştirmede. Test hiçbir seçimde kullanılmadı.</li>
    <li><b>Modeller</b>: özel CNN (128×128 log mel, 3 evrişim bloğu, GAP, 64-gizli, 5 logit), ResNet18 (ImageNet ön eğitimli, önce başlık sonra tam ince ayar), CNN autoencoder (V1 mimarisi, yalnız sağlıklı), Isolation Forest (V1 referansı).</li></ul></div></div>
    <div class="box"><h3>Sınırlılıklar</h3><ul class="list">
    <li>Guilin'de her sınıf×koşul için tek kayıt vardır ve sağlıklı/arızalı rulmanlar farklı günlerde kaydedilmiştir; kayıt/oturum etkisi sınıftan tam ayrılamaz. Bağımsız oturum genellemesi iddia edilmez.</li>
    <li>Tek test düzeneği; rulman kimliği ve arıza boyutu bilinmiyor. Dış veri farklı düzenek, mikrofon ve birimlerdedir.</li>
    <li>Sınıflandırma skoru ile gerçek doğruluk aynı şey değildir; ROC AUC 1,0 sınıflandırma doğruluğu %100 demek değildir.</li>
    <li>Model hız/yük bilgisi almaz; koşula özgü kalibrasyon yoktur. Her makine için evrensel teşhis iddiası yoktur.</li></ul></div></div>`;
  $("#res-root").innerHTML = h;
}
const S_CLASSES = () => (S.info && S.info.classes) || ["normal", "outer", "inner", "cage", "compound"];
const avg = (rows, k) => rows.reduce((a, r) => a + (r[k] ?? 0), 0) / rows.length;

init();
