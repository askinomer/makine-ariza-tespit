"use strict";

/* ------------------------------------------------------------------ yardımcılar */
const $ = (s, el = document) => el.querySelector(s);
const $$ = (s, el = document) => [...el.querySelectorAll(s)];
const NFS = {};
const nf = (d) => (NFS[d] ||= new Intl.NumberFormat("tr-TR", { minimumFractionDigits: d, maximumFractionDigits: d }));
const fmt = (v, d = 3) => (v == null || Number.isNaN(v) ? "—" : nf(d).format(v));
const pct = (v, d = 0) => (v == null || Number.isNaN(v) ? "—" : "%" + nf(d).format(v * 100));
const esc = (s) => String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const clamp = (x, a, b) => Math.max(a, Math.min(b, x));
const cssVar = (n) => getComputedStyle(document.documentElement).getPropertyValue(n).trim();

const S = {
  info: null, results: null, src: null, snr: null, data: null, view: "rec",
  uploads: [], req: 0, geom: null, imgKey: null, img: null, batchShown: false,
};
let C = {};

async function api(path, opts) {
  const r = await fetch(path, opts);
  let body = {};
  try { body = await r.json(); } catch (_) { /* boş */ }
  if (!r.ok) throw new Error(body.error || `Sunucu hatası (${r.status})`);
  return body;
}

let toastTimer;
function toast(msg) {
  const t = $("#toast");
  t.textContent = msg;
  t.hidden = false;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => (t.hidden = true), 4200);
}

/* ------------------------------------------------------------------ renk ölçekleri */
function makeLUT(stops) {
  const rgb = stops.map(([t, h]) => [t, parseInt(h.slice(1, 3), 16), parseInt(h.slice(3, 5), 16), parseInt(h.slice(5, 7), 16)]);
  const lut = new Uint8ClampedArray(256 * 3);
  for (let i = 0; i < 256; i++) {
    const t = i / 255;
    let k = 0;
    while (k < rgb.length - 2 && t > rgb[k + 1][0]) k++;
    const a = rgb[k], b = rgb[k + 1];
    const u = clamp((t - a[0]) / (b[0] - a[0]), 0, 1);
    for (let c = 0; c < 3; c++) lut[i * 3 + c] = a[c + 1] + (b[c + 1] - a[c + 1]) * u;
  }
  lut.stops = stops;
  return lut;
}
const LUT_SPEC = makeLUT([[0, "#ffffff"], [0.2, "#e6eef6"], [0.48, "#a3c0da"], [0.74, "#41729f"], [1, "#122d49"]]);
const LUT_ERR = makeLUT([[0, "#ffffff"], [0.18, "#fcece2"], [0.45, "#f1ab86"], [0.72, "#cc5236"], [1, "#6e1b10"]]);
const lutCss = (lut) => `linear-gradient(90deg, ${lut.stops.map(([t, h]) => `${h} ${t * 100}%`).join(", ")})`;

/* ------------------------------------------------------------------ tuval */
function sizeCanvas(cv) {
  const r = cv.getBoundingClientRect();
  const dpr = window.devicePixelRatio || 1;
  const W = Math.max(1, Math.round(r.width * dpr)), H = Math.max(1, Math.round(r.height * dpr));
  if (cv.width !== W || cv.height !== H) { cv.width = W; cv.height = H; }
  const ctx = cv.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  return { ctx, w: r.width, h: r.height };
}

function heatImage(mat, lo, hi, lut) {
  const H = mat.length, W = mat[0].length;
  const c = document.createElement("canvas");
  c.width = W; c.height = H;
  const g = c.getContext("2d");
  const img = g.createImageData(W, H);
  const span = hi - lo || 1;
  for (let y = 0; y < H; y++) {
    const row = mat[H - 1 - y];               // düşük frekans altta
    for (let x = 0; x < W; x++) {
      const k = (clamp((row[x] - lo) / span, 0, 1) * 255) | 0;
      const o = (y * W + x) * 4;
      img.data[o] = lut[k * 3]; img.data[o + 1] = lut[k * 3 + 1]; img.data[o + 2] = lut[k * 3 + 2]; img.data[o + 3] = 255;
    }
  }
  g.putImageData(img, 0, 0);
  return c;
}

/* ------------------------------------------------------------------ başlangıç */
async function init() {
  C = {
    ink: cssVar("--ink"), ink2: cssVar("--ink-2"), muted: cssVar("--muted"), rule: cssVar("--rule"),
    rule2: cssVar("--rule-2"), accent: cssVar("--accent"), ok: cssVar("--ok"), bad: cssVar("--bad"),
    thr: cssVar("--thr"), iff: cssVar("--if"), sans: cssVar("--sans"), tint: cssVar("--tint"),
  };
  bindUI();
  try {
    [S.info, S.results] = await Promise.all([api("/api/info"), api("/api/results")]);
  } catch (e) {
    $("#rec-title").textContent = "Sunucuya bağlanılamadı";
    $("#rec-meta").textContent = e.message;
    return;
  }
  renderExamples();
  renderResults();
  renderLoco("1000r_15");

  // adres satırından başlangıç durumu: ?ornek=normal&gurultu=10&gorunum=fark&tumu=1
  const q = new URLSearchParams(location.search);
  const VIEWS = { kayit: "rec", uretilen: "recon", fark: "err" };
  if (VIEWS[q.get("gorunum")]) {
    S.view = VIEWS[q.get("gorunum")];
    $$("#view-seg button").forEach((x) => x.classList.toggle("on", x.dataset.view === S.view));
  }
  if (["10", "20"].includes(q.get("gurultu"))) {
    S.snr = q.get("gurultu");
    $$("#snr-seg button").forEach((b) => b.classList.toggle("on", (b.dataset.snr || null) === S.snr));
  }
  const first = S.info.examples.find((e) => e.state === (q.get("ornek") || "outer")) || S.info.examples[0];
  if (first) select(first.id);
  if (q.get("tumu") === "1") runAll(false);
}

/* ------------------------------------------------------------------ kayıt seçimi */
function renderExamples() {
  const ex = S.info.examples;
  const conds = new Set(ex.map((e) => `${e.rpm}|${e.load}`));
  if (conds.size === 1 && ex.length) $("#ex-cond").textContent = `· ${ex[0].rpm} rpm, %${ex[0].load} yük`;
  $("#ex-list").innerHTML = ex.map((e, i) => `
    <li><button type="button" class="ex" data-src="${esc(e.id)}">
      <span class="k">${i + 1}</span>
      <span class="t">${esc(e.name)}<small>${e.part}. dosya · ${e.clip * 10}–${e.clip * 10 + 10}. saniye</small></span>
      <span class="tag ${e.fault ? "bad" : "ok"}">${e.fault ? "arızalı" : "sağlam"}</span>
    </button></li>`).join("");
}

function renderUploads() {
  $("#up-list").innerHTML = S.uploads.map((u) => `
    <li><button type="button" class="ex" data-src="${esc(u.src)}">
      <span class="k">↑</span>
      <span class="t">${esc(u.name)}<small>yüklenen kayıt</small></span>
      <span class="tag unk">bilinmiyor</span>
    </button></li>`).join("");
}

function markSelected() {
  $$(".ex").forEach((b) => b.classList.toggle("on", b.dataset.src === S.src));
}

function select(src) {
  if (!src) return;
  S.src = src;
  markSelected();
  setAudio();
  analyze();
}

function setSnr(v) {
  S.snr = v || null;
  $$("#snr-seg button").forEach((b) => {
    const on = (b.dataset.snr || null) === (v || null);
    b.classList.toggle("on", on);
    b.setAttribute("aria-checked", on);
  });
  if (S.src) { setAudio(); analyze(); }
  if (S.batchShown) runAll(false);
}

async function analyze() {
  const id = ++S.req;
  const box = $("#result");
  box.classList.add("loading");
  $("#busy").hidden = false;
  try {
    const d = await api(`/api/analyze?src=${encodeURIComponent(S.src)}&snr=${S.snr || ""}`);
    if (id !== S.req) return;
    S.data = d;
    S.imgKey = null;
    renderResult();
  } catch (e) {
    if (id === S.req) toast(e.message);
  } finally {
    if (id === S.req) { box.classList.remove("loading"); $("#busy").hidden = true; }
  }
}

async function upload(file) {
  if (!file) return;
  if (!/\.(wav|flac|ogg)$/i.test(file.name)) { toast("Lütfen bir WAV dosyası seçin."); return; }
  try {
    const r = await fetch(`/api/upload?name=${encodeURIComponent(file.name)}`, { method: "POST", body: file });
    const j = await r.json().catch(() => ({}));
    if (!r.ok) throw new Error(j.error || "Yükleme başarısız.");
    S.uploads.unshift({ src: j.src, name: j.name });
    S.uploads = S.uploads.slice(0, 6);
    renderUploads();
    select(j.src);
  } catch (e) {
    toast(e.message);
  }
}

/* ------------------------------------------------------------------ sonuç kartları */
const MODEL_ORDER = ["cnn_ae", "iforest"];
const MODEL_NAME = { cnn_ae: "CNN autoencoder", iforest: "Isolation Forest" };
const MODEL_FOOT = {
  cnn_ae: (d) => `Skor: ${d.ae ? d.ae.windows.length : ""} pencerenin ortalama yeniden oluşturma hatası`,
  iforest: () => "Skor: kaydın ağaçlarda ne kadar kolay yalıtıldığı (yüksek = sıra dışı)",
};

function renderResult() {
  const d = S.data, ex = d.example;
  $("#rec-kind").textContent = ex ? (ex.fault ? "Arızalı rulman · örnek kayıt" : "Sağlam rulman · örnek kayıt") : "Yüklenen kayıt";
  $("#rec-title").textContent = ex ? ex.name : d.name;
  const meta = [d.name, `${fmt(d.duration, 1)} sn`];
  if (ex) meta.push(`${ex.rpm} rpm`, `%${ex.load} yük`);
  if (d.spl_db != null) meta.push(`≈${fmt(d.spl_db, 0)} dB SPL`);
  if (d.snr) meta.push(`+${d.snr} dB beyaz gürültü eklendi`);
  $("#rec-meta").textContent = meta.join(" · ");

  // karar kartları
  const box = $("#verdicts");
  if (!box.children.length) {
    box.innerHTML = MODEL_ORDER.filter((m) => d.models[m]).map((m) => `
      <div class="vcard" data-m="${m}">
        <div class="vc-top"><span class="vc-name">${MODEL_NAME[m]}${m === "iforest" ? "<small>referans</small>" : ""}</span><span class="verdict"></span></div>
        <div class="vc-nums"><span class="vc-score"></span><span class="vc-thr"></span><span class="vc-ratio"></span></div>
        <div class="gauge"><div class="g-track"><div class="g-fill"></div></div><div class="g-thr"></div></div>
        <div class="vc-foot"></div>
      </div>`).join("");
  }
  for (const card of $$(".vcard", box)) {
    const m = card.dataset.m, r = d.models[m];
    if (!r) continue;
    card.classList.toggle("bad", r.anomalous);
    card.classList.toggle("ok", !r.anomalous);
    $(".verdict", card).textContent = r.anomalous ? "Arıza şüphesi" : "Normal";
    $(".vc-score", card).textContent = fmt(r.score, 3);
    $(".vc-thr", card).textContent = `eşik ${fmt(r.threshold, 3)}`;
    $(".vc-ratio", card).textContent = `eşiğin ${fmt(r.ratio, r.ratio >= 10 ? 0 : r.ratio >= 1 ? 1 : 2)} katı`;
    const max = Math.max(r.threshold * 2, r.score * 1.12);
    $(".g-fill", card).style.width = `${clamp(r.score / max, 0, 1) * 100}%`;
    $(".g-thr", card).style.left = `${(r.threshold / max) * 100}%`;
    $(".vc-foot", card).textContent = MODEL_FOOT[m](d);
  }

  // gerçek durum
  if (ex) {
    const parts = MODEL_ORDER.filter((m) => d.models[m]).map((m) => {
      const ok = d.models[m].anomalous === ex.fault;
      return `${MODEL_NAME[m]} <b class="${ok ? "ok" : "bad"}">${ok ? "doğru" : "yanlış"}</b>`;
    });
    $("#truth").innerHTML = `Gerçek durum: <b>${ex.fault ? "arızalı" : "sağlam"}</b>. ${parts.join(", ")} karar verdi.`;
  } else {
    $("#truth").innerHTML = "Bu kaydın gerçek durumu bilinmiyor. Modeller yalnızca bu veri setindeki rulman düzeneğinin sesiyle eğitildi; başka bir makinede sonuç güvenilir değildir.";
  }

  // notlar
  const notes = d.notes.map((n) => `<div class="note info">${esc(n)}</div>`);
  if (d.snr) {
    notes.push(`<div class="note">Kayda +${d.snr} dB SNR beyaz gürültü eklendi. Eşikler gürültüsüz kayıtlarla belirlendiği için gürültü
      skorları yükseltir; deneyde de sabit eşikle sağlam kayıtlar alarm vermişti. Arızalı kayıtların skoru yine sağlam kayıttan yüksek kalır
      (bkz. <a href="#" data-act="all">tüm örnekleri karşılaştır</a>).</div>`);
  }
  if (ex && ex.calibration) {
    notes.push(`<div class="note info">Bu sağlam kayıt, demo modelinin eşiğinin belirlendiği kalibrasyon dosyasından (5. dosya) alınmıştır;
      model ağırlıkları bu kayıtla eğitilmedi. Arızalı kayıtları model hiç görmedi.</div>`);
  }
  $("#notes").innerHTML = notes.join("");

  updateTime();
  setViewDesc();
  drawJoint();
  drawWave();
  drawPlayhead();
}

/* ------------------------------------------------------------------ zaman–frekans görünümü */
const VIEW_DESC = {
  rec: "Log mel spektrogram: yatay eksen zaman, dikey eksen frekans (mel ölçeği), koyu renk yüksek enerji. Kesikli çizgiler autoencoder'ın tek seferde incelediği ≈2 saniyelik pencereleri ayırır.",
  recon: "Autoencoder her pencereyi 128 sayıya sıkıştırıp yeniden üretir. Yalnızca sağlam rulman sesiyle eğitildiği için sağlam sesi iyi, alışmadığı sesi kötü üretir.",
  err: "Kayıt ile modelin ürettiği arasındaki kare hata. Koyu bölgeler modelin açıklayamadığı ses bileşenleridir; kaydın skoru bu haritanın ortalamasıdır.",
};

function setViewDesc() {
  $("#view-desc").textContent = VIEW_DESC[S.view];
  const isErr = S.view === "err";
  const lut = isErr ? LUT_ERR : LUT_SPEC;
  $("#joint-legend").innerHTML = `
    <span>${isErr ? "küçük hata" : "düşük enerji"}<i class="cbar" style="background:${lutCss(lut)}"></i>${isErr ? "büyük hata" : "yüksek enerji"}</span>
    <span><i class="dash"></i>karar eşiği (CNN autoencoder)</span>
    <span>Sağdaki çubuklar frekans bandı, alttakiler pencere başına ortalama hatadır; eşiği aşanlar kırmızı.</span>`;
}

function jointGeom(w, h) {
  const L = 62, R = 8, T = 20, gap = 10, axisH = 24;
  const sideW = clamp(w * 0.14, 70, 130), botH = clamp(h * 0.2, 56, 80);
  const main = { x: L, y: T, w: w - L - R - sideW - gap, h: h - T - botH - gap - axisH };
  return {
    main,
    side: { x: main.x + main.w + gap, y: main.y, w: sideW, h: main.h },
    bot: { x: main.x, y: main.y + main.h + gap, w: main.w, h: botH },
  };
}

function drawJoint() {
  const d = S.data;
  if (!d || !d.spec) return;
  const { ctx, w, h } = sizeCanvas($("#joint-canvas"));
  const G = (S.geom = jointGeom(w, h));
  ctx.clearRect(0, 0, w, h);
  const spec = d.spec, ae = d.ae, M = spec.n_mels, T = spec.frames;
  const thr = d.models.cnn_ae ? d.models.cnn_ae.threshold : null;
  const dur = T * spec.sec_per_frame;
  const font = (px, weight = 400) => `${weight} ${px}px ${C.sans}`;

  // ısı haritası (görünüm başına önbellek)
  const key = `${d.source}|${d.snr}|${S.view}`;
  if (S.imgKey !== key) {
    let img;
    if (S.view === "recon" && ae) img = heatImage(ae.recon, spec.range[0], spec.range[1], LUT_SPEC);
    else if (S.view === "err" && ae) img = heatImage(ae.err_map, 0, thr * 12, LUT_ERR);
    else img = heatImage(spec.logmel, spec.range[0], spec.range[1], LUT_SPEC);
    S.img = img; S.imgKey = key;
  }
  ctx.imageSmoothingEnabled = true;
  ctx.imageSmoothingQuality = "high";
  ctx.drawImage(S.img, G.main.x, G.main.y, G.main.w, G.main.h);
  ctx.strokeStyle = C.rule2;
  ctx.lineWidth = 1;
  ctx.strokeRect(G.main.x + 0.5, G.main.y + 0.5, G.main.w - 1, G.main.h - 1);

  const xOf = (f) => G.main.x + (f / T) * G.main.w;

  // pencere sınırları
  if (ae) {
    ctx.save();
    ctx.setLineDash([3, 3]);
    ctx.strokeStyle = S.view === "err" ? "rgba(30,34,39,.28)" : "rgba(30,34,39,.32)";
    let last = -1e9;
    for (const win of ae.windows) {
      if (win.start === 0 || win.start - last < 16) { last = Math.max(last, win.start); continue; }
      const x = Math.round(xOf(win.start)) + 0.5;
      ctx.beginPath(); ctx.moveTo(x, G.main.y); ctx.lineTo(x, G.main.y + G.main.h); ctx.stroke();
      last = win.start;
    }
    ctx.restore();
  }

  // frekans ekseni
  ctx.fillStyle = C.muted;
  ctx.strokeStyle = C.rule2;
  ctx.font = font(11);
  ctx.textAlign = "right";
  ctx.textBaseline = "middle";
  for (const t of S.info.freq_ticks) {
    const y = G.main.y + G.main.h - (t.pos / M) * G.main.h;
    if (y < G.main.y + 4 || t.hz === 250) continue;
    ctx.fillText(t.hz >= 1000 ? `${t.hz / 1000} kHz` : `${t.hz} Hz`, G.main.x - 8, y);
    ctx.beginPath(); ctx.moveTo(G.main.x - 4, Math.round(y) + 0.5); ctx.lineTo(G.main.x, Math.round(y) + 0.5); ctx.stroke();
  }

  if (ae && thr) {
    // sağ kenar: bant başına hata
    const be = ae.band_err;
    const sorted = [...be].sort((a, b) => a - b);
    const smax = Math.max(thr * 2.2, sorted[Math.floor(sorted.length * 0.9)] * 1.35); // aykırı tek bant ölçeği ezmesin
    const bh = G.side.h / M;
    for (let b = 0; b < M; b++) {
      const y = G.side.y + G.side.h - (b + 1) * bh;
      ctx.fillStyle = be[b] > thr ? "#c8553f" : "#a7bacb";
      ctx.fillRect(G.side.x, y + 0.4, Math.max(1, Math.min(1, be[b] / smax) * G.side.w), Math.max(1, bh - 0.8));
    }
    ctx.strokeStyle = C.rule2;
    ctx.beginPath(); ctx.moveTo(G.side.x + 0.5, G.side.y); ctx.lineTo(G.side.x + 0.5, G.side.y + G.side.h); ctx.stroke();
    const tx = Math.round(G.side.x + (thr / smax) * G.side.w) + 0.5;
    dashed(ctx, tx, G.side.y, tx, G.side.y + G.side.h);
    ctx.fillStyle = C.muted;
    ctx.font = font(11);
    ctx.textAlign = "left";
    ctx.textBaseline = "alphabetic";
    ctx.fillText("bant hatası", G.side.x, G.side.y - 7);

    // alt kenar: pencere başına hata
    const we = ae.windows;
    const bmax = Math.max(thr * 2.2, Math.max(...we.map((x) => x.err)) * 1.2);
    const yOf = (v) => G.bot.y + G.bot.h - (v / bmax) * G.bot.h;
    // son pencere kaydın son 64 adımıdır ve öncekiyle neredeyse çakışır: çizimde ikisini birleştir (yüksek olanı göster)
    const shown = [];
    for (const win of we) {
      const prev = shown[shown.length - 1];
      if (prev && win.start - prev.start < 16) {
        if (win.err > prev.err) Object.assign(prev, { err: win.err });
        prev.end = Math.max(prev.end, win.end);
      } else shown.push({ ...win });
    }
    for (const win of shown) {
      const x0 = xOf(win.start) + 1.5, x1 = xOf(win.end) - 1.5;
      const over = win.err > thr;
      ctx.fillStyle = over ? "#c8553f" : "#a7bacb";
      ctx.fillRect(x0, yOf(win.err), x1 - x0, G.bot.y + G.bot.h - yOf(win.err));
      ctx.fillStyle = over ? C.bad : C.ink2;
      ctx.font = font(10.5);
      ctx.textAlign = "center";
      ctx.fillText(fmt(win.err, 2), (x0 + x1) / 2, yOf(win.err) - 4);
    }
    ctx.strokeStyle = C.rule2;
    ctx.beginPath(); ctx.moveTo(G.bot.x, G.bot.y + G.bot.h + 0.5); ctx.lineTo(G.bot.x + G.bot.w, G.bot.y + G.bot.h + 0.5); ctx.stroke();
    const ty = Math.round(yOf(thr)) + 0.5;
    dashed(ctx, G.bot.x, ty, G.bot.x + G.bot.w, ty);
    ctx.fillStyle = C.thr;
    ctx.font = font(10.5, 600);
    ctx.textAlign = "left";
    ctx.textBaseline = "middle";
    ctx.fillText(`eşik ${fmt(thr, 2)}`, G.bot.x + G.bot.w + 6, ty);
    ctx.fillStyle = C.muted;
    ctx.font = font(11);
    ctx.textAlign = "right";
    ctx.fillText("pencere", G.bot.x - 8, G.bot.y + G.bot.h / 2 - 7);
    ctx.fillText("hatası", G.bot.x - 8, G.bot.y + G.bot.h / 2 + 7);
  }

  // zaman ekseni
  const axisY = (ae ? G.bot.y + G.bot.h : G.main.y + G.main.h) + 16;
  const step = G.main.w < 420 ? 2 : 1;
  ctx.fillStyle = C.muted;
  ctx.font = font(11);
  ctx.textAlign = "center";
  ctx.textBaseline = "alphabetic";
  for (let t = 0; t <= dur + 1e-6; t += step) {
    const x = G.main.x + (t / dur) * G.main.w;
    ctx.fillText(t === 0 ? "0" : `${t}`, x, axisY);
  }
  ctx.textAlign = "left";
  ctx.fillText("sn", G.main.x + G.main.w + 8, axisY);
}

function dashed(ctx, x0, y0, x1, y1) {
  ctx.save();
  ctx.strokeStyle = C.thr;
  ctx.lineWidth = 1.5;
  ctx.setLineDash([5, 4]);
  ctx.beginPath(); ctx.moveTo(x0, y0); ctx.lineTo(x1, y1); ctx.stroke();
  ctx.restore();
}

/* ------------------------------------------------------------------ ses oynatıcı */
const audio = () => $("#audio");

function setAudio() {
  const a = audio();
  a.pause();
  a.src = `/api/audio?src=${encodeURIComponent(S.src)}&snr=${S.snr || ""}`;
  a.load();
  updateTime();
}

function togglePlay() {
  const a = audio();
  if (!a.src) return;
  if (a.paused) a.play().catch(() => toast("Ses oynatılamadı."));
  else a.pause();
}

function updateTime() {
  const a = audio();
  const m = (s) => `${Math.floor(s / 60)}:${String(Math.floor(s % 60)).padStart(2, "0")}`;
  const dur = Number.isFinite(a.duration) ? a.duration : (S.data ? S.data.duration : 0);
  $("#time").textContent = `${m(a.currentTime || 0)} / ${m(dur || 0)}`;
}

let raf = 0;
function tick() {
  drawWave();
  drawPlayhead();
  updateTime();
  if (!audio().paused) raf = requestAnimationFrame(tick);
}

function drawWave() {
  const d = S.data;
  const { ctx, w, h } = sizeCanvas($("#wave"));
  ctx.clearRect(0, 0, w, h);
  if (!d || !d.envelope) return;
  const { min, max } = d.envelope;
  const n = min.length;
  let amp = 1e-9;
  for (let i = 0; i < n; i++) amp = Math.max(amp, Math.abs(min[i]), Math.abs(max[i]));
  const a = audio();
  const dur = Number.isFinite(a.duration) && a.duration > 0 ? a.duration : d.duration;
  const p = dur ? (a.currentTime || 0) / dur : 0;
  const mid = h / 2, k = (h / 2 - 2) / amp;
  const cols = Math.floor(w);
  const played = new Path2D(), rest = new Path2D();
  for (let c = 0; c < cols; c++) {
    const i0 = Math.floor((c / cols) * n), i1 = Math.max(i0 + 1, Math.floor(((c + 1) / cols) * n));
    let lo = Infinity, hi = -Infinity;
    for (let i = i0; i < i1; i++) { lo = Math.min(lo, min[i]); hi = Math.max(hi, max[i]); }
    const path = c / cols < p ? played : rest;
    path.rect(c, mid - hi * k, 0.75, Math.max(1, (hi - lo) * k));
  }
  ctx.fillStyle = C.accent; ctx.fill(played);
  ctx.fillStyle = "#bfc9d3"; ctx.fill(rest);
}

function drawPlayhead() {
  const cv = $("#joint-over");
  const { ctx, w, h } = sizeCanvas(cv);
  ctx.clearRect(0, 0, w, h);
  const a = audio(), G = S.geom, d = S.data;
  if (!G || !d || !a.currentTime) return;
  const dur = Number.isFinite(a.duration) && a.duration > 0 ? a.duration : d.duration;
  const x = Math.round(G.main.x + clamp(a.currentTime / dur, 0, 1) * G.main.w) + 0.5;
  ctx.strokeStyle = "rgba(30,34,39,.75)";
  ctx.lineWidth = 1.5;
  ctx.beginPath(); ctx.moveTo(x, G.main.y - 4); ctx.lineTo(x, (d.ae ? G.bot.y + G.bot.h : G.main.y + G.main.h)); ctx.stroke();
}

function seekFrac(f) {
  const a = audio();
  const go = () => { a.currentTime = clamp(f, 0, 1) * a.duration; tick(); };
  if (Number.isFinite(a.duration) && a.duration > 0) go();
  else a.addEventListener("loadedmetadata", go, { once: true });
}

/* ------------------------------------------------------------------ toplu karşılaştırma */
async function runAll(scroll = true) {
  S.batchShown = true;
  const box = $("#batch");
  box.hidden = false;
  $("#batch-sub").textContent = S.snr ? `+${S.snr} dB beyaz gürültüyle · hesaplanıyor…` : "gürültüsüz · hesaplanıyor…";
  if (scroll) box.scrollIntoView({ behavior: "smooth", block: "nearest" });
  let rows;
  try {
    rows = await api(`/api/batch?snr=${S.snr || ""}`);
  } catch (e) {
    toast(e.message);
    return;
  }
  $("#batch-sub").textContent = S.snr ? `+${S.snr} dB beyaz gürültüyle` : "gürültüsüz";
  const ms = MODEL_ORDER.filter((m) => rows[0] && rows[0].models[m]);
  const correct = Object.fromEntries(ms.map((m) => [m, 0]));
  const body = rows.map((r) => {
    const ex = r.example;
    const cells = ms.map((m) => {
      const v = r.models[m], ok = v.anomalous === ex.fault;
      correct[m] += ok;
      return `<td><span class="sc">${fmt(v.score, 3)}</span>
        <span class="res ${v.anomalous ? "bad" : "ok"}">${v.anomalous ? "arıza şüphesi" : "normal"}</span>
        <span class="mark-r">${ok ? "doğru" : "yanlış"}</span></td>`;
    }).join("");
    return `<tr class="click" data-src="${esc(ex.id)}"><td>${esc(ex.name)}</td>
      <td><span class="dot ${ex.fault ? "bad" : "ok"}"></span>${ex.fault ? "arızalı" : "sağlam"}</td>${cells}</tr>`;
  }).join("");
  const head = `<thead><tr><th>Kayıt</th><th>Gerçek</th>${ms.map((m) => `<th>${MODEL_NAME[m]} <span class="muted">· eşik ${fmt(rows[0].models[m].threshold, 3)}</span></th>`).join("")}</tr></thead>`;
  $("#batch-table").innerHTML = head + `<tbody>${body}</tbody>`;

  // ayrım payı: en düşük arıza skoru / en yüksek sağlam skor
  const sep = ms.map((m) => {
    const f = rows.filter((r) => r.example.fault).map((r) => r.models[m].score);
    const n = rows.filter((r) => !r.example.fault).map((r) => r.models[m].score);
    return f.length && n.length ? `${MODEL_NAME[m]} ${fmt(Math.min(...f) / Math.max(...n), 2)}` : null;
  }).filter(Boolean);
  let foot = ms.map((m) => `${MODEL_NAME[m]} ${correct[m]}/${rows.length} doğru`).join(" · ") + ".";
  if (sep.length) foot += ` Ayrım payı (en düşük arıza skoru ÷ sağlam kaydın skoru): ${sep.join(" · ")}; 1'den büyükse arızalı kayıtlar sağlam kayıttan daha yüksek skor almıştır.`;
  if (S.snr) foot += " Gürültüde sağlam kayıt eşiği aşabilir, ama sıralama korunur: eşik gürültülü sağlam kayıtlarla yeniden ayarlanmalıdır.";
  $("#batch-foot").textContent = foot;
}

/* ------------------------------------------------------------------ yöntem: koşul-dışı bırakma */
const RPMS = [800, 1000, 1200], LOADS = [0, 15, 30];

function renderLoco(sel) {
  const fd = S.results.figure;
  const g = $("#loco-grid");
  let html = `<span></span>${RPMS.map((r) => `<span class="lab top">${r} rpm</span>`).join("")}`;
  for (const l of LOADS) {
    html += `<span class="lab">%${l} yük</span>`;
    for (const r of RPMS) {
      const k = `${r}r_${l}`;
      html += `<button type="button" data-k="${k}" class="${k === sel ? "test" : ""}">${k === sel ? "test" : "eğitim"}</button>`;
    }
  }
  g.innerHTML = html;
  const [r, l] = sel.split("r_");
  const ae = fd && fd.folds.cnn_ae[sel], iff = fd && fd.folds.iforest[sel];
  $("#loco-info").innerHTML = `
    <div style="margin-bottom:6px">Test koşulu: <b>${r} rpm, %${l} yük</b><br>
    <span class="muted">Diğer 8 koşulun sağlam kayıtlarıyla eğitilen model bu koşulu hiç görmedi.</span></div>
    ${ae ? `<div class="row"><span>CNN autoencoder AUC</span><b>${fmt(ae.auc, 3)}</b></div>` : ""}
    ${iff ? `<div class="row"><span>Isolation Forest AUC</span><b>${fmt(iff.auc, 3)}</b></div>` : ""}
    <div class="hint">Bir hücreye tıklayarak test koşulunu değiştirin.</div>`;
}

/* ------------------------------------------------------------------ sonuç grafikleri (SVG) */
const FAULTS = [["outer", "Dış bilezik"], ["inner", "İç bilezik"], ["cage", "Kafes kırığı"], ["compound", "Bileşik iç-dış"]];
const svgText = (x, y, s, a = {}) =>
  `<text x="${x}" y="${y}" ${Object.entries(a).map(([k, v]) => `${k}="${v}"`).join(" ")}>${esc(s)}</text>`;

/* yatay nokta-aralık grafiği: her satırda iki seri (CNN AE, IF) */
function dotRange({ rows, domain, ticks, tickFmt, ref, refLabel, width = 560, legend }) {
  const L = 112, R = 78, rowH = 40, top = legend ? 34 : 10, H = top + rows.length * rowH + 26;
  const x = (v) => L + ((v - domain[0]) / (domain[1] - domain[0])) * (width - L - R);
  let s = `<svg viewBox="0 0 ${width} ${H}" role="img">`;
  if (legend) {
    let lx = L;
    for (const [col, lab, dash] of legend) {
      s += dash
        ? `<line x1="${lx}" y1="12" x2="${lx + 16}" y2="12" stroke="${col}" stroke-width="1.5" stroke-dasharray="4 3"/>`
        : `<circle cx="${lx + 6}" cy="12" r="5" fill="${col}"/>`;
      s += svgText(lx + (dash ? 22 : 16), 16, lab, { "font-size": 12, fill: C.ink2 });
      lx += 26 + lab.length * 6.4;
    }
  }
  for (const t of ticks) {
    s += `<line x1="${x(t)}" y1="${top - 4}" x2="${x(t)}" y2="${H - 22}" stroke="${C.rule}" />`;
    s += svgText(x(t), H - 6, tickFmt(t), { "font-size": 11, fill: C.muted, "text-anchor": "middle" });
  }
  if (ref != null) {
    s += `<line x1="${x(ref)}" y1="${top - 4}" x2="${x(ref)}" y2="${H - 22}" stroke="${C.thr}" stroke-width="1.5" stroke-dasharray="4 3"/>`;
    if (refLabel) s += svgText(x(ref) + 4, top + 2, refLabel, { "font-size": 10.5, fill: C.thr });
  }
  rows.forEach((row, i) => {
    const yc = top + i * rowH + rowH / 2;
    if (row.sep) s += `<line x1="0" y1="${yc - rowH / 2}" x2="${width}" y2="${yc - rowH / 2}" stroke="${C.rule2}"/>`;
    s += svgText(L - 12, yc + 4, row.label, { "font-size": 13, fill: C.ink, "text-anchor": "end", "font-weight": row.bold ? 600 : 400 });
    row.series.forEach((p, j) => {
      const y = yc + (j === 0 ? -7 : 7);
      s += `<line x1="${x(p.lo)}" y1="${y}" x2="${x(p.hi)}" y2="${y}" stroke="${p.col}" stroke-width="2" opacity=".5"/>`;
      s += `<circle cx="${x(p.mid)}" cy="${y}" r="5.5" fill="${p.col}" stroke="#fff" stroke-width="1.5"/>`;
      s += svgText(width - R + 22, y + 4, p.text, { "font-size": 12, fill: j === 0 ? C.ink : C.muted, "font-weight": j === 0 ? 600 : 400 });
    });
  });
  return s + "</svg>";
}

function renderResults() {
  const R = S.results, fd = R.figure, boot = R.bootstrap;
  const COL = { cnn_ae: C.accent, iforest: C.iff };

  // özet sayılar
  const aeMargin = (R.margin || []).filter((m) => m.method === "cnn_ae").map((m) => m.min);
  const ifWorst = fd ? fd.faults.iforest["tümü"].min : null;
  const stats = [
    [fmt(boot ? boot.auc_ae : 1, 3), "CNN autoencoder AUC", "görülmemiş koşul · 9 kat × 3 tohum", true],
    [fmt(boot ? boot.auc_if : null, 3), "Isolation Forest AUC", ifWorst != null ? `en kötü koşulda ${fmt(ifWorst, 3)}` : ""],
    [boot ? `+${fmt(boot.diff, 3)}` : "—", "Fark (CNN AE − IF)", boot ? `%95 GA [${fmt(boot.diff_ci[0], 3)}; ${fmt(boot.diff_ci[1], 3)}] · bootstrap` : ""],
    [aeMargin.length ? fmt(Math.min(...aeMargin), 2) : "—", "En kötü ayrım payı", "CNN AE · en zor koşulda bile 1'in üstünde"],
  ];
  $("#stats").innerHTML = stats.map(([v, l, s, a]) =>
    `<div class="stat"><div class="v ${a ? "accent" : ""}">${v}</div><div class="l">${l}</div><div class="s">${s}</div></div>`).join("");

  // arıza türüne göre AUC
  if (fd) {
    const rows = [...FAULTS, ["tümü", "Tüm arızalar"]].map(([k, lab]) => ({
      label: lab, bold: k === "tümü", sep: k === "tümü",
      series: ["cnn_ae", "iforest"].map((m) => {
        const v = fd.faults[m][k];
        return { col: COL[m], lo: v.min, hi: v.max, mid: v.mean, text: fmt(v.mean, 3) };
      }),
    }));
    $("#ch-fault").innerHTML = dotRange({
      rows, domain: [0.2, 1.0], ticks: [0.2, 0.4, 0.6, 0.8, 1.0], tickFmt: (t) => fmt(t, 1),
      ref: 0.5, refLabel: "şans",
      legend: [[C.accent, "CNN autoencoder"], [C.iff, "Isolation Forest"]],
    });
  }

  // koşul ızgarası
  if (fd) {
    const colAt = (v) => {
      const stops = [[0.5, [246, 218, 211]], [0.8, [248, 240, 222]], [1.0, [218, 238, 224]]];
      const t = clamp(v, 0.5, 1.0);
      let k = 0;
      while (k < stops.length - 2 && t > stops[k + 1][0]) k++;
      const [a, b] = [stops[k], stops[k + 1]];
      const u = (t - a[0]) / (b[0] - a[0]);
      return `rgb(${a[1].map((c, i) => Math.round(c + (b[1][i] - c) * u)).join(",")})`;
    };
    let html = `<div class="cond-grid"><span></span>${RPMS.map((r) => `<span class="lab top">${r} rpm</span>`).join("")}`;
    for (const l of LOADS) {
      html += `<span class="lab">%${l} yük</span>`;
      for (const r of RPMS) {
        const k = `${r}r_${l}`, v = fd.folds.iforest[k], a = fd.folds.cnn_ae[k];
        html += `<div class="cond-cell" style="background:${colAt(v.auc)}"><div class="a">${fmt(v.auc, 3)}</div>
          <div class="b">CNN AE ${fmt(a.auc, 3)}</div></div>`;
      }
    }
    html += `</div><div class="scale-key">0,5<i style="background:linear-gradient(90deg,rgb(246,218,211),rgb(248,240,222) 60%,rgb(218,238,224))"></i>1,0
      <span style="margin-left:8px">Isolation Forest 800 rpm'de koşul farkını arızadan ayıramıyor.</span></div>`;
    $("#ch-cond").innerHTML = html;
  }

  // ayrım payı
  if (R.margin && R.margin.length) {
    const rows = FAULTS.map(([k, lab]) => ({
      label: lab,
      series: ["cnn_ae", "iforest"].map((m) => {
        const v = R.margin.find((x) => x.method === m && x.fault === k) || { min: 1, median: 1 };
        return { col: COL[m], lo: v.min, hi: v.median, mid: v.median, text: `${fmt(v.median, 2)} / ${fmt(v.min, 2)}` };
      }),
    }));
    $("#ch-margin").innerHTML = dotRange({
      rows, domain: [0.8, 2.7], ticks: [1, 1.5, 2, 2.5], tickFmt: (t) => fmt(t, 1), ref: 1, refLabel: "boşluk yok",
      legend: [[C.accent, "CNN autoencoder"], [C.iff, "Isolation Forest"]],
    }) + `<p class="chart-note">Nokta: koşulların medyanı · çizginin sol ucu: en kötü koşul. Sağdaki sayılar medyan / en kötü.</p>`;
  }

  // eşik
  const noiseClean = (m) => (R.noise || []).find((x) => x.method === m && x.cond === "temiz");
  const target = (m) => (R.target || []).find((x) => x.method === m && x.cond === "temiz");
  if (noiseClean("cnn_ae") && target("cnn_ae")) {
    const groups = [
      ["Eğitim koşullarının\neşiği", (m) => noiseClean(m)],
      ["Yeni koşulun ilk\n10 dakikasıyla", (m) => target(m)],
    ];
    $("#ch-thr").innerHTML = thresholdChart(groups, COL) +
      `<p class="chart-note">İlk 10 dakikayla ayarlanan eşikte yanlış alarm en kötü koşulda ${pct(target("cnn_ae").worst_far, 0)}:
      sağlam rulmanın skoru aynı kayıt içinde zamanla artıyor. Eşik zaman içinde de güncellenmeli.</p>`;
  }

  // gürültü
  if (R.noise && R.noise.length) {
    const g = (m, c, t = "özgün kalibrasyon") => R.noise.find((x) => x.method === m && x.cond === c && x.thr === t);
    const conds = ["temiz", "+20 dB", "+10 dB"];
    const row = (m) => `<tr><td>${MODEL_NAME[m]}</td>${conds.map((c) => `<td class="r">${fmt(g(m, c) && g(m, c).auc, 3)}</td>`).join("")}</tr>`;
    const re = g("cnn_ae", "+10 dB", "gürültülü kalibrasyon");
    $("#ch-noise").innerHTML = `
      <table class="tbl"><thead><tr><th>AUC</th><th class="r">Temiz</th><th class="r">+20 dB</th><th class="r">+10 dB</th></tr></thead>
      <tbody>${row("cnn_ae")}${row("iforest")}</tbody></table>
      <p class="chart-note">Gürültü sıralamayı bozmuyor, ama eşiği kaydırıyor: gürültüsüz kayıtlardan alınan eşikle sağlam kayıtların
      tamamı alarm veriyor.${re ? ` Eşik +10 dB'lik gürültülü sağlam kayıtlarla yeniden ayarlanınca CNN AE'nin yanlış alarmı
      ${pct(re.far, 0)}'a iniyor, yakalama ${pct(re.recall, 0)} oluyor.` : ""} Canlı analizde gürültü ekleyerek deneyebilirsiniz.</p>`;
  }

  // fan
  if (R.fan && R.fan.length && R.fan_ids) $("#ch-fan").innerHTML = fanChart(R, COL);
}

function thresholdChart(groups, COL) {
  const W = 560, L = 128, gapP = 26, pw = (W - L - gapP) / 2, rowH = 18, groupH = 2 * rowH + 18, top = 30;
  const H = top + groups.length * groupH + 8;
  let s = `<svg viewBox="0 0 ${W} ${H}" role="img">`;
  const panels = [["Yakalama", "recall", L], ["Yanlış alarm", "far", L + pw + gapP]];
  for (const [title, key, x0] of panels) {
    s += svgText(x0, 14, title, { "font-size": 12.5, fill: C.ink, "font-weight": 600 });
    s += svgText(x0 + pw, 14, key === "far" ? "düşük iyi" : "yüksek iyi", { "font-size": 11, fill: C.muted, "text-anchor": "end" });
    s += `<line x1="${x0}" y1="${top - 6}" x2="${x0}" y2="${H - 6}" stroke="${C.rule2}"/>`;
    if (key === "far") {
      const tx = x0 + 0.05 * (pw - 44);
      s += `<line x1="${tx}" y1="${top - 6}" x2="${tx}" y2="${H - 6}" stroke="${C.thr}" stroke-dasharray="3 3" stroke-width="1.3"/>`;
    }
  }
  groups.forEach(([label, get], gi) => {
    const y0 = top + gi * groupH;
    const lines = label.split("\n");
    lines.forEach((ln, k) => {
      s += svgText(L - 14, y0 + rowH + 4 + (k - (lines.length - 1) / 2) * 15, ln, { "font-size": 12.5, fill: C.ink, "text-anchor": "end" });
    });
    ["cnn_ae", "iforest"].forEach((m, j) => {
      const v = get(m);
      if (!v) return;
      const y = y0 + j * rowH;
      for (const [, key, x0] of panels) {
        const val = v[key], bw = Math.max(1, val * (pw - 44));
        s += `<rect x="${x0}" y="${y + 2}" width="${bw}" height="${rowH - 6}" fill="${COL[m]}" rx="2"/>`;
        let lab = pct(val, val < 0.995 && val > 0.005 ? 1 : 0);
        if (key === "far" && v.far_sd) lab += ` ±${nf(1).format(v.far_sd * 100)}`;
        s += svgText(x0 + bw + 5, y + rowH - 6, lab, { "font-size": 11.5, fill: j === 0 ? C.ink : C.muted, "font-weight": j === 0 ? 600 : 400 });
      }
    });
  });
  s += "</svg>";
  s += `<div class="scale-key" style="margin-top:4px"><span><span class="dot" style="background:${COL.cnn_ae}"></span>CNN autoencoder</span>
    <span style="margin-left:12px"><span class="dot" style="background:${COL.iforest}"></span>Isolation Forest</span>
    <span style="margin-left:12px"><span style="display:inline-block;width:14px;border-top:1.5px dashed ${C.thr};vertical-align:middle;margin-right:6px"></span>hedef %5</span></div>`;
  return s;
}

function fanChart(R, COL) {
  const ids = Object.keys(R.fan_ids.cnn_ae || {}).sort();
  const W = 560, L = 40, B = 26, T = 14, H = 210, lo = 0.4, hi = 0.9;
  const pw = W - L - 10, gw = pw / ids.length, bw = Math.min(30, gw / 3.2);
  const y = (v) => T + (1 - (clamp(v, lo, hi) - lo) / (hi - lo)) * (H - T - B);
  let s = `<svg viewBox="0 0 ${W} ${H}" role="img">`;
  for (const t of [0.4, 0.5, 0.6, 0.7, 0.8, 0.9]) {
    s += `<line x1="${L}" y1="${y(t)}" x2="${W - 10}" y2="${y(t)}" stroke="${t === 0.5 ? C.thr : C.rule}" ${t === 0.5 ? 'stroke-dasharray="4 3" stroke-width="1.3"' : ""}/>`;
    s += svgText(L - 8, y(t) + 4, fmt(t, 1), { "font-size": 11, fill: C.muted, "text-anchor": "end" });
  }
  s += svgText(W - 12, y(0.5) - 5, "şans", { "font-size": 10.5, fill: C.thr, "text-anchor": "end" });
  ids.forEach((id, i) => {
    const cx = L + gw * i + gw / 2;
    ["cnn_ae", "iforest"].forEach((m, j) => {
      const v = R.fan_ids[m][id];
      const x = cx + (j === 0 ? -bw - 2 : 2);
      s += `<rect x="${x}" y="${y(v)}" width="${bw}" height="${y(lo) - y(v)}" fill="${COL[m]}" rx="2"/>`;
      s += svgText(x + bw / 2, y(v) - 5, fmt(v, 2), { "font-size": 10.5, fill: j === 0 ? C.ink : C.muted, "text-anchor": "middle" });
    });
    s += svgText(cx, H - 8, id.replace("id_", "fan "), { "font-size": 12, fill: C.ink2, "text-anchor": "middle" });
  });
  s += "</svg>";
  const ae = R.fan.find((x) => x.method === "cnn_ae"), iff = R.fan.find((x) => x.method === "iforest");
  return s + `<p class="chart-note">Ortalama AUC: CNN AE ${fmt(ae.auc, 3)}, Isolation Forest ${fmt(iff.auc, 3)}. Kazanç tek bir fana
    dayanıyor; iki fanda iki yöntem de şans düzeyinde. Eşik yanlış alarmı ${pct(ae.far, 1)}'de tuttu ama arızaların yalnızca
    ${pct(ae.recall, 0)}'sini yakaladı. Rulman verisinde arıza sese çok daha belirgin yansıyor.</p>`;
}

/* ------------------------------------------------------------------ olaylar */
function bindUI() {
  document.addEventListener("click", (e) => {
    const exb = e.target.closest(".ex");
    if (exb) { select(exb.dataset.src); return; }
    const tr = e.target.closest("tr.click");
    if (tr) { select(tr.dataset.src); $("#analiz").scrollIntoView({ behavior: "smooth" }); return; }
    const act = e.target.closest("[data-act='all']");
    if (act) { e.preventDefault(); runAll(); return; }
    const lb = e.target.closest("#loco-grid button");
    if (lb) renderLoco(lb.dataset.k);
  });
  $("#snr-seg").addEventListener("click", (e) => {
    const b = e.target.closest("button");
    if (b) setSnr(b.dataset.snr);
  });
  $("#view-seg").addEventListener("click", (e) => {
    const b = e.target.closest("button");
    if (!b) return;
    S.view = b.dataset.view;
    $$("#view-seg button").forEach((x) => x.classList.toggle("on", x === b));
    setViewDesc();
    drawJoint();
  });
  $("#run-all").addEventListener("click", () => runAll());
  $("#play").addEventListener("click", togglePlay);

  const a = audio();
  a.addEventListener("play", () => { $("#play").classList.add("playing"); cancelAnimationFrame(raf); raf = requestAnimationFrame(tick); });
  a.addEventListener("pause", () => { $("#play").classList.remove("playing"); tick(); });
  a.addEventListener("ended", () => { $("#play").classList.remove("playing"); });
  a.addEventListener("loadedmetadata", updateTime);
  a.addEventListener("seeked", tick);

  $(".wave-box").addEventListener("click", (e) => {
    const r = e.currentTarget.getBoundingClientRect();
    seekFrac((e.clientX - r.left) / r.width);
  });
  $("#joint").addEventListener("click", (e) => {
    const G = S.geom;
    if (!G) return;
    const r = e.currentTarget.getBoundingClientRect();
    const x = e.clientX - r.left;
    if (x >= G.main.x && x <= G.main.x + G.main.w) seekFrac((x - G.main.x) / G.main.w);
  });

  // dosya yükleme
  const drop = $("#drop");
  $("#file").addEventListener("change", (e) => { upload(e.target.files[0]); e.target.value = ""; });
  ["dragenter", "dragover"].forEach((t) => drop.addEventListener(t, (e) => { e.preventDefault(); drop.classList.add("over"); }));
  ["dragleave", "drop"].forEach((t) => drop.addEventListener(t, () => drop.classList.remove("over")));
  drop.addEventListener("drop", (e) => { e.preventDefault(); upload(e.dataTransfer.files[0]); });
  window.addEventListener("dragover", (e) => e.preventDefault());
  window.addEventListener("drop", (e) => e.preventDefault());

  // klavye
  document.addEventListener("keydown", (e) => {
    if (e.metaKey || e.ctrlKey || e.altKey || /INPUT|TEXTAREA|SELECT/.test(e.target.tagName)) return;
    if (e.code === "Space") {
      e.preventDefault();
      if (document.activeElement && document.activeElement !== document.body) document.activeElement.blur();
      togglePlay();
    } else if (/^[1-9]$/.test(e.key) && S.info) {
      const ex = S.info.examples[Number(e.key) - 1];
      if (ex) select(ex.id);
    }
  });

  // yeniden boyutlandırma
  let rt;
  window.addEventListener("resize", () => {
    clearTimeout(rt);
    rt = setTimeout(() => { drawJoint(); drawWave(); drawPlayhead(); }, 80);
  });

  // gezinme çubuğunda etkin bölüm
  const links = $$(".nav a");
  const io = new IntersectionObserver((ents) => {
    for (const en of ents) {
      if (en.isIntersecting) links.forEach((l) => l.classList.toggle("on", l.getAttribute("href") === `#${en.target.id}`));
    }
  }, { rootMargin: "-45% 0px -50% 0px" });
  $$("main section[id]").forEach((s) => io.observe(s));
}

init();
