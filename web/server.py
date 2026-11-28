"""Sunum arayüzü — yerel web sunucusu.

    python web/server.py                 # http://localhost:8000 adresini tarayıcıda açar
    python web/server.py --port 8080 --no-browser

Yalnızca Python standart kütüphanesi ve projenin kendi modülleri kullanılır (ek paket gerekmez).
Rulman (Guilin) demo modelleri checkpoints_guilin/ klasöründen yüklenir; yeniden eğitim veya yeniden
eşik hesabı yapılmaz. Sonuç sayfası results_guilin/ ve results/ klasörlerindeki dosyalardan okunur.
"""
from __future__ import annotations

import argparse
import io
import json
import re
import sys
import threading
import time
import uuid
import webbrowser
from collections import OrderedDict
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

ROOT = Path(__file__).resolve().parents[1]
STATIC = Path(__file__).resolve().parent / "static"
sys.path.insert(0, str(ROOT))
if __name__ == "__main__":
    print("Başlatılıyor (kütüphaneler yükleniyor)…", flush=True)

import librosa  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import soundfile as sf  # noqa: E402

from src.detectors import METHOD_LABELS, available_detectors, load_detector  # noqa: E402
from src.features import AudioTooShortError, load_audio, make_windows  # noqa: E402
from src.noise import add_white_noise, file_rng  # noqa: E402
from src.utils import load_config  # noqa: E402

NOISE_SEED = 1234                      # deneydeki gürültü tohumu (run_config.json)
SNR_CHOICES = (20.0, 10.0)
P_REF = 20e-6                          # dB SPL referansı (Pa)
MAX_UPLOAD = 40 * 1024 * 1024
STATES = OrderedDict([                 # durum → (kısa ad, uzun ad)
    ("normal", ("Sağlam", "Sağlam rulman")),
    ("outer", ("Dış bilezik", "Dış bilezik çukurlaşması")),
    ("inner", ("İç bilezik", "İç bilezik çukurlaşması")),
    ("cage", ("Kafes", "Kafes kırığı")),
    ("compound", ("Bileşik", "Bileşik iç-dış bilezik çukurlaşması")),
])
FAULT_TR = {"dış bilezik": "outer", "iç bilezik": "inner", "kafes kırığı": "cage",
            "bileşik iç-dış": "compound", "tüm arızalar": "all"}
EX_RE = re.compile(r"^(?P<state>[a-z]+)_(?P<rpm>\d+)r_(?P<load>\d+)_f(?P<part>\d+)_c(?P<clip>\d+)\.wav$")


# ----------------------------------------------------------------------------------------------
# Modeller ve örnekler
# ----------------------------------------------------------------------------------------------
class Engine:
    def __init__(self, config_path: Path):
        self.cfg = load_config(config_path)
        found = available_detectors(self.cfg)
        if not found:
            raise SystemExit(
                f"Kalibre edilmiş model bulunamadı: {self.cfg['paths']['checkpoints']}\n"
                "README'deki 'Guilin' bölümüne bakın (Colab'dan guilin_sonuclar.zip'i repo köküne açın).")
        self.dets = {}
        for d in sorted(found, key=lambda d: (d["method"] != "cnn_ae", d["seed"] or 0)):
            if d["method"] not in self.dets:       # yöntem başına bir model (CNN AE: ilk tohum)
                self.dets[d["method"]] = load_detector(d["method"], d["dir"])
        self.fcfg = next(iter(self.dets.values())).fcfg
        self.lock = threading.Lock()
        self.uploads: OrderedDict[str, tuple[str, bytes]] = OrderedDict()
        self.examples = self._load_examples()
        self.mel_hz = librosa.mel_frequencies(self.fcfg["n_mels"] + 2, fmin=self.fcfg["fmin"],
                                              fmax=self.fcfg["fmax"])[1:-1]
        self.db_range = self._display_range()

    # --- örnek klipler ---
    def _load_examples(self) -> list[dict]:
        p = Path(self.cfg["paths"]["split"])
        if not p.exists():
            return []
        rows = []
        for r in pd.read_csv(p).itertuples():
            path = ROOT / r.path
            m = EX_RE.match(path.name)
            if not path.exists() or not m:
                continue
            st = m["state"]
            rows.append({"id": f"ex:{path.stem}", "file": path.name, "path": str(path), "state": st,
                         "short": STATES.get(st, (st, st))[0], "name": STATES.get(st, (st, st))[1],
                         "fault": st != "normal", "rpm": int(m["rpm"]), "load": int(m["load"]),
                         "part": int(m["part"]), "clip": int(m["clip"]),
                         "calibration": st == "normal" and int(m["part"]) == 5})
        order = list(STATES)
        return sorted(rows, key=lambda r: (order.index(r["state"]) if r["state"] in order else 99, r["file"]))

    def _display_range(self) -> tuple[float, float]:
        """Spektrogram renk ölçeği: örnek kliplerin ortak aralığı (kayıtlar aynı ölçekte görünsün)."""
        vals = []
        for ex in self.examples:
            y = load_audio(ex["path"], self.fcfg["sr"])
            vals.append(self.dets[next(iter(self.dets))].logmel_from_waveform(y).ravel())
        if not vals:
            return (-90.0, -20.0)
        v = np.concatenate(vals)
        return (float(np.percentile(v, 1)), float(np.percentile(v, 99.8)))

    # --- kaynak çözümleme ---
    def source(self, src: str) -> tuple[str, bytes, dict | None]:
        if src.startswith("ex:"):
            ex = next((e for e in self.examples if e["id"] == src), None)
            if ex is None:
                raise KeyError("Örnek bulunamadı")
            return ex["file"], Path(ex["path"]).read_bytes(), ex
        if src.startswith("up:") and src[3:] in self.uploads:
            name, data = self.uploads[src[3:]]
            return name, data, None
        raise KeyError("Kayıt bulunamadı (sayfayı yenileyip yeniden yükleyin)")

    def add_upload(self, name: str, data: bytes) -> str:
        sf.info(io.BytesIO(data))  # geçerli ses dosyası değilse hata verir
        key = uuid.uuid4().hex[:12]
        self.uploads[key] = (name, data)
        while len(self.uploads) > 20:
            self.uploads.popitem(last=False)
        return f"up:{key}"

    def waveform(self, src: str, snr: float | None) -> tuple[np.ndarray, str, dict, dict | None]:
        name, data, ex = self.source(src)
        info = sf.info(io.BytesIO(data))
        y = load_audio(io.BytesIO(data), self.fcfg["sr"])
        if snr:
            y = add_white_noise(y, snr, file_rng(NOISE_SEED, snr, name))
        meta = {"orig_sr": int(info.samplerate), "channels": int(info.channels),
                "orig_duration": float(info.duration)}
        return y, name, meta, ex

    def audio_wav(self, src: str, snr: float | None) -> bytes:
        if not snr:
            return self.source(src)[1]
        y, *_ = self.waveform(src, snr)
        buf = io.BytesIO()
        peak = float(np.abs(y).max()) or 1.0
        sf.write(buf, y / max(peak, 1.0) if peak > 1 else y, self.fcfg["sr"], format="WAV", subtype="PCM_16")
        return buf.getvalue()

    # --- analiz ---
    def analyze(self, src: str, snr: float | None, light: bool = False) -> dict:
        y, name, meta, ex = self.waveform(src, snr)
        fc = self.fcfg
        notes = []
        if not np.isfinite(y).all():
            raise ValueError("Kayıt geçersiz değerler içeriyor.")
        rms = float(np.sqrt(np.mean(y.astype(np.float64) ** 2)))
        if rms < self.cfg["data"]["silence_rms"]:
            raise ValueError("Kayıt sessiz; analiz edilemez.")
        if meta["orig_sr"] != fc["sr"]:
            notes.append(f"Örnekleme hızı {meta['orig_sr']:,} Hz → {fc['sr']:,} Hz'e çevrildi.".replace(",", "."))
        if meta["channels"] > 1:
            notes.append(f"{meta['channels']} kanal tek kanala indirildi.")
        if not 8 <= meta["orig_duration"] <= 12:
            notes.append(f"Kayıt {meta['orig_duration']:.1f} sn; modeller 10 sn'lik kliplerle eğitildi.".replace(".", ",", 1))

        with self.lock:
            any_det = next(iter(self.dets.values()))
            logmel = any_det.logmel_from_waveform(y)
            if logmel.shape[1] < fc["frames"]:
                raise AudioTooShortError(f"Kayıt çok kısa: en az {fc['frames'] * fc['hop_length'] / fc['sr']:.1f} sn gerekli.")
            models = {}
            for method, det in self.dets.items():
                score = float(det.score_logmels([logmel])[0])
                thr = float(det.threshold)
                models[method] = {"label": METHOD_LABELS[method].replace(" (referans)", ""),
                                  "score": score, "threshold": thr, "ratio": score / thr if thr else None,
                                  "anomalous": bool(score > thr)}
            ae = self.dets.get("cnn_ae")
            detail = self._ae_detail(ae, logmel) if (ae is not None and not light) else None

        out = {"source": src, "name": name, "snr": snr, "notes": notes, "models": models,
               "duration": len(y) / fc["sr"], "example": _public_example(ex)}
        if light:
            return out
        T = logmel.shape[1]
        sec_per_frame = fc["hop_length"] / fc["sr"]
        rng = self.db_range if ex is not None else (float(np.percentile(logmel, 1)), float(np.percentile(logmel, 99.8)))
        out.update({
            "rms_pa": rms,
            "spl_db": 20 * np.log10(rms / P_REF) if ex is not None else None,
            "envelope": _envelope(y, 1400),
            "spec": {"n_mels": int(logmel.shape[0]), "frames": int(T), "sec_per_frame": sec_per_frame,
                     "range": rng, "logmel": _q(logmel, 1)},
        })
        if detail:
            out["ae"] = detail
        return out

    def _ae_detail(self, det, logmel: np.ndarray) -> dict:
        """Yeniden oluşturma, hata haritası, pencere ve bant hataları (yalnızca açıklama amaçlı)."""
        torch = det.torch
        fc = det.fcfg
        z = det.scaler.transform(logmel)
        win, starts = make_windows(z, fc["frames"], fc["window_hop"])
        with torch.no_grad():
            rec = det.model(torch.from_numpy(win[:, None]).to(det.device)).cpu().numpy()[:, 0]
        err_w = ((rec - win) ** 2).mean(axis=(1, 2))
        n_mels, T = z.shape
        acc = np.zeros_like(z)
        cnt = np.zeros((1, T), np.float32)
        err_map = np.zeros_like(z)
        for s, r, w in zip(starts, rec, win):
            acc[:, s:s + fc["frames"]] += r
            err_map[:, s:s + fc["frames"]] += (r - w) ** 2
            cnt[:, s:s + fc["frames"]] += 1
        cnt[cnt == 0] = 1
        rec_z = acc / cnt
        err_map /= cnt
        rec_db = rec_z * det.scaler.std[:, None] + det.scaler.mean[:, None]
        band = ((rec - win) ** 2).mean(axis=(0, 2))  # mel bandı başına, pencereler üzerinden ortalama
        return {
            "windows": [{"start": int(s), "end": int(s + fc["frames"]), "err": float(e)} for s, e in zip(starts, err_w)],
            "band_err": _q(band, 4),
            "recon": _q(rec_db, 1),
            "err_map": _q(err_map, 3),
            "err_cap": float(np.percentile(err_map, 99.5)),
        }

    # --- toplu çalıştırma ---
    def batch(self, snr: float | None) -> list[dict]:
        return [self.analyze(ex["id"], snr, light=True) for ex in self.examples]

    def info(self) -> dict:
        fc = self.fcfg
        lo, hi = librosa.hz_to_mel(fc["fmin"]), librosa.hz_to_mel(fc["fmax"])
        ticks = [{"hz": f, "pos": float((librosa.hz_to_mel(f) - lo) / (hi - lo) * fc["n_mels"])}
                 for f in (250, 500, 1000, 2000, 4000, 8000, 16000) if fc["fmin"] <= f <= fc["fmax"]]
        models = []
        for method, det in self.dets.items():
            m = {"method": method, "label": METHOD_LABELS[method].replace(" (referans)", ""),
                 "threshold": float(det.threshold), "seed": det.meta.get("seed")}
            if method == "cnn_ae":
                m.update(best_epoch=det.meta.get("best_epoch"), val_loss=det.meta.get("best_val_loss"),
                         params=int(sum(p.numel() for p in det.model.parameters())))
            models.append(m)
        return {"models": models, "examples": [_public_example(e) for e in self.examples],
                "features": {k: fc[k] for k in ("sr", "n_fft", "hop_length", "n_mels", "fmin", "fmax", "frames", "window_hop")},
                "freq_ticks": ticks, "mel_hz": [round(float(h), 1) for h in self.mel_hz],
                "snr_choices": list(SNR_CHOICES), "states": {k: {"short": v[0], "name": v[1]} for k, v in STATES.items()}}


def _public_example(ex: dict | None) -> dict | None:
    if ex is None:
        return None
    return {k: v for k, v in ex.items() if k != "path"}


def _q(a: np.ndarray, nd: int):
    return np.round(np.asarray(a, dtype=np.float64), nd).tolist()


def _envelope(y: np.ndarray, n: int) -> dict:
    n = min(n, len(y))
    edges = np.linspace(0, len(y), n + 1).astype(int)
    mn = np.minimum.reduceat(y, edges[:-1])
    mx = np.maximum.reduceat(y, edges[:-1])
    return {"min": _q(mn, 5), "max": _q(mx, 5)}


# ----------------------------------------------------------------------------------------------
# Sonuç dosyalarını okuma (results_guilin/, results/)
# ----------------------------------------------------------------------------------------------
def md_tables(path: Path) -> dict[str, list[dict]]:
    """Markdown dosyasındaki tabloları başlıklarına göre döndürür (başlık başına ilk tablo)."""
    if not path.exists():
        return {}
    out, heading, block = {}, "", []

    def flush():
        if len(block) >= 2 and heading not in out:
            head = [c.strip() for c in block[0].strip().strip("|").split("|")]
            rows = []
            for line in block[2:]:
                cells = [c.strip() for c in line.strip().strip("|").split("|")]
                rows.append(dict(zip(head, cells)))
            out[heading] = rows

    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith("#"):
            flush()
            block = []
            heading = line.lstrip("#").strip()
        elif line.startswith("|"):
            block.append(line)
        else:
            flush()
            block = []
    flush()
    return out


def _find(tables: dict, prefix: str) -> list[dict]:
    return next((v for k, v in tables.items() if k.startswith(prefix)), [])


def num(s: str):
    """'1,000 ± 0,000' → (1.0, 0.0); '0,881' → (0.881, None); sayı yoksa (None, None)."""
    s = (s or "").replace("**", "").strip()
    m = re.match(r"^(-?\d+(?:[.,]\d+)?)(?:\s*±\s*(\d+(?:[.,]\d+)?))?", s)
    if not m:
        return None, None
    v = float(m[1].replace(",", "."))
    sd = float(m[2].replace(",", ".")) if m[2] else None
    return v, sd


def method_key(s: str) -> str:
    return "iforest" if s.lower().startswith("isolation") else "cnn_ae"


def build_results() -> dict:
    R = ROOT / "results_guilin"
    res: dict = {}
    try:
        res["figure"] = json.loads((R / "figure_data.json").read_text(encoding="utf-8"))
    except Exception:
        pass
    for name in ("bootstrap", "run_config"):
        try:
            res[name] = json.loads((R / f"{name}.json").read_text(encoding="utf-8"))
        except Exception:
            pass

    summ = md_tables(R / "summary.md")
    faults = []
    for r in _find(summ, "Temiz test"):
        faults.append({"method": method_key(r["Yöntem"]), "fault": FAULT_TR.get(r["Arıza"], r["Arıza"]),
                       "auc": num(r["AUC"])[0], "pauc": num(r["pAUC"])[0], "min_auc": num(r["En düşük kat AUC"])[0]})
    res["faults"] = faults
    noise = []
    for r in _find(summ, "Gürültü"):
        noise.append({"method": method_key(r["Yöntem"]), "cond": r["Koşul"], "thr": r["Eşik"],
                      "auc": num(r["AUC"])[0], "recall": num(r["Yakalama"])[0], "far": num(r["Yanlış alarm"])[0]})
    res["noise"] = noise
    same = _find(summ, "Aynı gün")
    res["same_day"] = [{"method": method_key(r["Yöntem"]), "auc": num(r["AUC (kat ortalaması)"])[0],
                        "folds": num(r["Kat sayısı"])[0]} for r in same]

    tc = md_tables(R / "target_calibration.md")
    res["target"] = [{"method": method_key(r["Yöntem"]), "cond": r["Koşul"],
                      "recall": num(r["Yakalama"])[0], "far": num(r["Yanlış alarm"])[0],
                      "far_sd": num(r["Yanlış alarm"])[1], "worst_far": num(r["En kötü kat yanlış alarm"])[0],
                      "f1": num(r["F1"])[0]} for r in _find(tc, "Tüm arızalar")]
    margin = []
    for r in _find(tc, "Ayrım payı"):
        mk = method_key(r["Yöntem"])
        for k, v in r.items():
            if k in FAULT_TR and "/" in v:
                med, low = (num(x)[0] for x in v.split("/"))
                margin.append({"method": mk, "fault": FAULT_TR[k], "median": med, "min": low})
    res["margin"] = margin

    fan = md_tables(ROOT / "results" / "summary.md")
    res["fan"] = [{"method": method_key(r["Yöntem"]), "auc": num(r["AUC"])[0], "recall": num(r["Recall"])[0],
                   "far": num(r["Yanlış alarm"])[0]} for r in _find(fan, "Kimliklerin")]
    fan_ids = {}
    for r in _find(fan, "Kimlik başına"):
        mk, mid = method_key(r["Yöntem"]), r["Kimlik"].replace("fan ", "")
        fan_ids.setdefault(mk, {}).setdefault(mid, []).append(num(r["AUC"])[0])
    res["fan_ids"] = {mk: {k: float(np.mean(v)) for k, v in d.items()} for mk, d in fan_ids.items()}
    return res


# ----------------------------------------------------------------------------------------------
# HTTP
# ----------------------------------------------------------------------------------------------
CTYPES = {".html": "text/html; charset=utf-8", ".css": "text/css; charset=utf-8",
          ".js": "application/javascript; charset=utf-8", ".svg": "image/svg+xml", ".png": "image/png",
          ".ico": "image/x-icon", ".json": "application/json"}


def make_handler(engine: Engine, results: dict):
    class Handler(BaseHTTPRequestHandler):
        server_version = "ArizaTespit/1.0"

        def log_message(self, fmt, *args):  # sade konsol
            if "/api/" in (args[0] if args else ""):
                sys.stderr.write(f"  {time.strftime('%H:%M:%S')}  {args[0]}\n")

        # --- yardımcılar ---
        def _send(self, code: int, body: bytes, ctype: str, extra: dict | None = None):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            for k, v in (extra or {}).items():
                self.send_header(k, v)
            self.end_headers()
            if self.command != "HEAD":
                self.wfile.write(body)

        def _json(self, obj, code: int = 200):
            self._send(code, json.dumps(obj, ensure_ascii=False, allow_nan=False).encode("utf-8"),
                       "application/json; charset=utf-8")

        def _error(self, msg: str, code: int = 400):
            self._json({"error": msg}, code)

        def _params(self):
            u = urlparse(self.path)
            q = {k: v[0] for k, v in parse_qs(u.query).items()}
            snr = q.get("snr")
            try:
                snr = float(snr) if snr not in (None, "", "0", "none") else None
            except ValueError:
                snr = None
            if snr is not None and snr not in SNR_CHOICES:
                snr = None
            return u.path, q, snr

        # --- GET ---
        def do_HEAD(self):
            self.do_GET()

        def do_GET(self):
            path, q, snr = self._params()
            try:
                if path == "/api/info":
                    return self._json(engine.info())
                if path == "/api/results":
                    return self._json(results)
                if path == "/api/analyze":
                    return self._json(engine.analyze(q.get("src", ""), snr))
                if path == "/api/batch":
                    return self._json(engine.batch(snr))
                if path == "/api/audio":
                    return self._send(200, engine.audio_wav(q.get("src", ""), snr), "audio/wav")
                if path.startswith("/figures/"):
                    f = (ROOT / "results_guilin" / "figures" / Path(path).name)
                    if f.exists():
                        return self._send(200, f.read_bytes(), "image/png")
                    return self._error("Bulunamadı", 404)
                return self._static(path)
            except KeyError as e:
                return self._error(str(e).strip("'\""), 404)
            except (ValueError, AudioTooShortError) as e:
                return self._error(str(e), 422)
            except Exception as e:  # beklenmeyen hata: sunucu çalışmaya devam eder
                return self._error(f"Sunucu hatası: {type(e).__name__}: {e}", 500)

        def _static(self, path: str):
            rel = "index.html" if path in ("/", "") else path.lstrip("/")
            f = (STATIC / rel).resolve()
            if STATIC.resolve() not in f.parents or not f.is_file():
                return self._error("Bulunamadı", 404)
            self._send(200, f.read_bytes(), CTYPES.get(f.suffix, "application/octet-stream"))

        # --- POST: WAV yükleme (gövde = ham dosya baytları) ---
        def do_POST(self):
            path, q, _ = self._params()
            if path != "/api/upload":
                return self._error("Bulunamadı", 404)
            n = int(self.headers.get("Content-Length") or 0)
            if n <= 0 or n > MAX_UPLOAD:
                return self._error("Dosya boş veya çok büyük (en fazla 40 MB).", 413)
            data = self.rfile.read(n)
            name = Path(q.get("name", "kayit.wav")).name[:120]
            try:
                src = engine.add_upload(name, data)
            except Exception:
                return self._error("Dosya okunamadı: geçerli bir WAV (veya FLAC/OGG) dosyası değil.", 422)
            self._json({"src": src, "name": name})

    return Handler


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(ROOT / "configs" / "guilin.yaml"))
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--no-browser", action="store_true")
    a = ap.parse_args()

    t0 = time.time()
    print("Modeller yükleniyor…", flush=True)
    engine = Engine(Path(a.config))
    results = build_results()
    for ex in engine.examples[:1]:  # ilk istek hızlı olsun (librosa/torch ısınması)
        engine.analyze(ex["id"], None)
    print(f"  {', '.join(m['label'] for m in engine.info()['models'])} · {len(engine.examples)} örnek klip "
          f"· {time.time() - t0:.1f} sn", flush=True)

    httpd = None
    for port in range(a.port, a.port + 11):
        try:
            httpd = ThreadingHTTPServer((a.host, port), make_handler(engine, results))
            break
        except OSError:
            continue
    if httpd is None:
        raise SystemExit(f"{a.port}–{a.port + 10} arası boş port bulunamadı.")
    url = f"http://{'localhost' if a.host in ('127.0.0.1', '0.0.0.0') else a.host}:{httpd.server_port}"
    print(f"\nArayüz hazır: {url}\nKapatmak için Ctrl+C.\n", flush=True)
    if not a.no_browser:
        threading.Timer(0.6, lambda: webbrowser.open(url)).start()
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nKapatıldı.")
    finally:
        httpd.server_close()


if __name__ == "__main__":
    main()
