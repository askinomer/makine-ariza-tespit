"""V2 arayüzü — akustik rulman arıza tespit ve sınıflandırma (yerel web sunucusu).

    python web_v2/server.py                # http://127.0.0.1:8000 (doluysa sıradaki boş port; konsolda yazılır)
    python web_v2/server.py --port 8100 --no-browser

Model paketi: checkpoints_v2/bundle/ (scripts/v2_calibrate.py üretir). Paket yoksa sunucu açılır ama analiz
yapmaz ve skor göstermez. V1 arayüzü (web/server.py) ve V1 modelleri (checkpoints_guilin/) kullanılmaz.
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
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

ROOT = Path(__file__).resolve().parents[1]
STATIC = Path(__file__).resolve().parent / "static"
sys.path.insert(0, str(ROOT))
if __name__ == "__main__":
    print("Başlatılıyor (kütüphaneler yükleniyor)…", flush=True)

import numpy as np  # noqa: E402
import soundfile as sf  # noqa: E402
import torch  # noqa: E402

from src.v2 import features as F  # noqa: E402
from src.v2 import paths  # noqa: E402
from src.v2.data import CLASS_TR, CLASSES, SR  # noqa: E402
from src.v2.decision import REASON_TR, Policy, decide, label_tr, ood_score  # noqa: E402
from src.v2.engine import add_noise_np, clip_rng  # noqa: E402
from src.v2.metrics import aggregate, softmax  # noqa: E402
from src.v2.models import ConvAutoencoder, build_classifier, grad_cam  # noqa: E402

BUNDLE = paths.CKPT / "bundle"
RESULTS = paths.RESULTS
EXAMPLES = paths.EXAMPLES
MAX_UPLOAD = 40 * 1024 * 1024
MIN_SECONDS = 4.0                       # en az bir 128 adımlık pencere (≈4 sn)
SNR_CHOICES = (20.0, 10.0)
P_REF = 20e-6


class Engine:
    def __init__(self):
        self.ready = (BUNDLE / "bundle.json").exists()
        self.uploads: OrderedDict[str, tuple[str, bytes]] = OrderedDict()
        self.lock = threading.Lock()
        if not self.ready:
            self.b = None
            self.examples = []
            return
        self.b = b = json.loads((BUNDLE / "bundle.json").read_text())
        c = b["classifier"]
        self.fc = c["features"]
        self.clf = build_classifier(c["arch"], pretrained=False)
        self.clf.load_state_dict(torch.load(BUNDLE / "classifier.pt", map_location="cpu", weights_only=True))
        self.clf.eval()
        self.scaler = F.BandScaler.from_state(c["scaler"])
        self.lm = F.LogMel(self.fc)
        a = b["ae"]
        self.afc = a["features"]
        self.ae = ConvAutoencoder(self.afc["n_mels"], self.afc["frames"], a["bottleneck"])
        self.ae.load_state_dict(torch.load(BUNDLE / "ae.pt", map_location="cpu", weights_only=True))
        self.ae.eval()
        self.ascaler = F.BandScaler.from_state(a["scaler"])
        self.alm = F.LogMel(self.afc)
        import joblib
        self.iforest = joblib.load(BUNDLE / "iforest.joblib")
        self.policy = Policy(**{k: v for k, v in b["policy"].items() if k in Policy.__dataclass_fields__})
        self.mu = np.asarray(b["ood"]["class_means"])
        self.prec = np.asarray(b["ood"]["precision"])
        self.examples = [e for e in b["examples"] if (EXAMPLES / e["file"]).exists()]
        import librosa
        self.mel_hz = {n: librosa.mel_frequencies(n + 2, fmin=0, fmax=self.fc["fmax"])[1:-1].tolist()
                       for n in (self.fc["n_mels"], self.afc["n_mels"])}

    # --- kaynaklar ---
    def source(self, src: str):
        if src.startswith("ex:"):
            ex = next((e for e in self.examples if e["id"] == src), None)
            if ex is None:
                raise KeyError("Örnek bulunamadı")
            return ex["file"], (EXAMPLES / ex["file"]).read_bytes(), ex
        if src.startswith("up:") and src[3:] in self.uploads:
            n, d = self.uploads[src[3:]]
            return n, d, None
        raise KeyError("Kayıt bulunamadı (sayfayı yenileyip yeniden yükleyin)")

    def add_upload(self, name: str, data: bytes) -> str:
        sf.info(io.BytesIO(data))
        k = uuid.uuid4().hex[:12]
        self.uploads[k] = (name, data)
        while len(self.uploads) > 20:
            self.uploads.popitem(last=False)
        return f"up:{k}"

    def wave(self, src: str, snr: float | None):
        name, data, ex = self.source(src)
        try:
            info = sf.info(io.BytesIO(data))
            y, sr = sf.read(io.BytesIO(data), dtype="float32", always_2d=True)
        except Exception:
            raise ValueError("Dosya okunamadı: desteklenen bir ses dosyası değil (WAV/FLAC/OGG) veya bozuk.")
        y = y.mean(1)
        if sr != SR:
            import librosa
            y = librosa.resample(y, orig_sr=sr, target_sr=SR).astype(np.float32)
        clean = y.copy()
        if snr:
            y = add_noise_np(y, snr, clip_rng(name, f"gui_white_{snr:g}").standard_normal(len(y)).astype(np.float32))
        meta = {"orig_sr": int(info.samplerate), "channels": int(info.channels), "duration": float(info.duration),
                "format": f"{info.format} {info.subtype}", "size_bytes": len(data)}
        return y, clean, name, meta, ex

    def audio_wav(self, src, snr):
        if not snr:
            return self.source(src)[1]
        y, *_ = self.wave(src, snr)
        buf = io.BytesIO()
        pk = float(np.abs(y).max()) or 1.0
        sf.write(buf, y / pk if pk > 1 else y, SR, format="WAV", subtype="PCM_16")
        return buf.getvalue()

    # --- analiz ---
    def quality(self, y, meta):
        notes, errors = [], []
        if not np.isfinite(y).all():
            errors.append("Kayıt geçersiz (NaN/sonsuz) değerler içeriyor.")
        dur = len(y) / SR
        if dur < MIN_SECONDS:
            errors.append(f"Kayıt çok kısa ({dur:.1f} sn); en az {MIN_SECONDS:.0f} sn gerekli (modelin bir penceresi ≈4 sn).".replace(".", ",", 1))
        rms = float(np.sqrt(np.mean(y.astype(np.float64) ** 2))) if len(y) else 0.0
        if rms < 1e-5:
            errors.append("Kayıt sessiz (RMS çok düşük); analiz edilemez.")
        if meta["orig_sr"] != SR:
            notes.append(f"Örnekleme hızı {meta['orig_sr']} Hz → {SR} Hz'e çevrildi."
                         + (" 32.768 Hz'in altındaki kayıtlarda yüksek frekans bilgisi yoktur." if meta["orig_sr"] < SR else ""))
        if meta["channels"] > 1:
            notes.append(f"{meta['channels']} kanal tek kanala indirildi.")
        if not 8 <= dur <= 12:
            notes.append(f"Kayıt {dur:.1f} sn; modeller 10 sn'lik kliplerle değerlendirildi.".replace(".", ",", 1))
        if len(y) and float(np.mean(np.abs(y) >= 0.999)) > 1e-4:
            notes.append("Kayıtta kırpılma (tam ölçekte örnekler) var.")
        return notes, errors, rms

    def run_models(self, y: np.ndarray, explain: bool):
        fc, afc = self.fc, self.afc
        x = torch.from_numpy(y)[None]
        with torch.no_grad():
            L = self.lm(x)                                    # (1,M,T)
            Z = self.scaler.apply(L)
            W, starts = F.windows(Z, fc["frames"], fc["window_hop"])
            Wf = W.reshape(-1, 1, *W.shape[2:])
            wl, emb = self.clf(Wf, return_embedding=True)
            wl = wl.numpy()[None]                             # (1,W,5)
            emb = emb.numpy().mean(0, keepdims=True)
            agg = aggregate(wl, self.b["classifier"]["aggregation"])
            T = self.b["classifier"]["temperature"]
            prob = softmax(agg, T)
            # AE
            La = self.alm(x)
            Za = self.ascaler.apply(La)
            Wa, astarts = F.windows(Za, afc["frames"], afc["window_hop"])
            xa = Wa.reshape(-1, 1, *Wa.shape[2:])
            ra = self.ae(xa)
            aerr = ((ra - xa) ** 2).mean(dim=(1, 2, 3)).numpy()
            ae_score = float(aerr.mean())
            feat = torch.cat([La.mean(2), La.std(2, unbiased=False)], 1).numpy()
            if_score = float(-self.iforest.score_samples(feat)[0])
        ood = ood_score(self.policy.ood_method, agg, T, emb, self.mu, self.prec)
        dec, cls, reason = decide(self.policy, prob, wl.argmax(-1), ood, np.array([ae_score]))
        out = {"decision": dec[0], "class_index": int(cls[0]), "label_tr": label_tr(dec[0], int(cls[0])),
               "reason": reason[0], "reason_tr": REASON_TR[reason[0]],
               "probs": {c: float(p) for c, p in zip(CLASSES, prob[0])}, "top_class": CLASSES[int(prob[0].argmax())],
               "confidence": float(prob[0].max()),
               "window_probs": softmax(wl[0], T).round(4).tolist(),
               "window_starts_s": [s * fc["hop_length"] / SR for s in starts],
               "window_len_s": fc["frames"] * fc["hop_length"] / SR,
               "ood": {"method": self.policy.ood_method, "score": float(ood[0]), "threshold": self.policy.ood_threshold},
               "ae": {"score": ae_score, "threshold": self.b["ae"]["threshold"], "window_errors": aerr.tolist(),
                      "window_starts_s": [s * afc["hop_length"] / SR for s in astarts],
                      "window_len_s": afc["frames"] * afc["hop_length"] / SR},
               "iforest": {"score": if_score, "threshold": self.b["iforest"]["threshold"]},
               "gates": {"min_confidence": self.policy.min_confidence, "min_window_agreement": self.policy.min_window_agreement,
                         "ae_rule": self.policy.ae_rule,
                         "window_agreement": float(np.mean(wl[0].argmax(-1) == np.bincount(wl[0].argmax(-1), minlength=5).argmax()))}}
        if explain:
            # açıklama görselleri: sınıflandırıcı girdisi (128 mel), Grad-CAM, AE girdisi/yeniden oluşturma/hata (64 mel)
            cam = grad_cam(self.clf, Wf.clone(), torch.full((Wf.shape[0],), int(prob[0].argmax())))
            Tn = L.shape[-1]
            camfull = np.zeros((fc["n_mels"], Tn), np.float32)
            cnt = np.zeros((1, Tn), np.float32)
            for s, c in zip(starts, cam.numpy()):
                camfull[:, s:s + fc["frames"]] += c
                cnt[:, s:s + fc["frames"]] += 1
            camfull /= np.maximum(cnt, 1)
            rec = np.zeros(Za.shape[1:], np.float32)
            em = np.zeros(Za.shape[1:], np.float32)
            ca = np.zeros((1, Za.shape[-1]), np.float32)
            with torch.no_grad():
                for s, r_, w_ in zip(astarts, ra[:, 0].numpy(), Wa[0].numpy()):
                    rec[:, s:s + afc["frames"]] += r_
                    em[:, s:s + afc["frames"]] += (r_ - w_) ** 2
                    ca[:, s:s + afc["frames"]] += 1
            rec /= np.maximum(ca, 1)
            em /= np.maximum(ca, 1)
            rec_db = rec * np.asarray(self.ascaler.std)[:, None] + np.asarray(self.ascaler.mean)[:, None]
            r1 = lambda a, n=1: np.round(a.astype(np.float64), n).tolist()  # noqa: E731
            out["explain"] = {
                "sec_per_frame": fc["hop_length"] / SR,
                "clf_logmel": r1(L[0].numpy()), "clf_n_mels": fc["n_mels"], "gradcam": r1(camfull, 2),
                "clf_range": [float(np.percentile(L[0].numpy(), 1)), float(np.percentile(L[0].numpy(), 99.8))],
                "ae_logmel": r1(La[0].numpy()), "ae_recon": r1(rec_db), "ae_err": r1(em, 3), "ae_n_mels": afc["n_mels"],
                "ae_range": [float(np.percentile(La[0].numpy(), 1)), float(np.percentile(La[0].numpy(), 99.8))],
            }
        return out

    def analyze(self, src: str, snr: float | None) -> dict:
        if not self.ready:
            raise RuntimeError("Model paketi yok (checkpoints_v2/bundle). Önce scripts/v2_calibrate.py çalıştırın.")
        y, clean, name, meta, ex = self.wave(src, snr)
        notes, errors, rms = self.quality(y, meta)
        if errors:
            raise ValueError(" ".join(errors))
        with self.lock:
            res = self.run_models(y, explain=True)
            res_clean = self.run_models(clean, explain=False) if snr else None
        n = 1400
        edges = np.linspace(0, len(y), n + 1).astype(int)
        env = {"min": np.round(np.minimum.reduceat(y, edges[:-1]), 5).tolist(),
               "max": np.round(np.maximum.reduceat(y, edges[:-1]), 5).tolist()}
        return {"source": src, "name": name, "snr": snr, "meta": meta, "notes": notes, "duration": len(y) / SR,
                "rms": rms, "spl_db": 20 * np.log10(rms / P_REF) if ex else None, "example": ex,
                "result": res, "clean_result": res_clean, "envelope": env}

    def info(self) -> dict:
        if not self.ready:
            return {"ready": False}
        b = self.b
        c = b["classifier"]
        return {"ready": True, "examples": self.examples, "classes": CLASSES,
                "classes_tr": [CLASS_TR[k] for k in CLASSES], "snr_choices": list(SNR_CHOICES),
                "model": {"arch": c["arch"], "aug": c["aug"], "seed": c["seed"], "params": c["params"],
                          "aggregation": c["aggregation"], "temperature": c["temperature"], "best_epoch": c["best_epoch"],
                          "best_val_macro_f1": c["best_val_macro_f1"], "features": c["features"],
                          "n_train_recordings": len(c["train_recordings"]), "env": c["env"]},
                "ae": {k: b["ae"][k] for k in ("threshold", "threshold_rule", "features", "seed")},
                "iforest": b["iforest"], "ood": {k: b["ood"][k] for k in ("method", "threshold", "selection")},
                "policy": b["policy"], "provenance": b["provenance"],
                "mel_hz": {str(k): v for k, v in self.mel_hz.items()}}


def results_payload() -> dict:
    out = {}
    for name in ("summary.json", "decision.json"):
        p = RESULTS / name
        if p.exists():
            out[name.split(".")[0]] = json.loads(p.read_text())
    d = RESULTS / "data"
    for name in ("guilin_integrity.json",):
        if (d / name).exists():
            out["integrity"] = json.loads((d / name).read_text())
    import pandas as pd
    for name in ("guilin_split_summary.csv", "external_summary.csv", "ood_summary.csv"):
        if (d / name).exists():
            out[name.split(".")[0]] = pd.read_csv(d / name).to_dict("records")
    t = RESULTS / "tables"
    for name in ("classifier_summary.csv", "binary_comparison.csv", "decision_policy.csv", "rms_baseline.csv",
                 "calibration.csv", "ood_summary.csv"):
        if (t / name).exists():
            out["t_" + name.split(".")[0]] = pd.read_csv(t / name).to_dict("records")
    out["figures"] = sorted(p.name for p in (RESULTS / "figures").glob("v2_*.png")) if (RESULTS / "figures").exists() else []
    return json.loads(json.dumps(out, default=float).replace("NaN", "null"))


CT = {".html": "text/html; charset=utf-8", ".css": "text/css; charset=utf-8", ".js": "application/javascript; charset=utf-8",
      ".svg": "image/svg+xml", ".png": "image/png"}


def make_handler(eng: Engine):
    class H(BaseHTTPRequestHandler):
        server_version = "RulmanV2/1.0"

        def log_message(self, fmt, *args):
            if args and "/api/" in str(args[0]):
                sys.stderr.write(f"  {time.strftime('%H:%M:%S')}  {args[0]}\n")

        def _send(self, code, body: bytes, ctype):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            self.wfile.write(body)

        def _json(self, obj, code=200):
            self._send(code, json.dumps(obj, ensure_ascii=False, default=float).replace("NaN", "null").encode(),
                       "application/json; charset=utf-8")

        def _params(self):
            u = urlparse(self.path)
            q = {k: v[0] for k, v in parse_qs(u.query).items()}
            try:
                snr = float(q.get("snr") or 0) or None
            except ValueError:
                snr = None
            return u.path, q, (snr if snr in SNR_CHOICES else None)

        def do_GET(self):
            path, q, snr = self._params()
            try:
                if path == "/api/info":
                    return self._json(eng.info())
                if path == "/api/results":
                    return self._json(results_payload())
                if path == "/api/analyze":
                    return self._json(eng.analyze(q.get("src", ""), snr))
                if path == "/api/audio":
                    return self._send(200, eng.audio_wav(q.get("src", ""), snr), "audio/wav")
                if path.startswith("/figures/"):
                    f = RESULTS / "figures" / Path(path).name
                    if f.suffix == ".png" and f.exists():
                        return self._send(200, f.read_bytes(), "image/png")
                    return self._json({"error": "Bulunamadı"}, 404)
                rel = "index.html" if path in ("/", "") else path.lstrip("/")
                f = (STATIC / rel).resolve()
                if STATIC.resolve() not in f.parents or not f.is_file():
                    return self._json({"error": "Bulunamadı"}, 404)
                return self._send(200, f.read_bytes(), CT.get(f.suffix, "application/octet-stream"))
            except KeyError as e:
                return self._json({"error": str(e).strip("'\"")}, 404)
            except (ValueError, RuntimeError) as e:
                return self._json({"error": str(e)}, 422)
            except Exception as e:
                return self._json({"error": f"Sunucu hatası: {type(e).__name__}: {e}"}, 500)

        def do_POST(self):
            path, q, _ = self._params()
            if path != "/api/upload":
                return self._json({"error": "Bulunamadı"}, 404)
            n = int(self.headers.get("Content-Length") or 0)
            if n <= 0 or n > MAX_UPLOAD:
                return self._json({"error": f"Dosya boş veya çok büyük (en fazla {MAX_UPLOAD // 2**20} MB)."}, 413)
            data = self.rfile.read(n)
            name = re.sub(r"[^\w.\- ]", "_", Path(q.get("name", "kayit.wav")).name)[:120]
            if not re.search(r"\.(wav|flac|ogg)$", name, re.I):
                return self._json({"error": "Desteklenmeyen biçim: WAV, FLAC veya OGG yükleyin."}, 415)
            try:
                src = eng.add_upload(name, data)
            except Exception:
                return self._json({"error": "Dosya okunamadı: geçerli bir ses dosyası değil veya bozuk."}, 422)
            self._json({"src": src, "name": name})

    return H


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--no-browser", action="store_true")
    a = ap.parse_args()
    t0 = time.time()
    eng = Engine()
    if eng.ready:
        if eng.examples:
            eng.analyze(eng.examples[0]["id"], None)       # ısınma
        print(f"Model paketi yüklendi ({eng.b['classifier']['arch']}, {len(eng.examples)} örnek) · {time.time() - t0:.1f} sn")
    else:
        print("UYARI: checkpoints_v2/bundle yok — arayüz açılır ama analiz yapmaz (sahte skor gösterilmez).")
    httpd = None
    for port in range(a.port, a.port + 11):
        try:
            httpd = ThreadingHTTPServer((a.host, port), make_handler(eng))
            break
        except OSError:
            print(f"Port {port} dolu, {port + 1} deneniyor…")
    if httpd is None:
        raise SystemExit(f"{a.port}–{a.port + 10} arası boş port yok; --port ile başka bir port verin.")
    url = f"http://{a.host}:{httpd.server_port}"
    print(f"\nV2 arayüzü hazır: {url}" + (f"  (NOT: {a.port} doluydu, {httpd.server_port} kullanılıyor)" if httpd.server_port != a.port else "")
          + "\nKapatmak için Ctrl+C.\n", flush=True)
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
