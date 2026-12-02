"""V2 veri hazırlığı.

    python scripts/v2_prepare.py guilin      # manifest + bütünlük raporu + int16 depo + bölünmeler (+ sızıntı kontrolü)
    python scripts/v2_prepare.py external    # Ottawa ve FSTF .mat → 32.768 Hz, 10 sn klipler + manifest
    python scripts/v2_prepare.py ood         # alan dışı (OOD) geliştirme ve test sesleri (+ DCASE fan, varsa)
    python scripts/v2_prepare.py all

Girdi: tools/guilin_convert.py çıktısı (data/v2/guilin_wav), tools/v2_fetch_external.py çıktısı
(data/v2/external/raw), isteğe bağlı DCASE fan (data/raw/fan, scripts/download_data.py).
Çıktı: data/v2/ altında; özet raporlar results_v2/data/ altında (Git'e girer).
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import librosa  # noqa: E402

from src.v2 import data as D  # noqa: E402
from src.v2 import paths  # noqa: E402

V2 = paths.DATA
REP = paths.RESULTS / "data"


# ----------------------------------------------------------------------------------------------
def prep_guilin(wav_dir: Path):
    man, info = D.build_guilin_manifest(wav_dir)
    print(f"Manifest: {len(man)} klip, {man.source_recording_id.nunique()} kayıt", flush=True)
    store_path = V2 / "guilin_int16.npy"
    arr = D.WaveStore.create(store_path, len(man))
    sha, rms_chk = [], []
    for i, p in enumerate(man["path"]):
        x, sr = sf.read(p if Path(p).is_absolute() else ROOT / p, dtype="int16")
        if sr != D.SR or x.ndim != 1 or len(x) != D.CLIP_SAMPLES:
            raise ValueError(f"{p}: beklenmeyen biçim sr={sr} şekil={x.shape}")
        arr[i] = x
        sha.append(D.sha1_int16(x))
        rms_chk.append(float(np.sqrt(np.mean((x.astype(np.float64) / 32768) ** 2))))
        if i % 1000 == 0:
            print(f"  depo {i}/{len(man)}", flush=True)
    arr.flush()
    man["sha1"] = sha
    # dönüştürücünün kaydettiği RMS ile depodaki içerik tutarlı mı (Pa, tam ölçek 1 Pa)
    drift = np.abs(np.asarray(rms_chk) - man["rms_pa"].to_numpy())
    man.to_csv(V2 / "manifest_guilin.csv", index=False)

    splits = D.make_splits(man)
    errs = D.check_no_leakage(man, splits)
    if errs:
        raise SystemExit("SIZINTI:\n" + "\n".join(errs))
    splits.to_csv(V2 / "splits_guilin.csv", index=False)

    REP.mkdir(parents=True, exist_ok=True)
    rep = D.integrity_report(man)
    rep["rms_store_vs_converter_max_abs_pa"] = float(drift.max())
    rep["missing_metadata"] = info["missing_metadata"]
    rep["leakage_errors"] = errs
    t = info["timing"]
    rep["recording_continuity"] = {"max_gap_between_parts_s": float(t.max_gap_s.max()),
                                   "min_gap_between_parts_s": float(t.min_gap_s.min()),
                                   "recordings_spanning_two_days": int((t.days.str.len() > 1).sum())}
    (REP / "guilin_integrity.json").write_text(json.dumps(rep, indent=1, ensure_ascii=False, default=str))
    t.assign(days=t.days.str.join(" ")).to_csv(REP / "guilin_recording_timing.csv", index=False)
    D.split_summary(man, splits).to_csv(REP / "guilin_split_summary.csv", index=False)
    # Git'e girecek küçük kopya (manifest ve bölünmeler sabit kalsın)
    man[D.MANIFEST_COLS + ["source_file", "part", "clip", "rms_pa", "peak_pa", "n_clipped", "sha1"]].to_csv(
        REP / "manifest_guilin.csv.gz", index=False, compression="gzip")
    splits.to_csv(REP / "splits_guilin.csv.gz", index=False, compression="gzip")
    print(json.dumps(rep, indent=1, ensure_ascii=False, default=str))


# ----------------------------------------------------------------------------------------------
def _resample(x: np.ndarray, sr: int) -> np.ndarray:
    return librosa.resample(x.astype(np.float64), orig_sr=sr, target_sr=D.SR, res_type="soxr_hq").astype(np.float32)


def _clips(x: np.ndarray) -> list[tuple[float, np.ndarray]]:
    n = D.CLIP_SAMPLES
    return [(k * 10.0, x[k * n:(k + 1) * n]) for k in range(len(x) // n)]


def prep_external():
    import scipy.io as sio
    raw = V2 / "external" / "raw"
    rows, waves = [], []

    # --- Ottawa (UORED-VAFCLS v2): sütun 1 = mikrofon (yayımlayanların kodu: [:, 1] akustik), 42 kHz, 10 sn ---
    omap = {"H": "normal", "I": "inner", "O": "outer", "C": "cage", "B": "ball"}
    state = {"0": "healthy", "1": "developing", "2": "faulty"}
    for f in sorted((raw / "ottawa").rglob("*.mat")):
        m = re.match(r"^([HIOBC])_(\d+)_(\d)$", f.stem)
        if not m:
            continue
        d = sio.loadmat(f)
        key = [k for k in d if not k.startswith("__")][0]
        x = d[key][:, 1].astype(np.float64)
        if d[key].shape[0] != 420000:
            raise ValueError(f"{f}: {d[key].shape}")
        folder_cls = f.parent.name                      # 1_Healthy, 2_Inner_Race_Faults, ...
        st = state[m[3]]
        # dosya adının ilk harfi rulmanın SON durumunu verir; o anki durum son rakamdır (0 sağlıklı)
        final = {"Inner": "inner", "Outer": "outer", "Ball": "ball", "Cage": "cage"}.get(folder_cls.split("_")[1], None)
        lab = "normal" if st == "healthy" else omap[m[1]]
        y = _resample(x - x.mean(), 42000)
        for s, c in _clips(y):
            rows.append({"clip_id": f"ottawa_{f.stem}_c{int(s // 10)}", "source_recording_id": f"ottawa/{f.stem}",
                         "session_id": "ottawa", "bearing_id": f"ottawa/b{m[2]}", "label": lab,
                         "orig_label": f.stem, "fault_state": st, "final_condition": final or omap[m[1]],
                         "rpm": 1750, "load": "0 N" if m[1] == "B" else "400 N", "sample_rate": 42000,
                         "start_s": s, "end_s": s + 10, "path": str(f.relative_to(ROOT)), "dataset": "ottawa",
                         "units": "V (mikrofon, duyarlılık bilinmiyor)"})
            waves.append(c)

    # --- FSTF (Sidi Mohamed Ben Abdellah Üni.): telefon uygulaması, 44,1 kHz, audioread ile tam ölçek ---
    fmap = {"1": "inner", "2": "outer", "3": "ball", "4": "normal", "5": "looseness", "6": "combined_ibo"}
    for f in sorted((raw / "fstf").rglob("*.mat")):
        case = re.search(r"Case (\d)", str(f))
        if not case:
            continue
        mode = "stetoskop" if "Datasets 1" in str(f) else "stetoskopsuz"
        rpm = re.search(r"(\d+)\s*rpm", f.stem)
        x = sio.loadmat(f, squeeze_me=True)["x"].astype(np.float64)
        y = _resample(x - x.mean(), 44100)
        lab = fmap[case[1]]
        rid = f"fstf/{mode}/case{case[1]}_{rpm[1] if rpm else f.stem}"
        for s, c in _clips(y):
            rows.append({"clip_id": f"{rid.replace('/', '_')}_c{int(s // 10)}", "source_recording_id": rid,
                         "session_id": f"fstf/{mode}", "bearing_id": "", "label": lab, "orig_label": f.parent.name,
                         "fault_state": "healthy" if lab == "normal" else "faulty", "final_condition": lab,
                         "rpm": int(rpm[1]) if rpm else None, "load": "", "sample_rate": 44100,
                         "start_s": s, "end_s": s + 10, "path": str(f.relative_to(ROOT)), "dataset": "fstf",
                         "units": "tam ölçek (telefon mikrofonu, fiziksel birim yok)"})
            waves.append(c)

    man = pd.DataFrame(rows)
    # Ottawa: sağlıklı dosyanın 'son durum'u, aynı rulmanın arızalı dosyalarından alınır
    fin = man[(man.dataset == "ottawa") & (man.fault_state != "healthy")].groupby("bearing_id")["label"].first()
    o = (man.dataset == "ottawa") & (man.fault_state == "healthy")
    man.loc[o, "final_condition"] = man.loc[o, "bearing_id"].map(fin)
    W = np.stack(waves).astype(np.float32)
    np.save(V2 / "external_wave.npy", W)
    man.to_csv(V2 / "manifest_external.csv", index=False)
    REP.mkdir(parents=True, exist_ok=True)
    man.to_csv(REP / "manifest_external.csv", index=False)
    summ = man.groupby(["dataset", "label", "fault_state"]).agg(clips=("clip_id", "size"),
                                                                 recordings=("source_recording_id", "nunique")).reset_index()
    summ.to_csv(REP / "external_summary.csv", index=False)
    print(summ.to_string(index=False))


# ----------------------------------------------------------------------------------------------
OOD_SENT = {
    "dev": ["The quick brown fox jumps over the lazy dog.", "Please check the pressure gauge before the next shift.",
            "Bugün hava çok güzel, dışarı çıkalım mı?", "Numbers one two three four five six seven eight nine ten."],
    "test": ["Machine learning models need careful evaluation on independent data.",
             "Toplantı saat üçte başlayacak, lütfen geç kalmayın.",
             "She sells sea shells by the sea shore every summer.", "Turn left at the second traffic light."],
}
OOD_VOICES = {"dev": ["Albert", "Daniel", "Anna", "Alice", "Bells", "Cellos"],
              "test": ["Fred", "Ellen", "Carmit", "Amira", "Good News", "Bad News"]}


# macOS 'say' yoksa (Linux/Colab) espeak-ng; geliştirme ve test ses kümeleri yine ayrık
ESPEAK_VOICES = {"dev": ["en", "en-gb", "de", "it"], "test": ["en-us", "tr", "es", "nl"]}


def tts_backend() -> str | None:
    import shutil as _sh
    return "say" if _sh.which("say") else ("espeak-ng" if _sh.which("espeak-ng") else None)


def _say(text: str, voice: str) -> np.ndarray | None:
    be = tts_backend()
    with tempfile.TemporaryDirectory() as td:
        if be == "say":
            out = Path(td) / "s.aiff"
            cmd = ["say", "-v", voice, "-o", str(out), text]
        elif be == "espeak-ng":
            out = Path(td) / "s.wav"
            cmd = ["espeak-ng", "-v", voice, "-w", str(out), text]
        else:
            return None
        r = subprocess.run(cmd, capture_output=True)
        if r.returncode != 0 or not out.exists():
            return None
        x, sr = sf.read(out, dtype="float32", always_2d=True)
    return _resample(x.mean(1), sr)


def _fit10(x: np.ndarray, rng) -> np.ndarray:
    n = D.CLIP_SAMPLES
    if len(x) >= n:
        s = rng.integers(0, len(x) - n + 1)
        return x[s:s + n]
    reps = int(np.ceil(n / len(x)))
    return np.tile(np.concatenate([x, np.zeros(D.SR // 4, np.float32)]), reps)[:n]


def _level(x: np.ndarray, rms_pa: float) -> np.ndarray:
    r = float(np.sqrt(np.mean(x.astype(np.float64) ** 2))) or 1.0
    return (x * (rms_pa / r)).astype(np.float32)


def prep_ood():
    """OOD geliştirme (eşik seçimi) ve OOD test (yalnızca son değerlendirme) kümeleri; kaynaklar ayrık."""
    rows, waves = [], []
    for part, seed in (("dev", 1), ("test", 2)):
        rng = np.random.default_rng(seed)
        levels = np.exp(rng.uniform(np.log(0.003), np.log(0.1), 200))   # Pa: Guilin normal RMS ~0,02 civarı
        k = 0

        def add(kind, x, src):
            nonlocal k
            rows.append({"clip_id": f"ood_{part}_{k:03d}", "ood_split": part, "kind": kind, "source": src,
                         "rms_pa": float(np.sqrt(np.mean(x.astype(np.float64) ** 2)))})
            waves.append(x.astype(np.float32))
            k += 1

        n = D.CLIP_SAMPLES
        t = np.arange(n) / D.SR
        # konuşma ve müzik benzeri sentezler (macOS 'say'); dev ve test farklı ses ve cümleler
        be = tts_backend()
        if be is None:
            print("UYARI: konuşma sentezi yok (say / espeak-ng) — OOD konuşma örnekleri atlandı")
        voices = OOD_VOICES[part] if be == "say" else ESPEAK_VOICES[part]
        for v in (voices if be else []):
            for s in OOD_SENT[part]:
                x = _say(" ".join([s] * 3), v)
                if x is not None:
                    add("konuşma/ses" if v not in ("Bells", "Cellos", "Good News", "Bad News") else "müzik benzeri",
                        _level(_fit10(x, rng), levels[k]), f"{be}:{v}")
        if part == "dev":
            for i in range(8):   # saf tonlar ve beyaz gürültü
                add("saf ton", _level(np.sin(2 * np.pi * rng.uniform(80, 6000) * t), levels[k]), "sentez")
                add("beyaz gürültü", _level(rng.standard_normal(n), levels[k]), "sentez")
        else:
            for i in range(8):   # akorlar, frekans taraması, pembe gürültü, darbe dizisi
                f0 = rng.uniform(110, 440)
                chord = sum(np.sin(2 * np.pi * f0 * r * t) for r in (1, 1.26, 1.5)) * (0.6 + 0.4 * np.sin(2 * np.pi * 0.5 * t))
                add("akor", _level(chord, levels[k]), "sentez")
                sweep = np.sin(2 * np.pi * (100 * t + (8000 - 100) / (2 * 10) * t ** 2))
                add("frekans taraması", _level(sweep, levels[k]), "sentez")
                w = np.fft.irfft(np.fft.rfft(rng.standard_normal(n)) / np.sqrt(np.maximum(np.arange(n // 2 + 1), 1)), n)
                add("pembe gürültü", _level(w, levels[k]), "sentez")
                imp = np.zeros(n)
                imp[(np.arange(0, 10, 1 / rng.uniform(3, 30)) * D.SR).astype(int)] = 1.0
                imp = np.convolve(imp, np.exp(-np.arange(600) / 60.0) * np.sin(np.arange(600) * 0.9), mode="same")
                add("darbe dizisi", _level(imp, levels[k]), "sentez")
        # DCASE 2020 fan (varsa): id_02 → dev, id_06 → test (id_00 eğitim gürültüsü, id_04 gürültü testi için ayrılmıştır)
        fan_id = {"dev": "id_02", "test": "id_06"}[part]
        files = sorted((ROOT / "data" / "raw" / "fan" / "train").glob(f"normal_{fan_id}_*.wav"))[:40]
        for f in files:
            x, sr = sf.read(f, dtype="float32", always_2d=True)
            add("fan (DCASE)", _level(_fit10(_resample(x.mean(1), sr), rng), levels[k]), f"dcase:{f.name}")
    man = pd.DataFrame(rows)
    np.save(V2 / "ood_wave.npy", np.stack(waves))
    man.to_csv(V2 / "manifest_ood.csv", index=False)
    REP.mkdir(parents=True, exist_ok=True)
    man.groupby(["ood_split", "kind"]).size().rename("clips").reset_index().to_csv(REP / "ood_summary.csv", index=False)
    print(man.groupby(["ood_split", "kind"]).size().to_string())


def prep_fan_noise():
    """Endüstriyel arka plan gürültüsü: DCASE fan id_00 (eğitim artırması) ve id_04 (gürültü testi)."""
    out = {}
    for fid, name in (("id_00", "train"), ("id_04", "test")):
        files = sorted((ROOT / "data" / "raw" / "fan" / "train").glob(f"normal_{fid}_*.wav"))[:60]
        if not files:
            print(f"DCASE fan {fid} yok — endüstriyel gürültü atlandı")
            return
        xs = []
        for f in files:
            x, sr = sf.read(f, dtype="float32", always_2d=True)
            xs.append(_resample(x.mean(1), sr)[:D.CLIP_SAMPLES])
        out[name] = np.stack([x for x in xs if len(x) == D.CLIP_SAMPLES])
    np.save(V2 / "fan_noise_train.npy", out["train"])
    np.save(V2 / "fan_noise_test.npy", out["test"])
    print({k: v.shape for k, v in out.items()})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["guilin", "external", "ood", "fan_noise", "all"])
    ap.add_argument("--wav", default=str(V2 / "guilin_wav"))
    a = ap.parse_args()
    if a.step in ("guilin", "all"):
        prep_guilin(Path(a.wav))
    if a.step in ("external", "all"):
        prep_external()
    if a.step in ("fan_noise", "all"):
        prep_fan_noise()
    if a.step in ("ood", "all"):
        prep_ood()


if __name__ == "__main__":
    main()
