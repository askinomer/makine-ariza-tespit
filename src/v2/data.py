"""V2 veri katmanı: manifest, bütünlük kontrolleri, kayıt düzeyinde bölünmeler, dalga biçimi deposu.

Grup birimi (sızıntı kontrolü): **50 dakikalık kayıt** = (sınıf, rpm, yük). Guilin'de her koşulun kaydı
10 dakikalık 5 dosyaya bölünmüştür; dosyalar aynı kaydın ardışık parçalarıdır (zaman damgaları
v2_prepare raporunda doğrulanır). Bu yüzden aynı kaydın hiçbir parçası iki farklı bölüme giremez.

Protokoller (bölünmeler klip üretiminden bağımsız, yalnızca kayıt kimliğine göre kurulur):

* ``p1`` — Guilin içi, kayıt bazlı 3 katlı grup CV. Her katta her sınıfın 9 kaydından 1'i test, 1'i doğrulama,
  1'i kalibrasyon, 6'sı eğitimdir (%67/11/11/11). Sınıfların test kayıtları farklı koşullardan seçilir; bu yüzden
  test koşulu sınıfı ele vermez (aynı koşulda diğer sınıfların kayıtları eğitimdedir).
* ``loco`` — koşul-dışı bırakma, 9 kat. Test koşulu tüm sınıflarıyla ayrılır; kalan 8 koşuldan biri doğrulama,
  biri kalibrasyon, 6'sı eğitim (koşul = kayıt grubu, bu yüzden doğrulama/kalibrasyon da ayrı koşullardır).
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
CLASSES = ["normal", "outer", "inner", "cage", "compound"]
CLASS_TR = {"normal": "Sağlıklı", "outer": "Dış bilezik", "inner": "İç bilezik", "cage": "Kafes kırığı",
            "compound": "Birleşik iç-dış bilezik"}
RPMS, LOADS = (800, 1000, 1200), (0, 15, 30)
CONDS = [(r, l) for r in RPMS for l in LOADS]          # indeks = rpm_idx*3 + load_idx
SR = 32768
CLIP_SAMPLES = 10 * SR
FULL_SCALE_PA = 1.0                                    # tools/guilin_convert.py ile aynı (16 bit tam ölçek = 1 Pa)
MANIFEST_COLS = ["clip_id", "source_recording_id", "session_id", "bearing_id", "label", "rpm", "load",
                 "sample_rate", "start_s", "end_s", "path", "dataset"]
# p1: sınıf başına kaydırma — aynı katta sınıfların test kayıtları farklı koşullardan gelsin
P1_SHIFT = {"normal": 0, "outer": 4, "inner": 8, "cage": 3, "compound": 7}
P1_FOLDS = 3


def cond_key(rpm: int, load: int) -> str:
    return f"{int(rpm)}r_{int(load)}"


def recording_id(label: str, rpm: int, load: int) -> str:
    return f"guilin/{label}/{cond_key(rpm, load)}"


# ----------------------------------------------------------------------------------------------
# Manifest
# ----------------------------------------------------------------------------------------------
def build_guilin_manifest(wav_dir: Path) -> tuple[pd.DataFrame, dict]:
    """tools/guilin_convert.py çıktısından V2 manifesti + kayıt zamanlaması raporu."""
    parts = []
    for lab in CLASSES:
        f = wav_dir / f"manifest_{lab}.csv"
        if not f.exists():
            raise FileNotFoundError(f"{f} yok — önce tools/guilin_convert.py çalıştırın")
        parts.append(pd.read_csv(f))
    m = pd.concat(parts, ignore_index=True)
    m["start_utc"] = pd.to_datetime(m["start_utc"], utc=True, format="mixed")

    # Kayıt sürekliliği: aynı (sınıf, koşul) dosyalarının başlangıçları arasındaki boşluk
    timing = []
    for (lab, rpm, load), g in m.groupby(["label", "rpm", "load"]):
        st = g.groupby("part")["start_utc"].first().sort_index()
        gaps = [(st.iloc[i + 1] - st.iloc[i]).total_seconds() - 600.0 for i in range(len(st) - 1)]
        timing.append({"source_recording_id": recording_id(lab, rpm, load), "label": lab, "rpm": rpm, "load": load,
                       "n_parts": int(len(st)), "first_start_utc": st.iloc[0].isoformat(),
                       "days": sorted({t.date().isoformat() for t in st}),
                       "max_gap_s": float(max(gaps)) if gaps else 0.0, "min_gap_s": float(min(gaps)) if gaps else 0.0})
    tdf = pd.DataFrame(timing)

    out = pd.DataFrame({
        "clip_id": [f"guilin_{r.label}_{r.rpm}r_{r.load}_f{r.part}_c{r.clip:03d}" for r in m.itertuples()],
        "source_recording_id": [recording_id(r.label, r.rpm, r.load) for r in m.itertuples()],
        # oturum: kaydın başladığı gün (UTC). Bir kayıt gece yarısını geçebilir; gün listesi zamanlama raporunda.
        "session_id": [f"guilin/{s}" for s in m.groupby(["label", "rpm", "load"])["start_utc"].transform("min").dt.date.astype(str)],
        "bearing_id": "",                                 # veri seti rulman kimliği vermiyor — uydurulmadı
        "label": m["label"], "rpm": m["rpm"].astype(int), "load": m["load"].astype(int),
        "sample_rate": SR,
        "start_s": m["clip_start_s"].astype(float),       # kaynak .bkc dosyasının başına göre
        "end_s": m["clip_start_s"].astype(float) + 10.0,
        "path": [str((wav_dir / p).resolve().relative_to(ROOT)) if (wav_dir / p).resolve().is_relative_to(ROOT) else str((wav_dir / p).resolve()) for p in m["path"]],
        "dataset": "guilin",
        "source_file": m["source_file"], "part": m["part"].astype(int), "clip": m["clip"].astype(int),
        "file_start_utc": m["start_utc"].astype(str), "rms_pa": m["rms_pa"], "peak_pa": m["peak_pa"],
        "n_clipped": m["n_clipped"].astype(int),
    })
    out = out.sort_values(["label", "rpm", "load", "part", "clip"]).reset_index(drop=True)
    missing = {"bearing_id": "Veri seti rulman kimliği/sayısı vermiyor; boş bırakıldı.",
               "session_id": "Yalnızca kayıt günü biliniyor (mikrofon yerleşimi, montaj bilgisi yok)."}
    return out, {"timing": tdf, "missing_metadata": missing}


def integrity_report(man: pd.DataFrame, wave: np.ndarray | None = None) -> dict:
    """Eksik/sessiz/kırpılmış/yinelenen klip kontrolü."""
    rep = {"n_clips": int(len(man)), "per_label": man["label"].value_counts().to_dict(),
           "per_recording_min": int(man.groupby("source_recording_id").size().min()),
           "per_recording_max": int(man.groupby("source_recording_id").size().max()),
           "n_recordings": int(man["source_recording_id"].nunique()),
           "sample_rates": sorted(man["sample_rate"].unique().tolist()),
           "clipped_clips": int((man["n_clipped"] > 0).sum()),
           "silent_clips_rms_below_1e-4Pa": int((man["rms_pa"] < 1e-4).sum())}
    expected = {(lab, r, l) for lab in CLASSES for r, l in CONDS}
    have = set(zip(man["label"], man["rpm"], man["load"]))
    rep["missing_recordings"] = sorted(f"{a}/{cond_key(b, c)}" for a, b, c in expected - have)
    if "sha1" in man:
        dup = man[man.duplicated("sha1", keep=False)]
        rep["duplicate_content_clips"] = int(len(dup))
        rep["duplicate_groups_cross_recording"] = int(dup.groupby("sha1")["source_recording_id"].nunique().gt(1).sum())
    return rep


# ----------------------------------------------------------------------------------------------
# Bölünmeler
# ----------------------------------------------------------------------------------------------
def p1_roles(fold: int) -> dict[str, dict[int, str]]:
    """sınıf → {koşul indeksi: rol}"""
    roles = {}
    for lab in CLASSES:
        s = P1_SHIFT[lab]
        base = 3 * fold + s
        r = {c: "train" for c in range(9)}
        r[base % 9], r[(base + 1) % 9], r[(base + 2) % 9] = "test", "val", "cal"
        roles[lab] = r
    return roles


def loco_roles(fold: int) -> dict[int, str]:
    r = {c: "train" for c in range(9)}
    r[fold], r[(fold + 4) % 9], r[(fold + 8) % 9] = "test", "val", "cal"
    return r


def make_splits(man: pd.DataFrame) -> pd.DataFrame:
    """Uzun biçim: clip_id, protocol, fold, split (+ grup sütunları)."""
    cidx = {cond_key(r, l): i for i, (r, l) in enumerate(CONDS)}
    ci = (man["rpm"].astype(str) + "r_" + man["load"].astype(str)).map(cidx).to_numpy()
    rows = []
    for k in range(P1_FOLDS):
        roles = p1_roles(k)
        split = [roles[lab][c] for lab, c in zip(man["label"], ci)]
        rows.append(pd.DataFrame({"clip_id": man["clip_id"], "protocol": "p1", "fold": k, "split": split}))
    for k in range(9):
        roles = loco_roles(k)
        rows.append(pd.DataFrame({"clip_id": man["clip_id"], "protocol": "loco", "fold": k,
                                  "split": [roles[c] for c in ci]}))
    return pd.concat(rows, ignore_index=True)


def fold_table(man: pd.DataFrame, splits: pd.DataFrame, protocol: str, fold: int) -> pd.DataFrame:
    s = splits[(splits.protocol == protocol) & (splits.fold == fold)][["clip_id", "split"]]
    return man.merge(s, on="clip_id", how="inner", validate="one_to_one")


def check_no_leakage(man: pd.DataFrame, splits: pd.DataFrame) -> list[str]:
    """Her protokol/katta: kayıt, dosya ve içerik özeti (sha1) bölümler arasında kesişmemeli. Hata listesi döner."""
    errs = []
    cols = [c for c in ("source_recording_id", "source_file", "sha1") if c in man]
    for (p, k), s in splits.groupby(["protocol", "fold"]):
        t = man.merge(s[["clip_id", "split"]], on="clip_id")
        if len(t) != len(man):
            errs.append(f"{p}/{k}: {len(man) - len(t)} klip bölünmede yok")
        for col in cols:
            n = t.groupby(col)["split"].nunique()
            bad = n[n > 1]
            if len(bad):
                errs.append(f"{p}/{k}: {len(bad)} {col} birden çok bölümde (ör. {bad.index[0]})")
        have = set(t["split"])
        if not {"train", "val", "cal", "test"} <= have:
            errs.append(f"{p}/{k}: eksik bölüm {sorted({'train', 'val', 'cal', 'test'} - have)}")
        for sp, g in t.groupby("split"):
            if set(g["label"]) != set(CLASSES):
                errs.append(f"{p}/{k}/{sp}: tüm sınıflar yok ({sorted(set(g['label']))})")
    return errs


def split_summary(man: pd.DataFrame, splits: pd.DataFrame) -> pd.DataFrame:
    t = splits.merge(man[["clip_id", "label", "source_recording_id", "rpm", "load"]], on="clip_id")
    t["cond"] = t["rpm"].astype(str) + "r_" + t["load"].astype(str)
    g = t.groupby(["protocol", "fold", "split"]).agg(clips=("clip_id", "size"),
                                                      recordings=("source_recording_id", "nunique"),
                                                      conditions=("cond", "nunique"),
                                                      cond_list=("cond", lambda s: " ".join(sorted(set(s)))))
    return g.reset_index()


# ----------------------------------------------------------------------------------------------
# Dalga biçimi deposu (int16 memmap) ve içerik özetleri
# ----------------------------------------------------------------------------------------------
def sha1_int16(x: np.ndarray) -> str:
    return hashlib.sha1(np.ascontiguousarray(x, dtype=np.int16).tobytes()).hexdigest()


class WaveStore:
    """(N, CLIP_SAMPLES) int16 memmap; satır sırası manifest sırasıdır. Değerler × FULL_SCALE_PA/32768 = Pa."""

    def __init__(self, path: Path, n: int | None = None):
        self.path = Path(path)
        meta = json.loads(self.path.with_suffix(".json").read_text())
        self.n, self.len = meta["n"], meta["samples"]
        if n is not None and n != self.n:
            raise ValueError(f"Depo {self.n} satır, manifest {n} satır")
        self.arr = np.memmap(self.path, dtype=np.int16, mode="r", shape=(self.n, self.len))

    def get(self, idx) -> np.ndarray:
        idx = np.asarray(idx)
        order = np.argsort(idx)                     # memmap okuması sıralı olsun
        out = np.empty((len(idx), self.len), np.float32)
        out[order] = self.arr[idx[order]].astype(np.float32) * (FULL_SCALE_PA / 32768.0)
        return out

    @staticmethod
    def create(path: Path, n: int, samples: int = CLIP_SAMPLES) -> np.memmap:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.with_suffix(".json").write_text(json.dumps({"n": n, "samples": samples, "dtype": "int16",
                                                         "full_scale_pa": FULL_SCALE_PA}))
        return np.memmap(path, dtype=np.int16, mode="w+", shape=(n, samples))
