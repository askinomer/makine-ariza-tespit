"""Uçtan uca hat denemesi için küçük SENTETİK Guilin benzeri veri (tools/guilin_convert.py çıktı biçiminde).

    python tools/v2_make_mini.py --out /tmp/mini/guilin_wav --clips 1
    V2_DATA=/tmp/mini V2_RESULTS=/tmp/mini/results V2_CKPT=/tmp/mini/ckpt V2_EXAMPLES=/tmp/mini/ex \
        python scripts/v2_prepare.py guilin --wav /tmp/mini/guilin_wav

Sınıflar sınıfa özgü darbe tekrar hızıyla, koşullar arka plan seviyesiyle ayrışır. Buradan çıkan ölçütler
yalnızca kodun çalıştığını gösterir; bilimsel sonuç DEĞİLDİR.
"""
import argparse
import csv
from pathlib import Path

import numpy as np
import soundfile as sf

CLASSES = ["normal", "outer", "inner", "cage", "compound"]
RATE = {"normal": 0, "outer": 37, "inner": 61, "cage": 13, "compound": 89}
SR = 32768


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--clips", type=int, default=1)
    a = ap.parse_args()
    out = Path(a.out)
    rng = np.random.default_rng(0)
    n = 10 * SR
    t = np.arange(n) / SR
    for lab in CLASSES:
        (out / lab).mkdir(parents=True, exist_ok=True)
        rows = []
        for rpm in (800, 1000, 1200):
            for load in (0, 15, 30):
                for part in range(1, 6):
                    for c in range(a.clips):
                        x = (0.01 + 0.004 * load / 30) * rng.standard_normal(n) + 0.01 * np.sin(2 * np.pi * rpm / 60 * 7 * t)
                        if RATE[lab]:
                            imp = np.zeros(n)
                            imp[(np.arange(0, 10, 1 / RATE[lab]) * SR).astype(int)] = 1
                            x += 0.05 * np.convolve(imp, np.exp(-np.arange(300) / 30) * np.sin(np.arange(300) * (0.8 + 0.1 * CLASSES.index(lab))), "same")
                        x = x.astype(np.float32)
                        fn = f"{lab}_{rpm}r_{load}_f{part}_c{c:03d}.wav"
                        sf.write(out / lab / fn, np.clip(x, -1, 32767 / 32768), SR, subtype="PCM_16")
                        rows.append({"path": f"{lab}/{fn}", "label": lab, "rpm": rpm, "load": load, "part": part, "clip": c,
                                     "channel": 1, "source_file": f"{lab}{rpm}r-{load}.{part}.bkc",
                                     "start_utc": f"2025-11-0{1 + CLASSES.index(lab)}T10:{10 * part:02d}:00+00:00",
                                     "clip_start_s": 10.0 * c, "rms_pa": float(np.sqrt(np.mean(x.astype(np.float64) ** 2))),
                                     "peak_pa": float(np.abs(x).max()), "n_clipped": 0})
        with open(out / f"manifest_{lab}.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    print(out)


if __name__ == "__main__":
    main()
