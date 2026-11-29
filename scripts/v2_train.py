"""V2 eğitim CLI: bir protokol/kat için model eğitir, tüm değerlendirme kümelerinde tahminleri kaydeder.

    python scripts/v2_train.py --protocol p1 --fold 0 --model cnn --seed 42
    python scripts/v2_train.py --protocol p1 --fold 0 --model cnn --seed 42 --aug
    python scripts/v2_train.py --protocol loco --fold 3 --model resnet18 --seed 42
    python scripts/v2_train.py --protocol p1 --fold 0 --model ae            # sağlıklı kayıtlarla autoencoder
    python scripts/v2_train.py --protocol p1 --fold 0 --model iforest
    python scripts/v2_train.py --smoke                                      # sentetik veriyle hızlı hat testi

Model seçimi yalnızca doğrulama bölümünde yapılır (en iyi epoch: doğrulama makro F1). Test, kalibrasyon,
dış veri ve OOD kümelerinin tahminleri yalnızca kaydedilir; metrikler scripts/v2_evaluate.py ile hesaplanır.
Çıktı: results_v2/runs/<protokol>/f<kat>/<model>[_aug]/s<tohum>/ (küçük dosyalar) ve
checkpoints_v2/<aynı yol>/ (model paketi: ağırlık, ölçekleyici, özellik ayarı, sınıf haritası, meta).
"""
from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.utils import git_commit  # noqa: E402
from src.v2 import data as D  # noqa: E402
from src.v2 import engine as E  # noqa: E402
from src.v2 import features as F  # noqa: E402
from src.v2 import paths  # noqa: E402

V2 = paths.DATA


class Sets:
    """Değerlendirme kümeleri: Guilin (bölünmeye göre), dış veri, OOD."""

    def __init__(self, protocol, fold, smoke=False):
        if smoke:
            self._smoke()
            return
        self.man = pd.read_csv(V2 / "manifest_guilin.csv")
        splits = pd.read_csv(V2 / "splits_guilin.csv")
        self.tab = D.fold_table(self.man.reset_index().rename(columns={"index": "row"}), splits, protocol, fold)
        self.store = D.WaveStore(V2 / "guilin_int16.npy", len(self.man))
        self.ext = pd.read_csv(V2 / "manifest_external.csv") if (V2 / "manifest_external.csv").exists() else None
        self.ext_w = np.load(V2 / "external_wave.npy", mmap_mode="r") if self.ext is not None else None
        self.ood = pd.read_csv(V2 / "manifest_ood.csv") if (V2 / "manifest_ood.csv").exists() else None
        self.ood_w = np.load(V2 / "ood_wave.npy", mmap_mode="r") if self.ood is not None else None
        self.fan_train = np.load(V2 / "fan_noise_train.npy") if (V2 / "fan_noise_train.npy").exists() else None
        self.fan_test = np.load(V2 / "fan_noise_test.npy") if (V2 / "fan_noise_test.npy").exists() else None

    def _smoke(self):
        """Sentetik: sınıf başına farklı tonlar + gürültü; yalnızca hattın çalıştığını gösterir."""
        rng = np.random.default_rng(0)
        rows, W = [], []
        t = np.arange(D.CLIP_SAMPLES) / D.SR
        for ci, lab in enumerate(D.CLASSES):
            for rec in range(4):
                for k in range(3):
                    f0 = 300 + 400 * ci + 15 * rec
                    x = 0.02 * np.sin(2 * np.pi * f0 * t) + 0.01 * rng.standard_normal(len(t))
                    rows.append({"row": len(W), "clip_id": f"s_{lab}_{rec}_{k}", "label": lab,
                                 "source_recording_id": f"s/{lab}/{rec}", "rms_pa": float(np.sqrt(np.mean(x ** 2))),
                                 "split": ["train", "val", "cal", "test"][rec]})
                    W.append(x.astype(np.float32))
        self.tab = pd.DataFrame(rows)
        arr = np.stack(W)
        self.store = type("S", (), {"get": staticmethod(lambda idx: arr[np.asarray(idx)])})()
        self.ext = self.ood = self.fan_train = self.fan_test = self.ext_w = self.ood_w = None

    def guilin(self, split):
        t = self.tab[self.tab.split == split]
        return t["row"].to_numpy(), t["label"].map(D.CLASSES.index).to_numpy(), t["clip_id"].tolist()


def eval_sets(S: Sets, ref_rms: float):
    """(ad, dalga alıcı, n, anahtarlar, varyant listesi) — test varyantları yalnız test kümesi için."""
    out = []
    for sp in ("val", "cal", "test"):
        rows, _, keys = S.guilin(sp)
        variants = E.TEST_VARIANTS if sp == "test" else [E.Variant("temiz")]
        if S.fan_test is None:
            variants = [v for v in variants if v.kind != "fan"]
        out.append((sp, (lambda r: lambda k: S.store.get(r[k]))(rows), len(rows), keys, variants))
    for name, man, w in (("external", S.ext, S.ext_w), ("ood", S.ood, S.ood_w)):
        if man is None:
            continue
        keys = man["clip_id"].tolist()
        raw = lambda k, w=w: np.asarray(w[k], dtype=np.float32)  # noqa: E731

        def matched(k, w=w):
            x = np.asarray(w[k], dtype=np.float32)
            r = np.sqrt((x.astype(np.float64) ** 2).mean(1, keepdims=True)) + 1e-12
            return (x * (ref_rms / r)).astype(np.float32)
        out.append((f"{name}_ham", raw, len(keys), keys, [E.Variant("temiz")]))
        out.append((f"{name}_rms", matched, len(keys), keys, [E.Variant("temiz")]))
    return out


def env_info(device) -> dict:
    import librosa
    import sklearn
    import torchvision
    return {"python": platform.python_version(), "torch": torch.__version__, "torchvision": torchvision.__version__,
            "librosa": librosa.__version__, "sklearn": sklearn.__version__, "numpy": np.__version__,
            "device": str(device), "platform": platform.platform(), "git": git_commit()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--protocol", default="p1", choices=["p1", "loco"])
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--model", default="cnn", choices=["cnn", "resnet18", "ae", "iforest"])
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--aug", action="store_true")
    ap.add_argument("--max-epochs", type=int, default=80)
    ap.add_argument("--patience", type=int, default=None)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    device = F.device_auto(a.device)
    S = Sets(a.protocol, a.fold, smoke=a.smoke)
    tag = a.model + ("_aug" if a.aug else "")
    rel = Path("smoke" if a.smoke else a.protocol) / f"f{a.fold}" / tag / (f"s{a.seed}" if a.model != "iforest" else "s42")
    out = Path(a.out) if a.out else paths.RESULTS / "runs" / rel
    ck = paths.CKPT / rel
    out.mkdir(parents=True, exist_ok=True)
    ck.mkdir(parents=True, exist_ok=True)
    logf = open(out / "log.txt", "w")

    def log(*m):
        s = " ".join(str(x) for x in m)
        print(s, flush=True)
        logf.write(s + "\n")
        logf.flush()

    tr_rows, tr_y, _ = S.guilin("train")
    va_rows, va_y, _ = S.guilin("val")
    normal_tr = tr_rows[tr_y == 0]
    ref_rms = float(np.median(S.tab[(S.tab.split == "train") & (S.tab.label == "normal")]["rms_pa"]))
    log(f"{rel} · cihaz {device} · eğitim {len(tr_rows)} klip ({len(normal_tr)} sağlıklı), doğrulama {len(va_rows)}")
    meta = {"protocol": a.protocol, "fold": a.fold, "model": a.model, "aug": a.aug, "seed": a.seed,
            "classes": D.CLASSES, "env": env_info(device), "ref_rms_pa_train_normal_median": ref_rms,
            "train_recordings": sorted(S.tab[S.tab.split == "train"]["source_recording_id"].unique().tolist()),
            "created": time.strftime("%Y-%m-%d %H:%M:%S")}
    t0 = time.time()
    preds = {}
    if a.model in ("cnn", "resnet18"):
        fc = F.CLF_FEATURES
        cfg = E.ClfConfig(model=a.model, max_epochs=a.max_epochs, aug=E.AugConfig(enabled=a.aug))
        if a.patience:
            cfg.patience = a.patience
        model, scaler, hist, info = E.train_classifier(cfg, S.store.get, tr_rows, tr_y, va_rows, va_y, fc, a.seed,
                                                       device, log=log, fan_train=S.fan_train)
        pd.DataFrame(hist).to_csv(out / "history.csv", index=False)
        lm = F.LogMel(fc).to(device)
        for name, get, n, keys, variants in eval_sets(S, ref_rms):
            for v in variants:
                p = E.predict_clf(model, lm, scaler, fc, get, n, device, variant=v, keys=keys, fan=S.fan_test)
                preds[f"{name}|{v.name}|logits"] = p["logits"].astype(np.float32)
                if v.kind == "clean":
                    preds[f"{name}|{v.name}|emb"] = p["emb"].mean(1).astype(np.float32)
                preds[f"{name}|keys"] = np.asarray(keys)
        torch.save(model.state_dict(), ck / "model.pt")
        meta.update(features=fc, config=cfg.as_dict(), scaler=scaler.state(), **info,
                    weights=getattr(model, "weights_name", None))
    elif a.model == "ae":
        fc = F.AE_FEATURES
        va_norm = va_rows[va_y == 0]
        ae, scaler, hist, info = E.train_ae(S.store.get, normal_tr, va_norm, fc, a.seed, device, log=log,
                                            max_epochs=a.max_epochs, patience=a.patience or 7)
        pd.DataFrame(hist).to_csv(out / "history.csv", index=False)
        lm = F.LogMel(fc).to(device)
        for name, get, n, keys, variants in eval_sets(S, ref_rms):
            for v in variants:
                preds[f"{name}|{v.name}|win_err"] = E.predict_ae(ae, lm, scaler, fc, get, n, device, variant=v,
                                                                  keys=keys, fan=S.fan_test).astype(np.float32)
            preds[f"{name}|keys"] = np.asarray(keys)
        torch.save(ae.state_dict(), ck / "model.pt")
        meta.update(features=fc, scaler=scaler.state(), bottleneck=128, **info,
                    config={"lr": 1e-3, "batch_size": 64, "max_epochs": a.max_epochs, "patience": a.patience or 7,
                            "trained_on": "eğitim bölümünün yalnızca sağlıklı klipleri"})
    else:  # iforest
        import joblib
        from sklearn.ensemble import IsolationForest
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
        fc = F.AE_FEATURES
        lm = F.LogMel(fc).to(device)
        Xtr = E.if_features(lm, lambda k: S.store.get(normal_tr[k]), len(normal_tr), device)
        pipe = make_pipeline(StandardScaler(), IsolationForest(n_estimators=200, random_state=42, n_jobs=-1)).fit(Xtr)
        for name, get, n, keys, variants in eval_sets(S, ref_rms):
            for v in variants:
                X = E.if_features(lm, get, n, device, variant=v, keys=keys, fan=S.fan_test)
                preds[f"{name}|{v.name}|score"] = (-pipe.score_samples(X)).astype(np.float32)
            preds[f"{name}|keys"] = np.asarray(keys)
        joblib.dump(pipe, ck / "model.joblib")
        meta.update(features=fc, n_estimators=200, train_sec=time.time() - t0)
    np.savez_compressed(out / "preds.npz", **preds)
    meta["total_sec"] = time.time() - t0
    E.save_json(out / "meta.json", meta)
    E.save_json(ck / "meta.json", meta)
    log(f"Bitti · {meta['total_sec']:.0f} s → {out}")


if __name__ == "__main__":
    main()
