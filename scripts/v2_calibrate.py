"""V2 kalibrasyon, alan dışı (OOD) / reddetme politikası ve arayüz model paketi.

    python scripts/v2_calibrate.py                         # p1 katları, tohum 42; paket = kat 0
    python scripts/v2_calibrate.py --clf cnn_aug --fold-bundle 0

Seçimler (testi görmeden):
* Sınıflandırıcı türü (cnn / cnn_aug): p1 doğrulama makro F1 ortalaması (--clf verilmezse).
* Birleştirme (logit/olasılık): doğrulama makro F1. Sıcaklık: kalibrasyon NLL.
* OOD yöntemi: OOD-geliştirme AUROC'u (kalibrasyon alan içi vs ood_dev). Eşik: kalibrasyon skorlarının
  persentillerinden, ood_dev yanlış kabulü ≤ %5 olan en geniş eşik (yoksa 95. persentil).
* Güven eşiği τ, pencere uyumu κ ve AE kuralı: doğrulama bölümünde (AE eşiği kalibrasyon sağlıklı p95).
Test (Guilin test + OOD test + dış veri) yalnızca raporlanır → results_v2/tables/decision_*.csv, results_v2/decision.json
Paket: checkpoints_v2/bundle/ (+ app/examples/v2/ demo klipleri, data/v2_examples.json)
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.v2 import metrics as M  # noqa: E402
from src.v2.data import CLASSES, CLASS_TR  # noqa: E402
from src.v2 import data as D  # noqa: E402
from src.v2 import paths  # noqa: E402
from src.v2.decision import Policy, decide, evaluate_policy, ood_score  # noqa: E402

V2 = paths.DATA
RUNS = paths.RESULTS / "runs"
CI = {c: i for i, c in enumerate(CLASSES)}


def load_fold(proto, fold, clf, seed, man, ood_man):
    P = np.load(RUNS / proto / f"f{fold}" / clf / f"s{seed}" / "preds.npz")
    Q = np.load(RUNS / proto / f"f{fold}" / "ae" / f"s{seed}" / "preds.npz")
    keys = {k.split("|")[0]: P[k] for k in P.files if k.endswith("|keys")}
    y = {s: man.loc[keys[s], "label"].map(CI).to_numpy() for s in ("val", "cal", "test")}
    f1 = {h: M.multiclass(y["val"], M.aggregate(P["val|temiz|logits"], h).argmax(1))["macro_f1"] for h in ("logit", "prob")}
    agg = "logit" if f1["logit"] >= f1["prob"] - 1e-9 else "prob"
    A = {s: M.aggregate(P[f"{s}|temiz|logits"], agg) for s in ("val", "cal", "test", "ood_ham", "external_rms", "external_ham")
         if f"{s}|temiz|logits" in P.files}
    T = M.fit_temperature(A["cal"], y["cal"])
    ev = P["val|temiz|emb"]
    mu = np.stack([ev[y["val"] == c].mean(0) for c in range(5)])
    cov = sum(np.cov((ev[y["val"] == c] - mu[c]).T, bias=True) * (y["val"] == c).sum() for c in range(5)) / len(ev)
    prec = np.linalg.pinv(cov + 1e-6 * np.eye(cov.shape[0]))
    ae = {s: Q[f"{s}|temiz|win_err"].mean(1) for s in A if f"{s}|temiz|win_err" in Q.files}
    ae_thr = float(np.percentile(ae["cal"][y["cal"] == 0], 95))
    sets = {}
    for s in A:
        prob = M.softmax(A[s], T)
        wp = P[f"{s}|temiz|logits"].argmax(-1)
        emb = P[f"{s}|temiz|emb"]
        sets[s] = {"prob": prob, "wp": wp, "emb": emb, "ae": ae.get(s), "logits": A[s], "keys": keys[s]}
    ood_split = ood_man.loc[keys["ood_ham"], "ood_split"].to_numpy()
    return {"agg": agg, "T": T, "mu": mu, "prec": prec, "y": y, "sets": sets, "ae_thr": ae_thr, "ood_split": ood_split}


def choose_policy(F) -> tuple[Policy, dict]:
    s, y, T = F["sets"], F["y"], F["T"]
    info = {}
    # 1) OOD yöntemi ve eşiği: kalibrasyon (alan içi) vs ood_dev
    best = None
    for meth in ("mahalanobis", "energy", "msp"):
        cal = ood_score(meth, s["cal"]["logits"], T, s["cal"]["emb"], F["mu"], F["prec"])
        oo = ood_score(meth, s["ood_ham"]["logits"], T, s["ood_ham"]["emb"], F["mu"], F["prec"])
        dev = oo[F["ood_split"] == "dev"]
        auc = M.ood_auroc(cal, dev)
        info[f"dev_auroc_{meth}"] = auc
        if best is None or auc > best[1]:
            best = (meth, auc, cal, dev)
    meth, _, cal, dev = best
    thr = float(np.percentile(cal, 95))
    for q in np.linspace(99.9, 95, 50):              # en geniş eşik: ood_dev yanlış kabul ≤ %5
        t = float(np.percentile(cal, q))
        if np.mean(dev <= t) <= 0.05:
            thr = t
            break
    info.update(ood_method=meth, ood_threshold=thr, ood_dev_false_accept=float(np.mean(dev <= thr)),
                cal_in_domain_accept=float(np.mean(cal <= thr)))
    pol = Policy(ood_method=meth, ood_threshold=thr, ae_threshold=F["ae_thr"])

    # 2) τ, κ, AE kuralı: doğrulama bölümünde
    v = s["val"]
    vood = ood_score(meth, v["logits"], T, v["emb"], F["mu"], F["prec"])

    def ev(p):
        return evaluate_policy(p, y["val"], v["prob"], v["wp"], vood, v["ae"])
    taus = (0.0, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)
    tr = {}
    for tau in taus:
        pol.min_confidence = tau
        tr[tau] = ev(pol)
    good = [t for t in taus if tr[t].get("accepted_accuracy", 0) >= 0.95]
    # en küçük τ (en yüksek kapsam) ile kabul edilenlerde ≥%95 doğruluk; yoksa kapsam ≥%50 iken en iyi makro F1
    pol.min_confidence = good[0] if good else max(
        taus, key=lambda t: tr[t].get("accepted_macro_f1", 0) if tr[t]["coverage"] >= 0.5 else -1)
    info["val_by_tau"] = {str(k): {"coverage": v["coverage"], "accepted_accuracy": v.get("accepted_accuracy")} for k, v in tr.items()}
    for kap in (0.0, 0.6, 0.8):
        pol.min_window_agreement = kap
        if ev(pol).get("accepted_accuracy", 0) >= 0.95:
            break
    cands = {}
    for rule in ("none", "normal_only", "both"):
        pol.ae_rule = rule
        cands[rule] = ev(pol)
    ok = [r for r in ("none", "normal_only", "both") if cands[r]["coverage"] >= 0.8]
    pol.ae_rule = max(ok or ["none"], key=lambda r: (round(cands[r].get("accepted_macro_f1", 0), 4), -["none", "normal_only", "both"].index(r)))
    info["val_by_ae_rule"] = cands
    info["val_selected"] = ev(pol)
    return pol, info


def evaluate_sets(pol: Policy, F, ext_man, ood_man) -> dict:
    s, T = F["sets"], F["T"]
    out = {}
    t = s["test"]
    tood = ood_score(pol.ood_method, t["logits"], T, t["emb"], F["mu"], F["prec"])
    out["test"] = evaluate_policy(pol, F["y"]["test"], t["prob"], t["wp"], tood, t["ae"])
    o = s["ood_ham"]
    oood = ood_score(pol.ood_method, o["logits"], T, o["emb"], F["mu"], F["prec"])
    dec, _, reason = decide(pol, o["prob"], o["wp"], oood, o["ae"])
    m = F["ood_split"] == "test"
    out["ood_test"] = {"n": int(m.sum()), "false_accept": float(np.mean(dec[m] != "uncertain")),
                       "by_kind": pd.Series(dec[m] != "uncertain").groupby(ood_man.loc[o["keys"][m], "kind"].to_numpy()).mean().to_dict(),
                       "reasons": pd.Series(reason[m]).value_counts().to_dict()}
    for mode in ("rms", "ham"):
        k = f"external_{mode}"
        if k not in s:
            continue
        e = s[k]
        eo = ood_score(pol.ood_method, e["logits"], T, e["emb"], F["mu"], F["prec"])
        dec, cls, reason = decide(pol, e["prob"], e["wp"], eo, e["ae"])
        em = ext_man.loc[e["keys"]]
        for ds in em.dataset.unique():
            mm = (em.dataset == ds).to_numpy()
            common = mm & (em.label.isin(["normal", "inner", "outer", "cage"]) & em.fault_state.isin(["healthy", "faulty"])).to_numpy()
            yy = em.label.map(CI).to_numpy()
            acc = common & (cls >= 0)
            out[f"{ds}|{mode}"] = {"n": int(mm.sum()), "uncertain_rate": float(np.mean(dec[mm] == "uncertain")),
                                   "common_n": int(common.sum()), "common_coverage": float(np.mean(cls[common] >= 0)) if common.any() else None,
                                   "common_accepted_accuracy": float(np.mean(cls[acc] == yy[acc])) if acc.any() else None,
                                   "reasons": pd.Series(reason[mm]).value_counts().to_dict()}
    return out


def pick_examples(man, splits, fold, outdir: Path):
    """Demo klipleri: paket katının TEST kayıtlarından (modelin eğitim/doğrulama/kalibrasyonunda görülmemiş)."""
    t = D.fold_table(man.reset_index(), splits, "p1", fold)
    t = t[t.split == "test"]
    outdir.mkdir(parents=True, exist_ok=True)
    store = D.WaveStore(V2 / "guilin_int16.npy", len(man))
    rows = []
    row_of = {c: i for i, c in enumerate(man.index)}
    for lab in CLASSES:
        g = t[(t.label == lab) & (t.part == 3)].sort_values("clip")
        r = g.iloc[len(g) // 2].to_dict()
        r = type("R", (), r)                                     # öznitelik erişimi (Series.clip yöntemiyle çakışmasın)
        x = np.asarray(store.arr[row_of[r.clip_id]])
        fn = f"{lab}_{r.rpm}r_{r.load}_f{r.part}_c{int(r.clip):03d}.wav"
        sf.write(outdir / fn, x, D.SR, subtype="PCM_16")
        rows.append({"id": f"ex:{fn[:-4]}", "file": fn, "label": lab, "label_tr": CLASS_TR[lab], "rpm": int(r.rpm),
                     "load": int(r.load), "part": int(r.part), "clip": int(r.clip), "clip_id": r.clip_id,
                     "source_recording_id": r.source_recording_id, "split": "test", "fold": fold, "protocol": "p1",
                     "source": "Guilin çok koşullu akustik rulman veri seti (Mendeley Data, CC BY 4.0)"})
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clf", default=None, help="cnn | cnn_aug | resnet18 (boşsa p1 doğrulamasına göre cnn/cnn_aug)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--fold-bundle", type=int, default=0)
    a = ap.parse_args()
    man = pd.read_csv(V2 / "manifest_guilin.csv").set_index("clip_id")
    splits = pd.read_csv(V2 / "splits_guilin.csv")
    ext = pd.read_csv(V2 / "manifest_external.csv").set_index("clip_id")
    oodm = pd.read_csv(V2 / "manifest_ood.csv").set_index("clip_id")

    clf = a.clf
    if clf is None:
        sc = {}
        for tag in ("cnn", "cnn_aug"):
            vals = [json.loads(p.read_text())["best_val_macro_f1"] for p in RUNS.glob(f"p1/f*/{tag}/s*/meta.json")]
            if vals:
                sc[tag] = float(np.mean(vals))
        clf = max(sc, key=sc.get)
        print("Sınıflandırıcı seçimi (p1 doğrulama makro F1):", sc, "→", clf)

    rows, per_fold, pols = [], {}, {}
    for fold in range(D.P1_FOLDS):
        if not (RUNS / "p1" / f"f{fold}" / clf / f"s{a.seed}" / "preds.npz").exists():
            continue
        F = load_fold("p1", fold, clf, a.seed, man, oodm)
        pol, info = choose_policy(F)
        res = evaluate_sets(pol, F, ext, oodm)
        pols[fold] = (pol, F, info)
        per_fold[fold] = {"policy": pol.as_dict(), "selection": info, "results": res, "agg": F["agg"], "T": F["T"]}
        rows.append({"fold": fold, "ood_method": pol.ood_method, "ood_threshold": pol.ood_threshold,
                     "min_confidence": pol.min_confidence, "min_window_agreement": pol.min_window_agreement,
                     "ae_rule": pol.ae_rule, "test_coverage": res["test"]["coverage"],
                     "test_accepted_accuracy": res["test"].get("accepted_accuracy"),
                     "test_accepted_macro_f1": res["test"].get("accepted_macro_f1"),
                     "test_all_acc_uncertain_wrong": res["test"]["all_samples_accuracy_uncertain_as_wrong"],
                     "test_normal_called_fault": res["test"].get("normal_called_fault"),
                     "test_fault_called_normal": res["test"].get("fault_called_normal"),
                     "ood_test_false_accept": res["ood_test"]["false_accept"],
                     **{f"{k}_uncertain": v["uncertain_rate"] for k, v in res.items() if "|" in k}})
        print(f"kat {fold}: {rows[-1]}")
    tab = paths.RESULTS / "tables"
    tab.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(tab / "decision_policy.csv", index=False)
    (paths.RESULTS / "decision.json").write_text(json.dumps({"classifier": clf, "seed": a.seed, "folds": per_fold},
                                                                  indent=1, ensure_ascii=False, default=float))

    # --- arayüz paketi (kat --fold-bundle) ---
    fb = a.fold_bundle
    pol, F, info = pols[fb]
    src = lambda m, s=a.seed: paths.CKPT / "p1" / f"f{fb}" / m / f"s{s}"  # noqa: E731
    b = paths.CKPT / "bundle"
    if b.exists():
        shutil.rmtree(b)
    b.mkdir(parents=True)
    shutil.copy(src(clf) / "model.pt", b / "classifier.pt")
    shutil.copy(src("ae") / "model.pt", b / "ae.pt")
    shutil.copy(src("iforest", 42) / "model.joblib", b / "iforest.joblib")
    cm = json.loads((src(clf) / "meta.json").read_text())
    am = json.loads((src("ae") / "meta.json").read_text())
    im = json.loads((src("iforest", 42) / "meta.json").read_text())
    Q = np.load(RUNS / "p1" / f"f{fb}" / "iforest" / "s42" / "preds.npz")
    qk = Q["cal|keys"]
    if_thr = float(np.percentile(Q["cal|temiz|score"][man.loc[qk, "label"].to_numpy() == "normal"], 95))
    examples = pick_examples(man, splits, fb, paths.EXAMPLES)
    bundle = {
        "version": "v2", "classes": CLASSES, "classes_tr": [CLASS_TR[c] for c in CLASSES],
        "classifier": {"arch": cm["model"], "aug": cm["aug"], "seed": cm["seed"], "features": cm["features"],
                       "scaler": cm["scaler"], "aggregation": F["agg"], "temperature": F["T"],
                       "best_epoch": cm["best_epoch"], "best_val_macro_f1": cm["best_val_macro_f1"], "params": cm["params"],
                       "train_recordings": cm["train_recordings"], "env": cm["env"]},
        "ood": {"method": pol.ood_method, "threshold": pol.ood_threshold, "class_means": F["mu"].tolist(),
                "precision": F["prec"].tolist(), "selection": {k: v for k, v in info.items() if not k.startswith("val_")}},
        "policy": pol.as_dict(),
        "ae": {"features": am["features"], "scaler": am["scaler"], "threshold": F["ae_thr"], "bottleneck": 128,
               "seed": am["seed"], "threshold_rule": "kalibrasyon bölümü sağlıklı klipleri, 95. persentil"},
        "iforest": {"features": im["features"], "threshold": if_thr, "threshold_rule": "kalibrasyon sağlıklı p95"},
        "provenance": {"protocol": "p1", "fold": fb, "split_file": "data/v2/splits_guilin.csv",
                       "test_results": per_fold[fb]["results"]["test"],
                       "note": "Demo örnekleri bu katın TEST kayıtlarındandır; model bu kayıtları eğitim, doğrulama veya "
                               "kalibrasyonda görmedi. Koşul (rpm/yük) girdi olarak kullanılmaz; koşula özgü kalibrasyon yoktur."},
        "examples": examples,
    }
    (b / "bundle.json").write_text(json.dumps(bundle, indent=1, ensure_ascii=False, default=float))
    (paths.EXAMPLES / "examples.json").write_text(json.dumps(examples, indent=1, ensure_ascii=False))
    print(f"Paket → {b} ({clf}, kat {fb}); örnekler → {paths.EXAMPLES}")


if __name__ == "__main__":
    main()
