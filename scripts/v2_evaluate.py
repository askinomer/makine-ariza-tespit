"""V2 değerlendirme: kaydedilmiş tahminlerden bütün ölçütler, tablolar, grafikler ve arayüz özeti.

    python scripts/v2_evaluate.py                 # results_v2/runs altındaki bütün koşular
    python scripts/v2_evaluate.py --no-figures

Seçim kuralları (testi görmeden):
* Pencere → kayıt birleştirme (logit ortalaması / olasılık ortalaması): doğrulama makro F1.
* Sıcaklık ölçekleme: kalibrasyon bölümünde NLL.
* AE / IF eşiği: kalibrasyon bölümünün sağlıklı kliplerinin 95. persentili (V1 kuralı).
* OOD eşikleri: kalibrasyon bölümünün (alan içi) %95'ini kabul eden eşik; yöntem karşılaştırması OOD-geliştirme
  kümesinde (cal vs ood_dev). Test (alan içi test + OOD test) yalnızca raporlanır.
* LOCO uyarlama deneyi: test koşulunun ilk 10 dakikalık sağlıklı dosyası (parça 1) eşik için kullanılır ve testten çıkarılır.

Çıktı: results_v2/tables/*.csv, results_v2/summary.json, results_v2/figures/*.png
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.v2 import metrics as M  # noqa: E402
from src.v2.data import CLASSES, CONDS, cond_key  # noqa: E402
from src.v2 import paths  # noqa: E402

V2 = paths.DATA
OUT = paths.RESULTS
CI = {c: i for i, c in enumerate(CLASSES)}
EXT_COMMON = {"normal", "inner", "outer", "cage"}            # Guilin ile ortak sınıflar (dış veri)


def load_manifests():
    man = pd.read_csv(V2 / "manifest_guilin.csv").set_index("clip_id")
    ext = pd.read_csv(V2 / "manifest_external.csv").set_index("clip_id") if (V2 / "manifest_external.csv").exists() else None
    ood = pd.read_csv(V2 / "manifest_ood.csv").set_index("clip_id") if (V2 / "manifest_ood.csv").exists() else None
    return man, ext, ood


def runs(kind: set[str]):
    for p in sorted((OUT / "runs").glob("*/f*/*/s*/preds.npz")):
        proto, fold, tag, seed = p.parts[-5], int(p.parts[-4][1:]), p.parts[-3], int(p.parts[-2][1:])
        if proto == "smoke":
            continue
        model = tag.replace("_aug", "")
        if model in kind:
            yield {"protocol": proto, "fold": fold, "model": model, "aug": tag.endswith("_aug"), "tag": tag,
                   "seed": seed, "path": p}


# ----------------------------------------------------------------------------------------------
# Sınıflandırıcılar
# ----------------------------------------------------------------------------------------------
def eval_classifier(r, man, ext, ood):
    P = np.load(r["path"])
    keys = {k.split("|")[0]: P[k] for k in P.files if k.endswith("|keys")}
    lab = lambda s: man.loc[keys[s], "label"].map(CI).to_numpy()  # noqa: E731
    yv, yc, yt = lab("val"), lab("cal"), lab("test")
    # birleştirme kuralı: doğrulamada
    f1 = {h: M.multiclass(yv, M.aggregate(P["val|temiz|logits"], h).argmax(1))["macro_f1"] for h in ("logit", "prob")}
    agg = "logit" if f1["logit"] >= f1["prob"] - 1e-9 else "prob"
    A = lambda k: M.aggregate(P[k], agg)  # noqa: E731
    T = M.fit_temperature(A("cal|temiz|logits"), yc)
    out = {"agg": agg, "val_macro_f1_by_agg": f1, "temperature": T}

    tst = man.loc[keys["test"]]
    rows_clip = pd.DataFrame({"clip_id": keys["test"], "y": yt, "recording": tst["source_recording_id"].to_numpy(),
                              "part": tst["part"].to_numpy(), "cond": [cond_key(a, b) for a, b in zip(tst.rpm, tst.load)]})
    variants = sorted({k.split("|")[1] for k in P.files if k.startswith("test|") and k.endswith("|logits")})
    out["variants"] = {}
    for v in variants:
        z = A(f"test|{v}|logits")
        prob = M.softmax(z, T)
        pred = prob.argmax(1)
        mc = M.multiclass(yt, pred)
        b = M.binary(yt != 0, pred != 0, 1 - prob[:, 0])
        res = {**{k: mc[k] for k in ("accuracy", "balanced_accuracy", "macro_f1")}, **b}
        if v == "temiz":
            res["per_class"], res["confusion"] = mc["per_class"], mc["confusion"]
            e_raw, _ = M.ece(M.softmax(z), yt)
            e_cal, rel = M.ece(prob, yt)
            res.update(ece_raw=e_raw, ece_cal=e_cal, brier_raw=M.brier(M.softmax(z), yt), brier_cal=M.brier(prob, yt),
                       reliability=rel)
            rows_clip["pred"] = pred
            rows_clip["p_max"] = prob.max(1)
            for i, c in enumerate(CLASSES):
                rows_clip[f"p_{c}"] = prob[:, i]
        out["variants"][v] = res

    # LOCO: hedef koşul uyarlaması (ikili arıza skoru eşiği, parça 1 sağlıklı → eşik; testten çıkar)
    if r["protocol"] == "loco":
        fs = 1 - M.softmax(A("test|temiz|logits"), T)[:, 0]
        adapt = (rows_clip.y == 0) & (rows_clip.part == 1)
        thr = float(np.percentile(fs[adapt], 95))
        keep = ~adapt.to_numpy()
        out["adapt"] = {"threshold": thr, **M.binary(yt[keep] != 0, fs[keep] > thr, fs[keep]),
                        "argmax_on_same": M.binary(yt[keep] != 0, rows_clip.pred.to_numpy()[keep] != 0)}

    # dış veri
    if ext is not None and "external_ham" in keys:
        out["external"] = {}
        for mode in ("ham", "rms"):
            z = A(f"external_{mode}|temiz|logits")
            prob = M.softmax(z, T)
            e = ext.loc[keys[f"external_{mode}"]]
            for ds in e["dataset"].unique():
                m = (e["dataset"] == ds).to_numpy()
                ee = e[m]
                common = (ee["label"].isin(EXT_COMMON) & ee["fault_state"].isin(["healthy", "faulty"])).to_numpy()
                y_c = ee["label"].map(CI).to_numpy()
                pr = prob[m]
                res = {"n": int(m.sum())}
                if common.sum():
                    mc = M.multiclass(y_c[common].astype(int), pr[common].argmax(1))
                    res["common"] = {k: mc[k] for k in ("accuracy", "balanced_accuracy", "macro_f1", "confusion", "n")}
                    res["common"]["classes_present"] = sorted(ee.loc[common, "label"].unique().tolist())
                healthy = (ee["fault_state"] == "healthy").to_numpy()
                for st in ("faulty", "developing"):
                    sel = healthy | (ee["fault_state"] == st).to_numpy()
                    if (ee["fault_state"] == st).any():
                        res[f"binary_{st}"] = M.binary(~healthy[sel], pr[sel].argmax(1) != 0, 1 - pr[sel][:, 0])
                res["pred_distribution"] = {CLASSES[i]: int((pr.argmax(1) == i).sum()) for i in range(5)}
                out["external"][f"{ds}|{mode}"] = res

    # OOD / reddetme
    if ood is not None and "ood_ham" in keys:
        out["ood"] = ood_eval(P, A, T, keys, ood, yv, yc, yt, man)
    return out, rows_clip


def ood_scores(P, A, T, key, mu, prec):
    z = A(f"{key}|temiz|logits")
    p = M.softmax(z, T)
    e = P[f"{key}|temiz|emb"]
    d = e[:, None, :] - mu[None]
    maha = np.einsum("nkd,de,nke->nk", d, prec, d).min(1)
    zt = z / T
    energy = -T * (np.log(np.exp(zt - zt.max(1, keepdims=True)).sum(1)) + zt.max(1))
    return {"msp": 1 - p.max(1), "energy": energy, "mahalanobis": maha}


def ood_eval(P, A, T, keys, ood, yv, yc, yt, man):
    ev = P["val|temiz|emb"]
    mu = np.stack([ev[yv == c].mean(0) for c in range(5)])
    cov = sum(np.cov((ev[yv == c] - mu[c]).T, bias=True) * (yv == c).sum() for c in range(5)) / len(yv)
    prec = np.linalg.pinv(cov + 1e-6 * np.eye(cov.shape[0]))
    sc = {s: ood_scores(P, A, T, s, mu, prec) for s in ("cal", "test", "ood_ham")}
    o = ood.loc[keys["ood_ham"], "ood_split"].to_numpy()
    yt_pred = M.softmax(A("test|temiz|logits"), T).argmax(1)
    res = {}
    for meth in ("msp", "energy", "mahalanobis"):
        thr = float(np.percentile(sc["cal"][meth], 95))
        dev_auc = M.ood_auroc(sc["cal"][meth], sc["ood_ham"][meth][o == "dev"])
        tin, tout = sc["test"][meth], sc["ood_ham"][meth][o == "test"]
        acc = tin <= thr
        mc = M.multiclass(yt[acc], yt_pred[acc]) if acc.any() else {"accuracy": float("nan"), "macro_f1": float("nan")}
        res[meth] = {"threshold": thr, "dev_auroc": dev_auc, "test_auroc": M.ood_auroc(tin, tout),
                     "ood_false_accept": float((tout <= thr).mean()), "coverage_in_domain": float(acc.mean()),
                     "accepted_accuracy": mc["accuracy"], "accepted_macro_f1": mc["macro_f1"],
                     "ood_false_accept_by_kind": pd.Series(tout <= thr).groupby(ood.loc[keys["ood_ham"]][o == "test"]["kind"].to_numpy()).mean().to_dict()}
    return res


# ----------------------------------------------------------------------------------------------
# Anomali modelleri (AE / IF): yalnızca ikili
# ----------------------------------------------------------------------------------------------
def eval_anomaly(r, man, ext):
    P = np.load(r["path"])
    keys = {k.split("|")[0]: P[k] for k in P.files if k.endswith("|keys")}
    field = "win_err" if r["model"] == "ae" else "score"
    S = lambda k: P[k].mean(1) if field == "win_err" else P[k]  # noqa: E731
    yc = man.loc[keys["cal"], "label"].to_numpy()
    thr = float(np.percentile(S(f"cal|temiz|{field}")[yc == "normal"], 95))
    t = man.loc[keys["test"]]
    yt = (t["label"] != "normal").to_numpy()
    out = {"threshold": thr, "variants": {}}
    variants = sorted({k.split("|")[1] for k in P.files if k.startswith("test|") and k.endswith(f"|{field}")})
    for v in variants:
        s = S(f"test|{v}|{field}")
        out["variants"][v] = M.binary(yt, s > thr, s)
    s = S(f"test|temiz|{field}")
    out["scores_test"] = s
    if r["protocol"] == "loco":
        adapt = ((t["label"] == "normal") & (t["part"] == 1)).to_numpy()
        th2 = float(np.percentile(s[adapt], 95))
        out["adapt"] = {"threshold": th2, **M.binary(yt[~adapt], s[~adapt] > th2, s[~adapt])}
    if ext is not None and "external_ham" in keys:
        out["external"] = {}
        for mode in ("ham", "rms"):
            s = S(f"external_{mode}|temiz|{field}")
            e = ext.loc[keys[f"external_{mode}"]]
            for ds in e["dataset"].unique():
                m = (e["dataset"] == ds).to_numpy()
                ee = e[m]
                healthy = (ee["fault_state"] == "healthy").to_numpy()
                sel = healthy | (ee["fault_state"] == "faulty").to_numpy()
                out["external"][f"{ds}|{mode}"] = M.binary(~healthy[sel], s[m][sel] > thr, s[m][sel])
    return out


# ----------------------------------------------------------------------------------------------
def rms_baseline(man, splits):
    """Yalnızca kayıt seviyesi (log RMS) ile sınıflandırma — ses seviyesi / düzenek etkisinin ölçüsü."""
    from sklearn.linear_model import LogisticRegression
    rows = []
    m = man.reset_index()
    for (p, k), s in splits.groupby(["protocol", "fold"]):
        t = m.merge(s[["clip_id", "split"]], on="clip_id")
        x = np.log10(t["rms_pa"].to_numpy())[:, None]
        y = t["label"].map(CI).to_numpy()
        tr, te = (t.split == "train").to_numpy(), (t.split == "test").to_numpy()
        clf = LogisticRegression(max_iter=1000).fit(x[tr], y[tr])
        mc = M.multiclass(y[te], clf.predict(x[te]))
        b = M.binary(y[te] != 0, clf.predict(x[te]) != 0, x[te, 0])
        rows.append({"protocol": p, "fold": k, "accuracy": mc["accuracy"], "macro_f1": mc["macro_f1"],
                     "binary_auc_rms": b.get("auc")})
    return pd.DataFrame(rows)


def mean_sd(vals):
    v = np.asarray([x for x in vals if x is not None and np.isfinite(x)], float)
    return (float(v.mean()), float(v.std(ddof=1)) if len(v) > 1 else 0.0, int(len(v))) if len(v) else (np.nan, np.nan, 0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-figures", action="store_true")
    ap.add_argument("--n-boot", type=int, default=1000)
    a = ap.parse_args()
    man, ext, ood = load_manifests()
    splits = pd.read_csv(V2 / "splits_guilin.csv")
    tab = OUT / "tables"
    tab.mkdir(parents=True, exist_ok=True)
    summary = {"protocols": {}, "notes": []}

    # --- sınıflandırıcılar ---
    run_rows, clip_rows, detail = [], [], {}
    for r in runs({"cnn", "resnet18"}):
        res, clips = eval_classifier(r, man, ext, ood)
        key = (r["protocol"], r["tag"], r["seed"], r["fold"])
        detail[key] = res
        clips = clips.assign(protocol=r["protocol"], tag=r["tag"], seed=r["seed"], fold=r["fold"])
        clip_rows.append(clips)
        v = res["variants"]["temiz"]
        hist = pd.read_csv(r["path"].parent / "history.csv")
        meta = json.loads((r["path"].parent / "meta.json").read_text())
        row = {"protocol": r["protocol"], "model": r["tag"], "seed": r["seed"], "fold": r["fold"], "agg": res["agg"],
               "temperature": res["temperature"], "best_epoch": meta.get("best_epoch"), "epochs_run": len(hist),
               "train_min": meta.get("train_sec", 0) / 60, **{k: v[k] for k in ("accuracy", "balanced_accuracy",
               "macro_f1", "fault_recall", "false_alarm_rate", "auc", "pauc", "ece_raw", "ece_cal", "brier_cal")}}
        if "adapt" in res:
            row.update(adapt_fault_recall=res["adapt"]["fault_recall"], adapt_far=res["adapt"]["false_alarm_rate"])
        run_rows.append(row)
    if not run_rows:
        raise SystemExit("Değerlendirilecek sınıflandırıcı koşusu yok (results_v2/runs).")
    R = pd.DataFrame(run_rows)
    R.to_csv(tab / "classifier_runs.csv", index=False)
    C = pd.concat(clip_rows, ignore_index=True)
    C.to_csv(tab / "classifier_test_predictions.csv.gz", index=False, compression="gzip")

    # Tohum başına havuzlanmış (her test kaydı bir kez) ölçütler → tohumlar arası ort ± sd + kayıt bootstrap GA
    pooled = []
    for (p, tag, seed), g in C.groupby(["protocol", "tag", "seed"]):
        y, pr = g.y.to_numpy(), g.pred.to_numpy()
        mc = M.multiclass(y, pr)
        b = M.binary(y != 0, pr != 0, 1 - g.p_normal.to_numpy())
        rec = (g.protocol + "|" + g.fold.astype(str) + "|" + g.recording).to_numpy()
        ci = M.bootstrap_groups(rec, y, lambda i: M.multiclass(y[i], pr[i])["macro_f1"], a.n_boot)
        pooled.append({"protocol": p, "model": tag, "seed": seed, "folds": g.fold.nunique(), "n_clips": len(g),
                       "n_recordings": len(set(rec)), "accuracy": mc["accuracy"], "balanced_accuracy": mc["balanced_accuracy"],
                       "macro_f1": mc["macro_f1"], "macro_f1_ci_lo": ci[0], "macro_f1_ci_hi": ci[1],
                       "fault_recall": b["fault_recall"], "false_alarm_rate": b["false_alarm_rate"], "auc": b.get("auc"),
                       "pauc": b.get("pauc"), "confusion": json.dumps(mc["confusion"]),
                       **{f"recall_{c}": mc["per_class"][c]["recall"] for c in CLASSES},
                       **{f"f1_{c}": mc["per_class"][c]["f1"] for c in CLASSES},
                       **{f"precision_{c}": mc["per_class"][c]["precision"] for c in CLASSES}})
    PL = pd.DataFrame(pooled)
    PL.to_csv(tab / "classifier_pooled_by_seed.csv", index=False)
    agg_cols = ["accuracy", "balanced_accuracy", "macro_f1", "fault_recall", "false_alarm_rate", "auc", "pauc"]
    S = PL.groupby(["protocol", "model"]).agg(**{f"{c}_mean": (c, "mean") for c in agg_cols},
                                              **{f"{c}_sd": (c, "std") for c in agg_cols},
                                              seeds=("seed", "nunique"), folds=("folds", "max")).reset_index()
    S.to_csv(tab / "classifier_summary.csv", index=False)

    # eşleştirilmiş fark: CNN − ResNet18 (aynı tohum, aynı klipler), kayıt bootstrap
    diffs = []
    for p in C.protocol.unique():
        for t1, t2 in (("cnn", "resnet18"), ("cnn_aug", "cnn"), ("resnet18_aug", "resnet18")):
            a1 = C[(C.protocol == p) & (C.tag == t1)]
            a2 = C[(C.protocol == p) & (C.tag == t2)]
            for seed in sorted(set(a1.seed) & set(a2.seed)):
                g = a1[a1.seed == seed].merge(a2[a2.seed == seed], on=["clip_id", "fold"], suffixes=("_1", "_2"))
                if not len(g):
                    continue
                y = g.y_1.to_numpy()
                p1, p2 = g.pred_1.to_numpy(), g.pred_2.to_numpy()
                rec = (g.fold.astype(str) + "|" + g.recording_1).to_numpy()
                f = lambda i: M.multiclass(y[i], p1[i])["macro_f1"] - M.multiclass(y[i], p2[i])["macro_f1"]  # noqa: E731
                lo, hi = M.bootstrap_groups(rec, y, f, a.n_boot)
                diffs.append({"protocol": p, "a": t1, "b": t2, "seed": seed, "diff_macro_f1": f(np.arange(len(y))),
                              "ci_lo": lo, "ci_hi": hi, "folds": g.fold.nunique()})
    DF = pd.DataFrame(diffs)
    DF.to_csv(tab / "paired_differences.csv", index=False)

    # gürültü / kazanç varyantları
    vrows = []
    for (p, tag, seed, fold), res in detail.items():
        for v, x in res["variants"].items():
            vrows.append({"protocol": p, "model": tag, "seed": seed, "fold": fold, "variant": v,
                          **{k: x.get(k) for k in ("accuracy", "macro_f1", "fault_recall", "false_alarm_rate", "auc")}})
    V = pd.DataFrame(vrows)
    V.groupby(["protocol", "model", "variant"])[["accuracy", "macro_f1", "fault_recall", "false_alarm_rate", "auc"]] \
        .mean().reset_index().to_csv(tab / "classifier_noise.csv", index=False)

    # kalibrasyon
    cal = R.groupby(["protocol", "model"])[["temperature", "ece_raw", "ece_cal", "brier_cal"]].mean().reset_index()
    cal.to_csv(tab / "calibration.csv", index=False)

    # LOCO koşul başına
    lc = R[R.protocol == "loco"].copy()
    if len(lc):
        lc["cond"] = lc.fold.map(lambda k: cond_key(*CONDS[k]))
        lc.groupby(["model", "cond"])[[c for c in ("accuracy", "macro_f1", "fault_recall", "false_alarm_rate", "adapt_far") if c in lc]] \
            .mean().reset_index().to_csv(tab / "loco_by_condition.csv", index=False)

    # dış veri
    xrows = []
    for (p, tag, seed, fold), res in detail.items():
        for k, x in res.get("external", {}).items():
            ds, mode = k.split("|")
            xrows.append({"protocol": p, "model": tag, "seed": seed, "fold": fold, "dataset": ds, "level": mode,
                          "common_accuracy": x.get("common", {}).get("accuracy"),
                          "common_macro_f1": x.get("common", {}).get("macro_f1"),
                          "common_classes": " ".join(x.get("common", {}).get("classes_present", [])),
                          "faulty_auc": x.get("binary_faulty", {}).get("auc"),
                          "faulty_recall": x.get("binary_faulty", {}).get("fault_recall"),
                          "healthy_false_alarm": x.get("binary_faulty", {}).get("false_alarm_rate"),
                          "developing_auc": x.get("binary_developing", {}).get("auc"),
                          "pred_distribution": json.dumps(x["pred_distribution"])})
    X = pd.DataFrame(xrows)
    if len(X):
        X.to_csv(tab / "external_runs.csv", index=False)
        X.groupby(["protocol", "model", "dataset", "level"])[["common_accuracy", "common_macro_f1", "faulty_auc",
                                                               "faulty_recall", "healthy_false_alarm", "developing_auc"]] \
            .agg(["mean", "std"]).to_csv(tab / "external_summary.csv")

    # OOD
    orows = []
    for (p, tag, seed, fold), res in detail.items():
        for meth, x in res.get("ood", {}).items():
            orows.append({"protocol": p, "model": tag, "seed": seed, "fold": fold, "method": meth,
                          **{k: x[k] for k in ("dev_auroc", "test_auroc", "ood_false_accept", "coverage_in_domain",
                                               "accepted_accuracy", "accepted_macro_f1")},
                          "false_accept_by_kind": json.dumps(x["ood_false_accept_by_kind"], ensure_ascii=False)})
    O = pd.DataFrame(orows)
    if len(O):
        O.to_csv(tab / "ood_runs.csv", index=False)
        O.groupby(["protocol", "model", "method"])[["dev_auroc", "test_auroc", "ood_false_accept", "coverage_in_domain",
                                                    "accepted_accuracy", "accepted_macro_f1"]].mean().reset_index() \
            .to_csv(tab / "ood_summary.csv", index=False)

    # --- anomali modelleri ---
    arows, anom_ext, anom_scores = [], [], []
    for r in runs({"ae", "iforest"}):
        res = eval_anomaly(r, man, ext)
        kt = np.load(r["path"])["test|keys"]
        anom_scores.append(pd.DataFrame({"protocol": r["protocol"], "model": r["model"], "seed": r["seed"],
                                         "fold": r["fold"], "clip_id": kt, "score": res["scores_test"],
                                         "y_fault": (man.loc[kt, "label"] != "normal").to_numpy(),
                                         "threshold": res["threshold"]}))
        for v, x in res["variants"].items():
            arows.append({"protocol": r["protocol"], "model": r["model"], "seed": r["seed"], "fold": r["fold"],
                          "variant": v, "threshold": res["threshold"],
                          **{k: x.get(k) for k in ("fault_recall", "false_alarm_rate", "auc", "pauc")},
                          **({"adapt_fault_recall": res["adapt"]["fault_recall"], "adapt_far": res["adapt"]["false_alarm_rate"]}
                             if ("adapt" in res and v == "temiz") else {})})
        for k, x in res.get("external", {}).items():
            ds, mode = k.split("|")
            anom_ext.append({"protocol": r["protocol"], "model": r["model"], "seed": r["seed"], "fold": r["fold"],
                             "dataset": ds, "level": mode, "faulty_auc": x.get("auc"),
                             "faulty_recall": x["fault_recall"], "healthy_false_alarm": x["false_alarm_rate"]})
    A_ = pd.DataFrame(arows)
    if len(A_):
        A_.to_csv(tab / "anomaly_runs.csv", index=False)
        cols = [c for c in ("fault_recall", "false_alarm_rate", "auc", "pauc", "adapt_fault_recall", "adapt_far") if c in A_]
        A_.groupby(["protocol", "model", "variant"])[cols].agg(["mean", "std"]).to_csv(tab / "anomaly_summary.csv")
    if anom_ext:
        pd.DataFrame(anom_ext).to_csv(tab / "anomaly_external_runs.csv", index=False)
    if anom_scores:
        pd.concat(anom_scores).to_csv(tab / "anomaly_test_scores.csv.gz", index=False, compression="gzip")

    # ikili karşılaştırma tablosu (tüm modeller, temiz test, kat ortalaması)
    bin_rows = []
    for (p, m), g in R.groupby(["protocol", "model"]):
        bin_rows.append({"protocol": p, "model": m, "decision": "argmax ≠ sağlıklı",
                         **{k: g[k].mean() for k in ("fault_recall", "false_alarm_rate", "auc", "pauc")}})
    if len(A_):
        for (p, m), g in A_[A_.variant == "temiz"].groupby(["protocol", "model"]):
            bin_rows.append({"protocol": p, "model": m, "decision": "skor > p95 (kalibrasyon sağlıklı)",
                             **{k: g[k].mean() for k in ("fault_recall", "false_alarm_rate", "auc", "pauc")}})
    pd.DataFrame(bin_rows).to_csv(tab / "binary_comparison.csv", index=False)

    # RMS-only taban çizgisi
    RB = rms_baseline(man, splits)
    RB.to_csv(tab / "rms_baseline.csv", index=False)

    # yanlış tahminler (ana model, tohum 42)
    wrong = C[(C.y != C.pred)].copy()
    wrong["true"] = wrong.y.map(dict(enumerate(CLASSES)))
    wrong["predicted"] = wrong.pred.map(dict(enumerate(CLASSES)))
    wrong[["protocol", "tag", "seed", "fold", "clip_id", "cond", "true", "predicted", "p_max"]] \
        .to_csv(tab / "misclassified.csv", index=False)

    # --- özet (arayüz ve rapor) ---
    def pick(df, **kw):
        q = df
        for k, v in kw.items():
            q = q[q[k] == v]
        return q

    for p in sorted(R.protocol.unique()):
        d = {}
        for m in sorted(R[R.protocol == p].model.unique()):
            s = pick(S, protocol=p, model=m).iloc[0].to_dict()
            pl = pick(PL, protocol=p, model=m)
            d[m] = {"seeds": int(s["seeds"]), "folds": int(s["folds"]),
                    **{k: s[f"{k}_mean"] for k in agg_cols}, **{f"{k}_sd": s[f"{k}_sd"] for k in agg_cols},
                    "macro_f1_ci_seed42": [float(x) for x in pl[pl.seed == pl.seed.min()][["macro_f1_ci_lo", "macro_f1_ci_hi"]].iloc[0]],
                    "confusion_seed_sum": np.sum([json.loads(c) for c in pl.confusion], axis=0).tolist(),
                    "per_class_recall": {c: float(pl[f"recall_{c}"].mean()) for c in CLASSES},
                    "per_class_f1": {c: float(pl[f"f1_{c}"].mean()) for c in CLASSES},
                    "ece_raw": float(pick(cal, protocol=p, model=m)["ece_raw"].iloc[0]),
                    "ece_cal": float(pick(cal, protocol=p, model=m)["ece_cal"].iloc[0])}
            nz = pd.read_csv(tab / "classifier_noise.csv")
            d[m]["noise"] = pick(nz, protocol=p, model=m).set_index("variant")[["accuracy", "macro_f1", "fault_recall",
                                                                                 "false_alarm_rate", "auc"]].to_dict("index")
        if len(A_):
            for m in sorted(A_[A_.protocol == p].model.unique()):
                g = A_[(A_.protocol == p) & (A_.model == m)]
                d[m] = {"binary_only": True, "noise": g.groupby("variant")[["fault_recall", "false_alarm_rate", "auc"]].mean().to_dict("index"),
                        **{k: float(g[g.variant == "temiz"][k].mean()) for k in ("fault_recall", "false_alarm_rate", "auc", "pauc")}}
                if "adapt_far" in g:
                    d[m]["adapt_far"] = float(g[g.variant == "temiz"]["adapt_far"].mean())
                    d[m]["adapt_fault_recall"] = float(g[g.variant == "temiz"]["adapt_fault_recall"].mean())
        rb = RB[RB.protocol == p]
        d["rms_only"] = {"accuracy": float(rb.accuracy.mean()), "macro_f1": float(rb.macro_f1.mean()),
                         "binary_auc": float(rb.binary_auc_rms.mean())}
        if p == "loco" and len(lc):
            d["by_condition"] = lc.groupby(["model", "cond"])[[c for c in ("macro_f1", "false_alarm_rate", "adapt_far") if c in lc]].mean() \
                .reset_index().to_dict("records")
        summary["protocols"][p] = d
    if len(X):
        summary["external"] = X.groupby(["protocol", "model", "dataset", "level"])[
            ["common_accuracy", "common_macro_f1", "faulty_auc", "faulty_recall", "healthy_false_alarm", "developing_auc"]] \
            .mean().reset_index().to_dict("records")
    if len(O):
        summary["ood"] = O.groupby(["protocol", "model", "method"])[["dev_auroc", "test_auroc", "ood_false_accept",
                                                                      "coverage_in_domain", "accepted_accuracy"]] \
            .mean().reset_index().to_dict("records")
    if len(DF):
        summary["paired"] = DF.to_dict("records")
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False, default=float,
                                                 allow_nan=True).replace("NaN", "null"))
    print(S.to_string(index=False))
    if not a.no_figures:
        from tools.v2_figures import make_all
        make_all(OUT)


if __name__ == "__main__":
    main()
