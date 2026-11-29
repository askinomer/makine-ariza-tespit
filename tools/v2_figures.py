"""V2 grafikleri — yalnızca results_v2/tables ve results_v2/runs altındaki kayıtlı sonuçlardan çizer.

    python tools/v2_figures.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.v2.data import CLASSES, CLASS_TR  # noqa: E402
from src.v2 import paths  # noqa: E402

INK, SOFT, LINE, PAPER = "#1e2227", "#7a8089", "#e6e2d9", "#ffffff"
COL = {"cnn": "#2c5f8d", "cnn_aug": "#6f98bf", "resnet18": "#b0632d", "resnet18_aug": "#d9a074",
       "ae": "#3d7a50", "iforest": "#8d939b"}
NAME = {"cnn": "Özel CNN", "cnn_aug": "Özel CNN + artırma", "resnet18": "ResNet18", "resnet18_aug": "ResNet18 + artırma",
        "ae": "CNN autoencoder", "iforest": "Isolation Forest"}
SHORT = {c: CLASS_TR[c].replace("Birleşik iç-dış bilezik", "Birleşik") for c in CLASSES}
plt.rcParams.update({"font.size": 11, "axes.edgecolor": LINE, "axes.labelcolor": INK, "xtick.color": SOFT,
                     "ytick.color": SOFT, "axes.titlesize": 12, "axes.titleweight": "bold", "figure.dpi": 150})


def tr(v, nd=2):
    return "—" if v is None or not np.isfinite(v) else f"{v:.{nd}f}".replace(".", ",")


def _ax(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(axis="y", color=LINE, lw=0.8)
    ax.set_axisbelow(True)


def confusion(out: Path, summary: dict):
    for proto, d in summary["protocols"].items():
        models = [m for m in d if isinstance(d[m], dict) and "confusion_seed_sum" in d[m]]
        if not models:
            continue
        fig, axes = plt.subplots(1, len(models), figsize=(4.6 * len(models), 4.4))
        axes = np.atleast_1d(axes)
        for ax, m in zip(axes, models):
            cm = np.asarray(d[m]["confusion_seed_sum"], float)
            cmn = cm / cm.sum(1, keepdims=True)
            ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
            for i in range(5):
                for j in range(5):
                    ax.text(j, i, tr(cmn[i, j], 2), ha="center", va="center", fontsize=9,
                            color="white" if cmn[i, j] > 0.55 else INK)
            ax.set_xticks(range(5), [SHORT[c] for c in CLASSES], rotation=35, ha="right")
            ax.set_yticks(range(5), [SHORT[c] for c in CLASSES])
            ax.set_xlabel("tahmin")
            ax.set_ylabel("gerçek")
            ax.set_title(f"{NAME.get(m, m)} · makro F1 {tr(d[m]['macro_f1'], 3)}")
        fig.suptitle({"p1": "Guilin içi (kayıt bazlı 3 kat)", "loco": "Koşul-dışı bırakma (9 kat)"}.get(proto, proto),
                     fontsize=12)
        fig.tight_layout()
        fig.savefig(out / f"v2_confusion_{proto}.png", facecolor=PAPER)
        plt.close(fig)


def learning_curves(out: Path):
    runs = [(m, paths.RESULTS / "runs" / "p1" / "f0" / m / "s42" / "history.csv") for m in ("cnn", "cnn_aug", "resnet18")]
    runs = [(m, p) for m, p in runs if p.exists()]
    if not runs:
        return
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    for m, p in runs:
        h = pd.read_csv(p)
        axes[0].plot(h.epoch, h.train_loss, color=COL[m], ls="--", lw=1.4)
        axes[0].plot(h.epoch, h.val_loss, color=COL[m], lw=2, label=NAME[m])
        axes[1].plot(h.epoch, h.train_acc, color=COL[m], ls="--", lw=1.4)
        axes[1].plot(h.epoch, h.val_macro_f1, color=COL[m], lw=2, label=NAME[m])
    axes[0].set_title("Kayıp (kesikli: eğitim penceresi, düz: doğrulama kaydı)")
    axes[1].set_title("Eğitim doğruluğu (kesikli) / doğrulama makro F1 (düz)")
    for ax in axes:
        _ax(ax)
        ax.set_xlabel("epoch")
    axes[1].legend(frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(out / "v2_learning_curves.png", facecolor=PAPER)
    plt.close(fig)


def noise(out: Path, tab: Path):
    f = tab / "classifier_noise.csv"
    if not f.exists():
        return
    n = pd.read_csv(f)
    order = ["temiz", "beyaz_20dB", "beyaz_10dB", "beyaz_0dB", "fan_10dB", "fan_0dB",
             "kazanc_-12dB", "kazanc_-6dB", "kazanc_+6dB", "kazanc_+12dB"]
    lab = {"temiz": "temiz", "beyaz_20dB": "beyaz\n20 dB", "beyaz_10dB": "beyaz\n10 dB", "beyaz_0dB": "beyaz\n0 dB",
           "fan_10dB": "fan\n10 dB", "fan_0dB": "fan\n0 dB", "kazanc_-12dB": "kazanç\n−12 dB", "kazanc_-6dB": "kazanç\n−6 dB",
           "kazanc_+6dB": "kazanç\n+6 dB", "kazanc_+12dB": "kazanç\n+12 dB"}
    for proto in n.protocol.unique():
        d = n[n.protocol == proto]
        order_p = [o for o in order if o in set(d.variant)]
        fig, axes = plt.subplots(1, 2, figsize=(13, 3.9))
        for m in d.model.unique():
            g = d[d.model == m].set_index("variant").reindex(order_p)
            axes[0].plot(range(len(order_p)), g.macro_f1, marker="o", color=COL.get(m, SOFT), lw=2, label=NAME.get(m, m))
            axes[1].plot(range(len(order_p)), g.false_alarm_rate, marker="o", color=COL.get(m, SOFT), lw=2)
        axes[0].set_title("Makro F1 (5 sınıf)")
        axes[1].set_title("Yanlış alarm (sağlıklı kayıtta 'arıza' kararı)")
        for ax in axes:
            _ax(ax)
            ax.set_xticks(range(len(order_p)), [lab[o] for o in order_p], fontsize=9)
        axes[0].legend(frameon=False, fontsize=9)
        fig.tight_layout()
        fig.savefig(out / f"v2_noise_{proto}.png", facecolor=PAPER)
        plt.close(fig)


def loco_conditions(out: Path, tab: Path):
    f = tab / "loco_by_condition.csv"
    if not f.exists():
        return
    d = pd.read_csv(f)
    conds = sorted(d.cond.unique(), key=lambda c: tuple(int(x) for x in c.split("r_")))
    fig, ax = plt.subplots(figsize=(11, 3.8))
    ms = list(d.model.unique())
    w = 0.8 / len(ms)
    for i, m in enumerate(ms):
        g = d[d.model == m].set_index("cond").reindex(conds)
        ax.bar(np.arange(len(conds)) + (i - (len(ms) - 1) / 2) * w, g.macro_f1, w, color=COL.get(m, SOFT), label=NAME.get(m, m))
    ax.set_xticks(range(len(conds)), [c.replace("r_", " rpm\n%") + " yük" for c in conds], fontsize=9)
    ax.set_ylabel("makro F1")
    ax.set_ylim(0, 1.05)
    ax.set_title("Koşul-dışı bırakma: test koşuluna göre makro F1 (tohum ortalaması)")
    _ax(ax)
    ax.legend(frameon=False, fontsize=9, ncol=len(ms))
    fig.tight_layout()
    fig.savefig(out / "v2_loco_conditions.png", facecolor=PAPER)
    plt.close(fig)


def roc_binary(out: Path, tab: Path):
    from sklearn.metrics import roc_curve
    cp = tab / "classifier_test_predictions.csv.gz"
    if not cp.exists():
        return
    C = pd.read_csv(cp)
    A = pd.read_csv(tab / "anomaly_test_scores.csv.gz") if (tab / "anomaly_test_scores.csv.gz").exists() else None
    for proto in C.protocol.unique():
        fig, ax = plt.subplots(figsize=(5.2, 4.6))
        for m in ("cnn", "cnn_aug", "resnet18"):
            g = C[(C.protocol == proto) & (C.tag == m) & (C.seed == 42)]
            if len(g):
                fpr, tpr, _ = roc_curve(g.y != 0, 1 - g.p_normal)
                ax.plot(fpr, tpr, color=COL[m], lw=2, label=NAME[m])
        if A is not None:
            for m in ("ae", "iforest"):
                g = A[(A.protocol == proto) & (A.model == m) & (A.seed == 42)]
                if len(g):
                    # kat başına skor ölçeği farklı: her katın skoru kendi kalibrasyon eşiğine bölünür
                    fpr, tpr, _ = roc_curve(g.y_fault, g.score / g.threshold)
                    ax.plot(fpr, tpr, color=COL[m], lw=2, label=NAME[m] + " (skor/eşik)")
        ax.plot([0, 1], [0, 1], color=LINE, ls="--")
        ax.set_xlabel("yanlış alarm oranı")
        ax.set_ylabel("arıza yakalama oranı")
        ax.set_title("İkili arıza tespiti ROC (katlar havuzlanmış, tohum 42)")
        ax.legend(frameon=False, fontsize=8.5, loc="lower right")
        _ax(ax)
        fig.tight_layout()
        fig.savefig(out / f"v2_roc_{proto}.png", facecolor=PAPER)
        plt.close(fig)


def reliability(out: Path, tab: Path):
    cp = tab / "classifier_test_predictions.csv.gz"
    if not cp.exists():
        return
    C = pd.read_csv(cp)
    fig, ax = plt.subplots(figsize=(4.8, 4.4))
    for m in ("cnn", "resnet18"):
        g = C[(C.protocol == "p1") & (C.tag == m)]
        if not len(g):
            continue
        conf, acc = g.p_max.to_numpy(), (g.pred == g.y).to_numpy()
        edges = np.linspace(0, 1, 11)
        xs, ys = [], []
        for i in range(10):
            s = (conf > edges[i]) & (conf <= edges[i + 1])
            if s.sum() >= 10:
                xs.append(conf[s].mean())
                ys.append(acc[s].mean())
        ax.plot(xs, ys, marker="o", color=COL[m], lw=2, label=NAME[m] + " (sıcaklık ölçekli)")
    ax.plot([0, 1], [0, 1], color=LINE, ls="--")
    ax.set_xlabel("ortalama güven (en yüksek sınıf olasılığı)")
    ax.set_ylabel("gerçek doğruluk")
    ax.set_title("Güvenilirlik diyagramı · Guilin içi test")
    ax.legend(frameon=False, fontsize=8.5)
    _ax(ax)
    fig.tight_layout()
    fig.savefig(out / "v2_reliability.png", facecolor=PAPER)
    plt.close(fig)


def class_distribution(out: Path):
    f = ROOT / "results_v2" / "data" / "guilin_split_summary.csv"
    m = paths.DATA / "manifest_guilin.csv"
    s = paths.DATA / "splits_guilin.csv"
    if not (m.exists() and s.exists()):
        return
    man = pd.read_csv(m, usecols=["clip_id", "label"])
    sp = pd.read_csv(s)
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6), sharey=True)
    for ax, (proto, fold, title) in zip(axes, (("p1", 0, "Guilin içi, kat 0"), ("loco", 0, "LOCO, kat 0 (test: 800 rpm %0)"))):
        t = sp[(sp.protocol == proto) & (sp.fold == fold)].merge(man, on="clip_id")
        ct = t.groupby(["split", "label"]).size().unstack(fill_value=0).reindex(["train", "val", "cal", "test"])[CLASSES]
        bottom = np.zeros(len(ct))
        cols = ["#3d7a50", "#2c5f8d", "#6f98bf", "#b0632d", "#c4a35a"]
        for c, col in zip(CLASSES, cols):
            ax.bar(range(len(ct)), ct[c], bottom=bottom, color=col, label=SHORT[c])
            bottom += ct[c].to_numpy()
        ax.set_xticks(range(len(ct)), ["eğitim", "doğrulama", "kalibrasyon", "test"])
        ax.set_title(title)
        _ax(ax)
    axes[0].set_ylabel("klip sayısı")
    axes[1].legend(frameon=False, fontsize=9, bbox_to_anchor=(1, 1), loc="upper left")
    fig.tight_layout()
    fig.savefig(out / "v2_class_distribution.png", facecolor=PAPER)
    plt.close(fig)


def make_all(res: Path):
    out = res / "figures"
    out.mkdir(parents=True, exist_ok=True)
    tab = res / "tables"
    summary = json.loads((res / "summary.json").read_text()) if (res / "summary.json").exists() else {"protocols": {}}
    for fn in (lambda: confusion(out, summary), lambda: learning_curves(out), lambda: noise(out, tab),
               lambda: loco_conditions(out, tab), lambda: roc_binary(out, tab), lambda: reliability(out, tab),
               lambda: class_distribution(out)):
        fn()
    print("Grafikler:", ", ".join(p.name for p in sorted(out.glob("v2_*.png"))))


if __name__ == "__main__":
    make_all(paths.RESULTS)
