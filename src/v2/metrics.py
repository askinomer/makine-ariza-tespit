"""V2 ölçütleri: çok sınıflı ve ikili ölçütler ayrı; kalibrasyon (ECE, Brier); reddetme (kapsam);
kayıt düzeyinde bootstrap (klipler bağımsız sayılmaz)."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import confusion_matrix, roc_auc_score, roc_curve

from .data import CLASSES

K = len(CLASSES)


def softmax(z: np.ndarray, T: float = 1.0) -> np.ndarray:
    z = z / T
    z = z - z.max(-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(-1, keepdims=True)


def aggregate(window_logits: np.ndarray, how: str) -> np.ndarray:
    """(N,W,K) → (N,K) kayıt logiti. 'logit': pencere logitlerinin ortalaması; 'prob': olasılık ortalamasının logu."""
    if how == "logit":
        return window_logits.mean(1)
    if how == "prob":
        return np.log(softmax(window_logits).mean(1) + 1e-12)
    raise ValueError(how)


def fit_temperature(logits: np.ndarray, y: np.ndarray) -> float:
    """Negatif log-olabilirliği en aza indiren tek sıcaklık (kalibrasyon bölümünde)."""
    grid = np.exp(np.linspace(np.log(0.05), np.log(20), 400))
    nll = [-np.mean(np.log(softmax(logits, T)[np.arange(len(y)), y] + 1e-12)) for T in grid]
    i = int(np.argmin(nll))
    lo, hi = grid[max(i - 1, 0)], grid[min(i + 1, len(grid) - 1)]
    fine = np.linspace(lo, hi, 200)
    nll = [-np.mean(np.log(softmax(logits, T)[np.arange(len(y)), y] + 1e-12)) for T in fine]
    return float(fine[int(np.argmin(nll))])


def multiclass(y: np.ndarray, pred: np.ndarray) -> dict:
    cm = confusion_matrix(y, pred, labels=list(range(K)))
    per = {}
    f1s, recs = [], []
    for c, name in enumerate(CLASSES):
        tp = cm[c, c]
        fp = cm[:, c].sum() - tp
        fn = cm[c, :].sum() - tp
        p = tp / (tp + fp) if tp + fp else 0.0
        r = tp / (tp + fn) if tp + fn else float("nan")
        f = 2 * tp / (2 * tp + fp + fn) if tp else 0.0
        per[name] = {"precision": float(p), "recall": float(r), "f1": float(f), "support": int(cm[c, :].sum())}
        if cm[c, :].sum():
            f1s.append(f)
            recs.append(r)
    return {"accuracy": float(np.trace(cm) / cm.sum()), "balanced_accuracy": float(np.mean(recs)),
            "macro_f1": float(np.mean(f1s)), "per_class": per, "confusion": cm.tolist(), "n": int(cm.sum())}


def pauc(y_bin: np.ndarray, score: np.ndarray, max_fpr: float = 0.1) -> float:
    """Standardize edilmemiş kısmi AUC / max_fpr (DCASE tanımı: [0, max_fpr] aralığında ROC altı alan oranı)."""
    fpr, tpr, _ = roc_curve(y_bin, score)
    stop = np.searchsorted(fpr, max_fpr, side="right")
    x = np.concatenate([fpr[:stop], [max_fpr]])
    yv = np.concatenate([tpr[:stop], [np.interp(max_fpr, fpr, tpr)]])
    return float(np.trapezoid(yv, x) / max_fpr)


def binary(y_fault: np.ndarray, decided_fault: np.ndarray, score: np.ndarray | None = None) -> dict:
    y_fault = y_fault.astype(bool)
    d = decided_fault.astype(bool)
    tp, fn = int((d & y_fault).sum()), int((~d & y_fault).sum())
    fp, tn = int((d & ~y_fault).sum()), int((~d & ~y_fault).sum())
    out = {"fault_recall": tp / (tp + fn) if tp + fn else float("nan"),
           "false_alarm_rate": fp / (fp + tn) if fp + tn else float("nan"),
           "fault_precision": tp / (tp + fp) if tp + fp else float("nan"),
           "tp": tp, "fn": fn, "fp": fp, "tn": tn}
    if score is not None and 0 < y_fault.sum() < len(y_fault):
        out["auc"] = float(roc_auc_score(y_fault, score))
        out["pauc"] = pauc(y_fault, score)
    return out


def ece(prob: np.ndarray, y: np.ndarray, bins: int = 15) -> tuple[float, list[dict]]:
    conf = prob.max(1)
    pred = prob.argmax(1)
    edges = np.linspace(0, 1, bins + 1)
    tot, rel = 0.0, []
    for i in range(bins):
        m = (conf > edges[i]) & (conf <= edges[i + 1])
        if m.any():
            acc, cf = float((pred[m] == y[m]).mean()), float(conf[m].mean())
            tot += m.mean() * abs(acc - cf)
            rel.append({"lo": float(edges[i]), "hi": float(edges[i + 1]), "conf": cf, "acc": acc, "n": int(m.sum())})
    return float(tot), rel


def brier(prob: np.ndarray, y: np.ndarray) -> float:
    oh = np.eye(prob.shape[1])[y]
    return float(np.mean(np.sum((prob - oh) ** 2, 1)))


def ood_auroc(in_score: np.ndarray, out_score: np.ndarray) -> float:
    """Skor yüksek = alan dışı. Alan içi 0, alan dışı 1."""
    y = np.r_[np.zeros(len(in_score)), np.ones(len(out_score))]
    return float(roc_auc_score(y, np.r_[in_score, out_score]))


def bootstrap_groups(groups: np.ndarray, strata: np.ndarray, fn, n_boot: int = 1000, seed: int = 0) -> tuple[float, float]:
    """Kayıt (grup) düzeyinde, sınıf katmanlı bootstrap %95 GA. fn(index_array) → skaler."""
    rng = np.random.default_rng(seed)
    by = {}
    for s in np.unique(strata):
        gs = np.unique(groups[strata == s])
        by[s] = [np.where(groups == g)[0] for g in gs]
    vals = []
    for _ in range(n_boot):
        idx = np.concatenate([by[s][j] for s in by for j in rng.integers(0, len(by[s]), len(by[s]))])
        v = fn(idx)
        if np.isfinite(v):
            vals.append(v)
    return (float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))) if vals else (float("nan"), float("nan"))
