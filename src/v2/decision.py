"""Birleşik karar: sağlıklı / arızalı (+ tür) / belirsiz-alan dışı.

Sıra (ilk tetiklenen gerekçe kararı belirler):
  1. Giriş kalitesi: çok kısa / sessiz / bozuk → hata; kırpılma, farklı örnekleme hızı → not.
  2. Alan dışı: OOD skoru (doğrulama gömmelerine Mahalanobis uzaklığı, enerji veya 1−MSP; yöntem ve eşik
     OOD-geliştirme kümesinde seçilir) eşiği aşarsa → belirsiz ("tanınmayan ses").
  3. Düşük güven: sıcaklık ölçekli en yüksek sınıf olasılığı < τ → belirsiz.
  4. Pencere tutarsızlığı: pencerelerin çoğunluk sınıfı payı < κ → belirsiz.
  5. AE–CNN uyuşmazlığı (politikaya göre): CNN "sağlıklı" derken AE skoru eşiği aşıyorsa → belirsiz.
     AE yüksek hata verdi diye arıza TÜRÜ atanmaz; CNN kararı körlemesine değiştirilmez.
Aksi halde CNN'in sınıfı: sağlıklı veya arızalı + tür.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .data import CLASSES, CLASS_TR
from .metrics import softmax


@dataclass
class Policy:
    ood_method: str = "mahalanobis"
    ood_threshold: float = float("inf")
    min_confidence: float = 0.0
    min_window_agreement: float = 0.0
    ae_rule: str = "none"                 # none | normal_only | both
    ae_threshold: float = float("inf")
    notes: dict = field(default_factory=dict)

    def as_dict(self):
        return dict(self.__dict__)


def ood_score(method: str, agg_logits: np.ndarray, T: float, emb: np.ndarray | None, mu=None, prec=None) -> np.ndarray:
    if method == "msp":
        return 1 - softmax(agg_logits, T).max(-1)
    if method == "energy":
        z = agg_logits / T
        m = z.max(-1, keepdims=True)
        return -T * (np.log(np.exp(z - m).sum(-1)) + m[..., 0])
    if method == "mahalanobis":
        d = emb[:, None, :] - mu[None]
        return np.einsum("nkd,de,nke->nk", d, prec, d).min(1)
    raise ValueError(method)


def decide(policy: Policy, prob: np.ndarray, window_pred: np.ndarray, ood: np.ndarray, ae_score: np.ndarray | None):
    """Vektörel karar. prob: (N,5) kalibre olasılık; window_pred: (N,W); ood: (N,); ae_score: (N,) veya None.
    Dönüş: karar ('normal' | 'fault' | 'uncertain'), sınıf indeksi (belirsizse -1), gerekçe kodu."""
    n = len(prob)
    cls = prob.argmax(1)
    conf = prob.max(1)
    agree = np.array([np.mean(w == np.bincount(w, minlength=5).argmax()) for w in window_pred])
    reason = np.full(n, "", dtype=object)
    reason[ood > policy.ood_threshold] = "ood"
    m = reason == ""
    reason[m & (conf < policy.min_confidence)] = "low_confidence"
    m = reason == ""
    reason[m & (agree < policy.min_window_agreement)] = "window_disagreement"
    if ae_score is not None and policy.ae_rule != "none":
        m = reason == ""
        ae_high = ae_score > policy.ae_threshold
        reason[m & (cls == 0) & ae_high] = "ae_disagrees_normal"
        if policy.ae_rule == "both":
            m = reason == ""
            reason[m & (cls != 0) & ~ae_high] = "ae_disagrees_fault"
    out_cls = np.where(reason == "", cls, -1)
    decision = np.where(out_cls == -1, "uncertain", np.where(out_cls == 0, "normal", "fault"))
    reason[reason == ""] = "ok"
    return decision, out_cls, reason


REASON_TR = {
    "ok": "Kalibre edilmiş skor eşiğin üstünde, pencereler tutarlı ve alan içi.",
    "ood": "Ses, eğitimde görülen rulman seslerine benzemiyor (alan dışı skoru eşiği aştı).",
    "low_confidence": "En yüksek sınıf olasılığı güven eşiğinin altında.",
    "window_disagreement": "Kaydın pencereleri farklı sınıflara işaret ediyor.",
    "ae_disagrees_normal": "Sınıflandırıcı 'sağlıklı' diyor, ancak autoencoder anomali skoru eşiği aşıyor.",
    "ae_disagrees_fault": "Sınıflandırıcı arıza diyor, ancak autoencoder anomali skoru eşiğin altında.",
}


def label_tr(decision: str, cls: int) -> str:
    if decision == "uncertain":
        return "Belirsiz"
    if decision == "normal":
        return "Sağlıklı"
    return f"Arızalı — {CLASS_TR[CLASSES[cls]]}"


def evaluate_policy(policy: Policy, y: np.ndarray, prob, window_pred, ood, ae_score) -> dict:
    """Kapsam ve kabul edilenlerde başarı; reddedilenler gizlenmez (oranları ayrıca raporlanır)."""
    from .metrics import binary, multiclass
    dec, cls, reason = decide(policy, prob, window_pred, ood, ae_score)
    acc = cls >= 0
    res = {"coverage": float(acc.mean()), "n": int(len(y)),
           "reasons": {r: int((reason == r).sum()) for r in np.unique(reason)}}
    if acc.any():
        mc = multiclass(y[acc], cls[acc])
        res.update(accepted_accuracy=mc["accuracy"], accepted_macro_f1=mc["macro_f1"])
        b = binary(y[acc] != 0, cls[acc] != 0)
        res.update(accepted_fault_recall=b["fault_recall"], accepted_false_alarm=b["false_alarm_rate"])
    # tüm örneklerde: belirsiz kararlar 'yanlış' sayılırsa (en kötümser) doğruluk
    res["all_samples_accuracy_uncertain_as_wrong"] = float(np.mean(cls == y))
    # sağlıklı kayıtlar: ne kadarı 'arıza' dedi, ne kadarı belirsiz
    nm = y == 0
    if nm.any():
        res["normal_called_fault"] = float(np.mean(dec[nm] == "fault"))
        res["normal_uncertain"] = float(np.mean(dec[nm] == "uncertain"))
    fm = y != 0
    if fm.any():
        res["fault_called_normal"] = float(np.mean(dec[fm] == "normal"))
        res["fault_uncertain"] = float(np.mean(dec[fm] == "uncertain"))
    return res
