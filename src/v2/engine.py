"""V2 eğitim ve çıkarım çekirdeği (sınıflandırıcı, autoencoder, Isolation Forest).

Bütün özellikler dalga biçiminden aynı LogMel modülüyle hesaplanır. Artırma YALNIZCA eğitimde uygulanır;
ölçekleyici (BandScaler) YALNIZCA eğitim bölümünün temiz kayıtlarından öğrenilir.
"""
from __future__ import annotations

import json
import time
import zlib
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
from torch import nn

from . import features as F
from .data import CLASSES
from .models import ConvAutoencoder, build_classifier, count_params

# ----------------------------------------------------------------------------------------------
# Gürültü / kazanç (test için deterministik, eğitim için rastgele)
# ----------------------------------------------------------------------------------------------
NOISE_SEED = 1234


def clip_rng(key: str, tag: str) -> np.random.Generator:
    return np.random.default_rng([NOISE_SEED, zlib.crc32(tag.encode()), zlib.crc32(key.encode())])


def add_noise_np(y: np.ndarray, snr_db: float, noise: np.ndarray) -> np.ndarray:
    """Gürültüyü kaydın kendi RMS'ine göre ölçekleyip ekler (SNR = sinyal gücü / gürültü gücü)."""
    ps = float(np.mean(y.astype(np.float64) ** 2))
    pn = float(np.mean(noise.astype(np.float64) ** 2)) + 1e-20
    return (y + noise * np.sqrt(ps / pn / 10 ** (snr_db / 10))).astype(np.float32)


@dataclass
class Variant:
    """Test koşulu: temiz, beyaz gürültü (SNR), endüstriyel gürültü (fan, SNR), kazanç (dB)."""
    name: str
    kind: str = "clean"          # clean | white | fan | gain
    value: float = 0.0

    def apply(self, y: np.ndarray, keys: list[str], fan: np.ndarray | None = None) -> np.ndarray:
        if self.kind == "clean":
            return y
        if self.kind == "gain":
            return (y * 10 ** (self.value / 20)).astype(np.float32)
        out = np.empty_like(y)
        for i, k in enumerate(keys):
            rng = clip_rng(k, self.name)
            if self.kind == "white":
                n = rng.standard_normal(y.shape[1]).astype(np.float32)
            elif self.kind == "fan":
                if fan is None:
                    raise ValueError("Endüstriyel gürültü dosyası yok")
                n = fan[rng.integers(len(fan))]
                n = np.roll(n, rng.integers(len(n)))
            else:
                raise ValueError(self.kind)
            out[i] = add_noise_np(y[i], self.value, n)
        return out


TEST_VARIANTS = [Variant("temiz"), Variant("beyaz_20dB", "white", 20), Variant("beyaz_10dB", "white", 10),
                 Variant("beyaz_0dB", "white", 0), Variant("fan_10dB", "fan", 10), Variant("fan_0dB", "fan", 0),
                 Variant("kazanc_-12dB", "gain", -12), Variant("kazanc_-6dB", "gain", -6),
                 Variant("kazanc_+6dB", "gain", 6), Variant("kazanc_+12dB", "gain", 12)]


@dataclass
class AugConfig:
    enabled: bool = False
    p_white: float = 0.5
    snr_range: tuple = (5.0, 30.0)
    p_fan: float = 0.3
    fan_snr_range: tuple = (0.0, 20.0)
    p_gain: float = 0.5
    gain_db: float = 6.0
    p_specaug: float = 0.5
    freq_mask: int = 10
    time_mask: int = 12

    def as_dict(self):
        return dict(self.__dict__)


def augment_wave(y: torch.Tensor, cfg: AugConfig, g: torch.Generator, fan: torch.Tensor | None) -> torch.Tensor:
    B, N = y.shape
    dev = y.device
    u = lambda: torch.rand(B, 1, device=dev, generator=g)  # noqa: E731
    ps = y.pow(2).mean(1, keepdim=True).clamp_min(1e-20)
    if cfg.p_white > 0:
        lo, hi = cfg.snr_range
        snr = lo + (hi - lo) * u()
        n = torch.randn(B, N, device=dev, generator=g)
        y = y + (u() < cfg.p_white) * n * torch.sqrt(ps / 10 ** (snr / 10))
    if fan is not None and cfg.p_fan > 0:
        lo, hi = cfg.fan_snr_range
        snr = lo + (hi - lo) * u()
        k = torch.randint(len(fan), (B,), device=dev, generator=g)
        sh = int(torch.randint(N, (1,), generator=g, device=dev))
        n = torch.roll(fan[k], sh, dims=1)
        pn = n.pow(2).mean(1, keepdim=True).clamp_min(1e-20)
        y = y + (u() < cfg.p_fan) * n * torch.sqrt(ps / pn / 10 ** (snr / 10))
    if cfg.p_gain > 0:
        gdb = (2 * u() - 1) * cfg.gain_db
        y = torch.where(u() < cfg.p_gain, y * 10 ** (gdb / 20), y)
    return y


def spec_augment(x: torch.Tensor, cfg: AugConfig, g: torch.Generator) -> torch.Tensor:
    """x: (B,1,M,T), standardize edilmiş. Maske değeri 0 (bant ortalaması)."""
    B, _, M, T = x.shape
    dev = x.device
    x = x.clone()
    for b in range(B):
        if torch.rand(1, generator=g, device=dev) < cfg.p_specaug:
            w = int(torch.randint(1, cfg.freq_mask + 1, (1,), generator=g, device=dev))
            s = int(torch.randint(0, M - w, (1,), generator=g, device=dev))
            x[b, :, s:s + w, :] = 0
        if torch.rand(1, generator=g, device=dev) < cfg.p_specaug:
            w = int(torch.randint(1, cfg.time_mask + 1, (1,), generator=g, device=dev))
            s = int(torch.randint(0, T - w, (1,), generator=g, device=dev))
            x[b, :, :, s:s + w] = 0
    return x


# ----------------------------------------------------------------------------------------------
# Yardımcılar
# ----------------------------------------------------------------------------------------------
def set_seed(seed: int):
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def macro_f1(y: np.ndarray, p: np.ndarray, k: int = len(CLASSES)) -> float:
    f1s = []
    for c in range(k):
        tp = np.sum((p == c) & (y == c))
        fp = np.sum((p == c) & (y != c))
        fn = np.sum((p != c) & (y == c))
        f1s.append(0.0 if tp == 0 else 2 * tp / (2 * tp + fp + fn))
    return float(np.mean(f1s))


@torch.no_grad()
def logmel_cache(store_get, idx: np.ndarray, lm: F.LogMel, device, bs: int = 64) -> torch.Tensor:
    """Temiz log mel'leri bir kez hesaplayıp cihazda float16 tutar (satır sırası = idx sırası).
    Artırmasız eğitimde her epoch diskten dalga okumayı önler; değerler aynı LogMel ile hesaplanır."""
    order = np.argsort(idx)
    out = None
    for i in range(0, len(idx), bs):
        sel = order[i:i + bs]
        L = lm(torch.from_numpy(store_get(idx[sel])).to(device)).half()
        if out is None:
            out = torch.empty((len(idx), *L.shape[1:]), dtype=torch.float16, device=device)
        out[torch.as_tensor(sel, device=device)] = L
    return out


def scaler_from_cache(cache: torch.Tensor, chunk: int = 256) -> F.BandScaler:
    s1 = s2 = None
    n = 0
    for i in range(0, len(cache), chunk):
        L = cache[i:i + chunk].float().cpu().double()
        a, b = L.sum(dim=(0, 2)), (L ** 2).sum(dim=(0, 2))
        s1 = a if s1 is None else s1 + a
        s2 = b if s2 is None else s2 + b
        n += L.shape[0] * L.shape[2]
    mean = (s1 / n).numpy()
    std = np.sqrt(np.maximum((s2 / n).numpy() - mean ** 2, 0)) + 1e-6
    return F.BandScaler(mean.astype(np.float32), std.astype(np.float32))


@torch.no_grad()
def clf_logits_from_cache(model, scaler, cache: torch.Tensor, fc: dict, bs: int = 32) -> np.ndarray:
    model.eval()
    out = []
    for i in range(0, len(cache), bs):
        Z = scaler.apply(cache[i:i + bs].float())
        W, _ = F.windows(Z, fc["frames"], fc["window_hop"])
        B, nw = W.shape[:2]
        out.append(model(W.reshape(B * nw, 1, *W.shape[2:])).reshape(B, nw, -1).float().cpu().numpy())
    return np.concatenate(out)


def fit_scaler(store_get, idx: np.ndarray, lm: F.LogMel, device, bs: int = 64) -> F.BandScaler:
    """Bant başına ortalama/sd; temiz eğitim kayıtlarının tüm zaman adımlarından (float64 toplamlar)."""
    s1 = s2 = None
    n = 0
    for i in range(0, len(idx), bs):
        y = torch.from_numpy(store_get(idx[i:i + bs])).to(device)
        L = lm(y).float().cpu().double()                     # (B,M,T); MPS float64 desteklemez
        a, b = L.sum(dim=(0, 2)), (L ** 2).sum(dim=(0, 2))
        s1 = a if s1 is None else s1 + a
        s2 = b if s2 is None else s2 + b
        n += L.shape[0] * L.shape[2]
    mean = (s1 / n).numpy()
    std = np.sqrt(np.maximum((s2 / n).numpy() - mean ** 2, 0)) + 1e-6
    return F.BandScaler(mean.astype(np.float32), std.astype(np.float32))


# ----------------------------------------------------------------------------------------------
# Sınıflandırıcı (CNN / ResNet18)
# ----------------------------------------------------------------------------------------------
@dataclass
class ClfConfig:
    model: str = "cnn"
    lr: float = 1e-3
    weight_decay: float = 1e-4
    batch_size: int = 64
    max_epochs: int = 80
    patience: int = 10
    windows_per_clip: int = 1          # her epoch'ta klip başına rastgele pencere sayısı
    head_epochs: int = 5               # ResNet18: önce yalnız başlık
    finetune_lr: float = 1e-4          # ResNet18: tam ince ayar öğrenme oranı
    aug: AugConfig = field(default_factory=AugConfig)

    def as_dict(self):
        d = dict(self.__dict__)
        d["aug"] = self.aug.as_dict()
        return d


@torch.no_grad()
def clf_window_logits(model, lm, scaler, y: torch.Tensor, fc: dict, with_emb: bool = True):
    """(B,N) dalga → (B,W,5) pencere logitleri ve (B,W,E) gömme."""
    L = scaler.apply(lm(y))
    W, _ = F.windows(L, fc["frames"], fc["window_hop"])     # (B,W,M,F)
    B, nw = W.shape[:2]
    logits, emb = model(W.reshape(B * nw, 1, *W.shape[2:]), return_embedding=True)
    return logits.reshape(B, nw, -1), emb.reshape(B, nw, -1)


def predict_clf(model, lm, scaler, fc, get_wave, n: int, device, bs: int = 32, variant: Variant | None = None,
                keys: list[str] | None = None, fan=None) -> dict:
    model.eval()
    outs_l, outs_e = [], []
    for i in range(0, n, bs):
        idx = np.arange(i, min(n, i + bs))
        y = get_wave(idx)
        if variant is not None and variant.kind != "clean":
            y = variant.apply(y, [keys[j] for j in idx], fan)
        lg, em = clf_window_logits(model, lm, scaler, torch.from_numpy(y).to(device), fc)
        outs_l.append(lg.float().cpu().numpy())
        outs_e.append(em.float().cpu().numpy())
    return {"logits": np.concatenate(outs_l), "emb": np.concatenate(outs_e)}


def train_classifier(cfg: ClfConfig, store_get, train_idx, train_y, val_idx, val_y, fc: dict, seed: int,
                     device, log=print, fan_train: np.ndarray | None = None):
    set_seed(seed)
    g = torch.Generator(device=device)
    g.manual_seed(seed)
    lm = F.LogMel(fc).to(device)
    t0 = time.time()
    cache_tr = logmel_cache(store_get, train_idx, lm, device)     # temiz; ölçekleyici ve artırmasız eğitim için
    cache_va = logmel_cache(store_get, val_idx, lm, device)
    scaler = scaler_from_cache(cache_tr)
    if cfg.aug.enabled:
        del cache_tr                                                # artırma dalga biçiminde yapılır
        cache_tr = None
    log(f"  log mel önbelleği + ölçekleyici: {len(train_idx)} eğitim, {len(val_idx)} doğrulama klibi · {time.time() - t0:.0f} s")
    model = build_classifier(cfg.model).to(device)
    fan = torch.from_numpy(fan_train).to(device) if (fan_train is not None and cfg.aug.enabled) else None

    def make_opt(stage):
        if cfg.model == "resnet18" and stage == "head":
            for p in model.backbone_parameters():
                p.requires_grad_(False)
            return torch.optim.AdamW(model.head.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
        for p in model.parameters():
            p.requires_grad_(True)
        lr = cfg.finetune_lr if cfg.model == "resnet18" else cfg.lr
        return torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=cfg.weight_decay)

    # karma hassasiyet yalnızca CUDA'da (GradScaler ile); MPS'te ölçülen kazanç sınırlı ve fp16 ölçekleme güvencesi yok
    amp = device.type == "cuda"
    gscaler = torch.amp.GradScaler("cuda", enabled=amp)
    stage = "head" if cfg.model == "resnet18" else "full"
    opt = make_opt(stage)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", factor=0.5, patience=4)
    crit = nn.CrossEntropyLoss()
    rng = np.random.default_rng(seed)
    best = (-1.0, None, -1)
    hist = []
    bad = 0
    for ep in range(1, cfg.max_epochs + 1):
        if cfg.model == "resnet18" and stage == "head" and ep > cfg.head_epochs:
            stage = "full"
            opt = make_opt(stage)
            sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", factor=0.5, patience=4)
            bad = 0
            log("  ResNet18: tam ince ayara geçildi")
        model.train()
        if cfg.model == "resnet18" and stage == "head":
            model.net.eval()                                     # dondurulmuş gövdede BN istatistikleri sabit
        perm = rng.permutation(len(train_idx))
        tl, tc, tn = 0.0, 0, 0
        te = time.time()
        for i in range(0, len(perm), cfg.batch_size):
            b = perm[i:i + cfg.batch_size]
            if cache_tr is not None:
                L = scaler.apply(cache_tr[torch.as_tensor(b, device=device)].float())
            else:
                y = torch.from_numpy(store_get(train_idx[b])).to(device)
                if cfg.aug.enabled:
                    y = augment_wave(y, cfg.aug, g, fan)
                L = scaler.apply(lm(y))                           # (B,M,T)
            T = L.shape[-1]
            xs, ys = [], []
            lab = torch.as_tensor(train_y[b], device=device)
            for _ in range(cfg.windows_per_clip):
                st = torch.randint(0, T - fc["frames"] + 1, (len(b),), generator=g, device=device)
                ar = st[:, None] + torch.arange(fc["frames"], device=device)[None]
                xs.append(torch.gather(L, 2, ar[:, None, :].expand(-1, L.shape[1], -1)))
                ys.append(lab)
            x = torch.cat(xs)[:, None]
            yy = torch.cat(ys)
            if cfg.aug.enabled and cfg.aug.p_specaug > 0:
                x = spec_augment(x, cfg.aug, g)
            with torch.autocast(device.type, dtype=torch.float16, enabled=amp):
                out = model(x)
                loss = crit(out.float(), yy)
            opt.zero_grad(set_to_none=True)
            gscaler.scale(loss).backward()
            gscaler.step(opt)
            gscaler.update()
            tl += float(loss) * len(yy)
            tc += int((out.argmax(1) == yy).sum())
            tn += len(yy)
        # doğrulama: kayıt düzeyi (pencere logitlerinin ortalaması)
        pv = {"logits": clf_logits_from_cache(model, scaler, cache_va, fc)}
        vlog = pv["logits"].mean(1)
        vpred = vlog.argmax(1)
        vloss = float(nn.functional.cross_entropy(torch.from_numpy(pv["logits"].reshape(-1, 5)),
                                                  torch.from_numpy(np.repeat(val_y, pv["logits"].shape[1]))))
        vf1 = macro_f1(val_y, vpred)
        vacc = float(np.mean(vpred == val_y))
        sched.step(vf1)
        hist.append({"epoch": ep, "stage": stage, "train_loss": tl / tn, "train_acc": tc / tn, "val_loss": vloss,
                     "val_acc": vacc, "val_macro_f1": vf1, "lr": opt.param_groups[0]["lr"], "sec": time.time() - te})
        improved = vf1 > best[0] + 1e-4 or (abs(vf1 - best[0]) <= 1e-4 and best[1] is not None and vloss < best[3])
        if best[1] is None or improved:
            best = (vf1, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}, ep, vloss)
            bad = 0
        else:
            bad += 1
        log(f"  ep {ep:2d} [{stage}] kayıp {tl / tn:.4f} doğ.kayıp {vloss:.4f} doğ.acc {vacc:.4f} doğ.F1 {vf1:.4f} · {time.time() - te:.0f} s")
        if bad >= cfg.patience and not (cfg.model == "resnet18" and stage == "head"):
            break
    model.load_state_dict(best[1])
    model.eval()
    info = {"best_epoch": best[2], "best_val_macro_f1": best[0], "epochs_run": len(hist), "mixed_precision": amp,
            "params": count_params(model), "train_sec": time.time() - t0}
    return model, scaler, hist, info


# ----------------------------------------------------------------------------------------------
# Autoencoder (V1 mimarisi; yalnızca eğitim bölümünün SAĞLIKLI kayıtlarıyla)
# ----------------------------------------------------------------------------------------------
@torch.no_grad()
def ae_window_errors(ae, lm, scaler, y: torch.Tensor, fc: dict) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """→ pencere MSE (B,W), standardize girdi pencereleri ve yeniden oluşturmalar (B,W,M,F)."""
    L = scaler.apply(lm(y))
    W, _ = F.windows(L, fc["frames"], fc["window_hop"])
    B, nw = W.shape[:2]
    x = W.reshape(B * nw, 1, *W.shape[2:])
    r = ae(x)
    err = ((r - x) ** 2).mean(dim=(1, 2, 3)).reshape(B, nw)
    return err, W, r.reshape(B, nw, *W.shape[2:])


def predict_ae(ae, lm, scaler, fc, get_wave, n, device, bs=32, variant=None, keys=None, fan=None) -> np.ndarray:
    ae.eval()
    out = []
    for i in range(0, n, bs):
        idx = np.arange(i, min(n, i + bs))
        y = get_wave(idx)
        if variant is not None and variant.kind != "clean":
            y = variant.apply(y, [keys[j] for j in idx], fan)
        e, _, _ = ae_window_errors(ae, lm, scaler, torch.from_numpy(y).to(device), fc)
        out.append(e.float().cpu().numpy())
    return np.concatenate(out)          # (n, W) pencere hataları


def train_ae(store_get, train_idx, val_idx, fc, seed, device, log=print, max_epochs=80, patience=7, bs=64, lr=1e-3):
    set_seed(seed)
    lm = F.LogMel(fc).to(device)
    cache_tr = logmel_cache(store_get, train_idx, lm, device)
    cache_va = logmel_cache(store_get, val_idx, lm, device)
    scaler = scaler_from_cache(cache_tr)
    pos = {int(r): i for i, r in enumerate(train_idx)}
    ae = ConvAutoencoder(fc["n_mels"], fc["frames"], 128).to(device)
    opt = torch.optim.Adam(ae.parameters(), lr=lr)
    rng = np.random.default_rng(seed)

    def wins(idx):
        L = scaler.apply(cache_tr[torch.as_tensor([pos[int(r)] for r in idx], device=device)].float())
        W, _ = F.windows(L, fc["frames"], fc["window_hop"])
        return W.reshape(-1, 1, *W.shape[2:])

    best, state, hist, bad = np.inf, None, [], 0
    t0 = time.time()
    for ep in range(1, max_epochs + 1):
        ae.train()
        perm = rng.permutation(train_idx)
        tl, tn = 0.0, 0
        for i in range(0, len(perm), 16):               # 16 klip × 6 pencere ≈ 96 pencere/yığın
            x = wins(np.sort(perm[i:i + 16]))
            for j in range(0, len(x), bs):
                xb = x[j:j + bs]
                loss = ((ae(xb) - xb) ** 2).mean()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                tl += float(loss) * len(xb)
                tn += len(xb)
        with torch.no_grad():
            ae.eval()
            ve = []
            for i in range(0, len(cache_va), 32):
                W, _ = F.windows(scaler.apply(cache_va[i:i + 32].float()), fc["frames"], fc["window_hop"])
                x = W.reshape(-1, 1, *W.shape[2:])
                ve.append(((ae(x) - x) ** 2).mean(dim=(1, 2, 3)).cpu().numpy())
        vl = float(np.concatenate(ve).mean())
        hist.append({"epoch": ep, "train_loss": tl / tn, "val_loss": vl})
        if vl < best - 1e-6:
            best, state, bad = vl, {k: v.detach().cpu().clone() for k, v in ae.state_dict().items()}, 0
        else:
            bad += 1
        if ep % 5 == 0 or bad == 0:
            log(f"  AE ep {ep:2d} kayıp {tl / tn:.4f} doğ.kayıp {vl:.4f}")
        if bad >= patience:
            break
    ae.load_state_dict(state)
    ae.eval()
    return ae, scaler, hist, {"best_val_loss": best, "epochs_run": len(hist), "train_sec": time.time() - t0,
                              "params": count_params(ae)}


# ----------------------------------------------------------------------------------------------
# Isolation Forest (V1 referansı: 64 mel bandının zaman boyunca ortalama + sd'si)
# ----------------------------------------------------------------------------------------------
@torch.no_grad()
def if_features(lm, get_wave, n, device, bs=64, variant=None, keys=None, fan=None) -> np.ndarray:
    out = []
    for i in range(0, n, bs):
        idx = np.arange(i, min(n, i + bs))
        y = get_wave(idx)
        if variant is not None and variant.kind != "clean":
            y = variant.apply(y, [keys[j] for j in idx], fan)
        L = lm(torch.from_numpy(y).to(device))
        out.append(torch.cat([L.mean(2), L.std(2, unbiased=False)], 1).cpu().numpy())
    return np.concatenate(out)


def save_json(p: Path, obj):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, indent=1, ensure_ascii=False, default=float))
