"""V2 ortak ses işleme: dalga biçimi → log mel → pencereler.

Eğitim, değerlendirme, kalibrasyon ve arayüz AYNI fonksiyonları çağırır. Log mel, V1'deki
librosa hesabıyla (src/features.py: logmel_from_waveform) aynı tanımdır; burada torch ile yazıldı
ki eğitim sırasında artırma (gürültü, kazanç, kaydırma) GPU'da dalga biçimi üzerinde yapılabilsin.
tests/test_v2.py bu eşdeğerliği librosa'ya karşı sınar.

Genlik normalizasyonu YAPILMAZ: ses seviyesi bilgi taşıyabilir (ve kayıt düzeneği etkisi de taşıyabilir;
bunu raporda RMS-only taban çizgisi ve kazanç deneyiyle ölçüyoruz).
"""
from __future__ import annotations

import hashlib
import json

import librosa
import numpy as np
import torch

# V1 ile aynı temel ayarlar; mel/pencere boyutları modele göre değişir ve model paketine yazılır.
BASE = {"sr": 32768, "n_fft": 2048, "win_length": 2048, "hop_length": 1024, "window": "hann",
        "power": 2.0, "fmin": 0.0, "fmax": 16384.0, "top_db": 80.0, "ref": 1.0, "amin": 1e-10}
CLF_FEATURES = {**BASE, "n_mels": 128, "frames": 128, "window_hop": 64}   # sınıflandırıcı: ≈4 s, %50 örtüşme
AE_FEATURES = {**BASE, "n_mels": 64, "frames": 64, "window_hop": 64}      # V1 autoencoder düzeni


def fingerprint(fc: dict) -> str:
    keys = ["sr", "n_fft", "win_length", "hop_length", "window", "power", "fmin", "fmax", "top_db", "ref",
            "amin", "n_mels", "frames", "window_hop"]
    return hashlib.md5(json.dumps({k: fc[k] for k in keys}, sort_keys=True).encode()).hexdigest()[:8]


class LogMel(torch.nn.Module):
    """(B, N) dalga biçimi → (B, n_mels, T) log mel (dB). librosa.feature.melspectrogram
    (center=True, pad_mode='constant', periyodik Hann, Slaney mel) + power_to_db(ref=1, top_db) ile eşdeğer.
    top_db kırpması her kayıt (satır) için kendi maksimumuna göre yapılır (V1'de olduğu gibi)."""

    def __init__(self, fc: dict):
        super().__init__()
        self.fc = dict(fc)
        mel = librosa.filters.mel(sr=fc["sr"], n_fft=fc["n_fft"], n_mels=fc["n_mels"], fmin=fc["fmin"], fmax=fc["fmax"])
        self.register_buffer("mel", torch.from_numpy(mel.astype(np.float32)))
        self.register_buffer("win", torch.hann_window(fc["win_length"], periodic=True))

    def forward(self, y: torch.Tensor) -> torch.Tensor:
        fc = self.fc
        spec = torch.stft(y, n_fft=fc["n_fft"], hop_length=fc["hop_length"], win_length=fc["win_length"],
                          window=self.win, center=True, pad_mode="constant", return_complex=True)
        p = spec.real ** 2 + spec.imag ** 2                       # (B, F, T), power=2
        m = torch.matmul(self.mel, p)                             # (B, n_mels, T)
        db = 10.0 * torch.log10(torch.clamp(m, min=fc["amin"])) - 10.0 * np.log10(max(fc["amin"], fc["ref"]))
        mx = db.amax(dim=(1, 2), keepdim=True)
        return torch.maximum(db, mx - fc["top_db"])


def n_frames(n_samples: int, hop: int) -> int:
    return 1 + n_samples // hop


def window_starts(T: int, frames: int, hop: int) -> list[int]:
    """V1 kuralı: son pencere doldurma yapılmadan kaydın son `frames` adımından alınır, tekrar sayılmaz."""
    if T < frames:
        raise ValueError(f"Kayıt {T} zaman adımı; en az {frames} adım gerekli.")
    starts = list(range(0, T - frames + 1, hop))
    if starts[-1] != T - frames:
        starts.append(T - frames)
    return starts


def windows(x: torch.Tensor, frames: int, hop: int) -> tuple[torch.Tensor, list[int]]:
    """(B, M, T) → (B, W, M, frames)"""
    st = window_starts(x.shape[-1], frames, hop)
    return torch.stack([x[..., s:s + frames] for s in st], dim=1), st


class BandScaler:
    """Mel bandı başına ortalama/sd — YALNIZCA eğitim bölümünden öğrenilir."""

    def __init__(self, mean=None, std=None):
        self.mean, self.std = mean, std

    @classmethod
    def fit(cls, logmels: torch.Tensor, eps: float = 1e-6) -> "BandScaler":
        # logmels: (N, M, T)
        x = logmels.transpose(0, 1).reshape(logmels.shape[1], -1).double()
        return cls(x.mean(1).float().cpu().numpy(), (x.std(1) + eps).float().cpu().numpy())

    def apply(self, x: torch.Tensor) -> torch.Tensor:
        m = torch.as_tensor(self.mean, device=x.device)[:, None]
        s = torch.as_tensor(self.std, device=x.device)[:, None]
        return (x - m) / s

    def state(self) -> dict:
        return {"mean": np.asarray(self.mean).tolist(), "std": np.asarray(self.std).tolist()}

    @classmethod
    def from_state(cls, d: dict) -> "BandScaler":
        return cls(np.asarray(d["mean"], np.float32), np.asarray(d["std"], np.float32))


def device_auto(pref: str = "auto") -> torch.device:
    """CUDA > MPS > CPU."""
    if pref != "auto":
        return torch.device(pref)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")
