"""V2 modelleri: 5 sınıflı özel CNN, ResNet18 aktarım öğrenmesi, V1 autoencoder (yeniden kullanım)."""
from __future__ import annotations

import torch
from torch import nn

from src.models import ConvAutoencoder  # noqa: F401  (V1 mimarisi, değişmeden)

N_CLASSES = 5


class SpecCNN(nn.Module):
    """1×128×128 → Conv(32)+BN+ReLU+MaxPool → Conv(64)+BN+ReLU+MaxPool → Conv(128)+BN+ReLU → GAP
    → Linear(64)+ReLU+Dropout(0.3) → Linear(5). Çıkış ham logit (softmax yok)."""

    def __init__(self, n_classes: int = N_CLASSES, dropout: float = 0.3):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(inplace=True), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(inplace=True), nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(inplace=False),  # Grad-CAM kancası için yerinde değil
        )
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.embed = nn.Sequential(nn.Flatten(), nn.Linear(128, 64), nn.ReLU(inplace=True))
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(64, n_classes)

    def forward(self, x, return_embedding: bool = False):
        e = self.embed(self.pool(self.features(x)))
        logits = self.head(self.drop(e))
        return (logits, e) if return_embedding else logits

    @property
    def cam_layer(self) -> nn.Module:     # Grad-CAM için son evrişim bloğu (ReLU çıkışı)
        return self.features[-1]


class SpecResNet18(nn.Module):
    """ImageNet ön eğitimli ResNet18; tek kanallı spektrogram 3 kanala kopyalanır (ilk katman ağırlıkları korunur)."""

    def __init__(self, n_classes: int = N_CLASSES, pretrained: bool = True):
        super().__init__()
        from torchvision.models import ResNet18_Weights, resnet18
        self.weights_name = "IMAGENET1K_V1" if pretrained else None
        self.net = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)
        self.net.fc = nn.Identity()
        self.head = nn.Linear(512, n_classes)

    def forward(self, x, return_embedding: bool = False):
        e = self.net(x.expand(-1, 3, -1, -1))
        logits = self.head(e)
        return (logits, e) if return_embedding else logits

    def backbone_parameters(self):
        return self.net.parameters()

    @property
    def cam_layer(self) -> nn.Module:
        return self.net.layer4


def build_classifier(name: str, pretrained: bool = True) -> nn.Module:
    if name == "cnn":
        return SpecCNN()
    if name == "resnet18":
        return SpecResNet18(pretrained=pretrained)
    raise ValueError(name)


def count_params(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters() if p.requires_grad)


def grad_cam(model: nn.Module, x: torch.Tensor, cls: torch.Tensor | None = None) -> torch.Tensor:
    """(B,1,H,W) → (B,H,W) [0,1] Grad-CAM ısı haritası (açıklama amaçlı; arıza yerinin kanıtı değildir)."""
    acts, grads = {}, {}
    layer = model.cam_layer
    h1 = layer.register_forward_hook(lambda m, i, o: acts.__setitem__("a", o))
    h2 = layer.register_full_backward_hook(lambda m, gi, go: grads.__setitem__("g", go[0]))
    try:
        model.zero_grad(set_to_none=True)
        x = x.clone().requires_grad_(True)
        logits = model(x)
        if cls is None:
            cls = logits.argmax(1)
        logits.gather(1, cls[:, None]).sum().backward()
        a, g = acts["a"], grads["g"]
        w = g.mean(dim=(2, 3), keepdim=True)
        cam = torch.relu((w * a).sum(1, keepdim=True))
        cam = nn.functional.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)[:, 0]
        cam = cam / cam.flatten(1).amax(1).clamp_min(1e-8)[:, None, None]
    finally:
        h1.remove()
        h2.remove()
        model.zero_grad(set_to_none=True)
    return cam.detach()
