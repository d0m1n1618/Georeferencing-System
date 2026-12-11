"""Modele: enkoder -> fuzja cech T1/T2 -> dekoder U-Net -> logit na piksel.

Warianty są w PRESETS. ef_unet, siam_unet_diff i siam_unet_conc odpowiadają FC-EF, FC-Siam-diff
i FC-Siam-conc (Daudt i in., 2018); siam_r34_* mają enkoder ResNet-34. Dekoder jest wspólny,
bo w fuzji "conc" splot 1x1 i tak sprowadza kanały do liczby z jednego terminu.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvBNReLU(nn.Sequential):
    def __init__(self, cin: int, cout: int, k: int = 3):
        super().__init__(
            nn.Conv2d(cin, cout, k, padding=k // 2, bias=False),
            nn.BatchNorm2d(cout),
            nn.ReLU(inplace=True),
        )


class DoubleConv(nn.Sequential):
    def __init__(self, cin: int, cout: int):
        super().__init__(ConvBNReLU(cin, cout), ConvBNReLU(cout, cout))


# enkodery zwracają listę map cech, od najwyższej rozdzielczości

class PlainEncoder(nn.Module):
    """Zwykły U-Net: 5 poziomów, skale od 1 do 1/16."""

    def __init__(self, in_ch: int = 3, base: int = 32):
        super().__init__()
        chs = [base * m for m in (1, 2, 4, 8, 16)]
        self.out_channels = chs
        self.stem = DoubleConv(in_ch, chs[0])
        self.downs = nn.ModuleList(
            nn.Sequential(nn.MaxPool2d(2), DoubleConv(chs[i], chs[i + 1])) for i in range(4)
        )

    def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
        feats = [self.stem(x)]
        for down in self.downs:
            feats.append(down(feats[-1]))
        return feats


class ResNetEncoder(nn.Module):
    """ResNet-34 z torchvision, skale od 1/2 do 1/32. Wagi ImageNet pobierają się za pierwszym razem."""

    def __init__(self, pretrained: bool = True):
        super().__init__()
        from torchvision.models import ResNet34_Weights, resnet34

        net = resnet34(weights=ResNet34_Weights.IMAGENET1K_V1 if pretrained else None)
        self.stem = nn.Sequential(net.conv1, net.bn1, net.relu)  # 64 kan., 1/2
        self.pool = net.maxpool
        self.layer1, self.layer2, self.layer3, self.layer4 = net.layer1, net.layer2, net.layer3, net.layer4
        self.out_channels = [64, 64, 128, 256, 512]

    def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
        f0 = self.stem(x)                  # 1/2
        f1 = self.layer1(self.pool(f0))    # 1/4
        f2 = self.layer2(f1)               # 1/8
        f3 = self.layer3(f2)               # 1/16
        f4 = self.layer4(f3)               # 1/32
        return [f0, f1, f2, f3, f4]


class Fusion(nn.Module):
    """diff: |Fa - Fb|, conc: [Fa, Fb] i splot 1x1 z powrotem do C kanałów."""

    def __init__(self, channels: list[int], mode: str = "diff"):
        super().__init__()
        if mode not in ("diff", "conc"):
            raise ValueError(f"Nieznana fuzja: {mode}")
        self.mode = mode
        if mode == "conc":
            self.reduce = nn.ModuleList(ConvBNReLU(2 * c, c, k=1) for c in channels)

    def forward(self, fa: list[torch.Tensor], fb: list[torch.Tensor]) -> list[torch.Tensor]:
        if self.mode == "diff":
            return [torch.abs(a - b) for a, b in zip(fa, fb)]
        return [r(torch.cat([a, b], dim=1)) for r, a, b in zip(self.reduce, fa, fb)]


class UNetDecoder(nn.Module):
    def __init__(self, enc_channels: list[int], dec_channels: tuple[int, ...] = (256, 128, 64, 32)):
        super().__init__()
        assert len(dec_channels) == len(enc_channels) - 1
        self.blocks = nn.ModuleList()
        cin = enc_channels[-1]
        for skip_c, cout in zip(reversed(enc_channels[:-1]), dec_channels):
            self.blocks.append(DoubleConv(cin + skip_c, cout))
            cin = cout
        self.refine = ConvBNReLU(cin, cin)  # jeszcze jeden splot już w pełnej rozdzielczości
        self.head = nn.Conv2d(cin, 1, kernel_size=1)

    def forward(self, feats: list[torch.Tensor], out_size: tuple[int, int]) -> torch.Tensor:
        x = feats[-1]
        for block, skip in zip(self.blocks, reversed(feats[:-1])):
            x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
            x = block(torch.cat([x, skip], dim=1))
        if x.shape[-2:] != out_size:  # ResNet nie ma mapy w pełnej rozdzielczości, najwyższa to 1/2
            x = F.interpolate(x, size=out_size, mode="bilinear", align_corners=False)
        return self.head(self.refine(x))


class ChangeDetectionNet(nn.Module):
    def __init__(self, architecture: str = "siamese", encoder: str = "resnet34",
                 fusion: str = "diff", pretrained: bool = True, base: int = 32):
        super().__init__()
        if architecture not in ("early", "siamese"):
            raise ValueError(f"Nieznana architektura: {architecture}")
        self.architecture = architecture
        in_ch = 6 if architecture == "early" else 3
        if encoder == "plain":
            self.encoder = PlainEncoder(in_ch=in_ch, base=base)
        elif encoder == "resnet34":
            if architecture == "early":
                raise ValueError("Wczesna fuzja z ResNet-34 nie jest obsługiwana (wagi ImageNet są dla 3 kanałów)")
            self.encoder = ResNetEncoder(pretrained=pretrained)
        else:
            raise ValueError(f"Nieznany enkoder: {encoder}")
        ch = self.encoder.out_channels
        self.fusion = Fusion(ch, fusion) if architecture == "siamese" else None
        self.decoder = UNetDecoder(ch)
        self.config = {"architecture": architecture, "encoder": encoder, "fusion": fusion,
                       "pretrained": pretrained, "base": base}

    def forward(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        size = a.shape[-2:]
        if self.architecture == "early":
            feats = self.encoder(torch.cat([a, b], dim=1))
        else:
            # A i B jednym batchem przez ten sam enkoder, potem podział na pół
            fab = self.encoder(torch.cat([a, b], dim=0))
            n = a.shape[0]
            feats = self.fusion([f[:n] for f in fab], [f[n:] for f in fab])
        return self.decoder(feats, size)


PRESETS: dict[str, dict] = {
    "ef_unet":               dict(architecture="early",   encoder="plain",    fusion="diff", pretrained=False),
    "siam_unet_diff":        dict(architecture="siamese", encoder="plain",    fusion="diff", pretrained=False),
    "siam_unet_conc":        dict(architecture="siamese", encoder="plain",    fusion="conc", pretrained=False),
    "siam_r34_diff":         dict(architecture="siamese", encoder="resnet34", fusion="diff", pretrained=True),
    "siam_r34_conc":         dict(architecture="siamese", encoder="resnet34", fusion="conc", pretrained=True),
    "siam_r34_diff_scratch": dict(architecture="siamese", encoder="resnet34", fusion="diff", pretrained=False),
}


def build_model(name: str, **overrides) -> ChangeDetectionNet:
    if name not in PRESETS:
        raise KeyError(f"Nieznany model '{name}'. Dostępne: {', '.join(PRESETS)}")
    return ChangeDetectionNet(**{**PRESETS[name], **overrides})


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
