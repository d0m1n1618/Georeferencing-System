"""Straty dla maski zmian: bce, dice (Milletari i in., 2016), bce_dice, focal (Lin i in., 2017).

Dice liczymy dla całego batcha naraz, więc wycinek bez zmian nie daje dzielenia przez zero.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class DiceLoss(nn.Module):
    def __init__(self, eps: float = 1.0):
        super().__init__()
        self.eps = eps

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        p = torch.sigmoid(logits.float())
        t = target.float()
        inter = (p * t).sum()
        return 1.0 - (2.0 * inter + self.eps) / (p.sum() + t.sum() + self.eps)


class FocalLoss(nn.Module):
    def __init__(self, alpha: float = 0.25, gamma: float = 2.0):
        super().__init__()
        self.alpha, self.gamma = alpha, gamma

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        logits, t = logits.float(), target.float()
        bce = F.binary_cross_entropy_with_logits(logits, t, reduction="none")
        p = torch.sigmoid(logits)
        p_t = p * t + (1 - p) * (1 - t)
        a_t = self.alpha * t + (1 - self.alpha) * (1 - t)
        return (a_t * (1 - p_t) ** self.gamma * bce).mean()


class CombinedLoss(nn.Module):
    def __init__(self, name: str = "bce_dice", bce_weight: float = 1.0, dice_weight: float = 1.0,
                 pos_weight: float | None = None, focal_alpha: float = 0.25, focal_gamma: float = 2.0):
        super().__init__()
        if name not in ("bce", "dice", "bce_dice", "focal"):
            raise ValueError(f"Nieznana strata: {name}")
        self.name = name
        self.bce_w, self.dice_w = bce_weight, dice_weight
        pw = torch.tensor([pos_weight]) if pos_weight else None
        self.register_buffer("pos_weight", pw, persistent=False)
        self.dice = DiceLoss()
        self.focal = FocalLoss(focal_alpha, focal_gamma)

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        # Logity rzutujemy na float32 - pod autocast przychodzą jako float16
        if self.name == "focal":
            return self.focal(logits, target)
        loss = 0.0
        if self.name in ("bce", "bce_dice"):
            loss = loss + self.bce_w * F.binary_cross_entropy_with_logits(
                logits.float(), target.float(), pos_weight=self.pos_weight)
        if self.name in ("dice", "bce_dice"):
            loss = loss + self.dice_w * self.dice(logits, target)
        return loss


def build_loss(cfg: dict) -> CombinedLoss:
    c = cfg["loss"]
    return CombinedLoss(c["name"], c.get("bce_weight", 1.0), c.get("dice_weight", 1.0),
                        c.get("pos_weight"), c.get("focal_alpha", 0.25), c.get("focal_gamma", 2.0))
