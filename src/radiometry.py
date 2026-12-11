"""E5: średnia i odchylenie każdego kanału T1 dopasowane do T2 (mean-std, Yuan i Elvidge, 1996).

Odrzucone, bo pogarszało wykrywanie zaniku; zostało tylko jako src.evaluate --match-colors.
Normalizacja jest liniowa, więc można to robić na już znormalizowanych tensorach.
"""
from __future__ import annotations


def match_mean_std(x, ref, eps: float = 1e-6):
    mx, sx = x.mean(dim=(2, 3), keepdim=True), x.std(dim=(2, 3), keepdim=True)
    mr, sr = ref.mean(dim=(2, 3), keepdim=True), ref.std(dim=(2, 3), keepdim=True)
    return (x - mx) / (sx + eps) * sr + mr
