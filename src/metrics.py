"""Miary liczone globalnie po wszystkich pikselach zbioru.

Zamiast trzymać predykcje zbieramy dwa histogramy prawdopodobieństw (zmiana i tło). Z nich wychodzi
macierz pomyłek dla dowolnego progu, a więc i dobór progu, i krzywa precision-recall.
"""
from __future__ import annotations

import torch


def scores(tp: float, fp: float, fn: float, tn: float) -> dict:
    # czysty Python, łatwo sprawdzić ręcznie
    tp, fp, fn, tn = float(tp), float(fp), float(fn), float(tn)
    n = tp + fp + fn + tn
    precision = tp / (tp + fp) if tp + fp > 0 else 0.0
    recall = tp / (tp + fn) if tp + fn > 0 else 0.0
    f1 = 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn > 0 else 0.0
    iou = tp / (tp + fp + fn) if tp + fp + fn > 0 else 0.0
    oa = (tp + tn) / n if n > 0 else 0.0
    pe = ((tp + fp) * (tp + fn) + (fn + tn) * (fp + tn)) / (n * n) if n > 0 else 0.0
    kappa = (oa - pe) / (1 - pe) if pe < 1 else 0.0
    return {"precision": precision, "recall": recall, "f1": f1, "iou": iou, "oa": oa, "kappa": kappa,
            "tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn)}


class ThresholdHistogram:
    """Zlicza prawdopodobieństwa w n_bins przedziałach, osobno dla pikseli zmiany i tła."""

    def __init__(self, n_bins: int = 200, device: str | torch.device = "cpu"):
        self.n_bins = n_bins
        self.pos = torch.zeros(n_bins, dtype=torch.int64, device=device)
        self.neg = torch.zeros(n_bins, dtype=torch.int64, device=device)

    @torch.no_grad()
    def update(self, probs: torch.Tensor, target: torch.Tensor) -> None:
        idx = (probs.float().clamp(0, 1 - 1e-7) * self.n_bins).long().flatten()
        is_pos = (target > 0.5).flatten()
        self.pos += torch.bincount(idx[is_pos], minlength=self.n_bins).to(self.pos.device)
        self.neg += torch.bincount(idx[~is_pos], minlength=self.n_bins).to(self.neg.device)

    def _counts(self, k: int, pos, neg) -> dict:
        tp, fn = pos[k:].sum().item(), pos[:k].sum().item()
        fp, tn = neg[k:].sum().item(), neg[:k].sum().item()
        return {"threshold": k / self.n_bins, **scores(tp, fp, fn, tn)}

    def at(self, threshold: float) -> dict:
        k = min(max(int(round(threshold * self.n_bins)), 0), self.n_bins)
        return self._counts(k, self.pos.cpu(), self.neg.cpu())

    def sweep(self) -> list[dict]:
        pos, neg = self.pos.cpu(), self.neg.cpu()  # jedna kopia z GPU zamiast 199
        return [self._counts(k, pos, neg) for k in range(1, self.n_bins)]

    def best(self, key: str = "f1") -> dict:
        return max(self.sweep(), key=lambda r: r[key])
