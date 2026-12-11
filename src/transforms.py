"""Augmentacja pary (T1, T2) i maski, na tablicach NumPy uint8.

Wycinek, odbicia i obroty o 90° są wspólne dla T1, T2 i maski. Zmiany radiometryczne losujemy
osobno dla T1 i T2. Zamiana T1 z T2 jest dopuszczalna, bo maska LEVIR-CD+ nie mówi o kierunku zmiany.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class PairAugment:
    patch_size: int | None = 256      # None = bez wycinania
    hflip: float = 0.5
    vflip: float = 0.5
    rot90: bool = True
    swap_ab: float = 0.0
    photometric: dict = field(default_factory=lambda: {"p": 0.5, "brightness": 0.1, "contrast": 0.1})

    @classmethod
    def from_config(cls, cfg: dict) -> "PairAugment":
        a = cfg.get("augment", {})
        return cls(patch_size=cfg["loader"]["patch_size"], hflip=a.get("hflip", 0.5),
                   vflip=a.get("vflip", 0.5), rot90=a.get("rot90", True),
                   swap_ab=a.get("swap_ab", 0.0), photometric=a.get("photometric") or {"p": 0.0})

    def __call__(self, a: np.ndarray, b: np.ndarray, m: np.ndarray, rng: np.random.Generator):
        if self.patch_size:
            a, b, m = random_crop(a, b, m, self.patch_size, rng)
        if rng.random() < self.hflip:
            a, b, m = a[:, ::-1], b[:, ::-1], m[:, ::-1]
        if rng.random() < self.vflip:
            a, b, m = a[::-1], b[::-1], m[::-1]
        if self.rot90:
            k = int(rng.integers(0, 4))
            if k:
                a, b, m = (np.rot90(x, k, axes=(0, 1)) for x in (a, b, m))
        if rng.random() < self.swap_ab:
            a, b = b, a
        p = self.photometric
        if p and p.get("p", 0) > 0:
            a = photometric(a, rng, p) if rng.random() < p["p"] else a
            b = photometric(b, rng, p) if rng.random() < p["p"] else b
        return np.ascontiguousarray(a), np.ascontiguousarray(b), np.ascontiguousarray(m)


def random_crop(a, b, m, size: int, rng: np.random.Generator):
    h, w = m.shape[:2]
    if size > h or size > w:
        raise ValueError(f"patch_size={size} większy niż obraz {h}x{w}")
    y = int(rng.integers(0, h - size + 1))
    x = int(rng.integers(0, w - size + 1))
    sl = (slice(y, y + size), slice(x, x + size))
    return a[sl], b[sl], m[sl]


def photometric(img: np.ndarray, rng: np.random.Generator, p: dict) -> np.ndarray:
    """Jasność, kontrast, gamma, barwa i zamglenie; brak klucza w p = wyłączone.

    gamma 0.3 -> gamma z [1/1.3, 1.3]; color 0.06 -> +-6% osobno dla R, G, B;
    zamglenie wg modelu I = J(1 - t) + A t, A to jasnoszare światło atmosferyczne.
    """
    x = img.astype(np.float32) / 255.0
    if p.get("gamma"):
        g = float(np.exp(rng.uniform(-np.log1p(p["gamma"]), np.log1p(p["gamma"]))))
        x = np.power(np.clip(x, 0.0, 1.0), g)
    if p.get("color"):
        x = x * (1.0 + rng.uniform(-p["color"], p["color"], size=(1, 1, x.shape[2]))).astype(np.float32)
    br = 1.0 + rng.uniform(-p.get("brightness", 0.0), p.get("brightness", 0.0))
    ct = 1.0 + rng.uniform(-p.get("contrast", 0.0), p.get("contrast", 0.0))
    mean = x.mean(axis=(0, 1), keepdims=True)
    x = (x - mean) * ct + mean * br
    if p.get("haze_max") and rng.random() < p.get("haze_p", 0.0):
        t = rng.uniform(0.0, p["haze_max"])
        airlight = rng.uniform(0.75, 0.95) * (1.0 + rng.uniform(-0.03, 0.03, size=(1, 1, x.shape[2])))
        x = x * (1.0 - t) + airlight * t
    return (np.clip(x, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)


def tile_origins(size: int, patch: int, stride: int | None = None) -> list[int]:
    """Początki kafli pokrywających cały odcinek; ostatni dosunięty do krawędzi, żeby rozmiar był stały."""
    stride = max(1, stride or patch)
    if patch >= size:
        return [0]
    starts = list(range(0, size - patch + 1, stride))
    if starts[-1] != size - patch:
        starts.append(size - patch)
    return starts
