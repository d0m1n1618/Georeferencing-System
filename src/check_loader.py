"""Sprawdzenie DataLoadera przed uczeniem: kształty, zakresy, maska 0/1, szybkość wczytywania.
Rysunek próbek po augmentacji trzeba obejrzeć - czy maska dalej leży na budynkach.

    python -m src.check_loader
"""
from __future__ import annotations

import argparse
import time

import numpy as np
import torch

from .config import load_config, resolve
from .dataset import build_loader
from .visualize_samples import contour_overlay


def denorm(t: torch.Tensor, ds) -> np.ndarray:
    x = (t * ds.std + ds.mean).clamp(0, 1)
    return (x.permute(1, 2, 0).numpy() * 255).astype(np.uint8)


def describe(name: str, batch: dict) -> None:
    a, b, m = batch["A"], batch["B"], batch["mask"]
    print(f"[{name}] A {tuple(a.shape)} {a.dtype}  B {tuple(b.shape)}  mask {tuple(m.shape)} {m.dtype}")
    print(f"        A min/max {a.min():.2f}/{a.max():.2f}  śr. {a.mean():.3f}  std {a.std():.3f}")
    print(f"        maska: wartości {torch.unique(m).tolist()}  udział zmian w batchu {m.mean() * 100:.2f}%")
    assert a.shape == b.shape and a.shape[1] == 3, "zły kształt obrazów"
    assert m.shape[1] == 1 and m.shape[2:] == a.shape[2:], "maska nie pasuje do obrazów"
    assert set(torch.unique(m).tolist()) <= {0.0, 1.0}, "maska nie jest binarna 0/1"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--n-batches", type=int, default=10)
    args = ap.parse_args()
    cfg = load_config(args.config)
    torch.manual_seed(0)

    loaders = {"train": build_loader("train", cfg), "val": build_loader("val", cfg)}
    for name, dl in loaders.items():
        print(f"{name}: {len(dl.dataset)} próbek, {len(dl)} batchy (batch_size={dl.batch_size})")

    batches = {}
    for name, dl in loaders.items():
        t0 = time.time()
        for k, batch in enumerate(dl):
            if k == 0:
                batches[name] = batch
                describe(name, batch)
            if k + 1 >= args.n_batches:
                break
        dt = time.time() - t0
        print(f"[{name}] {min(args.n_batches, len(dl))} batchy w {dt:.1f} s "
              f"({dt / min(args.n_batches, len(dl)):.2f} s/batch)")

    # Czy po odbiciach i obrotach maska dalej trafia w zmiany widoczne na T1/T2?
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ds = loaders["train"].dataset
    batch = batches["train"]
    n = min(4, batch["A"].shape[0])
    fig, axes = plt.subplots(n, 3, figsize=(9, 3 * n), squeeze=False)
    for r in range(n):
        a, b = denorm(batch["A"][r], ds), denorm(batch["B"][r], ds)
        m = batch["mask"][r, 0].numpy().astype(bool)
        for c, (img, t) in enumerate([(a, "T1 po augmentacji"), (b, "T2 po augmentacji"),
                                      (contour_overlay(b, m), "maska na T2")]):
            axes[r, c].imshow(img)
            axes[r, c].set_xticks([]), axes[r, c].set_yticks([])
            if r == 0:
                axes[r, c].set_title(t, fontsize=10)
        axes[r, 0].set_ylabel(batch["id"][r], fontsize=9)
    fig.tight_layout()
    out = resolve(cfg["data"]["report_dir"]) / "fig_loader_batch.png"
    fig.savefig(out, dpi=110)
    print(f"OK. Rysunek kontrolny: {out}")


if __name__ == "__main__":
    main()
