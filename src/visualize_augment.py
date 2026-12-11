"""Rysunek silnej augmentacji radiometrycznej (E6): oryginał i kilka losowań photometric_strong.

  python -m src.visualize_augment --id train_710 --out outputs/rysunki/augmentacja_e13.png
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd
from PIL import Image

from .config import load_config, resolve
from .transforms import photometric


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--id", default="train_710", help="identyfikator pary (dowolny podzbiór)")
    ap.add_argument("--n", type=int, default=4, help="liczba losowych wariantów")
    ap.add_argument("--crop", type=int, default=512, help="bok wycinka ze środka obrazu [px]")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="outputs/rysunki/augmentacja_e13.png")
    args = ap.parse_args()

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    dcfg = load_config(resolve("configs/data.yaml"))
    root = resolve(dcfg["data"]["root"])
    row = None
    for s in ("train", "val", "test"):
        d = pd.read_csv(resolve(dcfg["data"]["splits_dir"]) / f"{s}.csv", dtype={"id": str})
        if (d["id"] == args.id).any():
            row = d[d["id"] == args.id].iloc[0]
            break
    if row is None:
        raise SystemExit(f"Nie znaleziono pary {args.id}")
    imgs = [np.array(Image.open(root / row[k]).convert("RGB")) for k in ("path_A", "path_B")]
    h, w = imgs[0].shape[:2]
    c = min(args.crop, h, w)
    y0, x0 = (h - c) // 2, (w - c) // 2
    imgs = [im[y0:y0 + c, x0:x0 + c] for im in imgs]
    prof = dict(dcfg["photometric_strong"], p=1.0)
    rng = np.random.default_rng(args.seed)

    fig, axes = plt.subplots(2, args.n + 1, figsize=(1.5 * (args.n + 1), 3.2))
    for r, (name, im) in enumerate(zip(("T1", "T2"), imgs)):
        axes[r, 0].imshow(im)
        axes[r, 0].set_title(f"{name} – oryginał", fontsize=10)
        for k in range(args.n):
            axes[r, k + 1].imshow(photometric(im, rng, prof))
            axes[r, k + 1].set_title(f"{name} – wariant {k + 1}", fontsize=10)
    for ax in axes.flat:
        ax.axis("off")
    fig.tight_layout()
    out = resolve(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=250, bbox_inches="tight")
    print("Zapisano", out)


if __name__ == "__main__":
    main()
