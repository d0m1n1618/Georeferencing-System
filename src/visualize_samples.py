"""Przykładowe pary: T1 | T2 | maska | kontur maski na T2.

  python -m src.visualize_samples
  python -m src.visualize_samples --ids train_2 train_69 train_984
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd
from PIL import Image
from scipy import ndimage

from .config import load_config, resolve

OVERLAY = np.array([235, 104, 52], dtype=np.float32)  # pomarańczowy dobrze odcina się od zieleni i szarości


def pick_ids(splits_dir, per_subset=("train", "val", "test")) -> list[tuple[str, str]]:
    picks = []
    for s in per_subset:
        f = splits_dir / f"{s}.csv"
        if not f.exists():
            continue
        d = pd.read_csv(f, dtype={"id": str}).sort_values("change_frac")
        nz = d[d["change_frac"] > 0]
        chosen = [d.iloc[-1]["id"]]
        if len(nz):
            chosen.append(nz.iloc[len(nz) // 2]["id"])
        if (d["change_frac"] == 0).any():
            chosen.append(d[d["change_frac"] == 0].iloc[0]["id"])
        picks += [(s, i) for i in dict.fromkeys(chosen)]
    return picks


def contour_overlay(img: np.ndarray, mask: np.ndarray, alpha: float = 0.35) -> np.ndarray:
    out = img.astype(np.float32).copy()
    out[mask] = (1 - alpha) * out[mask] + alpha * OVERLAY
    edge = mask & ~ndimage.binary_erosion(mask, iterations=2)
    out[edge] = OVERLAY
    return out.clip(0, 255).astype(np.uint8)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--ids", nargs="*", help="identyfikatory, np. train_2")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    cfg = load_config(args.config)
    root = resolve(cfg["data"]["root"])
    splits_dir = resolve(cfg["data"]["splits_dir"])
    thr = cfg["data"]["mask_threshold"]

    allrows = pd.concat([pd.read_csv(splits_dir / f"{s}.csv", dtype={"id": str})
                         for s in ("train", "val", "test") if (splits_dir / f"{s}.csv").exists()])
    allrows = allrows.set_index("id")
    picks = [(allrows.loc[i, "subset"], i) for i in args.ids] if args.ids else pick_ids(splits_dir)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    n = len(picks)
    fig, axes = plt.subplots(n, 4, figsize=(6.5, 1.62 * n), squeeze=False)  # w pracy ok. 11,5 cm szerokości
    for row, (subset, i) in enumerate(picks):
        r = allrows.loc[i]
        a = np.asarray(Image.open(root / r["path_A"]).convert("RGB"))
        b = np.asarray(Image.open(root / r["path_B"]).convert("RGB"))
        lab = np.asarray(Image.open(root / r["path_label"]))
        m = (lab[..., 0] if lab.ndim == 3 else lab) > thr
        panels = [(a, "T1"), (b, "T2"), (m, "Maska zmian"), (contour_overlay(b, m), "Maska na T2")]
        for col, (img, title) in enumerate(panels):
            ax = axes[row, col]
            ax.imshow(img, cmap="gray" if img.ndim == 2 else None, interpolation="nearest")
            ax.set_xticks([]), ax.set_yticks([])
            if row == 0:
                ax.set_title(title, fontsize=10)
        zbior = {"train": "zbiór uczący", "val": "zbiór walidacyjny", "test": "zbiór testowy"}[subset]
        udzial = f"{r['change_frac'] * 100:.2f}".replace(".", ",")
        axes[row, 0].set_ylabel(f"{i}\n{zbior}\nzmiany: {udzial}%", fontsize=10)
    fig.tight_layout()
    out = resolve(args.out) if args.out else resolve(cfg["data"]["report_dir"]) / "fig_samples.png"
    fig.savefig(out, dpi=220)
    print(f"Zapisano {out}")


if __name__ == "__main__":
    main()
