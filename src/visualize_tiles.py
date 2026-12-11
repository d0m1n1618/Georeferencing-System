"""Rysunek okna przesuwnego: kafle i wagi wzdłuż wiersza, z tych samych funkcji co predict.py.
Tło to T2 z Borówna przeskalowany do 0,5 m/piksel.

  python -m src.visualize_tiles
  python -m src.visualize_tiles --t2 <plik GeoTIFF> --out outputs/rysunki/okno_przesuwne.png
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

from . import geo  # noqa: E402
from .predict import blend_weights, tile_origins  # noqa: E402

COLORS = ["#1f77b4", "#d62728", "#2ca02c", "#ff7f0e"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--t2", default="data/geoportal/borowno/T2_2025-07-02.tif")
    ap.add_argument("--tile", type=int, default=1024)
    ap.add_argument("--overlap", type=int, default=128)
    ap.add_argument("--out", default="outputs/rysunki/okno_przesuwne.png")
    args = ap.parse_args()
    t, o = args.tile, args.overlap

    r = geo.read_image(args.t2)
    img = geo.rescale(r.image, geo.scale_factor(r.gsd))
    h, w = img.shape[:2]
    rows, cols = tile_origins(h, t, o), tile_origins(w, t, o)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9, 3.9), gridspec_kw={"width_ratios": [1, 1.4]})

    # lewy panel: obraz i kafle; ramki lekko wcięte, żeby wspólne krawędzie się nie zlewały
    ax1.imshow(img)
    for k, (y, x) in enumerate((y, x) for y in rows for x in cols):
        c, d = COLORS[k % len(COLORS)], 8 * (k % 4)
        ax1.add_patch(Rectangle((x + d, y + d), t - 2 * d, t - 2 * d, fill=False, ec=c, lw=2.2))
        left, top = x + t / 2 < w / 2, y + t / 2 < h / 2   # numer w narożniku od strony brzegu obrazu
        ax1.text(x + 40 if left else x + t - 40, y + 40 if top else y + t - 40, str(k + 1),
                 ha="left" if left else "right", va="top" if top else "bottom",
                 color="white", fontsize=11, fontweight="bold",
                 bbox={"facecolor": c, "edgecolor": "none", "pad": 2})
    ticks_x = sorted({0, w, *cols, *(c + t for c in cols)})
    ticks_y = sorted({0, h, *rows, *(r_ + t for r_ in rows)})
    ax1.set_xticks(ticks_x)
    ax1.set_yticks(ticks_y)
    ax1.tick_params(labelsize=10)
    ax1.set_title(f"Obraz {w} × {h} px ({geo.pl(geo.MODEL_GSD)} m/piksel),\nkafle {t} × {t} px", fontsize=12)

    # prawy panel: wagi kafli z kolejnych kolumn wzdłuż jednego wiersza obrazu
    ramp = blend_weights(t, t, o)[t // 2]   # środkowy wiersz kafla = profil wagi w poziomie
    total = np.zeros(w)
    xs = np.arange(w)
    for k, x in enumerate(cols):
        wk = np.zeros(w)
        wk[x:x + t] = ramp
        total += wk
        ax2.plot(xs[x:x + t], ramp, color=COLORS[k], lw=2, label=f"waga kafla {k + 1}")
    first = np.zeros(w)
    first[cols[0]:cols[0] + t] = ramp
    ax2.plot(xs, first / total, color="black", lw=1.2, ls="--", label="udział kafla 1 w wyniku")
    for x0, x1 in zip(cols[1:], (c + t for c in cols[:-1])):
        ax2.axvspan(x0, x1, color="0.85", zorder=0)
        ax2.text((x0 + x1) / 2, 0.2, f"zakładka\n{x1 - x0} px", ha="center", va="center", fontsize=11)
    ax2.annotate("", xy=(0, 1.08), xytext=(o, 1.08), arrowprops={"arrowstyle": "<->", "lw": 1})
    ax2.text(o + 25, 1.08, f"{o} px", ha="left", va="center", fontsize=10)
    ax2.set_xlim(0, w)
    ax2.set_ylim(0, 1.22)
    ax2.set_xticks(ticks_x)
    ax2.set_yticks([0, 0.5, 1])
    ax2.set_yticklabels(["0", "0,5", "1"])
    ax2.tick_params(labelsize=10)
    ax2.set_xlabel("kolumna obrazu [px]", fontsize=11)
    ax2.set_ylabel("waga", fontsize=11)
    ax2.set_title("Wagi kafli wzdłuż wiersza obrazu", fontsize=12)
    ax2.legend(fontsize=10, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.17))

    fig.tight_layout()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=220, bbox_inches="tight")
    print("zapisano", args.out)


if __name__ == "__main__":
    main()
