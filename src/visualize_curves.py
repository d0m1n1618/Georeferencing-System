"""Krzywe uczenia kilku przebiegów na jednym rysunku - przebiegi E6 uczone przez 240 epok (rozdział 6.5).

Cienka linia to wartości z każdej epoki, gruba - średnia krocząca z 10 epok. Punkt oznacza epokę
z najwyższym F1 na walidacji, czyli wagi zapisane w best.pt.

  python -m src.visualize_curves
"""
from __future__ import annotations

import argparse
import re

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.ticker import FuncFormatter

from .config import resolve

RUNS = ["runs/siam_r34_conc_p512_e240_noes_swap0.5_photo_s42_20261210_0205",
        "runs/siam_r34_conc_p512_e240_noes_swap0.5_photo_s1_20261210_0525",
        "runs/siam_r34_conc_p512_e240_noes_swap0.5_photo_s2_20261210_1104"]
COLORS = ["#2a78d6", "#eb6834", "#1baf7a"]  # te same kolory co na pozostałych wykresach w pracy
STYLES = ["-", "--", ":"]  # druga cecha linii, żeby rozróżnić przebiegi także w druku czarno-białym


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="+", default=RUNS)
    ap.add_argument("--out", default="outputs/rysunki/krzywe_uczenia_e240.png")
    args = ap.parse_args()

    comma = FuncFormatter(lambda x, _: f"{x:.2f}".replace(".", ","))
    fig, axes = plt.subplots(1, 2, figsize=(7, 3.1))
    for run, color, style in zip(args.runs, COLORS, STYLES):
        h = pd.read_csv(resolve(run) / "history.csv")
        seed = re.search(r"_s(\d+)_", run).group(1)
        best = h["val_f1"].idxmax()
        label = f"ziarno {seed} (wagi z epoki {h['epoch'][best]})"
        for ax, col in zip(axes, ["val_loss", "val_f1"]):
            smooth = h[col].rolling(10, center=True, min_periods=5).mean()
            ax.plot(h["epoch"], h[col], color=color, lw=0.6, alpha=0.3)
            ax.plot(h["epoch"], smooth, color=color, lw=2, ls=style, label=label)
            y = smooth[best] if col == "val_loss" else h[col][best]
            ax.plot(h["epoch"][best], y, "o", color=color, ms=6, mec="white", mew=1.2, zorder=5)

    axes[0].set_title("Strata na zbiorze walidacyjnym", fontsize=10)
    axes[0].set_ylim(0.165, 0.235)
    axes[1].set_title("$F_1$ na zbiorze walidacyjnym (próg 0,5)", fontsize=10)
    axes[1].set_ylim(0.895, 0.925)
    for ax in axes:
        ax.set_xlim(0, 242)
        ax.set_xticks(range(0, 241, 40))
        ax.set_xlabel("Epoka")
        ax.yaxis.set_major_formatter(comma)
        ax.grid(alpha=0.25)
        ax.spines[["top", "right"]].set_visible(False)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False, fontsize=8, handlelength=2.6)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    out = resolve(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=200)
    print(f"Zapisano {out}")


if __name__ == "__main__":
    main()
