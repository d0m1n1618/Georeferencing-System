"""Podział train / val / test (stałe ziarno).

test to oficjalny test LEVIR-CD+. val to 15% oficjalnego train, losowane w grupach według udziału
zmian. Dzielimy całe obrazy, przed cięciem na kafle. Normalizację liczymy tylko z train
(potrzebny wcześniej src.data_check bez --skip-rgb).
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

from .config import load_config, resolve

COLS = ["id", "subset", "official_split", "path_A", "path_B", "path_label",
        "change_frac", "n_objects"]


def stratified_val(train: pd.DataFrame, frac: float, n_bins: int, seed: int) -> pd.Series:
    """True dla wierszy, które idą do walidacji."""
    rng = np.random.default_rng(seed)
    bins = pd.Series(0, index=train.index)
    nz = train["change_frac"] > 0
    if n_bins > 1 and nz.sum() >= n_bins - 1:
        bins[nz] = pd.qcut(train.loc[nz, "change_frac"], q=n_bins - 1, labels=False) + 1
    is_val = pd.Series(False, index=train.index)
    for b in sorted(bins.unique()):
        idx = train.index[bins == b].to_numpy()
        idx = idx[np.argsort([int(i.split("_")[-1]) if i.split("_")[-1].isdigit() else 0
                              for i in train.loc[idx, "id"]])]  # stała kolejność przed losowaniem
        k = int(round(len(idx) * frac))
        is_val[rng.permutation(idx)[:k]] = True
    return is_val


def norm_stats(df: pd.DataFrame) -> dict | None:
    need = [f"{t}_{s}_{c}" for t in "AB" for s in ("mean", "sqmean") for c in "RGB"]
    if not all(c in df for c in need) or df[need].isna().any().any():
        return None
    out = {}
    for name, tags in (("AB", "AB"), ("A", "A"), ("B", "B")):
        mean, std = [], []
        for c in "RGB":
            m = np.mean([df[f"{t}_mean_{c}"].mean() for t in tags])
            sq = np.mean([df[f"{t}_sqmean_{c}"].mean() for t in tags])
            mean.append(float(m))
            std.append(float(np.sqrt(max(sq - m * m, 1e-12))))
        out[name] = {"mean": mean, "std": std}
    out["note"] = "Statystyki z podzbioru train (po wydzieleniu val), skala [0,1], kolejność RGB."
    return out


def make_figure(splits: dict[str, pd.DataFrame], out_png) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    colors = {"train": "#2a78d6", "val": "#1baf7a", "test": "#eb6834"}
    names = list(splits)
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6))
    n = [len(splits[s]) for s in names]
    g = [splits[s]["change_px_global"].iloc[0] * 100 for s in names]
    for ax, vals, title, fmt in ((axes[0], n, "Liczba par obrazów", "{:.0f}"),
                                 (axes[1], g, "Globalny udział pikseli zmian [%]", "{:.2f}")):
        bars = ax.bar(names, vals, color=[colors[s] for s in names], width=0.6)
        for b, v in zip(bars, vals):
            ax.annotate(fmt.format(v), (b.get_x() + b.get_width() / 2, v),
                        ha="center", va="bottom", fontsize=9, xytext=(0, 2), textcoords="offset points")
        ax.set_title(title, fontsize=10)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=0.25)
    fig.suptitle("Podział LEVIR-CD+ na train / val / test", fontsize=11)
    fig.tight_layout()
    fig.savefig(out_png, dpi=150)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None)
    args = ap.parse_args()
    cfg = load_config(args.config)
    report_dir = resolve(cfg["data"]["report_dir"])
    out = resolve(cfg["data"]["splits_dir"])
    out.mkdir(parents=True, exist_ok=True)
    sc = cfg["split"]

    df = pd.read_csv(report_dir / "per_image.csv", dtype={"id": str})
    df = df.rename(columns={"split": "official_split"})
    bad = df[(df["path_A"].isna()) | (df["path_B"].isna()) | (df["path_label"].isna())]
    if len(bad):
        print(f"Pomijam {len(bad)} niekompletnych trójek: {bad['id'].tolist()[:10]}")
        df = df.drop(bad.index)

    train_all = df[df["official_split"] == "train"].copy()
    test = df[df["official_split"] == "test"].copy()
    is_val = stratified_val(train_all, sc["val_fraction"], sc["n_bins"], sc["seed"])
    train_all["subset"] = np.where(is_val, "val", "train")
    test["subset"] = "test"
    parts = {"train": train_all[~is_val], "val": train_all[is_val], "test": test}

    summary = {"seed": sc["seed"], "val_fraction": sc["val_fraction"], "n_bins": sc["n_bins"], "subsets": {}}
    for name, d in parts.items():
        d = d.copy()
        d["change_px_global"] = d["change_px"].sum() / (d["label_w"] * d["label_h"]).sum()
        parts[name] = d
        d[COLS].to_csv(out / f"{name}.csv", index=False)
        summary["subsets"][name] = {
            "n_images": int(len(d)),
            "n_empty": int((d["change_px"] == 0).sum()),
            "mean_change_frac": float(d["change_frac"].mean()),
            "global_change_frac": float(d["change_px_global"].iloc[0]),
        }
    assert not set(parts["train"]["id"]) & set(parts["val"]["id"]), "train i val się nakładają!"
    assert not set(parts["train"]["id"]) & set(parts["test"]["id"]), "train i test się nakładają!"

    stats = norm_stats(parts["train"])
    if stats:
        (out / "norm_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
        summary["norm_stats"] = "norm_stats.json"
    else:
        summary["norm_stats"] = None
        print("Brak statystyk RGB (data_check z --skip-rgb?) - norm_stats.json nie został zapisany.")

    (out / "split_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    make_figure(parts, report_dir / "fig_split_balance.png")
    print(json.dumps(summary["subsets"], indent=2))
    print(f"Zapisano: {out}")


if __name__ == "__main__":
    main()
