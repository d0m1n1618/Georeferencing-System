"""Kontrola LEVIR-CD+ przed uczeniem: komplet plików, rozmiary, wartości masek, piksele i obiekty zmian,
średnie kanałów RGB (potrzebne make_splits do normalizacji). Wyniki w outputs/data_report/.

  python -m src.data_check
  python -m src.data_check --skip-rgb      # bez czytania obrazów RGB, szybciej
  python -m src.data_check --plots-only    # wykresy z zapisanych per_image.csv i objects.csv
"""
from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from scipy import ndimage

from .config import load_config, resolve

SPLITS = ("train", "test")
SUBDIRS = ("A", "B", "label")
PIXEL_AREA_M2 = 0.5 * 0.5  # autorzy podają 0,5 m/piksel

# Ten sam kolor podzbioru na wszystkich wykresach
COLORS = {"train": "#2a78d6", "val": "#1baf7a", "test": "#eb6834"}
NAZWY = {"train": "zbiór uczący", "val": "zbiór walidacyjny", "test": "zbiór testowy"}


def natural_key(name: str):
    return [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", name)]


def list_pngs(folder: Path) -> dict[str, Path]:
    if not folder.is_dir():
        return {}
    return {p.stem: p for p in folder.iterdir()
            if p.suffix.lower() == ".png" and not p.name.startswith("._")}


def scan_structure(root: Path) -> tuple[list[dict], list[str]]:
    """Zwraca listę rekordów (split, id, ścieżki) i listę problemów strukturalnych."""
    records, problems = [], []
    seen_ids: dict[str, str] = {}
    for split in SPLITS:
        files = {d: list_pngs(root / split / d) for d in SUBDIRS}
        if not any(files.values()):
            problems.append(f"Brak katalogu lub plików: {root / split}")
            continue
        ids = sorted(set().union(*[set(f) for f in files.values()]), key=natural_key)
        for i in ids:
            missing = [d for d in SUBDIRS if i not in files[d]]
            if missing:
                problems.append(f"{split}/{i}: brak pliku w {missing}")
            if i in seen_ids:
                problems.append(f"Identyfikator {i} występuje w {seen_ids[i]} i {split} (przeciek?)")
            seen_ids[i] = split
            records.append({
                "split": split, "id": i,
                **{f"path_{d}": (files[d][i].relative_to(root).as_posix() if i in files[d] else "")
                   for d in SUBDIRS},
            })
    return records, problems


def analyse_label(path: Path, thr: int) -> tuple[dict, np.ndarray, np.ndarray]:
    im = Image.open(path)
    arr = np.asarray(im)
    info = {"label_mode": im.mode, "label_w": im.width, "label_h": im.height}
    if arr.ndim == 3:  # gdyby maska była zapisana jako RGB, bierzemy pierwszy kanał
        info["label_channels_equal"] = bool((arr[..., 0] == arr[..., 1]).all()
                                            and (arr[..., 0] == arr[..., 2]).all())
        arr = arr[..., 0]
    vals, counts = np.unique(arr, return_counts=True)
    info["label_values"] = " ".join(map(str, vals.tolist()))
    nonbin = {int(v): int(c) for v, c in zip(vals, counts) if v not in (0, 255)}
    info["n_nonbinary_px"] = int(sum(nonbin.values()))
    info["nonbinary_values"] = json.dumps(nonbin) if nonbin else ""
    mask = arr > thr
    info["change_px"] = int(mask.sum())
    info["change_frac"] = float(mask.mean())
    lab, n = ndimage.label(mask, structure=np.ones((3, 3), dtype=int))  # 8-sąsiedztwo
    info["n_objects"] = int(n)
    areas = np.bincount(lab.ravel())[1:] if n else np.array([], dtype=int)
    # dłuższy bok prostokąta opisującego obiekt - czy mieści się we fragmencie uczącym
    sides = np.array([max(s[0].stop - s[0].start, s[1].stop - s[1].start)
                      for s in ndimage.find_objects(lab)], dtype=int)
    return info, areas, sides


def analyse_rgb(path_a: Path, path_b: Path) -> dict:
    info = {}
    arrays = {}
    for tag, p in (("A", path_a), ("B", path_b)):
        im = Image.open(p)
        info[f"{tag}_mode"] = im.mode
        info[f"{tag}_w"], info[f"{tag}_h"] = im.width, im.height
        a = np.asarray(im.convert("RGB"), dtype=np.float64) / 255.0
        arrays[tag] = a
        for c, ch in enumerate("RGB"):
            info[f"{tag}_mean_{ch}"] = float(a[..., c].mean())
            info[f"{tag}_sqmean_{ch}"] = float((a[..., c] ** 2).mean())
    if arrays["A"].shape == arrays["B"].shape:
        info["mean_abs_diff_AB"] = float(np.abs(arrays["A"] - arrays["B"]).mean())
    return info


def make_figures(df: pd.DataFrame, obj: pd.DataFrame, out: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import ScalarFormatter

    class CommaFormatter(ScalarFormatter):  # przecinek dziesiętny, jak w tekście pracy
        def __call__(self, x, pos=None):
            return super().__call__(x, pos).replace(".", ",")

    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "grid.alpha": 0.25, "font.size": 10})

    # 1) Rozkład udziału pikseli zmian na obraz
    fig, ax = plt.subplots(figsize=(4, 2.8))  # w pracy ok. 7 cm szerokości
    bins = np.linspace(0, max(0.30, df["change_frac"].max()), 31) * 100
    for split in SPLITS:
        v = df.loc[df["split"] == split, "change_frac"] * 100
        ax.hist(v, bins=bins, histtype="step", linewidth=1.5, color=COLORS[split],
                weights=np.full(len(v), 100 / len(v)), label=NAZWY[split])
    ax.set_xlabel("Udział pikseli zmian w obrazie [%]")
    ax.set_ylabel("Udział obrazów [%]")
    ax.yaxis.set_major_formatter(CommaFormatter())
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out / "fig_change_fraction_hist.png", dpi=200)
    plt.close(fig)

    # 2) Rozkład powierzchni obiektów zmian (skala log)
    if len(obj):
        fig, ax = plt.subplots(figsize=(4, 2.8))
        area = obj["area_m2"]
        bins = np.logspace(np.log10(max(area.min(), 0.25)), np.log10(area.max()), 40)
        for split in SPLITS:
            v = obj.loc[obj["split"] == split, "area_m2"]
            ax.hist(v, bins=bins, histtype="step", linewidth=1.5, color=COLORS[split],
                    weights=np.full(len(v), 100 / len(v)), label=NAZWY[split])
        ax.set_xscale("log")
        ax.set_xlabel("Powierzchnia obiektu zmiany [m²]")  # przy 0,5 m/piksel
        ax.set_ylabel("Udział obiektów [%]")
        ax.yaxis.set_major_formatter(CommaFormatter())
        ax.legend(frameon=False)
        fig.tight_layout()
        fig.savefig(out / "fig_object_area_hist.png", dpi=200)
        plt.close(fig)


def write_report(df: pd.DataFrame, obj: pd.DataFrame, summary: dict, problems: list[str],
                 out: Path) -> None:
    L = ["# Raport kontroli danych LEVIR-CD+", "",
         f"Wygenerowano: {summary['generated']}  ",
         f"Katalog danych: `{summary['data_root']}`  ",
         f"Próg binaryzacji maski: piksel > {summary['mask_threshold']} => zmiana", ""]
    L += ["## Struktura", "", "| Split | Pary | Maski puste | Śr. udział zmian | Mediana udziału | Globalny udział zmian | Obiekty |",
          "|---|---|---|---|---|---|---|"]
    for s, v in summary["splits"].items():
        L.append(f"| {s} | {v['n_images']} | {v['n_empty']} ({v['pct_empty']:.1f}%) | "
                 f"{v['mean_change_frac']*100:.2f}% | {v['median_change_frac']*100:.2f}% | "
                 f"{v['global_change_frac']*100:.2f}% | {v['n_objects']} |")
    L += ["", "## Kontrole", ""]
    L.append(f"- Rozmiary masek: {summary['label_sizes']}, tryby: {summary['label_modes']}")
    if summary.get("rgb_sizes"):
        L.append(f"- Rozmiary obrazów A/B: {summary['rgb_sizes']}, tryby: {summary['rgb_modes']}")
        L.append(f"- Pary o niezgodnym rozmiarze A/B/maska: {summary['n_size_mismatch']}")
    else:
        L.append("- Obrazy RGB nie były dekodowane (--skip-rgb).")
    L.append(f"- Wartości występujące w maskach (łącznie): {summary['label_values_all']}")
    nb = df[df["n_nonbinary_px"] > 0]
    L.append(f"- Maski z wartościami innymi niż 0/255: {len(nb)} plików, "
             f"łącznie {int(nb['n_nonbinary_px'].sum())} pikseli "
             f"(traktowane wg progu > {summary['mask_threshold']}).")
    if len(nb):
        L += ["", "| Split | Id | Wartości nietypowe (wartość: liczba pikseli) |", "|---|---|---|"]
        for _, r in nb.iterrows():
            L.append(f"| {r['split']} | {r['id']} | {r['nonbinary_values']} |")
    L += ["", "## Obiekty zmian (8-sąsiedztwo)", ""]
    if len(obj):
        q = obj["area_m2"].quantile([0.1, 0.5, 0.9]).to_dict()
        L.append(f"- Liczba obiektów: {len(obj)}; powierzchnia [m²]: P10 = {q[0.1]:.1f}, "
                 f"mediana = {q[0.5]:.1f}, P90 = {q[0.9]:.1f}")
        for s, v in summary["splits"].items():
            L.append(f"- {s}: dłuższy bok prostokąta opisującego obiekt > 256 px: {v['n_bbox_over_256']}, "
                     f"> 512 px: {v['n_bbox_over_512']}, maksimum {v['max_bbox_px']} px")
        L.append(f"- Obiekty < 10 m² (≤ 40 px): {int((obj['area_m2'] < 10).sum())} — "
                 "mogą to być fragmenty budynków przy krawędzi kadru lub artefakty anotacji "
                 "(do sprawdzenia wzrokowego); istotne przy analizie FP/FN.")
    L += ["", "## Nierównowaga klas (oficjalny train)", "",
          f"- Stosunek pikseli tła do zmian: {summary['neg_pos_ratio_train']:.1f} : 1 "
          "(punkt wyjścia dla `pos_weight` w BCE lub uzasadnienie Dice/Focal).", ""]
    L += ["## Problemy strukturalne", ""]
    L += [f"- {p}" for p in problems] if problems else ["- Brak (wszystkie trójki A/B/label kompletne, brak powtórzeń identyfikatorów)."]
    (out / "report.md").write_text("\n".join(L) + "\n", encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None)
    ap.add_argument("--skip-rgb", action="store_true", help="nie dekoduj obrazów A/B")
    ap.add_argument("--plots-only", action="store_true",
                    help="tylko wykresy, z zapisanych wcześniej per_image.csv i objects.csv")
    args = ap.parse_args()

    cfg = load_config(args.config)
    root = resolve(cfg["data"]["root"])
    out = resolve(cfg["data"]["report_dir"])
    out.mkdir(parents=True, exist_ok=True)
    if args.plots_only:
        make_figures(pd.read_csv(out / "per_image.csv"), pd.read_csv(out / "objects.csv"), out)
        print(f"Zapisano wykresy w {out}")
        return
    thr = int(cfg["data"]["mask_threshold"])

    t0 = time.time()
    records, problems = scan_structure(root)
    print(f"Znaleziono {len(records)} identyfikatorów w {root}")

    rows, obj_rows = [], []
    for k, r in enumerate(records, 1):
        row = dict(r)
        if r["path_label"]:
            info, areas, sides = analyse_label(root / r["path_label"], thr)
            row.update(info)
            obj_rows += [{"split": r["split"], "id": r["id"], "area_px": int(a),
                          "area_m2": float(a) * PIXEL_AREA_M2, "bbox_px": int(b)}
                         for a, b in zip(areas, sides)]
        if not args.skip_rgb and r["path_A"] and r["path_B"]:
            row.update(analyse_rgb(root / r["path_A"], root / r["path_B"]))
        rows.append(row)
        if k % 100 == 0:
            print(f"  {k}/{len(records)} ({time.time() - t0:.0f} s)")

    df = pd.DataFrame(rows)
    obj = pd.DataFrame(obj_rows, columns=["split", "id", "area_px", "area_m2", "bbox_px"])

    # Zgodność rozmiarów A/B/maska
    n_mismatch = 0
    if not args.skip_rgb and "A_w" in df:
        mism = ~((df["A_w"] == df["B_w"]) & (df["A_h"] == df["B_h"])
                 & (df["A_w"] == df["label_w"]) & (df["A_h"] == df["label_h"]))
        n_mismatch = int(mism.sum())
        for _, r in df[mism].iterrows():
            problems.append(f"{r['split']}/{r['id']}: niezgodne rozmiary A/B/maska")

    summary = {
        "generated": time.strftime("%Y-%m-%d %H:%M"),
        "data_root": cfg["data"]["root"],
        "mask_threshold": thr,
        "label_sizes": sorted({f"{w}x{h}" for w, h in zip(df["label_w"], df["label_h"])}),
        "label_modes": sorted(df["label_mode"].unique().tolist()),
        "label_values_all": sorted({int(v) for s in df["label_values"] for v in s.split()}),
        "n_size_mismatch": n_mismatch,
        "n_problems": len(problems),
        "splits": {},
    }
    if not args.skip_rgb and "A_w" in df:
        summary["rgb_sizes"] = sorted({f"{w}x{h}" for w, h in zip(df["A_w"], df["A_h"])}
                                      | {f"{w}x{h}" for w, h in zip(df["B_w"], df["B_h"])})
        summary["rgb_modes"] = sorted(set(df["A_mode"]) | set(df["B_mode"]))
    for s in SPLITS:
        d = df[df["split"] == s]
        if not len(d):
            continue
        tot = d["label_w"] * d["label_h"]
        summary["splits"][s] = {
            "n_images": int(len(d)),
            "n_empty": int((d["change_px"] == 0).sum()),
            "pct_empty": float((d["change_px"] == 0).mean() * 100),
            "mean_change_frac": float(d["change_frac"].mean()),
            "median_change_frac": float(d["change_frac"].median()),
            "max_change_frac": float(d["change_frac"].max()),
            "global_change_frac": float(d["change_px"].sum() / tot.sum()),
            "n_objects": int(d["n_objects"].sum()),
        }
        o = obj.loc[obj["split"] == s, "bbox_px"]
        summary["splits"][s].update({"max_bbox_px": int(o.max()), "n_bbox_over_256": int((o > 256).sum()),
                                     "n_bbox_over_512": int((o > 512).sum())})
    tr = df[df["split"] == "train"]
    pos = tr["change_px"].sum()
    summary["neg_pos_ratio_train"] = float((tr["label_w"] * tr["label_h"]).sum() - pos) / max(pos, 1)

    df.to_csv(out / "per_image.csv", index=False)
    obj.to_csv(out / "objects.csv", index=False)
    (out / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    write_report(df, obj, summary, problems, out)
    make_figures(df, obj, out)

    print(json.dumps(summary["splits"], indent=2))
    print(f"Problemy strukturalne: {len(problems)}")
    for p in problems[:20]:
        print("  -", p)
    print(f"Raport: {out / 'report.md'}  ({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
