"""Czy oficjalny podział LEVIR-CD+ na train i test jest losowy i czy części leżą obok siebie w terenie?

1. Test permutacyjny. Liczymy różnicę median między częścią testową a uczącą (liczba obiektów zmian
   w obrazie, udział pikseli zmian) i sprawdzamy, jak często losowy podział 985 par na 637 i 348
   dałby różnicę co najmniej tak dużą. Do tego mediana powierzchni pojedynczego obiektu w obu częściach.
   Dane wejściowe to per_image.csv i objects.csv z src.data_check.
2. Sąsiedztwo kafli. Obrazy są wycinkami większych scen, ale bez identyfikatora sceny i współrzędnych.
   Dwa kafle uznajemy za sąsiednie, jeśli obraz jest ciągły na ich styku w obu terminach: korelacja
   pikseli stykających się krawędzi > --min-corr, a średnia różnica między nimi najwyżej --max-ratio
   razy większa niż między krawędzią a kolumną (wierszem) tuż obok wewnątrz tych samych obrazów.
   Sprawdzamy styk w poziomie (prawa krawędź - lewa) i w pionie (dolna - górna) dla wszystkich par
   obrazów, z podziałem na train / val / test z data/splits. Kafle połączone stykami tworzą grupy.

Wynik trafia do outputs/data_report/split_check.json, lista stykających się par do adjacent_tiles.csv.

    python -m src.check_split [--perm 20000] [--min-corr 0.8] [--max-ratio 2.0]
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import Counter

import numpy as np
from PIL import Image

from .config import load_config, resolve

SPLITS = ("train", "val", "test")


def perm_test(values: np.ndarray, is_test: np.ndarray, n_perm: int, rng: np.random.Generator) -> dict:
    obs = np.median(values[is_test]) - np.median(values[~is_test])
    hits = 0
    for _ in range(n_perm):
        p = rng.permutation(is_test)
        if abs(np.median(values[p]) - np.median(values[~p])) >= abs(obs):
            hits += 1
    # +1 w liczniku i mianowniku: obserwowany podział też jest jednym z możliwych losowań
    return {"median_train": float(np.median(values[~is_test])),
            "median_test": float(np.median(values[is_test])),
            "hits": hits, "n_perm": n_perm, "p": (hits + 1) / (n_perm + 1)}


def tile_edges(root, rows) -> dict:
    """Skrajne kolumny i wiersze obu obrazów każdej pary oraz kolumny/wiersze tuż obok nich.
    Każda tablica ma kształt (2 terminy, liczba par, 3 * bok obrazu)."""
    e = {k: [[], []] for k in ("L", "L2", "R", "R2", "T", "T2", "B", "B2")}
    for r in rows:
        for t, key in enumerate(("path_A", "path_B")):
            with Image.open(root / r[key]) as im:
                a = np.asarray(im.convert("RGB"), dtype=np.float32)
            for k, v in (("L", a[:, 0]), ("L2", a[:, 1]), ("R", a[:, -1]), ("R2", a[:, -2]),
                         ("T", a[0]), ("T2", a[1]), ("B", a[-1]), ("B2", a[-2])):
                e[k][t].append(v.ravel())
    return {k: np.stack([np.stack(v[0]), np.stack(v[1])]) for k, v in e.items()}


def correlation(p: np.ndarray, q: np.ndarray) -> np.ndarray:
    """Korelacja Pearsona każdej krawędzi z p z każdą krawędzią z q, osobno w każdym terminie."""
    p = p - p.mean(-1, keepdims=True)
    q = q - q.mean(-1, keepdims=True)
    p /= np.linalg.norm(p, axis=-1, keepdims=True) + 1e-6
    q /= np.linalg.norm(q, axis=-1, keepdims=True) + 1e-6
    return p @ q.transpose(0, 2, 1)


def adjacency(root, rows: list[dict], min_corr: float, max_ratio: float) -> tuple[dict, list[dict]]:
    e = tile_edges(root, rows)
    ids = [r["id"] for r in rows]
    subset = [r["subset"] for r in rows]
    official = np.array([r["official_split"] == "test" for r in rows])
    cross = official[:, None] != official[None, :]            # para train-test w podziale oficjalnym
    pairs, strongest_cross = [], 0.0
    for direction, a, b in (("poziomo", "R", "L"), ("pionowo", "B", "T")):
        corr = correlation(e[a], e[b]).min(0)                 # słabszy z dwóch terminów
        np.fill_diagonal(corr, -1.0)
        strongest_cross = max(strongest_cross, float(corr[cross].max()))
        for i, j in zip(*np.nonzero(corr > min_corr)):
            diff = np.abs(e[a][:, i] - e[b][:, j]).mean(-1)
            inner = 0.5 * (np.abs(e[a][:, i] - e[a + "2"][:, i]).mean(-1)
                           + np.abs(e[b][:, j] - e[b + "2"][:, j]).mean(-1))
            ratio = float((diff / (inner + 1e-3)).max())
            if ratio < max_ratio:
                pairs.append({"direction": direction, "id_1": ids[i], "subset_1": subset[i],
                              "id_2": ids[j], "subset_2": subset[j],
                              "corr": round(float(corr[i, j]), 4), "ratio": round(ratio, 3)})

    # grupy kafli połączonych stykami
    parent = list(range(len(rows)))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    index = {k: n for n, k in enumerate(ids)}
    for p in pairs:
        parent[find(index[p["id_1"]])] = find(index[p["id_2"]])
    groups: dict[int, list[int]] = {}
    for n in range(len(rows)):
        groups.setdefault(find(n), []).append(n)
    groups = [g for g in groups.values() if len(g) > 1]
    in_group = {n for g in groups for n in g}

    touching_train = {p["id_1"] if p["subset_1"] == "val" else p["id_2"]
                      for p in pairs if {p["subset_1"], p["subset_2"]} == {"train", "val"}}
    out = {
        "min_corr": min_corr, "max_ratio": max_ratio,
        "n_adjacent_pairs": len(pairs),
        "pairs_by_subsets": {"-".join(k): v for k, v in sorted(Counter(
            tuple(sorted((p["subset_1"], p["subset_2"]))) for p in pairs).items())},
        "n_images_in_groups": len(in_group),
        "n_groups": len(groups),
        "largest_groups": sorted((len(g) for g in groups), reverse=True)[:5],
        "groups_by_subsets": {"+".join(k): v for k, v in sorted(Counter(
            tuple(sorted({subset[n] for n in g})) for g in groups).items())},
        "images_with_neighbour": {s: [sum(1 for n in in_group if subset[n] == s), subset.count(s)]
                                  for s in SPLITS},
        "val_touching_train": len(touching_train),
        "groups_mixing_official_train_test": sum(1 for g in groups if len({official[n] for n in g}) > 1),
        "strongest_corr_official_train_test": round(strongest_cross, 4),
    }
    return out, pairs


def read_csv(path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None)
    ap.add_argument("--perm", type=int, default=20000, help="liczba losowych podziałów")
    ap.add_argument("--min-corr", type=float, default=0.8, help="minimalna korelacja na styku (oba terminy)")
    ap.add_argument("--max-ratio", type=float, default=2.0,
                    help="maksymalny stosunek różnicy na styku do różnicy wewnątrz obrazu")
    args = ap.parse_args()

    cfg = load_config(args.config)
    report = resolve(cfg["data"]["report_dir"])
    rows = read_csv(report / "per_image.csv")
    is_test = np.array([r["split"] == "test" for r in rows])
    rng = np.random.default_rng(0)
    out = {"perm_test": {}}
    for k in ("n_objects", "change_frac"):
        out["perm_test"][k] = perm_test(np.array([float(r[k]) for r in rows]), is_test, args.perm, rng)
    objs = read_csv(report / "objects.csv")
    for s in ("train", "test"):
        area = np.array([float(o["area_px"]) for o in objs if o["split"] == s])
        out[f"object_area_median_{s}"] = float(np.median(area))
    n_objects = np.array([float(r["n_objects"]) for r in rows])
    for s, m in (("train", ~is_test), ("test", is_test)):
        out[f"share_le5_objects_{s}"] = float(np.mean(n_objects[m] <= 5))

    splits = resolve(cfg["data"]["splits_dir"])
    tiles = [r for s in SPLITS for r in read_csv(splits / f"{s}.csv")]
    out["adjacency"], pairs = adjacency(resolve(cfg["data"]["root"]), tiles, args.min_corr, args.max_ratio)

    with open(report / "adjacent_tiles.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(pairs[0]))
        w.writeheader()
        w.writerows(pairs)
    path = report / "split_check.json"
    path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(out, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
