"""Wpływ rozdzielczości na wynik, na zbiorze testowym LEVIR-CD+.

Obrazy testowe zmniejszamy Lanczosem (np. do 1 m) i puszczamy przez analyze_pair jak zwykłe dane
o tej rozdzielczości. Maskę wynikową powiększamy (najbliższy sąsiad) do 1024 x 1024 i porównujemy
z oryginalną maską. To tylko symulacja - prawdziwy sensor ma jeszcze inną ostrość, szum i barwy.

  python -m src.eval_resolution
  python -m src.eval_resolution --gsd 0.5 1.0 --limit 20     # szybka próba
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np
from PIL import Image

from . import geo
from . import predict as P
from .config import load_config, resolve

GROUPS = [("bez zmian", 0, 1), ("poniżej 5 tys.", 1, 5_000), ("od 5 do 50 tys.", 5_000, 50_000), ("50 tys. i więcej", 50_000, None)]


def group_of(n_px: int) -> str | None:
    for name, lo, hi in GROUPS:
        if n_px >= lo and (hi is None or n_px < hi):
            return name
    return None


def degrade(img: np.ndarray, gsd: float) -> np.ndarray:
    """Obraz 0,5 m sprowadzony do rozdzielczości gsd (m/piksel)."""
    return geo.rescale(img, geo.MODEL_GSD / gsd) if gsd != geo.MODEL_GSD else img


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", default=P.DEFAULT_MODEL)
    ap.add_argument("--gsd", type=float, nargs="+", default=[0.5, 0.6, 0.75, 1.0, 1.5, 2.0],
                    help="badane rozdzielczości [m/piksel]")
    ap.add_argument("--limit", type=int, help="tylko pierwsze N par (próba)")
    ap.add_argument("--out", default="outputs/results/rozdzielczosc")
    args = ap.parse_args()

    predictor = P.Predictor(resolve(args.checkpoint))
    thr_mask = load_config(resolve("configs/data.yaml"))["data"]["mask_threshold"]
    pairs = P.list_pairs("test", None)[: args.limit]
    keys = ("tp", "fp", "fn", "tn")
    tot = {g: {k: 0 for k in keys} for g in args.gsd}
    grp = {g: {name: {k: 0 for k in keys} for name, _, _ in GROUPS} for g in args.gsd}
    n_grp = {name: 0 for name, _, _ in GROUPS}
    shapes = {}
    t0 = time.time()
    for i, (pid, fa, fb, fl) in enumerate(pairs, 1):
        a = np.array(Image.open(fa).convert("RGB"))
        b = np.array(Image.open(fb).convert("RGB"))
        ref = np.array(Image.open(fl)) > thr_mask
        if ref.ndim == 3:
            ref = ref[..., 0]
        g_name = group_of(int(ref.sum()))
        n_grp[g_name] += 1
        for g in args.gsd:
            ac, bc = degrade(a, g), degrade(b, g)
            shapes[g] = ac.shape[:2]
            res = P.analyze_pair(predictor, geo.Pair(ac, bc, gsd=g))
            m = np.array(Image.fromarray(res.mask.astype(np.uint8)).resize(ref.shape[::-1], Image.NEAREST)) > 0
            c = P.confusion(m, ref)
            for k in keys:
                tot[g][k] += c[k]
                grp[g][g_name][k] += c[k]
        if i % 25 == 0 or i == len(pairs):
            print(f"  {i}/{len(pairs)}  ({time.time() - t0:.0f} s)", flush=True)

    rows = []
    for g in args.gsd:
        m = P.scores(**tot[g])
        row = {"gsd_m": g, "rozmiar_px": f"{shapes[g][1]}x{shapes[g][0]}", "precision": m["precision"],
               "recall": m["recall"], "f1": m["f1"], "iou": m["iou"]}
        for name, _, _ in GROUPS[1:]:
            sg = P.scores(**grp[g][name])
            row[f"f1 {name}"], row[f"recall {name}"] = sg["f1"], sg["recall"]
        row["fp_px bez zmian"] = grp[g]["bez zmian"]["fp"]
        rows.append(row)
    out = resolve(args.out)
    out.mkdir(parents=True, exist_ok=True)
    summary = {"model": predictor.info, "n_images": len(pairs), "obrazy_w_grupach": n_grp,
               "symulacja": "zmniejszenie obrazów 0,5 m filtrem Lanczosa (Pillow), dalej ścieżka systemu "
                            "(analyze_pair), maska powiększona metodą najbliższego sąsiada do 1024 px",
               "seconds": time.time() - t0, "wyniki": rows}
    (out / "wyniki.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    import pandas as pd

    pd.DataFrame(rows).to_csv(out / "wyniki.csv", index=False)
    print(f"Próg {predictor.threshold:.3f}, obrazów {len(pairs)}, w grupach {n_grp}")
    for r in rows:
        print(f"  {r['gsd_m']:.2f} m ({r['rozmiar_px']} px): P {r['precision']:.4f}  R {r['recall']:.4f}  "
              f"F1 {r['f1']:.4f}  IoU {r['iou']:.4f}  | " + "  ".join(f"{n}: F1 {r[f'f1 {n}']:.4f} R {r[f'recall {n}']:.4f}"
                                                                    for n, _, _ in GROUPS[1:])
              + f"  | FP bez zmian {r['fp_px bez zmian']} px")
    print(f"Wyniki: {out}")


if __name__ == "__main__":
    main()
