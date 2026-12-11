"""Mapy błędów modelu końcowego dla kilku obrazów testowych - rysunek do rozdziału 6.

Obrazy wybrałem z eval_test/per_image.csv modelu końcowego: najgorsze F1, wartość bliska mediany, jeden z najlepszych
i obraz bez zmian z największą liczbą fałszywych alarmów (train_710, omawiany przy E4).

  python -m src.visualize_errors
"""
from __future__ import annotations

import argparse

import pandas as pd
import torch

from .config import load_config, resolve
from .dataset import build_dataset
from .evaluate import error_map, load_models, make_forward, plot_errors

PICKS = [("najgorsze F1", "train_956"), ("mediana F1", "train_820"),
         ("wysokie F1", "train_831"), ("brak zmian,\nnajwięcej FP", "train_710")]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", default="models/model_koncowy.pt")
    ap.add_argument("--out", default="outputs/rysunki/mapy_bledow_koncowy.png")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    models, ckpt = load_models(resolve(args.checkpoint), device)
    forward = make_forward(models, amp=device.type == "cuda")
    dcfg = load_config()
    root = resolve(dcfg["data"]["root"])
    ds = build_dataset("test", dcfg, mode="full", norm=ckpt["norm"])
    split = pd.read_csv(resolve(dcfg["data"]["splits_dir"]) / "test.csv", dtype={"id": str}).set_index("id")
    where = {img_id: n for n, img_id in enumerate(ds.src.df["id"])}

    thr = ckpt["threshold"]
    items = [(label, error_map(forward, ds, where[i], device, thr, root, split)) for label, i in PICKS]
    out = resolve(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    plot_errors(items, out, thr)
    print("Zapisano", out)


if __name__ == "__main__":
    main()
