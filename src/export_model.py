"""Zapis modelu końcowego do jednego pliku: wagi, normalizacja i próg z walidacji.

Jeden przebieg: próg i wyniki z eval_test/metrics.json. Zespół (--ensemble): wagi wszystkich przebiegów
w jednym pliku, próg i wyniki z eval_test_ens<N>/metrics.json przebiegu --run (najpierw src.evaluate --ensemble).

Model z pracy - zespół trzech przebiegów E6 uczonych przez 240 epok (ziarna 2, 42 i 1):
  python -m src.export_model --run runs\\siam_r34_conc_p512_e240_noes_swap0.5_photo_s2_20261210_1104 `
    --ensemble runs\\siam_r34_conc_p512_e240_noes_swap0.5_photo_s42_20261210_0205 `
               runs\\siam_r34_conc_p512_e240_noes_swap0.5_photo_s1_20261210_0525
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from .config import resolve


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True, help="katalog przebiegu z best.pt i wynikami src.evaluate")
    ap.add_argument("--ensemble", nargs="+", default=[], metavar="RUN",
                    help="pozostałe przebiegi zespołu, te same co w src.evaluate --ensemble")
    ap.add_argument("--out", default="models/model_koncowy.pt")
    args = ap.parse_args()

    runs = [resolve(args.run)] + [resolve(r) for r in args.ensemble]
    met_path = runs[0] / ("eval_test" + (f"_ens{len(runs)}" if len(runs) > 1 else "")) / "metrics.json"
    for p in [r / "best.pt" for r in runs] + [met_path]:
        if not p.exists():
            raise SystemExit(f"Brak {p} - uruchom najpierw src.evaluate (dla zespołu z --ensemble).")
    met = json.loads(met_path.read_text(encoding="utf-8"))
    if len(runs) > 1 and sorted(Path(r).name for r in met["ensemble_runs"]) != sorted(r.name for r in runs):
        raise SystemExit(f"{met_path} dotyczy innego zespołu: {met['ensemble_runs']}")

    cks = [torch.load(r / "best.pt", map_location="cpu", weights_only=False) for r in runs]
    for r, c in zip(runs[1:], cks[1:]):
        if c["model_config"] != cks[0]["model_config"] or c["norm"] != cks[0]["norm"]:
            raise SystemExit(f"{r.name}: inna architektura albo normalizacja niż w {runs[0].name}")
    if len(runs) == 1:
        ckpt = cks[0]
        ckpt["source_run"] = runs[0].name
    else:
        ckpt = {k: cks[0][k] for k in ("model_name", "model_config", "norm")}
        ckpt["members"] = [{"state_dict": c["state_dict"], "epoch": c["epoch"], "val_metrics": c.get("val_metrics"),
                            "source_run": r.name} for r, c in zip(runs, cks)]
    ckpt["threshold"] = float(met["threshold_from_val"])
    ckpt["val_f1_at_threshold"] = met.get("val_f1_at_threshold")
    ckpt["test_metrics"] = met["metrics_at_threshold"]
    out = resolve(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(ckpt, out)
    m = met["metrics_at_threshold"]
    epochs = ", ".join(str(c["epoch"]) for c in cks)
    print(f"Zapisano {out}: {ckpt['model_name']}, {len(runs)} sieci (epoki {epochs}), próg {ckpt['threshold']:.3f}, "
          f"test F1 {m['f1']:.4f}, IoU {m['iou']:.4f}")


if __name__ == "__main__":
    main()
