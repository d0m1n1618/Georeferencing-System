"""Tabela wszystkich przebiegów z runs/ -> outputs/results/runs_all.csv i runs_grouped.csv
(średnia i odchylenie po ziarnach).

    python -m src.summarize_runs
"""
from __future__ import annotations

import json

import pandas as pd
import yaml

from .config import resolve


def collect() -> pd.DataFrame:
    rows = []
    for run in sorted(resolve("runs").iterdir()):
        if not run.is_dir() or "overfit" in run.name:
            continue
        cfg_f, sum_f, met_f = run / "config.yaml", run / "summary.json", run / "eval_test" / "metrics.json"
        if not (cfg_f.exists() and met_f.exists()):
            print(f"Pomijam {run.name}: brak config.yaml lub eval_test/metrics.json")
            continue
        cfg = yaml.safe_load(cfg_f.read_text(encoding="utf-8"))
        summ = json.loads(sum_f.read_text(encoding="utf-8")) if sum_f.exists() else {}
        met = json.loads(met_f.read_text(encoding="utf-8"))
        m = met["metrics_at_threshold"]
        swp_f = run / "eval_test_swap" / "metrics.json"
        ms = json.loads(swp_f.read_text(encoding="utf-8"))["metrics_at_threshold"] if swp_f.exists() else {}
        rows.append({
            "run": run.name,
            "model": cfg["train"]["model"],
            "patch": cfg["data"]["loader"]["patch_size"],
            "loss": cfg["train"]["loss"]["name"],
            "epochs": cfg["train"]["epochs"],
            "patience": cfg["train"].get("early_stopping_patience") or 0,
            "swap": (cfg["data"].get("augment") or {}).get("swap_ab", 0.0) or 0.0,
            "photo": "strong" if ((cfg["data"].get("augment") or {}).get("photometric") or {}).get("haze_max") else "std",
            "epochs_run": summ.get("epochs_run"),
            "seed": cfg["train"]["seed"],
            "params_M": summ.get("params_M"),
            "train_min": summ.get("total_time_min"),
            "best_epoch": summ.get("best_epoch"),
            "val_f1": summ.get("best_val_f1@0.5"),
            "threshold": met["threshold_from_val"],
            "test_precision": m["precision"], "test_recall": m["recall"],
            "test_f1": m["f1"], "test_iou": m["iou"], "test_oa": m["oa"], "test_kappa": m["kappa"],
            "infer_ms": met["inference_ms_per_1024px_image"],
            "test_f1_swap": ms.get("f1"), "test_iou_swap": ms.get("iou"),
        })
    return pd.DataFrame(rows)


def main() -> None:
    df = collect()
    if df.empty:
        print("Brak ocenionych przebiegów.")
        return
    out = resolve("outputs/results")
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "runs_all.csv", index=False)

    keys = ["model", "patch", "loss", "epochs", "patience", "swap", "photo"]
    metrics = ["val_f1", "test_precision", "test_recall", "test_f1", "test_iou", "test_kappa", "test_f1_swap"]
    g = df.groupby(keys, dropna=False)
    agg = g[metrics].agg(["mean", "std"])
    agg.columns = [f"{a}_{b}" for a, b in agg.columns]
    agg.insert(0, "n_seeds", g.size())
    agg["params_M"] = g["params_M"].first()
    agg["infer_ms"] = g["infer_ms"].mean()
    agg["train_min"] = g["train_min"].mean()
    agg = agg.sort_values("test_f1_mean", ascending=False).reset_index()
    agg.to_csv(out / "runs_grouped.csv", index=False)

    def pm(r, k):
        s = r[f"{k}_std"]
        return f"{r[f'{k}_mean']:.4f}" + (f" ± {s:.4f}" if pd.notna(s) else "")

    def pm_opt(r, k):
        return pm(r, k) if pd.notna(r[f"{k}_mean"]) else "-"

    print("| Model | Kafel | Strata | Epoki | Cierpl. | Zamiana T1/T2 | Fotometria | n | F1 test | IoU test | P | R | "
          "F1 test (zanik) | F1 val | Param. [M] | ms/obraz |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for _, r in agg.iterrows():
        print(f"| {r['model']} | {r['patch']} | {r['loss']} | {r['epochs']} | {r['patience'] or 'brak'} | "
              f"{r['swap']:g} | {r['photo']} | {r['n_seeds']} | {pm(r, 'test_f1')} | {pm(r, 'test_iou')} | "
              f"{r['test_precision_mean']:.3f} | {r['test_recall_mean']:.3f} | {pm_opt(r, 'test_f1_swap')} | "
              f"{pm(r, 'val_f1')} | "
              f"{r['params_M']:.2f} | {r['infer_ms']:.1f} |")
    print(f"\nZapisano: {out / 'runs_all.csv'} oraz {out / 'runs_grouped.csv'}")


if __name__ == "__main__":
    main()
