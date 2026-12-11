"""Ocena modelu: próg dobierany na walidacji (max F1), potem test przy tym progu i przy 0,5.

Miary globalne po wszystkich pikselach, całe obrazy 1024 x 1024.

  python -m src.evaluate --run runs/<przebieg>
  python -m src.evaluate --run runs/<przebieg> --swap      # odwrócona kolejność = zanik zabudowy
  python -m src.evaluate --run runs/<przebieg> --tta d4    # średnia z 8 odbić i obrotów
  python -m src.evaluate --run runs/<A> --ensemble runs/<B> runs/<C>
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader

from .config import load_config, resolve
from .dataset import build_dataset
from .metrics import ThresholdHistogram, scores
from .models import ChangeDetectionNet
from .predict import ERROR_COLORS
from .radiometry import match_mean_std

# biały / pomarańczowy / niebieski - czytelne też przy zaburzeniach widzenia barw
C_TP, C_FP, C_FN = (np.array(ERROR_COLORS[k], np.uint8) for k in ("tp", "fp", "fn"))


def load_models(ckpt_path: Path, device: torch.device):
    """Sieci z punktu kontrolnego: jedna albo kilka (zespół zapisany przez src.export_model)."""
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg = dict(ckpt["model_config"], pretrained=False)  # wagi są w pliku, ImageNet niepotrzebny
    models = []
    for member in ckpt.get("members") or [ckpt]:
        model = ChangeDetectionNet(**cfg).to(device)
        model.load_state_dict(member["state_dict"])
        models.append(model.eval())
    return models, ckpt


def load_model(ckpt_path: Path, device: torch.device):
    models, ckpt = load_models(ckpt_path, device)
    if len(models) > 1:
        raise SystemExit(f"{ckpt_path} zawiera zespół {len(models)} sieci - tu potrzebny jest pojedynczy przebieg")
    return models[0], ckpt


# TTA: (obroty o 90°, odbicie w poziomie). Odbicie w pionie = obrót o 180° + odbicie w poziomie.
TTA = {"none": [(0, False)],
       "flip": [(0, False), (0, True), (2, True), (2, False)],
       "d4": [(k, f) for f in (False, True) for k in range(4)]}


def _apply(x: torch.Tensor, k: int, flip: bool) -> torch.Tensor:
    if flip:
        x = torch.flip(x, dims=(3,))
    return torch.rot90(x, k, dims=(2, 3)) if k else x


def _undo(x: torch.Tensor, k: int, flip: bool) -> torch.Tensor:
    if k:
        x = torch.rot90(x, -k, dims=(2, 3))
    return torch.flip(x, dims=(3,)) if flip else x


def make_forward(models: list, amp: bool, tta: str = "none"):
    """(A, B) -> prawdopodobieństwa, uśrednione po modelach i po przekształceniach TTA[tta]."""
    transforms = TTA[tta]

    @torch.no_grad()
    def forward(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        acc = None
        for model in models:
            for k, flip in transforms:
                with torch.autocast(a.device.type, dtype=torch.float16, enabled=amp):
                    logits = model(_apply(a, k, flip), _apply(b, k, flip))
                p = _undo(torch.sigmoid(logits.float()), k, flip)
                acc = p if acc is None else acc + p
        return acc / (len(models) * len(transforms))

    return forward


@torch.no_grad()
def run_subset(forward, loader, device, threshold: float | None = None, swap: bool = False,
               match_colors: bool = False):
    """Histogram prawdopodobieństw dla całego zbioru, a przy podanym progu też miary dla każdego obrazu.
    swap=True: obrazy w odwrotnej kolejności (w LEVIR-CD+ prawie same nowe budynki, więc to test zaniku)."""
    hist = ThresholdHistogram(device=device)
    rows, times = [], []
    for batch in loader:
        a, b, m = batch["A"].to(device), batch["B"].to(device), batch["mask"].to(device)
        if swap:
            a, b = b, a
        if match_colors:  # E5: jasność i kontrast T1 dopasowane do T2
            a = match_mean_std(a, b)
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        probs = forward(a, b)
        if device.type == "cuda":
            torch.cuda.synchronize()
        times.append((time.perf_counter() - t0) / a.shape[0])
        hist.update(probs, m)
        if threshold is not None:
            pred = probs >= threshold
            gt = m > 0.5
            for i in range(a.shape[0]):
                tp = int((pred[i] & gt[i]).sum()); fp = int((pred[i] & ~gt[i]).sum())
                fn = int((~pred[i] & gt[i]).sum()); tn = int((~pred[i] & ~gt[i]).sum())
                s = scores(tp, fp, fn, tn)
                rows.append({"id": batch["id"][i], "gt_change_px": tp + fn, "pred_change_px": tp + fp,
                             **{k: s[k] for k in ("tp", "fp", "fn", "tn", "precision", "recall", "f1", "iou")}})
    ms = 1000 * float(np.mean(times[1:] if len(times) > 1 else times))  # pierwszy batch to rozgrzewka GPU
    return hist, pd.DataFrame(rows), ms


@torch.no_grad()
def error_map(forward, ds, idx, device, threshold, root, df_split):
    s = ds[idx]
    probs = forward(s["A"][None].to(device), s["B"][None].to(device))
    pred = (probs[0, 0] >= threshold).cpu().numpy()
    gt = s["mask"][0].numpy() > 0.5
    r = df_split.loc[s["id"]]
    a = np.asarray(Image.open(root / r["path_A"]).convert("RGB"))
    b = np.asarray(Image.open(root / r["path_B"]).convert("RGB"))
    err = np.zeros(gt.shape + (3,), np.uint8)
    err[pred & gt], err[pred & ~gt], err[~pred & gt] = C_TP, C_FP, C_FN
    return s["id"], a, b, gt, err


def plot_errors(items, out_png, threshold):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    thr_txt = f"{threshold:.3f}".rstrip("0").replace(".", ",")
    fig, axes = plt.subplots(len(items), 4, figsize=(6.5, 1.62 * len(items) + 0.3), squeeze=False)
    for r, (title, (i, a, b, gt, err)) in enumerate(items):
        for c, (img, t) in enumerate([(a, "T1"), (b, "T2"), (gt, "Maska referencyjna"),
                                      (err, f"Błędy (próg {thr_txt})")]):
            axes[r, c].imshow(img, cmap="gray" if img.ndim == 2 else None, interpolation="nearest")
            axes[r, c].set_xticks([]), axes[r, c].set_yticks([])
            if r == 0:
                axes[r, c].set_title(t, fontsize=9)
        axes[r, 0].set_ylabel(f"{i}\n{title}", fontsize=10)
    fig.legend(handles=[Patch(facecolor=C_TP / 255, edgecolor="black", label="TP – wykryta zmiana"),
                        Patch(facecolor=C_FP / 255, edgecolor="black", label="FP – fałszywy alarm"),
                        Patch(facecolor=C_FN / 255, edgecolor="black", label="FN – pominięta zmiana")],
               loc="lower center", ncol=3, frameon=False, fontsize=10)
    fig.tight_layout(rect=(0, 0.045, 1, 1))
    fig.savefig(out_png, dpi=220)
    plt.close(fig)


def plot_pr(curves: dict, marks: dict, out_png):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    colors = {"val": "#1baf7a", "test": "#eb6834"}
    fig, ax = plt.subplots(figsize=(5.2, 4.6))
    for name, sw in curves.items():
        ax.plot([r["recall"] for r in sw], [r["precision"] for r in sw], lw=2, color=colors[name], label=name)
        mk = marks[name]
        ax.plot(mk["recall"], mk["precision"], "o", ms=8, color=colors[name], mec="white", mew=1.5)
    ax.set_xlabel("Recall"), ax.set_ylabel("Precision")
    ax.set_xlim(0, 1), ax.set_ylim(0, 1)
    ax.set_title("Krzywa precision-recall (punkt = wybrany próg)", fontsize=10)
    ax.grid(alpha=0.25)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out_png, dpi=130)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True, help="katalog przebiegu, np. runs/siam_r34_diff_...")
    ap.add_argument("--checkpoint", default="best.pt")
    ap.add_argument("--subset", default="test", choices=["val", "test"])
    ap.add_argument("--batch-size", type=int, default=2)
    ap.add_argument("--n-vis", type=int, default=2, help="ile obrazów na kategorię w mapach błędów")
    ap.add_argument("--match-colors", action="store_true",
                    help="E5: dopasowanie średniej i odchylenia kanałów pierwszego obrazu do drugiego (także przy "
                         "doborze progu na walidacji); wyniki w eval_<podzbiór>[_swap]_mc")
    ap.add_argument("--swap", action="store_true",
                    help="ocena z zamienioną kolejnością obrazów (T2, T1): wykrywanie zaniku zabudowy; "
                         "próg nadal dobierany na walidacji w zwykłej kolejności; wyniki w eval_<podzbiór>_swap")
    ap.add_argument("--tta", default="none", choices=list(TTA),
                    help="uśrednianie predykcji po odbiciach (flip: 4) albo odbiciach i obrotach (d4: 8); "
                         "to samo przy doborze progu na walidacji")
    ap.add_argument("--ensemble", nargs="+", default=[], metavar="RUN",
                    help="dodatkowe przebiegi, których modele są uśredniane z modelem z --run "
                         "(ta sama architektura i normalizacja)")
    args = ap.parse_args()

    run_dir = resolve(args.run)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = device.type == "cuda"
    model, ckpt = load_model(run_dir / args.checkpoint, device)
    models = [model]
    for extra in args.ensemble:
        m, c = load_model(resolve(extra) / args.checkpoint, device)
        if c["norm"] != ckpt["norm"]:
            raise SystemExit(f"{extra}: inna normalizacja niż w {args.run} - takich modeli nie da się uśredniać")
        models.append(m)
    forward = make_forward(models, amp, args.tta)
    dcfg = load_config()
    root = resolve(dcfg["data"]["root"])
    suffix = ("_swap" if args.swap else "") + ("_mc" if args.match_colors else "") \
        + (f"_tta-{args.tta}" if args.tta != "none" else "") + (f"_ens{len(models)}" if len(models) > 1 else "")
    out = run_dir / f"eval_{args.subset}{suffix}"
    out.mkdir(exist_ok=True)
    print(f"Model {ckpt['model_name']} z epoki {ckpt['epoch']} ({args.checkpoint})"
          + (f", zespół {len(models)} modeli" if len(models) > 1 else "")
          + (f", TTA {args.tta} ({len(TTA[args.tta])} przekształceń)" if args.tta != "none" else ""))

    def loader(subset):
        ds = build_dataset(subset, dcfg, mode="full", norm=ckpt["norm"])
        return ds, DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=0)

    # 1) dobór progu na walidacji
    _, val_loader = loader("val")
    val_hist, _, _ = run_subset(forward, val_loader, device, match_colors=args.match_colors)
    best = val_hist.best("f1")
    thr = best["threshold"]
    print(f"Próg dobrany na walidacji: t* = {thr:.3f} (F1 val = {best['f1']:.4f}; przy 0,5: {val_hist.at(0.5)['f1']:.4f})")
    curves, marks = {"val": val_hist.sweep()}, {"val": best}

    # 2) ocena wybranego podzbioru
    ds, sub_loader = loader(args.subset)
    hist, per_image, ms = run_subset(forward, sub_loader, device, thr, swap=args.swap,
                                     match_colors=args.match_colors)
    res_thr, res_05 = hist.at(thr), hist.at(0.5)
    curves[args.subset], marks[args.subset] = hist.sweep(), res_thr
    metrics = {"model": ckpt["model_name"], "checkpoint": args.checkpoint, "epoch": ckpt["epoch"],
               "subset": args.subset, "swapped_order": args.swap, "match_colors": args.match_colors,
               "tta": args.tta, "ensemble_runs": [args.run] + list(args.ensemble) if args.ensemble else [],
               "threshold_from_val": thr, "val_f1_at_threshold": best["f1"],
               "metrics_at_threshold": res_thr, "metrics_at_0.5": res_05,
               "inference_ms_per_1024px_image": ms, "n_images": len(per_image),
               "aggregation": "globalnie po wszystkich pikselach, całe obrazy 1024x1024"}
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    per_image.to_csv(out / "per_image.csv", index=False)
    pd.DataFrame(curves[args.subset]).to_csv(out / "pr_curve.csv", index=False)
    plot_pr(curves, marks, out / "fig_pr_curve.png")

    print(f"\n{args.subset.upper()} (próg t* = {thr:.3f}):  P {res_thr['precision']:.4f}  R {res_thr['recall']:.4f}  "
          f"F1 {res_thr['f1']:.4f}  IoU {res_thr['iou']:.4f}  OA {res_thr['oa']:.4f}  kappa {res_thr['kappa']:.4f}")
    print(f"{args.subset.upper()} (próg 0,5):        P {res_05['precision']:.4f}  R {res_05['recall']:.4f}  "
          f"F1 {res_05['f1']:.4f}  IoU {res_05['iou']:.4f}")
    print(f"Czas inferencji: {ms:.1f} ms / obraz 1024x1024")
    if suffix:  # mapy błędów rysujemy tylko dla zwykłej oceny pojedynczego modelu
        print(f"Wyniki: {out}")
        return

    # 3) mapy błędów: najgorsze / mediana / najlepsze F1 + puste obrazy z największą liczbą FP
    df_split = pd.read_csv(resolve(dcfg["data"]["splits_dir"]) / f"{args.subset}.csv", dtype={"id": str}).set_index("id")
    pos = per_image[per_image["gt_change_px"] > 0].sort_values("f1")
    empty = per_image[per_image["gt_change_px"] == 0].sort_values("fp", ascending=False)
    k = args.n_vis
    picks = ([("najgorsze F1", i) for i in pos["id"].head(k)]
             + [("mediana F1", i) for i in pos["id"].iloc[len(pos) // 2: len(pos) // 2 + k]]
             + [("najlepsze F1", i) for i in pos["id"].tail(k)]
             + [("brak zmian, najwięcej FP", i) for i in empty["id"].head(k)])
    id_to_idx = {i: n for n, i in enumerate(ds.src.df["id"])}
    items = [(t, error_map(forward, ds, id_to_idx[i], device, thr, root, df_split)) for t, i in picks]
    for start in range(0, len(items), 4):
        plot_errors(items[start:start + 4], out / f"fig_errors_{start // 4 + 1}.png", thr)
    print(f"Wyniki: {out}")


if __name__ == "__main__":
    main()
