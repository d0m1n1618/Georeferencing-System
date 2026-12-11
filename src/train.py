"""Uczenie na LEVIR-CD+ (AdamW, cosine LR, AMP). Test nie jest tu w ogóle używany.

Wyniki w runs/<przebieg>/: config.yaml, history.csv, best.pt, last.pt, curves.png, summary.json.

  python -m src.train --overfit 4 --epochs 60   # czy sieć zapamięta 4 obrazy
  python -m src.train --model ef_unet
  python -m src.train --model siam_r34_conc --patch-size 512 --epochs 120 --patience 0 \\
         --swap-ab 0.5 --photometric strong --seed 2      # model końcowy (E6)
"""
from __future__ import annotations

import argparse
import copy
import csv
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from torch.utils.data import DataLoader

from .config import load_config, resolve
from .dataset import IMAGENET, build_dataset, load_norm
from .losses import build_loss
from .metrics import ThresholdHistogram
from .models import build_model, count_parameters


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/train.yaml")
    ap.add_argument("--model")
    ap.add_argument("--epochs", type=int)
    ap.add_argument("--lr", type=float)
    ap.add_argument("--batch-size", type=int)
    ap.add_argument("--num-workers", type=int)
    ap.add_argument("--patch-size", type=int, help="rozmiar kafla treningowego (domyślnie z data.yaml)")
    ap.add_argument("--loss", help="bce | dice | bce_dice | focal")
    ap.add_argument("--run-name")
    ap.add_argument("--seed", type=int)
    ap.add_argument("--patience", type=int,
                    help="wczesne zatrzymanie: liczba epok bez poprawy F1 na walidacji; 0 = wyłączone")
    ap.add_argument("--photometric", choices=["default", "strong"],
                    help="profil augmentacji radiometrycznej: default (augment.photometric) albo strong "
                         "(photometric_strong z data.yaml: jasność, kontrast, gamma, kolor, zamglenie)")
    ap.add_argument("--swap-ab", type=float,
                    help="prawdopodobieństwo zamiany T1<->T2 w augmentacji (0..1); uczy wykrywania zarówno "
                         "pojawienia się, jak i zaniku zabudowy")
    ap.add_argument("--overfit", type=int, default=0,
                    help="N>0: trenuj i waliduj na tych samych N obrazach (bez augmentacji)")
    return ap.parse_args()


def make_cfg(args) -> tuple[dict, dict]:
    with open(resolve(args.config), encoding="utf-8") as f:
        tcfg = yaml.safe_load(f)
    dcfg = load_config(resolve(tcfg["data_config"]))
    if args.model:
        tcfg["model"] = args.model
    if args.epochs:
        tcfg["epochs"] = args.epochs
    if args.lr:
        tcfg["optimizer"]["lr"] = args.lr
    if args.loss:
        tcfg["loss"]["name"] = args.loss
    if args.seed is not None:
        tcfg["seed"] = args.seed
    if args.patience is not None:
        tcfg["early_stopping_patience"] = args.patience
    if args.run_name:
        tcfg["run_name"] = args.run_name
    if args.batch_size:
        dcfg["loader"]["batch_size"] = args.batch_size
    if args.num_workers is not None:
        dcfg["loader"]["num_workers"] = args.num_workers
    if args.patch_size:
        dcfg["loader"]["patch_size"] = args.patch_size
    if args.swap_ab is not None:
        dcfg.setdefault("augment", {})["swap_ab"] = float(args.swap_ab)
    if args.photometric == "strong":
        dcfg.setdefault("augment", {})["photometric"] = dict(dcfg["photometric_strong"])
    tcfg["overfit"] = args.overfit
    if not tcfg.get("run_name"):
        tag = f"overfit{args.overfit}_" if args.overfit else ""
        if args.patch_size:
            tag += f"p{args.patch_size}_"
        if args.epochs and not args.overfit:
            tag += f"e{args.epochs}_"
        if args.patience is not None:
            tag += "noes_" if args.patience == 0 else f"es{args.patience}_"
        if args.swap_ab:
            tag += f"swap{args.swap_ab:g}_"
        if args.photometric == "strong":
            tag += "photo_"
        if args.seed is not None:
            tag += f"s{args.seed}_"
        tcfg["run_name"] = f"{tcfg['model']}_{tag}{time.strftime('%Y%m%d_%H%M')}"
    return tcfg, dcfg


def make_loaders(tcfg: dict, dcfg: dict, run_dir: Path, norm: dict):
    lc, vc = dcfg["loader"], tcfg["validation"]
    nw = lc.get("num_workers", 0)
    common = dict(num_workers=nw, pin_memory=torch.cuda.is_available(), persistent_workers=nw > 0)
    if tcfg["overfit"]:
        # test na przeuczenie: te same kafle w uczeniu i walidacji, bez augmentacji
        df = pd.read_csv(resolve(dcfg["data"]["splits_dir"]) / "train.csv", dtype={"id": str})
        sub = df[df["change_frac"] > 0.02].sample(n=tcfg["overfit"], random_state=tcfg["seed"])
        csv_path = run_dir / "overfit_subset.csv"
        sub.to_csv(csv_path, index=False)
        ds = build_dataset("train", dcfg, mode="tiles", norm=norm, split_csv=csv_path)
        train = DataLoader(ds, batch_size=lc["batch_size"], shuffle=True, drop_last=False, **common)
        val = DataLoader(ds, batch_size=lc["batch_size"], shuffle=False, **common)
        return train, val
    tr = build_dataset("train", dcfg, mode="train", norm=norm)
    va = build_dataset("val", dcfg, mode=vc["mode"], norm=norm)
    train = DataLoader(tr, batch_size=lc["batch_size"], shuffle=True, drop_last=True, **common)
    val = DataLoader(va, batch_size=vc["batch_size"] if vc["mode"] == "full" else lc["batch_size"],
                     shuffle=False, **common)
    return train, val


def train_one_epoch(model, loader, loss_fn, opt, sched, scaler, device, amp, epoch) -> float:
    model.train()
    total, n = 0.0, 0
    t0 = time.time()
    for it, batch in enumerate(loader, 1):
        a = batch["A"].to(device, non_blocking=True)
        b = batch["B"].to(device, non_blocking=True)
        m = batch["mask"].to(device, non_blocking=True)
        opt.zero_grad(set_to_none=True)
        with torch.autocast(device.type, dtype=torch.float16, enabled=amp):
            logits = model(a, b)
        loss = loss_fn(logits, m)  # poza autocast - losses.py i tak liczy w float32
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Strata = {loss.item()} w epoce {epoch}, iteracji {it}")
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        if sched is not None:
            sched.step()
        total += loss.item() * a.shape[0]
        n += a.shape[0]
        if it % 50 == 0 or it == len(loader):
            print(f"  epoka {epoch} [{it}/{len(loader)}] strata {total / n:.4f}  "
                  f"lr {opt.param_groups[0]['lr']:.2e}  ({time.time() - t0:.0f} s)", flush=True)
    return total / max(n, 1)


@torch.no_grad()
def validate(model, loader, loss_fn, device, amp, threshold) -> dict:
    model.eval()
    hist = ThresholdHistogram(device=device)
    total, n = 0.0, 0
    for batch in loader:
        a, b = batch["A"].to(device), batch["B"].to(device)
        m = batch["mask"].to(device)
        with torch.autocast(device.type, dtype=torch.float16, enabled=amp):
            logits = model(a, b)
        total += loss_fn(logits, m).item() * a.shape[0]
        n += a.shape[0]
        hist.update(torch.sigmoid(logits.float()), m)
    return {"loss": total / max(n, 1), **hist.at(threshold)}


def plot_curves(history: list[dict], out: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import ScalarFormatter

    class CommaFormatter(ScalarFormatter):  # przecinek dziesiętny, jak w tekście pracy
        def __call__(self, x, pos=None):
            return super().__call__(x, pos).replace(".", ",")

    ep = [h["epoch"] for h in history]
    fig, axes = plt.subplots(1, 2, figsize=(7, 2.9))
    axes[0].plot(ep, [h["train_loss"] for h in history], color="#2a78d6", lw=2, label="zbiór uczący")
    axes[0].plot(ep, [h["val_loss"] for h in history], color="#eb6834", lw=2, label="zbiór walidacyjny")
    axes[0].set_title("Strata")
    axes[1].plot(ep, [h["val_f1"] for h in history], color="#2a78d6", lw=2, label="F1")
    axes[1].plot(ep, [h["val_iou"] for h in history], color="#1baf7a", lw=2, label="IoU")
    axes[1].set_title("Zbiór walidacyjny (próg 0,5)")
    axes[1].set_ylim(0, 1)
    for ax in axes:
        ax.set_xlabel("Epoka")
        ax.yaxis.set_major_formatter(CommaFormatter())
        ax.grid(alpha=0.25)
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    tcfg, dcfg = make_cfg(args)
    seed_everything(tcfg["seed"])
    torch.backends.cudnn.benchmark = True  # szybciej, za to wyniki nie są powtarzalne co do bitu
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = bool(tcfg.get("amp", True)) and device.type == "cuda"

    run_dir = resolve("runs") / tcfg["run_name"]
    run_dir.mkdir(parents=True, exist_ok=True)
    norm = IMAGENET if tcfg.get("normalization") == "imagenet" else load_norm(resolve(dcfg["data"]["splits_dir"]))
    with open(run_dir / "config.yaml", "w", encoding="utf-8") as f:
        yaml.safe_dump({"train": tcfg, "data": dcfg, "norm": norm}, f, allow_unicode=True, sort_keys=False)

    train_loader, val_loader = make_loaders(tcfg, dcfg, run_dir, norm)
    model = build_model(tcfg["model"]).to(device)
    loss_fn = build_loss(tcfg).to(device)
    oc = tcfg["optimizer"]
    opt = torch.optim.AdamW(model.parameters(), lr=oc["lr"], weight_decay=oc["weight_decay"])
    total_steps = tcfg["epochs"] * len(train_loader)
    sched = (torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps,
                                                        eta_min=oc["lr"] * tcfg.get("min_lr_factor", 0.01))
             if tcfg.get("scheduler", "cosine") == "cosine" else None)
    scaler = torch.amp.GradScaler(device.type, enabled=amp)

    print(f"Przebieg: {run_dir}")
    print(f"Model {tcfg['model']}: {count_parameters(model) / 1e6:.2f} M parametrów | urządzenie {device} | AMP {amp}")
    print(f"Train: {len(train_loader.dataset)} próbek / {len(train_loader)} batchy | "
          f"Walidacja: {len(val_loader.dataset)} próbek | strata {tcfg['loss']['name']}")

    history, best = [], {"val_f1": -1.0, "epoch": 0}
    thr = tcfg["validation"]["threshold"]
    patience = tcfg.get("early_stopping_patience") or math.inf
    t_start = time.time()
    for epoch in range(1, tcfg["epochs"] + 1):
        t0 = time.time()
        tr_loss = train_one_epoch(model, train_loader, loss_fn, opt, sched, scaler, device, amp, epoch)
        val = validate(model, val_loader, loss_fn, device, amp, thr)
        row = {"epoch": epoch, "train_loss": tr_loss, "val_loss": val["loss"],
               "val_precision": val["precision"], "val_recall": val["recall"],
               "val_f1": val["f1"], "val_iou": val["iou"], "lr": opt.param_groups[0]["lr"],
               "epoch_time_s": time.time() - t0}
        history.append(row)
        improved = val["f1"] > best["val_f1"]
        print(f"Epoka {epoch:3d} | train {tr_loss:.4f} | val {val['loss']:.4f} | "
              f"P {val['precision']:.3f} R {val['recall']:.3f} F1 {val['f1']:.4f} IoU {val['iou']:.4f} | "
              f"{row['epoch_time_s']:.0f} s" + ("  * najlepsza" if improved else ""), flush=True)

        ckpt = {"model_name": tcfg["model"], "model_config": model.config,
                "state_dict": model.state_dict(), "epoch": epoch, "val_metrics": val,
                "norm": norm, "train_config": tcfg, "mask_threshold": dcfg["data"]["mask_threshold"]}
        torch.save(ckpt, run_dir / "last.pt")
        if improved:
            best = copy.deepcopy(row)
            torch.save(ckpt, run_dir / "best.pt")

        with open(run_dir / "history.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(history[0]))
            w.writeheader()
            w.writerows(history)
        plot_curves(history, run_dir / "curves.png")

        if epoch - best["epoch"] >= patience:
            print(f"Wczesne zatrzymanie: brak poprawy F1 od {patience} epok.")
            break

    summary = {"run": tcfg["run_name"], "model": tcfg["model"], "best_epoch": best["epoch"],
               "best_val_f1@0.5": best["val_f1"], "best_val_iou@0.5": best["val_iou"],
               "epochs_run": len(history), "total_time_min": (time.time() - t_start) / 60,
               "params_M": count_parameters(model) / 1e6}
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
