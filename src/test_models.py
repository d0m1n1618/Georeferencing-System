"""Sprawdzenie modeli przed uczeniem: kształt wyjścia (też dla rozmiaru niepodzielnego przez 32),
gradient do wszystkich parametrów, symetria fuzji diff, parametry, czas i pamięć GPU.

    python -m src.test_models                 # wszystkie warianty
    python -m src.test_models siam_r34_diff   # jeden
"""
from __future__ import annotations

import sys
import time

import torch

from .config import resolve
from .models import PRESETS, build_model, count_parameters


def check_model(name: str, device: torch.device) -> dict:
    torch.manual_seed(0)
    model = build_model(name).to(device)
    n_params = count_parameters(model)

    # 1) kształty
    model.eval()
    with torch.no_grad():
        for h, w in ((256, 256), (1024, 1024), (250, 330)):
            a = torch.randn(1, 3, h, w, device=device)
            b = torch.randn(1, 3, h, w, device=device)
            out = model(a, b)
            assert out.shape == (1, 1, h, w), f"{name}: zły kształt {tuple(out.shape)} dla {h}x{w}"

    # 2) backward - każdy parametr musi dostać gradient
    model.train()
    a = torch.randn(2, 3, 256, 256, device=device)
    b = torch.randn(2, 3, 256, 256, device=device)
    target = (torch.rand(2, 1, 256, 256, device=device) > 0.95).float()
    loss = torch.nn.functional.binary_cross_entropy_with_logits(model(a, b), target)
    loss.backward()
    no_grad = [n for n, p in model.named_parameters() if p.requires_grad and p.grad is None]
    assert not no_grad, f"{name}: brak gradientu dla {no_grad[:5]}"

    # 3) fuzja różnicowa nie powinna zależeć od kolejności obrazów
    sym = ""
    if PRESETS[name]["architecture"] == "siamese" and PRESETS[name]["fusion"] == "diff":
        model.eval()
        with torch.no_grad():
            d = (model(a, b) - model(b, a)).abs().max().item()
        assert d < 1e-3, f"{name}: model(A,B) != model(B,A), max różnica {d}"
        sym = f"{d:.1e}"

    # 4) czas i pamięć (batch 8, 256x256)
    model.eval()
    a = torch.randn(8, 3, 256, 256, device=device)
    b = torch.randn(8, 3, 256, 256, device=device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
    with torch.no_grad(), torch.autocast(device.type, enabled=device.type == "cuda"):
        model(a, b)  # pierwsze wywołanie jest wolniejsze, nie mierzymy go
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(5):
            model(a, b)
        if device.type == "cuda":
            torch.cuda.synchronize()
    ms = (time.perf_counter() - t0) / 5 * 1000
    mem = torch.cuda.max_memory_allocated() / 2**20 if device.type == "cuda" else float("nan")
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return {"model": name, "params_M": n_params / 1e6, "fwd_ms_b8": ms, "peak_mem_MB": mem, "sym_maxdiff": sym}


def main() -> None:
    names = sys.argv[1:] or list(PRESETS)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Urządzenie: {device}" + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""))
    rows = []
    for name in names:
        r = check_model(name, device)
        rows.append(r)
        print(f"OK  {r['model']:<22} {r['params_M']:6.2f} M param.  "
              f"forward b8: {r['fwd_ms_b8']:7.1f} ms  pamięć: {r['peak_mem_MB']:7.0f} MB  "
              f"symetria: {r['sym_maxdiff'] or '-'}")
    out = resolve("outputs/models")
    out.mkdir(parents=True, exist_ok=True)
    import csv
    with open(out / "model_summary.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"Wszystkie testy przeszły. Podsumowanie: {out / 'model_summary.csv'}")


if __name__ == "__main__":
    main()
