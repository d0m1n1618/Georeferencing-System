"""Wykrywanie zmian dla pary obrazów (z tego modułu korzysta też app/demo.py).

Obrazy idą do sieci w 0,5 m/piksel, oknem przesuwnym z zakładką. Mapa prawdopodobieństwa wraca
potem na siatkę wejściową i jest progowana progiem dobranym na walidacji.

  python -m src.predict --t1 t1.tif --t2 t2.tif --out outputs\\predict\\demo
  python -m src.predict --test --out outputs\\predict\\test_check   # cały zbiór testowy LEVIR-CD+ z miarami
"""
from __future__ import annotations

import argparse
import csv
import json
import time
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage

from . import geo
from . import transforms

DEFAULT_MODEL = "models/model_koncowy.pt"  # tworzy go python -m src.export_model
TILE, OVERLAP = 1024, 128                  # okno przesuwne: kafel i zakładka w pikselach

# kolory mapy błędów - te same w src.evaluate i w aplikacji
ERROR_COLORS = {"tp": (255, 255, 255), "fp": (235, 104, 52), "fn": (42, 120, 214)}
OVERLAY_RGB = ERROR_COLORS["fp"]
# magenty prawie nie ma w terenie, dobrze ją widać i na zieleni, i na dachach
OVERLAY_COLORS = {"magenta": (255, 0, 255), "cyjan": (0, 255, 255), "żółty": (255, 230, 0),
                  "czerwony": (230, 25, 25), "pomarańczowy": OVERLAY_RGB}
OVERLAY_COLOR = OVERLAY_COLORS["magenta"]
SUSPICIOUS_CHANGE_FRACTION = 0.35  # w LEVIR-CD+ zmiany zajmują najwyżej ok. 29% obrazu
NODATA_WARN_FRACTION = 0.001       # poniżej 0,1% braków nie zawracamy użytkownikowi głowy


def scores(**c) -> dict:
    from .metrics import scores as _scores  # import dopiero tutaj, bo metrics ciągnie za sobą PyTorch
    return _scores(**c)


# Okno przesuwne (sam NumPy, testy nie potrzebują PyTorch)

def tile_origins(n: int, tile: int, overlap: int) -> list[int]:
    """Początki kafli o boku `tile` z zakładką `overlap`; ostatni kafel dosunięty do krawędzi."""
    return transforms.tile_origins(n, tile, max(1, tile - overlap))


def blend_weights(h: int, w: int, overlap: int) -> np.ndarray:
    """Waga piksela w kaflu: 1 w środku, liniowo w dół w pasie szerokości `overlap` przy brzegach,
    bo tam sieć widzi najmniej otoczenia."""
    def ramp(n):
        d = np.minimum(np.arange(n) + 1, np.arange(n)[::-1] + 1).astype(np.float32)
        return np.clip(d / max(overlap, 1), 1e-3, 1.0)
    return np.outer(ramp(h), ramp(w))


def sliding_window(a: np.ndarray, b: np.ndarray, predict_batch, tile: int = TILE, overlap: int = OVERLAP,
                   batch_size: int = 2) -> np.ndarray:
    """Mapa prawdopodobieństwa dla pary obrazów dowolnego rozmiaru.

    predict_batch dostaje listę par kafli i zwraca tablicę [N, th, tw]. Każdy kafel ma rozmiar
    min(tile, H) x min(tile, W), więc kafle można bez kombinowania składać w batch.
    """
    h, w = a.shape[:2]
    th, tw = min(tile, h), min(tile, w)
    weights = blend_weights(th, tw, overlap)
    acc = np.zeros((h, w), dtype=np.float32)
    wsum = np.zeros((h, w), dtype=np.float32)
    coords = [(y, x) for y in tile_origins(h, th, overlap) for x in tile_origins(w, tw, overlap)]
    for i in range(0, len(coords), batch_size):
        chunk = coords[i:i + batch_size]
        probs = predict_batch([(a[y:y + th, x:x + tw], b[y:y + th, x:x + tw]) for y, x in chunk])
        for (y, x), p in zip(chunk, probs):
            acc[y:y + th, x:x + tw] += p * weights
            wsum[y:y + th, x:x + tw] += weights
    return acc / np.maximum(wsum, 1e-6)


# Statystyki i obrazki

def change_stats(mask: np.ndarray, gsd: float, valid: np.ndarray | None = None) -> dict:
    """valid: piksele, w których oba obrazy mają dane - tylko one liczą się do analizowanej powierzchni."""
    lab, n = ndimage.label(mask, structure=np.ones((3, 3), dtype=int))  # 8-sąsiedztwo, jak w data_check
    sizes = np.bincount(lab.ravel())[1:] if n else np.array([], dtype=int)
    px = int(mask.sum())
    n_valid = int(valid.sum()) if valid is not None else int(mask.size)
    largest = int(sizes.max()) if n else 0
    a = gsd * gsd
    return {"height_px": int(mask.shape[0]), "width_px": int(mask.shape[1]),
            "change_px": px, "change_fraction": px / max(n_valid, 1), "n_objects": int(n),
            "largest_object_px": largest, "nodata_px": int(mask.size) - n_valid, "gsd_m": gsd,
            "change_area_m2": px * a, "largest_object_m2": largest * a, "analysed_area_m2": n_valid * a}


def outline(mask: np.ndarray, style: str = "fill") -> np.ndarray:
    """Piksele obwódki zaznaczenia: 2 px dla konturu, 1 px wokół wypełnienia."""
    return mask & ~ndimage.binary_erosion(mask, iterations=2 if style == "contour" else 1)


def overlay(img: np.ndarray, mask: np.ndarray, alpha: float = 1.0, color=OVERLAY_COLOR,
            style: str = "fill") -> np.ndarray:
    """Zaznacza zmiany na obrazie: "fill" - wypełnienie o kryciu alpha z obwódką, "contour" - sama
    obwódka, żeby było widać, co jest pod spodem."""
    out = img.astype(np.float32).copy()
    col = np.array(color, dtype=np.float32)
    if style == "fill":
        out[mask] = (1 - alpha) * out[mask] + alpha * col
    out[outline(mask, style)] = col
    return out.astype(np.uint8)


def remove_small(mask: np.ndarray, min_px: int) -> np.ndarray:
    """Wyrzuca obszary zmian mniejsze niż min_px pikseli (8-sąsiedztwo). Przy min_px <= 1 nic nie robi."""
    if min_px <= 1 or not mask.any():
        return mask
    lab, _ = ndimage.label(mask, structure=np.ones((3, 3), dtype=int))
    sizes = np.bincount(lab.ravel())
    keep = sizes >= min_px
    keep[0] = False
    return keep[lab]


def object_columns(crs=None) -> dict[str, str]:
    """Nagłówki kolumn listy obszarów, z jednostkami. Wspólne dla aplikacji i pliku CSV."""
    epsg = f", {crs.to_string()}" if crs is not None else ""
    return {"nr": "Nr", "m2": "Powierzchnia [m²]", "px": "Liczba pikseli",
            "wiersz": "Wiersz środka [px]", "kolumna": "Kolumna środka [px]",
            "x": f"X środka [m{epsg}]", "y": f"Y środka [m{epsg}]",
            "lat": "Szerokość geogr. środka [°, WGS84]", "lon": "Długość geogr. środka [°, WGS84]"}


def change_objects(mask: np.ndarray, gsd: float, crs=None, transform=None) -> list[dict]:
    """Obszary zmian od największego. Przy georeferencji dochodzą współrzędne środka (układ pliku i WGS84)."""
    lab, n = ndimage.label(mask, structure=np.ones((3, 3), dtype=int))
    if n == 0:
        return []
    idx = np.arange(1, n + 1)
    sizes = ndimage.sum_labels(mask, lab, idx).astype(int)
    cents = ndimage.center_of_mass(mask, lab, idx)
    rows = []
    for sz, (r, c) in zip(sizes, cents):
        rows.append({"px": int(sz), "m2": float(sz * gsd * gsd),
                     "wiersz": round(float(r), 1), "kolumna": round(float(c), 1)})
    if transform is not None:
        # +0.5: transformacja wskazuje narożnik piksela, a nas interesuje jego środek
        xs, ys = zip(*[transform * (o["kolumna"] + 0.5, o["wiersz"] + 0.5) for o in rows])
        for o, x, y in zip(rows, xs, ys):
            o["x"], o["y"] = round(x, 2), round(y, 2)
        try:
            from rasterio.warp import transform as warp
            lons, lats = warp(crs, "EPSG:4326", list(xs), list(ys))
            for o, lo, la in zip(rows, lons, lats):
                o["lon"], o["lat"] = round(lo, 6), round(la, 6)
        except Exception:  # bez współrzędnych geograficznych lista i tak jest użyteczna
            pass
    rows.sort(key=lambda o: -o["px"])
    return [{"nr": i, **o} for i, o in enumerate(rows, 1)]


def error_map(mask: np.ndarray, ref: np.ndarray) -> np.ndarray:
    """Trafienia na biało, fałszywe alarmy na pomarańczowo, pominięcia na niebiesko, reszta czarna."""
    out = np.zeros(mask.shape + (3,), dtype=np.uint8)
    out[mask & ref] = ERROR_COLORS["tp"]
    out[mask & ~ref] = ERROR_COLORS["fp"]
    out[~mask & ref] = ERROR_COLORS["fn"]
    return out


def confusion(mask: np.ndarray, ref: np.ndarray) -> dict:
    tp = int(np.sum(mask & ref))
    fp = int(np.sum(mask & ~ref))
    fn = int(np.sum(~mask & ref))
    return {"tp": tp, "fp": fp, "fn": fn, "tn": int(mask.size - tp - fp - fn)}


# Model

class Predictor:
    """Wczytuje punkt kontrolny i liczy mapę prawdopodobieństwa dla par obrazów uint8 (H x W x 3).

    Plik z kilkoma sieciami (src.export_model --ensemble) daje średnią ich prawdopodobieństw.
    """

    def __init__(self, checkpoint: str | Path, device: str | None = None, threshold: float | None = None,
                 amp: bool = True):
        import torch

        from .models import ChangeDetectionNet

        self.torch = torch
        self.checkpoint = Path(checkpoint)
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        ckpt = torch.load(self.checkpoint, map_location=self.device, weights_only=False)
        cfg = dict(ckpt["model_config"], pretrained=False)  # nie ściągamy ImageNet, wagi są w pliku
        members = ckpt.get("members") or [ckpt]
        self.models = []
        for member in members:
            net = ChangeDetectionNet(**cfg).to(self.device).eval()
            net.load_state_dict(member["state_dict"])
            self.models.append(net)
        self.amp = amp and self.device.type == "cuda"
        norm = ckpt["norm"]
        self.mean = torch.tensor(norm["mean"], dtype=torch.float32, device=self.device).view(1, 3, 1, 1)
        self.std = torch.tensor(norm["std"], dtype=torch.float32, device=self.device).view(1, 3, 1, 1)
        if threshold is not None:
            self.threshold, self.threshold_source = float(threshold), "próg podany przez użytkownika"
        elif ckpt.get("threshold") is not None:   # plik z src.export_model ma próg w środku
            self.threshold = float(ckpt["threshold"])
            self.threshold_source = "próg dobrany na walidacji"
        else:
            self.threshold, self.threshold_source = 0.5, "próg domyślny 0,5 (brak progu w pliku modelu)"
        self.ref_test_metrics = ckpt.get("test_metrics")  # wynik src.evaluate, do porównania w trybie wsadowym
        vm = ckpt.get("val_metrics") or {}
        self.info = {"checkpoint": str(self.checkpoint), "model": ckpt.get("model_name"),
                     "n_networks": len(self.models),
                     "epoch": ", ".join(str(m.get("epoch")) for m in members), "val_f1@0.5": vm.get("f1"),
                     "threshold": self.threshold, "threshold_source": self.threshold_source,
                     "device": str(self.device)}

    def _to_tensor(self, imgs: list[np.ndarray]):
        t = self.torch.from_numpy(np.stack(imgs)).to(self.device).permute(0, 3, 1, 2).float() / 255.0
        return (t - self.mean) / self.std

    def predict_batch(self, tiles: list[tuple[np.ndarray, np.ndarray]]) -> np.ndarray:
        torch = self.torch
        a = self._to_tensor([t[0] for t in tiles])
        b = self._to_tensor([t[1] for t in tiles])
        prob = 0
        with torch.no_grad():
            for net in self.models:
                with torch.autocast(self.device.type, dtype=torch.float16, enabled=self.amp):
                    logits = net(a, b)
                prob = prob + torch.sigmoid(logits.float())
        return (prob / len(self.models))[:, 0].cpu().numpy()

    def predict_proba(self, a: np.ndarray, b: np.ndarray, tile: int = TILE, overlap: int = OVERLAP,
                      batch_size: int = 2) -> np.ndarray:
        return sliding_window(a, b, self.predict_batch, tile, overlap, batch_size)


# Analiza pary

@dataclass
class Result:
    pair: geo.Pair
    prob: np.ndarray           # na siatce wejściowej (T2)
    threshold: float
    scale: float               # o ile przeskalowano obrazy przed siecią
    seconds: float
    warnings: list[str] = field(default_factory=list)
    min_area_m2: float = 0.0   # mniejsze obszary wyrzucamy; 0 = jak w ocenie modelu, bez filtra

    @cached_property
    def mask(self) -> np.ndarray:
        # aplikacja pyta o maskę kilka razy na odświeżenie; zmiana progu i tak tworzy nowy Result
        m = self.prob >= self.threshold
        if self.min_area_m2 > 0:
            m = remove_small(m, int(np.ceil(self.min_area_m2 / self.pair.gsd ** 2)))
        return m

    def with_threshold(self, t: float, min_area_m2: float | None = None) -> "Result":
        return Result(self.pair, self.prob, float(t), self.scale, self.seconds, list(self.warnings),
                      self.min_area_m2 if min_area_m2 is None else float(min_area_m2))

    def objects(self) -> list[dict]:
        return change_objects(self.mask, self.pair.gsd, self.pair.crs, self.pair.transform)

    def stats(self) -> dict:
        s = change_stats(self.mask, self.pair.gsd, self.pair.valid)
        s.update(threshold=self.threshold, min_area_m2=self.min_area_m2, scale_factor=self.scale,
                 seconds=self.seconds, georeferenced=self.pair.is_geo,
                 crs=str(self.pair.crs) if self.pair.crs else None)
        return s


def analyze_pair(predictor: Predictor, pair: geo.Pair, threshold: float | None = None,
                 tile: int = TILE, overlap: int = OVERLAP) -> Result:
    warnings = list(pair.warnings)
    f = geo.scale_factor(pair.gsd)
    a, b = geo.rescale(pair.a, f), geo.rescale(pair.b, f)
    if f != 1.0:
        warnings.append(f"Sieć analizuje obrazy w rozdzielczości {geo.pl(geo.MODEL_GSD)} m/piksel, na której ją uczono, "
                        f"dlatego oba obrazy przeskalowano z {geo.pl(pair.gsd, '.3g')} m do {geo.pl(geo.MODEL_GSD)} m "
                        f"(z {pair.b.shape[1]} × {pair.b.shape[0]} do {b.shape[1]} × {b.shape[0]} px). Mapę zmian zapisano "
                        f"z powrotem w rozdzielczości wejściowej ({geo.pl(pair.gsd, '.3g')} m).")
    t0 = time.time()
    prob = predictor.predict_proba(a, b, tile, overlap)
    secs = time.time() - t0
    if f != 1.0:
        prob = geo.resize_prob(prob, pair.b.shape[:2])
    if pair.valid is not None:
        # bez tego czarny brzeg kafla wychodził jako zanik wszystkiego, co jest na drugim obrazie
        prob = np.where(pair.valid, prob, 0.0).astype(np.float32)
        nodata = 1.0 - float(pair.valid.mean())
        if nodata > NODATA_WARN_FRACTION:
            warnings.append(f"{geo.pl(100 * nodata, '.1f')}% obszaru nie ma danych w co najmniej jednym obrazie (NoData lub "
                            "czarne brzegi kafla) - w tych miejscach zmian nie wykrywano.")
    res = Result(pair, prob, predictor.threshold if threshold is None else float(threshold), f, secs, warnings)
    frac = res.stats()["change_fraction"]
    if frac > SUSPICIOUS_CHANGE_FRACTION:
        res.warnings.append(f"Wykryto zmianę na {100 * frac:.0f}% obrazu - nietypowo dużo (w danych uczących "
                            "maksymalnie ok. 29%). Może to oznaczać rozległe zmiany, np. zniszczenia po klęsce żywiołowej, "
                            "ale także obrazy niedopasowane do siebie - sprawdź to wzrokowo.")
    return res


def analyze_files(predictor: Predictor, t1, t2, **kw) -> Result:
    return analyze_pair(predictor, geo.load_pair(t1, t2), **kw)


def save_result(res: Result, out_dir: Path, name: str = "wynik") -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    mask = res.mask
    files = {}
    Image.fromarray((mask * 255).astype(np.uint8)).save(out_dir / f"{name}_maska.png")
    files["maska"] = f"{name}_maska.png"
    Image.fromarray(overlay(res.pair.b, mask)).save(out_dir / f"{name}_nakladka.png")
    files["nakladka"] = f"{name}_nakladka.png"
    objs = res.objects()
    if objs:
        cols = object_columns(res.pair.crs)
        with open(out_dir / f"{name}_obiekty.csv", "w", encoding="utf-8-sig", newline="") as f:
            w = csv.writer(f, delimiter=";")
            keys = [k for k in cols if k in objs[0] and objs[0][k] is not None]
            w.writerow([cols[k] for k in keys])
            w.writerows([[o[k] for k in keys] for o in objs])
        files["obiekty_csv"] = f"{name}_obiekty.csv"
    Image.fromarray((res.prob * 255).round().astype(np.uint8)).save(out_dir / f"{name}_prawdopodobienstwo.png")
    files["prawdopodobienstwo"] = f"{name}_prawdopodobienstwo.png"
    if res.pair.is_geo:
        (out_dir / f"{name}_maska.tif").write_bytes(
            geo.geotiff_bytes(mask.astype(np.uint8), res.pair.crs, res.pair.transform))
        files["maska_geotiff"] = f"{name}_maska.tif"
    stats = res.stats()
    flat = {k: v for k, v in stats.items() if not isinstance(v, (dict, list))}
    flat["ostrzezenia"] = " | ".join(res.warnings)
    # utf-8-sig i średnik: Excel z polskimi ustawieniami otwiera to bez kreatora importu
    with open(out_dir / f"{name}_statystyki.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f, delimiter=";")
        w.writerow(["parametr", "wartosc"])
        w.writerows(flat.items())
    files["statystyki_csv"] = f"{name}_statystyki.csv"
    stats.update(warnings=res.warnings, files=files)
    (out_dir / f"{name}_statystyki.json").write_text(json.dumps(stats, indent=2, ensure_ascii=False),
                                                     encoding="utf-8")
    return stats


# Tryb wsadowy na zbiorze testowym LEVIR-CD+ (sprawdzenie zgodności z src.evaluate)

def test_pairs() -> list[tuple[str, Path, Path, Path]]:
    import pandas as pd

    from .config import load_config, resolve

    dcfg = load_config(resolve("configs/data.yaml"))
    root = resolve(dcfg["data"]["root"])
    df = pd.read_csv(resolve(dcfg["data"]["splits_dir"]) / "test.csv", dtype={"id": str})
    return [(r.id, root / r.path_A, root / r.path_B, root / r.path_label) for r in df.itertuples()]


def run_batch(predictor: Predictor, pairs, out_dir: Path) -> None:
    import pandas as pd

    from .config import load_config, resolve

    thr_mask = load_config(resolve("configs/data.yaml"))["data"]["mask_threshold"]
    out_dir.mkdir(parents=True, exist_ok=True)
    rows, tot = [], {"tp": 0, "fp": 0, "fn": 0, "tn": 0}
    t0 = time.time()
    for i, (pid, fa, fb, fl) in enumerate(pairs, 1):
        res = analyze_files(predictor, fa, fb)
        ref = np.array(Image.open(fl)) > thr_mask
        if ref.ndim == 3:
            ref = ref[..., 0]
        c = confusion(res.mask, ref)
        for k in tot:
            tot[k] += c[k]
        m = scores(**c)
        st = res.stats()
        rows.append({"id": pid, **{k: st[k] for k in ("change_px", "change_fraction", "n_objects")},
                     "ref_change_px": int(ref.sum()), "precision": m["precision"], "recall": m["recall"],
                     "f1": m["f1"], "iou": m["iou"], **c})
        if i % 25 == 0 or i == len(pairs):
            print(f"  {i}/{len(pairs)}  ({time.time() - t0:.0f} s)", flush=True)
    pd.DataFrame(rows).to_csv(out_dir / "per_image.csv", index=False)
    m = scores(**tot)
    summary = {"model": predictor.info, "n_images": len(rows), "tile": TILE, "overlap": OVERLAP,
               "seconds": time.time() - t0, "metrics": m}
    print(f"Metryki globalne (próg {predictor.threshold:.3f}): P {m['precision']:.4f}  R {m['recall']:.4f}  "
          f"F1 {m['f1']:.4f}  IoU {m['iou']:.4f}  OA {m['oa']:.4f}  kappa {m['kappa']:.4f}")
    if predictor.ref_test_metrics is not None:
        diff = {k: m[k] - predictor.ref_test_metrics[k] for k in ("precision", "recall", "f1", "iou")}
        summary["difference_vs_evaluate"] = diff
        print("Różnica względem src.evaluate (miary zapisane w pliku modelu): "
              + "  ".join(f"{k} {v:+.5f}" for k, v in diff.items()))
    (out_dir / "podsumowanie.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Wyniki: {out_dir}")


# Wiersz poleceń

def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", default=DEFAULT_MODEL,
                    help=f"punkt kontrolny modelu (domyślnie {DEFAULT_MODEL}, tworzony przez src.export_model)")
    ap.add_argument("--t1", help="zobrazowanie wcześniejsze (GeoTIFF)")
    ap.add_argument("--t2", help="zobrazowanie późniejsze (GeoTIFF)")
    ap.add_argument("--test", action="store_true", help="tryb wsadowy na zbiorze testowym LEVIR-CD+ z miarami")
    ap.add_argument("--out", required=True, help="katalog wynikowy")
    ap.add_argument("--threshold", type=float, help="próg (domyślnie dobrany na walidacji)")
    ap.add_argument("--min-area", type=float, default=0.0,
                    help="pomiń obszary zmian mniejsze niż podana powierzchnia [m2] (domyślnie 0 - bez filtrowania)")
    ap.add_argument("--device", help="cuda | cpu (domyślnie automatycznie)")
    args = ap.parse_args()

    if not args.test and not (args.t1 and args.t2):
        ap.error("podaj --t1 i --t2 (pliki GeoTIFF) albo --test")
    if not args.test and any(Path(f).suffix.lower() not in geo.GEO_SUFFIXES for f in (args.t1, args.t2)):
        ap.error("--t1 i --t2 muszą być plikami GeoTIFF")
    if not Path(args.checkpoint).exists():
        raise SystemExit(f"Nie znaleziono modelu {args.checkpoint}. Utwórz model końcowy poleceniem "
                         "python -m src.export_model albo pobierz go z wydania v1.0 repozytorium.")
    pairs = test_pairs() if args.test else []
    if pairs and not pairs[0][1].exists():
        raise SystemExit(f"Nie znaleziono zbioru testowego LEVIR-CD+ ({pairs[0][1].parents[2]}). Zbiór nie jest "
                         "częścią repozytorium, sposób rozpakowania opisano w README.")
    predictor = Predictor(args.checkpoint, args.device, args.threshold)
    n = predictor.info["n_networks"]
    print(f"Model {predictor.info['model']}" + (f", zespół {n} sieci" if n > 1 else "")
          + f" (epoka {predictor.info['epoch']}), {predictor.threshold_source}: "
          f"{predictor.threshold:.3f}, urządzenie {predictor.device}")
    out = Path(args.out)
    if args.test:
        run_batch(predictor, pairs, out)
        return
    try:
        res = analyze_files(predictor, args.t1, args.t2)
    except geo.PairError as e:
        raise SystemExit(f"Błąd danych wejściowych: {e}")
    if args.min_area > 0:
        res = res.with_threshold(res.threshold, args.min_area)
    s = save_result(res, out)
    for w in res.warnings:
        print("UWAGA:", w)
    print(f"Zmiany: {s['n_objects']} obszarów, {100 * s['change_fraction']:.2f}% obrazu, "
          f"{s['change_area_m2']:.0f} m2; czas sieci {s['seconds']:.2f} s. Wyniki: {out}")

if __name__ == "__main__":
    main()
