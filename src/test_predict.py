"""Testy części użytkowej (src/predict.py, src/geo.py).

    python -m src.test_predict

Okno przesuwne, skalowanie, statystyki i pary PNG sprawdzamy zawsze. Test z siecią (losowe wagi, zapis
i odczyt punktu kontrolnego) wymaga PyTorch, a testy GeoTIFF - rasterio; bez nich są pomijane.
Na koniec lista PASS/FAIL/SKIP; kod wyjścia 1, jeśli coś nie przeszło.
"""
from __future__ import annotations

import sys
import tempfile
import traceback
from pathlib import Path

import numpy as np
from PIL import Image

from . import geo
from . import predict as P

RESULTS: list[tuple[str, str]] = []


def check(name):
    def deco(fn):
        try:
            out = fn()
            RESULTS.append((name, "SKIP: " + out if isinstance(out, str) else "PASS"))
        except Exception:
            RESULTS.append((name, "FAIL\n" + traceback.format_exc()))
        return fn
    return deco


def pixelwise(tiles):
    """"Model", który patrzy tylko na jeden piksel - tu sklejanie kafli musi dać dokładnie to samo co cały obraz."""
    return np.stack([np.abs(a.astype(np.float32) - b.astype(np.float32)).mean(-1) / 255.0 for a, b in tiles])


rng = np.random.default_rng(0)


@check("tile_origins pokrywa cały odcinek i dosuwa ostatni kafel do krawędzi")
def _():
    for n, t, o in [(1024, 1024, 128), (1000, 1024, 128), (2500, 1024, 128), (3000, 512, 0), (1537, 512, 256)]:
        s = P.tile_origins(n, t, o)
        cov = np.zeros(n, bool)
        for x in s:
            cov[x:x + min(t, n)] = True
        assert cov.all() and s[0] == 0 and (n <= t or s[-1] == n - t), (n, t, o, s)


@check("okno przesuwne odtwarza wynik dla całego obrazu (funkcja pikselowa)")
def _():
    for h, w, tile, ov in [(1024, 1024, 1024, 128), (1500, 2300, 1024, 128), (700, 900, 256, 64), (300, 200, 512, 128)]:
        a = rng.integers(0, 256, (h, w, 3), dtype=np.uint8)
        b = rng.integers(0, 256, (h, w, 3), dtype=np.uint8)
        full = pixelwise([(a, b)])[0]
        sw = P.sliding_window(a, b, pixelwise, tile, ov, batch_size=3)
        assert sw.shape == (h, w) and np.abs(sw - full).max() < 1e-5, (h, w, np.abs(sw - full).max())


@check("statystyki: liczba obiektów (8-sąsiedztwo) i powierzchnia w m2")
def _():
    m = np.zeros((100, 100), bool)
    m[10:20, 10:20] = True          # 100 px
    m[50:52, 50:52] = True          # 4 px
    m[52, 52] = True                # styka się po skosie -> ten sam obiekt
    s = P.change_stats(m, 0.5)
    assert s["n_objects"] == 2 and s["change_px"] == 105
    assert abs(s["change_area_m2"] - 105 * 0.25) < 1e-9 and s["largest_object_m2"] == 25.0
    assert P.change_stats(m, None)["change_area_m2"] is None


@check("skalowanie do 0,5 m i powrót do rozmiaru wejściowego")
def _():
    assert geo.scale_factor(None) == 1.0 and geo.scale_factor(0.52) == 1.0
    assert abs(geo.scale_factor(0.25) - 0.5) < 1e-9 and abs(geo.scale_factor(1.0) - 2.0) < 1e-9
    img = rng.integers(0, 256, (400, 600, 3), dtype=np.uint8)
    small = geo.rescale(img, 0.5)
    assert small.shape == (200, 300, 3)
    prob = geo.resize_prob(np.full((200, 300), 0.7, np.float32), (400, 600))
    assert prob.shape == (400, 600) and np.allclose(prob, 0.7, atol=1e-4)


@check("pary bez georeferencji: ten sam rozmiar, skala znana lub nieznana, odrzucenie niezgodnych")
def _():
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        Image.fromarray(rng.integers(0, 256, (256, 256, 3), dtype=np.uint8)).save(d / "a.png")
        Image.fromarray(rng.integers(0, 256, (256, 256, 3), dtype=np.uint8)).save(d / "b.png")
        Image.fromarray(rng.integers(0, 256, (512, 512, 3), dtype=np.uint8)).save(d / "c.png")
        Image.fromarray(rng.integers(0, 256, (256, 256), dtype=np.uint8)).save(d / "g.png")
        p = geo.load_pair(d / "a.png", d / "b.png", gsd=0.5)
        assert p.a.shape == p.b.shape == (256, 256, 3) and not p.is_geo and p.gsd == 0.5
        assert p.valid is None                                         # PNG: bez maski braków danych
        assert not any("wyraźnie gorsza" in w for w in p.warnings)
        p = geo.load_pair(d / "a.png", d / "b.png", gsd=1.0)           # grubsza niż dane uczące -> ostrzeżenie
        assert any("wyraźnie gorsza" in w for w in p.warnings)
        assert geo.coarse_warning(0.75) == [] and geo.coarse_warning(0.8) and geo.coarse_warning(None) == []
        p = geo.load_pair(d / "g.png", d / "b.png", gsd=0.5)          # obraz jednokanałowy -> RGB
        assert p.a.shape == (256, 256, 3)
        p = geo.load_pair(d / "a.png", d / "b.png")                   # nieznana skala: bez m2, z ostrzeżeniem
        assert p.gsd is None and any("nieznana" in w for w in p.warnings)
        for args, why in [((d / "c.png", d / "b.png", 0.5), "różne rozmiary"),
                          ((d / "brak.png", d / "b.png", 0.5), "brak pliku")]:
            try:
                geo.load_pair(*args)
                raise AssertionError(f"brak błędu: {why}")
            except geo.PairError:
                pass


@check("nakładka i mapa błędów")
def _():
    img = np.full((50, 50, 3), 100, np.uint8)
    m = np.zeros((50, 50), bool); m[10:30, 10:30] = True
    ov = P.overlay(img, m, 0.6)
    assert (ov[0, 0] == 100).all() and tuple(ov[10, 10]) == P.OVERLAY_COLOR and not (ov[20, 20] == 100).all()
    ov = P.overlay(img, m, style="contour", color=(0, 255, 255))          # sam kontur: środek bez zmian
    assert tuple(ov[10, 10]) == (0, 255, 255) and (ov[20, 20] == 100).all()
    # usuwanie małych obszarów i lista obiektów
    m2 = m.copy(); m2[45:47, 45:47] = True                                 # dodatkowy obszar 4 px
    assert P.remove_small(m2, 5).sum() == 400 and P.remove_small(m2, 0).sum() == 404
    objs = P.change_objects(m2, 0.5)
    assert [o["px"] for o in objs] == [400, 4] and objs[0]["m2"] == 100.0 and objs[0]["nr"] == 1
    assert abs(objs[0]["wiersz"] - 19.5) < 1e-6 and abs(objs[0]["kolumna"] - 19.5) < 1e-6
    ref = np.zeros_like(m); ref[20:40, 20:40] = True
    em = P.error_map(m, ref)
    assert tuple(em[25, 25]) == (255, 255, 255) and tuple(em[12, 12]) == P.OVERLAY_RGB
    c = P.confusion(m, ref)
    assert c["tp"] == 100 and c["fp"] == 300 and c["fn"] == 300 and sum(c.values()) == 2500


@check("model PyTorch: checkpoint i zespół -> Predictor -> mapa prawdopodobieństwa (losowe wagi)")
def _():
    try:
        import torch
    except ImportError:
        return "brak PyTorch"
    from .models import build_model

    torch.manual_seed(0)  # żeby różnica kafle / cały obraz była za każdym razem ta sama
    model = build_model("siam_r34_conc", pretrained=False)
    with tempfile.TemporaryDirectory() as d:
        ck = Path(d) / "run" / "best.pt"
        ck.parent.mkdir()
        torch.save({"model_name": "siam_r34_conc", "model_config": model.config, "state_dict": model.state_dict(),
                    "epoch": 0, "val_metrics": {}, "norm": {"mean": [0.4, 0.4, 0.33], "std": [0.2, 0.19, 0.17]}}, ck)
        pr = P.Predictor(ck, device="cpu")
        assert pr.threshold == 0.5 and "domyślny" in pr.threshold_source
        a = rng.integers(0, 256, (300, 420, 3), dtype=np.uint8)
        b = rng.integers(0, 256, (300, 420, 3), dtype=np.uint8)
        whole = pr.predict_proba(a, b, tile=1024)
        tiled = pr.predict_proba(a, b, tile=256, overlap=64)
        assert whole.shape == tiled.shape == (300, 420)
        assert 0 <= whole.min() and whole.max() <= 1
        diff = float(np.abs(whole - tiled).mean())
        print(f"    średnia różnica: cały obraz vs kafle 256 z zakładką 64 = {diff:.4f} (losowe wagi)")
        from .radiometry import match_mean_std
        x, ref = torch.randn(2, 3, 64, 64) * 3 + 1, torch.randn(2, 3, 64, 64) * 0.5 - 2
        y = match_mean_std(x, ref)
        assert torch.allclose(y.mean((2, 3)), ref.mean((2, 3)), atol=1e-4)
        assert torch.allclose(y.std((2, 3)), ref.std((2, 3)), atol=1e-3)
        pair = geo.Pair(a, b, gsd=0.25)
        res = P.analyze_pair(pr, pair, tile=256, overlap=64)
        assert res.prob.shape == (300, 420) and res.scale == 0.5
        assert res.stats()["change_area_m2"] is not None
        s = P.save_result(res, Path(d) / "out")                               # PNG + JSON + CSV
        assert (Path(d) / "out" / "wynik_statystyki.csv").exists() and "statystyki_csv" in s["files"]
        ck2 = Path(d) / "model_koncowy.pt"                                    # próg zapisany w punkcie kontrolnym
        torch.save({**torch.load(ck, weights_only=False), "threshold": 0.37}, ck2)
        assert abs(P.Predictor(ck2, device="cpu").threshold - 0.37) < 1e-9
        other = build_model("siam_r34_conc", pretrained=False)                # zespół dwóch sieci = średnia
        ck_other, ck_ens = Path(d) / "other.pt", Path(d) / "zespol.pt"
        base = torch.load(ck, weights_only=False)
        torch.save({**base, "state_dict": other.state_dict()}, ck_other)
        torch.save({k: base[k] for k in ("model_name", "model_config", "norm")} | {"threshold": 0.4, "members": [
            {"state_dict": base["state_dict"], "epoch": 1}, {"state_dict": other.state_dict(), "epoch": 2}]}, ck_ens)
        ens = P.Predictor(ck_ens, device="cpu")
        assert ens.info["n_networks"] == 2 and ens.info["epoch"] == "1, 2" and ens.threshold == 0.4
        mean = (whole + P.Predictor(ck_other, device="cpu").predict_proba(a, b, tile=1024)) / 2
        assert np.abs(ens.predict_proba(a, b, tile=1024) - mean).max() < 1e-5
        res0 = P.analyze_pair(pr, geo.Pair(a, b, gsd=None), tile=256, overlap=64)   # nieznana skala
        assert res0.scale == 1.0 and res0.stats()["change_area_m2"] is None


@check("GeoTIFF: część wspólna, przepróbkowanie, przepisanie georeferencji, odrzucenie złych par")
def _():
    try:
        import rasterio
        from rasterio.transform import from_origin
    except ImportError:
        return "brak rasterio"

    def write(path, origin_x, origin_y, h, w, res, crs="EPSG:2180"):
        arr = rng.integers(0, 256, (3, h, w), dtype=np.uint8)
        with rasterio.open(path, "w", driver="GTiff", height=h, width=w, count=3, dtype="uint8",
                           crs=crs, transform=from_origin(origin_x, origin_y, res, res)) as dst:
            dst.write(arr)

    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        write(d / "t1.tif", 500000, 600000, 400, 400, 0.25)          # 100 x 100 m
        write(d / "t2.tif", 500050, 599950, 400, 400, 0.25)          # przesunięty o 50 m w x i y
        write(d / "t1_05.tif", 500000, 600000, 200, 200, 0.5)        # inna rozdzielczość
        write(d / "far.tif", 900000, 100000, 100, 100, 0.25)
        write(d / "c1.tif", 500000, 600000, 100, 100, 1.0)            # para 1 m/piksel
        write(d / "c2.tif", 500000, 600000, 100, 100, 1.0)
        write(d / "wgs.tif", 18.0, 53.1, 100, 100, 0.0001, crs="EPSG:4326")
        p = geo.load_pair(d / "t1.tif", d / "t2.tif")
        assert p.is_geo and p.b.shape == (200, 200, 3) and abs(p.gsd - 0.25) < 1e-9
        assert abs(p.transform.c - 500050) < 1e-6 and abs(p.transform.f - 599950) < 1e-6
        mk = np.zeros((200, 200), bool); mk[0:2, 0:2] = True                 # obiekt w lewym górnym narożniku
        ob = P.change_objects(mk, p.gsd, p.crs, p.transform)[0]
        assert abs(ob["x"] - (500050 + 1.0 * 0.25)) < 1e-6 and abs(ob["y"] - (599950 - 1.0 * 0.25)) < 1e-6
        assert 10 < ob["lon"] < 30 and 45 < ob["lat"] < 60                    # PUWG 1992 -> Polska
        assert any("część wspólna" in w for w in p.warnings)
        assert not any("wyraźnie gorsza" in w for w in p.warnings)
        pc = geo.load_pair(d / "c1.tif", d / "c2.tif")
        assert abs(pc.gsd - 1.0) < 1e-9 and any("wyraźnie gorsza" in w for w in pc.warnings)
        p2 = geo.load_pair(d / "t1_05.tif", d / "t2.tif")
        assert p2.a.shape == p2.b.shape == (200, 200, 3)
        pm = geo.load_pair(d / "c1.tif", d / "t2.tif")                    # T1 1 m, T2 0,25 m
        assert any("obrazu T1" in w and "wyraźnie gorsza" in w for w in pm.warnings)
        data = geo.geotiff_bytes(np.ones((200, 200), np.uint8), p.crs, p.transform)
        (d / "out.tif").write_bytes(data)
        with rasterio.open(d / "out.tif") as src:
            assert src.crs == p.crs and src.transform == p.transform and src.read(1).sum() == 40000
            assert tuple(src.colormap(1)[1])[:3] == (255, 0, 255)            # paleta: zmiana widoczna w przeglądarce
        write(d / "wgs2.tif", 18.002, 53.098, 100, 100, 0.0001, crs="EPSG:4326")
        Image.fromarray(rng.integers(0, 256, (400, 400, 3), dtype=np.uint8)).save(d / "plain.png")
        # rozłączne zasięgi, różne układy, układ geograficzny (brak metrów), para GeoTIFF + PNG
        for t1, t2 in [("far.tif", "t2.tif"), ("wgs.tif", "t2.tif"), ("wgs.tif", "wgs2.tif"), ("plain.png", "t2.tif")]:
            try:
                geo.load_pair(d / t1, d / t2, gsd=0.25)
                raise AssertionError(f"brak błędu dla {t1} + {t2}")
            except geo.PairError:
                pass
        g = geo.read_image(d / "wgs.tif")
        assert g.is_geo and g.gsd is None


@check("GeoTIFF: ten sam układ zapisany inaczej jest zgodny, inny układ - odrzucony")
def _():
    try:
        import rasterio
        from rasterio.crs import CRS
        from rasterio.transform import from_origin
    except ImportError:
        return "brak rasterio"
    # PUWG 1992 opisany ręcznie, jak w starszych arkuszach ortofotomapy GUGiK (elipsoida WGS84, bez kodu EPSG)
    manual = CRS.from_dict({"proj": "tmerc", "lat_0": 0, "lon_0": 19, "k": 0.9993, "x_0": 500000,
                            "y_0": -5300000, "datum": "WGS84", "units": "m"})
    assert geo.same_crs(manual, CRS.from_epsg(2180)) and not geo.same_crs(CRS.from_epsg(2176), CRS.from_epsg(2180))
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        for name, crs in (("a.tif", manual), ("b.tif", "EPSG:2180"), ("c.tif", "EPSG:2176")):
            with rasterio.open(d / name, "w", driver="GTiff", height=64, width=64, count=3, dtype="uint8", crs=crs,
                               transform=from_origin(441600, 598600, 0.5, 0.5)) as dst:
                dst.write(rng.integers(1, 256, (3, 64, 64), dtype=np.uint8))
        p = geo.load_pair(d / "a.tif", d / "b.tif")
        assert p.a.shape == p.b.shape == (64, 64, 3) and abs(p.gsd - 0.5) < 1e-9
        try:
            geo.load_pair(d / "c.tif", d / "b.tif")
            raise AssertionError("brak błędu dla różnych układów")
        except geo.PairError:
            pass


class ConstantPredictor:
    """Udaje sieć: wszędzie zwraca prawdopodobieństwo 1."""
    threshold = 0.5

    def predict_proba(self, a, b, tile, overlap):
        return np.ones(a.shape[:2], np.float32)


@check("GeoTIFF: piksele bez danych (brzeg kafla) nie dają zmian, czarny cień w środku zostaje")
def _():
    try:
        import rasterio
        from rasterio.transform import from_origin
    except ImportError:
        return "brak rasterio"

    def write(path, arr, x0, nodata=None):
        with rasterio.open(path, "w", driver="GTiff", height=arr.shape[1], width=arr.shape[2], count=3,
                           dtype="uint8", crs="EPSG:2180", transform=from_origin(x0, 600000, 0.5, 0.5),
                           nodata=nodata) as dst:
            dst.write(arr)

    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        t1 = rng.integers(1, 256, (3, 200, 200), dtype=np.uint8)
        t1[:, :, :50] = 0                                     # czarny pas jak na brzegu kafla Maxar
        t1[:, 100:104, 120:124] = 0                           # czarna plamka w środku (cień) - to są dane
        write(d / "t1.tif", t1, 500000)
        write(d / "t2.tif", rng.integers(1, 256, (3, 200, 200), dtype=np.uint8), 500000)
        p = geo.load_pair(d / "t1.tif", d / "t2.tif")
        assert p.valid is not None and not p.valid[:, :50].any() and p.valid[:, 50:].all()
        res = P.analyze_pair(ConstantPredictor(), p, tile=128, overlap=32)
        assert res.mask[:, :50].sum() == 0 and res.mask[:, 50:].all()
        s = res.stats()
        assert s["nodata_px"] == 200 * 50 and abs(s["analysed_area_m2"] - 200 * 150 * 0.25) < 1e-9
        assert abs(s["change_fraction"] - 1.0) < 1e-9 and any("nie ma danych" in w for w in res.warnings)
        # T1 zapisany z NoData = 0 i przesunięty o 25 m: brak danych w T1 przenosi się na siatkę T2
        write(d / "t1n.tif", rng.integers(1, 256, (3, 200, 200), dtype=np.uint8), 500025, nodata=0)
        p2 = geo.load_pair(d / "t1n.tif", d / "t2.tif")
        assert p2.b.shape[:2] == (200, 150) and p2.valid is None   # część wspólna, w niej same dane
        # pełne pokrycie bez braków: brak maski, wynik jak dotąd
        p3 = geo.load_pair(d / "t2.tif", d / "t2.tif")
        assert p3.valid is None


def main() -> None:
    bad = 0
    for name, status in RESULTS:
        print(f"[{status.split(chr(10))[0]}] {name}")
        if status.startswith("FAIL"):
            bad += 1
            print(status.split("\n", 1)[1])
    skipped = sum(s.startswith("SKIP") for _, s in RESULTS)
    print(f"\nZaliczone: {len(RESULTS) - bad - skipped}, pominięte: {skipped}, błędy: {bad}.")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
