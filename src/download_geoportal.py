"""Ten sam fragment terenu z ortofotomap GUGiK z dwóch lat (para T1/T2).

Arkusze szukamy w usłudze WFS „Skorowidze” (rok, data, rozdzielczość, RGB/CIR, link do GeoTIFF),
bierzemy RGB w PUWG 1992 i wycinamy kwadrat wokół punktu. To zdjęcia lotnicze, nie satelitarne -
na takich danych modelu ilościowo nie sprawdzano.

  python -m src.download_geoportal --lonlat 18.1313 53.2406 --list            # jakie roczniki są dostępne
  python -m src.download_geoportal --lonlat 18.1313 53.2406 --years 2010 2025 --side 1000
  python -m src.download_geoportal --xy 597661 441825 --years 2013 2023       # X, Y jak w Geoportalu (PUWG 1992)
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import tempfile
import time
import urllib.parse
import urllib.request
from pathlib import Path

WFS = "https://mapy.geoportal.gov.pl/wss/service/PZGIK/ORTO/WFS/Skorowidze"
UA = {"User-Agent": "GEOREF-praca-inzynierska/1.0"}
FIRST_YEAR, LAST_YEAR = 1957, 2026
SOURCE = "Ortofotomapa, Główny Urząd Geodezji i Kartografii (PZGiK), https://www.geoportal.gov.pl"


class ServerError(RuntimeError):
    pass


def fetch(url: str, tries: int = 5, timeout: int = 90) -> bytes:
    """GET z ponawianiem - serwer GUGiK potrafi zerwać połączenie kilka razy z rzędu."""
    for i in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=timeout) as r:
                return r.read()
        except Exception as e:
            if i == tries - 1:
                raise ServerError(f"serwer nie odpowiedział ({e})") from e
            time.sleep(2 * (i + 1))
    return b""


def available_years() -> list[int]:
    """Roczniki, dla których usługa ma warstwę skorowidza (z GetCapabilities)."""
    q = urllib.parse.urlencode({"SERVICE": "WFS", "VERSION": "1.1.0", "REQUEST": "GetCapabilities"})
    try:
        cap = fetch(f"{WFS}?{q}").decode("utf-8", "replace")
        years = sorted({int(y) for y in re.findall(r"SkorowidzOrtofomapy(\d{4})", cap)})
        if years:
            return years
    except ServerError:
        pass
    return list(range(FIRST_YEAR, LAST_YEAR + 1))


def sheets(year: int, north: float, east: float) -> list[dict]:
    """Arkusze RGB w PUWG 1992 z danego roku, które zawierają punkt (north, east) w EPSG:2180."""
    d = 1.0  # mały prostokąt wokół punktu - interesują nas arkusze, które go zawierają
    # WFS 1.1.0 z URN: dla EPSG:2180 kolejność osi to północ, wschód
    bbox = f"{north - d},{east - d},{north + d},{east + d},urn:ogc:def:crs:EPSG::2180"
    q = urllib.parse.urlencode({"SERVICE": "WFS", "VERSION": "1.1.0", "REQUEST": "GetFeature",
                                "TYPENAME": f"gugik:SkorowidzOrtofomapy{year}", "BBOX": bbox, "MAXFEATURES": "50"})
    xml = fetch(f"{WFS}?{q}").decode("utf-8", "replace")
    out = []
    for feat in re.findall(r"<gugik:SkorowidzOrtofomapy\d+ .*?</gugik:SkorowidzOrtofomapy\d+>", xml, re.S):
        a = dict(re.findall(r"<gugik:(\w+)>([^<]*)</gugik:\1>", feat))
        if a.get("kolor") == "RGB" and a.get("uklad_xy") == "PL-1992" and a.get("url_do_pobrania"):
            out.append(a)
    return out


def best_sheet(year: int, north: float, east: float) -> dict | None:
    """Spośród arkuszy z danego roku bierzemy ten o najlepszej rozdzielczości."""
    s = sheets(year, north, east)
    return min(s, key=lambda a: float(a.get("piksel") or 99)) if s else None


def crop(src_path: Path, dst_path: Path, north: float, east: float, side_m: float) -> tuple[int, int, float]:
    import rasterio
    from rasterio.crs import CRS
    from rasterio.windows import from_bounds

    from .geo import same_crs

    half = side_m / 2
    puwg92 = CRS.from_epsg(2180)
    with rasterio.open(src_path) as src:
        # starsze arkusze opisują PUWG 1992 ręcznie (bez kodu EPSG) - zapisujemy je jednolicie jako EPSG:2180
        if src.crs is None or not same_crs(src.crs, puwg92):
            raise SystemExit(f"{src_path.name}: oczekiwano układu PUWG 1992 (EPSG:2180), jest {src.crs}")
        b = src.bounds
        bounds = (max(east - half, b.left), max(north - half, b.bottom),
                  min(east + half, b.right), min(north + half, b.top))
        if bounds[0] >= bounds[2] or bounds[1] >= bounds[3]:
            raise SystemExit("Punkt leży poza arkuszem.")
        w = from_bounds(*bounds, transform=src.transform).round_offsets().round_lengths()
        data = src.read([1, 2, 3], window=w)
        prof = dict(driver="GTiff", height=data.shape[1], width=data.shape[2], count=3, dtype=data.dtype,
                    crs=puwg92, transform=src.window_transform(w), compress="deflate", tiled=True)
        with rasterio.open(dst_path, "w", **prof) as dst:
            dst.write(data)
        return data.shape[2], data.shape[1], abs(src.res[0])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--lonlat", type=float, nargs=2, metavar=("LON", "LAT"), help="punkt w stopniach WGS84")
    g.add_argument("--xy", type=float, nargs=2, metavar=("X", "Y"),
                   help="punkt w PUWG 1992 tak jak pokazuje Geoportal: X - na północ, Y - na wschód [m]")
    ap.add_argument("--list", action="store_true", help="tylko wypisz roczniki dostępne dla punktu")
    ap.add_argument("--years", type=int, nargs=2, metavar=("T1", "T2"), help="rok wcześniejszy i późniejszy")
    ap.add_argument("--side", type=float, default=1000, help="bok wycinanego kwadratu w metrach (domyślnie 1000)")
    ap.add_argument("--max-mb", type=float, default=150,
                    help="nie pobieraj arkuszy większych niż tyle MB (domyślnie 150; arkusze 0,1 m mają ok. 270 MB)")
    ap.add_argument("--out", default="data/geoportal")
    args = ap.parse_args()

    if args.lonlat:
        from rasterio.warp import transform
        xs, ys = transform("EPSG:4326", "EPSG:2180", [args.lonlat[0]], [args.lonlat[1]])
        east, north = xs[0], ys[0]
    else:
        north, east = args.xy
    print(f"Punkt w PUWG 1992: X (północ) = {north:.0f} m, Y (wschód) = {east:.0f} m")

    if args.list or not args.years:
        years = available_years()
        print(f"Roczniki ortofotomapy RGB w PUWG 1992 obejmujące punkt (sprawdzanie {len(years)} roczników, "
              "chwilę potrwa):")
        failed = []
        for year in years:
            try:
                a = best_sheet(year, north, east)
            except ServerError:
                failed.append(year)
                continue
            if a:
                print(f"  {year}: zdjęcia z {a.get('akt_data')}, piksel {a.get('piksel')} m, "
                      f"arkusz {a.get('godlo')}, {a.get('wlk_pliku_mb')} MB", flush=True)
        if failed:
            print(f"Serwer nie odpowiedział dla roczników {failed} - można spróbować ponownie.")
        if not args.years:
            print("Aby pobrać parę, podaj --years T1 T2.")
            return

    y1, y2 = args.years
    if y1 >= y2:
        raise SystemExit("Pierwszy rok musi być wcześniejszy niż drugi.")
    picked = []
    for year in (y1, y2):
        try:
            a = best_sheet(year, north, east)
        except ServerError as e:
            raise SystemExit(f"Rocznik {year}: {e}. Spróbuj ponownie za chwilę.")
        if a is None:
            raise SystemExit(f"Brak ortofotomapy RGB w PUWG 1992 z roku {year} dla tego punktu (sprawdź --list).")
        if float(a.get("wlk_pliku_mb") or 0) > args.max_mb:
            raise SystemExit(f"Arkusz z {year} ma {a.get('wlk_pliku_mb')} MB - więcej niż --max-mb {args.max_mb:g}.")
        picked.append(a)

    out_dir = Path(args.out) / f"{north:.0f}_{east:.0f}"
    out_dir.mkdir(parents=True, exist_ok=True)
    info = {"punkt_puwg1992": {"x_polnoc": north, "y_wschod": east}, "bok_m": args.side, "zrodlo": SOURCE, "arkusze": []}
    with tempfile.TemporaryDirectory() as tmp:
        for tag, a in zip(("T1", "T2"), picked):
            print(f"{tag}: pobieranie arkusza {a['godlo']} z {a['akt_data']} ({a.get('wlk_pliku_mb')} MB)...", flush=True)
            sheet = Path(tmp) / "arkusz.tif"
            try:
                sheet.write_bytes(fetch(a["url_do_pobrania"], timeout=600))
            except ServerError as e:
                raise SystemExit(f"Nie udało się pobrać arkusza {a['godlo']}: {e}")
            dst = out_dir / f"{tag}_{a['akt_data']}.tif"
            w, h, res = crop(sheet, dst, north, east, args.side)
            print(f"  {dst}  {w} x {h} px, {res:g} m/piksel")
            info["arkusze"].append({k: a.get(k) for k in ("godlo", "akt_data", "piksel", "url_do_pobrania")})
    (out_dir / "zrodlo.json").write_text(json.dumps(info, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Gotowe. Wczytaj oba pliki w aplikacji (tryb GeoTIFF). Źródło: {SOURCE}")


if __name__ == "__main__":
    sys.exit(main())
