"""Pobiera fragment pary GeoTIFF z Maxar Open Data (COG, UTM, CC BY-NC 4.0).

Kafle tego samego miejsca mają wspólną siatkę (strefa UTM + quadkey), więc szukamy kafla z co najmniej
dwiema datami i czytamy z obu plików tylko potrzebne okno, a nie całe pliki po kilkaset MB.

  python -m src.download_maxar --list                                # lista zdarzeń
  python -m src.download_maxar --event Marshall-Fire-21-Update       # kafle z kilkoma datami
  python -m src.download_maxar --event Marshall-Fire-21-Update --download
  python -m src.download_maxar --event Morocco-Earthquake-Sept-2023 --quadkey 120202010300 \
         --dates 2015-01-08 2023-03-28 --download            # wybrane daty (obie sprzed zdarzenia)
  python -m src.download_maxar --t1-url <URL visual.tif> --t2-url <URL visual.tif> --lonlat -7.92 31.61
                                                           # bezpośrednio, bez przeglądania katalogu
Wynik: data/maxar/<zdarzenie>/<strefa>_<quadkey>/. Obie daty bierzemy sprzed klęski - gruzowisk
model nie widział w uczeniu.
"""
from __future__ import annotations

import argparse
import json
import re
import urllib.request
from collections import defaultdict
from pathlib import Path
from urllib.parse import urljoin

CATALOG = "https://maxar-opendata.s3.amazonaws.com/events/catalog.json"
ITEM_RE = re.compile(r"/ard/(\d+)/(\d+)/(\d{4}-\d{2}-\d{2})/([^/]+)\.json$")
URL_RE = re.compile(r"/events/([^/]+)/ard/(\d+)/(\d+)/(\d{4}-\d{2}-\d{2})/[^/]+\.tif$")
LICENSE = "Maxar Open Data Program, CC BY-NC 4.0 (https://registry.opendata.aws/maxar-open-data/)"


def get_json(url: str) -> dict:
    with urllib.request.urlopen(url, timeout=60) as r:
        return json.load(r)


def links(doc: dict, base: str, rel: str) -> list[str]:
    return [urljoin(base, l["href"]) for l in doc.get("links", []) if l.get("rel") == rel]


def list_events() -> list[tuple[str, str]]:
    cat = get_json(CATALOG)
    out = []
    for l in cat.get("links", []):
        if l.get("rel") == "child":
            url = urljoin(CATALOG, l["href"])
            out.append((l.get("title") or url.rstrip("/").split("/")[-2], url))
    return out


def event_items(event: str) -> dict[tuple[str, str], list[tuple[str, str, str]]]:
    """{(strefa UTM, quadkey): [(data, id zobrazowania, url opisu), ...]} na podstawie ścieżek elementów STAC."""
    url = next((u for name, u in list_events() if name == event or f"/{event}/" in u), None)
    if url is None:
        raise SystemExit(f"Nie znaleziono zdarzenia {event!r}. Lista: python -m src.download_maxar --list")
    groups: dict = defaultdict(list)
    todo, seen = [url], set()
    while todo:  # zdarzenie -> kolekcje zdjęć -> pojedyncze kafle
        u = todo.pop()
        if u in seen:
            continue
        seen.add(u)
        doc = get_json(u)
        todo += links(doc, u, "child")
        for it in links(doc, u, "item"):
            m = ITEM_RE.search(it)
            if m:
                zone, qk, date, cid = m.groups()
                groups[(zone, qk)].append((date, cid, it))
        print(f"\r  przejrzano {len(seen)} kolekcji, kafli z datami: {sum(map(len, groups.values()))}",
              end="", flush=True)
    print()
    return groups


def visual_url(item_url: str) -> str:
    try:
        href = get_json(item_url)["assets"]["visual"]["href"]
        return urljoin(item_url, href)
    except Exception:
        return item_url[:-len(".json")] + "-visual.tif"


def tile_with_point(multi: dict, lon: float, lat: float) -> tuple[str, str]:
    """Kafel (z co najmniej dwiema datami), którego zasięg (bbox elementu STAC, WGS84) zawiera punkt."""
    best = None
    for i, (key, v) in enumerate(multi.items(), 1):
        print(f"\r  szukanie kafla z punktem: {i}/{len(multi)}", end="", flush=True)
        try:
            bbox = get_json(v[0][2])["bbox"]
        except Exception:
            continue
        if bbox[0] <= lon <= bbox[2] and bbox[1] <= lat <= bbox[3]:
            # wolimy kafel, w którym punkt leży najdalej od brzegu - mniej szans na puste piksele
            margin = min(lon - bbox[0], bbox[2] - lon, lat - bbox[1], bbox[3] - lat)
            if best is None or margin > best[0]:
                best = (margin, key)
    print()
    if best is None:
        raise SystemExit("Żaden kafel z dwiema datami nie obejmuje tego punktu - zmień --lonlat albo zdarzenie.")
    return best[1]


def read_fragment(url1: str, url2: str, out_dir: Path, size: int, lonlat, d1: str, d2: str) -> None:
    import rasterio
    from rasterio.warp import transform as warp_transform
    from rasterio.windows import from_bounds

    env = dict(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".tif",
               GDAL_HTTP_MAX_RETRY="3", GDAL_HTTP_RETRY_DELAY="2")
    out_dir.mkdir(parents=True, exist_ok=True)
    with rasterio.Env(**env), rasterio.open(url1) as s1, rasterio.open(url2) as s2:
        if s1.crs != s2.crs:
            raise SystemExit(f"Różne układy współrzędnych ({s1.crs}, {s2.crs}) - wybierz inny kafel.")
        left, bottom = max(s1.bounds.left, s2.bounds.left), max(s1.bounds.bottom, s2.bounds.bottom)
        right, top = min(s1.bounds.right, s2.bounds.right), min(s1.bounds.top, s2.bounds.top)
        if lonlat:
            xs, ys = warp_transform("EPSG:4326", s2.crs, [lonlat[0]], [lonlat[1]])
            cx, cy = xs[0], ys[0]
        else:
            cx, cy = (left + right) / 2, (bottom + top) / 2
        half = size / 2 * abs(s2.res[0])
        bounds = (max(cx - half, left), max(cy - half, bottom), min(cx + half, right), min(cy + half, top))
        if bounds[0] >= bounds[2] or bounds[1] >= bounds[3]:
            raise SystemExit("Wskazany punkt leży poza częścią wspólną obu kafli.")
        for tag, src, date in (("T1", s1, d1), ("T2", s2, d2)):
            w = from_bounds(*bounds, transform=src.transform)
            w = rasterio.windows.Window(int(round(w.col_off)), int(round(w.row_off)),
                                        int(round(w.width)), int(round(w.height)))
            data = src.read([1, 2, 3], window=w)
            empty = float((data == 0).all(axis=0).mean())
            prof = dict(driver="GTiff", height=data.shape[1], width=data.shape[2], count=3, dtype=data.dtype,
                        crs=src.crs, transform=src.window_transform(w), compress="deflate", tiled=True)
            path = out_dir / f"{tag}_{date}.tif"
            with rasterio.open(path, "w", **prof) as dst:
                dst.write(data)
            note = f"  UWAGA: {100 * empty:.0f}% pikseli bez danych" if empty > 0.05 else ""
            print(f"  {path}  {data.shape[2]}x{data.shape[1]} px, {abs(src.res[0]):.2f} m/piksel{note}")
    (out_dir / "zrodlo.json").write_text(json.dumps(
        {"t1": url1, "t2": url2, "bounds": bounds, "licencja": LICENSE}, indent=2), encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--list", action="store_true", help="wypisz zdarzenia dostępne w programie")
    ap.add_argument("--event", help="nazwa zdarzenia z listy")
    ap.add_argument("--quadkey", help="wybrany kafel (domyślnie kafel o najdłuższym odstępie między datami)")
    ap.add_argument("--download", action="store_true", help="odczytaj i zapisz fragment pary")
    ap.add_argument("--size", type=int, default=2048, help="bok fragmentu w pikselach T2 (domyślnie 2048)")
    ap.add_argument("--lonlat", type=float, nargs=2, metavar=("LON", "LAT"),
                    help="środek fragmentu (stopnie WGS84); wybiera też kafel zawierający ten punkt")
    ap.add_argument("--dates", nargs=2, metavar=("T1", "T2"),
                    help="daty zobrazowań RRRR-MM-DD (domyślnie najwcześniejsza i najpóźniejsza w kaflu)")
    ap.add_argument("--t1-url", help="bezpośredni adres pliku *-visual.tif dla T1 (pomija przeglądanie katalogu)")
    ap.add_argument("--t2-url", help="bezpośredni adres pliku *-visual.tif dla T2")
    ap.add_argument("--out", default="data/maxar")
    args = ap.parse_args()

    if args.t1_url or args.t2_url:
        if not (args.t1_url and args.t2_url):
            raise SystemExit("Podaj oba adresy: --t1-url i --t2-url.")
        m1, m2 = URL_RE.search(args.t1_url), URL_RE.search(args.t2_url)
        if not (m1 and m2):
            raise SystemExit("Adres powinien wyglądać jak .../events/<zdarzenie>/ard/<strefa>/<quadkey>/<data>/<id>-visual.tif")
        ev, zone, qk, d1 = m1.groups()
        d2 = m2.group(4)
        out_dir = Path(args.out) / ev / f"{zone}_{qk}"
        print(f"T1 {d1}, T2 {d2}; odczyt fragmentu przez HTTPS (może potrwać kilkadziesiąt sekund)...")
        read_fragment(args.t1_url, args.t2_url, out_dir, args.size, args.lonlat, d1, d2)
        print(f"Gotowe. Wczytaj oba pliki w aplikacji (tryb GeoTIFF). Licencja: {LICENSE}")
        return

    if args.list or not args.event:
        for name, _ in list_events():
            print(name)
        return
    groups = event_items(args.event)
    multi = {k: sorted(set((d, c, u) for d, c, u in v)) for k, v in groups.items()
             if len({d for d, _, _ in v}) >= 2}
    if not multi:
        raise SystemExit("W tym zdarzeniu żaden kafel nie ma dwóch różnych dat - wybierz inne zdarzenie.")
    print(f"Kafle z co najmniej dwiema datami: {len(multi)}")
    for (zone, qk), v in sorted(multi.items(), key=lambda kv: kv[1][0][0])[:30]:
        print(f"  strefa {zone}, quadkey {qk}: " + ", ".join(d for d, _, _ in v))
    if args.quadkey:
        key = next((k for k in multi if k[1] == args.quadkey), None)
        if key is None:
            raise SystemExit(f"Kafel {args.quadkey} nie ma dwóch dat w tym zdarzeniu.")
    elif args.lonlat:
        key = tile_with_point(multi, *args.lonlat)
    else:
        from datetime import date
        span = lambda v: (date.fromisoformat(v[-1][0]) - date.fromisoformat(v[0][0])).days  # noqa: E731
        key = max(multi, key=lambda k: span(multi[k]))
    if args.dates:
        by_date = {d: (d, c, u) for d, c, u in multi[key]}
        missing = [d for d in args.dates if d not in by_date]
        if missing:
            raise SystemExit(f"Brak zobrazowań z dat {missing} w tym kaflu. Dostępne: "
                             + ", ".join(d for d, _, _ in multi[key]))
        (d1, c1, u1), (d2, c2, u2) = by_date[args.dates[0]], by_date[args.dates[1]]
    else:
        (d1, c1, u1), (d2, c2, u2) = multi[key][0], multi[key][-1]
    print(f"Wybrano: strefa {key[0]}, quadkey {key[1]}; T1 {d1} ({c1}), T2 {d2} ({c2})")
    if not args.download:
        print("Aby pobrać fragment, dodaj --download (opcjonalnie --quadkey, --lonlat, --size).")
        return
    v1, v2 = visual_url(u1), visual_url(u2)
    out_dir = Path(args.out) / args.event / f"{key[0]}_{key[1]}"
    print("Odczyt fragmentu przez HTTPS (może potrwać kilkadziesiąt sekund)...")
    read_fragment(v1, v2, out_dir, args.size, args.lonlat, d1, d2)
    print(f"Gotowe. Wczytaj oba pliki w aplikacji (tryb GeoTIFF). Licencja: {LICENSE}")


if __name__ == "__main__":
    main()
