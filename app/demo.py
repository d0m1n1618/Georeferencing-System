"""Aplikacja demonstracyjna. Uruchamiać z katalogu GEOREF:

    streamlit run app/demo.py

Para GeoTIFF albo para z testu LEVIR-CD+ (wtedy dochodzi porównanie z maską referencyjną).
Próg i minimalną powierzchnię można zmieniać bez ponownego liczenia sieci.
"""
from __future__ import annotations

import base64
import io
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import streamlit as st
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src import geo  # noqa: E402
from src import predict as P  # noqa: E402
from src.config import load_config, resolve  # noqa: E402

st.set_page_config(page_title="Wykrywanie zmian zabudowy", layout="wide")
pl = geo.pl  # liczby z przecinkiem dziesiętnym
LICZEBNIK = {2: "dwóch", 3: "trzech", 4: "czterech", 5: "pięciu"}  # "zespół trzech sieci"


# Pomocnicze

def final_models() -> list[tuple[str, Path, None]]:
    return [("Model końcowy" if f.stem == "model_koncowy" else f.stem, f, None)
            for f in sorted(resolve("models").glob("*.pt"))]


def list_checkpoints() -> list[tuple[str, Path, float | None]]:
    """runs/*/best.pt do porównań; najpierw modele uczone z zamianą T1/T2, potem reszta."""
    import yaml

    out = []
    for ck in resolve("runs").glob("*/best.pt"):
        if "overfit" in ck.parent.name:
            continue
        f1, swap = None, 0.0
        s = ck.parent / "summary.json"
        if s.exists():
            f1 = json.loads(s.read_text(encoding="utf-8")).get("best_val_f1@0.5")
        c = ck.parent / "config.yaml"
        if c.exists():
            cfg = yaml.safe_load(c.read_text(encoding="utf-8")) or {}
            swap = ((cfg.get("data") or {}).get("augment") or {}).get("swap_ab") or 0.0
        label = ck.parent.name + (f"  (F1 val {100 * f1:.2f}%)" if f1 is not None else "  (w trakcie uczenia?)")
        if swap:
            label = "[pojawienie i zanik] " + label
        out.append((label, ck, f1, swap > 0))
    out.sort(key=lambda r: (not r[3], -(r[2] or 0)))
    return [r[:3] for r in out]


@st.cache_resource(show_spinner="Ładowanie modelu...")
def get_predictor(path: str, device: str | None) -> P.Predictor:
    return P.Predictor(path, device)


@st.cache_data
def test_split() -> tuple[str, list[dict]]:
    import pandas as pd

    dcfg = load_config(resolve("configs/data.yaml"))
    df = pd.read_csv(resolve(dcfg["data"]["splits_dir"]) / "test.csv")
    return dcfg["data"]["root"], df.to_dict("records")


def for_display(img: np.ndarray, max_side: int = 900) -> np.ndarray:
    h, w = img.shape[:2]
    s = max_side / max(h, w)
    if s >= 1:
        return img
    return np.array(Image.fromarray(img).resize((int(w * s), int(h * s)), Image.BILINEAR))


def show(col, img: np.ndarray, caption: str) -> None:
    try:  # nowszy Streamlit ma width="stretch", starszy use_container_width
        col.image(for_display(img), caption=caption, width="stretch")
    except Exception:
        col.image(for_display(img), caption=caption, use_container_width=True)


def png_bytes(arr: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    return buf.getvalue()


def prob_colormap(prob: np.ndarray) -> np.ndarray:
    # inferno, bo w szarościach słabo widać różnice
    from matplotlib import colormaps
    return (colormaps["inferno"](prob)[..., :3] * 255).astype(np.uint8)


def objects_table(objs: list[dict], crs=None):
    import pandas as pd
    cols = P.object_columns(crs)
    df = pd.DataFrame(objs)
    df = df[[c for c in cols if c in df.columns and df[c].notna().any()]]
    if "m2" in df:
        df["m2"] = df["m2"].round(1)
    return df.rename(columns=cols)


OBJ_HELP = """
Każdy wiersz to jeden obszar zmian (grupa stykających się pikseli maski), od największego.
- **Powierzchnia [m²]** - liczba pikseli × (rozdzielczość)², np. przy 0,305 m/piksel jeden piksel to 0,093 m².
- **Liczba pikseli** - w siatce obrazu T2 w jego oryginalnej rozdzielczości.
- **Wiersz / Kolumna środka [px]** - środek ciężkości obszaru w pikselach obrazu T2, licząc od lewego górnego
  narożnika (0, 0). Dla obszarów wklęsłych, np. w kształcie litery L, środek może leżeć poza obszarem.
- **X / Y środka [m]** - ten sam punkt we współrzędnych układu pliku GeoTIFF (dla UTM: X - odległość na wschód,
  Y - odległość na północ, w metrach); te współrzędne wpisuje się w programie GIS.
- **Szerokość / Długość geogr. [°]** - ten sam punkt w stopniach WGS84; parę „szerokość, długość” można wkleić
  do wyszukiwarki serwisu mapowego, aby odnaleźć obiekt.
"""

DATA_HELP = """
System potrzebuje dwóch zobrazowań satelitarnych tego samego obszaru, w kolorach naturalnych (RGB), zapisanych
jako GeoTIFF w tym samym metrycznym układzie współrzędnych. Najlepiej sprawdzają się zdjęcia o rozdzielczości
ok. 0,3–0,7 m, wykonane prawie pionowo i w podobnej porze roku.

- **Maxar Open Data Program** - bezpłatne zobrazowania WorldView (ok. 0,3–0,5 m, licencja CC BY-NC 4.0),
  udostępniane w związku z klęskami żywiołowymi. Do wykrywania zmian zabudowy wybiera się dwie daty sprzed
  zdarzenia.
- **Archiwum Pléiades w ESA** (0,5 m) - bezpłatne do celów badawczych dla użytkowników z państw członkowskich ESA,
  w tym z Polski, po rejestracji i akceptacji wniosku. Pełne archiwum i nowe zdjęcia Pléiades oraz Pléiades Neo
  (0,3 m) - po zaakceptowaniu projektu badawczego.
- **Archiwa komercyjne** (np. Airbus OneAtlas, Vantor/Maxar i ich dystrybutorzy) - zdjęcia sprzed lat i nowe
  zlecenia, płatne za km² z minimalną powierzchnią zamówienia. Zamawia się produkt RGB w rozdzielczości
  panchromatycznej (pansharpened) w formacie GeoTIFF.
- **Copernicus (kolekcja VHR_IMAGE_2024)** - pokrycie Europy w rozdzielczości do 2 m dla uprawnionych
  użytkowników, m.in. instytucji publicznych. Rozdzielczość jest gorsza niż danych uczących, więc nadaje się
  tylko do dużych zmian.
- **Ortofotomapy GUGiK (Geoportal)** - bezpłatne i bardzo szczegółowe, ale lotnicze, a nie satelitarne.
  System je przetwarza, ale model sprawdzono na nich tylko wzrokowo, bez maski referencyjnej.

Jeżeli pliki mają różne układy współrzędnych, trzeba najpierw przeliczyć jeden z nich, np. w programie QGIS.
"""


def change_map(res: P.Result, mask: np.ndarray, objs: list[dict], color, show_t2: bool):
    """Obraz T2, maska i środki obszarów na podkładzie OSM (pydeck)."""
    import pydeck as pdk
    from rasterio.warp import transform as warp

    h, w = mask.shape
    tf = res.pair.transform
    corners = [tf * c for c in [(0, h), (0, 0), (w, 0), (w, h)]]  # lewy dolny, lewy górny, prawy górny, prawy dolny
    lons, lats = warp(res.pair.crs, "EPSG:4326", [c[0] for c in corners], [c[1] for c in corners])
    bounds = [[lo, la] for lo, la in zip(lons, lats)]

    def data_url(img: Image.Image, fmt: str):
        buf = io.BytesIO()
        img.save(buf, format=fmt, **({"quality": 85} if fmt == "JPEG" else {}))
        url = f"data:image/{fmt.lower()};base64," + base64.b64encode(buf.getvalue()).decode()
        return pdk.types.String(url)  # bez tego pydeck potraktowałby napis jak wyrażenie JavaScript

    s = min(1.0, 2048 / max(h, w))  # do przeglądarki wystarczy obraz o boku do 2048 px
    size = (max(1, round(w * s)), max(1, round(h * s)))
    layers = []
    if show_t2:
        layers.append(pdk.Layer("BitmapLayer", image=data_url(Image.fromarray(res.pair.b).resize(size, Image.BILINEAR),
                                                              "JPEG"), bounds=bounds))
    rgba = np.zeros((h, w, 4), np.uint8)
    rgba[mask] = (*color, 200)
    layers.append(pdk.Layer("BitmapLayer", image=data_url(Image.fromarray(rgba).resize(size, Image.NEAREST), "PNG"),
                            bounds=bounds))
    points = [{"lon": o["lon"], "lat": o["lat"], "nr": o["nr"],
               "pow": f"{pl(o['m2'], '.0f')} m²" if o.get("m2") else "-",
               "r": max(3.0, float(np.sqrt((o.get("m2") or 30) / np.pi)))}  # koło o tej samej powierzchni
              for o in objs if "lon" in o]
    if points:
        layers.append(pdk.Layer("ScatterplotLayer", data=points, get_position="[lon, lat]", get_radius="r",
                                radius_units="meters", stroked=True, filled=False, get_line_color=[255, 255, 255],
                                line_width_min_pixels=1, pickable=True))
    lat0 = float(np.mean(lats))
    # zoom tak, żeby dłuższy bok zajął ~380 px z 500; kafle podkładu mają 512 px -> 78271,5 m/px na zoomie 0
    extent_m = max(w, h) * (res.pair.gsd or abs(tf.a))
    zoom = float(np.clip(np.log2(78271.517 * np.cos(np.radians(lat0)) * 380 / max(extent_m, 1.0)), 3, 19))
    return pdk.Deck(layers=layers, map_provider="carto", map_style="road",
                    initial_view_state=pdk.ViewState(latitude=lat0, longitude=float(np.mean(lons)), zoom=zoom),
                    tooltip={"text": "Obszar zmian nr {nr}\n{pow}"})


def tech_table(predictor, res, stats, tile: int, overlap: int):
    import pandas as pd
    info = predictor.info
    tm = predictor.ref_test_metrics  # src.export_model zapisuje je w models/model_koncowy.pt
    g = res.pair.gsd
    rows = [
        ("Architektura", info.get("model") + (f", zespół {LICZEBNIK.get(info['n_networks'], info['n_networks'])} "
                                              "sieci (średnia prawdopodobieństw)" if info["n_networks"] > 1 else "")),
        ("Epoka wybranych wag" + (" (każdej sieci)" if info["n_networks"] > 1 else ""), info.get("epoch")),
        ("F1 / IoU na zbiorze testowym LEVIR-CD+ (348 par)",
         f"{pl(100 * tm['f1'], '.2f')}% / {pl(100 * tm['iou'], '.2f')}% - miara jakości modelu na danych niezależnych"
         if tm else "brak"),
        ("Próg domyślny / bieżący",
         f"{pl(predictor.threshold, '.3f')} ({predictor.threshold_source}) / {pl(res.threshold, '.3f')}"),
        ("Urządzenie", info.get("device")),
        ("Rozmiar analizowanego obszaru", f"{stats['width_px']} × {stats['height_px']} px"),
        ("Rozdzielczość wejściowa", f"{pl(g, '.3f')} m/piksel" if g else "nieznana"),
        ("Współczynnik skalowania do 0,5 m", pl(res.scale, ".3f") + (" (bez skalowania)" if res.scale == 1.0 else "")),
        ("Układ współrzędnych", stats.get("crs") or "brak (obraz bez georeferencji)"),
        ("Powierzchnia analizowanego obszaru", fmt_area(stats.get("analysed_area_m2"))),
        ("Obszar bez danych w jednym z obrazów (pominięty)", nodata_text(stats, g)),
        ("Największy obszar zmian", fmt_area(stats.get("largest_object_m2")) if g else f"{stats['largest_object_px']} px"),
        ("Minimalna powierzchnia obszaru", f"{res.min_area_m2:.0f} m²" if res.min_area_m2 else "bez filtrowania"),
        ("Kafel / zakładka okna przesuwnego", f"{tile} / {overlap} px"),
        ("Czas sieci", f"{pl(stats['seconds'], '.2f')} s"),
    ]
    return pd.DataFrame(rows, columns=["Parametr", "Wartość"]).astype(str)


def nodata_text(stats: dict, gsd: float | None) -> str:
    px =stats.get("nodata_px") or 0
    if not px:
        return "brak"
    share = 100 * px / (stats["width_px"] * stats["height_px"])
    share_txt = f"{pl(share, '.1f')}%" if share >= 0.1 else "poniżej 0,1%"
    return f"{fmt_area(px * gsd * gsd) if gsd else f'{px} px'} ({share_txt} obszaru)"


def fmt_area(m2: float | None) -> str:
    if m2 is None:
        return "nieznana (brak rozdzielczości)"
    # od 1000 m² w hektarach, inaczej nie mieści się w st.metric
    return f"{pl(m2 / 10_000, '.2f')} ha" if m2 >= 1_000 else f"{m2:,.0f} m²".replace(",", " ")


# Panel boczny

st.sidebar.title("Ustawienia")

with st.sidebar.expander("Zaawansowane"):
    show_exp = st.checkbox("Porównanie z modelami z eksperymentów", value=False,
                           help="Udostępnia modele z eksperymentów (np. model bez silnej augmentacji), "
                                "aby porównać je z modelem końcowym na tej samej parze.")
    device = st.selectbox("Urządzenie obliczeniowe", ["automatycznie", "cuda", "cpu"])
ckpts = final_models() + (list_checkpoints() if show_exp else [])
if not ckpts:
    st.error("Nie znaleziono modelu końcowego. Pobierz go z wydania v1.0 repozytorium projektu.")
    st.stop()
if len(ckpts) > 1:
    choice = st.sidebar.selectbox("Model", range(len(ckpts)), format_func=lambda i: ckpts[i][0])
else:
    choice = 0
predictor = get_predictor(str(ckpts[choice][1]), None if device == "automatycznie" else device)
if choice == 0 and ckpts[choice][1].parent.name == "models":
    n_net, ep = predictor.info["n_networks"], predictor.info["epoch"]
    opis = (f"zespół {LICZEBNIK.get(n_net, n_net)} sieci syjamskich ResNet-34 (epoki {ep}) uczonych" if n_net > 1
            else f"sieć syjamska ResNet-34 (epoka {ep}) uczona")
    st.sidebar.caption(f"{ckpts[choice][0]}: {opis} z zamianą T1/T2 i silną augmentacją radiometryczną.")
else:
    st.sidebar.caption(f"Model: {ckpts[choice][0]}.")

st.sidebar.subheader("Wykrywanie")
thr_default = float(round(predictor.threshold, 3))
thr_key = f"thr_{ckpts[choice][1]}"
if thr_key not in st.session_state:
    st.session_state[thr_key] = thr_default
threshold = st.sidebar.slider("Próg decyzyjny", 0.05, 0.95, step=0.005, format="%.3f", key=thr_key,
                              help="Piksel jest uznawany za zmianę, gdy prawdopodobieństwo jest nie mniejsze niż próg. "
                                   "Wartość domyślna została dobrana na zbiorze walidacyjnym (maksymalne F1). "
                                   "Niższy próg: więcej wykrytych zmian i więcej fałszywych alarmów.")
st.sidebar.caption(f"Domyślnie {pl(thr_default, '.3f')} - dobrany na zbiorze walidacyjnym.")
st.sidebar.button("Przywróć próg domyślny", on_click=lambda: st.session_state.update({thr_key: thr_default}))
min_area = st.sidebar.slider("Minimalna powierzchnia obszaru [m²]", 0, 200, 0, 5,
                             help="Pomija obszary zmian mniejsze niż podana powierzchnia (np. pojedyncze piksele, "
                                  "małe obiekty gospodarcze). 0 - bez filtrowania, tak jak w ocenie modelu. "
                                  "Działa tylko przy znanej rozdzielczości obrazów.")

st.sidebar.subheader("Nakładka zmian")
color_name = st.sidebar.selectbox("Kolor", list(P.OVERLAY_COLORS) + ["własny"],
                                  help="Magenta i cyjan praktycznie nie występują w krajobrazie, więc najlepiej "
                                       "kontrastują z roślinnością, glebą i dachami.")
if color_name == "własny":
    hexc = st.sidebar.color_picker("Wybierz kolor", "#FF00FF")
    color = tuple(int(hexc[i:i + 2], 16) for i in (1, 3, 5))
else:
    color = P.OVERLAY_COLORS[color_name]
style = st.sidebar.radio("Sposób zaznaczenia", ["wypełnienie", "kontur"], horizontal=True,
                         help="Kontur pozostawia widoczny budynek pod zaznaczeniem.")
alpha = st.sidebar.slider("Krycie wypełnienia", 0.2, 1.0, 1.0, 0.05, disabled=(style == "kontur"))
TILE, OVERLAP = 1024, 128  # okno przesuwne: kafel i zakładka w pikselach

# Dane wejściowe

st.title("Wykrywanie zmian zabudowy na parach obrazów satelitarnych")
st.caption("Sieć syjamska z enkoderem ResNet-34 uczona na zbiorze LEVIR-CD+ (0,5 m/piksel). "
           "Wynik wskazuje miejsca potencjalnej zmiany zabudowy dokonanej w czasie, który dzieli oba zdjęcia. ")

mode = st.radio("Dane wejściowe", ["Para zobrazowań satelitarnych GeoTIFF", "Para ze zbioru testowego LEVIR-CD+"],
                horizontal=True)
ref_mask = None
pair_key = None

if mode.endswith("LEVIR-CD+"):
    root, rows = test_split()
    ids = [r["id"] for r in rows]
    pid = st.selectbox("Identyfikator pary", ids, help="Pary zbioru testowego mają prefiks train_ (nazwy z wydania zbioru).")
    r = rows[ids.index(pid)]
    base = resolve(root)
    t1_path, t2_path, gsd = base / r["path_A"], base / r["path_B"], geo.MODEL_GSD
    swap = st.checkbox("Odwróć kolejność obrazów (ocena wykrywania zaniku zabudowy)", value=False,
                       help="Obraz późniejszy podawany jest jako T1, a wcześniejszy jako T2: powstanie budynku staje się "
                            "jego zanikiem, a maska referencyjna pozostaje poprawna.")
    if swap:
        t1_path, t2_path = t2_path, t1_path
    thr_mask = load_config(resolve("configs/data.yaml"))["data"]["mask_threshold"]
    ref_mask = np.array(Image.open(base / r["path_label"])) > thr_mask
    if ref_mask.ndim == 3:
        ref_mask = ref_mask[..., 0]
    pair_key = ("test", pid, swap)
else:
    gsd = None
    with st.expander("Skąd wziąć zobrazowania GeoTIFF?"):
        st.markdown(DATA_HELP)
    c1, c2 = st.columns(2)
    up1 = c1.file_uploader("Zobrazowanie T1 (wcześniejsze)", type=["tif", "tiff"])
    up2 = c2.file_uploader("Zobrazowanie T2 (późniejsze)", type=["tif", "tiff"])
    if not (up1 and up2):
        st.info("Wczytaj dwa zobrazowania satelitarne tego samego obszaru w formacie GeoTIFF: T1 (wcześniejsze) "
                "i T2 (późniejsze). Oba pliki muszą być w tym samym metrycznym układzie współrzędnych "
                "(np. UTM lub PUWG 1992). Analizowana jest część wspólna zasięgów, a rozdzielczość "
                "odczytywana jest z plików.")
        st.stop()
    tmp = Path(tempfile.mkdtemp(prefix="georef_"))
    t1_path, t2_path = tmp / "t1.tif", tmp / "t2.tif"
    t1_path.write_bytes(up1.getvalue())
    t2_path.write_bytes(up2.getvalue())
    pair_key = ("geotiff", up1.name, up1.size, up2.name, up2.size)

run_key = (pair_key, str(ckpts[choice][1]), device)
if st.button("Analizuj", type="primary") or st.session_state.get("run_key") == run_key:
    if st.session_state.get("run_key") != run_key:
        try:
            pair = geo.load_pair(t1_path, t2_path, gsd)
            # bez współrzędnych nie znamy rozdzielczości, a w interfejsie nie ma jak jej podać
            if pair_key[0] == "geotiff" and not pair.is_geo:
                raise geo.PairError("pliki nie zawierają układu współrzędnych. Interfejs analizuje tylko pary "
                                    "GeoTIFF; obrazy bez georeferencji można przetworzyć poleceniem "
                                    "python -m src.predict z parametrem --gsd.")
            with st.spinner("Wykrywanie zmian..."):
                res = P.analyze_pair(predictor, pair, tile=TILE, overlap=OVERLAP)
        except geo.PairError as e:
            st.error(f"Nie można przeanalizować tej pary: {e}")
            st.stop()
        st.session_state.update(run_key=run_key, result=res)
    res: P.Result = st.session_state["result"].with_threshold(threshold, min_area)
else:
    st.stop()

# Wyniki

for w in res.warnings:
    st.warning(w)

mask = res.mask
stats = res.stats()
ov = P.overlay(res.pair.b, mask, alpha, color, "contour" if style == "kontur" else "fill")

c1, c2, c3 = st.columns(3)
show(c1, res.pair.a, "T1 (wcześniejszy)")
show(c2, res.pair.b, "T2 (późniejszy)")
show(c3, ov, "Mapa zmian na obrazie T2")

m1, m2, m3, m4 = st.columns(4)
m1.metric("Obszary zmian", stats["n_objects"])
m2.metric("Udział w obrazie", f"{pl(100 * stats['change_fraction'], '.2f')}%")
m3.metric("Powierzchnia zmian", fmt_area(stats["change_area_m2"]))
m4.metric("Czas sieci", f"{pl(stats['seconds'], '.2f')} s")

objs = res.objects()
TAB_MAP, TAB_MASK, TAB_LIST = "Mapa w terenie", "Maska i prawdopodobieństwo", f"Lista obszarów zmian ({len(objs)})"
names = ([TAB_MAP] if res.pair.is_geo else []) + [TAB_MASK, TAB_LIST]
if ref_mask is not None:
    names.append("Porównanie z maską referencyjną")
names.append("Informacje techniczne")
tabs = dict(zip(names, st.tabs(names)))

if res.pair.is_geo:
    with tabs[TAB_MAP]:
        show_t2 = st.checkbox("Pokaż obraz T2 na podkładzie mapowym", value=True)
        try:
            # klucz od pary: po zmianie progu mapa zostaje tam, gdzie ją przesunięto
            st.pydeck_chart(change_map(res, mask, objs, color, show_t2),
                            key="mapa_" + str(abs(hash(st.session_state.get("run_key")))))
            st.caption("Zmiany w wybranym kolorze, białe okręgi to środki obszarów zmian (najechanie kursorem pokazuje "
                       "numer i powierzchnię, jak na liście obszarów). Podkład mapowy: © CARTO, © współtwórcy "
                       "OpenStreetMap; wymaga połączenia z internetem.")
        except Exception as e:  # np. brak przeliczenia do WGS84 - reszta wyników nadal jest dostępna
            st.warning(f"Nie udało się narysować mapy: {e}")

with tabs[TAB_MASK]:
    d1, d2 = st.columns(2)
    show(d1, (mask * 255).astype(np.uint8), f"Maska zmian (próg {pl(threshold, '.3f')})")
    show(d2, prob_colormap(res.prob), "Mapa prawdopodobieństwa zmiany (ciemny - 0, jasny - 1)")

with tabs[TAB_LIST]:
    if not objs:
        st.info("Nie wykryto obszarów zmian przy bieżących ustawieniach.")
    else:
        df = objects_table(objs, res.pair.crs)
        st.dataframe(df, hide_index=True, column_config={
            c: st.column_config.NumberColumn(format="%.6f") for c in df.columns if "°" in c} | {
            c: st.column_config.NumberColumn(format="%.1f") for c in df.columns if "[m" in c or "[px]" in c})
        with st.expander("Co oznaczają kolumny?"):
            st.markdown(OBJ_HELP)

if ref_mask is not None:
    with tabs["Porównanie z maską referencyjną"]:
        c = P.confusion(mask, ref_mask)
        m = P.scores(**c)
        e1, e2 = st.columns([2, 1])
        show(e1, P.error_map(mask, ref_mask), "Mapa błędów: biały - poprawnie wykryta zmiana, "
             "pomarańczowy - fałszywy alarm, niebieski - pominięta zmiana")
        e2.metric("F1", f"{pl(100 * m['f1'], '.1f')}%")
        e2.metric("IoU", f"{pl(100 * m['iou'], '.1f')}%")
        e2.metric("Precyzja", f"{pl(100 * m['precision'], '.1f')}%")
        e2.metric("Czułość", f"{pl(100 * m['recall'], '.1f')}%")
        if ref_mask.sum() == 0:
            e2.caption("Para bez zmian w masce referencyjnej - F1 i IoU są nieokreślone; liczą się fałszywe alarmy.")

with tabs["Informacje techniczne"]:
    st.caption("Parametry modelu i przetwarzania tej pary - pozwalają odtworzyć wynik.")
    st.table(tech_table(predictor, res, stats, TILE, OVERLAP))

st.subheader("Pobierz wyniki")
dl = st.columns(5 if res.pair.is_geo else 4)
if res.pair.is_geo:
    dl[0].download_button("Mapa zmian (GeoTIFF)", geo.geotiff_bytes(mask.astype(np.uint8), res.pair.crs,
                                                                    res.pair.transform),
                          "maska_zmian.tif", "image/tiff", type="primary")
dl[-4].download_button("Maska (PNG)", png_bytes((mask * 255).astype(np.uint8)), "maska_zmian.png", "image/png")
dl[-3].download_button("Nakładka (PNG)", png_bytes(ov), "nakladka.png", "image/png")
dl[-2].download_button("Statystyki (JSON)", json.dumps({**stats, "warnings": res.warnings}, indent=2,
                       ensure_ascii=False).encode("utf-8"), "statystyki.json", "application/json")
dl[-1].download_button("Lista obszarów (CSV)",
                       objects_table(objs, res.pair.crs).to_csv(sep=";", index=False).encode("utf-8-sig"),
                       "obszary_zmian.csv", "text/csv", disabled=not objs)
if not res.pair.is_geo:
    st.caption("Pary LEVIR-CD+ nie mają georeferencji, dlatego mapa zmian w formacie GeoTIFF i widok mapy są "
               "dostępne tylko dla danych wejściowych GeoTIFF.")
