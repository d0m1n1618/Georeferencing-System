"""Wczytanie pary obrazów, kontrola zgodności i skalowanie do 0,5 m/piksel.

Dwa GeoTIFF-y muszą mieć ten sam układ metryczny; bierzemy część wspólną, a T1 przepróbkowujemy
na siatkę T2. Jedyne pary bez georeferencji to pary PNG ze zbioru LEVIR-CD+ (0,5 m/piksel).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image

MODEL_GSD = 0.5           # m/piksel, rozdzielczość LEVIR-CD+
GSD_TOLERANCE = 0.10      # przy różnicy do 10% nie skalujemy
COARSE_GSD = 0.75         # powyżej tej rozdzielczości ostrzegamy, że małe budynki mogą zniknąć
MAX_PIXELS = 120_000_000  # żeby przypadkiem nie wczytać całej sceny satelitarnej do RAM
GEO_SUFFIXES = {".tif", ".tiff"}


def pl(x: float, spec: str = "g") -> str:
    return format(x, spec).replace(".", ",")


class PairError(ValueError):
    """Komunikat idzie prosto do użytkownika."""


@dataclass
class Raster:
    image: np.ndarray                  # H x W x 3, uint8
    path: str
    crs: object | None = None          # rasterio.crs.CRS
    transform: object | None = None    # affine.Affine
    gsd: float | None = None           # m/piksel, jeśli wiadomo
    notes: list[str] = field(default_factory=list)
    valid: np.ndarray | None = None    # H x W bool, False = brak danych; None = wszystko ważne

    @property
    def is_geo(self) -> bool:
        return self.crs is not None and self.transform is not None

    @property
    def shape(self) -> tuple[int, int]:
        return self.image.shape[:2]


@dataclass
class Pair:
    a: np.ndarray                      # T1 na siatce T2, H x W x 3 uint8
    b: np.ndarray                      # T2
    crs: object | None = None          # georeferencja wyniku (siatka T2 po przycięciu)
    transform: object | None = None
    gsd: float = MODEL_GSD             # m/piksel
    warnings: list[str] = field(default_factory=list)
    valid: np.ndarray | None = None    # True tam, gdzie oba obrazy mają dane

    @property
    def is_geo(self) -> bool:
        return self.crs is not None and self.transform is not None


_PROJ_KEYS = ("proj", "lat_0", "lon_0", "lat_1", "lat_2", "k", "k_0", "x_0", "y_0", "zone", "south", "units")
_WGS84_LIKE = {"WGS84", "GRS80"}  # różnica elipsoid rzędu ułamka milimetra


def same_crs(a, b) -> bool:
    # ortofotomapy GUGiK z różnych lat mają raz EPSG:2180, a raz ten sam układ opisany parametrami
    if a == b:
        return True
    ea, eb = a.to_epsg(), b.to_epsg()
    if ea and eb:
        return ea == eb
    da, db = a.to_dict(), b.to_dict()
    if any(da.get(k) != db.get(k) for k in _PROJ_KEYS):
        return False
    for d in (da, db):  # GRS80 jest zgodna z WGS84 tylko bez przesunięcia datum
        if d.get("towgs84") and any(float(v) for v in str(d["towgs84"]).split(",")):
            return False
    ell_a, ell_b = da.get("datum") or da.get("ellps"), db.get("datum") or db.get("ellps")
    return ell_a == ell_b or {ell_a, ell_b} <= _WGS84_LIKE


def _combine_valid(*masks: np.ndarray | None) -> np.ndarray | None:
    masks = [m for m in masks if m is not None]
    if not masks:
        return None
    out = np.logical_and.reduce(masks)
    return None if out.all() else out


# Odczyt

def _to_uint8_rgb(arr: np.ndarray) -> tuple[np.ndarray, list[str]]:
    """Dowolny raster H x W x C -> H x W x 3 uint8, plus uwagi dla użytkownika."""
    notes = []
    if arr.ndim == 2:
        arr = arr[..., None]
    if arr.shape[2] == 1:
        arr = np.repeat(arr, 3, axis=2)
        notes.append("Obraz jednokanałowy powielono do trzech kanałów RGB.")
    elif arr.shape[2] > 3:
        arr = arr[..., :3]
        notes.append("Użyto trzech pierwszych kanałów obrazu (przyjęto kolejność R, G, B).")
    if arr.dtype != np.uint8:
        # Rastry 16-bitowe rozciągamy między 2. a 98. percentylem, osobno w każdym kanale
        out = np.empty(arr.shape, dtype=np.uint8)
        for c in range(3):
            ch = arr[..., c].astype(np.float32)
            lo, hi = np.percentile(ch, (2, 98))
            out[..., c] = np.clip((ch - lo) / max(hi - lo, 1e-6) * 255.0, 0, 255).astype(np.uint8)
        arr = out
        notes.append("Wartości pikseli przeskalowano do zakresu 0-255 (rozciągnięcie 2-98 percentyla).")
    return np.ascontiguousarray(arr), notes


def _gsd_from_geo(crs, transform) -> tuple[float | None, list[str]]:
    if crs is None or transform is None or not crs.is_projected:
        return None, []
    try:
        unit = float(crs.linear_units_factor[1])  # ile metrów ma jednostka układu
    except Exception:  # starsze rasterio nie mają linear_units_factor
        unit = 1.0
    px, py = abs(transform.a), abs(transform.e)
    notes = []
    if abs(px - py) / max(px, py) > 0.01:
        notes.append(f"Piksele nie są kwadratowe ({pl(px, '.3f')} × {pl(py, '.3f')}); przyjęto średnią.")
    return 0.5 * (px + py) * unit, notes


def _nodata_mask(src, raw: np.ndarray) -> np.ndarray | None:
    """Maska NoData z pliku plus czarne obszary dotykające krawędzi (puste brzegi kafli Maxar).
    Czerń w środku zdjęcia, np. głęboki cień, zostaje jako dane."""
    from scipy import ndimage

    valid = src.dataset_mask() > 0
    black = (raw == 0).all(axis=-1)
    if black.any():
        lab, _ = ndimage.label(black)
        edge = np.unique(np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]]))
        valid &= ~np.isin(lab, edge[edge > 0])
    return None if valid.all() else valid


def read_image(path: str | Path) -> Raster:
    """GeoTIFF z układem współrzędnych albo PNG ze zbioru LEVIR-CD+."""
    import rasterio

    path = Path(path)
    if not path.exists():
        raise PairError(f"Nie znaleziono pliku: {path}")
    if path.suffix.lower() == ".png":
        with Image.open(path) as im:
            return Raster(np.array(im.convert("RGB")), str(path))
    if path.suffix.lower() not in GEO_SUFFIXES:
        raise PairError(f"Nieobsługiwany format pliku {path.name}. System przyjmuje pliki GeoTIFF.")
    with rasterio.open(path) as src:
        if src.crs is None:
            raise PairError(f"Plik {path.name} nie zawiera układu współrzędnych. System przyjmuje tylko "
                            "pliki GeoTIFF z georeferencją.")
        if src.width * src.height > MAX_PIXELS:
            raise PairError(f"Raster {path.name} ma {src.width}x{src.height} pikseli - za duży "
                            f"(limit {MAX_PIXELS / 1e6:.0f} Mpx). Wytnij mniejszy fragment.")
        n = min(src.count, 3)
        raw = np.moveaxis(src.read(list(range(1, n + 1))), 0, -1)
        valid = _nodata_mask(src, raw)
        crs, transform = src.crs, src.transform
    img, notes = _to_uint8_rgb(raw)
    gsd, gnotes = _gsd_from_geo(crs, transform)
    return Raster(img, str(path), crs, transform, gsd, notes + gnotes, valid)


# Zgodność pary

def _resize(img: np.ndarray, hw: tuple[int, int], resample=Image.BILINEAR) -> np.ndarray:
    h, w = hw
    if img.shape[:2] == (h, w):
        return img
    if img.dtype == np.uint8:
        return np.array(Image.fromarray(img).resize((w, h), resample))
    return np.array(Image.fromarray(img.astype(np.float32), mode="F").resize((w, h), resample))


def _align_geo(r1: Raster, r2: Raster) -> Pair:
    from rasterio.coords import BoundingBox, disjoint_bounds
    from rasterio.transform import array_bounds, from_origin
    from rasterio.warp import Resampling, reproject

    if not same_crs(r1.crs, r2.crs):
        raise PairError(f"Obrazy mają różne układy współrzędnych ({r1.crs} i {r2.crs}). "
                        "Reprojekcja nie jest obsługiwana - przygotuj oba pliki w tym samym układzie.")
    b1 = BoundingBox(*array_bounds(*r1.shape, r1.transform))
    b2 = BoundingBox(*array_bounds(*r2.shape, r2.transform))
    if disjoint_bounds(b1, b2):
        raise PairError("Obrazy nie obejmują wspólnego obszaru (zasięgi są rozłączne).")
    left, right = max(b1.left, b2.left), min(b1.right, b2.right)
    bottom, top = max(b1.bottom, b2.bottom), min(b1.top, b2.top)

    # Wynik leży na siatce T2: przycinamy T2 do części wspólnej (równo z jego pikselami)
    px, py = abs(r2.transform.a), abs(r2.transform.e)
    col0 = int(np.floor((left - b2.left) / px + 1e-6))
    col1 = int(np.ceil((right - b2.left) / px - 1e-6))
    row0 = int(np.floor((b2.top - top) / py + 1e-6))
    row1 = int(np.ceil((b2.top - bottom) / py - 1e-6))
    w, h = max(col1 - col0, 1), max(row1 - row0, 1)
    dst_tf = from_origin(b2.left + col0 * px, b2.top - row0 * py, px, py)
    b = np.ascontiguousarray(r2.image[row0:row0 + h, col0:col0 + w])
    h, w = b.shape[:2]
    valid_b = r2.valid[row0:row0 + h, col0:col0 + w] if r2.valid is not None else None

    # ...a T1 przepróbkowujemy na tę samą siatkę (dwuliniowo, bo to dane ciągłe)
    a = np.zeros((3, h, w), dtype=np.uint8)
    reproject(np.moveaxis(r1.image, -1, 0), a, src_transform=r1.transform, src_crs=r1.crs,
              dst_transform=dst_tf, dst_crs=r2.crs, resampling=Resampling.bilinear)
    a = np.ascontiguousarray(np.moveaxis(a, 0, -1))
    # Maskę danych T1 przenosimy metodą najbliższego sąsiada; to, co wypada poza T1, też jest bez danych
    src_valid = (r1.valid if r1.valid is not None else np.ones(r1.shape, bool)).astype(np.uint8)
    valid_a = np.zeros((h, w), dtype=np.uint8)
    reproject(src_valid, valid_a, src_transform=r1.transform, src_crs=r1.crs,
              dst_transform=dst_tf, dst_crs=r2.crs, resampling=Resampling.nearest)

    frac2 = (h * w) / float(r2.shape[0] * r2.shape[1])
    warnings = []
    if frac2 < 0.999:
        warnings.append(f"Analizowana jest część wspólna obrazów: {pl(100 * frac2, '.1f')}% powierzchni obrazu T2.")
    same_grid = r1.shape == r2.shape and np.allclose(tuple(r1.transform)[:6], tuple(r2.transform)[:6])
    if not same_grid and abs(abs(r1.transform.a) - px) / px > 0.01:
        warnings.append(f"Obraz T1 ({pl(r1.gsd, '.3g')} m/piksel) nałożono na siatkę pikseli obrazu T2 "
                        f"({pl(r2.gsd, '.3g')} m/piksel), żeby piksele obu obrazów wskazywały te same miejsca w terenie.")
    return Pair(a, b, r2.crs, dst_tf, r2.gsd, warnings, _combine_valid(valid_a.astype(bool), valid_b))


def coarse_warning(gsd: float, subject: str = "obrazów") -> list[str]:
    if gsd <= COARSE_GSD:
        return []
    return [f"Rozdzielczość {subject} ({pl(gsd, '.2f')} m/piksel) jest wyraźnie gorsza niż danych uczących "
            f"({pl(MODEL_GSD)} m/piksel). Przeskalowanie nie doda szczegółów - małe budynki mogą zostać pominięte, "
            "a wynik należy traktować jako orientacyjny."]


def align_pair(r1: Raster, r2: Raster) -> Pair:
    if r1.is_geo != r2.is_geo:
        raise PairError("Para musi składać się z dwóch plików GeoTIFF albo z dwóch obrazów PNG ze zbioru LEVIR-CD+.")
    if not r1.is_geo:
        # para LEVIR-CD+: bez współrzędnych, więc obrazy muszą się pokrywać piksel w piksel
        if r1.shape != r2.shape:
            (h1, w1), (h2, w2) = r1.shape, r2.shape
            raise PairError(f"Obrazy pary LEVIR-CD+ muszą mieć ten sam rozmiar (są {w1}x{h1} i {w2}x{h2}).")
        return Pair(r1.image, r2.image, gsd=MODEL_GSD)
    if r1.gsd is None or r2.gsd is None:
        raise PairError("Rozdzielczości w metrach nie da się wyznaczyć, bo układ współrzędnych jest "
                        "geograficzny (stopnie). Przelicz oba pliki do układu metrycznego, np. UTM "
                        "lub PUWG 1992 (EPSG:2180).")
    pair = _align_geo(r1, r2)
    # przy różnych rozdzielczościach o ostrzeżeniu decyduje gorszy obraz, nie tylko siatka T2
    g1, g2 = r1.gsd, pair.gsd
    subject = "obrazów" if abs(g1 - g2) <= 0.01 * g2 else ("obrazu T1" if g1 > g2 else "obrazu T2")
    pair.warnings = r1.notes + r2.notes + pair.warnings + coarse_warning(max(g1, g2), subject)
    return pair


def load_pair(path_t1, path_t2) -> Pair:
    return align_pair(read_image(path_t1), read_image(path_t2))


# Skala

def scale_factor(gsd: float, target: float = MODEL_GSD) -> float:
    f = gsd / target
    return 1.0 if abs(f - 1.0) <= GSD_TOLERANCE else f


def rescale(img: np.ndarray, factor: float) -> np.ndarray:
    # Lanczos - wg dokumentacji Pillow najlepsza jakość przy powiększaniu i zmniejszaniu
    if factor == 1.0:
        return img
    h, w = img.shape[:2]
    nh, nw = max(1, int(round(h * factor))), max(1, int(round(w * factor)))
    if nh * nw > MAX_PIXELS:
        raise PairError(f"Po przeskalowaniu do {MODEL_GSD} m obraz miałby {nw}x{nh} pikseli - za dużo.")
    return _resize(img, (nh, nw), Image.LANCZOS)


def resize_prob(prob: np.ndarray, hw: tuple[int, int]) -> np.ndarray:
    # dwuliniowo, bo zostaje w [0, 1]; Lanczos potrafi lekko wyjść poza przedział
    return np.clip(_resize(prob.astype(np.float32), hw, Image.BILINEAR), 0.0, 1.0)


# Zapis wyniku z georeferencją

MASK_COLORMAP = {0: (0, 0, 0, 255), 1: (255, 0, 255, 255)}  # brak zmiany czarny, zmiana magenta


def geotiff_bytes(array: np.ndarray, crs, transform, colormap: dict | None = MASK_COLORMAP) -> bytes:
    """Jednopasmowy GeoTIFF z klasami 0/1. Paleta jest dla zwykłych przeglądarek, w których
    bez niej cały obraz wygląda na czarny."""
    from rasterio.io import MemoryFile

    arr = array.astype(np.uint8)
    profile = dict(driver="GTiff", height=arr.shape[0], width=arr.shape[1], count=1, dtype="uint8",
                   crs=crs, transform=transform, compress="lzw")
    with MemoryFile() as mem:
        with mem.open(**profile) as dst:
            dst.write(arr, 1)
            if colormap:
                dst.write_colormap(1, colormap)
        mem.seek(0)
        return mem.read()
